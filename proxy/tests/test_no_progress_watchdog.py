"""
Hermetic tests for the no-progress watchdog on local dispatch leases (LP-0MUCEFB8E003YVFF).

Context
-------
After a proxy restart the local dispatch pool can wedge when one or more
sessions hold dispatch leases whose backend is "processing" but produces
no output (no first byte, no progress). The lease lifetime is governed by
backend liveness, not forward progress, so the stuck request keeps
``active=True`` indefinitely and gates all other sessions.

The fix introduces:

- ``local_dispatch_no_progress_timeout_seconds`` (default 180): when a
  dispatch record has ``active=True`` but has had no observed progress
  advance or first-byte arrival for this duration, the watchdog treats
  it as a no-progress wedge and releases the lease.
- ``local_dispatch_max_prefill_seconds`` (default 900): a hard ceiling
  on how long any single dispatch record may remain active from its
  ``started_at`` timestamp. Exceeding this ceiling always releases the
  lease regardless of observed progress.
- Progress-or-liveness lease extension: ``_extend_lease_during_prefill``
  extends a lease on a genuine progress advance OR on observed slot
  liveness (``is_processing``). Liveness extension was removed in
  LP-0MUCEFB8E003YVFF on the assumption numeric progress was available —
  the deployed llama.cpp b8782 exposes none, so removing it made the
  watchdog kill every prefill longer than the no-progress timeout and
  clients retried forever (LP-0MUXQ5QL40027VZ4). LP-0MXQ2WW6F002HIPI
  bounds liveness: it extends ``expires_at`` only and never refreshes
  ``last_progress_ts``, so a liveness-only record is released by the
  no-progress watchdog at the configured timeout; the max-prefill ceiling
  below remains the hard backstop.

These tests verify hermetically (fake server state, no live llama-server):

1. A record with no progress past the timeout is released (watchdog fires).
2. A record with genuine progress advance keeps its lease (no regression).
3. A record exceeding max-prefill ceiling is released even with progress.
4. The watchdog integrates into ``_cleanup_stale_local_dispatch`` so it
   fires automatically during the periodic cleanup loop.
5. A record with progress advancing past the timeout is NOT released.
6. Default config values are correct.
7. ``_extend_lease_during_prefill`` extends on either signal and preserves
   the caller's numeric progress baseline.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

BASE_SERVER_CONFIG = {
    "server": {
        "llama_router_mode": False,
        "llama_server_port": 8080,
        "max_concurrent_queries": 4,
        "session_slot_pool_size": 3,
        "llama_request_timeout": 30,
        "local_dispatch_lease_timeout_seconds": 30,
        "local_dispatch_lease_per_token_seconds": 0.015,
        "local_dispatch_lease_max_seconds": 1500,
        "local_dispatch_lease_prefill_poll_seconds": 10,
        "local_dispatch_lease_prefill_buffer_seconds": 30,
        "local_dispatch_lease_chunk_refresh_buffer_seconds": 30,
        "session_single_flight_mode": "bypass",
        "disconnect_cleanup_timeout": 1,
        "stream_heartbeat_interval_seconds": 0.05,
        "stream_idle_timeout_seconds": 0.3,
        "session_guardrail_max_runtime_seconds": 3600,
        "session_guardrail_max_completion_tokens": 4096,
    }
}


def _make_srv(config_overrides: dict | None = None) -> SimpleNamespace:
    """Build a fake server object with dispatch-tracking state."""
    cfg = dict(BASE_SERVER_CONFIG)
    if config_overrides:
        cfg.update(config_overrides)
    return SimpleNamespace(
        config={"server": cfg},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
        local_prefill_in_flight={},
        local_prefill_in_flight_lock=asyncio.Lock(),
        local_generating_queries=0,
        local_generating_sessions=set(),
        local_generating_queries_lock=asyncio.Lock(),
        logger=MagicMock(),
    )


# ── Helper: create a dispatch record simulating a stuck session ─────────


def _create_stuck_record(
    srv,
    session_key: str,
    backend: str,
    elapsed_since_start: float,
    progress_at_start: int,
) -> None:
    """Create a dispatch record that started *elapsed_since_start* seconds ago.

    *progress_at_start* is the last observed progress value (set to 0 for
    a truly stuck session, > 0 for a progressing one).
    """
    srv.local_dispatch_records[session_key] = {
        "backend": backend,
        "started_at": time.monotonic() - elapsed_since_start,
        "active": True,
        "expires_at": time.monotonic() - elapsed_since_start + 1500,  # generous
        "model_name": "test-model",
        "last_progress": progress_at_start,
        "last_progress_ts": time.monotonic() - elapsed_since_start,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Config defaults
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_no_progress_timeout_default():
    """AC5: Default no-progress timeout is 180 seconds."""
    from proxy.router_helpers import _get_no_progress_timeout_seconds

    srv = _make_srv()
    timeout = _get_no_progress_timeout_seconds(srv)
    assert timeout == 180.0, f"Expected 180.0, got {timeout}"


@pytest.mark.asyncio
async def test_max_prefill_timeout_default():
    """AC5: Default max-prefill timeout is 900 seconds."""
    from proxy.router_helpers import _get_max_prefill_seconds

    srv = _make_srv()
    timeout = _get_max_prefill_seconds(srv)
    assert timeout == 900.0, f"Expected 900.0, got {timeout}"


@pytest.mark.asyncio
async def test_no_progress_timeout_custom():
    """AC5: Custom no-progress timeout from config is honoured."""
    from proxy.router_helpers import _get_no_progress_timeout_seconds

    srv = _make_srv({"local_dispatch_no_progress_timeout_seconds": 60})
    timeout = _get_no_progress_timeout_seconds(srv)
    assert timeout == 60.0


@pytest.mark.asyncio
async def test_max_prefill_timeout_custom():
    """AC5: Custom max-prefill timeout from config is honoured."""
    from proxy.router_helpers import _get_max_prefill_seconds

    srv = _make_srv({"local_dispatch_max_prefill_seconds": 600})
    timeout = _get_max_prefill_seconds(srv)
    assert timeout == 600.0


# ═══════════════════════════════════════════════════════════════════════════════
# Watchdog: no-progress timeout fires
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_watchdog_releases_stuck_record():
    """AC1: A record with no progress past the timeout is released."""
    from proxy.router_helpers import (
        _cleanup_stale_local_dispatch,
        _watchdog_no_progress,
    )

    srv = _make_srv()
    _create_stuck_record(srv, "stuck-session", "local", elapsed_since_start=200, progress_at_start=0)

    # The watchdog should flag the record as no-progress
    result = _watchdog_no_progress(
        srv,
        "stuck-session",
        srv.local_dispatch_records["stuck-session"],
    )
    assert result is True, "Watchdog should flag no-progress"

    # Cleanup should release it
    removed = await _cleanup_stale_local_dispatch(srv)
    assert removed == 1, f"Expected 1 removed, got {removed}"
    assert "stuck-session" not in srv.local_dispatch_records


@pytest.mark.asyncio
async def test_watchdog_does_not_release_recently_progressed_record():
    """AC4: A record with progress advancing past the timeout is NOT released."""
    from proxy.router_helpers import (
        _cleanup_stale_local_dispatch,
    )

    srv = _make_srv()
    # Started 200s ago but had progress 10s ago
    srv.local_dispatch_records["progressing-session"] = {
        "backend": "local",
        "started_at": time.monotonic() - 200,
        "active": True,
        "expires_at": time.monotonic() - 200 + 1500,
        "model_name": "test-model",
        "last_progress_ts": time.monotonic() - 10,  # recent progress
    }

    removed = await _cleanup_stale_local_dispatch(srv)
    assert removed == 0, "A progressing record must not be released"
    assert "progressing-session" in srv.local_dispatch_records


@pytest.mark.asyncio
async def test_watchdog_releases_expired_stuck_record_via_cleanup():
    """AC1 (cleanup integration): A stuck record past the lease timeout
    is cleaned up by the watchdog during the periodic cleanup loop."""
    from proxy.router_helpers import (
        _cleanup_stale_local_dispatch,
    )

    srv = _make_srv()
    # The record's expires_at is NOW in the past (stuck for 200s, lease 30s)
    srv.local_dispatch_records["stuck-session"] = {
        "backend": "local",
        "started_at": time.monotonic() - 200,
        "active": True,
        "expires_at": time.monotonic() - 35,  # expired 5 seconds ago
        "model_name": "test-model",
        "last_progress": 0,
        "last_progress_ts": time.monotonic() - 200,
    }

    # Mock _query_slot_processing to return False (slot not processing)
    # so cleanup proceeds with orphan_clean
    import proxy.router_helpers as rh
    orig_query = rh._query_slot_processing

    async def fake_query(*args, **kwargs):
        return False

    rh._query_slot_processing = fake_query
    try:
        removed = await _cleanup_stale_local_dispatch(srv)
        assert removed == 1, f"Stuck record should be cleaned up, got {removed}"
        assert "stuck-session" not in srv.local_dispatch_records
    finally:
        rh._query_slot_processing = orig_query


# ═══════════════════════════════════════════════════════════════════════════════
# Max-prefill ceiling
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_max_prefill_ceiling_releases_stuck_record():
    """AC3: A record exceeding max-prefill ceiling is released even with progress."""
    from proxy.router_helpers import (
        _cleanup_stale_local_dispatch,
    )

    srv = _make_srv()
    # Started 1000s ago (> 900s max prefilled), has had progress
    srv.local_dispatch_records["over-prefill"] = {
        "backend": "local",
        "started_at": time.monotonic() - 1000,
        "active": True,
        "expires_at": time.monotonic() - 35,  # expired
        "model_name": "test-model",
        "last_progress": 500,  # has had progress
        "last_progress_ts": time.monotonic() - 1000,  # but very old
    }

    import proxy.router_helpers as rh
    orig_query = rh._query_slot_processing

    async def fake_query(*args, **kwargs):
        return False

    rh._query_slot_processing = fake_query
    try:
        removed = await _cleanup_stale_local_dispatch(srv)
        assert removed == 1, f"Over-prefill record should be cleaned up, got {removed}"
        assert "over-prefill" not in srv.local_dispatch_records
    finally:
        rh._query_slot_processing = orig_query


@pytest.mark.asyncio
async def test_within_max_prefill_not_released():
    """AC3: A record within the max-prefill ceiling is NOT released."""
    from proxy.router_helpers import (
        _cleanup_stale_local_dispatch,
    )

    srv = _make_srv()
    # Started 100s ago (< 900s ceiling), lease still valid but has recent
    # progress 90s ago (within the 180s no-progress window).
    srv.local_dispatch_records["within-ceiling"] = {
        "backend": "local",
        "started_at": time.monotonic() - 100,
        "active": True,
        "expires_at": time.monotonic() + 100,  # still valid
        "model_name": "test-model",
        "last_progress": 100,
        "last_progress_ts": time.monotonic() - 90,  # 90s ago, within ceiling
    }

    import proxy.router_helpers as rh
    orig_query = rh._query_slot_processing

    async def fake_query(*args, **kwargs):
        return False

    rh._query_slot_processing = fake_query
    try:
        removed = await _cleanup_stale_local_dispatch(srv)
        assert removed == 0, f"Within-ceiling record should NOT be cleaned up, got {removed}"
        assert "within-ceiling" in srv.local_dispatch_records
    finally:
        rh._query_slot_processing = orig_query


# ═══════════════════════════════════════════════════════════════════════════════
# Lease extension: progress advance OR liveness (LP-0MUXQ5QL40027VZ4)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_extend_lease_on_liveness_signal():
    """LP-0MUXQ5QL40027VZ4 + LP-0MXQ2WW6F002HIPI AC1: liveness extends the
    lease (``expires_at``) and preserves the numeric progress baseline, but
    is NOT progress.

    llama.cpp b8782 reports no numeric prefill progress but still exposes
    ``is_processing``. A slot that is alive with no progress advance extends
    the lease (the prefill is genuinely running), but ``last_progress_ts``
    is left untouched, so the no-progress watchdog still releases a
    liveness-only record at the configured timeout. The numeric baseline
    passed in by the caller is preserved, never overwritten with ``None``.
    """
    from proxy.router_helpers import _extend_lease_during_prefill

    srv = _make_srv()
    initial_expires = time.monotonic() + 30
    stale_clock = time.monotonic() - 500.0
    srv.local_dispatch_records["test-session"] = {
        "backend": "local",
        "started_at": time.monotonic(),
        "active": True,
        "expires_at": initial_expires,
        "model_name": "test-model",
        "last_progress": 100,
        "last_progress_ts": stale_clock,
    }

    # _query_prefill_progress returns progress=None, alive=True (liveness,
    # no numeric progress advance) — the deployed b8782 shape.
    import proxy.router_helpers as rh
    orig_query = rh._query_prefill_progress

    async def fake_query(*args, **kwargs):
        return None, True  # alive but no numeric progress

    rh._query_prefill_progress = fake_query
    try:
        last_progress, extended = await _extend_lease_during_prefill(
            srv,
            "test-session",
            endpoint=None,
            llama_port=8080,
            model_name="test-model",
            slot_id=0,
            last_progress=100,
        )
        assert extended is True, (
            f"Lease SHOULD be extended on liveness (got extended={extended})"
        )
        assert last_progress == 100, "numeric baseline should be preserved"
        record = srv.local_dispatch_records["test-session"]
        assert record["expires_at"] > initial_expires, "expires_at should move out"
        assert record["last_progress_ts"] == stale_clock, (
            "liveness must NOT refresh the watchdog's no-progress clock "
            "(LP-0MXQ2WW6F002HIPI)"
        )
    finally:
        rh._query_prefill_progress = orig_query


@pytest.mark.asyncio
async def test_extend_lease_on_progress_advance():
    """AC2: A genuine progress advance STILL extends the lease (no regression)."""
    from proxy.router_helpers import _extend_lease_during_prefill

    srv = _make_srv()
    initial_expires = time.monotonic() + 30
    stale_clock = time.monotonic() - 500.0
    srv.local_dispatch_records["test-session"] = {
        "backend": "local",
        "started_at": time.monotonic(),
        "active": True,
        "expires_at": initial_expires,
        "model_name": "test-model",
        "last_progress": 100,
        "last_progress_ts": stale_clock,
    }

    import proxy.router_helpers as rh
    orig_query = rh._query_prefill_progress

    async def fake_query(*args, **kwargs):
        return 150, True  # progress advanced from 100 -> 150

    rh._query_prefill_progress = fake_query
    try:
        last_progress, extended = await _extend_lease_during_prefill(
            srv,
            "test-session",
            endpoint=None,
            llama_port=8080,
            model_name="test-model",
            slot_id=0,
            last_progress=100,
        )
        assert extended is True, (
            f"Lease SHOULD be extended on progress advance (got extended={extended})"
        )
        assert last_progress == 150, "last_progress should advance to 150"
        # The expires_at should have been pushed out by the buffer
        assert srv.local_dispatch_records["test-session"]["expires_at"] > initial_expires
        # LP-0MXQ2WW6F002HIPI AC2: a genuine numeric progress advance is the
        # evidence that refreshes the no-progress clock.
        assert srv.local_dispatch_records["test-session"]["last_progress_ts"] > stale_clock, (
            "measured progress must refresh the no-progress clock"
        )
    finally:
        rh._query_prefill_progress = orig_query


@pytest.mark.asyncio
async def test_extend_lease_no_progress_no_alive():
    """AC2: No progress AND not alive — lease is not extended (unchanged)."""
    from proxy.router_helpers import _extend_lease_during_prefill

    srv = _make_srv()
    srv.local_dispatch_records["test-session"] = {
        "backend": "local",
        "started_at": time.monotonic(),
        "active": True,
        "expires_at": time.monotonic() + 30,
        "model_name": "test-model",
        "last_progress": 100,
    }

    import proxy.router_helpers as rh
    orig_query = rh._query_prefill_progress

    async def fake_query(*args, **kwargs):
        return None, False  # neither progress nor alive

    rh._query_prefill_progress = fake_query
    try:
        last_progress, extended = await _extend_lease_during_prefill(
            srv,
            "test-session",
            endpoint=None,
            llama_port=8080,
            model_name="test-model",
            slot_id=0,
            last_progress=100,
        )
        assert extended is False
        assert last_progress == 100
    finally:
        rh._query_prefill_progress = orig_query


# ═══════════════════════════════════════════════════════════════════════════════
# Integration: watchdog prevents wedge in cleanup loop
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_cleanup_loop_frees_slot_for_blocked_session():
    """AC3 (integration): The cleanup loop releases a stuck lease so a
    blocked session can acquire."""
    from proxy.router_helpers import (
        _cleanup_stale_local_dispatch,
        _try_acquire_local_dispatch,
    )

    srv = _make_srv()

    # Session A: stuck, no progress, past the timeout. Its lease is still
    # nominally valid (expires_at in the future) — the watchdog is the only
    # thing that can free it.
    srv.local_dispatch_records["stuck-a"] = {
        "backend": "local",
        "started_at": time.monotonic() - 250,
        "active": True,
        "expires_at": time.monotonic() + 1000,  # adaptive lease, still valid
        "model_name": "test-model",
        "last_progress": 0,
        "last_progress_ts": time.monotonic() - 250,
    }

    # Sanity: the stuck record is present before cleanup.
    assert "stuck-a" in srv.local_dispatch_records

    import proxy.router_helpers as rh
    orig_query = rh._query_slot_processing

    async def fake_query(*args, **kwargs):
        return False  # stuck session's slot not processing

    rh._query_slot_processing = fake_query
    try:
        removed = await _cleanup_stale_local_dispatch(srv)
        assert removed >= 1, f"Stuck record should be removed, got {removed}"
        assert "stuck-a" not in srv.local_dispatch_records

        # Now waiting-b should be able to acquire
        acquired, owner, active_count, retry_after = await _try_acquire_local_dispatch(
            srv,
            max_local=3,
            session_key="waiting-b",
            backend="local",
            model_name="test-model",
        )
        assert acquired is True, f"Waiting session should acquire after cleanup, got acquired={acquired}"
    finally:
        rh._query_slot_processing = orig_query


@pytest.mark.asyncio
async def test_multiple_stuck_sessions_cleared():
    """AC1: Multiple stuck sessions are all cleaned up."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = _make_srv()
    for i in range(5):
        srv.local_dispatch_records[f"stuck-{i}"] = {
            "backend": "local",
            "started_at": time.monotonic() - (200 + i * 10),
            "active": True,
            "expires_at": time.monotonic() - 40,
            "model_name": "test-model",
            "last_progress": 0,
            "last_progress_ts": time.monotonic() - (200 + i * 10),
        }

    import proxy.router_helpers as rh
    orig_query = rh._query_slot_processing

    async def fake_query(*args, **kwargs):
        return False

    rh._query_slot_processing = fake_query
    try:
        removed = await _cleanup_stale_local_dispatch(srv)
        assert removed == 5, f"Expected 5 removed, got {removed}"
        assert len(srv.local_dispatch_records) == 0
    finally:
        rh._query_slot_processing = orig_query


# ═══════════════════════════════════════════════════════════════════════════════
# Edge cases
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_watchdog_respects_config_zero_timeout():
    """Edge case: Setting no-progress timeout to 0 disables the watchdog."""
    from proxy.router_helpers import _get_no_progress_timeout_seconds

    srv = _make_srv({"local_dispatch_no_progress_timeout_seconds": 0})
    timeout = _get_no_progress_timeout_seconds(srv)
    assert timeout == 0.0, "Zero timeout should disable the watchdog"


@pytest.mark.asyncio
async def test_watchdog_respects_config_zero_max_prefill():
    """Edge case: Setting max-prefill to 0 disables the ceiling."""
    from proxy.router_helpers import _get_max_prefill_seconds

    srv = _make_srv({"local_dispatch_max_prefill_seconds": 0})
    timeout = _get_max_prefill_seconds(srv)
    assert timeout == 0.0, "Zero max-prefill should disable the ceiling"


@pytest.mark.asyncio
async def test_no_progress_record_missing_last_progress_ts():
    """Edge case: Legacy records without ``last_progress_ts`` are not
    watchdog-released; they fall through to the expiry/orphan-cleanup path."""
    from proxy.router_helpers import (
        _cleanup_stale_local_dispatch,
    )

    srv = _make_srv()
    # Record from old code path — no last_progress_ts key at all
    srv.local_dispatch_records["legacy-session"] = {
        "backend": "local",
        "started_at": time.monotonic() - 250,
        "active": True,
        "expires_at": time.monotonic() - 40,
        "model_name": "test-model",
        # No last_progress_ts — legacy record
    }

    import proxy.router_helpers as rh
    orig_query = rh._query_slot_processing

    async def fake_query(*args, **kwargs):
        return False

    rh._query_slot_processing = fake_query
    try:
        removed = await _cleanup_stale_local_dispatch(srv)
        # No last_progress_ts -> watchdog abstains; the expired active record
        # is orphan-cleaned by the pre-existing slot-verification path.
        assert removed == 1
        assert "legacy-session" not in srv.local_dispatch_records
        warnings = [
            call for call in srv.logger.warning.call_args_list
            if "reason=orphan_cleanup" in str(call)
        ]
        assert len(warnings) == 1
    finally:
        rh._query_slot_processing = orig_query


# ═══════════════════════════════════════════════════════════════════════════════
# Backend-start gate: never release a dispatch the backend has not started
#
# GREEN rows for LP-0MX91FB4U003EV5J (parent LP-0MWM0CR18001SB1U), built on the
# RED rows LP-0MX91F2A8008TILN pinned. The pre-fix watchdog charges backend
# queue time as prefill time: a dispatch waiting behind another session's
# prefill is aborted by the ETA/deadline cuts without the backend ever starting
# its task. These rows pin the contract the fix implements:
#
#   * while the target slot is busy with a DIFFERENT backend task (or the
#     admission view has no free slot) the dispatch is NOT started, and the
#     prefill-attrition cuts are suppressed for the queue-wait budget;
#   * when the budget expires the dispatch is released with its own countable
#     reason (``prefill_queue_wait_exceeded``) and the measured queue wait on
#     the release line;
#   * a record whose slot evidence is indeterminate fails CLOSED (treated as
#     not started, held) rather than being counted as started-and-stalled.
# ═══════════════════════════════════════════════════════════════════════════════


def _publish_slot_snapshot(monkeypatch, slots, *, age: float = 0.0) -> None:
    """Publish a cached ``/slots`` snapshot for the backend-start predicate.

    The predicate is occupancy-derived and reads only the already-cached
    snapshot (``observability.slot_task_id_from_cache``) — never a new upstream
    call. Publishing it here is the only evidence input the gate consumes.
    """
    from proxy import observability

    monkeypatch.setattr(
        observability, "_last_slot_details_cache", [dict(s) for s in slots], raising=False
    )
    monkeypatch.setattr(
        observability, "_last_slot_details_at", time.monotonic() - age, raising=False
    )


def _never_started_record(*, elapsed: float = 30.0, slot_id: int | None = 0, **overrides) -> dict:
    """A dispatch record the backend has not started, with no measured progress."""
    now = time.monotonic()
    record = {
        "backend": "local",
        "endpoint": "local",
        "active": True,
        "first_byte_seen": False,
        "started_at": now - elapsed,
        "expires_at": now + 1000.0,
        "last_progress": 0,
        "last_progress_ts": now - elapsed,
        "slot_id": slot_id,
        "llama_task_id": None,
        "eta_prefill_s": None,
        "estimated_tokens": 1000,
        "new_tokens": 0,
        "model_name": "test-model",
    }
    record.update(overrides)
    return record


@pytest.mark.asyncio
async def test_queue_wait_budget_config_is_logged_and_configurable():
    """The gate's logged knob exists, defaults to 45 s, and is configurable.

    The diagnosis decision (LP-0MX91ERJL0002ER9 § 6) fixes the default at
    45 s: above ``contention_queue_max_wait_seconds`` (30 s) and below every
    prefill cut. ``0`` disables the gate and restores today's decision.
    """
    from proxy.router_helpers import _get_queue_wait_budget_seconds

    assert _get_queue_wait_budget_seconds(_make_srv()) == 45.0
    assert (
        _get_queue_wait_budget_seconds(
            _make_srv({"local_dispatch_queue_wait_budget_seconds": 60})
        )
        == 60.0
    )
    assert (
        _get_queue_wait_budget_seconds(
            _make_srv({"local_dispatch_queue_wait_budget_seconds": 0})
        )
        == 0.0
    )


@pytest.mark.asyncio
async def test_never_started_record_is_not_released_by_prefill_cuts(monkeypatch):
    """A not-started dispatch is held while the budget is unexpired.

    The target slot is occupied by a DIFFERENT backend ``id_task`` (4242), so
    this dispatch has not reached the GPU. Its no-progress clock would fire
    ``prefill_stalled`` without the gate (30 s > the 20 s timeout used here),
    but the queue-wait budget (45 s) is unexpired — the wait is not a failure.
    """
    from proxy.router_helpers import _watchdog_release_reason

    srv = _make_srv({"local_dispatch_no_progress_timeout_seconds": 20})
    _publish_slot_snapshot(
        monkeypatch, [{"slot_id": 0, "id_task": 4242, "is_processing": True}]
    )
    record = _never_started_record(elapsed=30.0, slot_id=0)

    assert _watchdog_release_reason(srv, record) is None, (
        "a dispatch the backend has not started must not be released by "
        "prefill_eta_exceeded/prefill_stalled while its queue-wait budget is "
        "unexpired"
    )


@pytest.mark.asyncio
async def test_never_started_record_released_on_queue_wait_budget_expiry(
    monkeypatch, caplog
):
    """Budget expiry is the only release, with the distinct token + wait.

    Elapsed (60 s) exceeds the 45 s budget, so the dispatch IS released — but
    with ``prefill_queue_wait_exceeded`` (not the blind ``prefill_stalled``),
    and both log lines carry the measured queue wait.
    """
    import logging

    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = _make_srv({"local_dispatch_no_progress_timeout_seconds": 20})
    srv.logger = logging.getLogger("llama-proxy")
    _publish_slot_snapshot(
        monkeypatch, [{"slot_id": 0, "id_task": 4242, "is_processing": True}]
    )

    srv.local_dispatch_records["never-started"] = _never_started_record(
        elapsed=60.0, slot_id=0
    )

    with caplog.at_level(logging.DEBUG, logger="llama-proxy"):
        removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 1
    messages = [record.getMessage() for record in caplog.records]
    releases = [m for m in messages if m.startswith("lease_released")]
    evictions = [m for m in messages if m.startswith("local_eviction_after_acceptance")]
    assert len(releases) == 1
    assert "reason=prefill_queue_wait_exceeded" in releases[0]
    assert "queue_wait_s=" in releases[0], (
        "the release line must carry the measured queue wait beside the token"
    )
    assert len(evictions) == 1
    assert "reason=prefill_queue_wait_exceeded" in evictions[0]
    assert "queue_wait_s=" in evictions[0]


@pytest.mark.asyncio
async def test_progress_blind_record_fails_closed_until_the_budget_expires(
    monkeypatch,
):
    """Indeterminate slot evidence is not evidence of a started prefill.

    With no cached ``/slots`` sample the slot is indeterminate: the record must
    be treated as not started (held) while the budget is unexpired, and
    released by the queue-wait reason — not counted as started-and-stalled —
    once it does expire.
    """
    from proxy.router_helpers import _watchdog_release_reason

    srv = _make_srv({"local_dispatch_no_progress_timeout_seconds": 20})
    _publish_slot_snapshot(monkeypatch, [])  # no successful /slots sample

    held = _never_started_record(elapsed=30.0, slot_id=None)
    assert _watchdog_release_reason(srv, held) is None, (
        "indeterminate slot evidence must fail closed (be treated as not "
        "started and held), never as a started-and-stalled prefill"
    )

    expired = _never_started_record(elapsed=60.0, slot_id=None)
    assert _watchdog_release_reason(srv, expired) == "prefill_queue_wait_exceeded"


@pytest.mark.asyncio
async def test_started_wedged_backend_still_hits_the_max_prefill_ceiling():
    """AC3: the hard lifetime backstop stays armed with the gate active.

    A dispatch the backend DID start (measured progress) that then wedges far
    past the 900 s lifetime ceiling is still released as
    ``prefill_max_exceeded`` — the gate only holds *not-started* dispatches, so
    a genuinely wedged prefill is never protected from the hard backstop.
    """
    from proxy.router_helpers import _watchdog_release_reason

    srv = _make_srv()
    now = time.monotonic()
    # Started (measured progress, liveness fresh) but 1000 s old: over the
    # 900 s lifetime ceiling, and not stalled within the 180 s window.
    record = _never_started_record(
        elapsed=1000.0,
        slot_id=0,
        last_progress=500,
        last_progress_ts=now - 10.0,
    )

    assert _get_queue_wait_budget(srv) == 45.0, "the gate must stay armed"
    assert _watchdog_release_reason(srv, record) == "prefill_max_exceeded"


@pytest.mark.asyncio
async def test_kill_switch_restores_the_pre_change_decision():
    """AC4: ``local_dispatch_queue_wait_budget_seconds: 0`` restores today.

    With the kill switch set, the SAME not-started record the gate would hold
    (or release as ``prefill_queue_wait_exceeded``) is decided exactly as
    before: the stale no-progress clock fires ``prefill_stalled`` at the
    existing timeout, and the budget plays no part.
    """
    from proxy.router_helpers import _get_queue_wait_budget_seconds, _watchdog_release_reason

    srv = _make_srv(
        {
            "local_dispatch_no_progress_timeout_seconds": 20,
            "local_dispatch_queue_wait_budget_seconds": 0,
        }
    )
    assert _get_queue_wait_budget_seconds(srv) == 0.0

    # Same shape as the held/expired rows above: not started, 60 s elapsed.
    record = _never_started_record(elapsed=60.0, slot_id=0)

    assert _watchdog_release_reason(srv, record) == "prefill_stalled", (
        "the kill switch must restore the pre-change reason and timing"
    )


def _get_queue_wait_budget(srv) -> float:
    """Thin local alias so the AC3/AC4 rows read without re-importing."""
    from proxy.router_helpers import _get_queue_wait_budget_seconds

    return _get_queue_wait_budget_seconds(srv)
