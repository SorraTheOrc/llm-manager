"""Regression tests for LP-0MXQ2SL950013TS5 (parent LP-0MXQ2S74L0063ED9 AC3).

Do not extend finished-stream leases on ``recent_progress``: the cleanup
sweep's phase-3 fail-closed extension (``lease_verified_active
reason=recent_progress``, LP-0MVIQ0FJC000YLX0) must only preserve a
*live* generating stream. A finished turn's ``last_progress_ts`` stays
fresh, so without the ``streaming_dispatch_tokens`` guard a record with a
leaked credit is extended every sweep for the whole no-progress window and
only released by ``decode_stalled`` — a watchdog for a supposedly
still-generating stream, not a normal completion path.

AC coverage:

- AC1: a completed local turn does not lead to
  ``lease_verified_active reason=recent_progress`` extensions or a
  ``decode_stalled`` release.
- AC2: a genuinely generating stream with recent progress still survives
  an inconclusive ``/slots`` probe exactly as today.
- AC3: these tests cover finished-terminal record retirement and
  live-stream preservation.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


def _make_srv(records: dict | None = None) -> SimpleNamespace:
    """Minimal server state for ``_cleanup_stale_local_dispatch`` tests."""
    return SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 30}},
        local_active_queries=1,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records=records if records is not None else {},
        local_dispatch_records_lock=asyncio.Lock(),
        logger=MagicMock(),
    )


class _FakeStreamCM:
    """Upstream stream context manager that records ``__aexit__`` calls."""

    def __init__(self):
        self.exits = 0

    async def __aexit__(self, *args):
        self.exits += 1


def _expired_active_record(**overrides) -> dict:
    """An expired active record whose progress clock is still fresh — the
    shape the phase-3 ``recent_progress`` fail-closed extension acts on.

    Production shape (LP-0MWNHBFN6000GH2J): every record created by
    ``_try_acquire_local_dispatch`` / ``_increment_local_active_queries``
    carries ``dispatch_credits`` and ``streaming_dispatch_tokens``.
    ``started_at`` is recent so the phase-1 watchdog does not release the
    record before phase 3 sees it."""
    now = time.monotonic()
    record = {
        "backend": "local",
        "started_at": now - 10,
        "active": True,
        "expires_at": 0.0,  # expired — phase-3 candidate
        "last_progress_ts": now,  # fresh — a finished turn's clock stays fresh
        "model_name": "Qwen3",
        "dispatch_token": 1,
        "dispatch_credits": [1],
        # Streaming until the terminal chunk is seen (LP-0MWNHBFN6000GH2J).
        "streaming_dispatch_tokens": [1],
    }
    record.update(overrides)
    return record


def _log_lines(mock: MagicMock) -> list[str]:
    return [str(call) for call in mock.method_calls]


def _verified_active_infos(srv) -> list[str]:
    return [
        str(call)
        for call in srv.logger.info.call_args_list
        if "lease_verified_active" in str(call)
    ]


# ---------------------------------------------------------------------------
# AC1/AC3 — finished-terminal record retirement
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_finished_stream_record_is_not_extended_by_recent_progress(
    monkeypatch,
):
    """AC1/AC3: a record whose dispatch token has already processed its
    terminal chunk (empty ``streaming_dispatch_tokens``) with a fresh
    ``last_progress_ts`` and an inconclusive ``/slots`` probe must NOT be
    extended by ``lease_verified_active reason=recent_progress``. It is
    released promptly through the phase-3 orphan path instead of being held
    through the no-progress window until ``decode_stalled`` fires."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    stream_cm = _FakeStreamCM()
    srv = _make_srv(records={
        "sess-finished": _expired_active_record(
            first_byte_seen=True,  # a completed served turn
            streaming_dispatch_tokens=[],  # terminal chunk already processed
            stream_cm=stream_cm,
        ),
    })
    # Probe inconclusive: the finished stream's slot is idle, so it is not
    # reported as processing (and never reaches the ``alive`` branch).
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(return_value=False),
    )
    monkeypatch.setattr(
        "proxy.session._free_slot_assignment", lambda *a, **k: None
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 1, "Finished-stream record must be released promptly"
    assert "sess-finished" not in srv.local_dispatch_records, (
        "Finished-stream record must not linger in the registry"
    )
    # AC1: no fail-closed extension for a finished turn.
    assert not _verified_active_infos(srv), (
        "A finished turn must not be extended via lease_verified_active"
    )
    # AC1: no decode_stalled watchdog release — the prompt orphan-path
    # release happens long before the no-progress window could fire.
    all_logs = _log_lines(srv.logger)
    assert not any("decode_stalled" in line for line in all_logs), (
        "A completed turn must not end as decode_stalled"
    )
    # The prompt release went through the orphan path (stream cancelled,
    # lease released).
    assert any(
        "reason=orphan_cleanup" in line for line in all_logs
    ), "Expected the prompt orphan-path release"
    assert stream_cm.exits == 1, "Upstream stream must be cancelled on release"
    # The leaked credit is returned to the counter.
    assert srv.local_active_queries == 0


@pytest.mark.asyncio
async def test_finished_stream_record_without_marker_is_not_extended(
    monkeypatch,
):
    """AC1/AC3: a record that carries no ``streaming_dispatch_tokens``
    marker cannot evidence live generation, so ``recent_progress`` must not
    extend it either — it is released promptly like the finished-terminal
    record above."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    record = _expired_active_record(first_byte_seen=True)
    del record["streaming_dispatch_tokens"]  # legacy / unmarked shape
    srv = _make_srv(records={"sess-unmarked": record})
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(side_effect=TimeoutError("slots query timed out")),
    )
    monkeypatch.setattr(
        "proxy.session._free_slot_assignment", lambda *a, **k: None
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 1, "Unmarked record must not be extended by recent_progress"
    assert "sess-unmarked" not in srv.local_dispatch_records
    assert not _verified_active_infos(srv)


# ---------------------------------------------------------------------------
# AC2/AC3 — live-stream preservation (unchanged behaviour)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_stream_record_is_still_extended_by_recent_progress(
    monkeypatch,
):
    """AC2/AC3: a genuinely generating stream (non-empty
    ``streaming_dispatch_tokens``) with recent progress survives an
    inconclusive ``/slots`` probe exactly as today — the lease is extended
    and the record is preserved."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = _make_srv(records={
        "sess-live": _expired_active_record(streaming_dispatch_tokens=[1]),
    })
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(side_effect=TimeoutError("slots query timed out")),
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 0, "Live generating stream must not be orphan-cleaned"
    assert "sess-live" in srv.local_dispatch_records
    record = srv.local_dispatch_records["sess-live"]
    assert record["expires_at"] > time.monotonic(), (
        "Live-stream lease must be extended past the present"
    )
    infos = _verified_active_infos(srv)
    assert len(infos) == 1 and "reason=recent_progress" in infos[0]
    # Counter consistency: no credit was released.
    assert srv.local_active_queries == 1


@pytest.mark.asyncio
async def test_partially_finished_record_with_live_token_is_extended(
    monkeypatch,
):
    """AC2/AC3: a shared record where one dispatch has reached its terminal
    chunk but a sibling dispatch is still streaming keeps its lease — only
    a record with NO live streaming token retires early."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = _make_srv(records={
        "sess-shared": _expired_active_record(
            dispatch_token=2,
            dispatch_credits=[1, 2],
            # Token 1's response finished; token 2 is still generating.
            streaming_dispatch_tokens=[2],
        ),
    })
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(return_value=False),
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 0, "A record with a live streaming token must be preserved"
    assert "sess-shared" in srv.local_dispatch_records
    record = srv.local_dispatch_records["sess-shared"]
    assert record["expires_at"] > time.monotonic()
    infos = _verified_active_infos(srv)
    assert len(infos) == 1 and "reason=recent_progress" in infos[0]
