"""Regression guards for the stale-snapshot residual (LP-0MXBECNIA005Z6O7).

Parent LP-0MX5CMQY1005FDLM AC3. The archived-window attribution
(LP-0MXBECM5500583EP) settled the dominant ``stale_view`` mechanism:

- **attribution class pinned: ``refresh_stalled``** (1,045 of 1,257 stale_view
  decisions, 83.1 %; 804 in the 10-60 s age band and 241 older than 60 s),
  plus the deliberate ``ttl_ceiling`` band (188, 15.0 %). The
  ``slots_child_port_unavailable`` hypothesis was zero and the capture-side
  ``no_prior_measurement`` residual hit zero in the 2026-12-10 window, so
  **Guard B is not implemented** (no speculative capture test is added).

Guard A — refresh robustness (red-first)
----------------------------------------
The broadcast refresh loop polls ``/slots`` with a 5 s timeout and then sleeps
1 s before the next attempt, while the residency snapshot's trust ceiling is
also 5 s (``RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS``). A single poll timeout
therefore leaves the snapshot ageing past the ceiling even when a successful
fetch is obtainable on the next attempt — the ``refresh_stalled`` class.

``test_one_slots_poll_timeout_refreshes_within_the_ceiling`` drives one poll
timeout followed by a successful poll with a frozen monotonic clock and
synthetic slots. It asserts the snapshot stamp advances on the following
attempt *within* the ceiling (so a decision after the timeout is not served a
stale snapshot while a successful fetch is obtainable).

This behaviour lands in the fix child LP-0MXBECO6U003HK6O, so the test
originally carried ``xfail(strict=True)`` naming that child (the suite stayed
green while the red witness was recorded, and the strict marker turned XPASS
as soon as the fix landed). The fix landed in LP-0MXBECO6U003HK6O (Option 2,
budget-aware refresh poll timeout): the broadcast loop now bounds each
``/slots`` attempt's timeout to half the remaining residency freshness budget
(``observability._slots_poll_attempt_timeout``), so one timed-out poll can no
longer consume the whole ceiling. The marker has been removed and the red→
green transition is recorded on the fix item. Do not weaken the assertion to
keep it green.

Guard A — never fabricate a measurement (green pre- and post-change)
--------------------------------------------------------------------
``test_aged_snapshot_never_yields_a_measured_ratio`` asserts an aged snapshot
is never converted into a numeric ``reuse_ratio`` on the ``measured`` rung:
the decision stays ``residency_source=unknown`` /
``measurement=unavailable:stale_view`` with ``reuse_ratio=none``.

Determinism: every guard uses a frozen clock and synthetic slot snapshots — no
sleeps, no real HTTP/``/slots`` calls, no wall-clock timing.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import proxy.observability as observability
import proxy.provider as provider
import proxy.session as session_registry
import pytest
from proxy.residency import (
    RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS,
    get_residency_view,
)

MODEL = "Qwen3"
SESSION = "sess-a"
EST_TOKENS = 49_103
COLD_THRESHOLD = 25_000

#: Frozen monotonic instant: stamps are installed relative to it so ages are
#: exact and no guard ever reads the wall clock.
FROZEN = 1_000_000.0

#: The attribution class this module pins (from the classifier vocabulary in
#: ``.pi/skills/proxy-usage-analysis/scripts/attribute_residency_residuals.py``).
ATTRIBUTION_CLASS = "refresh_stalled"

#: The fix child that turns the red-first refresh guard green.
FIX_CHILD = "LP-0MXBECO6U003HK6O"


class _ALock:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


def _slot(slot_id: int, context_tokens: int | None) -> dict:
    return {
        "slot_id": slot_id,
        "is_processing": True,
        "n_decoded": None,
        "context_tokens": context_tokens,
        # LP-0MXUAJQS60060IO4: the residency ladder measures the cached
        # prefix; the fixtures supply the same value as the resident prefix.
        "cached_prefix_tokens": context_tokens,
    }


@pytest.fixture(autouse=True)
def _reset_state():
    """Isolate the snapshot cache, stamp, refresh outcome and ownership map."""
    observability._last_slot_details_cache[:] = []
    observability._last_slot_details_at = 0.0
    observability.reset_slots_refresh_outcome()
    observability.reset_slots_poll_cache()
    observability.reset_slots_snapshot_state()
    session_registry._slot_owners.clear()
    session_registry._slot_last_tenant.clear()
    yield
    observability._last_slot_details_cache[:] = []
    observability._last_slot_details_at = 0.0
    observability.reset_slots_refresh_outcome()
    observability.reset_slots_poll_cache()
    observability.reset_slots_snapshot_state()
    session_registry._slot_owners.clear()
    session_registry._slot_last_tenant.clear()


@pytest.fixture
def frozen_clock(monkeypatch):
    """Freeze ``time.monotonic`` at :data:`FROZEN` and return a mutable clock."""
    clock = {"now": FROZEN}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])
    return clock


@pytest.mark.asyncio
async def test_one_slots_poll_timeout_refreshes_within_the_ceiling(
    frozen_clock, monkeypatch
):
    """After one ``/slots`` poll timeout the stamp advances within the ceiling.

    Pins attribution class ``refresh_stalled``. The snapshot is fresh at
    ``FROZEN``; the first poll attempt times out (consuming its timeout
    budget on the frozen clock) and the following attempt succeeds. The
    snapshot must not have aged past ``RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS``
    between the old stamp and the refreshed one, so a decision served after
    the timeout is never given a stale view while a successful fetch is
    obtainable.
    """
    clock = frozen_clock
    initial_stamp = clock["now"]
    observability._last_slot_details_cache[:] = [_slot(0, EST_TOKENS)]
    observability._last_slot_details_at = initial_stamp

    srv = SimpleNamespace(
        config={"server": {"llama_server_port": 8080}},
        current_model=MODEL,
        request_counts={},
        token_counts={"total_sent": 0, "total_recv": 0},
        counts_lock=_ALock(),
        token_lock=_ALock(),
        per_model_queries_lock=_ALock(),
        per_model_queries={},
        sse_clients=set(),
        periodic_broadcast_task=None,
        llama_process=MagicMock(pid=41395),
        logger=SimpleNamespace(
            warning=lambda *a, **k: None, debug=lambda *a, **k: None
        ),
    )

    poll_timeouts: list[float] = []

    async def fake_query_detail(port, timeout=5.0, model=None, **kwargs):
        poll_timeouts.append(float(timeout))
        # A timed-out poll consumes its full timeout budget on the frozen clock.
        clock["now"] += float(timeout)
        if len(poll_timeouts) == 1:
            status_out = kwargs.get("status_out")
            if isinstance(status_out, dict):
                status_out["reason"] = "timeout"
            return []
        return [_slot(0, EST_TOKENS)]

    sleep_calls = {"n": 0}

    async def fake_sleep(seconds):
        sleep_calls["n"] += 1
        if sleep_calls["n"] >= 3:
            raise asyncio.CancelledError()
        clock["now"] += float(seconds)

    import proxy.router_helpers as router_helpers

    with monkeypatch.context() as m:
        m.setattr(observability, "_srv", lambda: srv)
        m.setattr(
            observability,
            "query_llama_status",
            AsyncMock(return_value={"llama_server_running": True}),
        )
        m.setattr(router_helpers, "_resolve_local_slots_target", lambda *a, **k: (None, 8080))
        m.setattr(observability, "_query_slots_detail", fake_query_detail)
        m.setattr(observability, "_update_slot_progress_from_log", lambda: None)
        m.setattr(
            observability,
            "_enrich_slot_details_with_progress",
            lambda details, srv=None: None,
        )
        m.setattr(observability, "log_tail_clients", [])
        m.setattr(asyncio, "sleep", fake_sleep)
        await observability._periodic_broadcast_loop()

    assert len(poll_timeouts) >= 2, (
        "the refresh loop must attempt the /slots poll again after a timeout"
    )
    refreshed_stamp = observability._last_slot_details_at
    assert refreshed_stamp > initial_stamp, (
        "the successful poll on the following attempt must advance the snapshot "
        "stamp (not re-time-out or stay on the cached failure)"
    )
    age_gap = refreshed_stamp - initial_stamp
    assert age_gap <= RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS, (
        f"a single /slots poll timeout aged the snapshot {age_gap:.3f}s past "
        f"the {RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS:.1f}s ceiling before the next "
        f"successful refresh ({ATTRIBUTION_CLASS} guard; fix in {FIX_CHILD})"
    )
    view = get_residency_view(now=clock["now"])
    assert view.known is True
    assert observability.residency_refresh_outcome(now=clock["now"]) == "fresh"


def test_attempt_timeout_bounded_by_remaining_freshness_budget(frozen_clock):
    """The poll timeout is half the remaining freshness budget, capped.

    Pins the mechanics behind the refresh_stalled fix (LP-0MXBECO6U003HK6O):
    a fresh snapshot keeps a useful timeout, an ageing snapshot gets a shorter
    one so the next poll can land inside the ceiling, and a blown ceiling (or
    no snapshot at all) falls back to the full best-effort cap.
    """
    observability._last_slot_details_cache[:] = [_slot(0, EST_TOKENS)]
    # age 1.0 -> remaining 4.0 -> half = 2.0
    observability._last_slot_details_at = frozen_clock["now"] - 1.0
    assert observability._slots_poll_attempt_timeout() == pytest.approx(2.0)
    # age 2.5 -> remaining 2.5 -> half = 1.25
    observability._last_slot_details_at = frozen_clock["now"] - 2.5
    assert observability._slots_poll_attempt_timeout() == pytest.approx(1.25)
    # age 4.0 -> remaining 1.0 -> half = 0.5 (the floor)
    observability._last_slot_details_at = frozen_clock["now"] - 4.0
    assert observability._slots_poll_attempt_timeout() == pytest.approx(0.5)
    # age 4.6 -> remaining 0.4 is below the floor -> full best-effort cap
    observability._last_slot_details_at = frozen_clock["now"] - 4.6
    assert observability._slots_poll_attempt_timeout() == pytest.approx(5.0)
    # never sampled -> full best-effort cap
    observability._last_slot_details_cache[:] = []
    observability._last_slot_details_at = 0.0
    assert observability._slots_poll_attempt_timeout() == pytest.approx(5.0)


@pytest.mark.asyncio
async def test_failed_polls_decay_the_timeout_and_never_advance_the_stamp(
    frozen_clock, monkeypatch
):
    """A poll that keeps failing never fabricates freshness.

    Drives three loop iterations with a poll that always times out: the
    attempt timeouts shrink as the freshness budget drains (2.0 -> 0.5), the
    ceiling-blown fallback is the full 5.0 cap, the snapshot stamp never
    moves, and the view degrades to unknown rather than claiming a fresh
    measurement.
    """
    clock = frozen_clock
    initial_stamp = clock["now"]
    observability._last_slot_details_cache[:] = [_slot(0, EST_TOKENS)]
    observability._last_slot_details_at = initial_stamp

    srv = SimpleNamespace(
        config={"server": {"llama_server_port": 8080}},
        current_model=MODEL,
        request_counts={},
        token_counts={"total_sent": 0, "total_recv": 0},
        counts_lock=_ALock(),
        token_lock=_ALock(),
        per_model_queries_lock=_ALock(),
        per_model_queries={},
        sse_clients=set(),
        periodic_broadcast_task=None,
        llama_process=MagicMock(pid=41395),
        logger=SimpleNamespace(
            warning=lambda *a, **k: None, debug=lambda *a, **k: None
        ),
    )

    poll_timeouts: list[float] = []

    async def always_timeout(port, timeout=5.0, model=None, **kwargs):
        poll_timeouts.append(float(timeout))
        clock["now"] += float(timeout)
        status_out = kwargs.get("status_out")
        if isinstance(status_out, dict):
            status_out["reason"] = "timeout"
        return []

    sleep_calls = {"n": 0}

    async def fake_sleep(seconds):
        sleep_calls["n"] += 1
        if sleep_calls["n"] >= 4:
            raise asyncio.CancelledError()
        clock["now"] += float(seconds)

    import proxy.router_helpers as router_helpers

    with monkeypatch.context() as m:
        m.setattr(observability, "_srv", lambda: srv)
        m.setattr(
            observability,
            "query_llama_status",
            AsyncMock(return_value={"llama_server_running": True}),
        )
        m.setattr(
            router_helpers,
            "_resolve_local_slots_target",
            lambda *a, **k: (None, 8080),
        )
        m.setattr(observability, "_query_slots_detail", always_timeout)
        m.setattr(observability, "_update_slot_progress_from_log", lambda: None)
        m.setattr(
            observability,
            "_enrich_slot_details_with_progress",
            lambda details, srv=None: None,
        )
        m.setattr(observability, "log_tail_clients", [])
        m.setattr(asyncio, "sleep", fake_sleep)
        await observability._periodic_broadcast_loop()

    assert poll_timeouts == pytest.approx([2.0, 0.5, 5.0])
    assert observability._last_slot_details_at == initial_stamp, (
        "a failed poll must never advance the snapshot stamp"
    )
    assert observability.residency_refresh_outcome(now=clock["now"]) == "poll_timeout"
    assert get_residency_view(now=clock["now"]).known is False


def test_aged_snapshot_never_yields_a_measured_ratio(caplog, frozen_clock, monkeypatch):
    """An aged snapshot is never converted into a numeric measured ``reuse_ratio``.

    Pins the no-fabrication constraint: even though the synthetic snapshot
    carries a real-looking ``context_tokens`` for a slot the session owns, an
    aged stamp degrades the decision to ``residency_source=unknown`` /
    ``measurement=unavailable:stale_view`` with ``reuse_ratio=none`` — never
    to the ``measured`` rung.
    """
    observability._last_slot_details_cache[:] = [_slot(0, EST_TOKENS)]
    observability._last_slot_details_at = (
        frozen_clock["now"] - (RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS + 1.0)
    )
    session_registry._slot_owners.clear()
    session_registry._slot_owners[("", 0)] = "sess-other"

    monkeypatch.setattr(
        provider, "expected_cached_ratio", lambda *a, **k: 0.99
    )

    view = get_residency_view()
    assert view.known is False
    assert view.snapshot_age > RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = provider._should_skip_local(
            MODEL,
            SESSION,
            {"messages": []},
            COLD_THRESHOLD,
            estimated_tokens=EST_TOKENS,
            warm_cache_threshold=0,
            resident_prefix_min_ratio=0.5,
            unmeasured_cold_enabled=True,
            residency_view=view,
        )

    assert (skip, reason) == (True, provider.SKIP_REASON_UNMEASURED_COLD)
    line = next(
        record.getMessage()
        for record in caplog.records
        if "routing_resident_prefix" in record.getMessage()
    )
    assert "residency_source=unknown" in line
    assert "measurement=unavailable:stale_view" in line
    assert "measurement=measured " not in line
    ratio = re.search(r"\breuse_ratio=(\S+)", line)
    assert ratio is not None
    assert ratio.group(1) == "none", (
        "an aged snapshot must never be fabricated into a numeric reuse_ratio "
        f"(got reuse_ratio={ratio.group(1)})"
    )
