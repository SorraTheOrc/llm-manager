"""A dispatch that has served its first byte is never judged by the prefill clock.

LP-0MXKAD9MS0001MOM, from the 2026-12-12 incident
``herdr-1797070043-479323-23850``: a warm local turn (``eta_prefill_s=2.3``)
served its first byte after 480 ms and decoded 319 tokens at 24 t/s, then the
sweep released it at ``elapsed_s=14.4`` with ``reason=prefill_eta_exceeded`` —
past ``eta * local_prefill_eta_factor`` (4.6 s), which is a *prefill* bound that
a decoding dispatch can never satisfy. The release recorded the slot as
abandoned (``ttl_s=900``) and refused local for that session for 898 s.

Why the pre-existing exemptions did not help:

* ``_projected_prefill_completion_s`` needs numeric ``last_progress`` (the
  ``/slots``-derived *prefill* token count), which is never set during decode,
  so the conservative elapsed bound stayed in charge;
* ``last_progress_ts`` *was* fresh (``stalled_for_s=0.0`` — ``router.py``
  refreshes it on every forwarded data chunk), but the runaway-ETA cut does not
  consult it.

The contract these tests pin (work-item ACs 1-4):

1. a served record is never released by ``prefill_eta_exceeded``,
   ``prefill_stalled`` or ``prefill_max_exceeded``;
2. the served guard is narrow — an unserved record keeps every prefill cut;
3. a served dispatch that genuinely wedges (no forwarded chunk for
   ``local_dispatch_no_progress_timeout_seconds``) is still released, with the
   distinct reason ``decode_stalled``, and without the eviction / abandoned-slot
   bookkeeping that produced the 900 s drain;
4. an unserved release keeps that bookkeeping unchanged (control).
"""

from __future__ import annotations

import asyncio
import logging
import time

import pytest

from proxy import admission_events, observability, router_helpers

LOGGER_NAME = "llama-proxy"

#: Cached ``/slots`` snapshot: slot 0 is processing backend task 4242. Records
#: that pin this task id read as *started* dispatches, so the queue-wait gate
#: does not own them (LP-0MX91FB4U003EV5J).
_PROCESSING_SNAPSHOT = [{"slot_id": 0, "id_task": 4242, "is_processing": True}]


class _Srv:
    """Minimal server stub for the cleanup sweep (no network)."""

    def __init__(self):
        self.logger = logging.getLogger(LOGGER_NAME)
        self.local_dispatch_records = {}
        self.local_dispatch_records_lock = asyncio.Lock()
        self.local_prefill_in_flight = {}
        self.local_active_queries = 1
        self.config = {"server": {}}


def _served_record(**overrides) -> dict:
    """A dispatch that has served its first byte and is decoding.

    ``elapsed`` (25 s) is far past ``eta_prefill_s * 2.0`` (20 s) and
    ``last_progress_ts`` is fresh, which is exactly the shape that was cut in
    the incident: demonstrably progressing, but past a prefill-only bound.
    """
    now = time.monotonic()
    record = {
        "backend": "local",
        "endpoint": "local",
        "active": True,
        "first_byte_seen": True,
        "estimated_tokens": 13_923,
        "new_tokens": 1_392,
        "eta_prefill_s": 10.0,
        "started_at": now - 25.0,
        "last_progress": 0,
        "last_progress_ts": now,
        "expires_at": now + 1_000.0,
        "slot_id": 0,
        "llama_task_id": 4242,
    }
    record.update(overrides)
    return record


def _unserved_record(**overrides) -> dict:
    """The same shape with no first byte: the prefill class the epic owns."""
    record = _served_record(first_byte_seen=False, **overrides)
    return record


def _messages(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records]


def _lines(caplog, prefix: str) -> list[str]:
    return [m for m in _messages(caplog) if m.startswith(prefix)]


def _eviction_lines(caplog) -> list[str]:
    """The ERROR eviction event only (``local_eviction_after_acceptance`` apart)."""
    return [m for m in _messages(caplog) if m.startswith("local_eviction ")]


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    admission_events.reset_eviction_after_acceptance_counters()
    reset_abandoned = getattr(router_helpers, "_reset_abandoned_slots", None)
    if reset_abandoned is not None:
        reset_abandoned()
    monkeypatch.setattr(
        observability,
        "_last_slot_details_cache",
        [dict(s) for s in _PROCESSING_SNAPSHOT],
        raising=False,
    )
    monkeypatch.setattr(
        observability, "_last_slot_details_at", time.monotonic(), raising=False
    )
    yield
    admission_events.reset_eviction_after_acceptance_counters()
    if reset_abandoned is not None:
        reset_abandoned()


# ---------------------------------------------------------------------------
# AC1/AC2 — the verdict: served records never get a prefill reason
# ---------------------------------------------------------------------------


def test_served_record_past_the_eta_bound_is_not_released():
    """AC1: 25 s elapsed against a 20 s bound is decode, not a runaway prefill."""
    srv = _Srv()
    record = _served_record()

    assert router_helpers._watchdog_release_reason(srv, record) is None
    assert router_helpers._watchdog_no_progress(srv, "sess-served", record) is False


def test_unserved_record_past_the_eta_bound_is_still_released():
    """AC2: the guard must not disable the class the parent epic owns."""
    srv = _Srv()
    record = _unserved_record()

    assert (
        router_helpers._watchdog_release_reason(srv, record) == "prefill_eta_exceeded"
    )


def test_served_record_past_the_prefill_ceiling_is_not_released():
    """AC1: the 900 s prefill lifetime is a prefill bound, not a decode one."""
    srv = _Srv()
    record = _served_record(started_at=time.monotonic() - 1_000.0)

    assert router_helpers._watchdog_release_reason(srv, record) is None


def test_unserved_record_past_the_prefill_ceiling_keeps_its_reason():
    """AC2: control for the ceiling — unserved behaviour is unchanged."""
    srv = _Srv()
    record = _unserved_record(
        started_at=time.monotonic() - 1_000.0, eta_prefill_s=None
    )

    assert (
        router_helpers._watchdog_release_reason(srv, record)
        == "prefill_max_exceeded"
    )


# ---------------------------------------------------------------------------
# AC4 — a genuinely wedged decode is still bounded, with its own reason
# ---------------------------------------------------------------------------


def test_wedged_served_record_is_released_as_decode_stalled():
    """AC4: no forwarded chunk for the no-progress window frees the slot."""
    srv = _Srv()
    silent_for = router_helpers._get_no_progress_timeout_seconds(srv) + 20.0
    record = _served_record(last_progress_ts=time.monotonic() - silent_for)

    reason = router_helpers._watchdog_release_reason(srv, record)

    assert reason == "decode_stalled", (
        "a served release must carry its own token; reusing prefill_stalled "
        f"would relabel a decode wedge as a prefill one (got {reason!r})"
    )


def test_served_record_with_recent_progress_is_held():
    """AC4: the decode bound must not cut a stream that is producing."""
    srv = _Srv()
    record = _served_record(
        last_progress_ts=time.monotonic() - 5.0,
        started_at=time.monotonic() - 300.0,
    )

    assert router_helpers._watchdog_release_reason(srv, record) is None


def test_unserved_stall_keeps_the_prefill_reason():
    """AC4: the distinct token is additive — the prefill class is unchanged."""
    srv = _Srv()
    silent_for = router_helpers._get_no_progress_timeout_seconds(srv) + 20.0
    record = _unserved_record(
        last_progress_ts=time.monotonic() - silent_for, eta_prefill_s=None
    )

    assert (
        router_helpers._watchdog_release_reason(srv, record) == "prefill_stalled"
    )


def test_decode_bound_disabled_holds_a_silent_served_record():
    """AC4: ``local_dispatch_no_progress_timeout_seconds: 0`` is the kill switch."""
    srv = _Srv()
    srv.config = {"server": {"local_dispatch_no_progress_timeout_seconds": 0}}
    record = _served_record(last_progress_ts=time.monotonic() - 10_000.0)

    assert router_helpers._watchdog_release_reason(srv, record) is None


# ---------------------------------------------------------------------------
# AC1/AC3 — the sweep: no release, and no eviction bookkeeping when it releases
# ---------------------------------------------------------------------------


def test_sweep_keeps_a_producing_served_dispatch(caplog):
    """AC1: the sweep leaves a decoding dispatch alone (the incident's turn)."""
    srv = _Srv()
    key = router_helpers._dispatch_lease_key(None, "sess-producing")
    srv.local_dispatch_records[key] = _served_record()

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        removed = asyncio.run(router_helpers._cleanup_stale_local_dispatch(srv))

    assert removed == 0
    assert key in srv.local_dispatch_records, (
        "the served dispatch was released mid-decode; this is the incident's "
        "regression"
    )
    assert _lines(caplog, "lease_released") == []


def test_wedged_served_release_writes_no_eviction_bookkeeping(caplog):
    """AC3: a served release is normal churn — no eviction, no 900 s drain."""
    srv = _Srv()
    session = "sess-wedged"
    key = router_helpers._dispatch_lease_key(None, session)
    silent_for = router_helpers._get_no_progress_timeout_seconds(srv) + 20.0
    srv.local_dispatch_records[key] = _served_record(
        last_progress_ts=time.monotonic() - silent_for, first_byte_seen=True
    )

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        removed = asyncio.run(router_helpers._cleanup_stale_local_dispatch(srv))

    assert removed == 1
    releases = _lines(caplog, "lease_released")
    assert len(releases) == 1, releases
    assert "reason=decode_stalled" in releases[0]

    assert _eviction_lines(caplog) == [], (
        "a served dispatch's release must not be reported as an eviction error"
    )
    assert _lines(caplog, "local_eviction_after_acceptance") == []
    assert _lines(caplog, "abandoned_slot_recorded") == []
    assert (
        router_helpers._abandoned_drain_remaining_for_session(session) == 0.0
    ), "a served release must not arm the 900 s abandoned-slot drain"


def test_unserved_release_keeps_the_eviction_bookkeeping(caplog):
    """AC3 control: the prefill class still records the eviction and the drain."""
    srv = _Srv()
    session = "sess-unserved"
    key = router_helpers._dispatch_lease_key(None, session)
    srv.local_dispatch_records[key] = _unserved_record()

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        removed = asyncio.run(router_helpers._cleanup_stale_local_dispatch(srv))

    assert removed == 1
    assert len(_eviction_lines(caplog)) == 1
    assert len(_lines(caplog, "abandoned_slot_recorded")) == 1
    assert router_helpers._abandoned_drain_remaining_for_session(session) > 0.0
