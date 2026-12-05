#!/usr/bin/env python3
"""Tests for ``scripts/probe_busy_status.py`` (LP-0MW3ED85H001AX7Z).

The probe is the live-evidence tool for the busy-engine ``/slots`` verification.
Its numbers are recorded on a work item, so a silent arithmetic bug in its
report would falsify that evidence. These tests pin the pure analysis
(:func:`_summarise`) with synthetic poll payloads — no network, no engine:

* the stale-rate denominators are computed over the **decode window** only;
* the fossil-``generating`` check fires only after the release grace window,
  and only for a slot that still attributes the probe session to an active
  decode/lease;
* the ETA "honest" predicate treats a null-with-no-measurement as honest but a
  silent null while a measurement existed as dishonest;
* slot-counter throughput uses the *processing* slot's ``n_decoded`` counter
  (session-slot reuse can leave a stale ``owner_session_id`` on the slot).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "probe_busy_status.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("probe_busy_status", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe():
    return _load_module()


def _poll(at, *, stale=False, prefill_eta=10.0, queue_eta=20.0,
          prefill_stale=False, samples=1, slots=None, schema=9):
    return {
        "_received_at": at,
        "slots_detail_stale": stale,
        "slot_counts_stale": stale,
        "slots_stale": stale,
        "prefill_eta_seconds": prefill_eta,
        "queue_eta_seconds": queue_eta,
        "prefill_eta_stale": prefill_stale,
        "queue_eta_stale": prefill_stale,
        "prefill_eta_samples": samples,
        "status_schema_version": schema,
        "slots_metrics_available": False,
        "slots_field_sources": {"total_slots": {"source": "props", "age_seconds": 0.1}},
        "slots": slots or [],
    }


def _summarise(probe, polls, session_id="probe-x", start=100.0, finish=110.0):
    return probe._summarise(
        polls=polls,
        session_id=session_id,
        decode_started=start,
        decode_finished=finish,
        settle_seconds=12.0,
        stream_tok_s=45.0,
        slot_tok_s=46.0,
    )


def test_stale_rates_are_over_the_decode_window_only(probe):
    polls = [
        # outside window (before) — stale, must not count
        _poll(50.0, stale=True),
        # inside window: two stale, two fresh → 0.5
        _poll(101.0, stale=True),
        _poll(103.0, stale=True),
        _poll(105.0, stale=False),
        _poll(108.0, stale=False),
        # outside window (after) — stale, must not count
        _poll(120.0, stale=True),
    ]
    s = _summarise(probe, polls)
    assert s["decode_window_poll_count"] == 4
    assert s["slots_detail_stale_rate"] == 0.5
    assert s["slot_counts_stale_rate"] == 0.5
    assert s["slots_stale_rate"] == 0.5


def test_fossil_generating_detected_after_release_grace(probe):
    fossil_slot = {
        "slot_id": 0,
        "phase": "decode",
        "lease_state": "generating",
        "owner_session_id": "probe-x",
        "abandoned": False,
    }
    polls = [
        _poll(105.0, slots=[fossil_slot]),  # inside decode window
        _poll(111.0, slots=[fossil_slot]),  # within grace (finish=110) → ignored
        _poll(115.0, slots=[fossil_slot]),  # after grace → fossil
    ]
    s = _summarise(probe, polls)
    assert len(s["fossil_generating_polls"]) == 1
    assert s["fossil_generating_polls"][0]["slot_id"] == 0
    assert s["fossil_generating_polls"][0]["age_after_release_s"] == pytest.approx(5.0)


def test_released_slot_not_counted_as_fossil(probe):
    released_slot = {
        "slot_id": 0,
        "phase": None,
        "lease_state": "idle_leased",
        "owner_session_id": "probe-x",
        "abandoned": True,
    }
    other_session_slot = {
        "slot_id": 1,
        "phase": "decode",
        "lease_state": "generating",
        "owner_session_id": "someone-else",
        "abandoned": False,
    }
    polls = [_poll(115.0, slots=[released_slot, other_session_slot])]
    s = _summarise(probe, polls)
    assert s["fossil_generating_polls"] == []


def test_eta_honesty_distinguishes_silent_null_from_no_measurement(probe):
    # value present → honest
    assert _summarise(probe, [_poll(105.0, prefill_eta=10.0, queue_eta=20.0)])[
        "eta_honest_rate"
    ] == 1.0
    # silent null while a measurement existed (samples>0, not stale) → dishonest
    dishonest = _poll(105.0, prefill_eta=None, queue_eta=None, prefill_stale=False, samples=3)
    assert _summarise(probe, [dishonest])["eta_honest_rate"] == 0.0
    # null with no measurement ever (samples==0) → honest (never fabricated)
    no_measure = _poll(105.0, prefill_eta=None, queue_eta=None, samples=0)
    assert _summarise(probe, [no_measure])["eta_honest_rate"] == 1.0
    # explicit stale marker with a value → honest
    stale_marked = _poll(105.0, prefill_eta=10.0, queue_eta=20.0, prefill_stale=True, samples=2)
    assert _summarise(probe, [stale_marked])["eta_honest_rate"] == 1.0


def test_summary_publishes_schema_and_fields(probe):
    s = _summarise(probe, [_poll(105.0)])
    assert s["status_schema_version"] == 9
    assert s["slots_metrics_available"] is False
    assert s["slots_field_sources_sample"]["total_slots"]["source"] == "props"
    assert s["decode_tok_per_s_from_stream"] == 45.0
    assert s["decode_tok_per_s_from_slot_counter"] == 46.0
