"""Counting methodology for the no-remote admission override measurement.

LP-0MXQ2WYXM006ZMSY. The report's credibility rests on four properties of
``scripts/measure_no_remote_admission_overrides.py``:

* both rule events are counted (``local_admission_guard_local_wait`` and
  ``local_last_resort_admit``) with their decision fields;
* the terminal join is **time ordered** per session — an eviction that
  happened *before* the admission is never attributed to it (the same
  confound that produced a false eviction finding on 2026-12-11);
* displacement only counts gate waits of **other** sessions inside the hold;
* no-remote windows are maximal merges of rule-event markers within the
  configured gap.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "measure_no_remote_admission_overrides.py"


def _line(minute, second, body, day="12", hour=6):
    return f"2026-12-{day} {hour:02d}:{minute:02d}:{second:02d},000 - INFO - {body}\n"


def _override(minute, second, session, day="12"):
    return _line(
        minute,
        second,
        "local_admission_guard_local_wait provider=local-qwen model=Qwen "
        f"session={session} preference=remote-ok reason=eta_exceeds_budget_direct "
        "free_slot=true → remote chain has no capacity; admitting locally and "
        "waiting for the prefill",
        day=day,
    )


def _last_resort(minute, second, session, day="12", tokens=96775, deadline=600.0):
    return _line(
        minute,
        second,
        "local_last_resort_admit provider=local-qwen model=Qwen "
        "reason=remote_exhausted_idle_gpu "
        f"estimated_tokens={tokens} new_tokens={tokens} idle_seconds=444.8 "
        f"threshold_seconds=300.0 deadline_s={deadline} warm_cap=159744 "
        f"remote_exhausted=true session={session} turn=abc123",
        day=day,
    )


def _release(minute, second, session, reason, day="12", hour=6):
    return _line(
        minute,
        second,
        f"lease_released session={session} reason={reason}",
        day=day,
        hour=hour,
    )


def _eviction(minute, second, session, reason, day="12"):
    return _line(
        minute,
        second,
        f"local_eviction_after_acceptance session={session} reason={reason} "
        "estimated_tokens=1000 new_tokens=1000 eta_prefill_s=30.0 elapsed_s=1.0 "
        "slot_id=0 endpoint=http://localhost:8080",
        day=day,
    )


def _gate_wait(minute, second, session, wait_ms=500.0, saturation="generating", day="12"):
    return _line(
        minute,
        second,
        f"prefill_gate_wait_ms={wait_ms} saturation={saturation} session={session} model=Qwen provider=local-qwen",
        day=day,
    )


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("measure_nr_overrides", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _collect(mod, lines, **kwargs):
    return mod.collect_lines(lines, **kwargs)


def test_counts_both_rules_with_decision_fields():
    mod = _module()
    result = _collect(
        mod,
        [
            _override(10, 0, "s1"),
            _last_resort(20, 0, "s2", tokens=96775),
        ],
    )
    per = result["per_rule"]
    assert per["override"]["admissions"] == 1
    assert per["last_resort"]["admissions"] == 1
    assert per["last_resort"]["events"][0]["estimated_tokens"] == 96775
    assert per["last_resort"]["events"][0]["deadline_s"] == 600.0
    assert per["override"]["events"][0]["preference"] == "remote-ok"


def test_time_ordered_terminal_join():
    mod = _module()
    # An eviction at 06:09 belongs to the PREVIOUS turn: it must not be
    # attributed to the admission at 06:10.
    lines = [
        _eviction(9, 0, "s1", "measured_cache_deficit"),
        _override(10, 0, "s1"),
        _release(12, 30, "s1", "virtual_slot_turn_end"),
    ]
    result = _collect(mod, lines)
    ev = result["per_rule"]["override"]["events"][0]
    assert ev["outcome"] == "served"
    assert ev["release_reason"] == "virtual_slot_turn_end"
    assert abs(ev["hold_s"] - 150.0) < 0.01


def test_eviction_reason_attributed():
    mod = _module()
    lines = [
        _last_resort(10, 0, "s2"),
        _release(10, 2, "s2", "measured_cache_deficit"),
        _eviction(10, 2, "s2", "measured_cache_deficit"),
    ]
    result = _collect(mod, lines)
    ev = result["per_rule"]["last_resort"]["events"][0]
    assert ev["outcome"] == "evicted"
    assert ev["release_reason"] == "measured_cache_deficit"
    assert abs(ev["hold_s"] - 2.0) < 0.01


def test_open_admission_without_terminal():
    mod = _module()
    result = _collect(mod, [_override(10, 0, "s1")])
    ev = result["per_rule"]["override"]["events"][0]
    assert ev["outcome"] == "open"
    assert ev["hold_s"] is None


def test_lookback_bounds_the_join():
    mod = _module()
    lines = [
        _override(10, 0, "s1"),
        _release(0, 0, "s1", "virtual_slot_turn_end", hour=7),  # 3000 s later
    ]
    result = _collect(mod, lines, lookback_s=900)
    assert result["per_rule"]["override"]["events"][0]["outcome"] == "open"


def test_displacement_other_session_inside_hold():
    mod = _module()
    lines = [
        _override(10, 0, "s1"),
        _gate_wait(10, 30, "s1"),  # same session: not displacement
        _gate_wait(10, 31, "s2", wait_ms=800.0),  # other session, inside hold
        _release(10, 40, "s1", "virtual_slot_turn_end"),
        _gate_wait(10, 50, "s2", wait_ms=800.0),  # after release: not counted
    ]
    result = _collect(mod, lines)
    ev = result["per_rule"]["override"]["events"][0]
    assert ev["displaced_gate_waits"] == 1
    # A zero-wait, unsaturated line is not evidence of displacement.
    lines2 = [
        _override(10, 0, "s1"),
        _gate_wait(10, 10, "s2", wait_ms=0.0, saturation="none"),
        _release(10, 20, "s1", "virtual_slot_turn_end"),
    ]
    result2 = _collect(mod, lines2)
    assert result2["per_rule"]["override"]["events"][0]["displaced_gate_waits"] == 0


def test_no_remote_windows_merge_within_gap():
    mod = _module()
    windows = mod.build_no_remote_windows(
        [
            dt.datetime(2026, 12, 12, 6, 10),
            dt.datetime(2026, 12, 12, 6, 40),  # within 3600 s: same window
            dt.datetime(2026, 12, 12, 9, 0),  # beyond the gap: new window
        ],
        gap_s=3600,
    )
    assert len(windows) == 2
    assert windows[0]["markers"] == 2
    assert windows[1]["markers"] == 1
    assert windows[0]["duration_s"] == 30 * 60


def test_since_until_filter():
    mod = _module()
    lines = [
        _override(10, 0, "s1", day="12"),
        _override(10, 0, "s2", day="13"),
    ]
    result = _collect(
        mod,
        lines,
        since=dt.datetime(2026, 12, 12, 0, 0),
        until=dt.datetime(2026, 12, 12, 23, 59, 59),
    )
    assert result["per_rule"]["override"]["admissions"] == 1
    assert result["per_rule"]["override"]["events"][0]["session"] == "s1"


def test_baseline_counters():
    mod = _module()
    lines = [
        _line(10, 0, "local_dispatch_outcome session=s9 outcome=local_accepted"),
        _release(10, 1, "s9", "virtual_slot_turn_end"),
        # audit leases share the substring but are not slot leases.
        _line(
            10,
            1,
            "audit_lease_released lease_id=abc session=audit-X lease-1 audit_tier=True live=0",
        ),
        _line(
            10,
            2,
            "local_admission_guard decision=reject reason=prefill_budget_exceeded enforced=true session=s9",
        ),
    ]
    result = _collect(mod, lines)
    assert result["baseline"]["local_dispatches"] == 1
    assert result["baseline"]["release_reasons"]["virtual_slot_turn_end"] == 1
    assert "unknown" not in result["baseline"]["release_reasons"]
    assert result["baseline"]["guard_rejections"]["prefill_budget_exceeded"] == 1


def test_non_prefill_release_is_not_an_eviction():
    mod = _module()
    lines = [
        _override(10, 0, "s1"),
        _release(12, 0, "s1", "idle_timeout"),
    ]
    result = _collect(mod, lines)
    ev = result["per_rule"]["override"]["events"][0]
    assert ev["outcome"] == "released"
    assert result["per_rule"]["override"]["evicted"] == 0


def test_verdict_low_frequency_is_keep():
    mod = _module()
    result = _collect(mod, [_last_resort(10, 0, "s2")])
    text = mod.verdict(result)
    assert "keep" in text.lower()


def test_verdict_meaningful_hold_asks_for_fix():
    mod = _module()
    lines = []
    for i in range(mod.MIN_EVENTS_FOR_STRONG_VERDICT):
        # Admit, hold 1200 s, then evict: meaningful slot hold, no serving.
        lines.append(_last_resort(10, i, f"s{i}"))
        lines.append(_release(30, i, f"s{i}", "prefill_eta_exceeded"))
    result = _collect(mod, lines, lookback_s=7200)
    assert result["per_rule"]["last_resort"]["evicted_share"] == 1.0
    text = mod.verdict(result)
    assert "fix" in text.lower()


def test_deadline_bound_and_evicted_slot_hold():
    mod = _module()
    lines = [
        _override(10, 0, "s1"),
        _release(10, 2, "s1", "prefill_eta_exceeded"),
    ]
    result = _collect(mod, lines)
    stats = result["per_rule"]["override"]
    assert stats["deadline_bound"] == 1
    assert stats["evicted"] == 1
    assert stats["evicted_slot_hold_s"] == 2.0
    # A non-evicted release does not count as deadline-bound.
    lines2 = [
        _override(10, 0, "s1"),
        _release(10, 2, "s1", "virtual_slot_turn_end"),
    ]
    result2 = _collect(mod, lines2)
    assert result2["per_rule"]["override"]["deadline_bound"] == 0
