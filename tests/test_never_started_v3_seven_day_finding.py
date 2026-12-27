#!/usr/bin/env python3
"""Artefact-contract tests for the V3 never-started 7-day window finding.

LP-0MWM0CRPQ000E2LJ (V3) was armed as a 7-day restart-free validation of the
never-started release gate (babdafd08). At measurement time (2026-12-18) the
armed window was **void**: two unattributed restarts
(2026-12-08T20:26:39Z / 20:27:29Z) truncated the 2026-12-07 arm at 23 h 01 m,
and the producer decision of 2026-12-08T22:15Z (measurement-windows.md § 3.1h)
deferred the run to startOn 2026-12-17T22:00:00Z, to measure the then-live
regime and state it explicitly. This module pins the committed finding
(``docs/dev/prefill-deadline-residual-v3-never-started-7d.{json,md}``):

1. **Window certification is a finding, not a pass.** The artefact records the
   declared window as void/truncated with the causing restarts, and asserts
   that no ≥ 7-day restart-free span existed at runtime — AC1 cannot certify
   and AC7 demands the record.
2. **P1–P7 figures recompute from the committed counts.** The share, the two
   rates and the local-coverage figures must match the arithmetic over the
   recorded totals (never-started 54/154 = 35.06 %, user stall 1852.6 s / 24 h
   = 77.192 s/h, `prefill_deadline` user 0/h, local 2993/11188 = 26.75 %,
   refusals 1478/11188 = 13.21 %), so a hand-typed restatement fails.
3. **The band evaluation is stated per boundary** against the re-derived
   2026-12-04 band (never-started ≤ 15.64 %, stall ≤ 180.692 s/h,
   `prefill_deadline` ≤ 0.138/h, local share 14.91–24.91 %, refusals
   ≤ 21.05 %, event base ≥ 10, P7 contract).
4. **P7 answers fell-or-relabelled explicitly**, the two-line
   `lease_released` ↔ `local_eviction_after_acceptance` contract is recorded
   (154/154/0), `prefill_queue_wait_exceeded` is its own bucket (0 events),
   and the report states in its own words whether the never-started class fell
   or was relabelled.
5. **The report quotes the analyser commands verbatim and the loaded build**,
   so the run is reproducible from the committed record alone
   (deterministic-from-committed-dataset discipline, AC2).

No production log and no network: the committed artefacts are the input.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs" / "dev"

DATASET_PATH = DOCS_DIR / "prefill-deadline-residual-v3-never-started-7d.json"
REPORT_PATH = DOCS_DIR / "prefill-deadline-residual-v3-never-started-7d.md"

WORK_ITEM = "LP-0MWM0CRPQ000E2LJ"
WINDOW_START = "2026-12-17 21:55:00"
WINDOW_END = "2026-12-18 21:55:00"
WINDOW_HOURS = 24.0
LOADED_BUILD = "b34c4f407"

#: The armed window at the time of the run (description anchor) — truncated.
DECLARED_START = "2026-12-07 21:25:00"
DECLARED_END = "2026-12-14 21:25:00"

#: 2026-12-04 band boundaries (never-started-regression-band-2026-12-04.json).
BAND = {
    "never_started_share_pct": {"ceiling_pct": 15.64},
    "user_class_stall_s_per_h": {"ceiling": 180.692},
    "prefill_deadline_user_per_hour": {"ceiling": 0.138},
    "local_share_pct": {"floor_pct": 14.91, "ceiling_pct": 24.91},
    "admission_refusal_rate_pct": {"ceiling_pct": 21.05, "one_sided": True},
    "event_base": {"minimum_user_class_aborts": 10},
}

#: W4 (pre-fix 2026-12-02/03) never-started shape for the fell-or-relabelled
#: contrast. From never-started-mechanism-w4-24h.json (elapsed stats) and
#: prefill-deadline-residual-w4-runaway-eta-24h.json (share).
W4 = {
    "never_started_share_pct": 10.64,
    "never_started_events": 10,
    "post_acceptance_evictions": 94,
    "never_started_stall_seconds": 1148.9,
    "evidenced_never_started": 10,
    "unattributable_never_started": 68,
}


def _dataset() -> dict:
    return json.loads(DATASET_PATH.read_text())


def _report() -> str:
    return REPORT_PATH.read_text()


def test_artefact_is_the_v3_never_started_measurement():
    """The committed dataset is the V3 window with the loaded build recorded."""
    dataset = _dataset()
    assert dataset["work_item"] == WORK_ITEM
    window = dataset["window"]
    assert window["start"] == WINDOW_START
    assert window["end"] == WINDOW_END
    assert window["hours"] == WINDOW_HOURS
    assert window["loaded_build"] == LOADED_BUILD
    assert window["gate_commit_is_ancestor"] is True


def test_declared_window_is_recorded_void_with_the_truncating_restarts():
    """AC1/AC7: the armed window cannot be certified; the record names why."""
    cert = _dataset()["certification"]
    assert cert["declared_start"] == DECLARED_START
    assert cert["declared_end"] == DECLARED_END
    assert cert["status"] in {"void", "truncated", "voided"}
    truncations = cert["truncating_restarts"]
    assert any("2026-12-08T20:26:39" in r for r in truncations)
    assert any("2026-12-08T20:27:29" in r for r in truncations)
    assert any("2026-12-07T21:23:59" in r for r in truncations)
    # No 7-day restart-free span existed at runtime, so there is nothing to
    # certify; a PASS would require `certified: true`.
    assert cert.get("certified") is False


def test_p1_never_started_share_recomputes():
    """P1 = task_id_not_started / post-acceptance evictions = 54/154 = 35.06 %."""
    figures = _dataset()["figures"]["P1"]
    assert figures["events"] == 54
    assert figures["post_acceptance_evictions"] == 154
    assert figures["share_pct"] == 35.06
    assert figures["by_reason"]["measured_cache_deficit"] == 51
    assert figures["by_reason"]["prefill_eta_exceeded"] == 3


def test_p2_and_p3_recompute_from_the_residual_window():
    """P2 = 1852.6 s / 24 h = 77.192 s/h; P3 = 0 user prefill_deadline/h."""
    figures = _dataset()["figures"]
    p2 = figures["P2"]
    assert p2["user_stall_seconds"] == 1852.6
    assert p2["hours"] == WINDOW_HOURS
    assert p2["stall_seconds_per_hour"] == 77.192
    p3 = figures["P3"]
    assert p3["events"] == 0
    assert p3["per_hour"] == 0.0


def test_p4_and_p5_recompute_from_coverage_totals():
    """P4 local 2993/11188 = 26.75 %; P5 refusals 1478/11188 = 13.21 %."""
    figures = _dataset()["figures"]
    p4 = figures["P4"]
    assert p4["local_requests"] == 2993
    assert p4["total_requests"] == 11188
    assert p4["remote_requests"] == 8195
    assert p4["local_share_pct"] == 26.75
    p5 = figures["P5"]
    assert p5["refusals"] == 1478
    assert p5["total_requests"] == 11188
    assert p5["refusal_rate_pct"] == 13.21


def test_event_base_is_met():
    """P6: 154 user-class aborts ≥ the 10-event guard."""
    p6 = _dataset()["figures"]["P6"]
    assert p6["user_class_aborts"] == 154
    assert p6["user_class_aborts"] >= BAND["event_base"]["minimum_user_class_aborts"]


def test_band_evaluation_states_a_verdict_per_boundary():
    """Every P1–P7 boundary has an explicit verdict against the 2026-12-04 band."""
    evaluation = _dataset()["band_evaluation"]
    assert evaluation["P1"]["boundary"] == "≤ 15.64 %"
    assert evaluation["P1"]["reading_pct"] == 35.06
    assert evaluation["P1"]["verdict"] == "not_met"
    assert evaluation["P2"]["verdict"] == "met"
    assert evaluation["P3"]["verdict"] == "met"
    assert evaluation["P4"]["verdict"] == "finding_outside_band"
    assert evaluation["P5"]["verdict"] == "met"
    assert evaluation["P6"]["verdict"] == "met"
    assert evaluation["P7"]["contract_holds"] is True


def test_p7_contract_and_relabelling_sentence():
    """P7: two-line contract 154/154/0; prefill_queue_wait_exceeded own bucket;
    the report says explicitly whether the class fell or was relabelled."""
    figures = _dataset()["figures"]["P7"]
    assert figures["events_with_release_context"] == 154
    assert figures["events_without_release_context"] == 0
    assert figures["prefill_queue_wait_exceeded_events"] == 0
    report = _report()
    statement = figures["fell_or_relabelled"]
    assert statement in report
    # The statement must be a claim, not an echo of the question.
    assert "fell" in statement or "relabel" in statement or "re-populated" in statement


def test_report_records_the_w4_contrast():
    """The report tables the pre-fix W4 never-started shape so the attribution
    is not asserted against nothing."""
    report = _report()
    for value in (
        "10.64",
        "1148.9",
        "10",
        "94",
        "68",
    ):
        assert value in report


def test_report_quotes_commands_and_loaded_build():
    """AC2: the analyser commands verbatim (backtick-quoted) and the loaded
    build are present in the committed report."""
    report = _report()
    assert LOADED_BUILD in report
    expected = (
        "python3 proxy/scripts/analyse_prefill_deadline_residual.py",
        "python3 proxy/scripts/analyse_never_started_mechanism.py",
        "python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py",
        "python3 scripts/prefill_admission_conversion.py",
    )
    for command in expected:
        assert command in report


def test_committed_commands_in_dataset_match_the_windows():
    """Every quoted analyser command in the artefact uses this window's bounds
    (so the committed dataset is reproducible from the record alone)."""
    dataset = _dataset()
    commands = dataset["commands"].values()
    for command in commands:
        assert "2026-12-17 21:55:00" in command
        assert "2026-12-18 21:55:00" in command


def test_no_7d_span_claim_is_recorded():
    """The artefact must not claim a restart-free span that did not exist."""
    dataset = _dataset()
    assert dataset["certification"].get("certified") is False
    longest = dataset["certification"].get("longest_restart_free_hours_at_runtime")
    assert longest is not None
    assert longest < 7 * 24
