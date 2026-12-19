#!/usr/bin/env python3
"""Document contract for the abort-class closure verdict (LP-0MWM0CTPX002K0Z3).

The closure verdict certifies (or refuses to certify) the pre-first-byte abort
class against the redesigned residual gate (LP-0MWM0CSDL008RB1E).  This module
pins the committed report to the absolute figures the gate produces from the
committed datasets, so a hand-typed restatement or a relative-only claim fails
the suite.

Checks:
1. The report exists under ``docs/dev/`` and links the epic, both predecessor
   verdict items and the open follow-ups (including the canonical second-slot
   decision id, LP-0MW0KZVRX005VPMT).
2. Every baseline's absolute figures appear side by side: group-1 60.572 s/h,
   group-2 230.556 s/h, V1 88.567 s/h, W4 159.992 s/h and V3 77.192 s/h, with
   Σ ``elapsed_s`` and p95, not a relative-only claim.
3. Met / not met is stated for each gate component with the owning lever, the
   ≤ 6.06 s/h line is attributed to ETA pricing / admission and explicitly not
   abort policy, and the n = 30 minimum-evidence caveat is stated.
4. Pricing's certification-time status is recorded so a "done" verdict is not
   read as "pricing verified".
5. The rollback note names commits, config keys, what each rollback restores,
   its measured cost, the regression detection and the decision owner.
6. The V3 live-regime analyser dataset the V3 gate recompute reads is committed
   and carries the figures the report quotes.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs" / "dev"
VERDICT_DOC = DOCS_DIR / "abort-class-closure-verdict.md"
V3_DATASET = DOCS_DIR / "prefill-deadline-residual-v3-live-regime-24h.json"
V3_ADMISSIONS = DOCS_DIR / "prefill-deadline-residual-v3-live-regime-admission-conversion.json"

WORK_ITEM = "LP-0MWM0CTPX002K0Z3"


def _flat(text: str) -> str:
    return " ".join(text.split())


def _doc() -> str:
    assert VERDICT_DOC.is_file(), f"missing verdict report {VERDICT_DOC}"
    return VERDICT_DOC.read_text()


def test_verdict_report_exists_and_states_the_certification_outcome():
    text = _flat(_doc())
    assert WORK_ITEM in text
    assert "LP-0MWM0CSDL008RB1E" in text
    assert "LP-0MWM0B7IQ008W2FP" in text
    assert "NOT CERTIFIED" in text
    assert "NOT MET" in text or "not met" in text


def test_all_baselines_appear_with_absolute_figures_side_by_side():
    text = _flat(_doc())
    # The five windows' absolute all-reasons user stall figures.
    for value in ("60.572", "230.556", "88.567", "159.992", "77.192"):
        assert value in text, f"missing baseline all-reasons stall {value} s/h"
    # Σ elapsed_s and p95 for every window, so no relative-only claim stands.
    for token in (
        "1 514.3", "188.33",   # group-1 recorded recompute
        "6 222.0", "125.17",   # group-2
        "2 125.6", "174.0",    # V1
        "3 839.8", "184.41",   # W4
        "1 852.6", "41.485",   # V3
    ):
        assert token in text, f"missing absolute figure {token}"
    for name in ("group-1", "group-2", "V1", "W4", "V3"):
        assert name in text, f"missing window name {name}"


def test_gate_components_have_met_or_not_met_and_owning_lever():
    text = _flat(_doc())
    assert "6.06 s/h" in text
    assert "eta_pricing_admission" in text
    assert "not an abort-policy gate" in text
    assert "abort_policy" in text
    assert "attribution_occupancy_share" in text
    assert "attribution_capacity_share" in text
    assert "n = 30" in text
    assert "insufficient_n" in text
    assert "insufficient_evidence" in text
    # The pre-split historical windows failed the umbrella-label contract.
    assert "umbrella_label_present" in text
    # Minimum-n caveat is applied to group-1 (n=23) as well as the shares.
    assert "n=23" in text or "n = 23" in text


def test_pricing_certification_status_is_not_read_as_verified():
    text = _flat(_doc())
    assert "LP-0MWM0CT2J006H0RX" in text
    assert "5233dab02" in text
    assert "not verified" in text.lower()
    assert "LP-0MXU99WT60079XBW" in text
    assert "LP-0MXU9A2RY006CGQS" in text
    assert "local_eta_pricing_basis" in text


def test_rollback_note_names_commits_config_keys_measured_cost_and_owner():
    text = _flat(_doc())
    for commit in ("6b036f043", "babdafd08", "989358278"):
        assert commit in text, f"rollback note missing commit {commit}"
    assert "local_dispatch_queue_wait_budget_seconds" in text
    assert "local_eta_pricing_basis" in text
    assert "180.692" in text  # pre-lever control, the measured rollback cost
    assert "51.119" in text   # pre-lever dead-air p50
    assert "15.64" in text    # V3 never-started band ceiling
    assert "rollback" in text.lower()
    assert "producer" in text.lower()


def test_predecessor_and_successor_links_are_recorded():
    text = _flat(_doc())
    for item in (
        "LP-0MVO8H7VQ003B12I",
        "LP-0MVRMOV8K0007NFO",
        "LP-0MW0KZVRX005VPMT",
        "LP-0MXQ2WXYP0005OA1",
        "LP-0MXRJZFJJ0076UNP",
        "LP-0MXHML0OJ0045WL6",
    ):
        assert item in text, f"missing linked work item {item}"


def test_comparability_caveats_are_stated_explicitly():
    text = _flat(_doc())
    for token in (
        "unavailable_no_stall_cost",
        "unavailable_pre_cross_tab_dataset",
        "legacy_inferred_pre_LP-0MX5CBOE6007SFA0",
        "in_flight_count",
        "session_intervals",
        "120 → 180",
        "void",
        "24 h live-regime finding",
    ):
        assert token in text, f"missing comparability caveat {token}"


def test_v3_gate_input_dataset_is_committed_and_matches_the_report():
    assert V3_DATASET.is_file(), f"missing committed V3 analyser dataset {V3_DATASET}"
    assert V3_ADMISSIONS.is_file(), f"missing committed V3 admissions {V3_ADMISSIONS}"
    dataset = json.loads(V3_DATASET.read_text())
    assert dataset["window"] == {
        "start": "2026-12-17 21:55:00",
        "end": "2026-12-18 21:55:00",
        "hours": 24.0,
    }
    assert dataset["evictions"]["total"] == 154
    assert dataset["evictions"]["by_reason"] == {
        "measured_cache_deficit": 69,
        "prefill_eta_exceeded": 85,
    }
    user = dataset["stall_cost"]["total"]["by_session_class"]["user"]
    assert user["stall_seconds"] == 1852.6
    assert user["stall_seconds_per_hour"] == 77.192
    assert user["percentiles"]["p95"] == 41.485
    assert dataset["release_context_split"]["never_started"]["events"] == 54
    admissions = json.loads(V3_ADMISSIONS.read_text())
    assert admissions["totals"]["admission_verdicts"]["admit"] == 3634
    text = _flat(_doc())
    assert "prefill-deadline-residual-v3-live-regime-24h.json" in text
    assert "prefill-deadline-residual-v3-live-regime-admission-conversion.json" in text
