#!/usr/bin/env python3
"""Documentation contract for the redesigned prefill residual gate.

LP-0MWM0CSDL008RB1E AC5: the gate document records the criterion, its history
(the retired b2 criterion and why it is retired), the comparability caveat for
older datasets, the thresholds with the lever that owns each (the <= 6.06 s/h
line is an ETA-pricing/admission target, explicitly not an abort-policy gate),
the four baselines side by side with reproduction commands, and the occupancy
basis consumption of LP-0MX5CBOE6007SFA0. The gate is analysis-only: no proxy
behaviour change and no restart.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_DOC = REPO_ROOT / "docs" / "dev" / "prefill-residual-gate.md"
RESIDUAL_DOC = REPO_ROOT / "docs" / "dev" / "prefill-deadline-residual.md"


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_gate_document_exists_and_is_linked_from_the_residual_doc():
    assert GATE_DOC.is_file()
    residual = RESIDUAL_DOC.read_text()
    assert "prefill-residual-gate.md" in residual
    assert "LP-0MWM0CSDL008RB1E" in residual
    assert "by_task_started" in residual


def test_document_records_criterion_thresholds_and_lever_attribution():
    text = _flat(GATE_DOC.read_text())
    assert "all pre-first-byte reasons counted" in text.lower()
    assert "before-start" in text and "mid-prefill" in text
    assert "n = 30" in text
    assert "6.06 s/h" in text
    assert "eta_pricing_admission" in text
    assert "not an abort-policy gate" in text
    assert "explicitly not" in text.lower()
    assert "relabelling" in text.lower()
    assert "lever_not_live" in text


def test_document_records_b2_retirement_and_why():
    text = _flat(GATE_DOC.read_text())
    assert "(b2)" in text
    assert "retired" in text.lower()
    assert "0.148" in text
    assert "0.5/h" in text
    assert "no_progress_watchdog" in text
    assert "4 → 173" in text
    assert "×3.81" in text or "x3.81" in text


def test_document_publishes_all_four_baselines_side_by_side():
    text = _flat(GATE_DOC.read_text())
    for value in ("60.572", "230.556", "88.567", "159.992"):
        assert value in text, f"baseline {value} s/h missing from the gate doc"
    assert "38.7" in text
    assert "31.3" in text
    for name in ("group-1", "group-2", "V1", "W4"):
        assert name in text


def test_document_quotes_the_reproduction_commands():
    text = GATE_DOC.read_text()
    assert "proxy/scripts/prefill_residual_gate.py" in text
    assert "proxy/scripts/analyse_prefill_deadline_residual.py" in text
    assert "scripts/prefill_admission_conversion.py" in text
    for dataset in (
        "prefill-deadline-residual-group2-24h.json",
        "prefill-deadline-residual-v1-label-split-24h.json",
        "prefill-deadline-residual-w4-runaway-eta-24h.json",
        "group1-prefill-deadline-residual.json",
    ):
        assert dataset in text


def test_document_states_comparability_caveats_for_older_datasets():
    text = _flat(GATE_DOC.read_text())
    assert "comparability caveats" in text.lower()
    for token in (
        "unavailable_pre_cross_tab_dataset",
        "unavailable_legacy_dataset",
        "unknown",
        "LP-0MX5CBOE6007SFA0",
        "in_flight_count",
        "session_intervals",
        "legacy_inferred_pre_LP-0MX5CBOE6007SFA0",
        "no admission denominator",
        "120 → 180",
    ):
        assert token in text, f"comparability caveat missing: {token}"


def test_document_records_occupancy_basis_and_accuracy_result():
    text = _flat(GATE_DOC.read_text())
    assert "LP-0MX5CBOE6007SFA0" in text
    assert "10/10 (100 %)" in text
    assert "3/10 (30 %)" in text
    assert "session_intervals" in text
    assert "in_flight_count" in text


def test_document_states_the_gate_is_analysis_only():
    text = _flat(GATE_DOC.read_text())
    assert "analysis-only" in text.lower()
    assert "no proxy behaviour" in text.lower()
    assert "consumes no restart" in text.lower()
