#!/usr/bin/env python3
"""Artefact-contract tests for the measured-basis prefill ETA band window.

LP-0MXHNIIZD006EFWH records the 24 h before/after ETA band on the only
restart-free window with live residency measurement and non-zero resident
admissions, as
``docs/dev/prefill-eta-band-2026-12-11-to-12.{md,json,csv}``. The numbers are
pinned here so a later reader cannot silently re-run them against another
configuration era or edit a headline without the contract failing:

1. **AC1 precondition.** The window records resident admissions > 0 and states
   the measured-basis share over all local admission decisions (the honest
   denominator), with the pair-based share secondary and `unavailable:*` causes
   reported separately.
2. **AC2 band.** The window is restart-free and ≥ 24 h, the accuracy p50/p90
   and baseline comparison recompute, and the LP-0MWRQ6LSV009DVP4 AC5 band is
   evaluated against its exact thresholds.
3. **AC3 refusal path.** Residency reserve refusals by reason and remote
   dispatch outcomes are recorded for the same window.
4. **CSV mirrors the JSON** for the headline metrics.

No production log is read: the committed record is the deliverable.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs" / "dev"

DOC_PATH = DOCS_DIR / "prefill-eta-band-2026-12-11-to-12.md"
DATASET_PATH = DOCS_DIR / "prefill-eta-band-2026-12-11-to-12.json"
CSV_PATH = DOCS_DIR / "prefill-eta-band-2026-12-11-to-12.csv"

WORK_ITEM = "LP-0MXHNIIZD006EFWH"
PARENT = "LP-0MWRQ6LSV009DVP4"

WINDOW_START = datetime(2026, 12, 11, 16, 6, 8)
WINDOW_END = datetime(2026, 12, 12, 16, 44, 19)
LOADED_BUILD = "7d68e842a"

BASELINE_P50_PCT = 863.4
LOCAL_SHARE_THRESHOLD_PCT = 18.3
REFUSAL_RATE_THRESHOLD_PCT = 61.3
EVICTIONS_THRESHOLD = 57


def _dataset() -> dict:
    return json.loads(DATASET_PATH.read_text())


def _csv_rows() -> dict[tuple[str, str], dict]:
    with CSV_PATH.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {(row["section"], row["metric"]): row for row in rows}


def test_files_are_committed_and_linked():
    assert DATASET_PATH.is_file()
    assert CSV_PATH.is_file()
    doc = DOC_PATH.read_text()
    assert "prefill-eta-band-2026-12-11-to-12.json" in doc
    assert "prefill-eta-band-2026-12-11-to-12.csv" in doc
    assert WORK_ITEM in doc
    assert PARENT in doc


def test_window_bounds_and_restart_integrity():
    data = _dataset()
    window = data["window"]
    start = datetime.strptime(window["start"], "%Y-%m-%d %H:%M:%S")
    end = datetime.strptime(window["end"], "%Y-%m-%d %H:%M:%S")
    assert start == WINDOW_START
    assert end == WINDOW_END
    assert (end - start).total_seconds() / 3600 == pytest_approx(24.6364, 1e-3)
    assert window["anchor"]["loaded_build"] == LOADED_BUILD
    assert window["anchor"]["measured_basis_change_ancestor"] is True

    integrity = data["restart_integrity"]
    assert integrity["restart_free"] is True
    assert integrity["proxy_restarts_in_window"] == 0
    assert integrity["backend_restarts_in_window"] == 0
    assert integrity["log_files_read"]
    assert window["only_24h_restart_free_window_in_retained_logs"] is True


def test_ac1_precondition_asserted_over_all_decisions():
    pre = _dataset()["preconditions"]
    assert pre["resident_admissions"] > 0
    assert pre["resident_admissions"] == 87
    assert pre["ac1_met"] is True

    guard = pre["all_guard_decisions_basis"]
    assert guard["measured"] + guard["predicted"] + guard["unknown"] == guard["total"]
    assert guard["total"] == 5809
    assert guard["measured_share_pct"] == pytest_approx(
        guard["measured"] / guard["total"] * 100, 0.01
    )

    residency = pre["residency_decisions_measured_share"]
    assert residency["measured"] + residency["unmeasured"]["total"] == residency["total"]
    assert sum(residency["unmeasured"]["reasons"].values()) == residency["unmeasured"]["total"]
    assert residency["unmeasured"]["reasons"] == {
        "unavailable:no_prior_measurement": 2343,
        "unavailable:stale_view": 406,
        "unavailable:no_slot": 41,
    }
    # The pair-based figure is present but explicitly secondary to the
    # all-decision headline (parent AC8).
    assert pre["matched_pairs_basis_split"]["measured_share_pct"] > guard["measured_share_pct"]
    assert pre["admitted_eta_priced_basis_split_report"]["measured_share_pct"] == 83.9


def test_ac2_accuracy_and_baseline_comparison_recompute():
    acc = _dataset()["prefill_eta_accuracy"]
    assert acc["matched_pairs"] == 2157
    assert acc["p50_pct"] == 7116.5
    assert acc["p90_pct"] == 8831.6
    assert acc["observed_p50_s"] == 0.12
    assert acc["predicted_p50_s"] == 8.4
    assert acc["baseline_2026_11_21"]["p50_pct"] == BASELINE_P50_PCT
    assert acc["delta_vs_2026_11_21_p50_pp"] == pytest_approx(
        acc["p50_pct"] - BASELINE_P50_PCT, 0.01
    )
    assert acc["p50_pct"] > BASELINE_P50_PCT  # reported as worse, not a win


def test_ac2_band_thresholds_are_met():
    band = _dataset()["admission_band_ac5"]
    local = band["local_request_share"]
    assert local["value_pct"] == pytest_approx(
        local["local_requests"] / local["total_requests"] * 100, 0.01
    )
    assert local["value_pct"] >= LOCAL_SHARE_THRESHOLD_PCT
    assert local["met"] is True

    refusal = band["eta_guard_refusal_rate"]
    assert refusal["adjudicated"] == (
        refusal["refused"] + refusal["admitted_adjudicated"]
    )
    assert refusal["value_pct"] == pytest_approx(
        refusal["refused"] / refusal["adjudicated"] * 100, 0.01
    )
    assert refusal["value_pct"] <= REFUSAL_RATE_THRESHOLD_PCT
    assert refusal["met"] is True

    evictions = band["local_eviction_after_acceptance"]
    assert evictions["events"] == 39
    assert evictions["events"] <= EVICTIONS_THRESHOLD
    assert evictions["met"] is True

    assert band["band_met"] is True


def test_ac3_refusal_and_outcome_counts_are_recorded():
    rp = _dataset()["refusal_path_interaction"]
    reserve = rp["local_admission_reserve_admit_false"]
    assert reserve["total"] == sum(reserve["by_reason"].values())
    assert reserve["total"] == 505
    assert reserve["by_reason"]["prefill_budget_exceeded"] == 484
    assert rp["local_dispatch_outcome"]["remote"] == 6668


def test_csv_mirrors_the_json_headline_metrics():
    rows = _csv_rows()
    data = _dataset()
    assert rows[("ac1_precondition", "resident_admissions")]["value"] == "87"
    assert rows[("ac1_precondition", "measured_basis_share_all_guard_decisions")][
        "value"
    ] == "48.56"
    assert rows[("ac2_accuracy", "prefill_eta_accuracy_p50")]["value"] == "7116.5"
    assert rows[("ac2_accuracy", "prefill_eta_accuracy_p90")]["value"] == "8831.6"
    assert rows[("ac2_band_ac5", "band_met")]["value"] == "True"
    assert rows[("ac3_refusal_path", "reserve_admit_false_prefill_budget_exceeded")][
        "value"
    ] == "484"
    assert rows[("ac3_refusal_path", "local_dispatch_outcome_remote")]["value"] == "6668"
    assert data["verdict"]["ac2_band"] == "met"


def pytest_approx(value: float, tolerance: float) -> float:
    """Local tolerance check without a pytest dependency in module scope."""
    import pytest

    return pytest.approx(value, abs=tolerance)
