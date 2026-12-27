
# <!-- REFACTOR-LP-0MXUAKTBP006N2EH
# smell: formatting
# severity: high
# description: Ambiguous variable name: `l`
# -->
"""Contract tests for the redesigned prefill residual gate (LP-0MWM0CSDL008RB1E).

The gate replaces the retired (b2) counted-pair criterion, which group 2 met
(0.148 events/h) while the uncounted umbrella class rose 4 -> 173 user events
and all-reasons user stall rose x3.81. These tests pin:

1. every ``local_eviction_after_acceptance`` reason is published as its own
   bucket (known reasons at zero, successor labels included), split into
   before-start and mid-prefill, with count, rate per hour, rate per 1 000
   dispatched local attempts, Σ elapsed_s/h and p95;
2. minimum evidence n = 30: below it lines report insufficient evidence and
   attribution shares report 'insufficient n' and cannot fail certification;
3. the relabelling fixtures: counted reasons fall while the umbrella class
   rises -> fail; umbrella class falls while total stall rises -> fail; an
   umbrella label present -> fail;
4. thresholds are auditable and lever-attributed: the <= 6.06 s/h line is an
   ETA-pricing/admission target explicitly NOT an abort-policy gate, and a
   window that moves/passes a line without its owning lever live fails;
5. group-1 60.572, group-2 230.556 (38.7/1 000 admits), V1 88.567 (31.3) and
   W4 159.992 appear together in every report;
6. the occupancy basis is stated and the LP-0MX5CBOE6007SFA0 accuracy result is
   consumed;
7. analysis-only: the gate imports no proxy runtime module and consumes no
   new log field.
"""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_SCRIPT = REPO_ROOT / "proxy" / "scripts" / "prefill_residual_gate.py"
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"

V1_DATASET = REPO_ROOT / "docs" / "dev" / "prefill-deadline-residual-v1-label-split-24h.json"
V1_ADMISSIONS = (
    REPO_ROOT / "docs" / "dev" / "prefill-deadline-residual-v1-admission-conversion.json"
)
GROUP1_DATASET = (
    REPO_ROOT / "proxy" / "docs" / "validation" / "group1-prefill-deadline-residual.json"
)


@pytest.fixture(name="gate")
def _gate():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    return importlib.import_module("prefill_residual_gate")


# ---------------------------------------------------------------------------
# Fixture dataset builder
# ---------------------------------------------------------------------------


def _p95(values: list[float]) -> float | None:
    numbers = sorted(float(v) for v in values)
    if not numbers:
        return None
    if len(numbers) == 1:
        return round(numbers[0], 3)
    rank = (len(numbers) - 1) * 0.95
    low = int(rank)
    high = min(low + 1, len(numbers) - 1)
    fraction = rank - low
    return round(
        numbers[low] + (numbers[high] - numbers[low]) * fraction, 3
    )


def _class_row(values: list[float], hours: float) -> dict:
    total = round(sum(values), 3)
    return {
        "events": len(values),
        "stall_seconds": total,
        "stall_seconds_per_hour": round(total / hours, 3) if hours else 0.0,
        "percentiles": {
            "count": len(values),
            "p95": _p95(values),
        },
        "values": [round(v, 3) for v in values],
    }


def _phase_cell(values: list[float], hours: float, population: int) -> dict:
    total = round(sum(values), 3)
    return {
        "events": len(values),
        "share": round(len(values) / population, 4) if population else 0.0,
        "user": len(values),
        "audit": 0,
        "stall_seconds": total,
        "stall_seconds_per_hour": round(total / hours, 3) if hours else 0.0,
        "user_stall_seconds": total,
        "user_stall_seconds_per_hour": round(total / hours, 3) if hours else 0.0,
        "audit_stall_seconds": 0.0,
        "user_p95": _p95(values),
    }


def make_dataset(
    reason_phases: dict[str, dict[str, list[float]]],
    *,
    hours: float = 24.0,
    attribution_totals: dict | None = None,
    occupancy_basis: dict | None = None,
    include_cross_tab: bool = True,
    include_release_context: bool = True,
) -> dict:
    """Build an analyser-shaped dataset with explicit elapsed_s per cell."""
    by_reason_stall: dict[str, dict] = {}
    by_reason_split: dict[str, dict] = {}
    by_reason_context: dict[str, dict] = {}
    all_values: list[float] = []
    all_events = 0
    for reason, phases in reason_phases.items():
        values = [v for cell in phases.values() for v in cell]
        all_values.extend(values)
        all_events += len(values)
    for reason, phases in reason_phases.items():
        values = [v for cell in phases.values() for v in cell]
        cell = _class_row(values, hours)
        by_reason_stall[reason] = {
            "events": len(values),
            "stall_seconds": cell["stall_seconds"],
            "stall_seconds_per_hour": cell["stall_seconds_per_hour"],
            "percentiles": cell["percentiles"],
            "by_session_class": {
                "user": cell,
                "audit": _class_row([], hours),
            },
        }
        by_reason_split[reason] = {
            "total": len(values),
            "user": len(values),
            "audit": 0,
            "user_per_hour": round(len(values) / hours, 3) if hours else None,
            "user_per_1000": None,
        }
        context_row = {
            "events": len(values),
            "share": round(len(values) / all_events, 4) if all_events else 0.0,
            "user": len(values),
            "audit": 0,
            "stall_seconds": round(sum(values), 3),
            "stall_seconds_per_hour": (
                round(sum(values) / hours, 3) if hours else 0.0
            ),
            "never_started": 0,
        }
        if include_cross_tab:
            context_row["by_task_started"] = {
                "yes": _phase_cell(
                    phases.get("mid_prefill", []), hours, all_events
                ),
                "no": _phase_cell(
                    phases.get("before_start", []), hours, all_events
                ),
                "unknown": _phase_cell(
                    phases.get("unknown", []), hours, all_events
                ),
            }
        by_reason_context[reason] = context_row

    total_user = _class_row(all_values, hours)
    dataset = {
        "window": {
            "start": "2026-01-01 00:00:00",
            "end": "2026-01-02 00:00:00",
            "hours": hours,
        },
        "stall_cost": {
            "hours": hours,
            "total": {
                "events": all_events,
                "stall_seconds": total_user["stall_seconds"],
                "stall_seconds_per_hour": total_user["stall_seconds_per_hour"],
                "percentiles": total_user["percentiles"],
                "by_session_class": {
                    "user": total_user,
                    "audit": _class_row([], hours),
                },
            },
            "by_reason": by_reason_stall,
        },
        "reason_split": by_reason_split,
        "attribution": {
            "totals": attribution_totals
            or {"occupancy": 0, "capacity": 0, "predicted-warmth": 0},
        },
        "events": [],
    }
    if occupancy_basis is not None:
        dataset["attribution"]["occupancy_basis"] = occupancy_basis
    if include_release_context:
        dataset["release_context_split"] = {
            "hours": hours,
            "events": all_events,
            "by_reason": by_reason_context,
            "never_started": {
                "events": 0,
                "user": 0,
                "audit": 0,
                "stall_seconds": 0.0,
                "stall_seconds_per_hour": 0.0,
                "by_reason": {},
                "basis": "llama_task_id_reason=task_id_not_started",
            },
        }
    return dataset


def failure_codes(report: dict) -> set[str]:
    return {failure["code"] for failure in report["failures"]}


# ---------------------------------------------------------------------------
# AC1 — every reason, split before-start / mid-prefill, count + stall cost
# ---------------------------------------------------------------------------


def test_every_reason_gets_its_own_phase_split_with_rates_and_p95(gate):
    dataset = make_dataset(
        {
            "prefill_eta_exceeded": {
                "before_start": [10.0, 20.0, 30.0],
                "mid_prefill": [40.0],
            },
            "prefill_stalled": {"mid_prefill": [50.0]},
            "prefill_deadline": {"before_start": [180.0]},
            "measured_cache_deficit": {"before_start": [0.5, 0.5]},
            "prefill_successor_cut": {"before_start": [5.0]},
        }
    )
    report = gate.evaluate_gate(dataset, admits=1000)
    lines = {(line["reason"], line["phase"]): line for line in report["reason_lines"]}

    # A successor label is published as its own bucket with no code change.
    assert report["reason_accounting"]["successor_labels"] == [
        "prefill_successor_cut"
    ]
    successor = lines[("prefill_successor_cut", "before_start")]
    assert successor["n"] == 1
    assert successor["rate_per_1000_admits"] == pytest.approx(1.0)

    # Known reasons with zero events still get explicit buckets.
    assert ("prefill_max_exceeded", "before_start") in lines
    assert ("prefill_queue_wait_exceeded", "mid_prefill") in lines
    assert lines[("prefill_max_exceeded", "before_start")]["n"] == 0

    eta_before = lines[("prefill_eta_exceeded", "before_start")]
    assert eta_before["n"] == 3
    assert eta_before["rate_per_hour"] == pytest.approx(3 / 24, abs=1e-3)
    assert eta_before["rate_per_1000_admits"] == pytest.approx(3.0)
    assert eta_before["stall_seconds_per_hour"] == pytest.approx(60 / 24, abs=1e-3)
    assert eta_before["p95"] == pytest.approx(29.0)
    assert eta_before["lever"] == gate.LEVER_ABORT_POLICY
    eta_mid = lines[("prefill_eta_exceeded", "mid_prefill")]
    assert eta_mid["n"] == 1
    assert eta_mid["stall_seconds_per_hour"] == pytest.approx(40 / 24, abs=1e-3)

    # Every reason is accounted for in the aggregate (whole class counted).
    accounting = report["reason_accounting"]
    assert accounting["complete"] is True
    assert accounting["aggregate_user_events"] == 9
    assert accounting["counted_user_events"] == 9
    # task_id_not_started is its own published bucket, not double-counted.
    assert report["never_started"]["bucket"] == "task_id_not_started"
    for line in report["reason_lines"]:
        assert {"n", "rate_per_hour", "rate_per_1000_admits",
                "stall_seconds_per_hour", "p95", "lever"} <= set(line)


def test_legacy_dataset_marks_phase_split_unavailable_instead_of_fabricating(gate):
    dataset = make_dataset(
        {"prefill_eta_exceeded": {"before_start": [1.0] * 5}},
        include_cross_tab=False,
    )
    report = gate.evaluate_gate(dataset)
    lines = {(line["reason"], line["phase"]): line for line in report["reason_lines"]}
    assert lines[("prefill_eta_exceeded", "before_start")]["verdict"] == "unavailable"
    assert lines[("prefill_eta_exceeded", "mid_prefill")]["verdict"] == "unavailable"
    unknown = lines[("prefill_eta_exceeded", "unknown")]
    assert unknown["n"] == 5
    assert unknown["phase_split_basis"] == "unavailable_pre_cross_tab_dataset"
    assert "predates the per-reason by_task_started cross-tab" in unknown["caveat"]


# ---------------------------------------------------------------------------
# AC2 — minimum evidence n = 30
# ---------------------------------------------------------------------------


def test_attribution_shares_below_n30_report_insufficient_n_and_cannot_fail(gate):
    dataset = make_dataset(
        {"prefill_deadline": {"before_start": [180.0] * 10}},
        attribution_totals={"occupancy": 10, "capacity": 0, "predicted-warmth": 0},
    )
    report = gate.evaluate_gate(dataset, levers_live=[gate.LEVER_ETA_PRICING])
    occupancy = next(
        line for line in report["attribution_lines"]
        if line["line_id"] == "attribution_occupancy_share"
    )
    assert occupancy["n"] == 10
    assert occupancy["share"] == pytest.approx(1.0)
    assert occupancy["verdict"] == "insufficient_n"
    assert occupancy["message"] == "insufficient n"
    assert "threshold_not_met" not in failure_codes(report)
    assert report["minimum_evidence"]["n"] == 30
    assert "1.96" in report["minimum_evidence"]["statistical_basis"]
    assert report["verdict"] == "insufficient_evidence"

    # Per-reason lines below 30 also report insufficient_evidence.
    reason_line = next(
        line for line in report["reason_lines"]
        if line["reason"] == "prefill_deadline" and line["phase"] == "before_start"
    )
    assert reason_line["n"] == 10
    assert reason_line["verdict"] == "insufficient_evidence"


def test_attribution_share_at_n30_binds_and_fails_the_threshold(gate):
    dataset = make_dataset(
        {"prefill_deadline": {"before_start": [0.1] * 40}},
        attribution_totals={"occupancy": 10, "capacity": 0, "predicted-warmth": 30},
    )
    report = gate.evaluate_gate(dataset, levers_live=[gate.LEVER_ETA_PRICING])
    occupancy = next(
        line for line in report["attribution_lines"]
        if line["line_id"] == "attribution_occupancy_share"
    )
    assert occupancy["n"] == 40
    assert occupancy["share"] == pytest.approx(0.25)
    assert occupancy["verdict"] == "not_met"
    assert "threshold_not_met" in failure_codes(report)
    assert report["verdict"] == "fail"


# ---------------------------------------------------------------------------
# AC3 — relabelling fixtures
# ---------------------------------------------------------------------------


def test_counted_reasons_fall_while_umbrella_class_rises_fails(gate):
    previous = make_dataset(
        {
            "prefill_deadline": {"before_start": [0.5] * 40},
            "measured_cache_deficit": {"before_start": []},
        }
    )
    current = make_dataset(
        {
            "prefill_deadline": {"before_start": [0.5] * 10},
            "measured_cache_deficit": {"before_start": []},
            "prefill_eta_exceeded": {"before_start": [10.0] * 40},
        }
    )
    report = gate.evaluate_gate(
        current,
        previous=previous,
        levers_live=[gate.LEVER_ETA_PRICING, gate.LEVER_ABORT_POLICY],
    )
    assert report["verdict"] == "fail"
    assert "relabelling_counted_fell_class_rose" in failure_codes(report)
    assert report["relabelling"]["counted_pair_fell"] is True
    assert report["relabelling"]["watchdog_class_rose"] is True


def test_umbrella_class_falls_while_total_stall_rises_fails(gate):
    previous = make_dataset(
        {"prefill_eta_exceeded": {"before_start": [1.0] * 40}}
    )
    current = make_dataset(
        {
            "prefill_eta_exceeded": {"before_start": [1.0] * 10},
            "measured_cache_deficit": {"before_start": [0.5] * 20},
            "prefill_deadline": {"before_start": [180.0] * 10},
        }
    )
    report = gate.evaluate_gate(
        current,
        previous=previous,
        levers_live=[gate.LEVER_ETA_PRICING, gate.LEVER_ABORT_POLICY],
    )
    assert report["verdict"] == "fail"
    assert "relabelling_umbrella_fell_total_stall_rose" in failure_codes(report)
    assert report["relabelling"]["watchdog_class_fell"] is True
    assert report["relabelling"]["total_stall_rose"] is True


def test_umbrella_label_present_fails_the_gate(gate):
    dataset = make_dataset(
        {"no_progress_watchdog": {"before_start": [1.0] * 40}}
    )
    report = gate.evaluate_gate(dataset, levers_live=[gate.LEVER_ETA_PRICING])
    assert report["verdict"] == "fail"
    assert "umbrella_label_present" in failure_codes(report)
    assert report["relabelling"]["umbrella_present"] is True


# ---------------------------------------------------------------------------
# AC4 — thresholds auditable and lever-attributed
# ---------------------------------------------------------------------------


def test_thresholds_record_rationale_and_owning_lever(gate):
    for row in gate.THRESHOLDS:
        assert row["rationale"]
        assert row["lever"] in gate.LEVERS
        assert row["minimum_events"] == gate.MIN_EVENTS
    target = next(
        row for row in gate.THRESHOLDS
        if row["id"] == "all_reasons_user_stall_s_per_hour"
    )
    assert target["threshold"] == pytest.approx(6.06)
    assert target["lever"] == gate.LEVER_ETA_PRICING
    assert gate.LEVER_ABORT_POLICY in target["explicitly_not_levers"]
    retired = next(
        row for row in gate.RETIRED_THRESHOLDS
        if row["id"] == "b2_counted_pair_events_per_hour"
    )
    assert retired["status"] == "retired"
    assert retired["retired_by"] == gate.WORK_ITEM


def _passing_dataset() -> dict:
    return make_dataset(
        {"prefill_eta_exceeded": {"before_start": [0.5] * 40}},
        attribution_totals={"occupancy": 0, "capacity": 0, "predicted-warmth": 40},
        hours=24.0,
    )


def test_the_six_point_zero_six_line_is_pricing_and_needs_the_pricing_lever_live(gate):
    dataset = _passing_dataset()
    report = gate.evaluate_gate(dataset)
    aggregate = report["aggregate_line"]
    assert aggregate["verdict"] == "met"
    assert aggregate["stall_seconds_per_hour"] == pytest.approx(0.833, abs=1e-3)
    assert aggregate["lever"] == gate.LEVER_ETA_PRICING
    assert aggregate["lever_live"] is False

    # Passes only when the owning lever (ETA pricing / admission) is live.
    passed = gate.evaluate_gate(dataset, levers_live=[gate.LEVER_ETA_PRICING])
    assert passed["verdict"] == "pass"

    # Crediting it without the pricing lever fails, naming the owning lever.
    credited_abort_only = gate.evaluate_gate(
        dataset, levers_live=[gate.LEVER_ABORT_POLICY]
    )
    assert credited_abort_only["verdict"] == "fail"
    failures = [
        failure for failure in credited_abort_only["failures"]
        if failure["code"] == "lever_not_live"
        and failure["line_id"] == "aggregate:all_reasons_user"
    ]
    assert failures
    assert failures[0]["lever"] == gate.LEVER_ETA_PRICING
    assert "abort_policy" in failures[0]["message"]


def test_per_reason_abort_policy_movement_without_the_lever_live_fails(gate):
    previous = make_dataset(
        {"prefill_eta_exceeded": {"before_start": [0.1] * 40}}
    )
    current = make_dataset(
        {"prefill_eta_exceeded": {"before_start": [0.1] * 30}}
    )
    report = gate.evaluate_gate(
        current,
        previous=previous,
        levers_live=[gate.LEVER_ETA_PRICING],
    )
    assert report["verdict"] == "fail"
    lever_failures = [
        failure for failure in report["failures"]
        if failure["code"] == "lever_not_live"
        and failure["lever"] == gate.LEVER_ABORT_POLICY
    ]
    assert lever_failures
    assert any(
        failure["line_id"] == "reason:prefill_eta_exceeded:all_phases"
        for failure in lever_failures
    )


# ---------------------------------------------------------------------------
# AC5 — baselines published side by side
# ---------------------------------------------------------------------------


def test_all_four_baselines_appear_together_in_every_report(gate):
    report = gate.evaluate_gate(_passing_dataset(), levers_live=[gate.LEVER_ETA_PRICING])
    baselines = {row["name"]: row for row in report["baselines"]}
    assert list(baselines) == ["group-1", "group-2", "V1", "W4"]
    assert baselines["group-1"]["stall_s_per_hour"] == pytest.approx(60.572)
    assert baselines["group-2"]["stall_s_per_hour"] == pytest.approx(230.556)
    assert baselines["group-2"]["per_1000_admits"] == pytest.approx(38.7)
    assert baselines["V1"]["stall_s_per_hour"] == pytest.approx(88.567)
    assert baselines["V1"]["per_1000_admits"] == pytest.approx(31.3)
    assert baselines["W4"]["stall_s_per_hour"] == pytest.approx(159.992)
    for row in baselines.values():
        assert row["source"]
        assert row["dataset"]


# ---------------------------------------------------------------------------
# AC6 — occupancy basis consumed
# ---------------------------------------------------------------------------


def test_gate_consumes_the_occupancy_basis_accuracy_result(gate):
    legacy = gate.evaluate_gate(
        _passing_dataset(), levers_live=[gate.LEVER_ETA_PRICING]
    )
    basis = legacy["occupancy_basis"]
    assert basis["basis"] == gate.OCCUPANCY_BASIS_IN_FLIGHT_COUNT
    assert basis["published"] is False
    assert basis["uses_preferred_basis"] is False
    assert basis["caveat"]
    accuracy = basis["accuracy_result"]
    assert accuracy["work_item"] == "LP-0MX5CBOE6007SFA0"
    assert accuracy["v2_reread"]["contract_in_flight_count"]["occupancy"] == 10
    assert accuracy["v2_reread"]["session_intervals"]["occupancy"] == 3

    session_dataset = _passing_dataset()
    session_dataset["attribution"]["occupancy_basis"] = {
        "basis": gate.OCCUPANCY_BASIS_SESSION_INTERVALS,
        "counts": {
            "session_intervals": 2,
            "in_flight_count": 0,
            "no_polls": 0,
        },
        "stream_start_lines": 120,
        "caveat": None,
    }
    session = gate.evaluate_gate(
        session_dataset, levers_live=[gate.LEVER_ETA_PRICING]
    )
    assert session["occupancy_basis"]["basis"] == gate.OCCUPANCY_BASIS_SESSION_INTERVALS
    assert session["occupancy_basis"]["published"] is True
    assert session["occupancy_basis"]["uses_preferred_basis"] is True
    assert session["occupancy_basis"]["caveat"] is None
    assert session["occupancy_basis"]["accuracy_result"] == gate.OCCUPANCY_ACCURACY_RESULT


# ---------------------------------------------------------------------------
# Committed datasets and CLI
# ---------------------------------------------------------------------------


def test_gate_on_the_committed_v1_dataset_publishes_its_own_figures_beside_baselines(gate):
    dataset = json.loads(V1_DATASET.read_text())
    admissions = json.loads(V1_ADMISSIONS.read_text())
    report = gate.evaluate_gate(
        dataset,
        admissions=admissions,
        dataset_path=str(V1_DATASET),
    )
    user = report["window"]["user_all_reasons"]
    assert user["n"] == 51
    assert user["stall_seconds_per_hour"] == pytest.approx(88.567)
    assert user["rate_per_1000_admits"] == pytest.approx(
        round(51 / 2809 * 1000, 3)
    )
    assert report["window"]["admission_denominator"]["value"] == 2809
    assert report["verdict"] == "fail"
    assert report["aggregate_line"]["verdict"] == "not_met"
    threshold_failures = [
        failure for failure in report["failures"]
        if failure["code"] == "threshold_not_met"
        and failure["line_id"] == "aggregate:all_reasons_user"
    ]
    assert threshold_failures
    assert threshold_failures[0]["lever"] == gate.LEVER_ETA_PRICING
    # Legacy dataset comparability caveats are stated, not hidden.
    assert report["occupancy_basis"]["basis"] == gate.OCCUPANCY_BASIS_IN_FLIGHT_COUNT
    assert report["occupancy_basis"]["published"] is False
    reason_lines = {(line["reason"], line["phase"]): line for line in report["reason_lines"]}
    assert reason_lines[("prefill_eta_exceeded", "before_start")]["verdict"] == "unavailable"
    unknown = reason_lines[("prefill_eta_exceeded", "unknown")]
    assert unknown["n"] == 41
    assert unknown["phase_split_basis"] == "unavailable_pre_cross_tab_dataset"


def test_a_window_below_n30_reports_insufficient_evidence(gate):
    dataset = make_dataset(
        {"prefill_eta_exceeded": {"before_start": [0.5] * 10}},
        attribution_totals={"occupancy": 0, "capacity": 0, "predicted-warmth": 10},
    )
    report = gate.evaluate_gate(dataset, levers_live=[gate.LEVER_ETA_PRICING])
    assert report["aggregate_line"]["n"] == 10
    assert report["aggregate_line"]["verdict"] == "insufficient_evidence"
    assert report["verdict"] == "insufficient_evidence"


def test_gate_on_group1_dataset_reports_missing_stall_cost_and_legacy_umbrella(gate):
    dataset = json.loads(GROUP1_DATASET.read_text())
    report = gate.evaluate_gate(dataset)
    # The committed group-1 artefact predates the stall_cost block and the
    # reason split; the gate states that instead of fabricating 0 s/h.
    assert report["stall_cost_available"] is False
    assert report["aggregate_line"]["stall_seconds_per_hour"] is None
    assert report["aggregate_line"]["verdict"] == "unavailable_no_stall_cost"
    assert report["aggregate_line"]["n"] == 23
    # Its pre-split umbrella label is still rejected by the relabelling rule.
    assert "umbrella_label_present" in failure_codes(report)
    assert report["verdict"] == "fail"


def test_cli_exit_code_and_json_output(gate, tmp_path):
    dataset_path = tmp_path / "window.json"
    dataset_path.write_text(
        json.dumps(
            make_dataset(
                {"no_progress_watchdog": {"before_start": [1.0] * 40}}
            )
        )
    )
    result = subprocess.run(
        [sys.executable, str(GATE_SCRIPT), "--dataset", str(dataset_path), "--json"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["kind"] == "prefill_residual_gate"
    assert payload["verdict"] == "fail"
    assert "umbrella_label_present" in failure_codes(payload)


# ---------------------------------------------------------------------------
# AC7 — analysis-only, no proxy runtime import
# ---------------------------------------------------------------------------


def test_gate_imports_no_proxy_runtime_module(gate):
    tree = ast.parse(GATE_SCRIPT.read_text())
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {
        "__future__",
        "argparse",
        "json",
        "sys",
        "pathlib",
    }
    assert gate.WORK_ITEM == "LP-0MWM0CSDL008RB1E"
