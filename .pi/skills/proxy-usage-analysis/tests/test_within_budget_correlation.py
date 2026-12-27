"""Implementation-slice contract for the within-budget decomposition/correlation.

Work item **LP-0MXBETWJE003WR8U** (parent **LP-0MX5CN1ST00631Q7** AC1/AC2/AC4).
The red-first contract lives in ``test_within_budget_decomposition.py`` (slice
LP-0MXBETTNK0009ABQ); this module pins the implementation slice's own
obligations beyond that pinned shape:

- the parser reads the governing-bound / pricing-ratio / gate-occupancy
  fields (``bound_s``, ``deadline_budget_s``, ``eta_pricing_ratio``,
  ``gate_occupancy``) additively — the AC2 comparison dimensions — and leaves
  them ``None`` on pre-change lines;
- the window side of each correlation dimension reflects those parsed fields;
- the driving-term classification picks each of the three closed-vocabulary
  terms on its own evidence (occupancy hold, prompt's own prefill ETA,
  predicted-vs-measured ratio) and degrades gracefully on an empty window;
- the rendered section carries the decomposition table (baseline vs window,
  delta), the correlation table, the named driving term and the measured-basis
  limitation;
- the frozen baseline module pins the per-reason split (summing to 429) and
  covers every correlation dimension, marking the unrecorded ones honestly.

No production log is read: every window is parsed through
``log_parser.parse_log_line`` + ``aggregation.aggregate``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregation  # noqa: E402
import bucketing  # noqa: E402
import log_parser  # noqa: E402
import reporting  # noqa: E402
import residency_baseline  # noqa: E402

from tests.test_within_budget_decomposition import (  # noqa: E402
    BASELINE_WINDOW_END,
    BASELINE_WINDOW_START,
    CORRELATION_WINDOW_END,
    CORRELATION_WINDOW_START,
    FROZEN_BASELINE_SPLIT,
    _correlation_fixture_lines,
    _guard_line,
    _population_lines,
    _summary_from,
)

#: The slot geometry the report's config-driven sections need; no assertion
#: here depends on it.
CONFIG = {"session_slot_pool_size": 2, "local_model_ctx_size": 262144}

GUARD_LINE_WITH_BOUND_FIELDS = (
    "2026-11-30 10:00:00,123 - INFO - local_admission_guard "
    "decision=reject reason=eta_exceeds_budget_direct enforced=true "
    "eta_prefill_s=8.2 eta_occupancy_s=29.3 occupant_hold_s=29.3 "
    "projected_wait_s=37.5 budget_s=120.0 bound_s=30.0 deadline_s=180.0 "
    "deadline_budget_s=171.0 new_tokens=5000 budget_tokens=25000 "
    "busy_slots=1 in_flight_prefills=1 gate_occupancy=1 free_slot=true "
    "priority=low policy=reject model=Qwen3 samples=6 provider=local-qwen3 "
    "session=sess-corr-0 eta_pricing_basis=predicted eta_pricing_ratio=0.0000"
)


def _section(report: str, heading: str) -> str:
    start = report.index(heading)
    rest = report[start + len(heading):]
    nxt = rest.find("\n## ")
    return rest if nxt < 0 else rest[:nxt]


# --- Parser: the AC2 comparison dimensions are read additively ---------------


def test_parser_reads_governing_bound_pricing_ratio_and_gate_occupancy():
    """The four AC2 dimension fields parse off the guard line."""
    event = log_parser.parse_log_line(GUARD_LINE_WITH_BOUND_FIELDS)

    assert event is not None
    assert event.kind == "local_admission_guard"
    assert event.bound_s == "30.0"
    assert event.deadline_budget_s == "171.0"
    assert event.eta_pricing_ratio == "0.0000"
    assert event.gate_occupancy == 1
    # The new fields never shadow the pre-existing budget_s.
    assert event.budget_s == "120.0"
    assert event.free_slot == "true"
    assert event.eta_pricing_basis == "predicted"


def test_pre_change_guard_lines_leave_the_new_fields_none():
    """Absent fields stay ``None`` — never a fabricated default."""
    pre_change = (
        "2026-11-30 10:00:00,123 - INFO - local_admission_guard "
        "decision=reject reason=eta_exceeds_budget enforced=true "
        "eta_prefill_s=25.0 eta_occupancy_s=25.0 budget_s=10.0 "
        "free_slot=false session=sess-legacy"
    )
    event = log_parser.parse_log_line(pre_change)

    assert event is not None
    assert event.bound_s is None
    assert event.deadline_budget_s is None
    assert event.eta_pricing_ratio is None
    assert event.gate_occupancy is None
    assert event.budget_s == "10.0"


# --- Correlation: the window side reflects the parsed fields ----------------


def test_correlation_window_side_reflects_the_parsed_guard_fields():
    """Each dimension's window side is computed from the parsed fields.

    The fixture is six representative free-slot refusals (occupancy 29.3 s
    above own prefill ETA 8.2 s, bound 30 s vs deadline budget 171 s, predicted
    at a fully cold ratio) plus one measured-basis refusal (occupancy 26.0 s,
    ratio 0.62).
    """
    summary = _summary_from(
        _correlation_fixture_lines(), CORRELATION_WINDOW_START,
        CORRELATION_WINDOW_END,
    )
    correlation = reporting.summary_to_json(summary)[
        "residency_effectiveness"
    ]["within_budget_correlation"]

    decision_path = correlation["decision_path"]["window"]
    assert decision_path["free_slot_share"] == pytest.approx(1.0)
    assert decision_path["queued_share"] == 0.0
    assert decision_path["unknown_share"] == 0.0

    occupancy = correlation["occupancy_term"]["window"]
    assert occupancy["eta_occupancy_s_mean"] == pytest.approx(
        (6 * 29.3 + 26.0) / 7
    )
    assert occupancy["occupant_hold_s_mean"] == pytest.approx(
        (6 * 29.3 + 26.0) / 7
    )
    assert occupancy["occupancy_dominant_share"] == pytest.approx(1.0)
    assert occupancy["own_prefill_dominant_share"] == 0.0
    assert occupancy["zero_occupancy_share"] == 0.0

    bound = correlation["governing_bound"]["window"]
    assert bound["queue_bound_governs_share"] == pytest.approx(1.0)
    assert bound["bound_s_mean"] == pytest.approx(30.0)
    assert bound["deadline_budget_s_mean"] == pytest.approx(171.0)
    assert bound["gate_occupancy_zero_share"] == 0.0

    basis = correlation["pricing_basis"]["window"]
    assert basis["predicted_share"] == pytest.approx(6 / 7)
    assert basis["measured_share"] == pytest.approx(1 / 7)
    assert basis["unknown_share"] == 0.0

    ratio = correlation["pricing_ratio"]["window"]
    assert ratio["eta_pricing_ratio_mean"] == pytest.approx(0.62 / 7)
    assert ratio["fully_cold_predicted_share"] == pytest.approx(6 / 7)


def test_driving_term_is_own_prefill_eta_when_own_prefill_dominates():
    """A population whose own prefill ETA exceeds occupancy names that term."""
    lines = [
        _guard_line(
            window_start=CORRELATION_WINDOW_START,
            index=i,
            reason="eta_exceeds_budget_direct",
            session=f"sess-own-{i}",
            free_slot="true",
            eta_prefill_s=40.0,
            eta_occupancy_s=5.0,
            occupant_hold_s=5.0,
            eta_pricing_basis="predicted",
            eta_pricing_ratio=0.5,
        )
        for i in range(4)
    ]
    summary = _summary_from(lines, CORRELATION_WINDOW_START, CORRELATION_WINDOW_END)
    correlation = reporting.summary_to_json(summary)[
        "residency_effectiveness"
    ]["within_budget_correlation"]

    assert correlation["driving_term"] == "own_prefill_eta"
    assert "own prefill eta" in correlation["finding"].lower()


def test_driving_term_is_the_pricing_ratio_when_the_projection_is_balanced():
    """Equal own-prefill and occupancy terms leave the pricing ratio driving."""
    lines = [
        _guard_line(
            window_start=CORRELATION_WINDOW_START,
            index=i,
            reason="eta_exceeds_budget_direct",
            session=f"sess-ratio-{i}",
            free_slot="true",
            eta_prefill_s=12.0,
            eta_occupancy_s=12.0,
            occupant_hold_s=12.0,
            eta_pricing_basis="predicted",
            eta_pricing_ratio=0.0,
        )
        for i in range(3)
    ]
    summary = _summary_from(lines, CORRELATION_WINDOW_START, CORRELATION_WINDOW_END)
    correlation = reporting.summary_to_json(summary)[
        "residency_effectiveness"
    ]["within_budget_correlation"]

    assert correlation["occupancy_term"]["window"]["occupancy_dominant_share"] == 0.0
    assert correlation["occupancy_term"]["window"]["own_prefill_dominant_share"] == 0.0
    assert correlation["driving_term"] == "predicted_vs_measured_ratio"
    assert "pricing ratio" in correlation["finding"].lower()


def test_empty_window_correlation_is_present_json_safe_and_unattributed():
    """A quiet window keeps every key, fabricates no driver and round-trips."""
    empty = aggregation.aggregate(
        [], BASELINE_WINDOW_START, BASELINE_WINDOW_END,
        bucketing.schedule_from_entries([("23:59", 8), ("10:00", 6)]),
    )
    payload = reporting.summary_to_json(empty)["residency_effectiveness"]
    correlation = payload["within_budget_correlation"]

    assert payload["within_budget_decomposition_by_reason"] == {
        reason: 0 for reason in FROZEN_BASELINE_SPLIT
    }
    for dimension in (
        "decision_path",
        "occupancy_term",
        "governing_bound",
        "pricing_basis",
        "pricing_ratio",
    ):
        assert correlation[dimension]["window"] is not None
        assert correlation[dimension]["baseline"] is not None
    assert correlation["driving_term"] is None
    assert "no driving term" in correlation["finding"].lower()
    assert "no residency decisions" in correlation["limitation"].lower()
    assert json.loads(json.dumps(payload)) == payload


def test_limitation_reports_the_windows_measured_basis_share():
    """AC4: the measured-basis share is the explicit limitation figure.

    Two residency decisions (one measured admit, one ``no_slot`` denial) give
    a 50.00 % all-decisions share and a 100.00 % measurable share — the same
    two figures the post-deploy window reports as 1.84 % / 8.58 %.
    """
    lines = [
        "2026-11-01 12:00:00,000 - INFO - routing_resident_prefix "
        "provider=local model=Qwen3 decision=admit n_past_actual=49103 "
        "estimated_tokens=49103 reuse_ratio=1.0000 measurement=measured "
        "slot_owner_session=sess-a residency_source=measured_last_dispatch "
        "min_ratio=0.50 tenants=1 occupants=1 session=sess-a",
        "2026-11-01 12:05:00,000 - INFO - routing_resident_prefix "
        "provider=local model=Qwen3 decision=resident_prefix_insufficient "
        "n_past_actual=none estimated_tokens=49103 reuse_ratio=none "
        "measurement=unavailable:no_slot slot_owner_session=none "
        "residency_source=non_resident min_ratio=0.50 tenants=none "
        "occupants=0 session=sess-b slot_candidate=none new_tokens=none "
        "no_slot_cause=first_dispatch",
    ]
    summary = _summary_from(lines, BASELINE_WINDOW_START, BASELINE_WINDOW_END)
    limitation = reporting.summary_to_json(summary)[
        "residency_effectiveness"
    ]["within_budget_correlation"]["limitation"]

    assert "50.00% of residency decisions" in limitation
    assert "100.00% of measurable ones" in limitation


# --- Rendered section --------------------------------------------------------


def test_rendered_section_shows_decomposition_correlation_driver_and_limitation(
    tmp_path: Path,
):
    """The section renders the decomposition table, correlation, driver and
    limitation from the same metrics the JSON block publishes."""
    lines = _population_lines(
        {
            "eta_exceeds_budget": 2,
            "prefill_eta_exceeds_deadline": 1,
            "eta_exceeds_budget_direct": 4,
            "prefill_eta_exceeds_safety_budget": 1,
        },
        CORRELATION_WINDOW_START,
    )
    summary = _summary_from(lines, CORRELATION_WINDOW_START, CORRELATION_WINDOW_END)
    report = reporting.build_report(
        summary, CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )
    section = _section(report, residency_baseline.SECTION_HEADING)

    assert "Within-budget ETA/deadline refusals by guard reason" in section
    assert "| `eta_exceeds_budget_direct` | 106 | 4 | -102 |" in section
    assert "| **Within-budget total** | **429** | **8** |" in section
    assert "Correlation with the residency hold" in section
    assert "**Driving term:** `occupancy_hold`" in section
    assert "occupancy" in section.lower()
    assert "**Limitation.**" in section


def test_rendered_section_handles_a_quiet_window(tmp_path: Path):
    """An empty window renders the block with zeros and an explicit 'none'."""
    empty = aggregation.aggregate(
        [], BASELINE_WINDOW_START, BASELINE_WINDOW_END,
        bucketing.schedule_from_entries([("23:59", 8), ("10:00", 6)]),
    )
    report = reporting.build_report(
        empty, CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )
    section = _section(report, residency_baseline.SECTION_HEADING)

    assert "Within-budget ETA/deadline refusals by guard reason" in section
    assert "**Driving term:** none" in section
    assert "**Limitation.** No residency decisions" in section


# --- Frozen baseline module --------------------------------------------------


def test_baseline_module_pins_the_frozen_split_and_correlation_dimensions():
    """The frozen split sums to 429 and every correlation dimension exists."""
    split = residency_baseline.WITHIN_BUDGET_REFUSALS_BY_REASON

    assert split == FROZEN_BASELINE_SPLIT
    assert sum(split.values()) == 429
    assert split == residency_baseline.BASELINE_VALUES[
        "within_budget_decomposition_by_reason"
    ]
    assert set(split) == set(reporting.WITHIN_BUDGET_ETA_DEADLINE_REASONS)

    correlation = residency_baseline.WITHIN_BUDGET_CORRELATION_BASELINE
    assert set(correlation) == {
        "decision_path",
        "occupancy_term",
        "governing_bound",
        "pricing_basis",
        "pricing_ratio",
    }
    assert correlation["decision_path"]["direct_free_slot_refusals"] == 106
    assert correlation["decision_path"]["queued_path_refusals"] == 142
    assert correlation["decision_path"]["deadline_reason_refusals"] == 181
    assert correlation["decision_path"]["direct_free_slot_share"] == pytest.approx(
        106 / 429
    )
    # The baseline window predates the occupancy / bound / pricing fields:
    # recorded as absent, never fabricated into a comparison value.
    for dimension in (
        "occupancy_term",
        "governing_bound",
        "pricing_basis",
        "pricing_ratio",
    ):
        assert correlation[dimension]["recorded"] is False
        assert correlation[dimension]["detail"]
