"""Residual attribution surface in the residency-retention report.

LP-0MXBECOW0007Q1PJ (parent LP-0MX5CMQY1005FDLM). The retention effectiveness
section already prints the per-``measurement=``-reason counts; this contract
pins the additive attribution block built from
:mod:`attribute_residency_residuals`: the ``stale_view`` and
``no_prior_measurement`` class tables, the ``no_slot`` cause split beside them,
the dominant-cause disposition sentence, and the additive JSON keys.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregation  # noqa: E402
import attribute_residency_residuals as attribution  # noqa: E402
import bucketing  # noqa: E402
import log_parser  # noqa: E402
import reporting  # noqa: E402
import residency_baseline  # noqa: E402

from tests import fixtures  # noqa: E402
from tests import residency_retention_baseline as baseline  # noqa: E402

WINDOW_START = datetime(2026, 11, 1, 11, 9, 7)
WINDOW_END = datetime(2026, 11, 2, 11, 9, 7)
BASE = datetime(2026, 11, 1, 12, 0, 0)
CONFIG = {"session_slot_pool_size": 2, "local_model_ctx_size": 262144}
_SCHEDULE = bucketing.schedule_from_entries([("23:59", 8), ("10:00", 6)])


def _decision_line(
    moment: datetime,
    session: str,
    *,
    measurement: str,
    decision: str = "unmeasured_residency_cold",
    no_slot_cause: str | None = None,
    snapshot_age: str | None = None,
    refresh_outcome: str | None = None,
) -> str:
    line = fixtures.residency_decision_line(
        moment,
        session,
        measurement=measurement,
        decision=decision,
        residency_source="unknown",
    )
    if no_slot_cause is not None:
        line += f" no_slot_cause={no_slot_cause}"
    if snapshot_age is not None:
        line += f" residency_snapshot_age_s={snapshot_age}"
    if refresh_outcome is not None:
        line += f" residency_refresh_outcome={refresh_outcome}"
    return line


def _summary_from(lines: list[str]) -> aggregation.AnalysisResult:
    events = [
        event
        for event in (log_parser.parse_log_line(line) for line in lines)
        if event is not None
    ]
    return aggregation.aggregate(events, WINDOW_START, WINDOW_END, _SCHEDULE)


def _section(report: str, heading: str) -> str:
    lines = report.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.strip() == heading), None
    )
    assert start is not None, f"{heading!r} section is missing from the report"
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return "\n".join(lines[start:end])


def _fixture_lines() -> list[str]:
    """A fixture window with one stale_view, one no_prior and three no_slot."""
    return [
        fixtures.status_request_line(
            BASE - timedelta(seconds=1),
            snapshot_age_seconds=40.0,
            snapshot_source="snapshot",
        ),
        _decision_line(
            BASE, "sess-stale", measurement="unavailable:stale_view"
        ),
        _decision_line(
            BASE + timedelta(seconds=1),
            "sess-np",
            measurement="unavailable:no_prior_measurement",
            decision="admit",
        ),
        _decision_line(
            BASE + timedelta(seconds=2),
            "sess-ns-1",
            measurement="unavailable:no_slot",
            decision="resident_prefix_insufficient",
            no_slot_cause="first_dispatch",
        ),
        _decision_line(
            BASE + timedelta(seconds=3),
            "sess-ns-2",
            measurement="unavailable:no_slot",
            decision="resident_prefix_insufficient",
            no_slot_cause="first_dispatch",
        ),
        _decision_line(
            BASE + timedelta(seconds=4),
            "sess-ns-3",
            measurement="unavailable:no_slot",
            decision="resident_prefix_insufficient",
            no_slot_cause="pool_exhausted",
        ),
    ]


def _report(summary, tmp_path: Path) -> str:
    return reporting.build_report(
        summary,
        CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )


def test_rendered_attribution_tables_reconcile_with_the_measurement_breakdown(
    tmp_path: Path,
):
    """AC: the per-class counts sum to the existing per-reason counts."""
    summary = _summary_from(_fixture_lines())
    _measured, reasons = reporting._residency_measurement_breakdown(summary)
    metrics = reporting._residency_effectiveness_metrics(summary)

    stale = metrics["stale_view_attribution"]
    no_prior = metrics["no_prior_attribution"]
    assert stale["decisions"] == reasons["unavailable:stale_view"] == 1
    assert no_prior["decisions"] == reasons["unavailable:no_prior_measurement"] == 1
    assert sum(c["decisions"] for c in stale["by_class"].values()) == 1
    assert sum(c["decisions"] for c in no_prior["by_class"].values()) == 1
    assert stale["by_class"]["refresh_stalled"]["decisions"] == 1
    assert stale["by_class"]["refresh_stalled"]["share"] == pytest.approx(1.0)
    assert no_prior["by_class"]["first_turn_only"]["decisions"] == 1
    assert no_prior["by_class"]["first_turn_only"]["sessions"] == 1
    assert no_prior["by_class"]["first_turn_only"]["share"] == pytest.approx(1.0)

    section = _section(
        _report(summary, tmp_path), residency_baseline.SECTION_HEADING
    )
    # Every closed-vocabulary class is named even when its count is zero.
    for cls in attribution.STALE_VIEW_CLASSES:
        assert f"`{cls}`" in section
    for cls in attribution.NO_PRIOR_CLASSES:
        assert f"`{cls}`" in section
    assert "refresh_stalled" in section
    assert "first_turn_only" in section

    # The no-slot cause split is rendered beside the two residual tables and
    # names its acquisition-outcome labels.
    for cause, label in residency_baseline.NO_SLOT_CAUSE_LABELS.items():
        assert cause in section
        assert label in section


def test_dominant_cause_sentence_names_a_fixed_disposition(tmp_path: Path):
    """AC: the sentence names the dominant cause and its disposition."""
    summary = _summary_from(
        [
            fixtures.status_request_line(
                BASE - timedelta(seconds=1),
                snapshot_age_seconds=40.0,
                snapshot_source="snapshot",
            ),
            _decision_line(
                BASE, "sess-stale", measurement="unavailable:stale_view"
            ),
        ]
    )
    metrics = reporting._residency_effectiveness_metrics(summary)
    dominant = metrics["dominant_residual_cause"]
    assert dominant["residual"] == "stale_view"
    assert dominant["cause"] == "refresh_stalled"
    assert dominant["disposition"] == "fixed"
    assert dominant["linked_work_item"] == "LP-0MXBECO6U003HK6O"

    section = _section(
        _report(summary, tmp_path), residency_baseline.SECTION_HEADING
    )
    assert "Dominant residual cause" in section
    assert "fixed" in section
    assert "LP-0MXBECO6U003HK6O" in section


def test_dominant_cause_sentence_names_an_accepted_disposition(tmp_path: Path):
    """AC: an accepted cause is named in the rendered sentence."""
    summary = _summary_from(_fixture_lines())
    metrics = reporting._residency_effectiveness_metrics(summary)
    dominant = metrics["dominant_residual_cause"]
    assert dominant["residual"] == "no_slot"
    assert dominant["cause"] == "first_dispatch"
    assert dominant["disposition"] == "accepted"

    section = _section(
        _report(summary, tmp_path), residency_baseline.SECTION_HEADING
    )
    assert "Dominant residual cause" in section
    assert "accepted" in section


def test_dominant_cause_sentence_names_a_linked_work_item(tmp_path: Path):
    """AC: an unclassified cause links the follow-up work item."""
    summary = _summary_from(
        [
            _decision_line(
                BASE, "sess-unclassified", measurement="unavailable:stale_view"
            )
        ]
    )
    metrics = reporting._residency_effectiveness_metrics(summary)
    dominant = metrics["dominant_residual_cause"]
    assert dominant["cause"] == "unclassified"
    assert dominant["disposition"] == "linked"
    assert dominant["linked_work_item"]

    section = _section(
        _report(summary, tmp_path), residency_baseline.SECTION_HEADING
    )
    assert "Dominant residual cause" in section
    assert dominant["linked_work_item"] in section


def test_zero_residual_window_renders_no_residual_line_and_none_rows(
    tmp_path: Path,
):
    """AC: zero residuals print an explicit no-residual line, not empty tables."""
    summary = aggregation.aggregate([], WINDOW_START, WINDOW_END, _SCHEDULE)
    metrics = reporting._residency_effectiveness_metrics(summary)
    assert metrics["stale_view_attribution"]["decisions"] == 0
    assert metrics["no_prior_attribution"]["decisions"] == 0
    assert metrics["stale_view_attribution"]["zero"] is True
    assert metrics["no_prior_attribution"]["zero"] is True
    assert metrics["dominant_residual_cause"] is None

    payload = reporting.summary_to_json(summary)["residency_effectiveness"]
    assert payload["stale_view_attribution"]["zero"] is True
    assert payload["no_prior_attribution"]["zero"] is True

    section = _section(
        _report(summary, tmp_path), residency_baseline.SECTION_HEADING
    )
    assert "no residual" in section.lower()
    for cls in attribution.STALE_VIEW_CLASSES:
        assert f"`{cls}`" in section
    for cls in attribution.NO_PRIOR_CLASSES:
        assert f"`{cls}`" in section


def test_zero_no_prior_measurement_residual_is_recorded(tmp_path: Path):
    """Scope update: a window with only no_slot decisions records no_prior=0."""
    summary = _summary_from(
        [
            _decision_line(
                BASE + timedelta(seconds=2),
                "sess-ns-1",
                measurement="unavailable:no_slot",
                decision="resident_prefix_insufficient",
                no_slot_cause="first_dispatch",
            )
        ]
    )
    metrics = reporting._residency_effectiveness_metrics(summary)
    assert metrics["no_prior_attribution"]["decisions"] == 0
    assert metrics["no_prior_attribution"]["zero"] is True

    section = _section(
        _report(summary, tmp_path), residency_baseline.SECTION_HEADING
    )
    no_prior_line = next(
        line for line in section.splitlines() if "no_prior" in line and "zero" in line
    )
    assert "no_prior" in no_prior_line


def test_attribution_json_keys_are_additive_and_match_the_renderer():
    """AC: additive JSON keys expose both breakdowns; old keys are untouched."""
    summary = _summary_from(_fixture_lines())
    payload = reporting.summary_to_json(summary)["residency_effectiveness"]

    assert baseline.PRE_CHANGE_SUMMARY_KEYS <= set(
        reporting.summary_to_json(summary)
    )
    assert PRE_REPORT_EFFECTIVENESS_KEYS <= set(payload)
    for key, expected_type in (
        ("stale_view_attribution", dict),
        ("no_prior_attribution", dict),
        ("dominant_residual_cause", dict),
    ):
        assert key in payload
        assert type(payload[key]) is expected_type

    metrics = reporting._residency_effectiveness_metrics(summary)
    for key in (
        "stale_view_attribution",
        "no_prior_attribution",
        "dominant_residual_cause",
    ):
        assert payload[key] == metrics[key]


#: The ``residency_effectiveness`` keys present immediately before this item's
#: attribution block: it may only grow.
PRE_REPORT_EFFECTIVENESS_KEYS = frozenset(
    {
        "baseline",
        "evicted_denials",
        "gpu_busy_share",
        "local_input_tokens",
        "local_output_tokens",
        "local_tokens_processed",
        "measurable_decisions",
        "measured_decisions",
        "measured_ratio_gate",
        "measured_ratio_gate_met",
        "measured_ratio_share",
        "measured_ratio_share_measurable",
        "no_slot_cause_shares",
        "no_slot_causes",
        "post_acceptance_evictions",
        "post_acceptance_evictions_by_reason",
        "resident_admits",
        "resident_prefix_insufficient_skips",
        "residency_decisions",
        "slot_pool_exhaustion_share",
        "unmeasurable_decisions",
        "unmeasured_reasons",
        "wasted_prefill_tokens",
        "within_budget_refusals",
    }
)


def test_decision_provenance_fields_attribute_refresh_outcome():
    """The decision-line provenance fields classify without time correlation."""
    summary = _summary_from(
        [
            _decision_line(
                BASE,
                "sess-provenance",
                measurement="unavailable:stale_view",
                snapshot_age="40.000",
                refresh_outcome="poll_timeout",
            )
        ]
    )
    metrics = reporting._residency_effectiveness_metrics(summary)
    stale = metrics["stale_view_attribution"]
    assert stale["by_class"]["refresh_stalled"]["decisions"] == 1
    assert stale["by_refresh_outcome"]["poll_timeout"] == 1


def test_every_class_has_a_disposition():
    """Every closed-vocabulary cause carries a disposition."""
    for cls in attribution.STALE_VIEW_CLASSES:
        assert cls in residency_baseline.STALE_VIEW_DISPOSITIONS
    for cls in attribution.NO_PRIOR_CLASSES:
        assert cls in residency_baseline.NO_PRIOR_DISPOSITIONS
    for cls in residency_baseline.NO_SLOT_CAUSE_VOCABULARY:
        assert cls in residency_baseline.NO_SLOT_DISPOSITIONS
