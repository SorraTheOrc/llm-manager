"""Residency-retention effectiveness section — renderer contract.

Work item **LP-0MW3GL0HY000SOMZ** (report-renderer slice for parent
**LP-0MVZ9TQX4000DPTS** AC7 and AC9). This module is the **definition of
done** for the section: it pins the ``## Residency retention effectiveness``
section and the pre-change baseline captured in
:mod:`tests.residency_retention_baseline` (the shared field data re-exports
``scripts/residency_baseline``, the single source of truth the renderer
reads).

Two specs, two roles:

- :func:`test_report_renders_the_residency_retention_effectiveness_section`
  asserts the report renders every AC9 field against the pinned baseline —
  the contract the red-first slice (LP-0MW3GK8MX003LLMH) encoded as an
  ``xfail`` while the section did not exist.
- :func:`test_summary_json_key_set_is_additive` is a **guard**: ``summary_to_json``
  may only *add* keys. The parent AC9 comparison reads that JSON, so a
  renamed/removed/retyped key is a broken handoff even if the Markdown looks
  right.

The numbers asserted here are the pinned baseline values, not a live window.
No test reads a proxy log or the archived report — CI has neither.
"""

from __future__ import annotations

import re
import sys
from datetime import datetime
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

from tests import residency_retention_baseline as baseline  # noqa: E402

WINDOW_START = datetime(2026, 11, 1, 11, 9, 7)
WINDOW_END = datetime(2026, 11, 2, 11, 9, 7)

#: The slot geometry the analysed window ran; only used for the report's
#: config-driven sections and never asserted on here.
CONFIG = {"session_slot_pool_size": 2, "local_model_ctx_size": 262144}

TS = "2026-11-01 12:00:00,000"

# --- Residency decisions (one per class the section must distinguish) -------

RESIDENT_ADMIT = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=admit n_past_actual=49103 estimated_tokens=49103 "
    "reuse_ratio=1.0000 measurement=measured slot_owner_session=sess-a "
    "residency_source=measured_last_dispatch min_ratio=0.50 tenants=2 "
    "occupants=1 session=sess-a"
)
EVICTED_WITH_PREFIX = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=resident_prefix_insufficient n_past_actual=738 "
    "estimated_tokens=49103 reuse_ratio=0.0150 measurement=measured "
    "slot_owner_session=sess-b residency_source=measured_last_dispatch "
    "min_ratio=0.50 tenants=2 occupants=2 session=sess-b"
)
EVICTED_NO_SLOT = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=resident_prefix_insufficient n_past_actual=none "
    "estimated_tokens=49103 reuse_ratio=none measurement=unavailable:no_slot "
    "slot_owner_session=sess-b residency_source=non_resident min_ratio=0.50 "
    "tenants=2 occupants=2 session=sess-c"
)
UNMEASURED_STALE_VIEW = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=admit n_past_actual=none estimated_tokens=49103 "
    "reuse_ratio=none measurement=unavailable:stale_view "
    "slot_owner_session=sess-b residency_source=unknown min_ratio=0.50 "
    "tenants=2 occupants=2 session=sess-d"
)
TENANT_LIMIT = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=tenant_limit n_past_actual=none estimated_tokens=49103 "
    "reuse_ratio=none measurement=unavailable:no_slot "
    "slot_owner_session=sess-b residency_source=non_resident min_ratio=0.50 "
    "tenants=2 occupants=2 session=sess-e"
)

# --- ``unavailable:no_slot`` decisions by cause (LP-0MXHNB0N2002WBOT) --------
#
# The three causes are the acquisition outcomes behind the no-slot token. A
# pool_exhausted line also names the holders and their ages (AC2); the report
# only aggregates the cause, so the holder token is carried verbatim.
NO_SLOT_FIRST_DISPATCH = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=resident_prefix_insufficient n_past_actual=none "
    "estimated_tokens=49103 reuse_ratio=none "
    "slot_owner_session=none residency_source=non_resident "
    "measurement=unavailable:no_slot min_ratio=0.50 tenants=none "
    "occupants=0 session=sess-f slot_candidate=none new_tokens=none "
    "no_slot_cause=first_dispatch"
)
NO_SLOT_POOL_EXHAUSTED = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=resident_prefix_insufficient n_past_actual=none "
    "estimated_tokens=49103 reuse_ratio=none "
    "slot_owner_session=sess-a residency_source=non_resident "
    "measurement=unavailable:no_slot min_ratio=0.50 tenants=none "
    "occupants=0 session=sess-g slot_candidate=none new_tokens=none "
    "no_slot_cause=pool_exhausted "
    "no_slot_holders=sess-a@slot0:912.4s,sess-b@slot1:0.5s"
)
NO_SLOT_REASSIGNED = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=resident_prefix_insufficient n_past_actual=none "
    "estimated_tokens=49103 reuse_ratio=none "
    "slot_owner_session=none residency_source=non_resident "
    "measurement=unavailable:no_slot min_ratio=0.50 tenants=none "
    "occupants=0 session=sess-h slot_candidate=0 new_tokens=none "
    "no_slot_cause=reassigned_in_turn"
)

# --- Post-acceptance evictions (both a defect and a waste signal) -----------

POST_ACCEPTANCE_PREFILL_DEADLINE = (
    f"{TS} - ERROR - local_eviction_after_acceptance session=sess-a "
    "reason=prefill_deadline estimated_tokens=40000 new_tokens=39500 "
    "eta_prefill_s=148.1 elapsed_s=92.4 slot_id=1 llama_task_id=unknown "
    "endpoint=default"
)
POST_ACCEPTANCE_WATCHDOG = (
    f"{TS} - ERROR - local_eviction_after_acceptance session=sess-a "
    "reason=no_progress_watchdog estimated_tokens=40000 new_tokens=39500 "
    "eta_prefill_s=unknown elapsed_s=181.0 slot_id=1 llama_task_id=unknown "
    "endpoint=default"
)
#: Every baseline cause is present in this window, so a renderer that lists only
#: the window's causes still has to name each one the baseline compares against.
POST_ACCEPTANCE_CACHED_DEFICIT = (
    f"{TS} - ERROR - local_eviction_after_acceptance session=sess-a "
    "reason=measured_cache_deficit estimated_tokens=40000 new_tokens=150 "
    "eta_prefill_s=148.1 elapsed_s=12.0 slot_id=1 llama_task_id=unknown "
    "endpoint=default"
)
POST_ACCEPTANCE_IDLE_TIMEOUT = (
    f"{TS} - ERROR - local_eviction_after_acceptance session=sess-a "
    "reason=idle_timeout estimated_tokens=40000 new_tokens=39500 "
    "eta_prefill_s=unknown elapsed_s=300.0 slot_id=1 llama_task_id=unknown "
    "endpoint=default"
)
POST_ACCEPTANCE_LEASE_EVICTED = (
    f"{TS} - ERROR - local_eviction_after_acceptance session=sess-a "
    "reason=lease_evicted estimated_tokens=40000 new_tokens=39500 "
    "eta_prefill_s=unknown elapsed_s=0.0 slot_id=1 llama_task_id=unknown "
    "endpoint=default"
)

# --- Admission guard and routing-skip evidence ------------------------------

GUARD_ETA_REFUSAL = (
    f"{TS} - INFO - local_admission_guard decision=reject "
    "reason=eta_exceeds_budget enforced=true eta_prefill_s=468.0 "
    "budget_s=120.0 priority=low policy=reject model=Qwen3 samples=12 "
    "provider=local-qwen3 session=sess-a"
)
ROUTING_SKIP_INSUFFICIENT = (
    f"{TS} - INFO - routing_skip_local provider=local-qwen3 model=Qwen3 "
    "estimated_tokens=50000 cold_threshold=39594 warm_threshold=39594 "
    "new_tokens=50000 cached_ratio=0.02 reason=resident_prefix_insufficient "
    "→ skipping local, routing to next remote provider session=sess-b"
)

# --- Local throughput -------------------------------------------------------

LOCAL_STREAM_STARTED = (
    f"{TS} - INFO - Stream started: provider=local model=Qwen3 session=sess-a "
    "request=[{'type': 'text', 'text': 'warm the slot'}]"
)
LOCAL_STREAM_FINISHED = (
    f"{TS} - INFO - Stream finished: reason=stop tokens=30000/200/30200 "
    "session=sess-a provider=local model=Qwen3 "
    "request=[{'type': 'text', 'text': 'warm the slot'}]"
)

LINES = [
    RESIDENT_ADMIT,
    EVICTED_WITH_PREFIX,
    EVICTED_NO_SLOT,
    UNMEASURED_STALE_VIEW,
    TENANT_LIMIT,
    POST_ACCEPTANCE_PREFILL_DEADLINE,
    POST_ACCEPTANCE_WATCHDOG,
    POST_ACCEPTANCE_CACHED_DEFICIT,
    POST_ACCEPTANCE_IDLE_TIMEOUT,
    POST_ACCEPTANCE_LEASE_EVICTED,
    GUARD_ETA_REFUSAL,
    ROUTING_SKIP_INSUFFICIENT,
    LOCAL_STREAM_STARTED,
    LOCAL_STREAM_FINISHED,
]

#: Slot schedule for the window (only the config-driven sections read it;
#: no assertion depends on the buckets).
_SCHEDULE = bucketing.schedule_from_entries([("23:59", 8), ("10:00", 6)])


def _summary() -> aggregation.AnalysisResult:
    events = [
        event
        for event in (log_parser.parse_log_line(line) for line in LINES)
        if event is not None
    ]
    return aggregation.aggregate(events, WINDOW_START, WINDOW_END, _SCHEDULE)


def _section(report: str, heading: str) -> str:
    """Return the lines under *heading*, up to the next level-2 heading."""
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


def _normalise_label(text: str) -> str:
    """Compare labels regardless of markup: code spans, ``_`` and ``-``."""
    text = re.sub(r"[`_]", " ", text).replace("-", " ").lower()
    return " ".join(text.split())


def _row_for(section: str, label: str) -> str | None:
    wanted = _normalise_label(label)
    for line in section.splitlines():
        if line.lstrip().startswith("|") and wanted in _normalise_label(line):
            return line
    return None


def _digits(text: str) -> str:
    """Drop thousands separators and whitespace so token matching is shape-free."""
    return re.sub(r"[\s,]", "", text)


def _has_token(text: str, token: str) -> bool:
    return re.search(
        rf"(?<![\d.]){re.escape(token)}(?![\d.])", _digits(text)
    ) is not None


def _summary_from(lines: list[str]) -> aggregation.AnalysisResult:
    events = [
        event
        for event in (log_parser.parse_log_line(line) for line in lines)
        if event is not None
    ]
    return aggregation.aggregate(events, WINDOW_START, WINDOW_END, _SCHEDULE)


def test_report_renders_the_residency_retention_effectiveness_section(tmp_path):
    """AC9: the report renders every field against the pinned baseline.

    The nine fields (measured-ratio share, resident admits, evicted denials,
    post-acceptance evictions by cause, within-budget ETA/deadline refusals,
    ``resident_prefix_insufficient`` skips, wasted prefill tokens, local tokens
    processed, GPU busy) each carry a **baseline column**, and the
    post-acceptance causes stay individually addressable.
    """
    assert len(baseline.BASELINE_FIELDS) == 9, "nine AC9 fields must be pinned"

    report = reporting.build_report(
        _summary(),
        CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )
    section = _section(report, baseline.SECTION_HEADING)

    assert re.search(r"baseline", section, re.I), (
        "the section must carry a baseline column"
    )

    for field in baseline.BASELINE_FIELDS:
        row = _row_for(section, field.label)
        assert row is not None, f"no table row renders the {field.label!r} field"
        for token in field.tokens:
            assert _has_token(row, token), (
                f"the {field.label!r} row is missing baseline "
                f"{field.baseline!r}: {row!r}"
            )

    for reason in baseline.POST_ACCEPTANCE_EVICTIONS_BY_REASON:
        assert reason in section, (
            f"post-acceptance evictions must be broken down by cause; "
            f"{reason!r} is missing from the section"
        )


def test_report_renders_on_window_with_no_local_traffic(tmp_path):
    """AC7/AC9: a window with no local traffic still renders the section.

    An empty local window must not drop the measurement surface: every field
    row stays present with an explicit ``none`` / ``no decisions`` value
    (never a missing row), the cause table still names every baseline cause,
    and the report overall builds without error.
    """
    empty = aggregation.aggregate([], WINDOW_START, WINDOW_END, _SCHEDULE)
    report = reporting.build_report(
        empty,
        CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )

    section = _section(report, baseline.SECTION_HEADING)

    for field in baseline.BASELINE_FIELDS:
        row = _row_for(section, field.label)
        assert row is not None, f"no table row renders the {field.label!r} field"
        for token in field.tokens:
            assert _has_token(row, token), (
                f"the {field.label!r} row is missing baseline "
                f"{field.baseline!r}: {row!r}"
            )

    # Explicit none / no-decisions on the fields an empty window cannot price.
    assert "none" in section or "n/a" in section
    assert "no decisions" in section
    for reason in baseline.POST_ACCEPTANCE_EVICTIONS_BY_REASON:
        assert reason in section, f"cause {reason!r} must stay named on an empty window"


def test_measured_ratio_gate_is_judged_over_measurable_decisions(tmp_path):
    """AC4(a) (LP-0MVZ9U8E7007AXPL): the coverage gate uses the measurable denominator.

    Producer decision 2026-12-02: a decision with no slot at all, or with no
    prior measurement to reuse, has nothing that could have been measured, so
    it is excluded from the gate's denominator. This fixture has 5 decisions —
    2 measured, 2 `no_slot`, 1 `stale_view` — so 3 are measurable and the
    measurable share is 2/3 = 66.7 % (gate met), while the all-decisions share
    is 2/5 = 40.0 % and stays published as context only.
    """
    metrics = reporting._residency_effectiveness_metrics(_summary())

    assert metrics["residency_decisions"] == 5
    assert metrics["measured_decisions"] == 2
    assert metrics["unmeasurable_decisions"] == 2
    assert metrics["measurable_decisions"] == 3
    assert metrics["measured_ratio_share_measurable"] == pytest.approx(2 / 3)
    assert metrics["measured_ratio_share"] == pytest.approx(2 / 5)
    assert metrics["measured_ratio_gate"] == residency_baseline.MEASURED_RATIO_GATE
    assert metrics["measured_ratio_gate_met"] is True
    # A stale view is a defect on a decision that could have been measured, so
    # it must stay in the denominator and count against coverage.
    assert metrics["unmeasured_reasons"]["unavailable:stale_view"] == 1

    report = reporting.build_report(
        _summary(),
        CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )
    section = _section(report, baseline.SECTION_HEADING)
    gate_block = section.split("Measurement validity gate (AC4a)", 1)[1]
    assert "66.7 % (2 / 3)" in gate_block
    assert "2 of 5" in gate_block
    assert "40.0 % (2 / 5)" in gate_block
    assert "| Met |" in gate_block


def test_unmeasured_stale_views_count_against_the_gate(tmp_path):
    """A `stale_view` is a defect, not an excuse: it stays in the denominator.

    Twenty-one decisions — one measured, twenty `stale_view` — are all
    *measurable* (a stale snapshot is a freshness defect, not an absence of
    anything to measure), so coverage is 1/21 = 4.8 %, below the 5 % gate, and
    the window reads **Unmet**. If `stale_view` were excused from the
    denominator the share would be 100 % and the gate would pass — exactly the
    silent re-basing the published denominator exists to prevent.
    """
    lines = [RESIDENT_ADMIT] + [UNMEASURED_STALE_VIEW] * 20
    events = [
        event
        for event in (log_parser.parse_log_line(line) for line in lines)
        if event is not None
    ]
    summary = aggregation.aggregate(events, WINDOW_START, WINDOW_END, _SCHEDULE)
    metrics = reporting._residency_effectiveness_metrics(summary)

    assert metrics["residency_decisions"] == 21
    assert metrics["measured_decisions"] == 1
    assert metrics["unmeasurable_decisions"] == 0
    assert metrics["measurable_decisions"] == 21
    assert metrics["measured_ratio_share_measurable"] == pytest.approx(1 / 21)
    assert metrics["measured_ratio_gate_met"] is False

    report = reporting.build_report(
        summary,
        CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )
    gate_block = _section(report, baseline.SECTION_HEADING).split(
        "Measurement validity gate (AC4a)", 1
    )[1]
    assert "4.8 % (1 / 21)" in gate_block
    assert "| **Unmet** |" in gate_block


def test_measured_ratio_gate_cannot_be_evaluated_without_measurable_decisions(tmp_path):
    """All decisions unmeasurable ⇒ no share, no verdict, and the report says so."""
    events = [
        event
        for event in (
            log_parser.parse_log_line(line)
            for line in (EVICTED_NO_SLOT, TENANT_LIMIT)
        )
        if event is not None
    ]
    summary = aggregation.aggregate(events, WINDOW_START, WINDOW_END, _SCHEDULE)
    metrics = reporting._residency_effectiveness_metrics(summary)

    assert metrics["residency_decisions"] == 2
    assert metrics["measurable_decisions"] == 0
    assert metrics["measured_ratio_share_measurable"] is None
    assert metrics["measured_ratio_gate_met"] is None

    report = reporting.build_report(
        summary,
        CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )
    section = _section(report, baseline.SECTION_HEADING)
    assert "no **measurable** decisions" in section


def test_measured_ratio_gate_baseline_is_pinned_to_the_archived_window():
    """The gate's baseline round-trips: 93 measured of 5,562 measurable = 1.7 %."""
    measurable = residency_baseline.BASELINE_MEASURABLE
    assert measurable["decisions"] == 14_043
    assert measurable["unmeasurable_no_slot"] == 8_090
    assert measurable["unmeasurable_no_prior_measurement"] == 391
    assert measurable["measurable"] == 5_562
    assert residency_baseline.BASELINE_VALUES["measured_ratio_share_measurable"] == (
        pytest.approx(93 / 5_562)
    )
    assert residency_baseline.BASELINE_VALUES["measured_ratio_gate"] == 0.05
    assert (
        residency_baseline.BASELINE_VALUES["measured_ratio_share_measurable"]
        > residency_baseline.BASELINE_VALUES["measured_ratio_share"]
    )


def test_summary_json_key_set_is_additive():
    """AC9/additive: the JSON summary only ever grows.

    The downstream comparison (LP-0MVZ9U8E7007AXPL) reads ``summary_to_json``,
    so the renderer slice may add keys but must not rename, remove or retype
    any pre-change key. A Markdown-only change is not enough.
    """
    payload = reporting.summary_to_json(_summary())

    missing = baseline.PRE_CHANGE_SUMMARY_KEYS - set(payload)
    assert not missing, f"pre-change summary key(s) disappeared: {sorted(missing)}"

    for key, expected_type in baseline.PRE_CHANGE_KEY_TYPES.items():
        assert key in payload, f"pre-change key {key!r} disappeared"
        assert type(payload[key]).__name__ == expected_type, (
            f"pre-change key {key!r} was retyped: "
            f"expected {expected_type}, got {type(payload[key]).__name__}"
        )


#: The ``residency_effectiveness`` block's keys immediately before
#: LP-0MXHNB0N2002WBOT added the no-slot cause keys. The block may only grow:
#: the re-measurement item and the nightly report compare windows through it.
PRE_CHANGE_EFFECTIVENESS_KEYS = frozenset(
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
        "post_acceptance_evictions",
        "post_acceptance_evictions_by_reason",
        "resident_admits",
        "resident_prefix_insufficient_skips",
        "residency_decisions",
        "unmeasurable_decisions",
        "unmeasured_reasons",
        "wasted_prefill_tokens",
        "within_budget_refusals",
    }
)


def test_residency_effectiveness_no_slot_keys_are_additive():
    """AC3: the no-slot keys are additive — no existing block key changes.

    The pre-change key set stays present with the same names and types, and
    the three new keys are added. A renamed or retyped existing key would
    break the window-to-window comparison even if the Markdown still looked
    right.
    """
    payload = reporting.summary_to_json(_summary())["residency_effectiveness"]

    assert PRE_CHANGE_EFFECTIVENESS_KEYS <= set(payload), (
        "a pre-change residency_effectiveness key disappeared: "
        f"{sorted(PRE_CHANGE_EFFECTIVENESS_KEYS - set(payload))}"
    )
    # Stable, data-independent types — the optional/None-able figures
    # (gpu_busy_share, measured_ratio_share, …) are covered by the key-set
    # superset assertion above.
    stable_types = {
        "residency_decisions": int,
        "measured_decisions": int,
        "measurable_decisions": int,
        "unmeasurable_decisions": int,
        "unmeasured_reasons": dict,
        "measured_ratio_gate": float,
        "resident_admits": int,
        "evicted_denials": int,
        "post_acceptance_evictions": int,
        "post_acceptance_evictions_by_reason": dict,
        "within_budget_refusals": int,
        "resident_prefix_insufficient_skips": int,
        "wasted_prefill_tokens": int,
        "local_tokens_processed": int,
        "local_input_tokens": int,
        "local_output_tokens": int,
        "baseline": dict,
    }
    for key, expected_type in stable_types.items():
        assert type(payload[key]) is expected_type, (
            f"pre-change key {key!r} was retyped: expected "
            f"{expected_type.__name__}, got {type(payload[key]).__name__}"
        )
    for key in (
        "no_slot_causes",
        "no_slot_cause_shares",
        "slot_pool_exhaustion_share",
    ):
        assert key in payload, f"the new key {key!r} is missing"


def test_report_aggregates_no_slot_causes_by_acquisition_outcome(tmp_path):
    """AC1/AC4: counts and shares per cause, in the report and the JSON.

    Two first dispatches, one exhausted pool and one re-assignment make up the
    four no-slot decisions: 50.0 % / 25.0 % / 25.0 %, with the pool-exhaustion
    share at 25.0 %. The rendered table and the machine-readable block read the
    same computation, so they cannot disagree.
    """
    summary = _summary_from(
        [
            NO_SLOT_FIRST_DISPATCH,
            NO_SLOT_FIRST_DISPATCH,
            NO_SLOT_POOL_EXHAUSTED,
            NO_SLOT_REASSIGNED,
        ]
    )
    metrics = reporting._residency_effectiveness_metrics(summary)

    assert metrics["no_slot_causes"] == {
        "first_dispatch": 2,
        "pool_exhausted": 1,
        "reassigned_in_turn": 1,
    }
    assert metrics["no_slot_cause_shares"] == {
        "first_dispatch": 0.5,
        "pool_exhausted": 0.25,
        "reassigned_in_turn": 0.25,
    }
    assert metrics["slot_pool_exhaustion_share"] == pytest.approx(0.25)

    payload = reporting.summary_to_json(summary)["residency_effectiveness"]
    assert payload["no_slot_causes"] == metrics["no_slot_causes"]
    assert payload["no_slot_cause_shares"] == metrics["no_slot_cause_shares"]
    assert payload["slot_pool_exhaustion_share"] == pytest.approx(0.25)

    report = reporting.build_report(
        summary,
        CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )
    section = _section(report, baseline.SECTION_HEADING)

    for cause, expected in (
        ("first_dispatch", "50.0%"),
        ("pool_exhausted", "25.0%"),
        ("reassigned_in_turn", "25.0%"),
    ):
        row = _row_for(section, cause)
        assert row is not None, f"no table row renders the {cause!r} cause"
        assert _has_token(row, expected.rstrip("%")), (
            f"the {cause!r} row is missing its share {expected!r}: {row!r}"
        )


def test_no_slot_cause_table_names_every_cause_even_on_a_quiet_window(tmp_path):
    """AC4/AC5: every cause stays named (explicit ``none``) when there are none.

    A window with zero no-slot decisions still renders the by-cause table, one
    row per closed-vocabulary cause, each with ``none`` rather than a missing
    row — so a quiet window stays auditable and a cause never disappears.
    """
    quiet = aggregation.aggregate([], WINDOW_START, WINDOW_END, _SCHEDULE)
    metrics = reporting._residency_effectiveness_metrics(quiet)
    assert metrics["no_slot_causes"] is None
    assert metrics["no_slot_cause_shares"] is None
    assert metrics["slot_pool_exhaustion_share"] is None

    payload = reporting.summary_to_json(quiet)["residency_effectiveness"]
    for key in (
        "no_slot_causes",
        "no_slot_cause_shares",
        "slot_pool_exhaustion_share",
    ):
        assert key in payload, f"a quiet window must still report {key!r}"
        assert payload[key] is None, (
            f"{key!r} must report none, not a fabricated value: {payload[key]!r}"
        )

    report = reporting.build_report(
        quiet,
        CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )
    section = _section(report, baseline.SECTION_HEADING)
    for cause in ("first_dispatch", "pool_exhausted", "reassigned_in_turn"):
        row = _row_for(section, cause)
        assert row is not None, f"the quiet window drops the {cause!r} cause row"
        assert "none" in row, (
            f"the {cause!r} row must say none on a quiet window: {row!r}"
        )


def test_reference_doc_carries_the_measurement_provenance_baseline():
    """AC3: REFERENCE.md interprets the 0.7 % measured-ratio baseline.

    The reference document is where an operator reads what a 0.7 % share
    means, so it must name the figure, its provenance (93 of 14,043
    decisions) and its cause (no_slot / stale_view dominate pre-change). The
    figure must agree with the pinned baseline ``residency_baseline`` ships.
    """
    reference = (Path(__file__).resolve().parents[1] / "REFERENCE.md").read_text(
        encoding="utf-8"
    )
    assert baseline.SECTION_HEADING in reference
    section = reference.split(baseline.SECTION_HEADING, 1)[1]
    section = section.split("\n## ", 1)[0]

    for needle in ("0.7 %", "14,043", "no_slot", "stale_view"):
        assert needle in section, (
            f"REFERENCE.md effectiveness section must interpret {needle!r}"
        )
    # The figure stays in step with the frozen baseline the renderer ships.
    pinned = residency_baseline.BASELINE_VALUES["measured_ratio_share"]
    assert f"{pinned * 100:.1f} %" in section

