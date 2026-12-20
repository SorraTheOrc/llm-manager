"""Frozen pre-change baseline for the ``## Residency retention effectiveness`` section.

Parent epic **LP-0MVZ9TQX4000DPTS** AC9: the report measures the residency
retention change's effectiveness, per window, *against the pre-change
baseline*. Every value in this module is the pre-change measurement captured
by the test-first slice **LP-0MW3GK8MX003LLMH**, so a later window can be read
against it without hunting through archived reports.

This module is the **single source of truth** for that baseline: the rendered
section (:func:`reporting._append_residency_effectiveness_section`) and the
additive ``residency_effectiveness`` ``summary_to_json`` block read it
directly, and the red-first test module
``tests/residency_retention_baseline.py`` re-exports it — the renderer, the
JSON and the tests can never disagree.

Reference window
----------------

``2026-11-01 11:09:07 → 2026-11-02 11:09:07`` (24.0 h) — the window the parent
item's AC9 baseline was captured from. Source of truth is the archived nightly
report ``/home/rgardler/proxy-usage-reports/2026-11-03/report.md`` (generated
2026-11-02 11:09:54); the window's raw logs have rotated out of retention.
The full derivation, reproduction commands and a per-field reading guide live
in ``tests/residency_retention_baseline.py`` (module docstring).
"""

from __future__ import annotations

from typing import NamedTuple

#: ``## Residency retention effectiveness`` — the section this baseline feeds.
SECTION_HEADING = "## Residency retention effectiveness"

#: Reference window the baseline was captured over.
REFERENCE_WINDOW_START = "2026-11-01 11:09:07"
REFERENCE_WINDOW_END = "2026-11-02 11:09:07"

#: Archived report that is the reproducible source for every value below.
REFERENCE_REPORT = "/home/rgardler/proxy-usage-reports/2026-11-03/report.md"


class BaselineField(NamedTuple):
    """One row of the effectiveness section and its pre-change baseline.

    ``label`` is the human label the renderer must print; ``tokens`` are
    format-agnostic substrings (digits only, no separators) the row must
    contain so a ``37,954,924`` / ``37954924`` rendering both match; ``baseline``
    is the canonical rendering of the frozen pre-change value; ``interpretation``
    is the short per-field reading line the section prints.
    """

    key: str
    label: str
    baseline: str
    tokens: tuple[str, ...]
    interpretation: str


#: The nine AC9 fields, in report order. ``baseline`` is the canonical
#: rendering of the frozen pre-change value.
BASELINE_FIELDS: tuple[BaselineField, ...] = (
    BaselineField(
        "measured_ratio_share",
        "Measured-ratio share",
        "0.7 %",
        ("0.7",),
        "share of residency decisions carrying a numeric reuse ratio; the "
        "unmeasured remainder is attributable by `measurement=` (no_slot / "
        "stale_view dominate pre-change)",
    ),
    BaselineField(
        "resident_admits",
        "Resident admits",
        "49",
        ("49",),
        "dispatches admitted with a measured resident prefix at/above the "
        "configured min_ratio",
    ),
    BaselineField(
        "evicted_denials",
        "Evicted denials",
        "8,134",
        ("8134",),
        "decisions denied because the session held no usable resident prefix "
        "(measured below threshold or no slot at all) — every "
        "`resident_prefix_insufficient` decision",
    ),
    BaselineField(
        "post_acceptance_evictions",
        "Post-acceptance evictions",
        "254",
        ("254",),
        "accepted local dispatches evicted before their first byte — a defect "
        "signal, not churn; see the cause table below",
    ),
    BaselineField(
        "within_budget_refusals",
        "Within-budget ETA/deadline refusals",
        "429",
        ("429",),
        "within-token-budget prompts refused on prompt-eval ETA/deadline "
        "grounds (token-budget refusals excluded)",
    ),
    BaselineField(
        "resident_prefix_insufficient_skips",
        "resident_prefix_insufficient skips",
        "7,764",
        ("7764",),
        "routing_skip_local events with this reason — counted per skip, not "
        "per residency decision, so it is a different counter from evicted "
        "denials above",
    ),
    BaselineField(
        "wasted_prefill_tokens",
        "Wasted prefill tokens",
        "796,993",
        ("796993",),
        "priced prefill tokens computed then discarded by deadline "
        "cancellations (wasted_compute definition)",
    ),
    BaselineField(
        "local_tokens_processed",
        "Local tokens processed",
        "37,954,924",
        ("37954924",),
        "measured local prompt + completion tokens from the by-provider token "
        "attribution",
    ),
    BaselineField(
        "gpu_busy_share",
        "GPU busy",
        "66.4 %",
        ("66.4",),
        "power-based GPU activity share (hardware telemetry, not the "
        "log-derived local_busy figure)",
    ),
)

#: Frozen pre-change post-acceptance eviction counts by cause (254 total).
POST_ACCEPTANCE_EVICTIONS_BY_REASON: dict[str, int] = {
    "prefill_deadline": 126,
    "measured_cache_deficit": 99,
    "no_progress_watchdog": 21,
    "idle_timeout": 6,
    "lease_evicted": 2,
}

#: Per-reason split of the frozen 429 within-budget ETA/deadline refusals
#: (LP-0MXBETWJE003WR8U, parent LP-0MX5CN1ST00631Q7 AC1). Source: the archived
#: reference report's "Guard reason split (attributed denials)" line
#: (``REFERENCE_REPORT``) — eta_exceeds_budget 142, prefill_eta_exceeds_deadline
#: 139, eta_exceeds_budget_direct 106, prefill_eta_exceeds_safety_budget 42 —
#: summing to ``BASELINE_VALUES["within_budget_refusals"]`` (429) exactly, so
#: the decomposition is always compared against the same population it totals
#: against. The keys are exactly ``reporting.WITHIN_BUDGET_ETA_DEADLINE_REASONS``.
WITHIN_BUDGET_REFUSALS_BY_REASON: dict[str, int] = {
    "eta_exceeds_budget": 142,
    "prefill_eta_exceeds_deadline": 139,
    "eta_exceeds_budget_direct": 106,
    "prefill_eta_exceeds_safety_budget": 42,
}

#: Frozen window-vs-baseline correlation fields for the within-budget refusal
#: decomposition (LP-0MXBETWJE003WR8U, parent LP-0MX5CN1ST00631Q7 AC2). The
#: baseline window's guard lines predate the occupancy / bound / pricing-ratio
#: fields, so only the decision path is recoverable from the archived report:
#: the reason-family mapping (``eta_exceeds_budget_direct`` is emitted on the
#: direct free-slot path, ``eta_exceeds_budget`` on the contention-queue path —
#: the parent's intake evidence) gives the frozen path split; every other
#: dimension is recorded as **not recorded** rather than fabricated, so the
#: report can state that the correlation fields post-date the baseline window.
WITHIN_BUDGET_CORRELATION_BASELINE: dict[str, dict] = {
    "decision_path": {
        "direct_free_slot_refusals": 106,
        "queued_path_refusals": 142,
        "deadline_reason_refusals": 181,
        "direct_free_slot_share": 106 / 429,
    },
    "occupancy_term": {
        "recorded": False,
        "detail": "baseline guard lines predate eta_occupancy_s / "
        "occupant_hold_s; the window carries no occupancy evidence",
    },
    "governing_bound": {
        "recorded": False,
        "detail": "baseline guard lines predate bound_s / "
        "deadline_budget_s; the window carries no bound evidence",
    },
    "pricing_basis": {
        "recorded": False,
        "detail": "baseline guard lines predate eta_pricing_basis; the "
        "window carries no pricing-basis evidence",
    },
    "pricing_ratio": {
        "recorded": False,
        "detail": "baseline guard lines predate eta_pricing_ratio; the "
        "window carries no pricing-ratio evidence",
    },
}

#: Raw pre-change values for the machine-readable ``baseline`` block, keyed by
#: the field keys above. Units match the window-side figures: ratios where the
#: section renders a share (``measured_ratio_share``) and a percentage point
#: number where the section renders ``%`` (``gpu_busy_share``, same unit as
#: ``gpu_busy.busy_pct``).
#: AC4(a) measurement-coverage gate, as a fraction of **measurable** decisions
#: (LP-0MVZ9U8E7007AXPL). Producer decision 2026-12-02: the gate is judged over
#: measurable decisions only, because a decision that had no slot at all, or no
#: prior measurement to reuse, has nothing that could have been measured. The
#: all-decisions share stays published as context and is *not* gated.
MEASURED_RATIO_GATE = 0.05

#: ``measurement=`` values that describe a genuinely **unmeasurable** decision —
#: they are excluded from the gate's denominator. Every other unmeasured reason
#: (``unavailable:stale_view``, ``unrecorded``, …) is a defect on a decision that
#: *could* have been measured, so it stays in the denominator and counts against
#: coverage.
UNMEASURABLE_DECISION_REASONS: tuple[str, ...] = (
    "unavailable:no_slot",
    "unavailable:no_prior_measurement",
)

#: ``no_slot_cause=`` closed vocabulary (LP-0MXHNB0N2002WBOT AC2), in report
#: order. The three causes are the acquisition outcomes behind an
#: ``unavailable:no_slot`` residency decision, so the by-cause table can name
#: every one of them even on a window that has none of it:
#:
#: - ``first_dispatch`` — the session held no slot and the pool was not full;
#: - ``pool_exhausted`` — every slot of the configured pool was registered as
#:   held by another session (starvation/leak);
#: - ``reassigned_in_turn`` — a candidate was acquired then lost within the
#:   same admission.
NO_SLOT_CAUSE_VOCABULARY: tuple[str, ...] = (
    "first_dispatch",
    "pool_exhausted",
    "reassigned_in_turn",
)

#: Pre-change counts behind the measurable denominator, from the same archived
#: report as :data:`BASELINE_VALUES`: 14,043 decisions, 8,090 `no_slot` and 391
#: `no_prior_measurement` unmeasurable ⇒ 5,562 measurable, 93 measured = 1.67 %.
BASELINE_MEASURABLE: dict[str, int] = {
    "decisions": 14_043,
    "measured": 93,
    "unmeasurable_no_slot": 8_090,
    "unmeasurable_no_prior_measurement": 391,
    "measurable": 14_043 - 8_090 - 391,
}

BASELINE_VALUES: dict[str, object] = {
    "measured_ratio_share": 0.007,
    "measured_ratio_share_measurable": (
        BASELINE_MEASURABLE["measured"] / BASELINE_MEASURABLE["measurable"]
    ),
    "measured_ratio_gate": MEASURED_RATIO_GATE,
    "resident_admits": 49,
    "evicted_denials": 8_134,
    "post_acceptance_evictions": 254,
    "post_acceptance_evictions_by_reason": dict(POST_ACCEPTANCE_EVICTIONS_BY_REASON),
    "within_budget_refusals": 429,
    "within_budget_decomposition_by_reason": dict(WITHIN_BUDGET_REFUSALS_BY_REASON),
    "resident_prefix_insufficient_skips": 7_764,
    "wasted_prefill_tokens": 796_993,
    "local_tokens_processed": 37_954_924,
    "local_input_tokens": 37_517_955,
    "local_output_tokens": 436_969,
    "gpu_busy_share": 66.4,
}

#: Human label for each ``no_slot_cause=`` value, rendered beside the code so
#: the cause-split table reads as the mechanism (LP-0MXBECOW0007Q1PJ scope
#: update, parent comment LP-C0MXHMMR5U004SFP8).
NO_SLOT_CAUSE_LABELS: dict[str, str] = {
    "first_dispatch": "not yet assigned a slot",
    "pool_exhausted": "slot owned by another session",
    "reassigned_in_turn": "slot re-assigned within the turn",
}


class CauseDisposition(NamedTuple):
    """How a residual-attribution cause is dispositioned.

    ``status`` is one of ``"fixed"``, ``"accepted"`` or ``"linked"`` (a linked
    work item carries its id in ``work_item``). ``detail`` is the short reason
    rendered in the dominant-cause sentence.
    """

    status: str
    detail: str
    work_item: str | None = None


#: Dispositions for the ``stale_view`` classifier classes. ``refresh_stalled``
#: is fixed by the refresh-path hardening (LP-0MXBECO6U003HK6O); the deliberate
#: 5 s ceiling, the fail-open absent snapshot and the unclassified follow-up
#: are recorded explicitly (LP-0MXBECOW0007Q1PJ AC2).
STALE_VIEW_DISPOSITIONS: dict[str, CauseDisposition] = {
    "no_snapshot": CauseDisposition(
        "accepted",
        "fail-open until the first `/slots` sample; an absent snapshot is "
        "never fabricated into a measurement",
    ),
    "ttl_ceiling": CauseDisposition(
        "accepted",
        "deliberate `RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS` (5.0 s) freshness "
        "ceiling, not a refresh failure",
    ),
    "refresh_stalled": CauseDisposition(
        "fixed",
        "`/slots` poll-attempt timeout is bounded by the remaining freshness "
        "budget",
        "LP-0MXBECO6U003HK6O",
    ),
    "child_port_fallback": CauseDisposition(
        "linked",
        "tracked by the router-proxied `/slots` direct child-port work item",
        "LP-0MVP7525P008RXMF",
    ),
    "unclassified": CauseDisposition(
        "linked",
        "unmatched stale-view decisions still to be attributed",
        "LP-0MX5CMQY1005FDLM",
    ),
}

#: Dispositions for the per-session ``no_prior_measurement`` classes. Every
#: class is accepted except the unclassified remainder, which links the
#: parent attribution item (LP-0MXBECOW0007Q1PJ AC2).
NO_PRIOR_DISPOSITIONS: dict[str, CauseDisposition] = {
    "capture_disabled": CauseDisposition(
        "accepted", "the `local_measured_cache_abort_enabled` switch is off"
    ),
    "cleared_by_reclaim": CauseDisposition(
        "accepted", "the measurement is cleared by design on every reclaim"
    ),
    "no_progress_event": CauseDisposition(
        "accepted", "a fully-warm prefix emits no progress event to capture"
    ),
    "never_streamed": CauseDisposition(
        "accepted", "non-streaming local dispatches never arm progress capture"
    ),
    "first_turn_only": CauseDisposition(
        "accepted", "genuinely first local turn: no prior measurement exists"
    ),
    "unclassified": CauseDisposition(
        "linked",
        "unmatched no-prior decisions still to be attributed",
        "LP-0MX5CMQY1005FDLM",
    ),
}

#: Dispositions for the ``no_slot_cause=`` acquisition outcomes. A first
#: dispatch is expected; pool exhaustion and in-turn re-assignment link the
#: slot-ownership follow-up item.
NO_SLOT_DISPOSITIONS: dict[str, CauseDisposition] = {
    "first_dispatch": CauseDisposition(
        "accepted",
        "the session has not yet been assigned a slot; expected on first "
        "dispatch",
    ),
    "pool_exhausted": CauseDisposition(
        "linked",
        "every slot was held by another session; tracked by the slot-ownership "
        "item",
        "LP-0MXHML0OJ0045WL6",
    ),
    "reassigned_in_turn": CauseDisposition(
        "linked",
        "a candidate slot was re-assigned within the turn; tracked by the "
        "slot-ownership item",
        "LP-0MXHML0OJ0045WL6",
    ),
    "unrecorded": CauseDisposition(
        "linked",
        "no-slot decisions predating the `no_slot_cause=` field",
        "LP-0MX5CMQY1005FDLM",
    ),
}
