"""Red-first contract: per-reason within-budget refusal decomposition + correlation.

Work item **LP-0MXBETTNK0009ABQ** (test-first slice of parent
**LP-0MX5CN1ST00631Q7** AC1/AC2/AC5). The residency-retention post-deploy
window (2026-11-30T23:42Z → 2026-12-01T23:42Z) shows within-budget
ETA/deadline admission refusals rising **429 → 766 (+78.6 %)** against the
frozen baseline, and the intake evidence attributes the rise to a path shift
onto the direct free-slot and deadline guards. This module pins the contract
the implementation slice **LP-0MXBETWJE003WR8U** must satisfy *before* it
lands: the decomposition, its sum invariant in both windows, and the
window-vs-baseline correlation with the residency hold.

Red-first ordering
------------------
Every behaviour test below carries ``xfail(strict=True)`` with a reason
naming LP-0MXBETWJE003WR8U, so the suite stays green while the behaviour is
absent and the tests flip to XPASS-failures the moment the implementation
lands — at which point the marker is removed, never weakened. The two
constant/vocabulary tests are green from day one: they pin the frozen
baseline split and the existing population counter the decomposition must
mirror.

The pinned contract
-------------------
``reporting`` grows exactly one helper, next to
``_within_budget_eta_deadline_refusals``:

- ``reporting._within_budget_eta_deadline_decomposition(summary) -> dict``
  — per-reason counts of ``local_admission_guard decision=reject`` records
  whose ``reason`` is one of
  :data:`reporting.WITHIN_BUDGET_ETA_DEADLINE_REASONS`, keyed by **every**
  vocabulary member (an explicit ``0`` on a quiet window, never a missing
  key), derived from ``summary.local_admission_events`` — never hard-coded.
  ``sum(decomposition.values())`` equals
  ``_within_budget_eta_deadline_refusals(summary)`` for every population.

``summary_to_json(summary)["residency_effectiveness"]`` grows additive keys:

- ``within_budget_decomposition_by_reason`` — the window decomposition.
- ``within_budget_correlation`` — the window-vs-baseline comparison:
  ``decision_path`` (``free_slot``), ``occupancy_term``
  (``eta_occupancy_s`` / ``occupant_hold_s``), ``governing_bound``
  (``bound_s`` vs ``deadline_budget_s``), ``pricing_basis``
  (``predicted`` vs ``measured``) and ``pricing_ratio``
  (``eta_pricing_ratio``), each ``{"window": ..., "baseline": ...}``, plus
  ``driving_term`` — one of :data:`DRIVING_TERMS` — and ``finding``, the
  sentence naming the driving term.
- ``baseline.within_budget_decomposition_by_reason`` — the frozen per-reason
  baseline split, equal to ``residency_baseline``'s
  ``WITHIN_BUDGET_REFUSALS_BY_REASON`` (the implementation slice adds that
  constant: 142 / 106 / 139 / 42, summing to the frozen 429).

No production log is read and no second parser is built: every window is
parsed through ``log_parser.parse_log_line`` + ``aggregation.aggregate``, the
same path the report itself uses, and the frozen figures are re-asserted
against ``residency_baseline.BASELINE_VALUES``.

Fixtures
--------
Guard lines follow the shape ``prefill_eta.record_guard_decision`` emits
(the priced-components line pinned by ``test_admission_priced_components_parse``):
the four in-vocabulary reasons each carry their real path fields
(``free_slot``, ``gate_occupancy``, ``eta_occupancy_s``,
``occupant_hold_s``, ``bound_s`` / ``deadline_budget_s``,
``eta_pricing_basis`` / ``eta_pricing_ratio``), and the frozen populations
reproduce the parent item's archived decomposition exactly — baseline
142 / 139 / 106 / 42 = 429, post-deploy 419 / 325 / 19 / 3 = 766.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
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

#: The implementation child that makes the red-first assertions pass.
IMPLEMENTATION_CHILD = "LP-0MXBETWJE003WR8U"

_RED_FIRST = pytest.mark.xfail(
    strict=True,
    reason=(
        "decomposition/correlation behaviour lands in "
        f"{IMPLEMENTATION_CHILD}; this is the red-first contract "
        "(LP-0MXBETTNK0009ABQ)"
    ),
)

# --- The frozen figures (parent LP-0MX5CN1ST00631Q7, archived raw window) ---

#: The frozen pre-change per-reason split of the 429 within-budget
#: ETA/deadline refusals, keyed by guard reason. Sums to
#: ``residency_baseline.BASELINE_VALUES["within_budget_refusals"]``.
FROZEN_BASELINE_SPLIT: dict[str, int] = {
    "eta_exceeds_budget": 142,
    "prefill_eta_exceeds_deadline": 139,
    "eta_exceeds_budget_direct": 106,
    "prefill_eta_exceeds_safety_budget": 42,
}

#: The post-deploy window's decomposition of the 766 refusals (the parent's
#: intake table, reproduced from the archived raw window logs).
POSTDEPLOY_SPLIT: dict[str, int] = {
    "eta_exceeds_budget": 19,
    "prefill_eta_exceeds_deadline": 325,
    "eta_exceeds_budget_direct": 419,
    "prefill_eta_exceeds_safety_budget": 3,
}

#: The closed driving-term vocabulary the correlation finding must choose
#: from: the rise is driven by either the prompt's own prefill ETA, the
#: occupancy hold of an in-flight prefill, or the predicted-vs-measured
#: pricing ratio.
DRIVING_TERMS = frozenset(
    {"own_prefill_eta", "occupancy_hold", "predicted_vs_measured_ratio"}
)

#: The correlation dimensions the block must compare window-vs-baseline.
CORRELATION_DIMENSIONS = (
    "decision_path",
    "occupancy_term",
    "governing_bound",
    "pricing_basis",
    "pricing_ratio",
)

# --- Windows -----------------------------------------------------------------

BASELINE_WINDOW_START = datetime(2026, 11, 1, 11, 9, 7)
BASELINE_WINDOW_END = datetime(2026, 11, 2, 11, 9, 7)

POSTDEPLOY_WINDOW_START = datetime(2026, 11, 30, 23, 42, 0)
POSTDEPLOY_WINDOW_END = datetime(2026, 12, 1, 23, 42, 0)

CORRELATION_WINDOW_START = datetime(2026, 12, 1, 0, 0, 0)
CORRELATION_WINDOW_END = datetime(2026, 12, 2, 0, 0, 0)

_SCHEDULE = bucketing.schedule_from_entries([("23:59", 8), ("10:00", 6)])


def _ts(window_start: datetime, index: int) -> str:
    """A timestamp *index* minutes into the window (well inside it)."""
    stamp = window_start + timedelta(minutes=index + 1)
    return stamp.strftime("%Y-%m-%d %H:%M:%S,000")


def _guard_line(
    *,
    window_start: datetime,
    index: int,
    reason: str,
    session: str,
    decision: str = "reject",
    free_slot: str = "false",
    gate_occupancy: int = 1,
    eta_prefill_s: float = 8.2,
    eta_occupancy_s: float = 29.3,
    occupant_hold_s: float = 29.3,
    bound_s: float = 30.0,
    budget_s: float = 120.0,
    deadline_budget_s: float = 171.0,
    eta_pricing_basis: str = "predicted",
    eta_pricing_ratio: float = 0.0,
) -> str:
    """One ``local_admission_guard`` line in the priced-components shape.

    The field defaults mirror the intake evidence's representative direct
    free-slot refusal (own prefill ETA 8.2 s, occupancy hold 29.3 s, bound
    30.0 s, predicted basis, fully cold ratio).
    """
    return (
        f"{_ts(window_start, index)} - INFO - local_admission_guard "
        f"decision={decision} reason={reason} enforced=true "
        f"eta_prefill_s={eta_prefill_s:.1f} eta_occupancy_s={eta_occupancy_s:.1f} "
        f"occupant_hold_s={occupant_hold_s:.1f} projected_wait_s="
        f"{eta_prefill_s + eta_occupancy_s:.1f} budget_s={budget_s:.1f} "
        f"bound_s={bound_s:.1f} deadline_s=180.0 "
        f"deadline_budget_s={deadline_budget_s:.1f} new_tokens=5000 "
        f"budget_tokens=25000 busy_slots=1 in_flight_prefills=1 "
        f"gate_occupancy={gate_occupancy} free_slot={free_slot} "
        f"priority=low policy=reject model=Qwen3 samples=6 "
        f"provider=local-qwen3 session={session} "
        f"eta_pricing_basis={eta_pricing_basis} "
        f"eta_pricing_ratio={eta_pricing_ratio:.4f}"
    )


def _summary_from(
    lines: list[str],
    window_start: datetime,
    window_end: datetime,
) -> aggregation.AnalysisResult:
    events = [
        event
        for event in (log_parser.parse_log_line(line) for line in lines)
        if event is not None
    ]
    return aggregation.aggregate(events, window_start, window_end, _SCHEDULE)


def _population_lines(
    split: dict[str, int],
    window_start: datetime,
    *,
    free_slot: str = "false",
) -> list[str]:
    """Guard lines reproducing *split*, interleaved with a rotating session."""
    lines: list[str] = []
    index = 0
    for reason, count in split.items():
        for _ in range(count):
            lines.append(
                _guard_line(
                    window_start=window_start,
                    index=index,
                    reason=reason,
                    session=f"sess-{index % 16:02d}",
                    free_slot=free_slot,
                )
            )
            index += 1
    return lines


# --- Green contract: the frozen data and the population counter --------------


def test_frozen_baseline_split_is_pinned_and_sums_to_the_frozen_total():
    """The frozen per-reason split matches the closed vocabulary and totals 429.

    Provenance: the parent item's reproduction over the archived raw window
    logs (``~/proxy-usage-reports/residency-retention-postdeploy-2026-12-01/
    raw``). The four keys are exactly
    :data:`reporting.WITHIN_BUDGET_ETA_DEADLINE_REASONS`, and the split sums
    to the frozen ``within_budget_refusals`` baseline the report already
    publishes — so the implementation slice can never decompose a different
    population than the one it totals against.
    """
    assert set(FROZEN_BASELINE_SPLIT) == set(
        reporting.WITHIN_BUDGET_ETA_DEADLINE_REASONS
    ), (
        "the frozen split must key exactly the closed within-budget reason "
        "vocabulary"
    )
    assert sum(FROZEN_BASELINE_SPLIT.values()) == 429
    assert sum(POSTDEPLOY_SPLIT.values()) == 766
    assert 429 == residency_baseline.BASELINE_VALUES["within_budget_refusals"]
    assert 766 > 429, "the regression the decomposition exists to explain"


def test_within_budget_population_is_the_guard_reject_subset():
    """The existing counter scopes the population the decomposition must mirror.

    ``_within_budget_eta_deadline_refusals`` counts only
    ``local_admission_guard decision=reject`` records whose reason is in the
    vocabulary: token-budget refusals (``prefill_budget_exceeded``), admits
    and other guard decisions stay out. The decomposition slice inherits this
    scope exactly — no second, divergent population.
    """
    lines = [
        # In-vocabulary rejects: one per vocabulary member.
        *[_guard_line(window_start=BASELINE_WINDOW_START, index=i, reason=r,
                      session=f"sess-pop-{i}")
          for i, r in enumerate(sorted(reporting.WITHIN_BUDGET_ETA_DEADLINE_REASONS))],
        # Out-of-scope noise on the same guard kind.
        _guard_line(window_start=BASELINE_WINDOW_START, index=100,
                    reason="prefill_budget_exceeded", session="sess-pop-100"),
        _guard_line(window_start=BASELINE_WINDOW_START, index=101,
                    reason="eta_exceeds_budget", session="sess-pop-101",
                    decision="admit"),
    ]
    summary = _summary_from(
        lines, BASELINE_WINDOW_START, BASELINE_WINDOW_END
    )

    assert reporting._within_budget_eta_deadline_refusals(summary) == len(
        reporting.WITHIN_BUDGET_ETA_DEADLINE_REASONS
    )


# --- Red-first contract: the decomposition -----------------------------------


@_RED_FIRST
def test_decomposition_is_derived_from_local_admission_events():
    """Per-reason counts over the closed vocabulary, summing to the total.

    A mixed population — the four in-vocabulary reasons at distinct counts
    plus out-of-scope noise — decomposes exactly per reason, every vocabulary
    key is present (an explicit ``0`` rather than a missing key), and the
    decomposition sums to ``_within_budget_eta_deadline_refusals``.
    """
    split = {
        "eta_exceeds_budget": 3,
        "prefill_eta_exceeds_deadline": 2,
        "eta_exceeds_budget_direct": 5,
        "prefill_eta_exceeds_safety_budget": 1,
    }
    lines = _population_lines(split, BASELINE_WINDOW_START)
    lines.append(
        _guard_line(window_start=BASELINE_WINDOW_START, index=900,
                    reason="prefill_budget_exceeded", session="sess-noise")
    )
    summary = _summary_from(lines, BASELINE_WINDOW_START, BASELINE_WINDOW_END)

    decomposition = reporting._within_budget_eta_deadline_decomposition(summary)

    assert isinstance(decomposition, dict)
    assert set(decomposition) == set(reporting.WITHIN_BUDGET_ETA_DEADLINE_REASONS), (
        "every vocabulary reason must be keyed — an explicit 0 on a quiet "
        "window, never a missing key"
    )
    for reason, count in split.items():
        assert decomposition[reason] == count, (
            f"{reason}: expected {count}, got {decomposition[reason]}"
        )
    assert decomposition["prefill_eta_exceeds_safety_budget"] == 1
    assert sum(decomposition.values()) == (
        reporting._within_budget_eta_deadline_refusals(summary)
    ), "the decomposition must sum exactly to the published within-budget total"


@_RED_FIRST
def test_mutating_the_population_changes_the_decomposition():
    """The decomposition is derived, not hard-coded.

    Removing one ``eta_exceeds_budget_direct`` line and adding two
    ``eta_exceeds_budget`` lines moves the per-reason counts and the total
    with the population — a frozen table would not.
    """
    split = {
        "eta_exceeds_budget": 1,
        "prefill_eta_exceeds_deadline": 1,
        "eta_exceeds_budget_direct": 3,
        "prefill_eta_exceeds_safety_budget": 1,
    }
    lines = _population_lines(split, BASELINE_WINDOW_START)
    summary = _summary_from(lines, BASELINE_WINDOW_START, BASELINE_WINDOW_END)
    before = reporting._within_budget_eta_deadline_decomposition(summary)
    assert sum(before.values()) == 6

    # Mutate: drop one direct refusal, add two queue-budget refusals.
    direct_index = next(
        i for i, line in enumerate(lines) if "reason=eta_exceeds_budget_direct" in line
    )
    lines.pop(direct_index)
    for extra in range(2):
        lines.append(
            _guard_line(window_start=BASELINE_WINDOW_START, index=950 + extra,
                        reason="eta_exceeds_budget", session="sess-mutated")
        )
    mutated = _summary_from(
        lines, BASELINE_WINDOW_START, BASELINE_WINDOW_END
    )

    after = reporting._within_budget_eta_deadline_decomposition(mutated)
    assert after["eta_exceeds_budget_direct"] == before["eta_exceeds_budget_direct"] - 1
    assert after["eta_exceeds_budget"] == before["eta_exceeds_budget"] + 2
    assert sum(after.values()) == sum(before.values()) + 1
    assert sum(after.values()) == (
        reporting._within_budget_eta_deadline_refusals(mutated)
    )


@_RED_FIRST
def test_baseline_split_window_decomposes_exactly():
    """The sum invariant holds over the full frozen baseline population.

    A window reproducing the frozen 142 / 139 / 106 / 42 split (plus
    out-of-scope noise) decomposes to exactly that split and totals 429 —
    the frozen baseline side of the comparison the report publishes.
    """
    lines = _population_lines(FROZEN_BASELINE_SPLIT, BASELINE_WINDOW_START)
    lines.append(
        _guard_line(window_start=BASELINE_WINDOW_START, index=900,
                    reason="prefill_budget_exceeded", session="sess-noise-b")
    )
    summary = _summary_from(lines, BASELINE_WINDOW_START, BASELINE_WINDOW_END)

    decomposition = reporting._within_budget_eta_deadline_decomposition(summary)

    assert decomposition == FROZEN_BASELINE_SPLIT
    assert sum(decomposition.values()) == 429
    assert reporting._within_budget_eta_deadline_refusals(summary) == 429


@_RED_FIRST
def test_postdeploy_window_decomposition_sums_to_the_published_total():
    """The window side: the archived 766 refusal decomposition, derived.

    The same helper over the post-deploy population (419 direct / 325
    deadline / 19 queue-budget / 3 safety-budget) reproduces the parent
    item's intake table and sums to the published 766 — the figure the
    ``within_budget_refusals`` baseline row is compared against.
    """
    lines = _population_lines(POSTDEPLOY_SPLIT, POSTDEPLOY_WINDOW_START)
    summary = _summary_from(lines, POSTDEPLOY_WINDOW_START, POSTDEPLOY_WINDOW_END)

    decomposition = reporting._within_budget_eta_deadline_decomposition(summary)

    assert decomposition == POSTDEPLOY_SPLIT
    assert sum(decomposition.values()) == 766
    assert reporting._within_budget_eta_deadline_refusals(summary) == 766
    metrics = reporting._residency_effectiveness_metrics(summary)
    assert metrics["within_budget_refusals"] == 766, (
        "the rendered/JSON total and the decomposition must agree"
    )


# --- Red-first contract: the JSON block ---------------------------------------


@_RED_FIRST
def test_json_block_carries_decomposition_beside_frozen_baseline_split(
    tmp_path: Path,
):
    """The ``residency_effectiveness`` block carries both windows' figures.

    The window-side ``within_budget_decomposition_by_reason`` matches the
    computed decomposition, the frozen ``baseline`` sub-block carries the
    142 / 106 / 139 / 42 split (summing to the frozen 429), the two windows
    agree with their respective totals, and the pre-change block keys this
    item builds on stay present and unchanged — the block only grows (the
    full key-set guard lives in
    ``test_residency_effectiveness_no_slot_keys_are_additive``).
    """
    lines = _population_lines(FROZEN_BASELINE_SPLIT, BASELINE_WINDOW_START)
    summary = _summary_from(lines, BASELINE_WINDOW_START, BASELINE_WINDOW_END)

    payload = reporting.summary_to_json(summary)["residency_effectiveness"]
    decomposition = reporting._within_budget_eta_deadline_decomposition(summary)

    window_split = payload["within_budget_decomposition_by_reason"]
    assert window_split == decomposition
    assert sum(window_split.values()) == payload["within_budget_refusals"] == 429

    baseline_split = payload["baseline"]["within_budget_decomposition_by_reason"]
    assert baseline_split == FROZEN_BASELINE_SPLIT
    assert sum(baseline_split.values()) == payload["baseline"][
        "within_budget_refusals"
    ] == 429

    # The frozen split the baseline module ships equals the archived split.
    assert residency_baseline.WITHIN_BUDGET_REFUSALS_BY_REASON == FROZEN_BASELINE_SPLIT

    # Additive: the pre-change keys this item builds on stay present.
    for key in ("within_budget_refusals", "baseline", "residency_decisions"):
        assert key in payload, f"pre-change key {key!r} disappeared"

    # And the whole block round-trips through JSON.
    assert json.loads(json.dumps(payload)) == payload


# --- Red-first contract: the correlation block --------------------------------


def _correlation_fixture_lines() -> list[str]:
    """An occupancy-dominated window mirroring the intake evidence.

    Every refusal is on the direct free-slot path (``free_slot=true``,
    ``gate_occupancy=1``) with the occupancy hold above the prompt's own
    prefill ETA, bounded by ``bound_s`` (not the 171 s deadline budget) and
    priced from the predicted basis — the mechanism the parent's analysis
    identifies as the rise's driver.
    """
    lines = []
    for index in range(6):
        lines.append(
            _guard_line(
                window_start=CORRELATION_WINDOW_START,
                index=index,
                reason="eta_exceeds_budget_direct",
                session=f"sess-corr-{index}",
                free_slot="true",
                gate_occupancy=1,
                eta_prefill_s=8.2,
                eta_occupancy_s=29.3,
                occupant_hold_s=29.3,
                bound_s=30.0,
                deadline_budget_s=171.0,
                eta_pricing_basis="predicted",
                eta_pricing_ratio=0.0,
            )
        )
    # One measured-basis refusal, so the pricing-basis comparison is not
    # trivially uniform.
    lines.append(
        _guard_line(
            window_start=CORRELATION_WINDOW_START,
            index=99,
            reason="eta_exceeds_budget_direct",
            session="sess-corr-measured",
            free_slot="true",
            gate_occupancy=1,
            eta_prefill_s=5.0,
            eta_occupancy_s=26.0,
            occupant_hold_s=26.0,
            bound_s=30.0,
            deadline_budget_s=171.0,
            eta_pricing_basis="measured",
            eta_pricing_ratio=0.62,
        )
    )
    return lines


@_RED_FIRST
def test_correlation_block_compares_fields_and_names_the_driving_term(
    tmp_path: Path,
):
    """Window-vs-baseline correlation on the four terms + the named driver.

    The ``within_budget_correlation`` block compares the decision path
    (``free_slot``), the occupancy term (``eta_occupancy_s`` /
    ``occupant_hold_s``), the governing bound (``bound_s`` vs
    ``deadline_budget_s``), the pricing basis (``predicted`` vs ``measured``)
    and the pricing ratio (``eta_pricing_ratio``) window-vs-baseline, and its
    finding names the driving term. On an occupancy-dominated population the
    driver is the **occupancy hold**, not the prompt's own prefill ETA.
    """
    lines = _correlation_fixture_lines()
    summary = _summary_from(
        lines, CORRELATION_WINDOW_START, CORRELATION_WINDOW_END
    )

    payload = reporting.summary_to_json(summary)["residency_effectiveness"]
    correlation = payload["within_budget_correlation"]

    assert isinstance(correlation, dict)
    for dimension in CORRELATION_DIMENSIONS:
        entry = correlation[dimension]
        assert isinstance(entry, dict), (
            f"the {dimension!r} dimension must compare window vs baseline"
        )
        assert "window" in entry and "baseline" in entry, (
            f"the {dimension!r} dimension carries no window-vs-baseline pair: "
            f"{entry!r}"
        )
        assert entry["window"] is not None and entry["baseline"] is not None, (
            f"the {dimension!r} comparison must not fabricate absence"
        )

    # The window side reflects the fixture: every refusal on the free-slot
    # path, priced from the predicted basis.
    assert correlation["decision_path"]["window"]["free_slot_share"] == pytest.approx(1.0)
    assert correlation["pricing_basis"]["window"]["predicted_share"] == pytest.approx(
        6 / 7
    )

    driving_term = correlation["driving_term"]
    assert driving_term in DRIVING_TERMS, (
        f"driving_term {driving_term!r} is outside the closed vocabulary "
        f"{sorted(DRIVING_TERMS)}"
    )
    assert driving_term == "occupancy_hold", (
        "on an occupancy-dominated free-slot population the rise is driven by "
        "the occupant hold, not the own prefill ETA"
    )
    finding = correlation["finding"]
    assert isinstance(finding, str) and "occupancy" in finding.lower(), (
        f"the finding must name the occupancy hold as the driving term: {finding!r}"
    )

    # The block round-trips through JSON.
    assert json.loads(json.dumps(correlation)) == correlation
