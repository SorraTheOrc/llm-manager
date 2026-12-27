#!/usr/bin/env python3
"""The redesigned pre-first-byte residual gate (LP-0MWM0CSDL008RB1E).

The retired ``(b2)`` criterion counted only ``prefill_deadline`` +
``measured_cache_deficit`` user events. That criterion was met in group 2
(0.148 events/h against <= 0.5/h) while the uncounted umbrella class
``no_progress_watchdog`` rose from 4 to 173 user events and all-reasons user
stall rose x3.81 (60.572 -> 230.556 s/h). A criterion whose pass depends on
which label a defect carries can be satisfied by relabelling.

This gate cannot be satisfied by relabelling:

1. **Every** ``local_eviction_after_acceptance`` reason in the window is its
   own published bucket (known reasons get an explicit zero row; any successor
   label present in the data is published without a code change), each split
   into *before-start* (``task_started=no``) and *mid-prefill*
   (``task_started=yes``), and each measured as (a) rate per 1 000 dispatched
   local attempts and per hour, and (b) Σ ``elapsed_s``/h with p95.
2. Count + stall cost with a minimum event base of **n = 30**: below it a line
   reports ``insufficient_evidence`` (attribution shares: ``insufficient_n``)
   rather than passing or failing.
3. The all-reasons aggregate is the criterion, so moving events between reason
   labels cannot help; an umbrella label, a counted pair that falls while the
   class rises, or a total stall that rises while a class falls fails the gate.
4. Each line names the lever that owns it (abort policy vs ETA pricing /
   admission). The **<= 6.06 s/h** line is an ETA-pricing/admission target and
   explicitly *not* an abort-policy gate; a line that moves (or passes) without
   its owning lever live fails.
5. Every report publishes the group-1, group-2, V1 and W4 baselines side by
   side, and states which occupancy attribution basis it prices
   (``session_intervals`` vs ``in_flight_count``) together with the accuracy
   result of LP-0MX5CBOE6007SFA0.

Analysis-only: the gate reads committed analyser datasets (JSON) and an
optional admission-conversion dataset, writes nothing but its own report, and
changes no proxy behaviour. No restart is consumed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Minimum evidence and the statistical basis
# ---------------------------------------------------------------------------

MIN_EVENTS = 30

MIN_EVENTS_STATISTICAL_BASIS = (
    "n = 30 is the minimum event base for a line or an attribution share to "
    "bind. Basis: below 30 independent observations a single event moves an "
    "attribution share by more than 3.3 percentage points, and the 95 % "
    "normal-approximation confidence interval on a share near 50 % is wider "
    "than +/-17.9 pp (1.96 * sqrt(0.25 / 30)); the count-based rate's relative "
    "standard error is 1 / sqrt(n) ~ 18 % at n = 30 (35 % at n = 8). A single "
    "event on a 10-event base changes a share by 10 pp, so the gate reports "
    "'insufficient n' and cannot fail certification on a share alone below "
    "the minimum."
)

# ---------------------------------------------------------------------------
# Levers and thresholds
# ---------------------------------------------------------------------------

LEVER_ABORT_POLICY = "abort_policy"
LEVER_ETA_PRICING = "eta_pricing_admission"
LEVERS = (LEVER_ABORT_POLICY, LEVER_ETA_PRICING)

LEVER_DESCRIPTIONS = {
    LEVER_ABORT_POLICY: (
        "abort policy: how much an abort costs (dead-air duration) and which "
        "population is cut (runaway-ETA lever, never-started fix)"
    ),
    LEVER_ETA_PRICING: (
        "ETA pricing / admission: whether a mispriced dispatch is admitted at "
        "all (the p50 admission ETA, occupancy-aware admission)"
    ),
}

#: The producer target the redesigned gate preserves and re-attributes.
PREFILL_RESIDUAL_TARGET_S_PER_HOUR = 6.06

THRESHOLDS: tuple[dict, ...] = (
    {
        "id": "all_reasons_user_stall_s_per_hour",
        "metric": "all_reasons_user_stall_s_per_hour",
        "comparator": "<=",
        "threshold": PREFILL_RESIDUAL_TARGET_S_PER_HOUR,
        "unit": "s/h",
        "lever": LEVER_ETA_PRICING,
        "explicitly_not_levers": [LEVER_ABORT_POLICY],
        "minimum_events": MIN_EVENTS,
        "rationale": (
            "Producer decision 2026-11-08 (Appendix Q1): >= 90 % reduction in "
            "user-class Σ elapsed_s/h versus the group-1 60.572 s/h baseline "
            "(60.572 * 0.10 = 6.0572 -> 6.06 s/h). Producer decision "
            "2026-11-27 re-attributed the line: V1 measured 88.567 s/h, "
            "58.2 % of it in the runaway-ETA cut on a dispatch priced ~820 "
            "tok/s while contended prefill ran 235-295 tok/s, so no "
            "abort-policy threshold can reach it; it is an ETA-pricing / "
            "admission target and explicitly NOT an abort-policy gate."
        ),
    },
    {
        "id": "attribution_occupancy_share",
        "metric": "attribution_occupancy_share",
        "comparator": "<",
        "threshold": 0.25,
        "unit": "share",
        "lever": LEVER_ETA_PRICING,
        "explicitly_not_levers": [],
        "minimum_events": MIN_EVENTS,
        "rationale": (
            "Producer decision 2026-11-02 (b2 guard, retained as a "
            "share-level guard that only binds at n >= 30): not certified if "
            "occupancy-attributed >= 25 % of the prefill_deadline events. "
            "Owned by admission (whether a dispatch is admitted while the "
            "pool is occupied), not by abort duration. Below n = 30 the gate "
            "reports 'insufficient n' and cannot fail on the share alone."
        ),
    },
    {
        "id": "attribution_capacity_share",
        "metric": "attribution_capacity_share",
        "comparator": "<",
        "threshold": 0.50,
        "unit": "share",
        "lever": LEVER_ETA_PRICING,
        "explicitly_not_levers": [],
        "minimum_events": MIN_EVENTS,
        "rationale": (
            "Producer decision 2026-11-02 (b2 guard, retained share-level "
            "guard, binds only at n >= 30): not certified if "
            "capacity-attributed >= 50 % of the prefill_deadline events. "
            "Owned by admission/ETA pricing (an honest cold price admitted a "
            "prefill larger than the deadline can deliver). Below n = 30 the "
            "gate reports 'insufficient n' and cannot fail on the share alone."
        ),
    },
)

THRESHOLDS_BY_ID = {row["id"]: row for row in THRESHOLDS}

#: Thresholds recorded for history only: retired and NOT evaluated.
RETIRED_THRESHOLDS: tuple[dict, ...] = (
    {
        "id": "b2_counted_pair_events_per_hour",
        "comparator": "<=",
        "threshold": 0.5,
        "unit": "events/h",
        "status": "retired",
        "retired_by": "LP-0MWM0CSDL008RB1E",
        "rationale": (
            "Producer decision 2026-11-02 option b2, counted only "
            "prefill_deadline + measured_cache_deficit user events. Retired: "
            "group 2 met it (0.148/h) while the uncounted "
            "no_progress_watchdog class rose 4 -> 173 user events and total "
            "user stall rose x3.81, so relabelling satisfied the criterion."
        ),
    },
)

# ---------------------------------------------------------------------------
# Baselines published side by side in every report
# ---------------------------------------------------------------------------

BASELINES: tuple[dict, ...] = (
    {
        "name": "group-1",
        "window_start": "2026-11-10 14:18:26",
        "window_end": "2026-11-11 15:18:26",
        "hours": 25.0,
        "stall_s_per_hour": 60.572,
        "per_1000_admits": None,
        "per_1000_admits_basis": "no admission denominator recorded for group-1",
        "source": (
            "docs/dev/prefill-deadline-residual-group2-verdict.md §3.2; "
            "proxy/docs/validation/group1-prefill-deadline-residual.json"
        ),
        "dataset": "proxy/docs/validation/group1-prefill-deadline-residual.json",
    },
    {
        "name": "group-2",
        "window_start": "2026-11-16 15:20:47",
        "window_end": "2026-11-17 18:20:00",
        "hours": 26.987,
        "stall_s_per_hour": 230.556,
        "per_1000_admits": 38.7,
        "per_1000_admits_basis": (
            "watchdog class 184 events / 4 756 local_admission_guard admits "
            "* 1000 (pre-split class; all post-acceptance evictions 193 / "
            "4 756 * 1000 = 40.6)"
        ),
        "source": (
            "docs/dev/prefill-deadline-residual-group2-24h.json; "
            "docs/dev/prefill-deadline-residual-group2-admission-conversion.json; "
            "docs/dev/prefill-deadline-residual-group2-verdict.md"
        ),
        "dataset": "docs/dev/prefill-deadline-residual-group2-24h.json",
    },
    {
        "name": "V1",
        "window_start": "2026-11-26 10:18:00",
        "window_end": "2026-11-27 10:18:00",
        "hours": 24.0,
        "stall_s_per_hour": 88.567,
        "per_1000_admits": 31.3,
        "per_1000_admits_basis": (
            "watchdog class 88 events / 2 809 local_admission_guard admits "
            "* 1000 (all post-acceptance evictions 98 / 2 809 * 1000 = 34.9)"
        ),
        "source": (
            "docs/dev/prefill-deadline-residual-v1-label-split-24h.json; "
            "docs/dev/prefill-deadline-residual-v1-admission-conversion.json; "
            "docs/dev/prefill-deadline-residual-v1-label-split-24h.md"
        ),
        "dataset": "docs/dev/prefill-deadline-residual-v1-label-split-24h.json",
    },
    {
        "name": "W4",
        "window_start": "2026-12-02 21:45:00",
        "window_end": "2026-12-03 21:45:00",
        "hours": 24.0,
        "stall_s_per_hour": 159.992,
        "per_1000_admits": 32.25,
        "per_1000_admits_basis": (
            "watchdog class 84 events / 2 605 local_admission_guard admits "
            "* 1000 (all post-acceptance evictions 94 / 2 605 * 1000 = 36.1)"
        ),
        "source": (
            "docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.json; "
            "docs/dev/prefill-deadline-residual-w4-admission-conversion.json; "
            "docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.md"
        ),
        "dataset": "docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.json",
    },
)

# ---------------------------------------------------------------------------
# Occupancy basis (LP-0MX5CBOE6007SFA0)
# ---------------------------------------------------------------------------

OCCUPANCY_BASIS_SESSION_INTERVALS = "session_intervals"
OCCUPANCY_BASIS_IN_FLIGHT_COUNT = "in_flight_count"
OCCUPANCY_BASIS_MIXED = "mixed"
PREFERRED_OCCUPANCY_BASIS = OCCUPANCY_BASIS_SESSION_INTERVALS

LEGACY_OCCUPANCY_CAVEAT = (
    "legacy occupancy basis: the recorded attribution used the global "
    "local_in_flight_requests / measured_in_flight_requests >= 2 count "
    "(in_flight_count), which cannot distinguish a neighbouring session from "
    "the evicted session's own draining prefill. Re-reading on the "
    "session_intervals basis requires the raw logs (Stream started: "
    "provider=local lines)."
)

OCCUPANCY_ACCURACY_RESULT = {
    "work_item": "LP-0MX5CBOE6007SFA0",
    "decision": (
        "occupancy is attributed from session-scoped evidence first "
        "(overlapping local stream interval, a different session's lease "
        "extension, or a different session's local completion); the global "
        "in-flight count is a named legacy fallback for windows captured "
        "before the Stream started: provider=local grammar."
    ),
    "preferred_basis": PREFERRED_OCCUPANCY_BASIS,
    "legacy_basis": OCCUPANCY_BASIS_IN_FLIGHT_COUNT,
    "legacy_caveat": LEGACY_OCCUPANCY_CAVEAT,
    "v2_reread": {
        "window": "2026-11-27 21:26:00 -> 2026-11-29 23:41:30",
        "events": 10,
        "contract_in_flight_count": {
            "occupancy": 10,
            "capacity": 0,
            "predicted_warmth": 0,
            "occupancy_share": 1.0,
        },
        "session_intervals": {
            "occupancy": 3,
            "capacity": 6,
            "predicted_warmth": 1,
            "occupancy_share": 0.3,
        },
        "reading": (
            "7 of 10 events changed class on the session basis: the "
            "historical 100 % occupancy share was seven-tenths self-drain / "
            "saturation artefact, three-tenths real contention (30 %)."
        ),
    },
    "consumption": (
        "the gate reports the basis the dataset priced its attribution on "
        "(session_intervals | in_flight_count), with counts, stream-start "
        "line count and the legacy caveat when the legacy basis is used"
    ),
}

# ---------------------------------------------------------------------------
# Reason vocabulary
# ---------------------------------------------------------------------------

#: Every post-acceptance eviction reason the proxy can emit
#: (``admission_events.EVICTION_REASONS_AFTER_ACCEPTANCE``). Any other reason
#: present in a dataset (a successor label) is published as its own bucket
#: without a code change.
KNOWN_REASONS: tuple[str, ...] = (
    "prefill_deadline",
    "measured_cache_deficit",
    "no_progress_watchdog",
    "prefill_eta_exceeded",
    "prefill_stalled",
    "prefill_max_exceeded",
    "prefill_queue_wait_exceeded",
    "idle_timeout",
    "orphan_cleanup",
    "lease_evicted",
    "slot_assignment_freed",
    "backend_restart",
    "no_first_byte_hold_cap",
)

#: The retired umbrella label: if it appears, the gate fails rather than
#: letting one bucket absorb the split reasons.
UMBRELLA_REASONS: tuple[str, ...] = ("no_progress_watchdog",)

#: The retired (b2) counted pair, kept only so the relabelling test can show
#: that a fall in these two while the class rises does not satisfy the gate.
B2_COUNTED_PAIR: tuple[str, ...] = ("prefill_deadline", "measured_cache_deficit")

#: The watchdog class whose rise was hidden under the retired (b2) pair.
WATCHDOG_CLASS_REASONS: tuple[str, ...] = (
    "prefill_eta_exceeded",
    "prefill_stalled",
    "prefill_max_exceeded",
    "prefill_queue_wait_exceeded",
    "no_progress_watchdog",
)

TASK_ID_REASON_NOT_STARTED = "task_id_not_started"

PHASE_BEFORE_START = "before_start"
PHASE_MID_PREFILL = "mid_prefill"
PHASE_UNKNOWN = "unknown"

_TASK_STARTED_TO_PHASE = {
    "no": PHASE_BEFORE_START,
    "yes": PHASE_MID_PREFILL,
    "unknown": PHASE_UNKNOWN,
}

WORK_ITEM = "LP-0MWM0CSDL008RB1E"


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------


def _dataset_hours(dataset: dict) -> float:
    hours = dataset.get("window", {}).get("hours")
    return float(hours) if hours else 0.0


def _stall_by_reason(dataset: dict) -> dict:
    return (dataset.get("stall_cost") or {}).get("by_reason") or {}


def _reason_split(dataset: dict) -> dict:
    return dataset.get("reason_split") or {}


def _user_total(dataset: dict) -> dict:
    """User-class all-reasons totals; no fabricated zero when stall is absent.

    A pre-stall-cost dataset (for example the committed group-1 artefact) has
    no ``stall_cost`` block at all. Absence is reported as
    ``available: false`` with a null stall cost and an event base derived from
    ``reason_split``, never as a 0 s/h window.
    """
    total_block = (dataset.get("stall_cost") or {}).get("total") or {}
    if not total_block:
        split = dataset.get("reason_split") or {}
        events = sum(int(row.get("user", 0)) for row in split.values())
        return {
            "events": events,
            "stall_seconds": None,
            "stall_seconds_per_hour": None,
            "p95": None,
            "available": False,
        }
    total = (total_block.get("by_session_class") or {}).get("user")
    if total is not None:
        return {
            "events": int(total.get("events", 0)),
            "stall_seconds": float(total.get("stall_seconds", 0.0)),
            "stall_seconds_per_hour": float(
                total.get("stall_seconds_per_hour", 0.0)
            ),
            "p95": (total.get("percentiles") or {}).get("p95"),
            "available": True,
        }
    return {
        "events": int(total_block.get("events", 0)),
        "stall_seconds": float(total_block.get("stall_seconds", 0.0)),
        "stall_seconds_per_hour": float(
            total_block.get("stall_seconds_per_hour", 0.0)
        ),
        "p95": (total_block.get("percentiles") or {}).get("p95"),
        "available": True,
    }


def _admission_denominator(
    admissions: dict | None, admits: int | None
) -> dict:
    if admits is not None:
        return {
            "value": int(admits),
            "basis": "explicit --admits override",
            "source": None,
        }
    if admissions is not None:
        value = (
            (admissions.get("totals") or {})
            .get("admission_verdicts", {})
            .get("admit")
        )
        if value is not None:
            return {
                "value": int(value),
                "basis": "admission_verdicts.admit (dispatched local attempts)",
                "source": "admissions dataset",
            }
    return {"value": None, "basis": "missing", "source": None}


def _per_1000(events: int, admits: int | None) -> float | None:
    if not admits:
        return None
    return round(events / admits * 1000.0, 3)


def _rate_per_hour(events: int, hours: float) -> float | None:
    if not hours:
        return None
    return round(events / hours, 3)


def _evidence(n: int) -> dict:
    return {
        "n": n,
        "minimum": MIN_EVENTS,
        "sufficient": n >= MIN_EVENTS,
        "statistical_basis": MIN_EVENTS_STATISTICAL_BASIS,
    }


def _reason_user_stats(dataset: dict, reason: str) -> dict:
    """User-class event count and stall cost for one reason (or zeros)."""
    stall_row = _stall_by_reason(dataset).get(reason) or {}
    user = (stall_row.get("by_session_class") or {}).get("user") or {}
    if user:
        return {
            "events": int(user.get("events", 0)),
            "stall_seconds": float(user.get("stall_seconds", 0.0)),
            "stall_seconds_per_hour": float(
                user.get("stall_seconds_per_hour") or 0.0
            ),
            "p95": (user.get("percentiles") or {}).get("p95"),
            "stall_available": True,
        }
    if stall_row:
        return {
            "events": int(stall_row.get("events", 0)),
            "stall_seconds": float(stall_row.get("stall_seconds", 0.0)),
            "stall_seconds_per_hour": float(
                stall_row.get("stall_seconds_per_hour") or 0.0
            ),
            "p95": (stall_row.get("percentiles") or {}).get("p95"),
            "stall_available": True,
        }
    split = _reason_split(dataset).get(reason) or {}
    return {
        "events": int(split.get("user", 0)),
        "stall_seconds": None,
        "stall_seconds_per_hour": None,
        "p95": None,
        "stall_available": False,
    }


def _reason_total_events(dataset: dict, reason: str) -> int:
    stall_row = _stall_by_reason(dataset).get(reason) or {}
    if stall_row:
        return int(stall_row.get("events", 0))
    split = _reason_split(dataset).get(reason) or {}
    return int(split.get("total", 0))


def _empty_phase_cells() -> dict:
    return {
        label: {
            "events": 0,
            "share": 0.0,
            "user": 0,
            "audit": 0,
            "stall_seconds": 0.0,
            "stall_seconds_per_hour": 0.0,
            "user_stall_seconds": 0.0,
            "user_stall_seconds_per_hour": 0.0,
            "audit_stall_seconds": 0.0,
            "user_p95": None,
        }
        for label in ("yes", "no", "unknown")
    }


def _phase_cells(dataset: dict, reason: str) -> tuple[dict | None, str]:
    """Return (by_task_started map or None, basis label)."""
    rcs = dataset.get("release_context_split") or {}
    by_reason = rcs.get("by_reason") or {}
    row = by_reason.get(reason)
    if row and isinstance(row.get("by_task_started"), dict):
        return row["by_task_started"], "release_context_split.by_reason.by_task_started"
    if rcs:
        cross_tab_present = any(
            isinstance(candidate.get("by_task_started"), dict)
            for candidate in by_reason.values()
        )
        if cross_tab_present:
            # A known reason with zero events in a cross-tab dataset is an
            # explicit zero bucket, not a legacy dataset.
            return _empty_phase_cells(), "release_context_split.by_reason.by_task_started"
        return None, "unavailable_pre_cross_tab_dataset"
    return None, "unavailable_legacy_dataset"


def _reason_phase_lines(
    dataset: dict,
    reason: str,
    *,
    hours: float,
    admits: int | None,
) -> list[dict]:
    """The before-start / mid-prefill / unknown lines for one reason."""
    cells, basis = _phase_cells(dataset, reason)
    lines: list[dict] = []
    if cells is not None:
        for label, phase in (
            ("no", PHASE_BEFORE_START),
            ("yes", PHASE_MID_PREFILL),
            ("unknown", PHASE_UNKNOWN),
        ):
            cell = cells.get(label) or {}
            n = int(cell.get("user", 0))
            lines.append(
                {
                    "line_id": f"reason:{reason}:{phase}",
                    "reason": reason,
                    "phase": phase,
                    "phase_split_basis": basis,
                    "n": n,
                    "n_total": int(cell.get("events", 0)),
                    "rate_per_hour": _rate_per_hour(n, hours),
                    "rate_per_1000_admits": _per_1000(n, admits),
                    "stall_seconds_per_hour": float(
                        cell.get("user_stall_seconds_per_hour", 0.0)
                    ),
                    "p95": cell.get("user_p95"),
                    "lever": LEVER_ABORT_POLICY,
                    "evidence": _evidence(n),
                    "verdict": (
                        "reported" if n >= MIN_EVENTS else "insufficient_evidence"
                    ),
                }
            )
        return lines

    # Legacy datasets: never fabricate a phase split. Publish the reason's
    # totals under `unknown` with the caveat, and mark the two phases
    # unavailable rather than passing or failing them.
    stats = _reason_user_stats(dataset, reason)
    for phase in (PHASE_BEFORE_START, PHASE_MID_PREFILL):
        lines.append(
            {
                "line_id": f"reason:{reason}:{phase}",
                "reason": reason,
                "phase": phase,
                "phase_split_basis": basis,
                "n": None,
                "n_total": None,
                "rate_per_hour": None,
                "rate_per_1000_admits": None,
                "stall_seconds_per_hour": None,
                "p95": None,
                "lever": LEVER_ABORT_POLICY,
                "evidence": {
                    "n": None,
                    "minimum": MIN_EVENTS,
                    "sufficient": False,
                    "statistical_basis": MIN_EVENTS_STATISTICAL_BASIS,
                },
                "verdict": "unavailable",
            }
        )
    n = stats["events"]
    lines.append(
        {
            "line_id": f"reason:{reason}:{PHASE_UNKNOWN}",
            "reason": reason,
            "phase": PHASE_UNKNOWN,
            "phase_split_basis": basis,
            "n": n,
            "n_total": _reason_total_events(dataset, reason),
            "rate_per_hour": _rate_per_hour(n, hours),
            "rate_per_1000_admits": _per_1000(n, admits),
            "stall_seconds_per_hour": stats["stall_seconds_per_hour"],
            "p95": stats["p95"],
            "lever": LEVER_ABORT_POLICY,
            "evidence": _evidence(n),
            "verdict": (
                "reported" if n >= MIN_EVENTS else "insufficient_evidence"
            ),
            "caveat": (
                "the committed dataset predates the per-reason "
                "by_task_started cross-tab, so before-start and mid-prefill "
                "cannot be separated without re-running the analyser on the "
                "raw logs"
            ),
        }
    )
    return lines


# ---------------------------------------------------------------------------
# Occupancy basis
# ---------------------------------------------------------------------------


def _occupancy_basis_report(dataset: dict) -> dict:
    attribution = dataset.get("attribution") or {}
    published = attribution.get("occupancy_basis")
    if isinstance(published, dict) and published.get("basis"):
        basis = published.get("basis")
        return {
            "basis": basis,
            "basis_source": "dataset.attribution.occupancy_basis",
            "published": True,
            "counts": published.get("counts"),
            "stream_start_lines": published.get("stream_start_lines"),
            "caveat": published.get("caveat"),
            "preferred_basis": PREFERRED_OCCUPANCY_BASIS,
            "uses_preferred_basis": basis == PREFERRED_OCCUPANCY_BASIS,
            "accuracy_result": OCCUPANCY_ACCURACY_RESULT,
        }

    # Fallback: per-event occupancy_basis fields (present even if an aggregate
    # was stripped).
    events = dataset.get("events") or []
    per_event = [
        event.get("occupancy_basis")
        for event in events
        if isinstance(event, dict) and event.get("occupancy_basis")
    ]
    if per_event:
        counts: dict[str, int] = {}
        for value in per_event:
            counts[value] = counts.get(value, 0) + 1
        basis = next(iter(counts)) if len(counts) == 1 else OCCUPANCY_BASIS_MIXED
        return {
            "basis": basis,
            "basis_source": "dataset.events[].occupancy_basis",
            "published": True,
            "counts": counts,
            "stream_start_lines": None,
            "caveat": (
                LEGACY_OCCUPANCY_CAVEAT
                if basis in (OCCUPANCY_BASIS_IN_FLIGHT_COUNT, OCCUPANCY_BASIS_MIXED)
                else None
            ),
            "preferred_basis": PREFERRED_OCCUPANCY_BASIS,
            "uses_preferred_basis": basis == PREFERRED_OCCUPANCY_BASIS,
            "accuracy_result": OCCUPANCY_ACCURACY_RESULT,
        }

    # A dataset recorded before LP-0MX5CBOE6007SFA0 carries no basis field; its
    # attribution was produced by the global-count rule.
    return {
        "basis": OCCUPANCY_BASIS_IN_FLIGHT_COUNT,
        "basis_source": "legacy_inferred_pre_LP-0MX5CBOE6007SFA0",
        "published": False,
        "counts": None,
        "stream_start_lines": None,
        "caveat": (
            "legacy dataset: it carries no occupancy_basis field, so the "
            "recorded attribution is the pre-LP-0MX5CBOE6007SFA0 global-count "
            "basis (in_flight_count). " + LEGACY_OCCUPANCY_CAVEAT
        ),
        "preferred_basis": PREFERRED_OCCUPANCY_BASIS,
        "uses_preferred_basis": False,
        "accuracy_result": OCCUPANCY_ACCURACY_RESULT,
    }


# ---------------------------------------------------------------------------
# Attribution summary
# ---------------------------------------------------------------------------


def _attribution_lines(
    dataset: dict, *, occupancy_basis: dict
) -> tuple[dict, list[dict], list[dict]]:
    attribution = dataset.get("attribution") or {}
    totals = attribution.get("totals") or {}
    counts = {
        "occupancy": int(totals.get("occupancy", 0)),
        "capacity": int(totals.get("capacity", 0)),
        "predicted-warmth": int(totals.get("predicted-warmth", 0)),
    }
    n = sum(counts.values())
    shares = {
        name: (round(value / n, 4) if n else None)
        for name, value in counts.items()
    }
    lines: list[dict] = []
    failures: list[dict] = []
    for name, line_id, threshold_id in (
        ("occupancy", "attribution_occupancy_share", "attribution_occupancy_share"),
        ("capacity", "attribution_capacity_share", "attribution_capacity_share"),
    ):
        threshold = THRESHOLDS_BY_ID[threshold_id]
        share = shares[name]
        if n < MIN_EVENTS:
            verdict = "insufficient_n"
            evidence = _evidence(n)
        else:
            evidence = _evidence(n)
            verdict = (
                "met"
                if share is not None and share < threshold["threshold"]
                else "not_met"
            )
        line = {
            "line_id": line_id,
            "metric": line_id,
            "attribution": name,
            "n": n,
            "count": counts[name],
            "share": share,
            "threshold": threshold,
            "lever": threshold["lever"],
            "evidence": evidence,
            "verdict": verdict,
            "message": (
                "insufficient n" if verdict == "insufficient_n" else None
            ),
            "occupancy_basis": occupancy_basis["basis"],
        }
        lines.append(line)
        if verdict == "not_met":
            failures.append(
                {
                    "code": "threshold_not_met",
                    "line_id": line_id,
                    "lever": threshold["lever"],
                    "message": (
                        f"{name} attribution share {share} is not below the "
                        f"{threshold['comparator']} {threshold['threshold']} "
                        f"threshold (n={n})"
                    ),
                }
            )
    # predicted-warmth is published but has no share guard.
    warmth_line = {
        "line_id": "attribution_predicted_warmth_share",
        "metric": "attribution_predicted_warmth_share",
        "attribution": "predicted-warmth",
        "n": n,
        "count": counts["predicted-warmth"],
        "share": shares["predicted-warmth"],
        "threshold": None,
        "lever": LEVER_ETA_PRICING,
        "evidence": _evidence(n),
        "verdict": "insufficient_n" if n < MIN_EVENTS else "reported",
        "message": "insufficient n" if n < MIN_EVENTS else None,
        "occupancy_basis": occupancy_basis["basis"],
    }
    lines.append(warmth_line)
    summary = {
        "n": n,
        "counts": counts,
        "shares": shares,
        "occupancy_basis": occupancy_basis,
        "lines": lines,
        "insufficient_n": n < MIN_EVENTS,
    }
    return summary, lines, failures


# ---------------------------------------------------------------------------
# Relabelling checks
# ---------------------------------------------------------------------------


def _reason_counts(dataset: dict) -> dict[str, int]:
    """User-class event count per reason, including explicit zero buckets."""
    counts: dict[str, int] = {}
    for reason in sorted(
        set(KNOWN_REASONS)
        | set(_stall_by_reason(dataset))
        | set(_reason_split(dataset))
    ):
        counts[reason] = _reason_user_stats(dataset, reason)["events"]
    return counts


def _relabelling_report(
    dataset: dict, previous: dict | None
) -> tuple[dict, list[dict]]:
    """Detect umbrella labels and countable-pair relabelling."""
    now_counts = _reason_counts(dataset)
    umbrella_now = sum(now_counts.get(reason, 0) for reason in UMBRELLA_REASONS)
    all_now = sum(now_counts.values())
    failures: list[dict] = []

    if umbrella_now:
        failures.append(
            {
                "code": "umbrella_label_present",
                "line_id": "relabelling.umbrella_present",
                "lever": LEVER_ABORT_POLICY,
                "message": (
                    f"{umbrella_now} user events carry a retired umbrella label "
                    f"({', '.join(UMBRELLA_REASONS)}); every pre-first-byte "
                    "reason must be its own published bucket"
                ),
            }
        )

    now_pair = sum(now_counts.get(reason, 0) for reason in B2_COUNTED_PAIR)
    now_watchdog = sum(
        now_counts.get(reason, 0) for reason in WATCHDOG_CLASS_REASONS
    )
    now_total_stall = _user_total(dataset)["stall_seconds_per_hour"]

    block: dict = {
        "umbrella_reasons": list(UMBRELLA_REASONS),
        "umbrella_events": umbrella_now,
        "umbrella_present": umbrella_now > 0,
        "counted_pair": list(B2_COUNTED_PAIR),
        "counted_pair_events": now_pair,
        "watchdog_class_reasons": list(WATCHDOG_CLASS_REASONS),
        "watchdog_class_events": now_watchdog,
        "all_reasons_user_events": all_now,
        "total_user_stall_s_per_hour": now_total_stall,
        "compared_previous": previous is not None,
        "failure_codes": [],
    }

    if previous is not None:
        prev_counts = _reason_counts(previous)
        prev_pair = sum(prev_counts.get(reason, 0) for reason in B2_COUNTED_PAIR)
        prev_watchdog = sum(
            prev_counts.get(reason, 0) for reason in WATCHDOG_CLASS_REASONS
        )
        prev_umbrella = sum(
            prev_counts.get(reason, 0) for reason in UMBRELLA_REASONS
        )
        prev_total_stall = _user_total(previous)["stall_seconds_per_hour"]
        all_reasons = set(now_counts) | set(prev_counts)
        moved_down = {
            reason: prev_counts.get(reason, 0) - now_counts.get(reason, 0)
            for reason in sorted(all_reasons)
            if now_counts.get(reason, 0) < prev_counts.get(reason, 0)
        }
        counted_pair_fell = now_pair < prev_pair
        watchdog_class_rose = now_watchdog > prev_watchdog
        watchdog_class_fell = now_watchdog < prev_watchdog
        umbrella_rose = umbrella_now > prev_umbrella
        umbrella_fell = umbrella_now < prev_umbrella
        total_stall_rose = (
            now_total_stall is not None
            and prev_total_stall is not None
            and now_total_stall > prev_total_stall
        )
        block.update(
            {
                "previous": {
                    "umbrella_events": prev_umbrella,
                    "counted_pair_events": prev_pair,
                    "watchdog_class_events": prev_watchdog,
                    "all_reasons_user_events": sum(prev_counts.values()),
                    "total_user_stall_s_per_hour": prev_total_stall,
                },
                "counted_pair_fell": counted_pair_fell,
                "watchdog_class_rose": watchdog_class_rose,
                "watchdog_class_fell": watchdog_class_fell,
                "umbrella_rose": umbrella_rose,
                "umbrella_fell": umbrella_fell,
                "total_stall_rose": total_stall_rose,
                "reasons_moved_down": moved_down,
            }
        )
        if counted_pair_fell and watchdog_class_rose:
            failures.append(
                {
                    "code": "relabelling_counted_fell_class_rose",
                    "line_id": "relabelling.counted_pair_fell_class_rose",
                    "lever": LEVER_ABORT_POLICY,
                    "message": (
                        f"counted (b2) pair fell {prev_pair} -> {now_pair} while "
                        f"the watchdog class rose {prev_watchdog} -> "
                        f"{now_watchdog}: relabelling, not elimination"
                    ),
                }
            )
        if counted_pair_fell and umbrella_rose:
            failures.append(
                {
                    "code": "relabelling_counted_fell_umbrella_rose",
                    "line_id": "relabelling.counted_pair_fell_umbrella_rose",
                    "lever": LEVER_ABORT_POLICY,
                    "message": (
                        f"counted (b2) pair fell {prev_pair} -> {now_pair} while "
                        f"umbrella events rose {prev_umbrella} -> {umbrella_now}"
                    ),
                }
            )
        if watchdog_class_fell and total_stall_rose:
            failures.append(
                {
                    "code": "relabelling_umbrella_fell_total_stall_rose",
                    "line_id": "relabelling.umbrella_fell_total_stall_rose",
                    "lever": LEVER_ETA_PRICING,
                    "message": (
                        f"watchdog class fell {prev_watchdog} -> {now_watchdog} "
                        f"while all-reasons user stall rose {prev_total_stall} "
                        f"-> {now_total_stall} s/h: the cost moved, it did not go"
                    ),
                }
            )
        if moved_down and total_stall_rose:
            failures.append(
                {
                    "code": "relabelling_total_stall_rose",
                    "line_id": "relabelling.total_stall_rose",
                    "lever": LEVER_ETA_PRICING,
                    "message": (
                        f"reasons {sorted(moved_down)} fell while all-reasons "
                        f"user stall rose {prev_total_stall} -> "
                        f"{now_total_stall} s/h: the criterion is the whole "
                        "class, so a fall in count labels does not satisfy it"
                    ),
                }
            )
        # The aggregate criterion itself: total stall must not rise.
        if total_stall_rose and not any(
            failure["code"].startswith("relabelling_")
            for failure in failures
        ):
            failures.append(
                {
                    "code": "total_stall_rose",
                    "line_id": "relabelling.total_stall_rose",
                    "lever": LEVER_ETA_PRICING,
                    "message": (
                        f"all-reasons user stall rose {prev_total_stall} -> "
                        f"{now_total_stall} s/h against the comparison window"
                    ),
                }
            )

    block["failure_codes"] = sorted(
        {failure["code"] for failure in failures}
    )
    return block, failures


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------


def evaluate_gate(
    dataset: dict,
    *,
    admissions: dict | None = None,
    admits: int | None = None,
    previous: dict | None = None,
    levers_live: set[str] | tuple[str, ...] | list[str] | None = None,
    dataset_path: str | None = None,
    previous_path: str | None = None,
) -> dict:
    hours = _dataset_hours(dataset)
    denominator = _admission_denominator(admissions, admits)
    admits_value = denominator["value"]
    live = set(levers_live or [])
    unknown_levers = sorted(live - set(LEVERS))
    if unknown_levers:
        raise ValueError(f"unknown lever(s): {', '.join(unknown_levers)}")

    failures: list[dict] = []

    # --- aggregate all-reasons user line ---------------------------------
    total = _user_total(dataset)
    n_total = total["events"]
    threshold = THRESHOLDS_BY_ID["all_reasons_user_stall_s_per_hour"]
    stall_value = total["stall_seconds_per_hour"]
    aggregate_available = bool(total.get("available", True))
    if not aggregate_available:
        aggregate_verdict = "unavailable_no_stall_cost"
    elif n_total < MIN_EVENTS:
        aggregate_verdict = "insufficient_evidence"
    else:
        aggregate_verdict = (
            "met"
            if stall_value <= threshold["threshold"]
            else "not_met"
        )
    aggregate_line = {
        "line_id": "aggregate:all_reasons_user",
        "reason": "ALL",
        "phase": "all",
        "n": n_total,
        "rate_per_hour": _rate_per_hour(n_total, hours),
        "rate_per_1000_admits": _per_1000(n_total, admits_value),
        "stall_seconds": total["stall_seconds"],
        "stall_seconds_per_hour": stall_value,
        "p95": total["p95"],
        "threshold": threshold,
        "lever": threshold["lever"],
        "lever_live": threshold["lever"] in live,
        "evidence": _evidence(n_total),
        "verdict": aggregate_verdict,
    }
    if aggregate_verdict == "not_met":
        failures.append(
            {
                "code": "threshold_not_met",
                "line_id": aggregate_line["line_id"],
                "lever": threshold["lever"],
                "message": (
                    f"all-reasons user stall {stall_value} s/h exceeds "
                    f"{threshold['comparator']} {threshold['threshold']} s/h "
                    f"(baseline group-1 60.572 s/h; n={n_total}); owner lever: "
                    f"{threshold['lever']}"
                ),
            }
        )

    # --- per-reason lines, before-start / mid-prefill --------------------
    reasons = sorted(
        set(KNOWN_REASONS)
        | set(_stall_by_reason(dataset))
        | set(_reason_split(dataset))
    )
    reason_lines: list[dict] = []
    for reason in reasons:
        reason_lines.extend(
            _reason_phase_lines(
                dataset, reason, hours=hours, admits=admits_value
            )
        )

    # Completeness: the aggregate must equal the sum of the per-reason user
    # event bases (no reason silently excluded from the counted set).
    counted_events = sum(_reason_user_stats(dataset, r)["events"] for r in reasons)
    accounting = {
        "reasons_published": reasons,
        "successor_labels": sorted(
            set(_stall_by_reason(dataset)) - set(KNOWN_REASONS)
        ),
        "counted_user_events": counted_events,
        "aggregate_user_events": n_total,
        "complete": counted_events == n_total,
    }
    if counted_events != n_total:
        failures.append(
            {
                "code": "incomplete_reason_accounting",
                "line_id": "aggregate:all_reasons_user",
                "lever": LEVER_ETA_PRICING,
                "message": (
                    f"per-reason user events sum to {counted_events} but the "
                    f"aggregate reports {n_total}: a reason or event is missing "
                    "from the counted set"
                ),
            }
        )

    # --- never-started bucket (task_id_not_started) ----------------------
    rcs = dataset.get("release_context_split") or {}
    never = rcs.get("never_started") or {}
    never_started = {
        "bucket": TASK_ID_REASON_NOT_STARTED,
        "basis": never.get("basis", f"llama_task_id_reason={TASK_ID_REASON_NOT_STARTED}"),
        "events": int(never.get("events", 0)),
        "user": int(never.get("user", 0)),
        "audit": int(never.get("audit", 0)),
        "stall_seconds": float(never.get("stall_seconds", 0.0)),
        "stall_seconds_per_hour": float(never.get("stall_seconds_per_hour", 0.0)),
        "by_reason": never.get("by_reason") or {},
        "note": (
            "published as its own bucket; it is a llama_task_id_reason "
            "(a subclass of task_started=no) rather than an eviction reason, "
            "so it is not double-counted in the all-reasons aggregate"
        ),
    }

    # --- occupancy basis + attribution ------------------------------------
    occupancy_basis = _occupancy_basis_report(dataset)
    attribution, attribution_lines, attr_failures = _attribution_lines(
        dataset, occupancy_basis=occupancy_basis
    )
    failures.extend(attr_failures)

    # --- relabelling ------------------------------------------------------
    relabelling, relabel_failures = _relabelling_report(dataset, previous)
    failures.extend(relabel_failures)

    # --- lever-live attribution ------------------------------------------
    lever_failures: list[dict] = []
    baseline_stall = 60.572  # group-1
    aggregate_improved = (
        aggregate_verdict in ("met", "not_met")
        and stall_value is not None
        and stall_value < baseline_stall
    )
    if (
        aggregate_verdict == "met" or aggregate_improved
    ) and threshold["lever"] not in live:
        lever_failures.append(
            {
                "code": "lever_not_live",
                "line_id": aggregate_line["line_id"],
                "lever": threshold["lever"],
                "message": (
                    f"the all-reasons stall line (value {stall_value} s/h) is "
                    f"owned by {threshold['lever']} (explicitly not "
                    f"{', '.join(threshold['explicitly_not_levers'])}) but "
                    "that lever was not live in this window"
                ),
            }
        )
    for line in attribution_lines:
        if line["threshold"] is None:
            continue
        if line["verdict"] == "met" and line["lever"] not in live:
            lever_failures.append(
                {
                    "code": "lever_not_live",
                    "line_id": line["line_id"],
                    "lever": line["lever"],
                    "message": (
                        f"{line['line_id']} is met ({line['share']} vs "
                        f"{line['threshold']['comparator']} "
                        f"{line['threshold']['threshold']}) but its owning "
                        f"lever {line['lever']} was not live"
                    ),
                }
            )
    if previous is not None:
        prev_total_stall = _user_total(previous)["stall_seconds_per_hour"]
        prev_reason_counts = _reason_counts(previous)
        now_reason_counts = _reason_counts(dataset)
        for reason in sorted(set(now_reason_counts) | set(prev_reason_counts)):
            now_n = now_reason_counts.get(reason, 0)
            prev_n = prev_reason_counts.get(reason, 0)
            if (
                now_n < prev_n
                and now_n >= MIN_EVENTS
                and LEVER_ABORT_POLICY not in live
            ):
                lever_failures.append(
                    {
                        "code": "lever_not_live",
                        "line_id": f"reason:{reason}:all_phases",
                        "lever": LEVER_ABORT_POLICY,
                        "message": (
                            f"{reason} user events fell {prev_n} -> {now_n} "
                            "with abort_policy not live"
                        ),
                    }
                )
        now_total_stall = _user_total(dataset)["stall_seconds_per_hour"]
        if (
            now_total_stall is not None
            and prev_total_stall is not None
            and now_total_stall < prev_total_stall
            and n_total >= MIN_EVENTS
            and threshold["lever"] not in live
        ):
            lever_failures.append(
                {
                    "code": "lever_not_live",
                    "line_id": aggregate_line["line_id"],
                    "lever": threshold["lever"],
                    "message": (
                        "all-reasons user stall improved against the previous "
                        f"window ({prev_total_stall} -> {stall_value} s/h) "
                        f"with {threshold['lever']} not live"
                    ),
                }
            )
    failures.extend(lever_failures)

    # --- verdict ----------------------------------------------------------
    if failures:
        overall = "fail"
    elif any(
        row["verdict"] in (
            "insufficient_evidence",
            "insufficient_n",
            "unavailable_no_stall_cost",
        )
        for row in [aggregate_line, *attribution_lines]
    ):
        overall = "insufficient_evidence"
    else:
        overall = "pass"

    window = dataset.get("window") or {}
    return {
        "kind": "prefill_residual_gate",
        "work_item": WORK_ITEM,
        "gate_version": 1,
        "verdict": overall,
        "window": {
            "dataset": dataset_path,
            "start": window.get("start"),
            "end": window.get("end"),
            "hours": window.get("hours"),
            "user_all_reasons": {
                "n": n_total,
                "n_audit": max(
                    int(
                        ((dataset.get("stall_cost") or {}).get("total") or {})
                        .get("events", n_total)
                    )
                    - n_total,
                    0,
                ),
                "rate_per_hour": _rate_per_hour(n_total, hours),
                "rate_per_1000_admits": _per_1000(n_total, admits_value),
                "stall_seconds": total["stall_seconds"],
                "stall_seconds_per_hour": stall_value,
                "p95": total["p95"],
            },
            "admission_denominator": denominator,
        },
        "minimum_evidence": {
            "n": MIN_EVENTS,
            "statistical_basis": MIN_EVENTS_STATISTICAL_BASIS,
        },
        "stall_cost_available": aggregate_available,
        "thresholds": [dict(row) for row in THRESHOLDS],
        "retired_thresholds": [dict(row) for row in RETIRED_THRESHOLDS],
        "lever_definitions": dict(LEVER_DESCRIPTIONS),
        "levers_live": sorted(live),
        "baselines": [dict(row) for row in BASELINES],
        "lines": [aggregate_line, *reason_lines],
        "aggregate_line": aggregate_line,
        "reason_lines": reason_lines,
        "reason_accounting": accounting,
        "never_started": never_started,
        "attribution": attribution,
        "attribution_lines": attribution_lines,
        "occupancy_basis": occupancy_basis,
        "relabelling": relabelling,
        "lever_attribution": {
            "levers_live": {lever: lever in live for lever in LEVERS},
            "lever_definitions": dict(LEVER_DESCRIPTIONS),
            "failures": lever_failures,
        },
        "failures": failures,
        "previous_dataset": previous_path,
    }


# ---------------------------------------------------------------------------
# Rendering / CLI
# ---------------------------------------------------------------------------


def render_text(report: dict) -> str:
    lines = [
        f"Prefill residual gate ({report['work_item']}) — verdict: "
        f"{report['verdict'].upper()}",
    ]
    window = report["window"]
    user = window["user_all_reasons"]
    lines.append(
        f"Window: {window.get('start')} -> {window.get('end')} "
        f"({window.get('hours')} h)"
    )
    lines.append(
        f"All reasons, user class: n={user['n']} "
        f"rate={user['rate_per_hour']}/h "
        f"{user['rate_per_1000_admits']}/1000 admits "
        f"stall={user['stall_seconds_per_hour']} s/h p95={user['p95']}"
    )
    lines.append(
        f"Occupancy basis: {report['occupancy_basis']['basis']} "
        f"(preferred {report['occupancy_basis']['preferred_basis']})"
    )
    lines.append("Baselines: " + "; ".join(
        f"{b['name']} {b['stall_s_per_hour']} s/h"
        + (f" / {b['per_1000_admits']} per 1000 admits" if b["per_1000_admits"] is not None else "")
        for b in report["baselines"]
    ))
    lines.append(
        "Reason lines (n, rate/h, rate/1000 admits, stall s/h, p95, verdict):"
    )
    for line in report["reason_lines"]:
        if line["phase"] in (PHASE_BEFORE_START, PHASE_MID_PREFILL, PHASE_UNKNOWN):
            lines.append(
                f"  {line['reason']} [{line['phase']}]: n={line['n']} "
                f"rate={line['rate_per_hour']}/h "
                f"{line['rate_per_1000_admits']}/1000 "
                f"stall={line['stall_seconds_per_hour']} s/h "
                f"p95={line['p95']} -> {line['verdict']} "
                f"(lever {line['lever']})"
            )
    lines.append("Attribution shares:")
    for line in report["attribution_lines"]:
        lines.append(
            f"  {line['attribution']}: {line['count']}/{line['n']} = "
            f"{line['share']} -> {line['verdict']}"
        )
    if report["failures"]:
        lines.append("Failures:")
        for failure in report["failures"]:
            lines.append(
                f"  [{failure['code']}] {failure.get('line_id')}: "
                f"{failure['message']}"
            )
    else:
        lines.append("Failures: none")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="prefill_residual_gate.py",
        description=(
            "Evaluate a prefill-deadline residual window against the redesigned "
            "all-pre-first-byte-reasons gate (LP-0MWM0CSDL008RB1E)."
        ),
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="analyser JSON dataset for the window under test",
    )
    parser.add_argument(
        "--admissions",
        help=(
            "admission-conversion JSON; its totals.admission_verdicts.admit is "
            "the dispatched-local-attempts denominator for the per-1 000 rate"
        ),
    )
    parser.add_argument(
        "--admits",
        type=int,
        help="override the dispatched-local-attempts denominator",
    )
    parser.add_argument(
        "--previous",
        help=(
            "optional earlier analyser dataset for the movement/relabelling "
            "comparison (counted pair fell while class rose, umbrella fell "
            "while total stall rose, lever-live movement checks)"
        ),
    )
    parser.add_argument(
        "--lever-live",
        action="append",
        default=[],
        help=(
            "a lever live in this window (repeatable or comma-separated): "
            f"{', '.join(LEVERS)}"
        ),
    )
    parser.add_argument(
        "--json", action="store_true", help="emit the JSON gate report"
    )
    parser.add_argument(
        "--output", help="write the report here instead of stdout"
    )
    return parser.parse_args(argv)


def _load_json(path: str | None) -> dict | None:
    if not path:
        return None
    return json.loads(Path(path).read_text())


def _expand_levers(values: list[str]) -> list[str]:
    expanded: list[str] = []
    for value in values:
        for part in value.split(","):
            token = part.strip()
            if token:
                expanded.append(token)
    return expanded


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset = _load_json(args.dataset)
    admissions = _load_json(args.admissions)
    previous = _load_json(args.previous)
    levers = set(_expand_levers(args.lever_live))
    try:
        report = evaluate_gate(
            dataset,
            admissions=admissions,
            admits=args.admits,
            previous=previous,
            levers_live=levers,
            dataset_path=args.dataset,
            previous_path=args.previous,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    rendered = (
        json.dumps(report, indent=2, sort_keys=False)
        if args.json
        else render_text(report)
    )
    if args.output:
        Path(args.output).write_text(rendered + "\n")
    else:
        print(rendered)
    return 1 if report["verdict"] == "fail" else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
