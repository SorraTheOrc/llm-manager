#!/usr/bin/env python3
"""Diagnose *why* post-acceptance aborts are released before the backend starts.

LP-0MX91ERJL0002ER9 — diagnosis half of the never-started fix chain
(parent LP-0MWM0CR18001SB1U AC1). **Read-only**: this script ships no proxy
behaviour change; it classifies an existing window from the proxy log only.

Why
---

The prefill-deadline residual (W4, ``docs/dev/prefill-deadline-residual-w4-
runaway-eta-24h.md``) leaves the enforcement point evidence-blind: 78 of 94
post-acceptance aborts carry ``task_started=no``, 68 carry ``slot_id=unknown``
and 87 carry ``progress_observed=no``. The watchdog
(``proxy/proxy/router_helpers.py::_watchdog_release_reason``) measures elapsed
time from ``started_at``, stamped when the *proxy* created the dispatch record,
so queue time counts as prefill time. Before the fix can start that attrition
clock at the right instant, it needs the mechanism stated with cited evidence,
not inferred from the reason label.

The three parent-named mechanisms, and the evidence that separates them
-----------------------------------------------------------------------

1. **Queue wait behind the other slot's prefill**
   (``queue_wait_behind_other_prefill``). The dispatch was admitted while the
   backend was working on another prompt, so its own task could not start.
   Evidence (any one suffices): a second *dispatch record* was in flight at the
   release instant (``local_in_flight_requests >= 2``); another session emitted
   prefill progress inside the dispatch window; or the record itself carries a
   measured ``queue_wait_s > 0``.
2. **A blind progress signal** (``blind_progress_signal``). Nothing was queued
   in front of the dispatch, but the proxy could not see whether its task had
   started: the line carries no slot attribution (``slot_id=unknown``,
   ``task_started=no``) and the availability view was *withheld* at the release
   instant (``availability_unknown=true`` / ``slot_counts_stale=true`` — the
   status handler publishes ``available_slots=0`` whenever the slot data came
   from the last-known cache, so a ``0`` under that flag is *unknown*, never
   "full").
3. **An admission that could not complete**
   (``admission_could_not_complete``). A slot *was* bound (``slot_id`` known)
   and the cached ``/slots`` snapshot said nothing was processing it
   (``llama_task_id_reason=task_id_not_started``), with no queue evidence: the
   admission never produced a started task on its own slot.

A fourth, explicit residual — ``unclassifiable`` — covers events whose dispatch
was shorter than the status poll interval, so the window contains no occupancy
sample at all. They are never assigned a mechanism by inference.

Method
------

For every ``local_eviction_after_acceptance`` line in the window the script
joins the raw evidence the proxy already logs:

- the ``lease_released`` line that immediately precedes it (the release half of
  the sequence, with ``elapsed_s`` / ``stalled_for_s``);
- every ``status_request`` line inside ``[ts - elapsed_s, ts]`` — the admission
  view (``available_slots``, ``availability_unknown``, ``slot_counts_stale``,
  ``local_in_flight_requests``, ``measured_in_flight_requests``,
  ``local_lease_hosts_tracked``, ``local_owner_session_id``, ``capacity_hint``);
- ``local_dispatch_denied`` / ``local_occupancy_divergence`` lines for the
  session (they name the competing owner and ``llama_available_slots``);
- other sessions' ``lease_extended_during_prefill`` /
  ``prefill_wait_exceeds_threshold`` / ``prefill_progress_measured`` lines —
  proof that another prompt was actually prefilling.

Usage
-----

    python3 proxy/scripts/analyse_never_started_mechanism.py \\
        --start "2026-12-02 21:45:00" --end "2026-12-03 21:45:00" \\
        --json --output docs/dev/never-started-mechanism-w4-24h.json

Without ``--json`` a short text summary is printed.

Attributable vs countable vs blind absence (LP-0MXAZMDXX000OAD7)
-----------------------------------------------------------------

The never-started population is split three ways in the ``slot_id_resolution``
block: events whose ``slot_id`` **resolved** to a slot, events that are
*countably unattributable* (``slot_id=unknown`` **with** an explicit
``slot_id_unavailable_reason=`` from the closed C3 vocabulary —
``proxy/proxy/observability.py::SLOT_ID_UNAVAILABLE_REASONS``) and *blind*
events (``slot_id=unknown`` with **no** reason emitted — a pre-change line).
The three sum exactly to the never-started total (asserted at build time); a
pre-change corpus therefore reports every unattributable event as blind, so a
re-run can never retroactively "improve" a historical figure.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import analyse_prefill_deadline_residual as residual

DEFAULT_LOG_DIR = residual.DEFAULT_LOG_DIR
DEFAULT_LOG_GLOB = residual.DEFAULT_LOG_GLOB

MECHANISM_QUEUE = "queue_wait_behind_other_prefill"
MECHANISM_BLIND = "blind_progress_signal"
MECHANISM_ADMISSION = "admission_could_not_complete"
MECHANISM_UNCLASSIFIABLE = "unclassifiable"
MECHANISMS = (
    MECHANISM_QUEUE,
    MECHANISM_BLIND,
    MECHANISM_ADMISSION,
    MECHANISM_UNCLASSIFIABLE,
)

MECHANISM_NOTES = {
    MECHANISM_QUEUE: (
        "The dispatch waited behind another prompt's prefill: a second dispatch "
        "record was in flight, another session was prefilling, or the record "
        "carries a measured queue wait at the release instant."
    ),
    MECHANISM_BLIND: (
        "Nothing was queued in front of the dispatch. It carries no slot "
        "attribution and the availability view was withheld (unknown/stale) or "
        "reported a free slot at the release instant: the release was decided "
        "on a record the proxy could not observe."
    ),
    MECHANISM_ADMISSION: (
        "A slot was bound and the cached /slots snapshot reported nothing "
        "processing it, with no queue evidence: the admission never produced a "
        "started backend task on its own slot."
    ),
    MECHANISM_UNCLASSIFIABLE: (
        "No status sample falls inside the dispatch window (the dispatch was "
        "shorter than the poll interval), so no mechanism is assigned."
    ),
}

#: The single knob the fix item adds (LP-0MX91FB4U003EV5J AC3). The value is
#: recorded here because this dataset is what the fix consumes verbatim.
BUDGET_KNOB = "local_dispatch_queue_wait_budget_seconds"
BUDGET_SECONDS = 45.0

#: Repository root — this file lives at ``<repo>/proxy/scripts/``.
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "proxy" / "config.yaml"

#: Values the budget must sit between. The two config keys are read from
#: ``proxy/config.yaml`` at run time (a value change must move the decision,
#: never the doc); the two ceilings are code defaults with no config key, so
#: they are pinned here with the file/line that owns them.
CONFIG_DEFAULTS = {
    "contention_queue_max_wait_seconds": 30.0,
    "local_prefill_deadline_seconds": 180.0,
}
CODE_DEFAULTS = {
    # proxy/proxy/router_helpers.py:1260 (``_local_first_byte_timeout_seconds``)
    "local_dispatch_first_byte_timeout_seconds": 840.0,
    # proxy/proxy/router_helpers.py:1207 (``_local_max_prefill_seconds``)
    "local_dispatch_max_prefill_seconds": 900.0,
}
#: The prefill deadline's documented default (``local_prefill_deadline_seconds``
#: docstring in ``proxy/config.yaml``; also the rollback value that
#: LP-0MVN3KMGI009BZ0D restores). The budget must stay below this too, so a
#: rollback cannot invert the ordering.
PREFILL_DEADLINE_DOCUMENTED_DEFAULT_SECONDS = 90.0

BACKEND_STARTED_DEFINITION = (
    "A dispatch is *not started* while the cached /slots snapshot shows its "
    "target slot occupied by a different id_task, or while the admission view "
    "has no free slot. The predicate is occupancy-derived and reads only the "
    "already-cached snapshot (proxy/proxy/observability.py::"
    "slot_task_id_from_cache) plus the admission view's free-slot state — never "
    "a new upstream /slots call. Because the status handler publishes "
    "available_slots=0 whenever the slot data is cache-served "
    "(availability_unknown=true), an unattributable record is treated as *not "
    "started* (fail closed) and carries an explicit indeterminate marker."
)

ORDERING_NOTE = (
    "contention_queue_max_wait_seconds (30 s) < local_dispatch_queue_wait_"
    "budget_seconds (45 s) < local_prefill_deadline_seconds (90 s documented "
    "default; 180 s shipped) < local_dispatch_first_byte_timeout_seconds "
    "(840 s) < local_dispatch_max_prefill_seconds (900 s). The budget sits "
    "above the proxy's contention queue (reusing that number would conflate the "
    "contention queue with the backend slot queue) and below every prefill cut, "
    "so an admitted-but-not-started dispatch is released by its own reason "
    "(prefill_queue_wait_exceeded) before any progress-blind cut can fire."
)


# ---------------------------------------------------------------------------
# Parsed evidence
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StatusView:
    """One ``status_request`` line — the admission view at that instant.

    ``available_slots`` is ``None`` only when the field is absent or
    ``unknown``. A ``0`` under ``availability_unknown=true`` is *withheld*, not
    observed: the status handler force-publishes 0 when the slot counts or the
    slot detail came from the last-known cache, so it must never be read as
    "the backend was full".
    """

    ts: datetime
    available_slots: int | None
    availability_unknown: bool
    slot_counts_stale: bool
    in_flight: int
    measured_in_flight: int | None
    lease_hosts: int | None
    owner_session: str | None
    capacity_hint: str | None
    total_slots: int | None

    @property
    def withholds_availability(self) -> bool:
        return self.availability_unknown or self.slot_counts_stale

    @property
    def proves_no_free_slot(self) -> bool:
        """True only for a *fresh* zero: withheld zeros prove nothing."""
        return self.available_slots == 0 and not self.withholds_availability

    @property
    def proves_free_slot(self) -> bool:
        return (
            self.available_slots is not None
            and self.available_slots >= 1
            and not self.withholds_availability
        )


@dataclass(frozen=True)
class ProgressLine:
    ts: datetime
    session: str
    kind: str


@dataclass(frozen=True)
class DeniedLine:
    ts: datetime
    session: str
    owner: str | None
    llama_available_slots: int | None
    prefill_in_flight: int | None


@dataclass(frozen=True)
class ReleaseLine:
    ts: datetime
    session: str
    reason: str
    elapsed_s: float | None
    stalled_for_s: float | None


@dataclass
class Evidence:
    views: list[StatusView] = field(default_factory=list)
    progress: list[ProgressLine] = field(default_factory=list)
    denied: list[DeniedLine] = field(default_factory=list)
    releases: list[ReleaseLine] = field(default_factory=list)
    raw_evictions: dict[tuple[str, str, str], str] = field(default_factory=dict)
    raw_releases: dict[tuple[str, str, str], str] = field(default_factory=dict)
    lines_in_window: int = 0
    duplicate_lines_dropped: int = 0
    files_read: int = 0


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _bool_field(value: str | None) -> bool:
    return str(value).strip().lower() == "true"


def _int_or_none(value: str | None) -> int | None:
    return residual._maybe_int(value)


def _float_or_none(value: str | None) -> float | None:
    return residual._float(value)


def _parse_status(raw: str, ts: datetime) -> StatusView | None:
    fields = residual.parse_fields(raw)
    return StatusView(
        ts=ts,
        available_slots=_int_or_none(fields.get("available_slots")),
        availability_unknown=_bool_field(fields.get("availability_unknown")),
        slot_counts_stale=_bool_field(fields.get("slot_counts_stale")),
        in_flight=residual._int(fields.get("local_in_flight_requests")),
        measured_in_flight=_int_or_none(fields.get("measured_in_flight_requests")),
        lease_hosts=_int_or_none(fields.get("local_lease_hosts_tracked")),
        owner_session=residual._maybe_str(fields.get("local_owner_session_id")),
        capacity_hint=residual._maybe_str(fields.get("capacity_hint")),
        total_slots=_int_or_none(fields.get("total_slots")),
    )


def parse_evidence(lines, start: datetime, end: datetime) -> Evidence:
    """Parse the raw log lines into the indices the classification needs.

    Duplicate lines are dropped exactly as
    :func:`analyse_prefill_deadline_residual.parse_window` does (rotation keeps
    pre-restart copies), so a join cannot double-count an eviction.
    """
    evidence = Evidence()
    seen: set[str] = set()
    for raw in lines:
        ts = residual.parse_timestamp(raw)
        if ts is None or not (start <= ts < end):
            continue
        evidence.lines_in_window += 1
        if raw in seen:
            evidence.duplicate_lines_dropped += 1
            continue
        seen.add(raw)
        if "local_eviction_after_acceptance " in raw:
            fields = residual.parse_fields(raw)
            key = (str(ts), fields.get("session") or "unknown", fields.get("reason") or "")
            evidence.raw_evictions.setdefault(key, raw)
            continue
        if " - WARNING - lease_released " in raw:
            fields = residual.parse_fields(raw)
            release = ReleaseLine(
                ts=ts,
                session=fields.get("session") or "unknown",
                reason=fields.get("reason") or "unknown",
                elapsed_s=_float_or_none(fields.get("elapsed_s")),
                stalled_for_s=_float_or_none(fields.get("stalled_for_s")),
            )
            evidence.releases.append(release)
            evidence.raw_releases.setdefault(
                (str(ts), release.session, release.reason), raw
            )
            continue
        if "status_request " in raw:
            view = _parse_status(raw, ts)
            if view is not None:
                evidence.views.append(view)
            continue
        if "local_dispatch_denied " in raw:
            fields = residual.parse_fields(raw)
            evidence.denied.append(
                DeniedLine(
                    ts=ts,
                    session=fields.get("session") or "unknown",
                    owner=residual._maybe_str(fields.get("owner")),
                    llama_available_slots=_int_or_none(
                        fields.get("llama_available_slots")
                    ),
                    prefill_in_flight=_int_or_none(fields.get("prefill_in_flight")),
                )
            )
            continue
        for token in (
            "lease_extended_during_prefill ",
            "prefill_wait_exceeds_threshold ",
            "prefill_progress_measured ",
        ):
            if token in raw:
                fields = residual.parse_fields(raw)
                session = residual._maybe_str(fields.get("session"))
                if session:
                    evidence.progress.append(
                        ProgressLine(ts=ts, session=session, kind=token.strip())
                    )
                break
    return evidence


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def _percentiles(values, points=(10, 25, 50, 75, 90)) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {f"p{point}": None for point in points} | {"count": 0}
    out: dict = {"count": len(ordered)}
    for point in points:
        index = min(len(ordered) - 1, int(round(point / 100 * (len(ordered) - 1))))
        out[f"p{point}"] = round(ordered[index], 3)
    return out


def classify(event, evidence: Evidence, slot_unavailable_reason: str | None = None) -> tuple[str, dict]:
    """Return ``(mechanism, facts)`` for one never-started eviction.

    Precedence is fixed and explicit: proven queue evidence first, then a bound
    slot that never started, then the blind view. A record is never assigned
    the queue mechanism on the strength of a *withheld* ``available_slots=0``.

    ``slot_unavailable_reason`` is the explicit C3 reason parsed from the
    eviction line when ``slot_id`` stayed unknown (LP-0MXAZMDXX000OAD7): the
    blind classification prefers it when present, so a countably
    unattributable event stays distinguishable from a blind one in ``facts``.
    """
    start = event.dispatch_start
    views = [v for v in evidence.views if start <= v.ts <= event.ts]
    facts: dict = {
        "dispatch_start": str(start),
        "release_ts": str(event.ts),
        "slot_id": event.slot_id,
        "slot_id_unavailable_reason": slot_unavailable_reason,
        "task_id_reason": event.task_id_reason,
        "progress_observed": event.progress_observed,
        "measured_queue_wait_s": event.queue_wait_s,
        "status_polls": len(views),
    }
    if not views:
        facts["reason"] = "no_status_sample_in_dispatch_window"
        return MECHANISM_UNCLASSIFIABLE, facts

    last = views[-1]
    others = sorted(
        {
            line.session
            for line in evidence.progress
            if line.session != event.session and start <= line.ts <= event.ts
        }
    )
    denied = [
        d
        for d in evidence.denied
        if d.session == event.session
        and start <= d.ts <= event.ts + timedelta(seconds=30)
    ]
    queue_evidence = []
    if last.in_flight >= 2:
        queue_evidence.append("second_dispatch_record_in_flight")
    if others:
        queue_evidence.append("other_session_prefilling")
    if event.queue_wait_s is not None and event.queue_wait_s > 0:
        queue_evidence.append("measured_queue_wait")

    facts.update(
        {
            "available_slots_at_release": last.available_slots,
            "availability_unknown_at_release": last.availability_unknown,
            "slot_counts_stale_at_release": last.slot_counts_stale,
            "in_flight_at_release": last.in_flight,
            "measured_in_flight_at_release": last.measured_in_flight,
            "lease_hosts_at_release": last.lease_hosts,
            "owner_session_at_release": last.owner_session,
            "capacity_hint_at_release": last.capacity_hint,
            "total_slots_at_release": last.total_slots,
            "fresh_zero_slot_polls": sum(1 for v in views if v.proves_no_free_slot),
            "fresh_free_slot_polls": sum(1 for v in views if v.proves_free_slot),
            "withheld_availability_polls": sum(
                1 for v in views if v.withholds_availability
            ),
            "other_sessions_prefilling": others[:5],
            "queue_evidence": queue_evidence,
            "denied_evidence": [
                {
                    "ts": str(d.ts),
                    "owner": d.owner,
                    "llama_available_slots": d.llama_available_slots,
                    "prefill_in_flight": d.prefill_in_flight,
                }
                for d in denied[:2]
            ],
        }
    )

    if queue_evidence:
        return MECHANISM_QUEUE, facts
    if event.task_id_reason == "task_id_not_started":
        return MECHANISM_ADMISSION, facts
    if slot_unavailable_reason:
        # LP-0MXAZMDXX000OAD7: the line stated *why* the slot is unknown — a
        # countable absence, not blindness. Prefer it over the availability
        # view so the two stay distinguishable in facts and diagnostics.
        facts["blind_evidence"] = f"explicit_unavailable_reason:{slot_unavailable_reason}"
        return MECHANISM_BLIND, facts
    if last.withholds_availability or last.proves_free_slot:
        facts["blind_evidence"] = (
            "availability_withheld"
            if last.withholds_availability
            else "free_slot_at_release"
        )
        return MECHANISM_BLIND, facts
    facts["blind_evidence"] = "no_slot_attribution"
    return MECHANISM_BLIND, facts


def queue_latency(events, evidence: Evidence, budget_s: float, horizon_s: float = 1800.0) -> dict:
    """Seconds from each release to the next *published free slot*.

    This is a proxy for how long the dispatch would have waited, not a causal
    queue length: the release itself may free capacity. It is reported with
    that caveat in the document, and the same-prompt retry join published by
    the W4 report (abort→first byte p50 29.385 s) is the cross-check.
    """
    latencies: list[float] = []
    missing = 0
    for event in events:
        found = None
        for view in evidence.views:
            if view.ts <= event.ts:
                continue
            waited = (view.ts - event.ts).total_seconds()
            if waited > horizon_s:
                break
            if view.proves_free_slot:
                found = waited
                break
        if found is None:
            missing += 1
        else:
            latencies.append(found)
    within_budget = sum(1 for value in latencies if value <= budget_s)
    return {
        "basis": "seconds_from_release_to_first_fresh_available_slots_ge_1",
        "caveat": (
            "The release itself can free capacity, so this is an upper bound on "
            "the queue the dispatch would have waited out, not a causal queue "
            "length. The W4 retry join (abort→first byte on the same prompt, "
            "p50 29.385 s) is the independent cross-check."
        ),
        "sample": len(latencies),
        "no_free_slot_within_horizon": missing,
        "horizon_s": horizon_s,
        "percentiles": _percentiles(latencies),
        "within_budget": {"seconds": budget_s, "events": within_budget,
                          "share": _share(within_budget, len(latencies))},
        "within_prefill_deadline": {
            "seconds": PREFILL_DEADLINE_DOCUMENTED_DEFAULT_SECONDS,
            "events": sum(
                1 for value in latencies
                if value <= PREFILL_DEADLINE_DOCUMENTED_DEFAULT_SECONDS
            ),
            "share": _share(
                sum(
                    1 for value in latencies
                    if value <= PREFILL_DEADLINE_DOCUMENTED_DEFAULT_SECONDS
                ),
                len(latencies),
            ),
        },
    }


def _share(part: int, total: int) -> float:
    return round(part / total, 4) if total else 0.0


def _slot_unavailable_reason(raw_eviction_line: str) -> str | None:
    """Parse the trailing ``slot_id_unavailable_reason=`` key (LP-0MXAZMDXX000OAD7).

    The key is emitted only when ``slot_id`` stayed unknown (slice C3), so a
    pre-change line — or a resolved one — yields ``None``. Values are counted
    as emitted: this read-only tool does not re-validate the closed
    ``SLOT_ID_UNAVAILABLE_REASONS`` vocabulary, it reports what the line says.
    """
    if not raw_eviction_line:
        return None
    return residual._maybe_str(
        residual.parse_fields(raw_eviction_line).get("slot_id_unavailable_reason")
    )


# ---------------------------------------------------------------------------
# Budget decision (AC3)
# ---------------------------------------------------------------------------


def _config_values(config_path: Path) -> tuple[dict, str]:
    """Read the two config-owned ordering values, with a documented fallback."""
    values = dict(CONFIG_DEFAULTS)
    if not config_path.is_file():
        return values, f"fallback: {config_path} not found"
    try:
        import yaml  # optional dependency of this read-only tool

        payload = yaml.safe_load(config_path.read_text())
    except Exception as exc:  # pragma: no cover - defensive
        return values, f"fallback: {config_path} unreadable ({exc})"
    server = payload.get("server") if isinstance(payload, dict) else None
    if not isinstance(server, dict):
        return values, f"fallback: no server section in {config_path}"
    for key in CONFIG_DEFAULTS:
        if key in server and isinstance(server[key], (int, float)):
            values[key] = float(server[key])
    try:
        label = str(config_path.relative_to(REPO_ROOT))
    except ValueError:  # pragma: no cover - config outside the checkout
        label = str(config_path)
    return values, label


def budget_decision(config_path: Path, latency: dict) -> dict:
    config, source = _config_values(config_path)
    contention = config["contention_queue_max_wait_seconds"]
    deadline_shipped = config["local_prefill_deadline_seconds"]
    first_byte = CODE_DEFAULTS["local_dispatch_first_byte_timeout_seconds"]
    max_prefill = CODE_DEFAULTS["local_dispatch_max_prefill_seconds"]
    ordering_holds = (
        contention < BUDGET_SECONDS < PREFILL_DEADLINE_DOCUMENTED_DEFAULT_SECONDS
        < first_byte < max_prefill
        and BUDGET_SECONDS < deadline_shipped
        and deadline_shipped < first_byte < max_prefill
    )
    return {
        "knob": BUDGET_KNOB,
        "value_seconds": BUDGET_SECONDS,
        "kill_switch": "0 disables the gate and restores today's decision exactly",
        "ordering": {
            "contention_queue_max_wait_seconds": contention,
            "local_dispatch_queue_wait_budget_seconds": BUDGET_SECONDS,
            "local_prefill_deadline_seconds_documented_default": (
                PREFILL_DEADLINE_DOCUMENTED_DEFAULT_SECONDS
            ),
            "local_prefill_deadline_seconds_shipped": deadline_shipped,
            "local_dispatch_first_byte_timeout_seconds": first_byte,
            "local_dispatch_max_prefill_seconds": max_prefill,
        },
        "ordering_holds": ordering_holds,
        "ordering_note": ORDERING_NOTE,
        "sources": {"config": source, "code_defaults": CODE_DEFAULTS},
        "derivation": {
            "min_seconds": round(contention + 0.0, 3),
            "observed_queue_latency": latency["percentiles"],
            "share_of_releases_within_budget": latency["within_budget"]["share"],
            "share_of_releases_within_documented_deadline": latency[
                "within_prefill_deadline"
            ]["share"],
        },
        "backend_started_definition": BACKEND_STARTED_DEFINITION,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _row(events, hours: float) -> dict:
    stall = round(sum(e.elapsed_s for e in events), 1)
    user_stall = round(
        sum(e.elapsed_s for e in events if not residual.is_audit_session(e.session)), 1
    )
    return {
        "events": len(events),
        "stall_seconds": stall,
        "stall_seconds_per_hour": round(stall / hours, 3) if hours else 0.0,
        "user": sum(1 for e in events if not residual.is_audit_session(e.session)),
        "audit": sum(1 for e in events if residual.is_audit_session(e.session)),
        "user_stall_seconds": user_stall,
        "user_stall_seconds_per_hour": (
            round(user_stall / hours, 3) if hours else 0.0
        ),
        "by_reason": dict(sorted(Counter(e.reason for e in events).items())),
    }


def summarise(rows, never_started, all_events, evidence: Evidence, hours: float) -> dict:
    """Aggregate the per-event classification into the published dataset."""
    by_mechanism: dict[str, list] = {name: [] for name in MECHANISMS}
    for event, mechanism, _facts in rows:
        by_mechanism[mechanism].append(event)
    total_stall = sum(e.elapsed_s for e in never_started) or 0.0

    mechanisms: dict[str, dict] = {}
    for name in MECHANISMS:
        events = by_mechanism[name]
        row = _row(events, hours)
        row["share_of_events"] = _share(len(events), len(never_started))
        row["share_of_stall"] = _share(row["stall_seconds"], total_stall)
        row["evidenced_never_started"] = sum(
            1 for e in events if e.task_id_reason == "task_id_not_started"
        )
        row["unattributable_slot"] = sum(1 for e in events if e.slot_id is None)
        row["note"] = MECHANISM_NOTES[name]
        mechanisms[name] = row

    evidenced = [e for e in never_started if e.task_id_reason == "task_id_not_started"]
    unattributable = [
        e for e in never_started if e.task_id_reason != "task_id_not_started"
    ]

    # LP-0MXAZMDXX000OAD7: attributable vs countable vs blind absence. The
    # reason is counted over *every* never-started event (the proxy contract
    # emits it only for slot_id=unknown), so a resolved line carrying a reason
    # would make the three counts overshoot the total — the assertion below
    # refuses to publish an internally inconsistent dataset (same style as the
    # budget-ordering check: the invariant is asserted, not merely reported).
    resolved_slot_events = sum(
        1 for _event, _mechanism, facts in rows if facts["slot_id"] is not None
    )
    reason_counts = Counter(
        facts["slot_id_unavailable_reason"]
        for _event, _mechanism, facts in rows
        if facts.get("slot_id_unavailable_reason")
    )
    countably_unattributable = sum(reason_counts.values())
    blind_no_reason = sum(
        1
        for _event, _mechanism, facts in rows
        if facts["slot_id"] is None
        and not facts.get("slot_id_unavailable_reason")
    )
    assert (
        resolved_slot_events + countably_unattributable + blind_no_reason
        == len(never_started)
    ), (
        "slot_id_resolution counts do not sum to the never-started total: "
        f"{resolved_slot_events} resolved + {countably_unattributable} "
        f"countably unattributable + {blind_no_reason} blind != "
        f"{len(never_started)} (a reason on a resolved slot_id would mean a "
        "line violating the emission contract)"
    )
    slot_id_resolution = {
        "never_started_total": len(never_started),
        "resolved_slot_id": resolved_slot_events,
        "countably_unattributable": countably_unattributable,
        "by_unavailable_reason": dict(sorted(reason_counts.items())),
        "blind_no_reason_emitted": blind_no_reason,
        "note": (
            "resolved = slot_id known; countably unattributable = slot_id "
            "unknown with an explicit slot_id_unavailable_reason (C3 "
            "vocabulary); blind = slot_id unknown with no reason emitted "
            "(a pre-change line). The three sum to never_started_total."
        ),
    }

    def bucket(population):
        counts = Counter(
            mechanism for event, mechanism, _facts in rows if event in population
        )
        ordered = sorted(
            counts.items(), key=lambda item: (-counts[item[0]], MECHANISMS.index(item[0]))
        )
        row = _row(population, hours)
        row["dominant_mechanism"] = ordered[0][0] if ordered else None
        row["by_mechanism"] = {name: counts.get(name, 0) for name in MECHANISMS}
        row["residual_unclassifiable_share"] = _share(
            counts.get(MECHANISM_UNCLASSIFIABLE, 0), len(population)
        )
        return row

    dominant = max(
        MECHANISMS, key=lambda name: len(by_mechanism[name])
    )
    observable = [e for e in never_started if any(
        e.dispatch_start <= v.ts <= e.ts for v in evidence.views
    )]
    release_views = []
    for event in observable:
        views = [v for v in evidence.views if event.dispatch_start <= v.ts <= event.ts]
        if views:
            release_views.append(views[-1])

    return {
        "population": {
            "post_acceptance_aborts": len(all_events),
            "never_started": len(never_started),
            "never_started_share_of_aborts": _share(len(never_started), len(all_events)),
            "evidenced_never_started": len(evidenced),
            "unattributable_never_started": len(unattributable),
            "never_started_stall_seconds": round(total_stall, 1),
            "never_started_stall_seconds_per_hour": (
                round(total_stall / hours, 3) if hours else 0.0
            ),
            "never_started_user_stall_seconds": round(
                sum(
                    e.elapsed_s
                    for e in never_started
                    if not residual.is_audit_session(e.session)
                ),
                1,
            ),
            "never_started_user_stall_seconds_per_hour": (
                round(
                    sum(
                        e.elapsed_s
                        for e in never_started
                        if not residual.is_audit_session(e.session)
                    )
                    / hours,
                    3,
                )
                if hours
                else 0.0
            ),
            "observable_with_status_sample": len(observable),
        },
        "dominant_mechanism": dominant,
        "slot_id_resolution": slot_id_resolution,
        "mechanisms": mechanisms,
        "by_bucket": {
            "evidenced_never_started": bucket(evidenced),
            "unattributable_slot": bucket(unattributable),
        },
        "diagnostics": {
            "release_in_flight_counts": dict(
                sorted(Counter(
                    str(facts.get("in_flight_at_release")) for _e, _m, facts in rows
                ).items())
            ),
            "release_capacity_hint_counts": dict(
                sorted(Counter(
                    str(facts.get("capacity_hint_at_release")) for _e, _m, facts in rows
                ).items())
            ),
            "queue_evidence_counts": dict(
                sorted(Counter(
                    item for _e, _m, facts in rows
                    for item in facts.get("queue_evidence", [])
                ).items())
            ),
            "release_line_missing": sum(
                1 for _e, _m, facts in rows
                if not facts["cites"]["lease_released"]
            ),
            "measured_slots_busy_with_single_record": sum(
                1
                for _e, _m, facts in rows
                if (facts.get("measured_in_flight_at_release") or 0) >= 2
                and (facts.get("in_flight_at_release") or 0) <= 1
            ),
            "blind_evidence_counts": dict(
                sorted(Counter(
                    facts["blind_evidence"] for _e, _m, facts in rows
                    if "blind_evidence" in facts
                ).items())
            ),
        },
        "view_health_at_release": {
            "sample": len(release_views),
            "availability_withheld": sum(
                1 for v in release_views if v.withholds_availability
            ),
            "availability_withheld_share": _share(
                sum(1 for v in release_views if v.withholds_availability),
                len(release_views),
            ),
            "available_slots_published_zero": sum(
                1 for v in release_views if v.available_slots == 0
            ),
            "fresh_zero_slots": sum(1 for v in release_views if v.proves_no_free_slot),
            "fresh_free_slots": sum(1 for v in release_views if v.proves_free_slot),
            "windows_with_no_fresh_sample": sum(
                1
                for event in observable
                if not any(
                    not v.withholds_availability
                    for v in evidence.views
                    if event.dispatch_start <= v.ts <= event.ts
                )
            ),
        },
    }


def build_report(log, evidence: Evidence, start: datetime, end: datetime, argv=None) -> dict:
    hours = (end - start).total_seconds() / 3600.0
    never_started = [e for e in log.evictions if e.task_started is False]
    rows = []
    for event in never_started:
        text = evidence.raw_evictions.get((str(event.ts), event.session, event.reason), "")
        # LP-0MXAZMDXX000OAD7: the countable-absence reason lives on the raw
        # eviction line (slice C3 appends it as a trailing key only when the
        # slot stayed unknown); parse it into the per-event record here.
        slot_unavailable_reason = _slot_unavailable_reason(text)
        mechanism, facts = classify(event, evidence, slot_unavailable_reason)
        facts["cites"] = {
            "lease_released": _release_cite(event, evidence),
            "local_eviction_after_acceptance": text,
        }
        rows.append((event, mechanism, facts))
    latency = queue_latency(never_started, evidence, BUDGET_SECONDS)
    report = {
        "window": {
            "start": str(start),
            "end": str(end),
            "hours": round(hours, 3),
        },
        "command": "python3 proxy/scripts/analyse_never_started_mechanism.py "
        + " ".join(_quote(token) for token in (argv if argv is not None else sys.argv[1:])),
        "source": {
            "log_dir": str(DEFAULT_LOG_DIR),
            "log_glob": DEFAULT_LOG_GLOB,
            "files_read": evidence.files_read,
            "lines_in_window": evidence.lines_in_window,
            "duplicate_lines_dropped": evidence.duplicate_lines_dropped,
        },
        "classification_rule": {
            "queue_wait_behind_other_prefill": (
                "local_in_flight_requests >= 2 at the release instant, or "
                "another session emitted prefill progress inside the dispatch "
                "window, or the record carries a measured queue_wait_s > 0"
            ),
            "admission_could_not_complete": (
                "no queue evidence and llama_task_id_reason="
                "task_id_not_started (a slot was bound, /slots said nothing was "
                "processing it)"
            ),
            "blind_progress_signal": (
                "no queue evidence, no bound slot, and the availability view was "
                "withheld (availability_unknown / slot_counts_stale) or reported "
                "a free slot at the release instant; an explicit "
                "slot_id_unavailable_reason on the line is preferred as the "
                "blind evidence when present, marking a countable absence "
                "rather than blindness"
            ),
            "unclassifiable": "no status_request sample inside the dispatch window",
            "withheld_zero": (
                "available_slots=0 under availability_unknown=true is *unknown*, "
                "never 'the backend was full' (proxy/proxy/handlers.py)"
            ),
        },
        "queue_latency": latency,
        "budget_decision": budget_decision(CONFIG_PATH, latency),
    }
    report.update(summarise(rows, never_started, log.evictions, evidence, hours))
    report["events"] = [
        {
            "ts": str(event.ts),
            "session": event.session,
            "session_class": "audit" if residual.is_audit_session(event.session) else "user",
            "reason": event.reason,
            "elapsed_s": event.elapsed_s,
            "eta_prefill_s": event.eta_prefill_s,
            "estimated_tokens": event.estimated_tokens,
            "new_tokens": event.new_tokens,
            "slot_id": event.slot_id,
            "slot_id_unavailable_reason": facts["slot_id_unavailable_reason"],
            "task_id_reason": event.task_id_reason,
            "progress_observed": event.progress_observed,
            "mechanism": mechanism,
            "facts": facts,
        }
        for event, mechanism, facts in rows
    ]
    return report


def _quote(token: str) -> str:
    return f'"{token}"' if " " in token else token


def _release_cite(event, evidence: Evidence) -> str:
    best = None
    for release in evidence.releases:
        if release.session != event.session:
            continue
        if release.ts > event.ts + timedelta(seconds=2):
            continue
        if release.ts < event.ts - timedelta(seconds=10):
            continue
        if best is None or release.ts > best.ts:
            best = release
    if best is None:
        return None
    return evidence.raw_releases.get((str(best.ts), best.session, best.reason))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_window_arg(value: str) -> datetime:
    return residual._parse_window_arg(value)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--log-dir",
        default=DEFAULT_LOG_DIR,
        help=f"proxy log directory (default {DEFAULT_LOG_DIR})",
    )
    parser.add_argument(
        "--log-glob",
        default=DEFAULT_LOG_GLOB,
        help=f"file glob inside --log-dir (default {DEFAULT_LOG_GLOB})",
    )
    parser.add_argument("--start", required=True, help="window start, 'YYYY-MM-DD HH:MM:SS' (UTC)")
    parser.add_argument("--end", required=True, help="window end, 'YYYY-MM-DD HH:MM:SS' (UTC, exclusive)")
    parser.add_argument("--output", help="write the JSON report here instead of stdout")
    parser.add_argument("--json", action="store_true", help="emit the JSON dataset")
    return parser.parse_args(argv if argv is not None else sys.argv[1:])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    start = _parse_window_arg(args.start)
    end = _parse_window_arg(args.end)
    paths = sorted(Path(args.log_dir).glob(args.log_glob))
    if not paths:
        print(f"no logs matched {args.log_dir}/{args.log_glob}", file=sys.stderr)
        return 2
    failures: list[str] = []
    lines = residual.read_log_lines(paths, failures)
    evidence = parse_evidence(lines, start, end)
    evidence.files_read = len(paths)
    log = residual.parse_window(lines, start, end)
    report = build_report(log, evidence, start, end, argv)
    report["source"]["unreadable_files"] = failures
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1) + "\n")
    if args.json:
        if not args.output:
            print(json.dumps(report, indent=1))
    else:
        print(text_summary(report))
    return 0


def text_summary(report: dict) -> str:
    population = report["population"]
    lines = [
        "never-started release mechanism",
        "=" * 32,
        f"window                : {report['window']['start']} -> {report['window']['end']}"
        f" ({report['window']['hours']:.3f} h)",
        f"post-acceptance aborts: {population['post_acceptance_aborts']:,}",
        f"never started         : {population['never_started']:,} "
        f"({population['never_started_share_of_aborts'] * 100:.2f} %) — "
        f"{population['never_started_stall_seconds']:.1f} s "
        f"({population['never_started_stall_seconds_per_hour']:.3f} s/h)",
        f"  evidenced           : {population['evidenced_never_started']:,}",
        f"  unattributable      : {population['unattributable_never_started']:,}",
        "",
        "slot id resolution",
        "-" * 76,
        f"resolved              : {report['slot_id_resolution']['resolved_slot_id']:,}",
        f"countably unattrib.   : "
        f"{report['slot_id_resolution']['countably_unattributable']:,} "
        f"({', '.join(f'{key}={value}' for key, value in report['slot_id_resolution']['by_unavailable_reason'].items()) or 'no reasons emitted'})",
        f"blind (no reason)     : {report['slot_id_resolution']['blind_no_reason_emitted']:,}",
        "",
        "mechanism                                    events   share    stall s   s/h",
        "-" * 76,
    ]
    for name in MECHANISMS:
        row = report["mechanisms"][name]
        lines.append(
            f"{name:44s} {row['events']:6d} {row['share_of_events'] * 100:6.2f}% "
            f"{row['stall_seconds']:9.1f} {row['stall_seconds_per_hour']:7.3f}"
        )
    budget = report["budget_decision"]
    latency = report["queue_latency"]["percentiles"]
    lines += [
        "",
        f"dominant mechanism    : {report['dominant_mechanism']}",
        f"release view withheld : "
        f"{report['view_health_at_release']['availability_withheld']} of "
        f"{report['view_health_at_release']['sample']} "
        f"({report['view_health_at_release']['availability_withheld_share'] * 100:.1f} %)",
        f"queue latency p50/p75 : {latency['p50']} s / {latency['p75']} s "
        f"(within {budget['value_seconds']:.0f} s: "
        f"{report['queue_latency']['within_budget']['share'] * 100:.1f} %)",
        f"budget decision       : {budget['knob']} = "
        f"{budget['value_seconds']:.1f} s (ordering holds: {budget['ordering_holds']})",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
