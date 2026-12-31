"""CSV and Markdown report generation, plus the end-to-end analysis runner.

Outputs (per acceptance criteria):

- ``standard_sessions.csv`` — one row per **standard** session (started
  outside the configured priority window) covering ALL sessions in the
  window.
- ``low_priority_sessions.csv`` — one row per **low** session (started
  inside the cheap priority window; LP-0MVDT94F0003VHUA AC6).
- ``report.md`` — the aggregate Markdown report with highlighted,
  data-backed recommendations.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from itertools import chain
from pathlib import Path

import aggregation
import attribute_residency_residuals as residency_attribution
import bucketing
import capacity_signals
import config_loader
import engine_cross_check
import gpu_busy
import llama_log_parser
import log_parser
import performance_metrics
import recommendations
import residency_baseline
import wasted_compute
from aggregation import AnalysisResult, SessionStats
from llama_log_parser import CHEAP, FAST, TOTAL

CSV_COLUMNS = [
    "session_id",
    "start_time",
    "end_time",
    "duration_seconds",
    "messages",
    "start_context_size",
    "avg_context_size",
    "max_context_size",
    "avg_response_size",
    "max_response_size",
    "initial_provider",
    "initial_model",
    "remote_move_time",
    "fallback_reason",
    "fallback_attribution",
    "bucket",
    "slots",
    "ctx_size",
    "local_requests",
    "remote_requests",
    "local_turns_answered",
    "local_turns_unanswered",
    "local_turn_pct",
    "context_at_fallback",
    "context_at_fallback_source",
    "dispatch_denied",
    "decode_tok_s",
    # Measured-usage coverage per session (LP-0MVMBM6N400541EH AC3): the
    # per-session record of how many terminal lines reported no usage, so a
    # blank context column is explainable rather than looking like a bug.
    "streams_with_usage",
    "streams_without_usage",
]

TS_FMT = "%Y-%m-%d %H:%M:%S"

# --- Contention-prediction measurement (LP-0MVGR2OXT0096OGK) --------------
#
# The item measures whether the payload's ``lease_state`` /
# ``prefill_eta_seconds`` signals predict real local contention:
#
# * M1 — per-hour denial attribution by ``local_admission_guard`` reason plus
#   the guard's measured ``busy_slots`` / ``in_flight_prefills`` / ``free_slot``
#   (the denial line itself carries no ``lease_state``), reduced to an
#   ``idle_leased`` / ``prefill_bound`` / ``saturated`` / ``unknown`` verdict.
# * M2 — the window's local busy fraction beside those denials (already
#   computed by :class:`aggregation.BusyStats`; rendered here for comparison).
# * M3 — predicted-versus-observed prefill duration at p50/p90, comparing the
#   ``prefill_eta_seconds`` published on ``status_request`` polls against the
#   llama-server ``prompt eval time`` samples for dispatches that ran.
#
# The baseline these are compared against (measured before the payload change,
# from this item's description):
CONTENTION_BASELINE = {
    "window": "2026-10-19 07:23 → 2026-10-20 07:23",
    "denials": 2641,
    "hours": 24.0,
    "busy_pct": 29.3,
    "worst_hour": "2026-10-20 04:00–05:00",
    "worst_hour_denials": 187,
    "worst_hour_busy_pct": 2.5,
    "idle_lease_records": 2633,
    "source": "LP-0MVGR2OXT0096OGK description (pre-change baseline)",
}

# M3 matched per-dispatch tolerance: the guard's priced ETA for a dispatch is
# called a match when the median relative error against that same dispatch's
# observed first-byte time is within this percentage (two-sided). It applies
# ONLY to matched pairs (LP-0MVSD5RJW008F1IB AC1/AC3); the cross-population
# "bound vs served remainder" comparison is a one-sided bound test below.
PREFILL_ETA_MATCH_TOLERANCE_PCT = 25.0

# M3 bound test (LP-0MVSD5RJW008F1IB AC3): below this many observed dispatches
# the window cannot decide whether the published cache-cold bound held, so the
# verdict is ``inconclusive`` rather than a verdict on noise.
PREFILL_ETA_BOUND_MIN_SAMPLES = 30

# M1 verdict threshold: the share of attributed denials whose decision block
# measured zero local work (``idle_leased``) above which the lease/busy signal
# is judged NOT to reflect reality.
IDLE_LEASED_SHARE_THRESHOLD_PCT = 50.0


@dataclass
class AnalysisRun:
    summary: AnalysisResult
    files: list[Path] = field(default_factory=list)
    archived_to: Path | None = None
    # Fast/cheap mode schedule map (per-mode profiles + mode timeline from the
    # logs); None when not built (e.g. no config discovered).
    mode_map: object | None = None
    # Configured ``slots_stale`` rate target this run was generated with
    # (LP-0MVU8O4EL005IYP9): carried so the ``--json`` output is built with the
    # same target the rendered section used.
    stale_rate_target: float = capacity_signals.DEFAULT_STALE_RATE_TARGET
    # Scorecard settings this run used (LP-0MW1BUAQD001WL8X): carried so the
    # ``--json`` block is derived from the same defaults and live state file
    # the rendered summary table used.
    metrics_config: str | Path | None = None
    metrics_state: str | Path | None = None
    # Wasted-GPU-compute analysis for this window (LP-0MW2SQNHJ0044PV6),
    # carried so ``--json`` emits the same block the rendered report shows.
    wasted_compute: wasted_compute.WastedCompute | None = None


def _fmt_ts(ts: datetime | None) -> str:
    return ts.strftime(TS_FMT) if ts else ""


def _session_row(s: SessionStats) -> dict:
    return {
        "session_id": s.session_id,
        "start_time": _fmt_ts(s.start),
        "end_time": _fmt_ts(s.end),
        "duration_seconds": f"{s.duration_seconds:.1f}",
        "messages": str(s.messages),
        "start_context_size": str(s.start_context_size) if s.start_context_size is not None else "",
        "avg_context_size": f"{s.avg_context_size:.1f}" if s.avg_context_size is not None else "",
        "max_context_size": str(s.max_context_size) if s.max_context_size is not None else "",
        "avg_response_size": f"{s.avg_response_size:.1f}" if s.avg_response_size is not None else "",
        "max_response_size": str(s.max_response_size) if s.max_response_size is not None else "",
        "initial_provider": s.initial_provider or "",
        "initial_model": s.initial_model or "",
        "remote_move_time": _fmt_ts(s.remote_move_time),
        "fallback_reason": s.fallback_reason or "",
        "fallback_attribution": s.fallback_attribution or "",
        "bucket": s.bucket or "",
        "slots": str(s.slots) if s.slots else "",
        "ctx_size": str(s.ctx_size) if s.ctx_size else "",
        "local_requests": str(s.local_requests),
        "remote_requests": str(s.remote_requests),
        # Local-turn coverage (LP-0MVM93DE6009JGBU AC5): the per-session data
        # behind the report's "Local model usage by session" section, so the
        # numbers are auditable from an artifact instead of the Markdown only.
        "local_turns_answered": str(s.local_turns_answered),
        "local_turns_unanswered": str(s.local_turns_unanswered),
        "local_turn_pct": (
            f"{s.local_turn_pct:.1f}" if s.local_turn_pct is not None else ""
        ),
        "context_at_fallback": (
            str(s.context_at_fallback)
            if s.context_at_fallback is not None
            else ""
        ),
        "context_at_fallback_source": s.context_at_fallback_source or "",
        "dispatch_denied": str(s.dispatch_denied),
        "decode_tok_s": f"{s.decode_tok_s:.1f}" if s.decode_tok_s is not None else "",
        "streams_with_usage": str(getattr(s, "streams_with_usage", 0)),
        "streams_without_usage": str(getattr(s, "streams_without_usage", 0)),
    }


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames or CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_csvs(summary: AnalysisResult, out_dir: Path) -> tuple[Path, Path]:
    """Write the standard and low-priority session CSVs; returns their paths."""
    standard_rows, low_rows = [], []
    for s in sorted(summary.sessions.values(), key=lambda x: x.start):
        row = _session_row(s)
        (standard_rows if s.bucket != "cheap" else low_rows).append(row)
    standard_path = out_dir / "standard_sessions.csv"
    low_path = out_dir / "low_priority_sessions.csv"
    _write_csv(standard_path, standard_rows)
    _write_csv(low_path, low_rows)
    return standard_path, low_path


# Output artifacts that get archived (moved into a dated subdirectory)
# before a fresh run overwrites them. Anything else in the output dir
# (e.g. cron.log) is left untouched.
ARCHIVE_ARTIFACTS = [
    "report.md",
    "standard_sessions.csv",
    "low_priority_sessions.csv",
    "errors.csv",
    "errors.json",
]


def _archive_existing_outputs(output_dir: Path, now: datetime | None = None) -> Path | None:
    """Move existing report artifacts into a dated archive subdirectory.

    Artifacts are named by the run date (``YYYY-MM-DD``); when that directory
    already exists (a same-day repeat, or a manual archive), a ``_2``, ``_3``
    ... suffix is appended so archives are never overwritten. Returns the
    archive directory path, or ``None`` when the output directory contained no
    artifacts to archive (a pristine dir is left untouched). Only the skill's
    own artifacts (``ARCHIVE_ARTIFACTS``) are moved.
    """
    existing = [output_dir / name for name in ARCHIVE_ARTIFACTS if (output_dir / name).exists()]
    if not existing:
        return None
    if now is None:
        now = datetime.now()
    stamp = now.strftime("%Y-%m-%d")
    archive_dir = output_dir / stamp
    n = 2
    while archive_dir.exists():
        archive_dir = output_dir / f"{stamp}_{n}"
        n += 1
    archive_dir.mkdir(parents=True, exist_ok=True)
    for path in existing:
        path.replace(archive_dir / path.name)
    return archive_dir


ERROR_CSV_COLUMNS = [
    "error_type",
    "root_cause",
    "timestamp",
    "provider",
    "model",
    "session",
    "entry",
    "error_detail",
    "status",
    "attempt",
    "signal",
    "source_file",
    "evidence",
]


ERROR_TYPE_LABELS = {
    "stream_finish_error": "Stream finished: reason=error",
    "stream_error": "Stream error",
    "slot_save_error": "slot_save failed",
    "backend_retry": "backend_retry",
    "upstream_http_error": "upstream HTTP error",
    # Typed deterministic-400 errors (LP-0MW959HRZ00231FN, parent AC5): labelled
    # for what they are — a client resending a rejected history — so the row is
    # never read as a provider outage.
    "deterministic_client_error": "deterministic client error (identical history)",
    "session_wedged": "session wedged (terminal)",
}


def _error_row(e: log_parser.LogEvent) -> dict:
    # Enriched stream-error payload (LP-0MT6322OT00900OX): fold the
    # error_type / message / suggested_action into the detail cell so the
    # CSV/JSON artifacts surface the informative-error coverage.
    detail = e.error or ""
    if e.kind == "stream_finish_error" and e.error_type:
        detail = e.error_type
        if e.error_message:
            detail += f": {e.error_message}"
        if e.suggested_action:
            detail += f" ({e.suggested_action})"
    return {
        "error_type": e.kind,
        "root_cause": e.root_cause or "",
        "timestamp": _fmt_ts(e.ts),
        "provider": e.provider or "",
        "model": e.model or "",
        "session": e.session or "",
        "entry": e.entry or "",
        "error_detail": detail,
        "status": str(e.status) if e.status is not None else "",
        "attempt": e.attempt or "",
        "signal": e.signal or "",
        "source_file": e.src_file or "",
        "evidence": (e.raw or "").strip(),
    }


# JSON key used when a provider or model is not derivable from the log line.
UNKNOWN_LABEL = "(unknown)"

# Bucket label for an unmeasured residency decision whose line predates the
# additive ``measurement=`` field (LP-0MVT2QHMU0008F2V): old logs are not
# reclassified, and "no provenance recorded" is distinct from a reason the
# proxy actually emitted.
UNRECORDED_MEASUREMENT_LABEL = "unrecorded"

#: The ``measurement=`` value of a decision that had no slot to measure. The
#: per-cause breakdown (LP-0MXHNB0N2002WBOT) only reads these decisions.
NO_SLOT_MEASUREMENT_LABEL = "unavailable:no_slot"


def _no_slot_cause_breakdown(
    summary: AnalysisResult,
) -> tuple[int, Counter, int]:
    """Return ``(no_slot_total, cause_counts, unrecorded)`` for residency.

    The single source of truth behind both the rendered by-cause table and the
    LP-0MXHML0OJ0045WL6 AC1 evidence: the additive keys below are the
    usage-report surface for the per-cause classification (same names as
    ``scripts/residency_effectiveness_verdict.py``).
    machine-readable ``no_slot_causes`` / ``no_slot_cause_shares`` /
    ``slot_pool_exhaustion_share`` keys (LP-0MXHNB0N2002WBOT AC1/AC3). Every
    decision carrying ``measurement=unavailable:no_slot`` is counted; the
    cause is the parsed ``no_slot_cause=`` value verbatim. A no-slot decision
    whose line predates the field (or came from a producer that omitted it) is
    *not* attributed — it is reported separately rather than folded into
    ``first_dispatch``, so an old log is never reclassified. Never fabricates a
    cause.
    """
    events = [
        ev
        for ev in (getattr(summary, "residency_events", []) or [])
        if getattr(ev, "measurement", None) == NO_SLOT_MEASUREMENT_LABEL
    ]
    counts = Counter(
        ev.no_slot_cause
        for ev in events
        if getattr(ev, "no_slot_cause", None)
    )
    unrecorded = sum(
        1 for ev in events if not getattr(ev, "no_slot_cause", None)
    )
    return len(events), counts, unrecorded


def _unmeasured_residency_events(summary: AnalysisResult):
    """Yield ``(event, reason)`` for every unmeasured residency decision.

    The single selection used by both ``_residency_measurement_breakdown`` and
    the residual-attribution tables (LP-0MXBECOW0007Q1PJ), so the counts can
    never drift between the per-reason table and the per-class attribution.
    """
    for ev in (getattr(summary, "residency_events", []) or []):
        if ev.reuse_ratio is None:
            yield ev, ev.measurement or UNRECORDED_MEASUREMENT_LABEL


def _slot_pin_breakdown(
    summary: AnalysisResult,
) -> tuple[int | None, int | None, int | None]:
    """Return ``(pinned, unpinned, unrecorded)`` over **measured** decisions.

    The single source of truth behind both the rendered pinned/unpinned split
    and the machine-readable ``slot_pinned_measured_decisions`` /
    ``slot_unpinned_measured_decisions`` /
    ``slot_pin_unrecorded_measured_decisions`` keys
    (LP-0MXHNC12Y0028IQ7). The population is the measured-reuse decisions — a
    decision with no numeric prefix has no reuse evidence to attribute a pin
    to, so counting it here would dilute the share the re-measurement reads.

    ``id_slot_pinned=`` is tri-state (LP-0MXHNBJYD008YTRO AC4): ``True`` when
    the dispatch addressed the session's owned candidate slot, ``False`` when
    it fell back to the unpinned dispatch. A line predating the field is
    *unrecorded*, never folded into ``unpinned`` — a pre-deploy window must not
    be described as "every measurement read an unowned slot".

    All three values are ``None`` when the window has no measured decision at
    all: a window with nothing to measure is not a zero verdict.
    """
    measured = [
        ev
        for ev in (getattr(summary, "residency_events", []) or [])
        if getattr(ev, "reuse_ratio", None) is not None
    ]
    if not measured:
        return None, None, None
    pinned = sum(1 for ev in measured if getattr(ev, "id_slot_pinned", None) is True)
    unpinned = sum(
        1 for ev in measured if getattr(ev, "id_slot_pinned", None) is False
    )
    unrecorded = len(measured) - pinned - unpinned
    return pinned, unpinned, unrecorded


def _residency_measurement_breakdown(
    summary: AnalysisResult,
) -> tuple[int, Counter]:
    """Return ``(measured_count, unmeasured_reason_counts)`` for residency.

    The single source of truth behind both the rendered breakdown
    (``_append_residency_section``) and the machine-readable keys in
    ``summary_to_json`` (LP-0MVT2QHMU0008F2V); the two can never disagree.

    A decision is *measured* when it carries a numeric ``reuse_ratio``. An
    unmeasured decision is bucketed by its parsed ``measurement=`` value
    verbatim (``unavailable:no_slot``, ...), or ``unrecorded`` when the line
    predates the field — never fabricated into a measurement.
    """
    events = list(getattr(summary, "residency_events", []) or [])
    measured_count = sum(1 for ev in events if ev.reuse_ratio is not None)
    reasons = Counter(
        reason for _ev, reason in _unmeasured_residency_events(summary)
    )
    return measured_count, reasons


def error_provider_model_json(summary: AnalysisResult) -> dict:
    """Nested error breakdown ``{error_type: {provider: {model: count}}}``.

    Rows are ordered by count (descending) so the JSON is deterministic for
    consumers. A provider/model that is not derivable from the log line is
    keyed as ``(unknown)`` so the breakdown is self-describing.
    """
    out: dict[str, dict[str, dict[str, int]]] = {}
    for (kind, provider, model), count in summary.error_provider_model_counts.most_common():
        p = provider or UNKNOWN_LABEL
        m = model or UNKNOWN_LABEL
        out.setdefault(kind, {}).setdefault(p, {})[m] = count
    return out


def root_cause_json(summary: AnalysisResult) -> dict:
    """Root-cause breakdown ``{error_type: {root_cause: count}}`` for stream
    errors (LP-0MUQO82LJ008F1FS).

    Only stream errors carry a root cause; kinds with no classified event are
    omitted. Counts are data-driven (no hardcoded totals) and the inner keys
    are sorted so the JSON is deterministic.
    """
    counts = summary.root_cause_counts
    return {
        kind: {rc: n for rc, n in sorted(inner.items())}
        for kind, inner in sorted(counts.items())
    }


def write_error_artifacts(summary: AnalysisResult, out_dir: Path) -> tuple[Path, Path]:
    """Write ``errors.csv`` (one row per error event) and ``errors.json``
    (aggregated counts by error type); returns their paths."""
    events = sorted(summary.error_events, key=lambda e: e.ts)
    csv_path = out_dir / "errors.csv"
    if events:
        _write_csv(csv_path, [_error_row(e) for e in events], fieldnames=ERROR_CSV_COLUMNS)
    else:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=ERROR_CSV_COLUMNS)
            writer.writeheader()

    json_path = out_dir / "errors.json"
    by_type = dict(summary.error_counts.most_common())
    by_status = {
        str(status): count
        for status, count in sorted(summary.upstream_error_by_status.items())
    }
    by_status_provider = {
        str(status): {
            provider: count
            for provider, count in sorted(providers.items(), key=lambda kv: -kv[1])
        }
        for status, providers in sorted(summary.upstream_error_by_status_provider.items())
    }
    payload = {
        "total": len(events),
        "by_type": by_type,
        "by_provider_model": error_provider_model_json(summary),
        "by_root_cause": root_cause_json(summary),
        "upstream_by_status": by_status,
        "upstream_by_status_provider": by_status_provider,
        "window_start": _fmt_ts(summary.window_start),
        "window_end": _fmt_ts(summary.window_end),
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return csv_path, json_path


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def _fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Local-turn coverage (LP-0MVM93DE6009JGBU)
# ---------------------------------------------------------------------------
#
# "Which sessions actually used the local model, how many turns did it answer,
# what share of the session's turns were local, and why did each session move
# to remote?" Everything below is derived from data the pipeline already
# collects (per-session turns and fallback attribution), so the section needs no
# new data source:
#
# - a session is *covered* when it has at least one local turn (whether or not
#   that turn was answered — an unanswered turn is flagged, never dropped);
# - ``% local turns`` = local / (local + remote) × 100, 100 % for a session
#   that never used remote;
# - the summary table's percentile rows use linear interpolation (the shared
#   ``_percentile`` convention) over the covered sessions; the total row sums
#   the turn columns and recomputes the share from those sums, and shows the
#   mean of the sessions that have token data for the context column;
# - the reason distribution is its own counts-and-percent table because a
#   reason is categorical and has no meaningful percentile;
# - ``context size at fallback`` is the session's own evidence (see
#   ``aggregation.CONTEXT_AT_FALLBACK_*``), rendered ``n/a`` — with a named
#   limitation — when the logs carry no tokens at all.
LOCAL_TURN_PERCENTILES = ((10, "P10"), (50, "P50"), (90, "P90"))


@dataclass(frozen=True)
class LocalTurnRow:
    """One local-using session's coverage row (report + JSON)."""

    session_id: str
    local_turns: int
    answered_turns: int
    unanswered_turns: int
    remote_turns: int
    local_turn_pct: float
    reason: str
    context_at_fallback: int | None
    context_source: str | None
    # Terminal streams in this session that reported no usage
    # (LP-0MVMBM6N400541EH AC3): the concrete reason a session's
    # ``context size at fallback`` can read ``n/a`` — those lines carry
    # ``tokens=missing``, so they contribute no prompt tokens to any figure.
    streams_without_usage: int = 0
    # New (uncached) prompt tokens on this session's final turn, with its
    # provenance (LP-0MVZ6EAZR001DX5E). ``None`` means the final turn carried
    # no token evidence — the banded table excludes the session from that
    # column's mean and tallies it as ``n/a`` rather than counting a 0.
    final_turn_new_tokens: int | None = None
    final_turn_new_tokens_source: str | None = None


NO_LOCAL_TURNS_TEXT = "No session in the window used the local model."


def _fallback_reason_label(session: SessionStats) -> str:
    """Reason label for the per-session coverage tables.

    The session's own attributed ``fallback_reason`` when it has one; otherwise
    its attribution state, so a session that never left local reads
    ``no_remote_fallback`` and one with no own evidence reads ``unattributed``
    (LP-0MVMBMSWR0036RES — a reason is never inherited from a neighbour).
    """
    if session.fallback_reason:
        return session.fallback_reason
    if session.fallback_attribution:
        return session.fallback_attribution
    if session.remote_requests == 0:
        return aggregation.FALLBACK_ATTRIBUTION_NO_REMOTE
    return aggregation.FALLBACK_ATTRIBUTION_UNATTRIBUTED


def local_turn_rows(
    sessions: dict[str, SessionStats] | list[SessionStats],
) -> list[LocalTurnRow]:
    """Coverage rows for the sessions with at least one local turn.

    Sorted by ``# turns local`` **descending** (more local turns is the goal,
    so the best sessions read first), then by session id so equal counts keep a
    deterministic order.
    """
    candidates = sessions.values() if isinstance(sessions, dict) else sessions
    rows = [
        LocalTurnRow(
            session_id=s.session_id,
            local_turns=s.local_requests,
            answered_turns=s.local_turns_answered,
            unanswered_turns=s.local_turns_unanswered,
            remote_turns=s.remote_requests,
            local_turn_pct=s.local_turn_pct
            if s.local_turn_pct is not None
            else 0.0,
            reason=_fallback_reason_label(s),
            context_at_fallback=s.context_at_fallback,
            context_source=s.context_at_fallback_source,
            streams_without_usage=getattr(s, "streams_without_usage", 0),
            final_turn_new_tokens=getattr(s, "final_turn_new_tokens", None),
            final_turn_new_tokens_source=getattr(
                s, "final_turn_new_tokens_source", None
            ),
        )
        for s in candidates
        if s.local_requests > 0
    ]
    rows.sort(key=lambda r: (-r.local_turns, r.session_id))
    return rows


def local_turn_coverage(summary: AnalysisResult) -> dict:
    """Machine-readable local-turn coverage (shared by the report and JSON).

    Returns the covered rows, the percentile/total table rows and the
    fallback-reason counts-and-percent rows, so the Markdown section and the
    ``--json`` summary can never disagree.
    """
    rows = local_turn_rows(summary.sessions)
    with_local = len(rows)
    local_values = [float(r.local_turns) for r in rows]
    remote_values = [float(r.remote_turns) for r in rows]
    pct_values = [r.local_turn_pct for r in rows]
    context_values = [
        float(r.context_at_fallback)
        for r in rows
        if r.context_at_fallback is not None
    ]

    percentiles: list[dict] = []
    for percentile, label in LOCAL_TURN_PERCENTILES:
        context = _percentile(context_values, percentile)
        percentiles.append(
            {
                "label": label,
                "local_turns": _round1(_percentile(local_values, percentile)),
                "remote_turns": _round1(_percentile(remote_values, percentile)),
                "local_turn_pct": _round1(_percentile(pct_values, percentile)),
                "context_at_fallback": (
                    int(round(context)) if context is not None else None
                ),
            }
        )

    total_local = sum(r.local_turns for r in rows)
    total_remote = sum(r.remote_turns for r in rows)
    total_turns = total_local + total_remote
    total = {
        "local_turns": total_local,
        "remote_turns": total_remote,
        "local_turn_pct": round(total_local / total_turns * 100.0, 1)
        if total_turns
        else None,
        "context_at_fallback": (
            int(round(sum(context_values) / len(context_values)))
            if context_values
            else None
        ),
        "answered_turns": sum(r.answered_turns for r in rows),
        "unanswered_turns": sum(r.unanswered_turns for r in rows),
        "context_samples": len(context_values),
    }

    reason_counts = Counter(r.reason for r in rows)
    reasons = [
        {
            "reason": reason,
            "sessions": count,
            "pct_of_sessions_with_local": round(count / with_local * 100.0, 1)
            if with_local
            else 0.0,
        }
        for reason, count in sorted(
            reason_counts.items(), key=lambda kv: (-kv[1], kv[0])
        )
    ]

    # Interpretation notes (deterministic, data-gated). These are counted over
    # ALL sessions in the window, not just the covered rows: the decision-first
    # finding is precisely about the sessions that reached remote *without* a
    # local turn, so they can never appear in the per-session table.
    all_sessions = list(summary.sessions.values())
    reached_remote = [s for s in all_sessions if s.remote_requests > 0]
    declined_before_local = [s for s in reached_remote if s.local_requests == 0]
    context_fallbacks = [
        s
        for s in all_sessions
        if _fallback_reason_label(s) in aggregation.CONTEXT_FALLBACK_REASONS
    ]
    context_before_local = [s for s in context_fallbacks if s.local_requests == 0]
    budget_exhausted = [
        s for s in all_sessions if log_parser.is_provider_budget_reason(_fallback_reason_label(s))
    ]

    return {
        "sessions_in_window": len(summary.sessions),
        "sessions_with_local": with_local,
        # Sessions whose terminal streams reported no usage
        # (LP-0MVMBM6N400541EH): the concrete cause of a context-at-fallback
        # figure that has to render ``n/a``.
        "sessions_without_usage": sum(
            1 for r in rows if r.streams_without_usage
        ),
        "percentiles": percentiles,
        "total": total,
        "reasons": reasons,
        "sessions": [
            {
                "session_id": r.session_id,
                "local_turns": r.local_turns,
                "answered_turns": r.answered_turns,
                "unanswered_turns": r.unanswered_turns,
                "remote_turns": r.remote_turns,
                "local_turn_pct": r.local_turn_pct,
                "reason": r.reason,
                "context_at_fallback": r.context_at_fallback,
                "context_at_fallback_source": r.context_source,
                # Per-session no-usage count (LP-0MVMBM6N400541EH AC3): names
                # why a session's context-at-fallback figure is ``n/a``.
                "streams_without_usage": r.streams_without_usage,
            }
            for r in rows
        ],
        "notes": {
            "sessions_reaching_remote": len(reached_remote),
            "declined_before_local_turn": len(declined_before_local),
            "context_fallback_sessions": len(context_fallbacks),
            "context_fallback_before_local_turn": len(context_before_local),
            "provider_budget_exhausted_sessions": len(budget_exhausted),
        },
    }


def _round1(value: float | None) -> float | None:
    return round(value, 1) if value is not None else None


# ---------------------------------------------------------------------------
# Context size at fallback by percentile band (LP-0MVZ6EAZR001DX5E)
# ---------------------------------------------------------------------------
#
# "Does the dominant reason for falling back change as context grows, and does
# the uncached work per turn grow with it?" One derived, banded view rendered
# immediately after ``## Local model usage by session`` so the answer is in the
# nightly report instead of inferred by sorting the per-session table:
#
# - the cohort is that section's cohort (a session with >=1 local turn) further
#   restricted to sessions with token evidence at their fallback, so the two
#   sections cannot disagree about a session's context-at-fallback figure or
#   its fallback reason — both call ``local_turn_rows`` /
#   ``_fallback_reason_label``;
# - the bands are DISJOINT deciles (`P0–P10` … `P90–P100`) cut at the same
#   linear-interpolation percentile convention (``_percentile``) the sibling
#   section's P10/P50/P90 rows use. Disjoint bands (not cumulative "<= Pk"
#   cohorts) are what make a per-band reason share readable as a share of that
#   band. A value exactly on a cut belongs to the HIGHER band, the cohort
#   minimum to ``P0–P10`` and the maximum to ``P90–P100``;
# - ``avg final-turn new tokens`` is the arithmetic mean over the band's
#   sessions that carry the figure (``SessionStats.final_turn_new_tokens``,
#   derived once in aggregation). A session without it is excluded from that
#   column and tallied as ``n/a`` — never imputed as 0;
# - an empty band renders ``-`` (no fabricated mean) and an empty cohort omits
#   the whole section (the 05:00 cron must exit 0 on an empty window), while
#   ``--json`` keeps the key with an empty band list and zero cohort counts.
CONTEXT_AT_FALLBACK_SECTION_TITLE = "Context size at fallback by percentile band"
CONTEXT_AT_FALLBACK_JSON_KEY = "context_at_fallback_by_percentile"

#: Decile cut points between the bands: ``P0–P10`` … ``P90–P100``.
CONTEXT_BAND_DECILES = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
#: How many fallback reasons each band shows (plus the ``other`` remainder).
CONTEXT_BAND_TOP_REASONS = 2


def _band_label(lower: int, upper: int) -> str:
    """``P0–P10`` … ``P90–P100`` (an en dash, as the section heading names them)."""
    return f"P{lower}\u2013P{upper}"


def _band_index(value: float, cuts: list[float], minimum: float) -> int:
    """Decile band index of *value*, given the nine interior cut points.

    A value exactly on a cut belongs to the **higher** band: the index is the
    number of cuts at or below it, so the cohort maximum lands in
    ``P90–P100`` (every cut is below it). The cohort minimum is the one
    exception — it always anchors ``P0–P10`` — because a cohort clustered at
    its own minimum would otherwise have every decile cut equal that minimum
    and push the whole cluster into the top band, where "the smallest contexts"
    would read as "the largest".
    """
    if value <= minimum:
        return 0
    return sum(1 for cut in cuts if cut <= value)


def context_at_fallback_by_percentile(summary: AnalysisResult) -> dict:
    """Machine-readable banded context-at-fallback view (report + ``--json``).

    Returns the cohort counts, the ten band rows (session count, mean context
    at fallback, mean final-turn new tokens with its ``n/a`` tally) and the
    per-band top-two fallback-reason shares with an ``other`` remainder, so the
    Markdown section and the ``--json`` key can never disagree.

    The reason shares of a populated band are rounded to one decimal and the
    ``other`` remainder absorbs the rounding, so the shares always sum to
    exactly 100 % — a row is never reported as 99.9 %.
    """
    rows = local_turn_rows(summary.sessions)
    with_local = len(rows)
    sampled = [r for r in rows if r.context_at_fallback is not None]
    values = sorted(float(r.context_at_fallback) for r in sampled)
    cuts = [
        _percentile(values, decile)
        for decile in CONTEXT_BAND_DECILES[1:-1]
    ]
    bounds = {
        decile: _percentile(values, decile) for decile in CONTEXT_BAND_DECILES
    }

    def _bound(decile: int) -> int | None:
        value = bounds[decile]
        return int(round(value)) if value is not None else None

    members: dict[int, list[LocalTurnRow]] = {
        index: [] for index in range(len(CONTEXT_BAND_DECILES) - 1)
    }
    minimum = values[0] if values else 0.0
    for row in sampled:
        members[
            _band_index(float(row.context_at_fallback), cuts, minimum)
        ].append(row)

    bands: list[dict] = []
    for index, (lower, upper) in enumerate(
        zip(CONTEXT_BAND_DECILES, CONTEXT_BAND_DECILES[1:])
    ):
        band_rows = members[index]
        contexts = [r.context_at_fallback for r in band_rows]
        new_tokens = [
            r.final_turn_new_tokens
            for r in band_rows
            if r.final_turn_new_tokens is not None
        ]
        reason_counts = Counter(r.reason for r in band_rows)
        # Higher count first, then alphabetical: the row order is deterministic
        # whatever order the sessions were parsed in.
        ordered = sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top = ordered[:CONTEXT_BAND_TOP_REASONS]
        other = len(band_rows) - sum(count for _, count in top)
        band_size = len(band_rows)
        top_shares = [
            (reason, count, round(count / band_size * 100.0, 1))
            for reason, count in top
        ]
        # Shares are rounded to one decimal, so the ``other`` remainder is the
        # rounded remainder of 100 % rather than an independently rounded
        # share of its own: a three-way band would otherwise render
        # 33.3 + 33.3 + 33.3 = 99.9 % and read as an accounting error. Every
        # populated band row therefore sums to exactly 100 % on both surfaces
        # (Markdown and ``--json``).
        other_share = (
            0.0
            if not other
            else max(
                0.0, round(100.0 - sum(share for _, _, share in top_shares), 1)
            )
        )
        bands.append(
            {
                "label": _band_label(lower, upper),
                "lower_decile": lower,
                "upper_decile": upper,
                "lower_bound": _bound(lower),
                "upper_bound": _bound(upper),
                "sessions": band_size,
                "avg_context_at_fallback": (
                    int(round(sum(contexts) / len(contexts)))
                    if contexts
                    else None
                ),
                "avg_final_turn_new_tokens": (
                    int(round(sum(new_tokens) / len(new_tokens)))
                    if new_tokens
                    else None
                ),
                "final_turn_new_tokens_samples": len(new_tokens),
                "final_turn_new_tokens_missing": band_size - len(new_tokens),
                "reasons": [
                    {
                        "reason": reason,
                        "sessions": count,
                        "pct_of_band_sessions": share,
                    }
                    for reason, count, share in top_shares
                ],
                "other": {
                    "sessions": other,
                    "pct_of_band_sessions": other_share,
                },
            }
        )

    return {
        "sessions_in_window": len(summary.sessions),
        "sessions_with_local": with_local,
        # Sessions within the banded figures (context-at-fallback evidence)…
        "sessions_included": len(sampled),
        # …and those excluded from them for missing token evidence. Never 0 as
        # a stand-in for "unknown".
        "sessions_excluded_no_context": with_local - len(sampled),
        "sessions_without_final_turn_tokens": sum(
            1 for r in sampled if r.final_turn_new_tokens is None
        ),
        # Empty cohort (no local turns at all) => no bands, so the key reports
        # the empty window instead of ten fabricated rows.
        "bands": bands if with_local else [],
    }


def _fmt_count(value: float | None) -> str:
    """Render a percentile figure: integers without a decimal, else one place."""
    if value is None:
        return "-"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


def _fmt_fallback_tokens(value: int | None) -> str:
    """Render a context-at-fallback figure, or an explicit ``n/a``."""
    return "n/a" if value is None else f"{value:,}"


def _append_local_turn_coverage_section(
    ap, summary: AnalysisResult
) -> None:
    """Append the ``## Local model usage by session`` section.

    Three deterministic tables (summary percentiles, fallback-reason counts,
    per-session sampling) plus data-gated interpretation notes. Renders a named
    no-local-traffic line instead of an empty section when no session used the
    local model (LP-0MVM93DE6009JGBU AC1–AC4).
    """
    coverage = local_turn_coverage(summary)
    ap("")
    ap("## Local model usage by session")
    ap("")
    if not coverage["sessions_with_local"]:
        ap(NO_LOCAL_TURNS_TEXT)
        return

    total = coverage["total"]
    total_turns = total["local_turns"] + total["remote_turns"]
    ap(
        "Sessions with at least one local turn (a local `Stream started` paired "
        "with a local `Stream finished`): "
        f"**{coverage['sessions_with_local']} of "
        f"{coverage['sessions_in_window']}** sessions "
        f"({_pct(coverage['sessions_with_local'], coverage['sessions_in_window']):.1f}%), "
        f"**{total['local_turns']}** local turns "
        f"({total['answered_turns']} answered, {total['unanswered_turns']} unanswered) "
        f"and {total['remote_turns']} remote turns "
        f"({_pct(total['local_turns'], total_turns):.1f}% local overall)."
    )
    ap("")
    ap("| Percentile | # turns local | # turns remote | % local turns | Context size at fallback |")
    ap("|---|---|---|---|---|")
    for row in coverage["percentiles"]:
        ap(
            f"| {row['label']} | {_fmt_count(row['local_turns'])} | "
            f"{_fmt_count(row['remote_turns'])} | "
            f"{_fmt_count(row['local_turn_pct'])}% | "
            f"{_fmt_fallback_tokens(row['context_at_fallback'])} |"
        )
    total_row = (
        f"| Total | {total['local_turns']} | {total['remote_turns']} | "
        f"{_fmt_count(total['local_turn_pct'])}% | "
        f"{_fmt_fallback_tokens(total['context_at_fallback'])} |"
    )
    ap(total_row)
    ap("")
    ap(
        "P10/P50/P90 are percentiles (linear interpolation) over the sessions "
        "with ≥1 local turn. The total row sums the turn columns, recomputes "
        "`% local turns` from those sums, and shows the mean context at "
        "fallback of the sessions with token data. Context size at fallback "
        "covers the "
        f"{total['context_samples']} of {coverage['sessions_with_local']} sessions "
        "with token evidence at their fallback; sessions with none are "
        "excluded from that column's percentiles rather than counted as 0."
    )

    ap("")
    ap("### Fallback reason distribution")
    ap("")
    ap("| Reason | Sessions | % of sessions-with-local |")
    ap("|---|---|---|")
    for row in coverage["reasons"]:
        ap(
            f"| {row['reason']} | {row['sessions']} | "
            f"{row['pct_of_sessions_with_local']:.1f}% |"
        )
    ap("")
    ap(
        "`no_remote_fallback` marks a session that never used a remote provider; "
        "`unattributed` means it reached remote with no own evidence "
        "(LP-0MVMBMSWR0036RES — a session never inherits a neighbour's reason)."
    )

    ap("")
    ap("### Per-session coverage")
    ap("")
    ap(
        "| Session ID | # turns local | # turns remote | % local turns | "
        "Reason for remote fallback | Context size at fallback | "
        "Streams without usage |"
    )
    ap("|---|---|---|---|---|---|---|")
    for row in coverage["sessions"]:
        local_cell = str(row["local_turns"])
        if row["unanswered_turns"]:
            local_cell += f" ({row['unanswered_turns']} unanswered)"
        ap(
            f"| {row['session_id']} | {local_cell} | {row['remote_turns']} | "
            f"{row['local_turn_pct']:.1f}% | {row['reason']} | "
            f"{_fmt_fallback_tokens(row['context_at_fallback'])} | "
            f"{row.get('streams_without_usage', 0)} |"
        )
    ap("")
    ap(
        "Sorted by `# turns local` descending (more local turns is the goal), "
        "then by session id. `% local turns` = local / (local + remote) × 100 "
        "for that session; an unanswered local turn is counted and flagged in "
        "the local column rather than dropped. `Streams without usage` counts "
        "the session's terminal lines that reported no usage — they carry "
        "`tokens=missing` (LP-0MVMBM6N400541EH) — which is why its context "
        "figures can be `n/a`."
    )

    notes = coverage["notes"]
    if notes["sessions_reaching_remote"]:
        ap("")
        ap("Interpretation:")
        ap(
            "- Decision-first routing: "
            f"{notes['declined_before_local_turn']} of "
            f"{notes['sessions_reaching_remote']} sessions that reached remote "
            f"never served a local turn "
            f"({_pct(notes['declined_before_local_turn'], notes['sessions_reaching_remote']):.1f}%) "
            "— local is declined pre-emptively, not after a failed attempt."
        )
        if notes["context_fallback_sessions"]:
            ap(
                "- Context-size fallbacks "
                "(`context_too_large` / `large_context_bypass` / "
                "`provider_context_exceeded`): "
                f"{notes['context_fallback_before_local_turn']} of "
                f"{notes['context_fallback_sessions']} were declined before the "
                "session's first local turn. These are `estimated_tokens` "
                "threshold decisions, so they fire only once a prompt grows past "
                "the configured cold/warm thresholds — never on a session's first "
                "message."
            )
        if notes["provider_budget_exhausted_sessions"]:
            ap(
                "- `provider_budget_exhausted` is the proxy's own per-provider "
                "RPM budget pacing (`provider_budget.py`: the configured "
                "`rate_limit_rpm` window for that provider is exhausted, so the "
                "request passes to the next provider immediately) — not an "
                "upstream HTTP 429; those surface as "
                "`upstream_http_error status=429` events instead."
            )

    missing = coverage["sessions_with_local"] - coverage["total"]["context_samples"]
    if missing:
        # LP-0MVMBM6N400541EH AC4: when the affected sessions actually logged
        # usage-less streams, name the marker as the cause. A session can also
        # have no context figure simply because it never fell back (no
        # ``routing_skip_local`` and no remote stream), so the marker is only
        # named when the evidence shows it.
        marker_note = ""
        if coverage["sessions_without_usage"]:
            marker_note = (
                " Terminal streams that reported no usage carry the explicit "
                "`tokens=missing` marker (LP-0MVMBM6N400541EH) and are counted "
                "in the `Streams without usage` column, so their `n/a` is "
                "explained by the logs rather than being an unexplained gap."
            )
        ap("")
        ap(
            f"**Limitation:** {missing} of {coverage['sessions_with_local']} "
            "session(s) have no token evidence at their fallback — their "
            "`routing_skip_local` line carried no `estimated_tokens=`, no remote "
            "stream reported usage and the session itself logged no prompt "
            "tokens." + marker_note + " They render `n/a`; the report never "
            "fabricates an estimate."
        )


def _context_band_cell(band: dict) -> str:
    """Band label plus its two context bounds, e.g. ``P10–P20 (3,347–5,120)``."""
    cell = band["label"]
    if band["lower_bound"] is not None:
        cell += f" ({band['lower_bound']:,}\u2013{band['upper_bound']:,})"
    return cell


def _context_band_int_cell(value: int | None) -> str:
    """A banded token figure, or an explicit ``-`` (an empty band, not a 0)."""
    return "-" if value is None else f"{value:,}"


def _append_context_at_fallback_band_section(
    ap, summary: AnalysisResult
) -> None:
    """Append ``## Context size at fallback by percentile band``.

    Two deterministic tables — the ten disjoint decile bands (session count,
    mean context at fallback, mean final-turn new tokens) and the per-band
    top-two fallback reasons with an ``other`` remainder — derived once by
    ``context_at_fallback_by_percentile`` so this Markdown and the ``--json``
    key cannot disagree (LP-0MVZ6EAZR001DX5E). Omitted entirely when no
    session used local, so an empty window still renders a clean report.
    """
    data = context_at_fallback_by_percentile(summary)
    if not data["sessions_with_local"]:
        return
    included = data["sessions_included"]
    missing = data["sessions_without_final_turn_tokens"]

    ap("")
    ap(f"## {CONTEXT_AT_FALLBACK_SECTION_TITLE}")
    ap("")
    ap(
        "Sessions with at least one local turn: "
        f"**{data['sessions_with_local']} of "
        f"{data['sessions_in_window']}** sessions. **{included}** carry token "
        "evidence at their fallback and are banded below; "
        f"**{data['sessions_excluded_no_context']} session(s) excluded for "
        "missing token evidence** (never counted as 0)."
    )
    ap("")
    ap(
        "| Band | Sessions | Avg total context size | "
        "Avg final-turn new tokens |"
    )
    ap("|---|---|---|---|")
    for band in data["bands"]:
        ap(
            f"| {_context_band_cell(band)} | {band['sessions'] or '-'} | "
            f"{_context_band_int_cell(band['avg_context_at_fallback'])} | "
            f"{_context_band_int_cell(band['avg_final_turn_new_tokens'])} |"
        )
    ap("")
    ap(
        "Bands are disjoint deciles of context size at fallback, cut at the "
        "P10–P90 percentiles (linear interpolation) over the "
        f"{included} banded session(s); a session exactly on a cut sits in the "
        "higher band, while the lowest value always anchors `P0–P10` and the "
        "highest `P90–P100`. An empty band renders `-`, never a fabricated "
        "mean."
    )
    if included:
        ap("")
        ap(
            "`Avg final-turn new tokens` is the mean, over the band's sessions "
            "with evidence, of the **final turn's** uncached prompt tokens — "
            "its admission line's measured `new_tokens=`, else "
            "`estimated_tokens= × (1 − cached_ratio=)`. "
            f"**{missing} of {included}** banded session(s) are `n/a` "
            "(excluded from that column's mean, never imputed as 0)."
        )

    ap("")
    ap("### Top two fallback reasons per band")
    ap("")
    ap("| Band | Sessions | Most common reason | Second most common | Other |")
    ap("|---|---|---|---|---|")
    for band in data["bands"]:
        cell = _context_band_cell(band)
        if not band["sessions"]:
            ap(f"| {cell} | - | - | - | - |")
            continue
        reason_cells = [
            f"{row['reason']} {row['sessions']} "
            f"({row['pct_of_band_sessions']:.1f}%)"
            for row in band["reasons"]
        ]
        while len(reason_cells) < CONTEXT_BAND_TOP_REASONS:
            reason_cells.append("-")
        other = band["other"]
        reason_cells.append(
            f"{other['sessions']} ({other['pct_of_band_sessions']:.1f}%)"
        )
        ap(f"| {cell} | {band['sessions']} | " + " | ".join(reason_cells) + " |")
    ap("")
    ap(
        "Percentages are shares of that band's sessions, rounded to one "
        "decimal and summed to exactly 100 % by the `other` remainder; ties "
        "break alphabetically. A reason is "
        "categorical, so it is reported as counts and shares only — no "
        "percentiles. The reason is the session's own attribution "
        "(`no_remote_fallback` when it never used remote, `unattributed` when "
        "it has no evidence), exactly as `## Local model usage by session` "
        "reports it."
    )


def _ap_fallback_attribution(ap, summary: AnalysisResult) -> None:
    """Render the per-session fallback-attribution states (LP-0MVMBMSWR0036RES).

    States are mutually exclusive and cover every session: own evidence
    (``own_fallback``/``own_skip``), the legacy nearest-line heuristic that only
    session-less rotated logs can reach (``legacy_nearest``), a lease/concurrency
    refusal (``lease_denied``), no own evidence at all (``unattributed``), and
    sessions that never left local (``no_remote_fallback``).
    """
    counts = summary.fallback_attribution_counts
    if not counts:
        return
    parts = [
        f"{state} **{counts.get(state, 0)}**"
        for state in aggregation.FALLBACK_ATTRIBUTION_ORDER
        if counts.get(state, 0)
    ]
    ap("- Session fallback attribution: " + " | ".join(parts))


# ---------------------------------------------------------------------------
# Performance metrics summary (LP-0MW1BUA2M0005QRV)
# ---------------------------------------------------------------------------
#
# The scorecard is the report's first section so a stakeholder reads the held
# metrics, their evidence-based target and this window's verdict without
# reading anything else (parent LP-0MW0FU5Z6006A4P3 AC1/AC2/AC3). The table
# itself hard-codes nothing: metric identity and order come from
# ``performance_metrics.METRIC_REGISTRY``, the baseline/target/verdict maths
# from that module, and this window's values from the aggregation helpers.

#: Decimal places per registered unit. A 0-1 ratio is logged to two decimals
#: and its median keeps three; a per-hour rate is already computed to two.
_METRIC_UNIT_DECIMALS = {"ratio": 3, "denials/h": 2, "tokens": 0}


def _fmt_metric_value(value: float | None, unit: str) -> str:
    """Render one metric figure with its unit (``n/a`` when unmeasured).

    An absent measurement never renders as ``0``: ``None`` is ``n/a``, while a
    genuine measured zero (0.0) keeps its unit and renders as ``0.0 <unit>``,
    because a measured zero and a missing measurement are different facts.
    """
    if value is None:
        return performance_metrics.NOT_AVAILABLE
    decimals = _METRIC_UNIT_DECIMALS.get(unit, 1)
    if unit == "tokens":
        return f"{float(value):,.{decimals}f} {unit}".strip()
    return f"{float(value):.{decimals}f} {unit}".strip()


def _fmt_metric_baseline(baseline: dict | None, unit: str) -> str:
    """The baseline cell: best rolling-window value with its measurement date."""
    if not baseline:
        return performance_metrics.NOT_AVAILABLE
    rendered = _fmt_metric_value(baseline.get("value"), unit)
    date = baseline.get("date")
    return f"{rendered} ({date})" if date else rendered


#: Arrow per target-trend direction (rendered beside the target value).
_TREND_ARROWS = {"up": "↑", "down": "↓", "flat": "→"}


def _fmt_metric_target(
    target: float | None, trend: dict | None, unit: str
) -> str:
    """The target cell: the rolling-window target plus its trend indicator.

    A computable trend appends an arrow and the signed move from the previous
    calculation (``↑ +0.4``, ``↓ -0.2``, ``→ 0.0``); an unavailable transition
    leaves the target alone rather than inventing a direction.
    """
    rendered = _fmt_metric_value(target, unit)
    if target is None or not trend:
        return rendered
    arrow = _TREND_ARROWS.get(str(trend.get("direction")), "")
    if not arrow:
        return rendered
    decimals = _METRIC_UNIT_DECIMALS.get(unit, 1)
    delta = float(trend.get("delta") or 0.0)
    sign = "+" if delta > 0 else ("" if delta < 0 else "")
    return f"{rendered} {arrow} {sign}{delta:.{decimals}f}"


def _metrics_window_id(summary: AnalysisResult) -> str:
    """The window id a measurement is recorded under.

    The daily run's window is identified by the date its window opens, which
    matches the archived-report directory names the backfill seeds (one
    measurement per window, replaced rather than appended on a re-run).
    """
    return summary.window_start.strftime("%Y-%m-%d")


def _metrics_fingerprint(config: dict | None) -> str:
    """Configuration fingerprint for this run's measurements.

    ``slots=<slot count>,ctx=<per-slot context>``, derived from the analysed
    configuration (``local_model_ctx_size`` is the total; each of the
    ``session_slot_pool_size`` slots gets an equal share). Unknown geometry
    yields the engine's unknown-era marker rather than a fabricated era, and
    unknown eras are ignored by the cross-era check.
    """
    slots = (config or {}).get("session_slot_pool_size")
    ctx = (config or {}).get("local_model_ctx_size")
    try:
        slot_count = int(slots)
        total_ctx = int(ctx)
    except (TypeError, ValueError):
        return performance_metrics.UNKNOWN_FINGERPRINT
    if slot_count <= 0 or total_ctx <= 0:
        return performance_metrics.UNKNOWN_FINGERPRINT
    return performance_metrics.configuration_fingerprint(
        slot_count, total_ctx // slot_count
    )


def _performance_metric_actuals(
    summary: AnalysisResult,
    config: dict | None,
    mode_map: bucketing.ModeScheduleMap | None,
) -> dict[str, float | None]:
    """This window's actual per registry metric (``None`` renders ``n/a``).

    ``aggregation.performance_metric_inputs`` already returns every metric in
    its registry-declared sense (LP-0MWJOUZG9008Q4RG): the aggregation's
    ``prefill_eta_accuracy`` median absolute **relative error** is the
    scorecard actual as-is, because the metric is registered lower-is-better
    (a smaller error is a better prediction).
    """
    return aggregation.performance_metric_inputs(summary, config, mode_map)


def _cross_era_fingerprints(
    measurements: list[dict], direction: str, *, as_of: object = None
) -> list[str]:
    """Configuration eras the rolling-window measurements span."""
    recent = performance_metrics.recent_measurements(measurements, as_of=as_of)
    best = performance_metrics.retained(recent, direction)
    if not performance_metrics.is_cross_era(best):
        return []
    return sorted(
        {
            str(measurement.get("fingerprint"))
            for measurement in best
            if measurement.get("fingerprint")
        }
    )


def _append_cross_era_note(ap, state: dict, *, as_of: object = None) -> None:
    """Flag targets whose rolling-window measurements span configuration eras.

    A target averaging across slot/context geometries compares unlike things,
    so the section names the metric and every fingerprint involved instead of
    silently presenting a mixed-era target as comparable.
    """
    lines: list[str] = []
    for metric in performance_metrics.METRIC_REGISTRY:
        measurements = state["metrics"][metric.id]["measurements"]
        fingerprints = _cross_era_fingerprints(
            measurements, metric.direction, as_of=as_of
        )
        if not fingerprints:
            continue
        named = ", ".join(f"`{fingerprint}`" for fingerprint in fingerprints)
        lines.append(f"- {metric.label} (`{metric.id}`): {named}")
    if not lines:
        return
    ap("")
    ap(
        "**Cross-era note:** the measurements inside the rolling target window "
        "behind these targets span more than one configuration era (slot count "
        "/ per-slot context), so the target averages unlike geometries and the "
        "comparison is indicative rather than like-for-like:"
    )
    ap("")
    for line in lines:
        ap(line)


def _load_metrics_state(
    metrics_config: str | Path | None, metrics_state: str | Path | None
) -> dict:
    """Load the scorecard history: committed defaults over an existing state file."""
    defaults_path = (
        performance_metrics.DEFAULTS_PATH if metrics_config is None else metrics_config
    )
    return performance_metrics.load_state(metrics_state, defaults_path=defaults_path)


def _scorecard_rows(
    state: dict,
    actuals: dict[str, float | None],
    defaults: Mapping | None = None,
    *,
    as_of: object = None,
) -> list[dict]:
    """Per-metric baseline/target/tolerance/actual/verdict, in registry order.

    The **single** derivation behind both scorecard surfaces — the rendered
    summary table and the ``--json`` ``performance_metrics`` block — so the two
    views can never disagree (LP-0MW1BUAQD001WL8X, parent AC7). *defaults* is
    the committed defaults mapping the per-metric ``tolerance_pct`` band is
    read from; ``None`` loads it, and an absent/invalid value falls back to the
    10 % default (LP-0MWADHS83006QFQS). A valid explicit ``0`` is kept as a
    deliberate strict zero-width band, so a metric that declares it (the
    committed ``fallback_rate`` default, LP-0MWJOUY4E002FNHP) is ``Met`` only
    when its actual is at least as good as its target.
    """
    rows: list[dict] = []
    for metric in performance_metrics.METRIC_REGISTRY:
        measurements = state["metrics"][metric.id]["measurements"]
        actual = actuals.get(metric.id)
        tolerance_pct = performance_metrics.tolerance_for(metric.id, defaults)
        # The verdict only ever reads Met / Unmet / Insufficient history: a
        # window with no measurable actual has no verdict to give, and the
        # engine's ``n/a`` (its "no actual" answer) would be a fourth label the
        # scorecard contract does not allow. The actual stays ``None``, so both
        # surfaces still state exactly which evidence is missing.
        verdict = (
            performance_metrics.INSUFFICIENT
            if actual is None
            else performance_metrics.derive_verdict(
                actual,
                measurements,
                metric.direction,
                tolerance_pct=tolerance_pct,
                as_of=as_of,
            )
        )
        rows.append(
            {
                "metric": metric,
                "baseline": performance_metrics.baseline_from(
                    measurements, metric.direction, as_of=as_of
                ),
                "target": performance_metrics.target_from(
                    measurements, metric.direction, as_of=as_of
                ),
                "target_trend": performance_metrics.target_trend(
                    measurements, metric.direction, as_of=as_of
                ),
                "tolerance_pct": tolerance_pct,
                "actual": actual,
                "verdict": verdict,
            }
        )
    return rows


def _fmt_metric_tolerance(tolerance_pct: float) -> str:
    """The tolerance cell: the relative band that decided the verdict.

    ``±10 %`` for the default; a per-metric override renders with its own
    precision (``±12.5 %``), and ``±0 %`` is rendered rather than hidden
    because a zero band is a deliberate choice for that metric.
    """
    return f"±{float(tolerance_pct):g} %"


def _prompt_cache_measurement_breakdown(
    events: list[log_parser.LogEvent],
) -> dict | None:
    """The prompt-cache provenance shared by the report and ``--json``.

    The single source of truth behind the scorecard's ``n/a`` reason, the
    provenance line in the ``## Time to first token`` data section and the
    additive ``prompt_cache`` ``summary_to_json`` block (LP-0MXHNB1IT005A0NU,
    parent AC2/AC3), so the three can never disagree. Wraps
    :func:`aggregation.prompt_cache_stats` — the measured-only computation the
    scorecard actual already uses — and returns ``None`` when the window
    carries no cache evidence, so "nothing logged" never reads as a measured
    ``0``. ``median_na_reason`` is the stated absence reason (``None`` when a
    measured median exists), and ``unmeasured_reasons`` names the basis split
    (``predicted`` / ``unavailable`` / ``unrecorded``).
    """
    stats = aggregation.prompt_cache_stats(events)
    if stats is None:
        return None
    return {
        "measured_samples": stats.measured_samples,
        "unmeasured_samples": stats.unmeasured_samples,
        "unmeasured_reasons": dict(stats.unmeasured_reasons),
        "median_cached_ratio": stats.median_cached_ratio,
        "median_na_reason": stats.median_na_reason,
    }


def _append_performance_metrics_section(
    ap,
    summary: AnalysisResult,
    config: dict | None,
    mode_map: bucketing.ModeScheduleMap | None,
    *,
    metrics_config: str | Path | None = None,
    metrics_state: str | Path | None = None,
    update_metrics: bool = False,
) -> None:
    """Render the scorecard as the report's first section.

    The window's measurement is recorded through the engine **before** the
    rows are derived, so the rendered baseline and target reflect the history
    this run just extended (parent AC2). Writing happens only when a mutable
    state path is supplied *and* updates are enabled; the committed defaults
    file is read-only and is never a write target. A metric whose actual is
    ``None`` is not recorded at all — never as ``0``.

    This is the only place a run writes scorecard state: it happens once, as
    the report is built, so a run that fails earlier cannot corrupt history
    mid-report and the ``--json`` block (which reads the same history) always
    reflects what was just recorded.
    """
    state = _load_metrics_state(metrics_config, metrics_state)
    defaults = performance_metrics.load_defaults(
        performance_metrics.DEFAULTS_PATH if metrics_config is None else metrics_config
    )
    actuals = _performance_metric_actuals(summary, config, mode_map)

    if update_metrics and metrics_state is not None:
        window = _metrics_window_id(summary)
        fingerprint = _metrics_fingerprint(config)
        for metric in performance_metrics.METRIC_REGISTRY:
            value = actuals.get(metric.id)
            if value is None:
                continue
            performance_metrics.record_measurement(
                state,
                metric.id,
                window=window,
                value=value,
                date=window,
                fingerprint=fingerprint,
            )
        performance_metrics.save_state(state, metrics_state)

    as_of = summary.window_start.date()
    ap("")
    ap("## Performance metrics summary")
    ap("")
    ap(
        "**Baseline** is the best value recorded in the last "
        f"{performance_metrics.TARGET_WINDOW_DAYS} days and the date it was "
        "measured; **Target** is the mean of the measurements in that rolling "
        f"{performance_metrics.TARGET_WINDOW_DAYS}-day window (direction-aware), "
        "followed by its trend arrow and signed move from the previous day's "
        "calculation (`↑` up, `↓` down, `→` unchanged, omitted when either "
        "target is unavailable); **Tolerance** is the relative band around the "
        "target that the verdict was judged against (default ±10 %, overridable "
        "per metric — a metric may set a zero band for a strict one-sided "
        "verdict, rendered `±0 %`); **Actual** is this window; **Result** "
        "compares the actual against the target and reads `Met` when the actual "
        "is within the tolerance band of the target (any actual better than the "
        "target is also `Met`), `Unmet` when it is outside the band, or "
        "`Insufficient history`."
    )
    ap("")
    ap("| Metric | Baseline | Target | Tolerance | Actual | Result |")
    ap("|---|---|---|---|---|---|")
    for row in _scorecard_rows(state, actuals, defaults, as_of=as_of):
        metric = row["metric"]
        ap(
            f"| {metric.label} | {_fmt_metric_baseline(row['baseline'], metric.unit)} | "
            f"{_fmt_metric_target(row['target'], row.get('target_trend'), metric.unit)} | "
            f"{_fmt_metric_tolerance(row['tolerance_pct'])} | "
            f"{_fmt_metric_value(row['actual'], metric.unit)} | {row['verdict']} |"
        )

    _append_prompt_cache_na_reason(ap, summary, actuals)
    _append_cross_era_note(ap, state, as_of=as_of)


def _append_prompt_cache_na_reason(
    ap, summary: AnalysisResult, actuals: dict[str, float | None]
) -> None:
    """Explain an ``n/a`` prompt-cache row instead of leaving a bare absence.

    The row already renders ``n/a`` for an unmeasured window; this sentence
    names *why* (no measured ratio, with the measured/unmeasured dispatch
    counts and the basis breakdown), so a ``n/a`` is never read as a cache
    collapse (LP-0MXHNB1IT005A0NU, parent AC2). A measured window — including a
    genuine measured ``0.0`` — renders nothing here, so existing consumers are
    unaffected.
    """
    if actuals.get(aggregation.PROMPT_CACHE_METRIC_ID) is not None:
        return
    cache = _prompt_cache_measurement_breakdown(summary.ttft_events)
    reason = (
        cache["median_na_reason"]
        if cache is not None
        else "no prompt-cache evidence in the window (no measured ratio logged)"
    )
    ap("")
    ap(
        f"**Prompt cache hit ratio is `n/a`:** {reason}. A prediction is not a "
        "measurement, so an absent ratio here is a missing measurement, not a "
        "cache collapse."
    )


# ---------------------------------------------------------------------------
# Performance metric details (LP-0MW1BUAEG006FMHX)
# ---------------------------------------------------------------------------
#
# One detail subsection per registry metric, immediately after the scorecard, so
# an operator reads why a metric matters, how it is calculated, which levers
# change it and what improving it costs before touching configuration (parent
# LP-0MW0FU5Z6006A4P3 AC4). Every word of metric prose comes from the committed
# defaults through ``performance_metrics.detail_copy``: this module hard-codes
# no metric prose, and the figures stay in the linked data sections rather than
# being restated here.

#: Rendered in place of a field a custom defaults file omits.
_MISSING_DETAIL_COPY = "not documented in the committed metrics defaults."

#: Label that opens a metric's cross-configuration (era) caveat.
_ERA_FLAG = "**Configuration eras:**"


def _section_anchor(heading: str) -> str:
    """In-page anchor for a rendered ``## Title`` heading (GitHub slug rules)."""
    title = heading.lstrip("#").strip().lower()
    kept = "".join(char for char in title if char.isalnum() or char in " -")
    return "#" + kept.replace(" ", "-")


def _append_metric_era_flag(
    ap,
    metric: performance_metrics.Metric,
    state: dict,
    *,
    as_of: object = None,
) -> None:
    """Flag a metric whose rolling-window measurements span configuration eras.

    A target averaging across slot/context geometries compares unlike things,
    so the caveat sits in the metric's own subsection — the place an operator
    reads before acting on that metric — and names every era involved.
    """
    measurements = state["metrics"][metric.id]["measurements"]
    fingerprints = _cross_era_fingerprints(
        measurements, metric.direction, as_of=as_of
    )
    if not fingerprints:
        return
    named = ", ".join(f"`{fingerprint}`" for fingerprint in fingerprints)
    ap("")
    ap(
        f"{_ERA_FLAG} the measurements inside the rolling target window behind "
        f"this target span more than one configuration era ({named}), so the "
        "target averages unlike configurations and the comparison is indicative "
        "rather than like-for-like."
    )


def _append_performance_metric_details(
    ap,
    *,
    metrics_config: str | Path | None = None,
    metrics_state: str | Path | None = None,
    as_of: object = None,
) -> None:
    """Render the per-metric detail block after the scorecard.

    One ``###`` subsection per registry metric, in registry order, each stating
    why the metric matters, how it is calculated (naming its data source), the
    levers available and the trade-offs of improving it. The copy is read from
    the committed defaults, so a wording change is a defaults-file change and
    the renderer stays prose-free; a field a custom file omits is reported as
    undocumented rather than invented. The subsection links to the data section
    that reports the figures instead of duplicating its tables.
    """
    defaults_path = (
        performance_metrics.DEFAULTS_PATH if metrics_config is None else metrics_config
    )
    defaults = performance_metrics.load_defaults(defaults_path)
    state = _load_metrics_state(metrics_config, metrics_state)

    ap("")
    ap("## Performance metric details")
    ap("")
    ap(
        "One subsection per scorecard metric, in the summary table's order: why "
        "the metric matters, how it is calculated and from which data, the "
        "levers that change it, and the trade-offs of trying to improve it. "
        "Each subsection links to the data section reporting its figures "
        "rather than repeating those tables."
    )
    for metric in performance_metrics.METRIC_REGISTRY:
        copy = performance_metrics.detail_copy(metric.id, defaults)
        ap("")
        ap(f"### {metric.id} — {metric.label}")
        ap("")
        ap(f"**Importance:** {copy.get('why', _MISSING_DETAIL_COPY)}")
        ap("")
        ap(f"**Calculation:** {copy.get('calculation', _MISSING_DETAIL_COPY)}")
        anchor = copy.get("data_section_anchor")
        if anchor:
            # The link text is deliberately generic: repeating the section title
            # verbatim would leak the title into reports where that section is
            # not rendered at all (tests assert a section's absence by its
            # title), so only the anchor carries the target's identity.
            ap("")
            ap(
                "**Data:** the figures behind this metric are reported in the "
                f"[corresponding data section]({_section_anchor(anchor)})."
            )
        ap("")
        ap(f"**Levers:** {copy.get('levers', _MISSING_DETAIL_COPY)}")
        ap("")
        ap(f"**Trade-offs:** {copy.get('trade_offs', _MISSING_DETAIL_COPY)}")
        _append_metric_era_flag(ap, metric, state, as_of=as_of)


def _verdict_counts(block: dict[str, dict]) -> dict[str, int]:
    """How many metrics landed on each verdict token (all three always present)."""
    counts = {
        performance_metrics.MET: 0,
        performance_metrics.UNMET: 0,
        performance_metrics.INSUFFICIENT: 0,
    }
    for entry in block.values():
        verdict = entry.get("verdict")
        if verdict in counts:
            counts[verdict] += 1
    return counts


def performance_metrics_json(
    summary: AnalysisResult,
    config: dict | None = None,
    mode_map: bucketing.ModeScheduleMap | None = None,
    *,
    metrics_config: str | Path | None = None,
    metrics_state: str | Path | None = None,
) -> dict:
    """The ``--json`` ``performance_metrics`` block, keyed by metric id.

    Read-only: the single state write happens while the report is built, so a
    ``--json`` consumer can never mutate history. Each entry carries
    ``baseline`` (``value`` + ``date``), ``target``, ``tolerance_pct`` (the
    additive relative band the verdict was judged against), ``actual`` and
    ``verdict``, produced by :func:`_scorecard_rows` — the same derivation the
    rendered table uses — so the machine-readable block always agrees with the
    report (parent AC7). A metric without a measurable actual reports ``actual``
    as ``null``, never a misleading ``0``.
    """
    state = _load_metrics_state(metrics_config, metrics_state)
    defaults = performance_metrics.load_defaults(
        performance_metrics.DEFAULTS_PATH if metrics_config is None else metrics_config
    )
    actuals = _performance_metric_actuals(summary, config, mode_map)
    return {
        row["metric"].id: {
            "baseline": row["baseline"],
            "target": row["target"],
            "target_trend": row.get("target_trend"),
            "tolerance_pct": row["tolerance_pct"],
            "actual": row["actual"],
            "verdict": row["verdict"],
        }
        for row in _scorecard_rows(
            state, actuals, defaults, as_of=summary.window_start.date()
        )
    }


def build_report(
    summary: AnalysisResult,
    config: dict | None,
    speed: llama_log_parser.SpeedStats | None = None,
    mode_map: bucketing.ModeScheduleMap | None = None,
    profiles: dict | None = None,
    stale_rate_target: float = capacity_signals.DEFAULT_STALE_RATE_TARGET,
    *,
    metrics_config: str | Path | None = None,
    metrics_state: str | Path | None = None,
    update_metrics: bool = False,
    wasted: wasted_compute.WastedCompute | None = None,
) -> str:
    recs = recommendations.generate_recommendations(summary, config, mode_map)
    hours = (summary.window_end - summary.window_start).total_seconds() / 3600.0
    sessions = list(summary.sessions.values())
    total = summary.total_requests

    local_only = [s for s in sessions if s.remote_requests == 0]
    fell_back = [s for s in sessions if s.fell_back]
    remote_only = [s for s in sessions if s.local_requests == 0 and s.remote_requests > 0]

    fallback_rate = (len(summary.fallback_events) / total) if total else 0.0
    # Prefill-ETA admission-guard tallies (LP-0MVGDUV5E005UWBQ AC2).
    # An INERT admit is a ``decision=admit reason=inert_admit`` record
    # (LP-0MVZF4SU10032OZH): the guard admitted without adjudicating, so it
    # must not inflate the *priced*-admit figure — the split keeps the
    # pre-change meaning of both rows byte-for-byte on a window with no inert
    # admits.
    guard_events = getattr(summary, "local_admission_events", []) or []
    local_admission_rejects = sum(
        1 for e in guard_events if getattr(e, "decision", None) == "reject"
    )
    local_admission_inert_admits = sum(
        1
        for e in guard_events
        if getattr(e, "decision", None) == "admit"
        and getattr(e, "reason_inert", None)
    )
    local_admission_admits = sum(
        1
        for e in guard_events
        if getattr(e, "decision", None) == "admit"
        and not getattr(e, "reason_inert", None)
    )
    schedule = bucketing.schedule_from_config(
        config, (config or {}).get("session_slot_pool_size")
    )
    profile = _bucket_profile(
        sessions,
        schedule,
        summary.fallback_events,
        summary.routing_skip_events,
        summary.dispatch_denied_events,
        mode_map,
        summary.provider_context_skip_events,
    )

    lines: list[str] = []
    ap = lines.append
    ap("# Proxy Usage Analysis Report")
    ap("")
    ap(f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    ap(f"- Window: {_fmt_dt(summary.window_start)} → {_fmt_dt(summary.window_end)} ({hours:.1f}h)")
    ap(f"- Sessions in window: **{len(sessions)}** | Requests: **{total}** "
       f"(local {summary.local_requests} / remote {summary.remote_requests})")
    ap(f"- Fallback events: **{len(summary.fallback_events)}** "
       f"({fallback_rate * 100:.1f}% of requests) | dispatch denied: {summary.dispatch_denied_count}"
       f" | reserve refusals: {len(getattr(summary, 'local_admission_reserve_refusals', []) or [])}")
    ap(f"- Local-skip events: **{len(summary.routing_skip_events)}** | "
       f"hold-cycle re-emissions (excluded from demand): **{summary.hold_cycle_reemission_count}**")
    ap(f"- Provider context-ceiling skips: **{len(summary.provider_context_skip_events)}** "
       "(per-provider skip counted, not a provider failure)")
    ap(f"- Unattributed stream events (no session UUID): {summary.unattributed_events}")
    ap(f"- Lines parsed: {summary.total_lines} | lines skipped: {summary.lines_skipped}")
    _ap_fallback_attribution(ap, summary)

    # The performance scorecard is the report's first section
    # (LP-0MW1BUA2M0005QRV): a stakeholder reads baseline, target, actual and
    # verdict for every metric before any of the detail sections.
    _append_performance_metrics_section(
        ap,
        summary,
        config,
        mode_map,
        metrics_config=metrics_config,
        metrics_state=metrics_state,
        update_metrics=update_metrics,
    )

    # The per-metric detail block follows the scorecard immediately
    # (LP-0MW1BUAEG006FMHX), before the data sections it links to.
    _append_performance_metric_details(
        ap,
        metrics_config=metrics_config,
        metrics_state=metrics_state,
        as_of=summary.window_start.date(),
    )

    # Wasted-GPU-compute summary (LP-0MW2SQNHJ0044PV6): the operator's headline
    # for "compute burned on work nobody received", placed before the first
    # data section so it is read with the scorecard rather than after the
    # detail it summarises.
    _append_wasted_compute_summary(ap, wasted)

    _append_summary_by_hour(ap, summary)

    ap("")
    ap("## Session summary")
    ap("")
    ap("| Metric | Total | Standard | Low |")
    ap("|---|---|---|---|")
    d, n = profile["fast"], profile["cheap"]
    ap(f"| Sessions | {len(sessions)} | {d['sessions']} ({_pct(d['sessions'], len(sessions)):.1f}%) | "
       f"{n['sessions']} ({_pct(n['sessions'], len(sessions)):.1f}%) |")
    ap(f"| Requests | {total} | {d['requests']} ({_pct(d['requests'], total):.1f}%) | "
       f"{n['requests']} ({_pct(n['requests'], total):.1f}%) |")
    ap(f"| Local requests | {summary.local_requests} ({_pct(summary.local_requests, total):.1f}%) | "
       f"{d['local']} ({_pct(d['local'], d['requests']):.1f}%) | "
       f"{n['local']} ({_pct(n['local'], n['requests']):.1f}%) |")
    ap(f"| Remote requests | {summary.remote_requests} ({_pct(summary.remote_requests, total):.1f}%) | "
       f"{d['remote']} ({_pct(d['remote'], d['requests']):.1f}%) | "
       f"{n['remote']} ({_pct(n['remote'], n['requests']):.1f}%) |")
    ap(f"| Local-only sessions | {len(local_only)} ({_pct(len(local_only), len(sessions)):.1f}%) | "
       f"{d['local_only']} ({_pct(d['local_only'], d['sessions']):.1f}%) | "
       f"{n['local_only']} ({_pct(n['local_only'], n['sessions']):.1f}%) |")
    ap(f"| Fell back (local → remote) | {len(fell_back)} ({_pct(len(fell_back), len(sessions)):.1f}%) | "
       f"{d['fell_back']} ({_pct(d['fell_back'], d['sessions']):.1f}%) | "
       f"{n['fell_back']} ({_pct(n['fell_back'], n['sessions']):.1f}%) |")
    ap(f"| Remote-only (never used local) | {len(remote_only)} ({_pct(len(remote_only), len(sessions)):.1f}%) | "
       f"{d['remote_only']} ({_pct(d['remote_only'], d['sessions']):.1f}%) | "
       f"{n['remote_only']} ({_pct(n['remote_only'], n['sessions']):.1f}%) |")
    fast_fb = sum(d["fallback_reasons"].values())
    cheap_fb = sum(n["fallback_reasons"].values())
    ap(f"| Fallback events | {len(summary.fallback_events)} ({fallback_rate * 100:.1f}%) | "
       f"{fast_fb} ({_pct(fast_fb, d['requests']):.1f}%) | "
       f"{cheap_fb} ({_pct(cheap_fb, n['requests']):.1f}%) |")
    ap(f"| Queued → dispatched local | {len(summary.contention_dispatch_events)} | "
       f"- | {len(summary.contention_dispatch_events)} |")
    ap(f"| Fallback after queue | {len(summary.contention_fallback_events)} | "
       f"- | {len(summary.contention_fallback_events)} |")
    ap(f"| Local admission refused (prefill ETA) | {local_admission_rejects} | "
       f"- | {local_admission_rejects} |")
    ap(f"| Local admission admitted (prefill ETA) | {local_admission_admits} | "
       f"- | {local_admission_admits} |")
    # Inert admits (LP-0MVZF4SU10032OZH): the guard was consulted but admitted
    # without adjudicating (an uncalibrated bucket, every time bound disabled,
    # or the policy off), so nothing was priced. Split out of the row above
    # because a non-adjudicated admit is not a priced admission.
    ap(f"| Local admission admitted — guard inert (not adjudicated) | "
       f"{local_admission_inert_admits} | - | {local_admission_inert_admits} |")
    # Idle-aware local admission (LP-0MVGD9Z8Z0055Y5J): economic cold-cache
    # bypasses overridden because the GPU had been idle for at least the
    # configured threshold. Local-only by construction (it *is* a local serve),
    # so it sits in the local column.
    idle_admits = len(getattr(summary, "idle_admit_events", []) or [])
    ap(f"| Local admitted while GPU idle (cold-cache override) | {idle_admits} | "
       f"- | {idle_admits} |")
    ap(f"| Dispatch denied | {summary.dispatch_denied_count} | "
       f"{d['dispatch_denied']} ({_pct(d['dispatch_denied'], summary.dispatch_denied_count):.1f}%) | "
       f"{n['dispatch_denied']} ({_pct(n['dispatch_denied'], summary.dispatch_denied_count):.1f}%) |")
    _append_compaction_section(ap, summary, config, profiles)
    total_avg, total_max = _ctx_stats(
        [s.max_context_size for s in sessions if s.max_context_size is not None]
    )
    fast_avg, fast_max = _ctx_stats(d["ctx"])
    cheap_avg, cheap_max = _ctx_stats(n["ctx"])
    ap(f"| Avg max context | {total_avg} | {fast_avg} | {cheap_avg} |")
    ap(f"| Highest context | {total_max} | {fast_max} | {cheap_max} |")

    _append_total_tokens_section(ap, summary)

    # Local-turn coverage (LP-0MVM93DE6009JGBU): which sessions used local, how
    # many turns it answered, the per-session share and the reason each session
    # moved to remote — read straight from the session aggregates above.
    _append_local_turn_coverage_section(ap, summary)

    # Context size at fallback by percentile band (LP-0MVZ6EAZR001DX5E): the
    # same cohort banded into disjoint deciles, so "does the dominant fallback
    # reason change as context grows, and does the uncached work per turn grow
    # with it?" is answered by the report itself. It reads immediately after
    # the per-session table it bands and before the whole-window fallback
    # reasons it splits per band.
    _append_context_at_fallback_band_section(ap, summary)

    if summary.fallback_reason_counts:
        ap("")
        ap("## Fallback reasons")
        ap("")
        ap("| Reason | Total | % of fallbacks | Standard | Low |")
        ap("|---|---|---|---|---|")
        for reason, count in summary.fallback_reason_counts.most_common():
            d = profile["fast"]["fallback_reasons"].get(reason, 0)
            n = profile["cheap"]["fallback_reasons"].get(reason, 0)
            ap(f"| {reason} | {count} | {_pct(count, len(summary.fallback_events)):.1f}% | "
               f"{d} ({_pct(d, fast_fb):.1f}%) | {n} ({_pct(n, cheap_fb):.1f}%) |")

    _append_error_section(ap, summary)

    if summary.routing_skip_reason_counts:
        fast_skips = sum(profile["fast"]["routing_skip_reasons"].values())
        cheap_skips = sum(profile["cheap"]["routing_skip_reasons"].values())
        ap("")
        ap("## routing_skip_local reasons")
        ap("")
        ap("| Reason | Total | % of skips | Standard | Low |")
        ap("|---|---|---|---|---|")
        for reason, count in summary.routing_skip_reason_counts.most_common():
            d = profile["fast"]["routing_skip_reasons"].get(reason, 0)
            n = profile["cheap"]["routing_skip_reasons"].get(reason, 0)
            ap(f"| {reason} | {count} | {_pct(count, len(summary.routing_skip_events)):.1f}% | "
               f"{d} ({_pct(d, fast_skips):.1f}%) | {n} ({_pct(n, cheap_skips):.1f}%) |")

    # Provider context-ceiling skips (LP-0MVMBM1Y3001TPRT): their own
    # breakdown, immediately after the local-skip table so all skip evidence
    # reads together and its `% of skips` column is comparable.
    _append_provider_context_skip_section(ap, summary, schedule, mode_map)

    # Residency-aware admission (LP-0MVN1IQTF0037WTG AC5): resident-vs-evicted
    # reuse split and per-session slot-owner churn, immediately after the skip
    # evidence they explain.
    _append_residency_section(ap, summary)

    # Residency-retention effectiveness (parent AC9, LP-0MW3GL0HY000SOMZ): the
    # window's nine retention fields against the frozen pre-change baseline,
    # immediately after the admission evidence it interprets.
    _append_residency_effectiveness_section(ap, summary)

    # Prefill-regression checks (LP-0MVOAQDB4002D56G, parent AC4): the four
    # admission-budget numbers the 24 h certification reads, split into user
    # and agent-audit traffic.
    _append_prefill_regression_section(ap, summary)

    # Wasted-GPU-compute detail (LP-0MW2SQNHJ0044PV6): the cause attribution and
    # waste accounting behind the summary table, next to the prefill evidence it
    # explains. Definitions and caveats live in the appendix.
    _append_wasted_compute_section(ap, wasted)

    # Contended-pricing observability (LP-0MVS9YKHL007UBBZ, parent AC1/AC4):
    # admission verdicts split by the rate bucket the ETA was priced from and
    # by the conversion harness's new-token bands, next to the other admission
    # evidence.
    _append_admission_bucket_section(ap, summary)

    # Hold-cycle routing-skip re-emissions (LP-0MUIEO6IP0030CT3): surfaced
    # separately so a stuck hold is not read as repeated client retries.
    _append_hold_cycle_section(ap, summary)

    # Chain-end outcomes (LP-0MW0KZR7A003UFQK AC3): a hold and a fail-fast
    # refusal are different events with different cost, so they are reported
    # side by side and never folded together.
    _append_chain_end_section(ap, summary)

    initial = Counter((s.initial_provider, s.initial_model) for s in sessions)
    ap("")
    ap("## Per-model breakdown (initial assignment)")
    ap("")
    ap("| Provider | Model | Sessions | Standard | Low | Requests | Fell back |")
    ap("|---|---|---|---|---|---|---|")
    total_fast_sessions = profile["fast"]["sessions"]
    total_cheap_sessions = profile["cheap"]["sessions"]
    for (provider, model), count in initial.most_common():
        s_list = [s for s in sessions if s.initial_provider == provider and s.initial_model == model]
        fast = sum(1 for s in s_list if _bucket_key(s.bucket) == "fast")
        cheap = len(s_list) - fast
        reqs = sum(s.messages for s in s_list)
        fb = sum(1 for s in s_list if s.fell_back)
        ap(f"| {provider} | {model} | {count} | {fast} ({_pct(fast, total_fast_sessions):.1f}%) | "
           f"{cheap} ({_pct(cheap, total_cheap_sessions):.1f}%) | {reqs} | {fb} |")

    # TTFT section: Total / Fast / Cheap split by session bucket
    # (LP-0MTSSM5SO003PKU0, LP-0MUI56OCI008EGML).
    _append_ttft_section(ap, summary.ttft_events, summary.sessions)
    _append_ttc_section(ap, sessions)
    _append_speed_section(ap, "Decode speed", "decode", speed)
    _append_speed_section(ap, "Prompt eval speed", "prompt_eval", speed)

    _append_busy_section(ap, summary, schedule)
    _append_prefill_vs_decode_section(ap, summary)
    _append_engine_cross_check_section(ap, summary, config)
    _append_contention_prediction_section(ap, summary, speed)
    _append_reserve_refusal_section(ap, summary)
    # Local capacity signals (LP-0MVU8O4EL005IYP9 AC1.4): the stale-poll rate
    # against its configurable target, immediately after the contention
    # prediction it explains. Omitted when the window has no status polls.
    _append_capacity_signals_section(ap, summary, stale_rate_target)

    _append_mode_timeline_section(ap, summary, mode_map)

    ap("")
    ap("## Recommendations")
    ap("")
    if not recs:
        ap("_No issues detected._")
    for r in recs:
        ap(f"### [{r.severity.upper()}] {r.title}")
        ap("")
        ap(f"> Evidence: {r.evidence}")
        ap("")
        ap(r.detail)
        ap("")

    ap("## Notes and limitations")
    ap("")
    ap(
        "- Sessions are identified by their session UUID; context/response sizes use the "
        "authoritative per-request `tokens=prompt/completion/total` from `Stream finished` lines "
        "(log-line payloads are truncated and are never used for sizes). Local streams report "
        "llama-server's measured usage since LP-0MVMHNVKT003PRIK (the proxy requests "
        "`stream_options.include_usage`), so local prompt sizes and per-model local tokens are "
        "measured rather than inferred from the session's initial provider. A terminal line "
        "whose upstream reported no usage carries the explicit marker `tokens=missing` "
        "(LP-0MVMBM6N400541EH) — that is the cause of any missing context/response figure, and "
        "those lines are counted per session in the **Total tokens** section rather than "
        "silently treated as zero. Logs written before that marker carry no `tokens=` at all and "
        "are counted the same way."
    )
    ap(
        "- A session is included when it has at least one `Stream started` inside the window; "
        "fast/cheap bucketing uses the timestamp of that first in-window `Stream started` and "
        "the profile active at that time. The profile comes from the reconstructed operating-mode "
        "timeline when the logs carry `Mode scheduler` lines for scheduled transitions plus the "
        "`Grandfathering: enabled; ... (current=<mode>)` marker for manual switches "
        "(LP-0MT1EE315007AKXG; windows without mode transitions fall through, LP-0MSPZUD4G007IYGH); "
        "the retired mode schedule leaves the configured `server.priority_window` as the cheap-mode "
        "signal, so a window with no mode evidence buckets traffic inside it as cheap/low and "
        "everything else as fast (LP-0MVKSXXIR006OBI2). Windows with neither fall back to the "
        "slot schedule of the analysis-time config."
    )
    ap(
        "- Sessions spanning a slot-schedule transition may observe 503s during the drain window; "
        "those are expected and not treated as errors."
    )
    ap(
        "- `Fallback triggered` lines carry `session=`/`attempt=` plus budget evidence "
        "(`limit=`/`remaining=`/`waited=`) when the reason is "
        "`provider_budget_exhausted*`. A session's "
        "reason therefore comes from its own evidence (its `Fallback triggered` or "
        "`routing_skip_local` line); the nearest-line-within-60s heuristic applies only to "
        "session-less lines from rotated logs predating the session stamp, so a session never "
        "inherits another session's reason. Sessions with no fallback line but a local-dispatch "
        "lease refusal are labelled `lease_denied` (`local_lease_active`); any other session "
        "without own evidence is `unattributed`, and a session that never used remote is "
        "`no_remote_fallback` (see the `fallback_attribution` CSV column)."
    )
    ap(
        "- Every structured line a request emits also carries a per-turn correlation id "
        "(`turn=<8 hex>`, LP-0MVMBM467005BT4A). Where ids are present the pairing is "
        "**exact** — fallbacks, routing skips, dispatch denials, stream start/finish and "
        "TTFT lines are joined by id, so interleaved turns of one session can no longer "
        "swap reasons or pair with the wrong stream. Lines without ids (rotated logs "
        "predating the field) still use the per-session FIFO / nearest-line heuristics "
        "described above."
    )
    ap(
        "- Related context: the local context ceiling is fixed by the model and the hardware, so "
        "`large_context_bypass` is read as a capacity signal (prompt compaction, slot rebalancing) "
        "rather than as a case for a larger context. See the skill's SKILL.md for interpretation."
    )
    ap(
        "- Decode/prompt-eval speeds come from llama-server eval-timing lines, "
        "filtered to the Qwen child port (discovered per log file from the "
        "router's `name=Qwen on port` spawn line, or inferred when rotation "
        "split the spawn line away and the file's eval lines carry a single "
        "unambiguous port). llama-server.log lines carry no timestamps, so the "
        "fast/cheap split and window filtering are approximate: each sample is "
        "bucketed by its log file's last-write time. Rotated files follow both "
        "the numbered (`llama-server.N.log`) and daily "
        "(`llama-server.log-YYYY-MM-DD[.gz]`) naming schemes. Files whose Qwen "
        "port cannot be determined are skipped, and a window with no samples "
        "prints a named reason (log path, files scanned, lines matched) instead "
        "of an unattributed blank (LP-0MVJNIZRO008S031)."
    )
    ap(
        "- Compaction events (LP-0MTHCTLAF00147IT): the proxy emits `compaction_event` lines for "
        "every compaction decision (compact / remote_with_guidance / backstop_*). `dry_run=true` "
        "indicates the prompt was rejected without sending to the model; `dry_run=false` means "
        "compaction actually ran. Churn warnings (`compaction_churn`) signal compaction rate "
        "exceeding the target; backstops (`compaction_backstop`) are forced truncations when "
        "compaction cannot keep pace. The trigger thresholds in the report are schedule-aware "
        "(from ``slot_schedule.ctx_by_time``), not the static ``local_model_ctx_size`` fallback; "
        "cheap live triggers can exceed fast despite the file fallback being lower "
        "(LP-0MTNIJQ8U007AGVW)."
    )
    # Appendix last (LP-0MW2SQNHJ0044PV6): definitions, measurement basis and the
    # caveats that make a wasted-compute figure exact rather than indicative.
    _append_wasted_compute_appendix(ap, wasted)
    return "\n".join(lines) + "\n"


def _fmt_window(priority_window: object) -> str:
    """``HH:MM–HH:MM`` rendering of a priority window (with a wrap marker)."""
    start = float(getattr(priority_window, "start_minutes", 0))
    end = float(getattr(priority_window, "end_minutes", 0))
    wraps = bool(getattr(priority_window, "wraps", False))

    def _hhmm(minutes: float) -> str:
        total = int(minutes) % (24 * 60)
        return f"{total // 60:02d}:{total % 60:02d}"

    suffix = " (wraps past midnight)" if wraps else ""
    return f"{_hhmm(start)}–{_hhmm(end)}{suffix}"


def _append_mode_timeline_section(
    ap: callable, summary: AnalysisResult, mode_map: bucketing.ModeScheduleMap | None
) -> None:
    """Append the ``## Priority window timeline & restarts`` section to the report.

    Lists every observed mode transition and restart event in timestamp
    order, displaying the attribution (source / actor / reason) when
    available. Restart rows show the restart kind (``spawned`` /
    ``complete`` / ``startup``) plus the requested operating mode when the
    log line carried one (``mode=`` marker); mode-switch rows show the
    applied/requested mode. Events without markers render ``unknown`` for
    the absent fields so historical logs degrade gracefully (backward
    compatible, LP-0MVC0S6U5003SEDJ).

    Source values display consistently as the canonical ``scheduler`` /
    ``worker`` / ``api`` / ``manual`` labels (LP-0MVC144KS001PDR4).

    When the window's fast/cheap profile came from the configured
    ``server.priority_window`` rather than a reconstructed mode schedule (the
    mode timeline is retired in the unified config), a note naming that source
    is rendered so the attribution is auditable (LP-0MVKSXXIR006OBI2 AC3).
    """
    transitions = mode_map.transitions if mode_map else []
    restarts = summary.restart_events_sorted
    priority_window = getattr(mode_map, "priority_window", None)

    # Merge mode transitions and restart events into a single timeline.
    # (timestamp, event_type, mode_or_kind, source, actor, reason)
    timeline: list[tuple[datetime, str, str, str | None, str | None, str | None]] = []
    for tr in transitions:
        timeline.append((tr.ts, "mode_switch", tr.mode, tr.source, tr.actor, tr.reason))
    for ev in restarts:
        if ev.kind != "restart":
            continue
        kind = ev.restart_kind or "-"
        if ev.mode:
            # The set_mode() spawn carries the mode being switched to;
            # surface it as the requested mode next to the restart kind
            # (LP-0MVC144KS001PDR4 AC2).
            kind = f"{kind} → {ev.mode}"
        timeline.append((ev.ts, "restart", kind, ev.source, ev.actor, ev.reason))

    timeline.sort(key=lambda x: x[0])
    if not timeline and priority_window is None:
        return

    ap("")
    ap("## Priority window timeline & restarts")
    ap("")
    if priority_window is not None and not transitions:
        # AC3: name the attribution source explicitly.
        ap(
            "Mode schedule: **retired** — no `Mode scheduler` transition lines "
            "were found in this window, so fast/cheap attribution is derived from "
            f"the configured `{priority_window.source}` "
            f"({_fmt_window(priority_window)}, local time): traffic inside the "
            "window is bucketed **cheap** (low priority), traffic outside it "
            "**fast**. The window is the only cheap-mode signal in the unified "
            "config (LP-0MVDT94F0003VHUA)."
        )
        ap("")
    elif priority_window is not None and transitions:
        ap(
            "Mode schedule: **active for this window** — the logs carry "
            "`Mode scheduler` / `Grandfathering` evidence, so fast/cheap "
            "attribution follows the reconstructed mode timeline and the "
            f"configured `{priority_window.source}` "
            f"({_fmt_window(priority_window)}) is not applied."
        )
        ap("")
    if not timeline:
        return
    ap(
        "Each line shows the timestamp, event type, and attribution "
        "(source / actor / reason) when available. Restart rows also show the "
        "restart kind and, when logged, the requested operating mode; "
        "mode-switch rows show the applied mode. Events without markers show "
        "\"unknown\" for attribution (historical logs degrade gracefully, "
        "LP-0MVC0S6U5003SEDJ)."
    )
    ap("")
    ap("| Timestamp | Event | Mode / Kind | Source | Actor | Reason |")
    ap("|---|---|---|---|---|---|")

    for ts, event_type, mode_or_kind, source, actor, reason in timeline:
        ts_str = _fmt_dt(ts)
        # Source renders verbatim as parsed — already one of the canonical
        # ``scheduler`` / ``worker`` / ``api`` / ``manual`` labels (the
        # tolerant extractor in log_parser only accepts ``[a-z0-9_]+``
        # tokens); ``None`` (no marker) renders "unknown" so historical
        # logs degrade gracefully (LP-0MVC144KS001PDR4 AC4).
        src = source if source else "unknown"
        act = actor if actor else "unknown"
        rsn = reason if reason else "unknown"
        ap(f"| {ts_str} | {event_type} | {mode_or_kind} | {src} | {act} | {rsn} |")


def _resolve_trigger_for(ctx_size: int, slots: int) -> int:
    """Compute the compaction trigger for one (ctx_size, slots) pair.

    Mirrors the proxy: ``round_half_up(0.70 * (ctx_size // slots - 4096))``
    (``compaction_trigger_ratio`` \u00d7 the per-slot clamp in
    ``proxy/proxy/compaction.py``).
    """
    per_slot = ctx_size // slots - 4096
    if per_slot <= 0:
        return 0
    raw = Decimal(str(0.70)) * Decimal(str(per_slot))
    return int(raw.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _mode_trigger(cfg: dict | None, shared: dict | None) -> int:
    """Resolve the compaction trigger for ONE operating mode's profile config.

    Uses the mode's own slot pool (``session_slot_pool_size``) against its
    effective context sizes: the static ``local_model_ctx_size`` plus any
    per-period ``slot_schedule.ctx_by_time`` overrides (the schedule may
    raise the window above the file fallback, LP-0MTNIJQ8U007AGVW). The
    highest trigger across those contexts is returned (a mode whose schedule
    pins a larger ctx can fire later than its static fallback implies).
    Missing values fall back to the shared config (``shared``) so a profile
    that omits a key still resolves deterministically.
    """
    if cfg is None:
        cfg = {}
    slots = cfg.get("session_slot_pool_size")
    if slots is None:
        slots = (shared or {}).get("session_slot_pool_size")
    if not slots:
        return 0
    ctx = cfg.get("local_model_ctx_size")
    if ctx is None:
        ctx = (shared or {}).get("local_model_ctx_size")
    candidates = [ctx] if ctx else []
    schedule = cfg.get("slot_schedule") if isinstance(cfg, dict) else None
    if isinstance(schedule, dict):
        candidates.extend(
            int(v) for v in (schedule.get("ctx_by_time") or {}).values() if v
        )
    triggers = [
        _resolve_trigger_for(int(ctx_size), int(slots))
        for ctx_size in candidates
        if int(ctx_size) > 0
    ]
    return max(triggers) if triggers else 0


def _compute_trigger_thresholds(
    config: dict | None, profiles: dict | None = None
) -> dict[str, int]:
    """Resolve the compaction trigger thresholds for fast and cheap modes.

    Returns ``{"fast": <trigger>, "cheap": <trigger>}`` where each trigger
    is ``round_half_up(0.70 * (ctx_size // slots - 4096))``.

    Fast and cheap are separate operating-mode profiles (``config-fast.yaml``
    / ``config-cheap.yaml``), each with its own slot pool and ctx schedule; the
    report therefore resolves each mode's trigger from ITS OWN profile
    (``profiles`` = ``config_loader.discover_configs()["profiles"]``). When
    ``profiles`` is absent (tests, single-config callers) the one config
    applies to both modes.
    """
    if profiles:
        # Production: per-mode profiles from discover_configs().
        fast_cfg = profiles.get("fast") or config or profiles.get("default")
        cheap_cfg = profiles.get("cheap") or config or profiles.get("default")
        if fast_cfg is None and cheap_cfg is None:
            return {"fast": 0, "cheap": 0}
        return {
            "fast": _mode_trigger(fast_cfg, config),
            "cheap": _mode_trigger(cheap_cfg, config),
        }

    # Legacy single-config path (tests / no mode split): one config covers both.
    if config is None or config.get("session_slot_pool_size") is None:
        return {"fast": 0, "cheap": 0}
    t = _mode_trigger(config, {})
    return {"fast": t, "cheap": t}


def _append_compaction_dry_run_estimate(
    ap, sessions: list, config: dict | None = None, profiles: dict | None = None
) -> None:
    """Append a dry-run hypothetical estimate when no compaction events occurred.

    Uses each session's ``max_context_size`` as a proxy for whether the
    compaction trigger would have fired. Sessions are compared against their
    own mode's trigger (``profiles`` = ``discover_configs()["profiles"]``)
    so a fast bucket is judged against the fast profile's threshold and a
    cheap bucket against the cheap profile's. The estimate is clearly
    labelled hypothetical with a warning that no history was mutated.
    """
    thresholds = _compute_trigger_thresholds(config, profiles)
    fast_t = thresholds.get("fast", 0)
    cheap_t = thresholds.get("cheap", 0)
    if not sessions or (fast_t == 0 and cheap_t == 0):
        # No thresholds to estimate against
        return

    fast_count = 0
    cheap_count = 0
    for s in sessions:
        max_ctx = s.max_context_size if s.max_context_size is not None else 0
        bucket = _bucket_key(s.bucket)
        if bucket == "fast":
            if max_ctx > fast_t:
                fast_count += 1
        else:  # cheap
            if max_ctx > cheap_t:
                cheap_count += 1

    total = fast_count + cheap_count
    n = len(sessions)

    ap("")
    ap("DRY-RUN ESTIMATE (hypothetical \u2014 no compaction ran)")
    ap("")
    ap(f"- Would-have-triggered: **{total}** / {n} (fast {fast_count} / cheap {cheap_count})")
    ap(
        f"- Triggers used: fast ≈{fast_t:,} / cheap ≈{cheap_t:,} "
        f"(`compaction_trigger_ratio=0.70` \u00d7 per-slot clamp)"
    )
    ap(
        "\u26a0\ufe0f  This is a rough estimate using max-context as a proxy; "
        "the server's session estimator is more nuanced (new-token economics "
        "with cached_ratio). No history was mutated, no dispatch change."
    )
    ap("")


def _append_compaction_section(
    ap, summary: AnalysisResult, config: dict | None = None, profiles: dict | None = None
) -> None:
    """Append the ``## Server-side compaction`` section to the report.

    Reports server-side proactive session compaction telemetry
    (LP-0MTHCTLAF00147IT): total events, Total/Fast/Cheap split (using the
    event's ``mode`` field; sessions bucketed the same way stay aligned),
    action breakdown, dry-run labelling, token/turn economics, and
    fallback-avoidance impact (compacted sessions that stayed local vs fell
    back, and the estimate of avoided fallbacks computed from the
    pre/post token estimates against the effective large-context thresholds).
    ``profiles`` (``discover_configs()["profiles"]``) supplies each mode's
    own config so the reported triggers are per-mode (LP-0MTSU19N9007TYZC).
    """
    compactions = [e for e in summary.compaction_events if e.kind == "compaction_event"]
    backstops = [e for e in summary.compaction_events if e.kind == "compaction_backstop"]
    churns = [e for e in summary.compaction_events if e.kind == "compaction_churn"]
    has_events = bool(compactions or backstops or churns)

    ap("")
    ap("## Server-side compaction")
    ap("")

    if not has_events:
        ap("No compactions observed in window.")
        ap("")
        thresholds = _compute_trigger_thresholds(config, profiles)
        fast_t = thresholds.get("fast", 0)
        cheap_t = thresholds.get("cheap", 0)
        ap(
            "_The server emits `compaction_event` lines only when the session "
            "estimate exceeds the per-mode trigger ("
            f"fast ≈{fast_t:,} / cheap ≈{cheap_t:,}, "
            "`compaction_trigger_ratio=0.70` × per-slot clamp); below trigger or "
            "without a session history the window is expected to be empty._"
        )
        ap(
            "_Default mode is dry-run advisory (`compaction_dry_run: true`) — "
            "no dispatch change even when events fire. Flip "
            "`server.compaction_dry_run: false` for live enforcement._"
        )
        # Dry-run estimate: how many sessions *would* have triggered
        summary_sessions = list(summary.sessions.values())
        if summary_sessions:
            _append_compaction_dry_run_estimate(ap, summary_sessions, config, profiles)
        return

    # --- Aggregate stats via the shared impact helper ---
    impact = aggregation.compaction_impact(summary.sessions, summary.compaction_events, config)
    sessions_with_compaction = impact["sessions_with_compaction"]
    by_bucket = impact["bucket_counts"]
    bucket_dry_live = impact["bucket_dry_live"]
    dry_live = impact["dry_run"]
    stayed_local = impact["stayed_local"]
    fell_back = impact["fell_back"]
    would_have_avoided = impact["would_have_avoided"]
    would_still_fallback = impact["would_still_fallback"]
    avoided = impact["avoided"]
    effective_warm = impact["effective_warm"]
    backstop_sessions = impact["backstop_sessions"]

    total_compactions = len(compactions) + len(backstops)
    all_dry = (dry_live.get("live", 0) == 0) and (dry_live.get("dry_run", 0) > 0)
    heading_note = "Advisory (dry_run) — no dispatch change" if all_dry else None
    if heading_note:
        ap(f"_{heading_note}._")
        ap("")

    # --- Top-line table: Total / Fast / Cheap split (same column convention
    # as the Session summary). Counts come from compaction_event.action +
    # backstop events; live vs dry_run breakdown reflects the event-level
    # ``dry_run`` flag. ---
    fast_total = by_bucket.get("fast", 0)
    cheap_total = by_bucket.get("cheap", 0)
    unknown_bucket = total_compactions - fast_total - cheap_total
    # Backstop flag: backstops carry no mode; Cheap/Fast columns are pure
    # compacted-session counts.
    if unknown_bucket:
        ap(f"Total compaction events: **{total_compactions}** (" f"Total {total_compactions} / Fast {fast_total} / Cheap {cheap_total} / unknown-mode {unknown_bucket})")
    else:
        ap(f"Total compaction events: **{total_compactions}** (Total {total_compactions} / Standard {fast_total} / Low {cheap_total})")
    ap(f"- Sessions with compaction: {sessions_with_compaction} / {len(summary.sessions)} "
       f"({(_pct(sessions_with_compaction, len(summary.sessions)) if len(summary.sessions) else 0):.1f}%)")

    # Bucket × action × dry_run breakdown.
    ap("")
    ap("| Metric | Total | Standard | Low |")
    ap("|---|---|---|---|")
    # Combine compaction_event + backstop actions for the action breakdown.
    # Count per action per bucket from the raw events (includes dry-run flag).
    def _action_bucket_count(action: str, bucket: str) -> int:
        return sum(1 for e in summary.compaction_events
                   if e.action == action and (e.mode == bucket) and e.kind == "compaction_event")
    def _total_action_count(action: str) -> int:
        return sum(1 for e in summary.compaction_events if e.action == action)
    actions = sorted(set(e.action for e in summary.compaction_events if e.action)) or []
    for action in actions:
        t = _total_action_count(action)
        f = _action_bucket_count(action, "fast")
        c = _action_bucket_count(action, "cheap")
        ap(f"| action={action} | {t} | {f} | {c} |")
    # Dry-run vs applied split (matches acceptance criteria AC2).
    ap(f"| dry_run=true (advisory) | {dry_live.get('dry_run', 0)} | {bucket_dry_live.get('fast', {}).get('dry_run', 0)} | {bucket_dry_live.get('cheap', {}).get('dry_run', 0)} |")
    ap(f"| dry_run=false (applied) | {dry_live.get('live', 0)} | {bucket_dry_live.get('fast', {}).get('live', 0)} | {bucket_dry_live.get('cheap', {}).get('live', 0)} |")
    if backstop_sessions:
        ap(f"| backstop sessions | {backstop_sessions} | - | - |")

    # --- Token / turn economics (per average sample) ---
    pre_sum = 0
    post_sum = 0
    samples = 0
    turns_summ = 0
    turns_drop = 0
    for e in compactions:
        if e.pre_tokens is not None and e.post_tokens is not None:
            pre_sum += e.pre_tokens
            post_sum += e.post_tokens
            samples += 1
        if e.turns_summarized is not None:
            turns_summ += e.turns_summarized
        if e.turns_dropped is not None:
            turns_drop += e.turns_dropped
    for e in backstops:
        if e.pre_tokens is not None and e.post_tokens is not None:
            pre_sum += e.pre_tokens
            post_sum += e.post_tokens
            samples += 1
        if e.turns_dropped is not None:
            turns_drop += e.turns_dropped
    ap("")
    if samples:
        avg_pre = round(pre_sum / samples)
        avg_post = round(post_sum / samples)
        saved = avg_pre - avg_post
        saved_pct = (saved / avg_pre * 100.0) if avg_pre else 0.0
        ap(f"- Avg pre_tokens: {avg_pre:,} | post_tokens: {avg_post:,} | " f"saved {saved:,} ({saved_pct:.1f}%)")
        ap(f"- Avg turns summarized: {turns_summ / max(samples, 1):.1f} | turns dropped (backstop): {turns_drop}")
    else:
        ap("- Token/turn economics unavailable (no pre/post token estimates in window).")

    # --- Fallback-avoidance impact ---
    # Use a bold label (not a "##"/"###" heading) so section parsers that
    # split on "## " (e.g. tests) keep this content inside the
    # "## Server-side compaction" section.
    ap("")
    ap("**Fallback-avoidance impact**")
    ap("")
    ap(f"- Compacted sessions that stayed local: {stayed_local} / {sessions_with_compaction}")
    ap(f"- Compacted sessions that still fell back: {fell_back} / {sessions_with_compaction}")
    if effective_warm is not None:
        ap(f"_Effective warm threshold (estimated fallback boundary): {effective_warm:,}_")
        if all_dry:
            ap(f"- Would-have-avoided fallbacks (dry-run, advisory): {would_have_avoided} (pre ≥ threshold → post < threshold)")
            ap(f"- Would-still-fallback (dry-run, stayed over threshold): {would_still_fallback}")
        else:
            ap(f"- Avoided fallbacks (live, pre ≥ threshold → post < threshold): {avoided}")
            if would_have_avoided or would_still_fallback:
                ap(f"- Would-have-avoided (remaining dry-run, advisory): {would_have_avoided}")
    else:
        ap("_Threshold-unaware impact estimate not available (no config thresholds in analysis)._")

    if churns:
        ap("")
        ap("Churn warnings")
        ap("")
        ap(f"_Compaction churn (> target rate per session/hour): {len(churns)}_")
        for e in churns:
            ap(f"- session={e.session or '?'} count={e.churn_count} rate={e.churn_rate}/h")

    # When the entire window was dry-run, clearly state it so the
    # estimates are not overstated.
    if all_dry and (would_have_avoided or avoided or would_still_fallback):
        ap("")
        ap("_Impact estimates in this window are hypothetical: no live dispatch change; " "the session history was not mutated._")


def _append_provider_context_skip_section(
    ap,
    summary: AnalysisResult,
    schedule: bucketing.SlotSchedule,
    mode_map: bucketing.ModeScheduleMap | None = None,
) -> None:
    """Append the ``## Provider context skips`` section to the report.

    ``routing_skip_provider_context`` lines (LP-0MVMBM1Y3001TPRT) are
    per-provider context-ceiling skips: the estimated prompt exceeded that
    remote entry's ``max_context_tokens``, so the entry was skipped for this
    request only (no cooldown, no failure-domain exclusion). They are the
    session-bearing explanation for chains that the session-less
    ``Fallback triggered`` lines cannot attribute, so they get their own
    breakdown instead of being folded into the local-skip table.

    Rendered only when the window carries such events. ``% of skips`` uses
    **all skip events** as its denominator (``routing_skip_local`` +
    provider-context skips), so the two tables stay comparable; the
    Standard/Low cells are category-relative like the other reason tables.
    """
    events = summary.provider_context_skip_events
    if not events:
        return
    local_skips = len(summary.routing_skip_events)
    total_skips = local_skips + len(events)
    by_provider: Counter = Counter()
    providers_by_bucket: dict[str, Counter] = {"fast": Counter(), "cheap": Counter()}
    limits_by_provider: dict[str, Counter] = {}
    types_by_provider: dict[str, Counter] = {}
    estimates: list[int] = []
    for ev in events:
        provider = ev.provider or UNKNOWN_LABEL
        by_provider[provider] += 1
        label = bucketing.bucket_label(ev.ts, schedule, mode_map)
        providers_by_bucket["cheap" if label == "cheap" else "fast"][provider] += 1
        if ev.limit is not None:
            limits_by_provider.setdefault(provider, Counter())[ev.limit] += 1
        types_by_provider.setdefault(provider, Counter())[
            ev.provider_type or UNKNOWN_LABEL
        ] += 1
        if ev.estimated_tokens is not None:
            estimates.append(ev.estimated_tokens)

    fast_total = sum(providers_by_bucket["fast"].values())
    cheap_total = sum(providers_by_bucket["cheap"].values())

    ap("")
    ap("## Provider context skips")
    ap("")
    ap("`routing_skip_provider_context` events: per-request **size** mismatches "
       "where the estimated prompt exceeded that remote entry's "
       "`max_context_tokens`. They are not provider failures (no cooldown, no "
       "failure-domain exclusion) and the entry stays eligible for smaller "
       "requests. Percentages are shares of **all skip events** "
       "(`routing_skip_local` + provider-context skips).")
    ap("")
    ap(f"- Provider context skips: **{len(events)}** "
       f"({_pct(len(events), total_skips):.1f}% of {total_skips} skip events: "
       f"{local_skips} `routing_skip_local` + {len(events)} provider-context)")
    if estimates:
        estimates.sort()
        ap(f"- Estimated prompt tokens that hit a ceiling: median "
           f"**{int(_percentile(estimates, 50))}**, p90 "
           f"**{int(_percentile(estimates, 90))}**, max **{estimates[-1]}** "
           f"({len(estimates)} of {len(events)} events carried an estimate)")
    no_limit = sum(1 for ev in events if ev.limit is None)
    if no_limit:
        ap(f"- **{no_limit}** event(s) carried no `limit=` field (older rotated "
           "logs): their ceiling is reported as `not logged`.")
    ap("")
    ap("| Provider | Type | Total | % of skips | Standard | Low | Ceiling (limit) |")
    ap("|---|---|---|---|---|---|---|")
    for provider, count in by_provider.most_common():
        fast = providers_by_bucket["fast"].get(provider, 0)
        cheap = providers_by_bucket["cheap"].get(provider, 0)
        types = ", ".join(
            t for t, _ in types_by_provider.get(provider, Counter()).most_common()
        ) or UNKNOWN_LABEL
        limits = limits_by_provider.get(provider, Counter())
        ceiling = ", ".join(f"{limit} ({n})" for limit, n in limits.most_common())
        if not ceiling:
            ceiling = "not logged"
        ap(f"| {provider} | {types} | {count} | {_pct(count, total_skips):.1f}% | "
           f"{fast} ({_pct(fast, fast_total):.1f}%) | "
           f"{cheap} ({_pct(cheap, cheap_total):.1f}%) | {ceiling} |")


def _append_residency_section(ap, summary: AnalysisResult) -> None:
    """Append the ``## Residency-aware admission`` section to the report.

    LP-0MVN1IQTF0037WTG AC5. Two questions the pre-change report could not
    answer:

    - **Resident vs evicted reuse.** `routing_resident_prefix` lines carry the
      *measured* reusable prefix (`n_past_actual`) next to the request estimate
      (`estimated_tokens`), so admission can be split into genuinely resident
      work (ratio at/above the configured threshold) versus evicted work (the
      session held no slot, or held one whose prefix had been replaced). The
      2026-10-24 baseline — median reuse 15.6 % for prompts >20k tokens — is
      exactly this split, and it is invisible in the predicted
      `cached_ratio` figures.
    - **Slot-owner churn.** Which sessions owned the slot at decision time.
      A session whose `slot_owner_session` changes between decisions lost its
      resident prefix to another tenant; counting distinct owners per session
      per hour is the churn signal behind the 27-sessions-through-2-slots
      observation.

    Also lists post-acceptance evictions (`local_eviction`) by reason so a
    regression in reclaim behaviour (dead sessions gating the pool) shows up
    as data rather than as a client-visible stall.

    **Measurement provenance (LP-0MVT2QHMU0008F2V AC4).** The pre-change line
    could only say `reuse_ratio=none`, which made "no slot to measure", "no
    prior measurement for the pair" and "capture switched off" look identical
    — the 2026-10-27 window logged 3,607 decisions with 0 measured and the AC4
    reuse rule could never fire. The additive `measurement=` field
    (`measured` / `unavailable:<reason>`, closed vocabulary from
    LP-0MVT2Q1SD009JLKD) is now parsed onto `LogEvent.measurement` and this
    section reports:

    - the measured / unmeasured decision split (unchanged line);
    - a per-reason **Unmeasured reason** table, counted with
      `Counter(ev.measurement or "unrecorded")` over unmeasured decisions, so
      each cause gets its own count and remedy (a line predating the field
      counts as `unrecorded`);
    - an explicit **all-unmeasured finding** when `measured == 0` and there
      are residency decisions — "decisions logged but all unmeasured" is a
      broken measurement ladder, never a quiet window.

    **Downstream handoff (LP-0MVQ4X1S30034BQ1 classifier).** The same counts are
    exposed machine-readably by `summary_to_json` as the additive keys
    `residency_measured_decisions` (int) and
    `residency_unmeasured_reasons` (`{reason: count}`; reasons are the raw
    `measurement=` values, `unrecorded` for old lines). Both are computed by
    `_residency_measurement_breakdown`, so the report and the JSON can never
    disagree. No existing key changes meaning or value.
    """
    residency_events = list(getattr(summary, "residency_events", []) or [])
    eviction_events = list(getattr(summary, "eviction_events", []) or [])
    after_acceptance = list(
        getattr(summary, "eviction_after_acceptance_events", []) or []
    )
    if not residency_events and not eviction_events and not after_acceptance:
        return

    measured = [ev for ev in residency_events if ev.reuse_ratio is not None]
    measured_count, unmeasured_reasons = _residency_measurement_breakdown(summary)
    unmeasured_count = len(residency_events) - measured_count
    resident = [ev for ev in measured if ev.decision == "admit"]
    evicted = [
        ev
        for ev in measured
        if ev.decision == "resident_prefix_insufficient"
    ]
    no_slot = [
        ev
        for ev in residency_events
        if ev.reuse_ratio is None
        and ev.decision == "resident_prefix_insufficient"
    ]
    tenant_denials = [ev for ev in residency_events if ev.decision == "tenant_limit"]

    ap("")
    ap("## Residency-aware admission")
    ap("")
    ap("`routing_resident_prefix` decisions carry the **measured** reusable "
       "prefix (`n_past_actual`) next to the request estimate, so resident and "
       "evicted reuse are separable — the predicted `cached_ratio` cannot do "
       "this under contention.")
    ap("")
    ap(f"- Residency decisions: **{len(residency_events)}** "
       f"(measured ratio: {len(measured)}, no measurement: "
       f"{len(residency_events) - len(measured)})")
    if unmeasured_count and not measured_count:
        # The exact 3607/0 production condition (LP-0MVRZXPH70025ZNR): a bare
        # "measured ratio: 0" reads as a quiet window. Say it as a finding.
        dominant, dominant_count = unmeasured_reasons.most_common(1)[0]
        ap(f"- **Finding: all {unmeasured_count} residency decisions in this "
           f"window are unmeasured** (dominant reason: `{dominant}`, "
           f"{dominant_count} of {unmeasured_count}). The measurement ladder "
           "is not emitting a numeric prefix — this is a defect signal, not a "
           "quiet window.")
    ap(f"- Resident admissions (ratio at/above threshold): **{len(resident)}**")
    ap(f"- Evicted denials (`resident_prefix_insufficient`): **{len(evicted)}** "
       f"with a measured prefix, **{len(no_slot)}** with no slot at all")
    ap(f"- Tenant-limit denials (`tenant_limit`): **{len(tenant_denials)}**")
    if eviction_events:
        ap(f"- Post-acceptance evictions (`local_eviction`): "
           f"**{len(eviction_events)}**")
    if unmeasured_count:
        # Per-reason breakdown (LP-0MVT2QHMU0008F2V AC4): "unmeasurable" is
        # three different operator problems; each gets its own count.
        ap("")
        ap("| Unmeasured reason | Decisions | Share |")
        ap("|---|---|---|")
        for reason, count in unmeasured_reasons.most_common():
            ap(f"| `{reason}` | {count} | "
               f"{_pct(count, unmeasured_count):.1f}% |")

    if measured:
        def _ratio_stats(events) -> str:
            ratios = sorted(ev.reuse_ratio for ev in events)
            if not ratios:
                return "none"
            return (
                f"median {_percentile(ratios, 50) * 100:.1f}%, "
                f"p10 {_percentile(ratios, 10) * 100:.1f}%, "
                f"max {ratios[-1] * 100:.1f}%"
            )

        ap("")
        ap("| Class | Decisions | Reuse ratio | Est. prompt tokens | Median new tokens |")
        ap("|---|---|---|---|---|")
        for label, events in (("Resident (admitted)", resident), ("Evicted (denied)", evicted)):
            if not events:
                continue
            estimates = [
                ev.estimated_tokens for ev in events if ev.estimated_tokens
            ]
            new_tokens = sorted(max(0, ev.estimated_tokens - ev.n_past_actual)
                                for ev in events
                                if ev.estimated_tokens and ev.n_past_actual is not None)
            ap(f"| {label} | {len(events)} | {_ratio_stats(events)} | "
               f"{int(_percentile(estimates, 50)) if estimates else '-'} | "
               f"{int(_percentile(new_tokens, 50)) if new_tokens else '-'} |")

    # Slot-pin provenance (LP-0MXHNC12Y0028IQ7): the field LP-0MXHNBJYD008YTRO
    # added so a window can say whether the measurement read a slot the request
    # actually owns. Reported over the measured population, and stated as
    # *absent* — not as zero — when the window came from a process predating
    # the field.
    if measured:
        pinned, unpinned, unrecorded = _slot_pin_breakdown(summary)
        ap("")
        if pinned or unpinned:
            suffix = "" if not unrecorded else f" / {unrecorded} unrecorded"
            ap(f"- Slot pin (`id_slot_pinned=`) on measured decisions: "
               f"**{pinned}** pinned / **{unpinned}** unpinned{suffix}")
            ap("  A pinned decision addressed the session's owned candidate "
               "slot; an unpinned one fell back to the unpinned dispatch, so "
               "its `n_past_actual` describes a slot the request did not own.")
        else:
            ap("- Slot pin (`id_slot_pinned=`) not recorded on any measured "
               f"decision in this window ({len(measured)} measured). The "
               "field is emitted by the pinning fix (LP-0MXHNBJYD008YTRO); a "
               "window from a process started before that deploy cannot "
               "separate pinned from unpinned reuse, so it is unrecorded "
               "here rather than reported as zero pinned.")

    # Slot-owner churn per session: distinct owners seen across decisions.
    owners_by_session: dict[str, set] = {}
    decisions_by_session: Counter = Counter()
    for ev in residency_events:
        if not ev.session:
            continue
        decisions_by_session[ev.session] += 1
        if ev.slot_owner_session and ev.slot_owner_session != "none":
            owners_by_session.setdefault(ev.session, set()).add(ev.slot_owner_session)
    churned = {
        session: owners
        for session, owners in owners_by_session.items()
        if len(owners) > 1
    }
    ap("")
    ap(f"- Sessions whose slot owner changed between decisions "
       f"(slot churn): **{len(churned)}** of "
       f"{len(decisions_by_session)} session(s) making residency decisions")
    if churned:
        ap("")
        ap("| Session | Decisions | Slot owners seen |")
        ap("|---|---|---|")
        for session, owners in sorted(
            churned.items(), key=lambda kv: -len(kv[1])
        )[:10]:
            names = ", ".join(sorted(owners)[:5])
            if len(owners) > 5:
                names += f", … (+{len(owners) - 5})"
            ap(f"| {session[:8]} | {decisions_by_session[session]} | {names} |")

    if after_acceptance:
        # LP-0MVN4LCQJ0034S5S AC3: the counter, its per-reason breakdown and
        # the alert threshold, inline. This is a defect signal — any count for
        # within-budget prompts is an alert, not a trend to watch.
        by_reason = Counter(ev.reason or UNKNOWN_LABEL for ev in after_acceptance)
        ap("")
        ap(f"- **Post-acceptance evictions, ERROR "
           f"(`local_eviction_after_acceptance`): "
           f"{len(after_acceptance)}**")
        ap("  | Reason | Count | Share |")
        ap("  |---|---|---|")
        for reason, count in by_reason.most_common():
            ap(f"  | {reason} | {count} | "
               f"{_pct(count, len(after_acceptance)):.1f}% |")
        ap("")
        ap("  **Alert threshold: >0.** An accepted local dispatch evicted before "
           "its first byte is a defect in the budget/pricing model for that "
           "prompt band — file a critical `test-failure` work item via the "
           "triage path (see the skill's triage rule), do not treat it as "
           "expected churn.")

    if eviction_events:
        reasons = Counter(ev.reason or UNKNOWN_LABEL for ev in eviction_events)
        snapshots = sum(1 for ev in eviction_events if ev.snapshot_planned)
        ap("")
        ap("| Eviction reason | Count | Share | Snapshot saved |")
        ap("|---|---|---|---|")
        for reason, count in reasons.most_common():
            ap(f"| {reason} | {count} | "
               f"{_pct(count, len(eviction_events)):.1f}% | "
               f"{snapshots} |")


#: Admission-guard reasons that refuse a *within-token-budget* prompt on
#: prompt-eval ETA/deadline grounds (parent AC9). ``prefill_budget_exceeded``
#: (token budget) and ``resident_prefix_insufficient`` (a routing skip, not an
#: admission-guard verdict) are deliberately outside this population.
WITHIN_BUDGET_ETA_DEADLINE_REASONS = frozenset(
    {
        "eta_exceeds_budget",
        "prefill_eta_exceeds_deadline",
        "eta_exceeds_budget_direct",
        "prefill_eta_exceeds_safety_budget",
    }
)


def _within_budget_refusal_events(summary: AnalysisResult) -> list:
    """The within-budget ETA/deadline refusal population, as events.

    ``local_admission_guard decision=reject`` records whose reason is in
    :data:`WITHIN_BUDGET_ETA_DEADLINE_REASONS` — the prompt-eval ETA/deadline
    checks (``eta_exceeds_budget``, ``prefill_eta_exceeds_deadline``,
    ``eta_exceeds_budget_direct``, ``prefill_eta_exceeds_safety_budget``) —
    sourced from the existing guard fields. Token-budget refusals
    (``prefill_budget_exceeded``) are excluded, and ``tenant_limit`` /
    ``large_context_bypass`` are different counters entirely. The single
    population every within-budget figure (total, decomposition, correlation)
    reads, so none can drift from the published total.
    """
    return [
        e
        for e in getattr(summary, "local_admission_events", []) or []
        if getattr(e, "decision", None) == "reject"
        and (getattr(e, "reason", None) or "") in WITHIN_BUDGET_ETA_DEADLINE_REASONS
    ]


def _within_budget_eta_deadline_refusals(summary: AnalysisResult) -> int:
    """Within-budget ETA/deadline admission-guard refusals in the window.

    The population is :func:`_within_budget_refusal_events`; the decomposition
    and correlation read the same events, never a re-derivation.
    """
    return len(_within_budget_refusal_events(summary))


#: Closed vocabulary of driving terms the within-budget correlation finding
#: must choose from (LP-0MXBETWJE003WR8U, parent LP-0MX5CN1ST00631Q7 AC2): the
#: rise is driven by either the prompt's own prefill ETA, the occupancy hold of
#: an in-flight prefill, or the predicted-vs-measured pricing ratio. The order
#: is also the tie-break priority — the occupancy hold first (the term the
#: parent's evidence identifies as binding on the direct free-slot path), the
#: own prefill ETA second (the other projection component), and the pricing
#: ratio last (a pricing-basis property rather than a projection component).
WITHIN_BUDGET_DRIVING_TERMS: tuple[str, ...] = (
    "occupancy_hold",
    "own_prefill_eta",
    "predicted_vs_measured_ratio",
)


def _guard_field_float(event, field: str) -> float | None:
    """A numeric guard field as ``float``, ``None`` when absent/unparseable.

    The guard's numeric fields are stored as strings by the parser (they stay
    ``None`` on pre-change lines); this is the single conversion point for the
    decomposition/correlation, never a fabricated default.
    """
    raw = getattr(event, field, None)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _within_budget_eta_deadline_decomposition(
    summary: AnalysisResult,
) -> dict[str, int]:
    """Per-reason counts of the within-budget ETA/deadline refusal population.

    LP-0MXBETWJE003WR8U (parent LP-0MX5CN1ST00631Q7 AC1): every member of
    :data:`WITHIN_BUDGET_ETA_DEADLINE_REASONS` is keyed — an explicit ``0`` on
    a quiet window, never a missing key — derived from
    ``summary.local_admission_events``, never hard-coded, and
    ``sum(decomposition.values())`` equals
    :func:`_within_budget_eta_deadline_refusals` for every population.
    """
    counts = {reason: 0 for reason in sorted(WITHIN_BUDGET_ETA_DEADLINE_REASONS)}
    for event in _within_budget_refusal_events(summary):
        counts[getattr(event, "reason", None) or ""] += 1
    return counts


def _within_budget_correlation(
    summary: AnalysisResult,
    *,
    measured_ratio_share: float | None,
    measured_ratio_share_measurable: float | None,
) -> dict:
    """Window-vs-baseline correlation of the within-budget refusal rise.

    LP-0MXBETWJE003WR8U (parent LP-0MX5CN1ST00631Q7 AC2): compares the window
    with the frozen baseline on the decision path (``free_slot``), the
    occupancy term (``eta_occupancy_s`` / ``occupant_hold_s``), the governing
    bound (``bound_s`` vs ``deadline_budget_s``) and the pricing basis
    (``predicted`` vs ``measured``, ``eta_pricing_ratio``), and names the
    driving term — one of :data:`WITHIN_BUDGET_DRIVING_TERMS` — in a finding
    sentence. The measured-basis shares are the explicit limitation of any
    conclusion drawn from the pricing-basis dimension (parent AC4's 1.84 % /
    8.58 % figures are the post-deploy window's values of these two shares).
    The baseline side is the frozen
    :data:`residency_baseline.WITHIN_BUDGET_CORRELATION_BASELINE`; dimensions
    the baseline window never recorded stay ``recorded: False`` rather than
    being fabricated into a comparison.
    """
    events = _within_budget_refusal_events(summary)
    total = len(events)

    def _share(predicate) -> float | None:
        if not total:
            return None
        return sum(1 for e in events if predicate(e)) / total

    def _mean(values: list) -> float | None:
        present = [v for v in values if v is not None]
        return (sum(present) / len(present)) if present else None

    etas = [_guard_field_float(e, "eta_prefill_s") for e in events]
    occupancies = [_guard_field_float(e, "eta_occupancy_s") for e in events]
    holds = [_guard_field_float(e, "occupant_hold_s") for e in events]
    bounds = [_guard_field_float(e, "bound_s") for e in events]
    deadline_budgets = [
        _guard_field_float(e, "deadline_budget_s") for e in events
    ]
    ratios = [_guard_field_float(e, "eta_pricing_ratio") for e in events]

    def _occupancy_dominant(index: int) -> bool:
        occ, eta = occupancies[index], etas[index]
        return occ is not None and eta is not None and occ > eta

    def _own_prefill_dominant(index: int) -> bool:
        occ, eta = occupancies[index], etas[index]
        return occ is not None and eta is not None and eta > occ and eta > 0.0

    def _fully_cold_predicted(index: int) -> bool:
        return (
            getattr(events[index], "eta_pricing_basis", None) == "predicted"
            and ratios[index] is not None
            and ratios[index] == 0.0
        )

    def _count(predicate) -> int:
        return sum(1 for i in range(total) if predicate(i))

    decision_path = {
        "free_slot_share": _share(
            lambda e: getattr(e, "free_slot", None) == "true"
        ),
        "queued_share": _share(
            lambda e: getattr(e, "free_slot", None) == "false"
        ),
        "unknown_share": _share(
            lambda e: getattr(e, "free_slot", None) not in ("true", "false")
        ),
    }
    occupancy_term = {
        "eta_occupancy_s_mean": _mean(occupancies),
        "occupant_hold_s_mean": _mean(holds),
        "occupancy_dominant_share": (
            (_count(_occupancy_dominant) / total) if total else None
        ),
        "own_prefill_dominant_share": (
            (_count(_own_prefill_dominant) / total) if total else None
        ),
        "zero_occupancy_share": _share(
            lambda e: _guard_field_float(e, "eta_occupancy_s") == 0.0
        ),
    }
    governing_bound = {
        "queue_bound_governs_share": (
            (_count(lambda i: (
                bounds[i] is not None
                and deadline_budgets[i] is not None
                and bounds[i] < deadline_budgets[i]
            )) / total) if total else None
        ),
        "bound_s_mean": _mean(bounds),
        "deadline_budget_s_mean": _mean(deadline_budgets),
        "gate_occupancy_zero_share": _share(
            lambda e: getattr(e, "gate_occupancy", None) == 0
        ),
    }
    pricing_basis = {
        "predicted_share": _share(
            lambda e: getattr(e, "eta_pricing_basis", None) == "predicted"
        ),
        "measured_share": _share(
            lambda e: getattr(e, "eta_pricing_basis", None) == "measured"
        ),
        "unknown_share": _share(
            lambda e: getattr(e, "eta_pricing_basis", None)
            not in ("predicted", "measured")
        ),
    }
    pricing_ratio = {
        "eta_pricing_ratio_mean": _mean(ratios),
        "fully_cold_predicted_share": (
            (_count(_fully_cold_predicted) / total) if total else None
        ),
    }

    window_side = {
        "decision_path": decision_path,
        "occupancy_term": occupancy_term,
        "governing_bound": governing_bound,
        "pricing_basis": pricing_basis,
        "pricing_ratio": pricing_ratio,
    }
    baseline_side = residency_baseline.WITHIN_BUDGET_CORRELATION_BASELINE
    correlation = {
        dimension: {
            "window": window_side[dimension],
            "baseline": baseline_side[dimension],
        }
        for dimension in (
            "decision_path",
            "occupancy_term",
            "governing_bound",
            "pricing_basis",
            "pricing_ratio",
        )
    }

    # The driving term: the candidate term with the largest share of refusals,
    # ties broken by :data:`WITHIN_BUDGET_DRIVING_TERMS` priority. A term with
    # no measurable evidence (``None``) or no refusals at all never drives.
    term_shares = {
        "occupancy_hold": occupancy_term["occupancy_dominant_share"],
        "own_prefill_eta": occupancy_term["own_prefill_dominant_share"],
        "predicted_vs_measured_ratio": pricing_ratio[
            "fully_cold_predicted_share"
        ],
    }
    driving_term = None
    if total:
        ranked = sorted(
            (
                (term, term_shares[term])
                for term in WITHIN_BUDGET_DRIVING_TERMS
                if term_shares[term] is not None
            ),
            key=lambda item: (-item[1], WITHIN_BUDGET_DRIVING_TERMS.index(item[0])),
        )
        if ranked and ranked[0][1] > 0.0:
            driving_term = ranked[0][0]

    def _pct(share: float | None) -> str:
        return "n/a" if share is None else f"{share * 100:.1f} %"

    if driving_term == "occupancy_hold":
        finding = (
            "The rise in within-budget ETA/deadline refusals is driven by the "
            "occupancy hold: "
            f"{_pct(occupancy_term['occupancy_dominant_share'])} of refusals "
            "carry an occupancy term above the prompt's own prefill ETA "
            f"(mean occupant hold "
            f"{_wc_seconds(occupancy_term['occupant_hold_s_mean'])}), on a "
            f"decision path that is "
            f"{_pct(decision_path['free_slot_share'])} free-slot and "
            f"{_pct(pricing_basis['predicted_share'])} predicted-priced."
        )
    elif driving_term == "own_prefill_eta":
        finding = (
            "The rise in within-budget ETA/deadline refusals is driven by the "
            "prompt's own prefill ETA: "
            f"{_pct(occupancy_term['own_prefill_dominant_share'])} of refusals "
            "carry an own-prefill ETA above the occupancy term (mean own "
            f"prefill ETA "
            f"{_wc_seconds(_mean(etas))})."
        )
    elif driving_term == "predicted_vs_measured_ratio":
        finding = (
            "The rise in within-budget ETA/deadline refusals is driven by the "
            "predicted-vs-measured pricing ratio: "
            f"{_pct(pricing_ratio['fully_cold_predicted_share'])} of refusals "
            "were priced from the predicted basis at a fully cold ratio "
            "(0.0000), so the ETA overprices work a measured resident prefix "
            "would have admitted."
        )
    else:
        finding = (
            "No driving term could be attributed: the window has no "
            "within-budget ETA/deadline refusals, or no refusal carries the "
            "occupancy / pricing evidence the correlation needs."
        )
    correlation["driving_term"] = driving_term
    correlation["finding"] = finding

    # Parent AC4's limitation: the pricing-basis comparison is only as good as
    # the measured-basis share of residency decisions — reported as an explicit
    # limitation of the conclusion, never folded silently into the finding.
    if measured_ratio_share is None or measured_ratio_share_measurable is None:
        limitation = (
            "No residency decisions in this window carried a measurable reuse "
            "ratio, so the pricing-basis dimension cannot be corroborated "
            "against measured residency at all."
        )
    else:
        limitation = (
            f"Only {measured_ratio_share * 100:.2f}% of residency "
            f"decisions in this window carried a measured reuse ratio "
            f"({measured_ratio_share_measurable * 100:.2f}% of "
            "measurable ones), so the pricing-basis comparison rests "
            "overwhelmingly on predicted pricing — any conclusion about "
            "predicted-vs-measured mispricing is bounded by this measurement "
            "coverage."
        )
    correlation["limitation"] = limitation
    return correlation


def _local_tokens_processed(summary: AnalysisResult) -> tuple[int, int]:
    """Measured local (input, output) tokens via the by-provider attribution.

    Reuses ``summary.token_by_model`` — the same per-(provider, model)
    attribution the ``## Total tokens`` by-model table renders
    (LP-0MVMHNVKT003PRIK) — summed over the ``provider="local"`` row. No
    second computation of token totals; a window with no local stream has no
    local row and contributes ``(0, 0)``.
    """
    inp = out = 0
    for (provider, _model), (inp_n, out_n, _total) in summary.token_by_model.items():
        if provider == "local":
            inp += inp_n
            out += out_n
    return inp, out


def _dominant_cause_sentence(dominant: dict | None) -> str:
    """Render the one-sentence dominant-cause + disposition summary."""
    if not dominant:
        return ""
    residual_label = {
        "stale_view": "`stale_view`",
        "no_prior_measurement": "`no_prior_measurement`",
        "no_slot": "`no_slot`",
    }.get(dominant["residual"], dominant["residual"])
    share = dominant.get("share")
    share_text = (
        f", {share * 100:.1f} % of unmeasured decisions"
        if share is not None
        else ""
    )
    status = dominant["disposition"]
    linked = dominant.get("linked_work_item")
    detail = dominant.get("disposition_detail") or ""
    if status == "fixed":
        disposition = "**fixed**"
        if linked:
            disposition += f" in {linked}"
    elif status == "accepted":
        disposition = "**accepted**"
    else:
        disposition = f"**linked work item** {linked}"
    if detail:
        disposition += f" — {detail}"
    return (
        f"**Dominant residual cause:** `{dominant['cause']}` in "
        f"{residual_label} ({dominant['decisions']:,} "
        f"decision(s){share_text}) — {disposition}."
    )


def _residency_attribution_metrics(summary: AnalysisResult) -> dict:
    """Attribution breakdowns built from the classifier over the window.

    LP-0MXBECOW0007Q1PJ: every figure reuses the existing computation path —
    the observations come from the same unmeasured-event selection
    ``_residency_measurement_breakdown`` counts, the classes and age bands
    come from :mod:`attribute_residency_residuals`, and the no-slot causes
    from ``_no_slot_cause_breakdown``. Never a second, divergent definition.
    """
    _measured, unmeasured_reasons = _residency_measurement_breakdown(summary)
    unmeasured_pairs = list(_unmeasured_residency_events(summary))
    raw_lines = list(
        getattr(summary, "residency_attribution_lines", None) or []
    )
    evidence = (
        residency_attribution.collect_evidence(raw_lines)
        if raw_lines
        else residency_attribution.empty_evidence()
    )
    # The observations are exactly the events the per-reason breakdown counts,
    # so the per-class counts always reconcile with it (and a summary built
    # without raw lines still classifies its decisions, never dropping them).
    evidence["stale_observations"] = [
        residency_attribution.stale_observation(
            ev.ts, ev.session or "", getattr(ev, "raw", None)
        )
        for ev, reason in unmeasured_pairs
        if reason == "unavailable:stale_view"
    ]
    evidence["no_prior_observations"] = [
        residency_attribution.no_prior_observation(ev.ts, ev.session or "")
        for ev, reason in unmeasured_pairs
        if reason == "unavailable:no_prior_measurement"
    ]
    attributed = residency_attribution.attribute_evidence(
        evidence, summary.window_start, summary.window_end
    )

    stale_total = int(unmeasured_reasons.get("unavailable:stale_view", 0))
    no_prior_total = int(
        unmeasured_reasons.get("unavailable:no_prior_measurement", 0)
    )

    stale_by_class = {
        cls: {
            "decisions": int(
                attributed["stale_view"]["by_class"].get(cls, 0)
            ),
            "share": (
                attributed["stale_view"]["by_class"].get(cls, 0) / stale_total
                if stale_total
                else None
            ),
        }
        for cls in residency_attribution.STALE_VIEW_CLASSES
    }
    stale_by_age_band = {
        band: int(attributed["stale_view"]["by_age_band"].get(band, 0))
        for band in residency_attribution.STALE_VIEW_AGE_BANDS
    }
    stale_by_refresh_outcome = {
        outcome: int(
            attributed["stale_view"]["by_refresh_outcome"].get(outcome, 0)
        )
        for outcome in residency_attribution.STALE_VIEW_REFRESH_OUTCOMES
    }
    by_session = attributed["no_prior"].get("by_session", {})
    no_prior_by_class = {}
    for cls in residency_attribution.NO_PRIOR_CLASSES:
        decisions = int(attributed["no_prior"]["by_class"].get(cls, 0))
        sessions = sum(
            1
            for class_counts in by_session.values()
            if class_counts.get(cls, 0) > 0
        )
        no_prior_by_class[cls] = {
            "sessions": sessions,
            "decisions": decisions,
            "share": (
                decisions / no_prior_total if no_prior_total else None
            ),
        }

    stale_attribution = {
        "decisions": stale_total,
        "zero": stale_total == 0,
        "by_class": stale_by_class,
        "by_age_band": stale_by_age_band,
        "by_refresh_outcome": stale_by_refresh_outcome,
    }
    no_prior_attribution = {
        "decisions": no_prior_total,
        "sessions": int(attributed["no_prior"].get("sessions", 0)),
        "zero": no_prior_total == 0,
        "by_class": no_prior_by_class,
    }

    # Dominant residual cause across the three residual targets: stale_view
    # classes, no_prior classes and the no_slot cause split. Every candidate
    # count comes from its single existing computation.
    _, no_slot_counts, no_slot_unrecorded = _no_slot_cause_breakdown(summary)
    candidates: list[tuple[int, str, str, residency_baseline.CauseDisposition]] = []
    for cls in residency_attribution.STALE_VIEW_CLASSES:
        count = stale_by_class[cls]["decisions"]
        if count:
            candidates.append(
                (
                    count,
                    "stale_view",
                    cls,
                    residency_baseline.STALE_VIEW_DISPOSITIONS[cls],
                )
            )
    for cls in residency_attribution.NO_PRIOR_CLASSES:
        count = no_prior_by_class[cls]["decisions"]
        if count:
            candidates.append(
                (
                    count,
                    "no_prior_measurement",
                    cls,
                    residency_baseline.NO_PRIOR_DISPOSITIONS[cls],
                )
            )
    for cause in residency_baseline.NO_SLOT_CAUSE_VOCABULARY:
        count = int(no_slot_counts.get(cause, 0))
        if count:
            candidates.append(
                (
                    count,
                    "no_slot",
                    cause,
                    residency_baseline.NO_SLOT_DISPOSITIONS[cause],
                )
            )
    if no_slot_unrecorded:
        candidates.append(
            (
                no_slot_unrecorded,
                "no_slot",
                "unrecorded",
                residency_baseline.NO_SLOT_DISPOSITIONS["unrecorded"],
            )
        )

    total_unmeasured = sum(unmeasured_reasons.values())
    dominant = None
    if candidates:
        count, residual, cause, disposition = max(
            candidates, key=lambda item: item[0]
        )
        dominant = {
            "residual": residual,
            "cause": cause,
            "decisions": count,
            "share": (count / total_unmeasured) if total_unmeasured else None,
            "disposition": disposition.status,
            "disposition_detail": disposition.detail,
            "linked_work_item": disposition.work_item,
        }
        dominant["sentence"] = _dominant_cause_sentence(dominant)
    return {
        "stale_view_attribution": stale_attribution,
        "no_prior_attribution": no_prior_attribution,
        "dominant_residual_cause": dominant,
    }


def _residency_effectiveness_metrics(summary: AnalysisResult) -> dict:
    """Window-side values for every AC9 retention field.

    The single computation shared by the rendered
    ``## Residency retention effectiveness`` section and the additive
    ``residency_effectiveness`` ``summary_to_json`` block, so the two views
    can never disagree (parent AC9, LP-0MW3GL0HY000SOMZ). Every figure reuses
    an existing computation — ``_residency_measurement_breakdown``,
    ``_wasted_prefill_tokens``, the routing-skip reason counts, the
    by-provider token attribution and ``aggregation.gpu_busy_pct`` — nothing
    is recomputed a second way.
    """
    residency_events = list(getattr(summary, "residency_events", []) or [])
    measured, unmeasured_reasons = _residency_measurement_breakdown(summary)
    total_decisions = len(residency_events)
    # No-slot attribution (LP-0MXHNB0N2002WBOT AC1/AC3): how many decisions
    # could not be measured because the session held no slot, split by the
    # acquisition outcome. Shares are over the *attributed* decisions (every
    # new line carries a cause); a legacy line without the field is reported
    # separately by the renderer and never fabricates a cause.
    _, no_slot_counts, _ = _no_slot_cause_breakdown(summary)
    no_slot_causes = {
        cause: int(no_slot_counts.get(cause, 0))
        for cause in residency_baseline.NO_SLOT_CAUSE_VOCABULARY
    }
    no_slot_attributed = sum(no_slot_causes.values())
    if no_slot_attributed:
        no_slot_cause_shares = {
            cause: no_slot_causes[cause] / no_slot_attributed
            for cause in residency_baseline.NO_SLOT_CAUSE_VOCABULARY
        }
        slot_pool_exhaustion_share = no_slot_cause_shares["pool_exhausted"]
    else:
        # A window with no attributed no-slot decision reports ``none`` rather
        # than omitting the keys, so a quiet window stays auditable.
        no_slot_causes = None
        no_slot_cause_shares = None
        slot_pool_exhaustion_share = None
    # AC4(a) gate denominator (LP-0MVZ9U8E7007AXPL, producer decision
    # 2026-12-02): decisions with nothing to measure are excluded — no slot, or
    # no prior measurement to reuse. Every other unmeasured reason is a defect
    # on a decision that could have been measured, so it stays in the count.
    unmeasurable = sum(
        count
        for reason, count in unmeasured_reasons.items()
        if reason in residency_baseline.UNMEASURABLE_DECISION_REASONS
    )
    measurable = total_decisions - unmeasurable
    measured_share_measurable = (measured / measurable) if measurable else None
    evictions = list(
        getattr(summary, "eviction_after_acceptance_events", []) or []
    )
    # Slot-pin split of the measured population (LP-0MXHNC12Y0028IQ7).
    slot_pin = _slot_pin_breakdown(summary)
    slot_pinned_admits = sum(
        1
        for e in residency_events
        if getattr(e, "decision", None) == "admit"
        and getattr(e, "id_slot_pinned", None) is True
    )
    slot_unpinned_admits = sum(
        1
        for e in residency_events
        if getattr(e, "decision", None) == "admit"
        and getattr(e, "id_slot_pinned", None) is False
    )
    local_in, local_out = _local_tokens_processed(summary)
    return {
        "measured_ratio_share": (
            (measured / total_decisions) if total_decisions else None
        ),
        "residency_decisions": total_decisions,
        "measured_decisions": measured,
        "measurable_decisions": measurable,
        "unmeasurable_decisions": unmeasurable,
        "unmeasured_reasons": dict(unmeasured_reasons),
        "measured_ratio_share_measurable": measured_share_measurable,
        "measured_ratio_gate": residency_baseline.MEASURED_RATIO_GATE,
        "measured_ratio_gate_met": (
            None
            if measured_share_measurable is None
            else measured_share_measurable >= residency_baseline.MEASURED_RATIO_GATE
        ),
        "resident_admits": sum(
            1 for e in residency_events if getattr(e, "decision", None) == "admit"
        ),
        "evicted_denials": sum(
            1
            for e in residency_events
            if getattr(e, "decision", None) == "resident_prefix_insufficient"
        ),
        "post_acceptance_evictions": len(evictions),
        "post_acceptance_evictions_by_reason": dict(
            Counter(ev.reason or UNKNOWN_LABEL for ev in evictions)
        ),
        "within_budget_refusals": _within_budget_eta_deadline_refusals(summary),
        # Per-reason decomposition and window-vs-baseline correlation
        # (LP-0MXBETWJE003WR8U, parent LP-0MX5CN1ST00631Q7 AC1/AC2/AC4):
        # additive keys, derived from the same refusal population as
        # ``within_budget_refusals`` above; no existing key changes.
        "within_budget_decomposition_by_reason": (
            _within_budget_eta_deadline_decomposition(summary)
        ),
        "within_budget_correlation": _within_budget_correlation(
            summary,
            measured_ratio_share=(
                (measured / total_decisions) if total_decisions else None
            ),
            measured_ratio_share_measurable=measured_share_measurable,
        ),
        "resident_prefix_insufficient_skips": int(
            summary.routing_skip_reason_counts.get(
                "resident_prefix_insufficient", 0
            )
        ),
        "wasted_prefill_tokens": _wasted_prefill_tokens(summary),
        "local_tokens_processed": local_in + local_out,
        "local_input_tokens": local_in,
        "local_output_tokens": local_out,
        "gpu_busy_share": aggregation.gpu_busy_pct(summary.gpu_busy),
        # No-slot acquisition-outcome attribution (LP-0MXHNB0N2002WBOT AC1/AC3):
        # additive keys, absent-before-the-field is ``None`` rather than a
        # missing key or a fabricated cause. No existing key changes.
        "no_slot_causes": no_slot_causes,
        "no_slot_cause_shares": no_slot_cause_shares,
        "slot_pool_exhaustion_share": slot_pool_exhaustion_share,
        # Residual attribution (LP-0MXBECOW0007Q1PJ): additive keys carrying
        # the classifier's per-class breakdowns and the dominant-cause
        # disposition; the renderer reads the same dict.
        **_residency_attribution_metrics(summary),
        # Slot-pin provenance (LP-0MXHNC12Y0028IQ7, field emitted by
        # LP-0MXHNBJYD008YTRO AC4): additive keys splitting the *measured*
        # reuse population by whether the dispatch addressed the session's
        # owned slot. ``None`` when the window has no measured decision; a
        # pre-deploy window therefore reads ``None`` (unrecorded) rather than
        # a fabricated ``0 pinned``. Admits are split too because the
        # re-measurement turns on whether admitted reuse came from a pinned
        # measurement. No existing key changes.
        "slot_pinned_measured_decisions": slot_pin[0],
        "slot_unpinned_measured_decisions": slot_pin[1],
        "slot_pin_unrecorded_measured_decisions": slot_pin[2],
        "slot_pinned_admits": slot_pinned_admits,
        "slot_unpinned_admits": slot_unpinned_admits,
    }


def _residency_effectiveness_json(summary: AnalysisResult) -> dict:
    """Additive ``residency_effectiveness`` ``summary_to_json`` block.

    Carries the same window figures the rendered section shows plus the frozen
    ``baseline`` block, so the follow-up measurement item
    (LP-0MVZ9U8E7007AXPL) compares windows without parsing Markdown. Every
    key is new — no pre-change ``summary_to_json`` key is renamed, removed or
    retyped (asserted by ``test_summary_json_key_set_is_additive``).
    """
    return {
        **_residency_effectiveness_metrics(summary),
        "baseline": dict(residency_baseline.BASELINE_VALUES),
    }


def _measured_ratio_gate_block(metrics: dict) -> str:
    """Render the AC4(a) measurement-coverage gate (LP-0MVZ9U8E7007AXPL).

    The gate is judged over **measurable** decisions only (producer decision
    2026-12-02): a decision with no slot at all, or with no prior measurement to
    reuse, had nothing that could have been measured. The all-decisions share
    is reported beside it as context and is never gated, so a window can be
    judged on the confirmed denominator without recomputation — and a silent
    re-basing is impossible because both denominators are always printed.
    """
    measured = metrics["measured_decisions"]
    measurable = metrics["measurable_decisions"]
    unmeasurable = metrics["unmeasurable_decisions"]
    total = metrics["residency_decisions"]
    gate = metrics["measured_ratio_gate"]
    share = metrics["measured_ratio_share_measurable"]
    share_all = metrics["measured_ratio_share"]

    if not total:
        return ("**Measurement validity gate (AC4a):** no residency decisions "
                "in this window — nothing to gate.")
    if share is None:
        return (f"**Measurement validity gate (AC4a):** no **measurable** "
                f"decisions in this window (all {total:,} had nothing to "
                f"measure) — the gate cannot be evaluated.")

    verdict = "Met" if metrics["measured_ratio_gate_met"] else "**Unmet**"
    return "\n".join(
        [
            "**Measurement validity gate (AC4a).** Judged over **measurable** "
            "decisions only (producer decision 2026-12-02): a decision with no "
            "slot at all, or with no prior measurement to reuse, has nothing "
            "that could have been measured.",
            "",
            "| Validity check | Value | Gate | Result |",
            "|---|---|---|---|",
            f"| Measured-ratio share, measurable decisions | "
            f"{share * 100:.1f} % ({measured:,} / {measurable:,}) | "
            f"≥ {gate * 100:.1f} % | {verdict} |",
            f"| Decisions with nothing to measure "
            f"(`no_slot`, `no_prior_measurement`) | {unmeasurable:,} of "
            f"{total:,} | — | excluded from the denominator |",
            f"| Measured-ratio share, all decisions (context, not gated) | "
            f"{share_all * 100:.1f} % ({measured:,} / {total:,}) | — | — |",
        ]
    )


def _append_residual_attribution_block(ap, metrics: dict) -> None:
    """Render the residual-attribution tables and dominant-cause sentence.

    LP-0MXBECOW0007Q1PJ: the ``stale_view`` class table, the
    ``no_prior_measurement`` session-class table and the dominant-cause
    disposition sentence sit beside the ``no_slot`` cause split. Every closed-
    vocabulary class is named with an explicit ``none`` on a quiet window, and
    a window with zero residuals prints an explicit ``no residual`` line.
    """
    stale = metrics["stale_view_attribution"]
    no_prior = metrics["no_prior_attribution"]
    no_slot_total = int(
        (metrics.get("unmeasured_reasons") or {}).get("unavailable:no_slot", 0)
    )
    total_residual = stale["decisions"] + no_prior["decisions"] + no_slot_total

    ap("")
    ap(
        "**Residual attribution** — why unmeasured residency decisions could "
        "not be measured, from the classifier "
        "(`attribute_residency_residuals`) over the same decisions the "
        "measurement breakdown counts."
    )
    ap("")
    if total_residual == 0:
        ap(
            "This window has no residual unmeasured residency decisions "
            "(`stale_view`, `no_prior_measurement` and `no_slot` all zero)."
        )
    else:
        ap(_dominant_cause_sentence(metrics.get("dominant_residual_cause")))
    ap("")
    if no_prior["decisions"] == 0:
        ap(
            "`no_prior_measurement` residual: **zero** (0 decisions) in this "
            "window."
        )
        ap("")

    ap(
        "| `stale_view` class | Decisions | Share |"
    )
    ap("|---|---|---|")
    for cls in residency_attribution.STALE_VIEW_CLASSES:
        row = stale["by_class"][cls]
        count = row["decisions"]
        share = row["share"]
        ap(
            f"| `{cls}` | {'none' if not count else f'{count:,}'} | "
            f"{'none' if share is None else f'{share * 100:.1f}%'} |"
        )
    ap("")
    age_parts = [
        f"`{band}` "
        + ("none" if not count else f"{count:,}")
        for band, count in stale["by_age_band"].items()
    ]
    ap("`stale_view` age bands: " + " | ".join(age_parts))
    ap("")
    outcome_parts = [
        f"`{outcome}` "
        + ("none" if not count else f"{count:,}")
        for outcome, count in stale["by_refresh_outcome"].items()
    ]
    ap("`stale_view` refresh outcomes: " + " | ".join(outcome_parts))
    ap("")
    ap(
        "| `no_prior_measurement` class | Sessions | Decisions | Share |"
    )
    ap("|---|---|---|---|")
    for cls in residency_attribution.NO_PRIOR_CLASSES:
        row = no_prior["by_class"][cls]
        decisions = row["decisions"]
        sessions = row["sessions"]
        share = row["share"]
        ap(
            f"| `{cls}` | {'none' if not sessions else f'{sessions:,}'} | "
            f"{'none' if not decisions else f'{decisions:,}'} | "
            f"{'none' if share is None else f'{share * 100:.1f}%'} |"
        )


def _append_residency_effectiveness_section(ap, summary: AnalysisResult) -> None:
    """Append the ``## Residency retention effectiveness`` section (parent AC9).

    One table row per AC9 field — window value against the frozen pre-change
    baseline from :mod:`residency_baseline` (captured by LP-0MW3GK8MX003LLMH)
    — each with a short interpretation line, plus a by-cause post-acceptance
    eviction table that names every baseline cause even when the window has
    none of it. The section always renders: a quiet local window still shows
    the measurement surface (explicit ``none``/``no decisions`` rather than a
    missing row), so retention can never silently stop being measured.
    """
    metrics = _residency_effectiveness_metrics(summary)
    ap("")
    ap(residency_baseline.SECTION_HEADING)
    ap("")
    ap(
        "_This window's values against the pre-change baseline captured over "
        f"{residency_baseline.REFERENCE_WINDOW_START} → "
        f"{residency_baseline.REFERENCE_WINDOW_END} (LP-0MW3GK8MX003LLMH, "
        "see REFERENCE.md). A higher measured-ratio share, more resident "
        "admits and fewer evicted denials, refusals and skips all read as "
        "retention improving._"
    )
    ap("")
    ap("| Field | This window | Baseline | Interpretation |")
    ap("|---|---|---|---|")

    def _window_value(key: str) -> str:
        if key == "measured_ratio_share":
            share = metrics[key]
            return "no decisions" if share is None else f"{share * 100:.1f} %"
        if key == "gpu_busy_share":
            pct = metrics[key]
            return "n/a" if pct is None else f"{pct:.1f} %"
        if key in ("post_acceptance_evictions", "within_budget_refusals"):
            # An explicit "none" rather than a missing row on quiet windows.
            return "none" if not metrics[key] else f"{metrics[key]:,}"
        if key in ("wasted_prefill_tokens", "local_tokens_processed"):
            return f"{metrics[key]:,}"
        return f"{int(metrics[key]):,}"

    for row_field in residency_baseline.BASELINE_FIELDS:
        ap(
            f"| {row_field.label} | {_window_value(row_field.key)} | "
            f"{row_field.baseline} "
            f"| {row_field.interpretation} |"
        )

    ap("")
    ap(_measured_ratio_gate_block(metrics))

    # No-slot attribution by acquisition outcome (LP-0MXHNB0N2002WBOT AC1/AC4).
    # Every closed-vocabulary cause is named even when the window has none of
    # it (an explicit ``none`` rather than a missing row), so a quiet window
    # stays auditable and a cause can never silently disappear from the report.
    ap("")
    ap("**`no_slot` decisions by cause** — why a residency decision had no slot "
       "to measure (`measurement=unavailable:no_slot`, from the acquisition "
       "outcome). `pool_exhausted` is the starvation/leak signal: every slot "
       "was registered as held by another session.")
    ap("")
    ap("| Cause | Meaning | Decisions | Share |")
    ap("|---|---|---|---|")
    window_causes = metrics["no_slot_causes"] or {}
    window_shares = metrics["no_slot_cause_shares"] or {}
    for cause in residency_baseline.NO_SLOT_CAUSE_VOCABULARY:
        count = window_causes.get(cause)
        share = window_shares.get(cause)
        label = residency_baseline.NO_SLOT_CAUSE_LABELS.get(cause, cause)
        ap(
            f"| `{cause}` | {label} | "
            f"{'none' if not count else f'{count:,}'} | "
            f"{'none' if not share else f'{share * 100:.1f}%'} |"
        )
    no_slot_total, _no_slot_counts, no_slot_unrecorded = (
        _no_slot_cause_breakdown(summary)
    )
    if no_slot_unrecorded:
        ap("")
        ap(
            f"{no_slot_unrecorded:,} of {no_slot_total:,} no-slot decision(s) "
            "predate the `no_slot_cause=` field and are not attributed."
        )

    _append_residual_attribution_block(ap, metrics)

    ap("")
    ap("Post-acceptance evictions by cause (`local_eviction_after_acceptance` "
       "is a defect signal — any accepted local dispatch evicted before its "
       "first byte):")
    ap("")
    ap("| Cause | This window | Baseline |")
    ap("|---|---|---|")
    window_causes = metrics["post_acceptance_evictions_by_reason"]
    for reason, baseline_count in (
        residency_baseline.POST_ACCEPTANCE_EVICTIONS_BY_REASON.items()
    ):
        ap(
            f"| {reason} | {window_causes.get(reason, 0) or 'none'} | "
            f"{baseline_count} |"
        )

    _append_within_budget_decomposition_block(ap, metrics)


def _append_within_budget_decomposition_block(ap, metrics: dict) -> None:
    """Render the within-budget refusal decomposition and its correlation.

    LP-0MXBETWJE003WR8U (parent LP-0MX5CN1ST00631Q7 AC1/AC2/AC4): the per-reason
    decomposition beside the frozen 429 baseline split (baseline vs window,
    delta), the window-vs-baseline correlation on the decision path, occupancy
    term, governing bound and pricing basis, the named driving term and the
    measured-basis limitation. Reads the same metrics dict the JSON block
    publishes, so the rendered section and the JSON can never disagree.
    """
    decomposition = metrics["within_budget_decomposition_by_reason"]
    correlation = metrics["within_budget_correlation"]
    total = metrics["within_budget_refusals"]
    baseline_split = residency_baseline.WITHIN_BUDGET_REFUSALS_BY_REASON
    baseline_total = residency_baseline.BASELINE_VALUES["within_budget_refusals"]

    ap("")
    ap(
        "**Within-budget ETA/deadline refusals by guard reason** — the "
        "window's refusals decomposed by guard reason beside the frozen "
        f"{baseline_total} baseline split. The decomposition is derived from "
        "`local_admission_events` (never hard-coded) and sums to the "
        "published within-budget total in both windows."
    )
    ap("")
    ap("| Guard reason | Baseline | This window | \u0394 |")
    ap("|---|---:|---:|---:|")
    for reason in sorted(baseline_split):
        base = baseline_split[reason]
        window = int(decomposition.get(reason, 0))
        ap(f"| `{reason}` | {base} | {window} | {window - base:+,} |")
    delta_total = total - baseline_total
    pct = (
        f" ({delta_total / baseline_total * 100:+.1f} %)"
        if baseline_total
        else ""
    )
    ap(
        f"| **Within-budget total** | **{baseline_total}** | **{total}** | "
        f"**{delta_total:+,}{pct}** |"
    )

    ap("")
    ap(
        "**Correlation with the residency hold** — the window compared with "
        "the frozen baseline on the decision path (`free_slot`), the "
        "occupancy term (`eta_occupancy_s` / `occupant_hold_s`), the "
        "governing bound (`bound_s` vs `deadline_budget_s`) and the pricing "
        "basis (`predicted` vs `measured`, `eta_pricing_ratio`)."
    )
    ap("")
    ap("| Dimension | This window | Frozen baseline |")
    ap("|---|---|---|")
    dimension_labels = (
        ("decision_path", "Decision path (`free_slot`)"),
        ("occupancy_term", "Occupancy term (`eta_occupancy_s` / `occupant_hold_s`)"),
        ("governing_bound", "Governing bound (`bound_s` vs `deadline_budget_s`)"),
        ("pricing_basis", "Pricing basis (`predicted` vs `measured`)"),
        ("pricing_ratio", "Pricing ratio (`eta_pricing_ratio`)"),
    )
    for key, label in dimension_labels:
        entry = correlation[key]
        ap(
            f"| {label} | "
            f"{_format_correlation_dimension(key, entry['window'])} | "
            f"{_format_correlation_baseline(entry['baseline'])} |"
        )

    ap("")
    driving_term = correlation["driving_term"]
    if driving_term:
        ap(f"**Driving term:** `{driving_term}`")
    else:
        ap(
            "**Driving term:** none — no within-budget refusal carries the "
            "occupancy or pricing evidence to attribute one."
        )
    ap("")
    ap(correlation["finding"])
    ap("")
    ap(f"**Limitation.** {correlation['limitation']}")


def _format_correlation_baseline(entry: dict) -> str:
    """Render one dimension's frozen-baseline side (or 'not recorded')."""
    if not entry.get("recorded", True):
        return "not recorded (pre-change guard lines)"
    if "direct_free_slot_refusals" in entry:
        return (
            f"direct free-slot {entry['direct_free_slot_refusals']:,} / "
            f"queued {entry['queued_path_refusals']:,} / deadline-reason "
            f"{entry['deadline_reason_refusals']:,} "
            f"({entry['direct_free_slot_share'] * 100:.1f} % direct)"
        )
    return "see baseline block"


def _format_correlation_dimension(key: str, window: dict) -> str:
    """Render one dimension's window side from the metrics dict."""
    def _pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value * 100:.1f} %"

    if key == "decision_path":
        return (
            f"free-slot {_pct(window.get('free_slot_share'))} / queued "
            f"{_pct(window.get('queued_share'))} / unknown "
            f"{_pct(window.get('unknown_share'))}"
        )
    if key == "occupancy_term":
        return (
            f"mean occupancy {_wc_seconds(window.get('eta_occupancy_s_mean'))}, "
            f"mean occupant hold {_wc_seconds(window.get('occupant_hold_s_mean'))}; "
            f"occupancy above own prefill ETA on "
            f"{_pct(window.get('occupancy_dominant_share'))} of refusals"
        )
    if key == "governing_bound":
        return (
            f"queue bound governs on "
            f"{_pct(window.get('queue_bound_governs_share'))} (mean "
            f"`bound_s` {_wc_seconds(window.get('bound_s_mean'))} vs "
            f"`deadline_budget_s` "
            f"{_wc_seconds(window.get('deadline_budget_s_mean'))})"
        )
    if key == "pricing_basis":
        return (
            f"predicted {_pct(window.get('predicted_share'))} / measured "
            f"{_pct(window.get('measured_share'))} / unknown "
            f"{_pct(window.get('unknown_share'))}"
        )
    if key == "pricing_ratio":
        ratio = window.get("eta_pricing_ratio_mean")
        return (
            f"mean ratio "
            f"{'n/a' if ratio is None else f'{ratio:.4f}'}; fully cold "
            f"predicted on {_pct(window.get('fully_cold_predicted_share'))} "
            "of refusals"
        )
    return "n/a"


def _wc_verdict_label(value: str) -> str:
    return {
        "pass": "PASS",
        "fail": "FAIL",
        "inconclusive": "NOT CERTIFIED",
        "unknown": "UNKNOWN",
    }.get(value, value.upper())


def _wc_rate(value: float | None, digits: int = 2) -> str:
    return "unknown" if value is None else f"{value:.{digits}f}"


def _wc_share(value: float) -> str:
    return f"{value * 100.0:.0f}%"


def _wc_stall_rate(value: float | None, digits: int = 1) -> str:
    """A stall-weighted rate, always in ``s/h`` (never bare ``/h``)."""
    return "unknown" if value is None else f"{value:.{digits}f} s/h"


def _wc_seconds(value: float | None, digits: int = 1) -> str:
    return "unknown" if value is None else f"{value:.{digits}f} s"


def _wc_change(base, value, ratio, pct, fmt) -> str:
    """``base → value (×N, ±P %)`` for one baseline comparison."""
    text = f"{fmt(base)} → {fmt(value)}"
    if ratio is not None:
        text += f" (×{ratio:.2f}"
        if pct is not None:
            text += f", {pct:+.1f} %"
        text += ")"
    return text


def _wc_baseline_cell(baseline, *, base_value, value, ratio, pct, fmt) -> str:
    """A scorecard baseline cell; ``no baseline`` when none was supplied."""
    if baseline is None:
        return "no baseline"
    return (
        f"baseline {baseline.label}: "
        f"{_wc_change(base_value, value, ratio, pct, fmt)}"
    )


def _wc_event_rate(value: float | None) -> str:
    return f"{_wc_rate(value)}/h"


def _wc_stall_baseline_detail(stall: wasted_compute.StallCost) -> str:
    """Both all-reasons figure deltas for the detail honest-split line."""
    baseline = stall.baseline
    if baseline is None:
        return "no baseline"
    stall_part = _wc_change(
        baseline.all_user_stall_seconds_per_hour,
        stall.all_user_stall_seconds_per_hour,
        baseline.stall_ratio,
        baseline.stall_change_pct,
        _wc_stall_rate,
    )
    rate_part = _wc_change(
        baseline.all_user_events_per_hour,
        stall.all_user_events_per_hour,
        baseline.event_rate_ratio,
        baseline.event_rate_change_pct,
        _wc_event_rate,
    )
    return f"baseline {baseline.label}: stall {stall_part}; event rate {rate_part}"


def _wc_relabelling_warning(stall: wasted_compute.StallCost) -> str | None:
    """AC5: flag a composite fall beside an all-reasons user-stall rise.

    The composite prices only the two reasons a defect can move out of, so a
    conversion into an uncounted reason lowers it while the all-reasons user
    stall rises. The warning makes that unmistakable on the summary screen and
    prevents the fall being read as an improvement.
    """
    baseline = stall.baseline
    if baseline is None:
        return None
    composite_rate = (
        round(stall.composite_user_events / stall.hours, 3)
        if stall.hours
        else None
    )
    composite_fell = (
        composite_rate is not None
        and baseline.composite_user_per_hour is not None
        and composite_rate < baseline.composite_user_per_hour
    ) or (
        stall.composite_user_stall_seconds_per_hour is not None
        and baseline.composite_user_stall_seconds_per_hour is not None
        and stall.composite_user_stall_seconds_per_hour
        < baseline.composite_user_stall_seconds_per_hour
    )
    all_reasons_rose = (
        stall.all_user_stall_seconds_per_hour is not None
        and baseline.all_user_stall_seconds_per_hour is not None
        and stall.all_user_stall_seconds_per_hour
        > baseline.all_user_stall_seconds_per_hour
    )
    if not (composite_fell and all_reasons_rose):
        return None
    stall_change = _wc_change(
        baseline.all_user_stall_seconds_per_hour,
        stall.all_user_stall_seconds_per_hour,
        baseline.stall_ratio,
        baseline.stall_change_pct,
        _wc_stall_rate,
    )
    return (
        "**Relabelling check:** the counted composite fell ("
        f"{_wc_rate(baseline.composite_user_per_hour)} → "
        f"{_wc_rate(composite_rate)} events/h; composite stall "
        f"{_wc_change(baseline.composite_user_stall_seconds_per_hour, stall.composite_user_stall_seconds_per_hour, None, None, _wc_stall_rate)}) "
        f"while the all-reasons user-class stall rose ({stall_change}) — the "
        "abort moved reason; this is **not** an improvement."
    )


def _append_stall_cost_detail(ap, stall: wasted_compute.StallCost | None) -> None:
    """Append the per-reason stall-cost table to the wasted-compute section.

    LP-0MW7V30AZ007JB5Z AC1/AC2: the event counts either side of it are the
    same events, priced in seconds of user waiting. One row per reason with the
    stall-weighted rate, the p50/p90/p95/p99 stall and the share of events that
    were a sub-second detour rather than a wait.
    """
    if stall is None:
        return
    ap("")
    ap("#### Stall cost (what the event rate cannot see)")
    ap("")
    ap(
        "The rows above count events; these price them in **seconds a user "
        "waited**. A `measured_cache_deficit` detour that aborts inside a "
        "second and a `prefill_deadline` stall that burns the whole "
        f"{stall.deadline_seconds:g} s backstop are +1 each to the rate and "
        "orders of magnitude apart here — which is why making aborts faster "
        "cannot move the rate but does move this table."
    )
    ap("")
    ap(
        "| Reason | Events (user / audit) | User stall | User s/h | p50 | p90 "
        "| p95 | p99 | Under 1 s | Under 5 s | At/near deadline |"
    )
    ap("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in stall.rows:
        pct = row.user_percentiles or {}
        ap(
            f"| `{row.reason}` | {row.events} ({row.user_events} / "
            f"{row.audit_events}) | {_wc_seconds(row.user_stall_seconds)} | "
            f"{_wc_stall_rate(row.user_stall_seconds_per_hour)} | "
            f"{_wc_seconds(pct.get('p50'))} | {_wc_seconds(pct.get('p90'))} | "
            f"{_wc_seconds(pct.get('p95'))} | {_wc_seconds(pct.get('p99'))} | "
            f"{_wc_bucket_cell(row.user_buckets, 'under_1s')} | "
            f"{_wc_bucket_cell(row.user_buckets, 'under_5s')} | "
            f"{_wc_bucket_cell(row.user_buckets, 'at_or_near_deadline')} |"
        )
    ap("")
    composite_pct = stall.composite_user_percentiles or {}
    ap(
        "**User-class composite** (the (b2) population, stall-weighted): "
        f"{stall.composite_user_events} event(s), "
        f"{_wc_seconds(stall.composite_user_stall_seconds)} of user waiting, "
        f"**{_wc_stall_rate(stall.composite_user_stall_seconds_per_hour)}** — "
        f"p50 {_wc_seconds(composite_pct.get('p50'))}, "
        f"p90 {_wc_seconds(composite_pct.get('p90'))}, "
        f"p95 {_wc_seconds(composite_pct.get('p95'))}, "
        f"p99 {_wc_seconds(composite_pct.get('p99'))}; under 1 s "
        f"{_wc_bucket_cell(stall.composite_user_buckets, 'under_1s')}, under "
        f"5 s {_wc_bucket_cell(stall.composite_user_buckets, 'under_5s')}, "
        "at/near the deadline "
        f"{_wc_bucket_cell(stall.composite_user_buckets, 'at_or_near_deadline')}."
    )
    all_pct = stall.all_user_percentiles or {}
    ap(
        "**User-class, every abort reason** (user only, not the composite): "
        f"{stall.all_user_events} event(s), "
        f"{_wc_seconds(stall.all_user_stall_seconds)} of user waiting, "
        f"**{_wc_stall_rate(stall.all_user_stall_seconds_per_hour)}**, "
        f"event rate **{_wc_event_rate(stall.all_user_events_per_hour)}** across "
        f"{stall.reason_count} reason(s); "
        f"{_wc_stall_baseline_detail(stall)} — "
        f"p50 {_wc_seconds(all_pct.get('p50'))}, "
        f"p90 {_wc_seconds(all_pct.get('p90'))}, "
        f"p95 {_wc_seconds(all_pct.get('p95'))}, "
        f"p99 {_wc_seconds(all_pct.get('p99'))}; under 1 s "
        f"{_wc_bucket_cell(stall.all_user_buckets, 'under_1s')}, under 5 s "
        f"{_wc_bucket_cell(stall.all_user_buckets, 'under_5s')}, at/near the "
        "deadline "
        f"{_wc_bucket_cell(stall.all_user_buckets, 'at_or_near_deadline')}."
    )
    ap("")
    ap(
        "**Whole window** (every reason, user + audit, audit-inclusive): "
        f"{stall.total_events} event(s), "
        f"{_wc_seconds(stall.total_stall_seconds)} of waiting, "
        f"{_wc_stall_rate(stall.stall_seconds_per_hour)}."
    )


def _wc_bucket_cell(buckets: dict | None, key: str) -> str:
    """``n (share%)`` for one stall bucket, or ``—`` when it was not reported."""
    if not buckets:
        return "—"
    bucket = buckets.get(key)
    if not isinstance(bucket, dict):
        return "—"
    count = bucket.get("count")
    if count is None:
        return "—"
    share = bucket.get("share")
    return f"{count}" if share is None else f"{count} ({_wc_share(share)})"



def _append_wasted_compute_summary(ap, wasted: wasted_compute.WastedCompute | None) -> None:
    """Append the ``## Wasted GPU compute (summary)`` table near the start.

    One row per figure the operator acts on, with its target and verdict, so
    *minimising wasted GPU compute* is read as a scorecard line rather than
    inferred from the detail sections. Omitted entirely when the run was not
    given the analysis (LP-0MW2SQNHJ0044PV6 AC2).
    """
    if wasted is None:
        return
    ap("")
    ap("## Wasted GPU compute (summary)")
    ap("")
    if not wasted.available:
        ap(f"_Not available for this window: {wasted.reason}._")
        return
    ap(
        "GPU compute burned on work no client received (dispatch accepted, "
        "then released before its first byte). Detail and definitions follow "
        "in **Wasted GPU compute** and the appendix. Thresholds are the "
        "producer-agreed criterion on LP-0MVN3KMGI009BZ0D."
    )
    ap("")
    ap("| Figure | Value | Target | Verdict |")
    ap("|---|---|---|---|")
    ap(
        f"| Post-acceptance evictions | {wasted.total_events} "
        f"({_wc_rate(wasted.events_per_hour)}/h) | minimise | — |"
    )
    ap(
        f"| User-class prefill failures (`prefill_deadline` + "
        f"`measured_cache_deficit`) | {wasted.composite_user_events} "
        f"({_wc_rate(wasted.composite_user_per_hour)}/h) | "
        f"≤ {wasted.rate_target_per_hour:.1f}/h | "
        f"{'PASS' if wasted.rate_ok else 'FAIL'} |"
    )
    ap(
        f"| Occupancy-attributed share | {_wc_share(wasted.occupancy_share)} of "
        f"{wasted.attribution_total} deadline events | "
        f"≤ {wasted_compute.OCCUPANCY_GUARD * 100:.0f}% | "
        f"{'PASS' if wasted.occupancy_ok else 'FAIL'} |"
    )
    ap(
        f"| Capacity-attributed share | {_wc_share(wasted.capacity_share)} | "
        f"< {wasted_compute.CAPACITY_FLOOR * 100:.0f}% | "
        f"{'PASS' if wasted.capacity_ok else 'FAIL'} |"
    )
    ap(
        f"| Wasted GPU tokens (priced prefill discarded at the deadline + "
        f"evaluated after cancel) | {wasted.wasted_tokens} | minimise | — |"
    )
    restart = (
        "yes"
        if wasted.restart_free
        else f"no — {wasted.proxy_restarts} proxy / "
        f"{wasted.backend_restart_evictions} backend restart(s)"
    )
    ap(f"| Restart-free window | {restart} | required | "
       f"{'PASS' if wasted.restart_free else 'FAIL'} |")
    stall = wasted.stall_cost
    if stall is not None:
        # LP-0MW7V30AZ007JB5Z: the same population the row above scores, priced
        # in seconds of user waiting instead of events. It sits beside the
        # per-event rate on purpose — the two answer different questions and
        # neither replaces the other.
        ap(
            "| User-class prefill **stall** (Σ elapsed s/h, `prefill_deadline` "
            "+ `measured_cache_deficit`) | "
            f"{_wc_stall_rate(stall.composite_user_stall_seconds_per_hour)} "
            f"({stall.composite_user_stall_seconds:.0f} s over "
            f"{stall.composite_user_events} events) | minimise | — |"
        )
        # LP-0MWNRB3E2006AJ7L AC1/AC2/AC4: the same population across *all*
        # abort reasons, so a conversion out of the counted two cannot read as
        # an improvement. Reported, not scored: target minimise, verdict —.
        baseline = stall.baseline
        all_stall_delta = _wc_baseline_cell(
            baseline,
            base_value=(
                baseline.all_user_stall_seconds_per_hour
                if baseline is not None
                else None
            ),
            value=stall.all_user_stall_seconds_per_hour,
            ratio=baseline.stall_ratio if baseline is not None else None,
            pct=baseline.stall_change_pct if baseline is not None else None,
            fmt=_wc_stall_rate,
        )
        ap(
            "| User-class stall, all abort reasons (Σ elapsed s/h) | "
            f"{_wc_stall_rate(stall.all_user_stall_seconds_per_hour)} "
            f"({stall.all_user_stall_seconds:.0f} s over "
            f"{stall.all_user_events} events, {stall.reason_count} reasons); "
            f"{all_stall_delta} | minimise | — |"
        )
        all_rate_delta = _wc_baseline_cell(
            baseline,
            base_value=(
                baseline.all_user_events_per_hour
                if baseline is not None
                else None
            ),
            value=stall.all_user_events_per_hour,
            ratio=baseline.event_rate_ratio if baseline is not None else None,
            pct=(
                baseline.event_rate_change_pct
                if baseline is not None
                else None
            ),
            fmt=_wc_event_rate,
        )
        ap(
            "| User-class stall event rate, all abort reasons (events/h) | "
            f"{_wc_event_rate(stall.all_user_events_per_hour)} "
            f"({stall.all_user_events} events across {stall.reason_count} "
            f"reasons); {all_rate_delta} | minimise | — |"
        )
    ap(f"| **Overall** | | | **{_wc_verdict_label(wasted.verdict)}** |")
    if stall is not None:
        ap("")
        ap(
            "The two all-abort-reason rows are reported, not scored: the (b2) "
            "threshold applies only to the composite row above."
        )
        relabelling = _wc_relabelling_warning(stall)
        if relabelling:
            ap("")
            ap(relabelling)
    if wasted.caveats:
        ap("")
        ap("Caveats: " + "; ".join(wasted.caveats) + ".")


def _append_wasted_compute_section(ap, wasted: wasted_compute.WastedCompute | None) -> None:
    """Append the ``## Wasted GPU compute`` detail section (AC3)."""
    if wasted is None or not wasted.available:
        return
    ap("")
    ap("## Wasted GPU compute")
    ap("")
    ap(
        "Cause and cost of the dispatches released after acceptance in this "
        "window. Rates use the analysed window length; `user` excludes "
        "`audit-*` sessions, which are agent gate runs rather than served "
        "traffic. Attribution covers `prefill_deadline` events only: "
        "`predicted-warmth` = we priced a warm prefix that did not exist, "
        "`capacity` = an honest price the GPU still could not deliver, "
        "`occupancy` = another tenant held the slot pool."
    )
    ap("")
    ap("| Reason | Total | User | Audit | Per hour | User per hour |")
    ap("|---|---|---|---|---|---|")
    for row in wasted.reasons:
        ap(
            f"| `{row.reason}` | {row.total} | {row.user} | {row.audit} | "
            f"{_wc_rate(row.per_hour)} | {_wc_rate(row.user_per_hour)} |"
        )
    ap("")
    ap("| Attribution | Events | Share |")
    ap("|---|---|---|")
    for name in wasted_compute.ATTRIBUTION_CLASSES:
        count = wasted.attribution.get(name, 0)
        share = (count / wasted.attribution_total) if wasted.attribution_total else 0.0
        ap(f"| {name} | {count} | {_wc_share(share)} |")
    ap("")
    ap("| Waste | Value |")
    ap("|---|---|")
    ap(
        f"| Priced prefill tokens discarded at the deadline | "
        f"{wasted.priced_tokens_discarded} |"
    )
    ap(
        f"| Tokens evaluated after the backend cancel | "
        f"{wasted.tokens_after_cancel} |"
    )
    ap(f"| Total wasted GPU tokens | {wasted.wasted_tokens} |")
    if wasted.backend_completed is not None and wasted.client_consumed is not None:
        ap(
            f"| Backend prefills completed / consumed by a client | "
            f"{wasted.backend_completed} / {wasted.client_consumed} |"
        )
    ap("")
    ap("| Release → cancel | Value |")
    ap("|---|---|")
    ap(
        f"| Releases with an observed backend cancel | {wasted.releases_observed} "
        f"of {wasted.releases_total} |"
    )
    cancel_cell = (
        "unavailable"
        if wasted.cancel_p90_s is None
        else f"{_wc_rate(wasted.cancel_p50_s)} s / {_wc_rate(wasted.cancel_p90_s)} s"
    )
    ap(f"| Cancel → backend stop (p50 / p90) | {cancel_cell} |")
    ap(
        f"| Abandoned-prefill overlap (basis `{wasted.overlap_basis}`) | "
        f"{wasted.overlap_events} of {wasted.overlap_total} deadline events |"
    )
    _append_stall_cost_detail(ap, wasted.stall_cost)
    if wasted.caveats:
        ap("")
        ap("Caveats: " + "; ".join(wasted.caveats) + ".")


def _append_stall_cost_definition(ap, stall: wasted_compute.StallCost | None) -> None:
    """State the non-equivalence of the two eviction reasons (AC3).

    LP-0MW7V30AZ007JB5Z AC3: the definitions appendix must say explicitly that a
    ``measured_cache_deficit`` abort and a ``prefill_deadline`` stall are not
    equivalent, why (an early detour versus a full-deadline wait), and back it
    with this window's measured p50/p90 rather than an assertion.
    """
    ap("**`measured_cache_deficit` and `prefill_deadline` are not equivalent.**")
    ap("")
    ap(
        "The user-class composite rate counts the two reasons together so that a "
        "*conversion* between them cannot be mistaken for the defect "
        "disappearing. That protects the count, but it deliberately treats every "
        "event as equally costly, and they are not:"
    )
    ap("")
    ap(
        "- A **`measured_cache_deficit`** release is the early detector "
        "**working**: the measured prefill contradicted the warm-cache price, so "
        "the dispatch was abandoned and detoured after a short wait. Making it "
        "faster is an improvement, and it leaves the event rate unchanged."
    )
    ap(
        "- A **`prefill_deadline`** release is the client **waiting the whole "
        "backstop** (180 s by default) and then being detoured anyway. It is the "
        "worst outcome for the user and the one the deadline exists to bound."
    )
    if stall is None:
        ap("")
        ap(
            "_This window carries no stall-cost block, so the measured contrast "
            "cannot be quoted. Re-run the analysis with the current analyser to "
            "publish it._"
        )
        return
    deficit = stall.deficit_row
    deadline = stall.deadline_row
    if deficit is None or deadline is None:
        ap("")
        ap(
            "_This window has only one of the two reasons, so no measured "
            "contrast between them can be quoted._"
        )
        return
    deficit_pct = deficit.user_percentiles or {}
    deadline_pct = deadline.user_percentiles or {}
    ap("")
    ap(
        "Measured in this window (user traffic, `elapsed_s` to the release): "
        f"`measured_cache_deficit` p50 {_wc_seconds(deficit_pct.get('p50'))} / "
        f"p90 {_wc_seconds(deficit_pct.get('p90'))} over {deficit.user_events} "
        f"event(s), {_wc_bucket_cell(deficit.user_buckets, 'under_1s')} of them "
        "under 1 s, "
        f"**{_wc_stall_rate(deficit.user_stall_seconds_per_hour)}** in total; "
        f"`prefill_deadline` p50 {_wc_seconds(deadline_pct.get('p50'))} / "
        f"p90 {_wc_seconds(deadline_pct.get('p90'))} over "
        f"{deadline.user_events} event(s), "
        f"**{_wc_stall_rate(deadline.user_stall_seconds_per_hour)}** in total "
        f"against a {stall.deadline_seconds:g} s backstop. The event counts are "
        "comparable; the waiting is not."
    )
    ap("")
    ap(
        "Read the per-event rate for **whether the defect is occurring** and the "
        "stall-weighted rate for **what it costs**. A re-scope choosing between "
        "an event-rate target and a stall-cost target needs both."
    )


def _append_wasted_compute_appendix(ap, wasted: wasted_compute.WastedCompute | None) -> None:
    """Append the wasted-compute appendix last (AC4): definitions and basis."""
    if wasted is None:
        return
    ap("")
    ap("## Appendix: wasted GPU compute — definitions and basis")
    ap("")
    if not wasted.available:
        ap(f"_Not produced for this window: {wasted.reason}._")
        return
    ap("| Term | Definition |")
    ap("|---|---|")
    ap(
        "| Post-acceptance eviction | `local_eviction_after_acceptance`: the "
        "dispatch was routed to the local model and released before the "
        "client received a first byte |"
    )
    ap(
        "| `prefill_deadline` | the hard backstop expired with no first byte: "
        "the client waited the whole deadline, then was detoured |"
    )
    ap(
        "| `measured_cache_deficit` | the measured prefill contradicted the "
        "warm-cache price, so the dispatch was released early (a cheaper "
        "outcome for the same defect) |"
    )
    ap(
        "| User-class composite rate | `prefill_deadline` + "
        "`measured_cache_deficit` for non-`audit` sessions, per hour. The two "
        "reasons are counted together so a reason conversion cannot pass as "
        "the defect disappearing |"
    )
    ap(
        "| Occupancy / capacity share | share of `prefill_deadline` events "
        "attributed to another tenant / to an honest price the GPU could not "
        "deliver; the guards are occupancy ≤ 25 % and capacity < 50 % |"
    )
    ap(
        "| Priced prefill tokens discarded | the `new_tokens` each deadline "
        "event had priced as new compute, summed: GPU work promised and lost |"
    )
    ap(
        "| Tokens evaluated after cancel | tokens the backend computed after "
        "the release (≤ one `ubatch` by design): the measured tail of waste |"
    )
    ap(
        "| Restart-free window | no proxy restart (analyser re-base events) "
        "and no backend restart that discarded an in-flight dispatch. A "
        "restart both re-prices capacity and drops prefills, so a window with "
        "one cannot certify anything |"
    )
    ap(
        "| Stall-weighted rate | `Σ elapsed_s / window_hours` over the same "
        "events the per-event rate counts, split by reason and by user / "
        "`audit` session. It prices **how long users waited**, where the "
        "per-event rate prices **how many dispatches failed**. Both are "
        "reported because neither alone answers the residual question |"
    )
    ap(
        "| Stall percentiles | p50 / p90 / p95 / p99 of `elapsed_s` per reason "
        "for user traffic: the shape of the wait, not just its total |"
    )
    ap(
        "| Under 1 s / under 5 s / at-near deadline | the share of a reason's "
        "events that ended within 1 s, within 5 s, or at (within 1 s of) the "
        "prefill deadline. A reason whose events are mostly under 1 s is the "
        "early detector *working*, not a stall |"
    )
    ap(
        "| All-reasons user-class stall | every post-acceptance eviction "
        "reason for non-`audit` sessions, priced in `Σ elapsed_s / "
        "window_hours` and events/h, with the distinct reason count. The "
        "composite prices only the two reasons a defect can move out of, so a "
        "conversion into an uncounted reason (e.g. `no_progress_watchdog`) can "
        "lower the composite while this figure rises |"
    )
    ap(
        "| Baseline delta | this window's all-reasons user stall and event "
        "rate versus a named comparison window from `--stall-baseline "
        "<analyser JSON>` (or the config key `stall_baseline`), rendered "
        "`<base> → <value> (×N, ±P %)`; `no baseline` when none is supplied, "
        "never a fabricated zero |"
    )
    ap("")
    _append_stall_cost_definition(ap, wasted.stall_cost)
    ap("")
    ap("**Measurement basis.** "
       f"`{wasted.overlap_basis}` ("
       "`measured_stop` joins each release to the backend's observed cancel→stop "
       "latency; `legacy_rate_estimate` bounds it by `tokens ÷ 43.1 tok/s` and "
       "overstates the backlog by two to three orders of magnitude). Backend "
       f"log coverage: `{wasted.coverage_verdict or 'none supplied'}`.")
    ap("")
    ap("**Thresholds.** ≤ "
       f"{wasted.rate_target_per_hour:.1f} user-class events/h; occupancy ≤ "
       f"{wasted_compute.OCCUPANCY_GUARD * 100:.0f} %; capacity < "
       f"{wasted_compute.CAPACITY_FLOOR * 100:.0f} %; measured over a "
       "restart-free ≥ 24 h window (producer decision, option b2, recorded on "
       "LP-0MVN3KMGI009BZ0D AC4).")
    ap("")
    ap("**Caveats.**")
    ap("")
    if wasted.caveats:
        for caveat in wasted.caveats:
            ap(f"- {caveat}")
    else:
        ap("- None for this window.")
    ap(
        "- A backend restart with no dispatch in flight leaves no eviction "
        "event, so the restart-free flag is a lower bound on restarts."
    )
    ap(
        "- The attribution rules, abandoned-prefill model and backend "
        "accounting are computed by "
        "`proxy/scripts/analyse_prefill_deadline_residual.py`; this report "
        "consumes its payload rather than recomputing them."
    )


def _append_prefill_regression_section(ap, summary: AnalysisResult) -> None:
    """Append the ``## Prefill admission regression`` section (AC4 checks).

    The cold-prefill admission budget (LP-0MVN3KMGI009BZ0D) is certified over
    a 24 h window by four checks, which used to require hand-written log
    scans. They are rendered together here, with the deadline count split into
    ``user`` and agent ``audit`` traffic (LP-0MVOAQDB4002D56G) because audit
    gate runs are real inference but not the workload the budget is priced
    for. Omitted entirely when every check is zero, like the report's other
    conditional sections.
    """
    deadline_events = len(getattr(summary, "prefill_deadline_events", []) or [])
    by_class = _prefill_deadline_by_class(summary)
    budget_refusals = sum(
        1
        for e in getattr(summary, "local_admission_events", []) or []
        if getattr(e, "decision", None) == "reject"
        and (getattr(e, "reason", None) or "") == "prefill_budget_exceeded"
    )
    wasted = _wasted_prefill_tokens(summary)
    exhausted = len(getattr(summary, "provider_exhausted_events", []) or [])
    upstream_503 = sum(
        1
        for e in getattr(summary, "error_events", []) or []
        if getattr(e, "kind", None) == "upstream_http_error"
        and getattr(e, "status", None) == 503
    )
    if not any((deadline_events, budget_refusals, wasted, exhausted, upstream_503)):
        return

    evictions = list(getattr(summary, "eviction_after_acceptance_events", []) or [])
    ap("")
    ap("## Prefill admission regression")
    ap("")
    ap("Cold-prefill admission budget checks (LP-0MVN3KMGI009BZ0D AC4). "
       "`user` / `audit` splits the deadline count by session id: `audit-*` "
       "sessions are agent audit runs, not user traffic.")
    ap("")
    ap("| Check | Value | Meaning |")
    ap("|---|---|---|")
    ap(f"| `prefill_deadline_exceeded` | {deadline_events} "
       f"(user {by_class['user']} / audit {by_class['audit']}) | "
       "admitted local prefills cancelled at the deadline |")
    ap(f"| `prefill_budget_exceeded` refusals | {budget_refusals} | "
       "over-budget prompts refused at admission (never dispatched) |")
    ap(f"| Wasted prefill tokens | {wasted} | "
       "tokens computed then discarded by deadline cancellations |")
    ap(f"| Provider exhaustion | {exhausted} | "
       "client-visible `All providers exhausted` failures |")
    ap(f"| Upstream `status=503` | {upstream_503} | provider-side 5xx responses |")
    if evictions:
        ap("")
        ap("Post-acceptance evictions in the window, by reason "
           "(`local_evictions_after_acceptance`):")
        ap("")
        ap("| Reason | Count |")
        ap("|---|---|")
        for reason, count in Counter(
            ev.reason or UNKNOWN_LABEL for ev in evictions
        ).most_common():
            ap(f"| {reason} | {count} |")


def _append_chain_end_section(ap, summary: AnalysisResult) -> None:
    """Append the ``## Chain-end outcomes`` section (LP-0MW0KZR7A003UFQK AC3).

    A model whose whole fallback chain cannot serve ends one of two ways, and
    the two are *not* interchangeable:

    - ``Chain exhausted ... holding <N>s`` — the proxy waits the bounded hold
      before retrying the chain. Real latency, counted here as a hold.
    - ``chain_planned_unavailable ... hold=skipped
      reason=deterministic_residual_chain`` — every remaining provider was
      deterministically skipped or terminally refused, so no wait could change
      the outcome and the error was returned immediately.

    Before the fail-fast existed the second shape was invisible: it took the
    full ``chain_hold_seconds x chain_hold_max_cycles`` budget and only the
    hold line remained, so "a call that could never succeed burned 900 s" and
    "a call was legitimately held" were indistinguishable in the report
    (measured 2026-11-03 08:41: three holds on a chain where every provider
    was skipped for a reason hours-to-days away). The table therefore reports
    the fail-fast count separately and says explicitly that it is **not**
    hold latency.

    Omitted entirely when the window holds no chain-end event, like the
    report's other conditional sections.
    """
    holds = list(getattr(summary, "chain_hold_events", []) or [])
    fail_fast = list(getattr(summary, "chain_planned_unavailable_events", []) or [])
    if not holds and not fail_fast:
        return

    hold_seconds = sum(float(getattr(ev, "hold_seconds", 0.0) or 0.0) for ev in holds)
    ap("")
    ap("## Chain-end outcomes")
    ap("")
    ap("`chain_hold` is the bounded wait before retrying a chain that may heal; "
       "`chain_planned_unavailable` is the fail-fast refusal of a chain that "
       "provably cannot serve. **A fail-fast refusal costs no hold latency and "
       "is never counted as one.**")
    ap("")
    ap("| Outcome | Count | Meaning |")
    ap("|---|---|---|")
    ap(f"| `chain_hold` | {len(holds)} "
       f"({hold_seconds:.0f} s planned) | "
       "chain exhausted, holding before the next cycle (may still succeed) |")
    ap(f"| `chain_planned_unavailable` | {len(fail_fast)} | "
       "provably dead residual chain: error returned immediately, no hold |")
    if fail_fast:
        by_reason = Counter(
            (getattr(ev, "reason", None) or UNKNOWN_LABEL) for ev in fail_fast
        )
        ap("")
        ap("Fail-fast refusals by reason:")
        ap("")
        ap("| Reason | Count |")
        ap("|---|---|")
        for reason, count in by_reason.most_common():
            ap(f"| `{reason}` | {count} |")
        resets = sorted(
            {
                int(ev.retry_after)
                for ev in fail_fast
                if getattr(ev, "retry_after", None) is not None
            }
        )
        if resets:
            ap("")
            ap("Advertised `Retry-After` on those refusals (earliest known "
               "reset, seconds): " + ", ".join(str(r) for r in resets) + ".")


def _append_admission_bucket_section(ap, summary: AnalysisResult) -> None:
    """Append the ``## Admission verdicts by rate bucket and prompt band`` section.

    LP-0MVS9YKHL007UBBZ (parent LP-0MVS8T6F4006DGG3): the contended-pricing
    fix prices a contended admission against the contended rate bucket and
    falls back to the solitary window (logged ``rate_bucket=solitary_fallback``)
    while that window is uncalibrated. Surfacing the split here makes a
    regression to the optimistic rate visible in the standard report instead
    of requiring ad-hoc log archaeology, and the per-band conversion counts
    are read against the same bands the admission-conversion harness
    (``scripts/prefill_admission_conversion.py``) reports.

    Omitted entirely when the window holds no guard decision, like the
    report's other conditional sections. Buckets/bands with no verdict are
    omitted rather than zero-filled: an absent ``contended`` row means the
    guard never priced a contended admission, which is itself the signal.
    """
    breakdown = aggregation.admission_breakdown(summary)
    by_bucket = breakdown["by_rate_bucket"]
    by_band = breakdown["by_token_band"]
    if not by_bucket and not by_band:
        return

    ap("")
    ap("## Admission verdicts by rate bucket and prompt band")
    ap("")
    ap("`local_admission_guard` decisions in the window, split by the pricing "
       "bucket the prefill ETA was calibrated from (`rate_bucket`) and by the "
       "new-token bands the admission-conversion harness "
       "(`scripts/prefill_admission_conversion.py`) measures. `contended` "
       "prices against the contended window; `solitary_fallback` means the "
       "contended window was uncalibrated so the solitary window was used — "
       "the deliberately-optimistic residual case, so a high "
       "`solitary_fallback` share is the signal that the contended window "
       "still needs samples. `unknown` is a pre-change line with no bucket "
       "field (or a banded line with no priced `new_tokens`).")
    ap("")
    ap("### By pricing rate bucket")
    ap("")
    ap("| Rate bucket | Admitted | Refused | Refused share |")
    ap("|---|---:|---:|---:|")
    for bucket, verdicts in by_bucket.items():
        total = verdicts["admit"] + verdicts["reject"]
        ap(f"| {bucket} | {verdicts['admit']} | {verdicts['reject']} | "
           f"{_pct(verdicts['reject'], total):.1f}% |")
    ap("")
    ap("### By new-token band (conversion-harness bands)")
    ap("")
    ap("| Band | Admitted | Refused | Conversions | Unconverted | Conversion share |")
    ap("|---|---:|---:|---:|---:|---:|")
    for band, entry in by_band.items():
        share = entry["conversion_share"]
        share_cell = f"{share * 100:.1f}%" if share is not None else "-"
        ap(f"| {band} | {entry['admit']} | {entry['reject']} | "
           f"{entry['converted']} | {entry['unconverted']} | {share_cell} |")
    ap("")
    ap("Conversions join a session's `decision=admit` to a later **local** "
       "first byte (`dispatch_first_byte_ms`); an admitted session with no "
       "local first byte counts as unconverted, and a remote first byte never "
       "converts a local admission. A band with no admitted session shows `-` "
       "rather than 0%.")


def _append_hold_cycle_section(ap, summary: AnalysisResult) -> None:
    """Append the ``## Hold-cycle re-emissions`` section to the report.

    ``routing_skip_local`` events logged with ``chain_hold_cycle > 0`` are
    re-emissions of a single held request restarted across chain-hold cycles
    (LP-0MU5AIAAY003KVM0), not genuine new client demand. Aggregation keeps
    them out of every demand/local-skip counter (the hourly ``local_skip``
    totals, the ``routing_skip_local reasons`` table, and its percentages);
    this section surfaces them separately so an operator can tell a stuck
    hold from a client retry storm. Omitted when the window has no hold-cycle
    re-emissions.

    Background on the demand-vs-re-emission distinction: cycle 0 is the first
    (pre-hold) cycle and is genuine demand; every hold-restart increments the
    cycle, so ``cycle > 0`` skips are the same request held
    (``chain_hold_max_cycles`` bounds the re-emissions).
    """
    events = summary.hold_cycle_routing_skip_events
    if not events:
        return
    ap("")
    ap("## Hold-cycle re-emissions")
    ap("")
    ap("`routing_skip_local` events with `chain_hold_cycle>0` are re-emissions "
       "of a request held across chain-hold cycles (LP-0MU5AIAAY003KVM0), not "
       "genuine new client demand. They are excluded from the local-skip "
       "counts, the `routing_skip_local reasons` table, and the fallback / "
       "demand ratios in this report, and surfaced here separately so a stuck "
       "hold is distinguishable from a client retry storm.")
    ap("")
    ap(f"- Hold-cycle routing-skip re-emissions: **{len(events)}** "
       "(the cycle-0 occurrence of each held request is still counted in the "
       "demand aggregates above)")
    by_session: Counter = Counter()
    for ev in events:
        by_session[ev.session or UNKNOWN_LABEL] += 1
    ap("")
    ap("| Session | Re-emissions |")
    ap("|---|---|")
    for session, count in by_session.most_common():
        ap(f"| {session} | {count} |")


def _append_error_section(ap, summary: AnalysisResult) -> None:
    """Append the ``## Error analysis`` section to the report.

    Taxonomy table (error type, count, evidence excerpt) plus a
    ``### Provider/model breakdown`` table (error type × provider × model ×
    count) and a pointer to the remediation recommendations and the
    ``errors.csv`` / ``errors.json`` artifacts. The section is omitted when
    the window has no error events.
    """
    if not summary.error_events:
        return
    ap("")
    ap("## Error analysis")
    ap("")
    ap("| Error type | Status | Count | Evidence excerpt |")
    ap("|---|---|---|---|")
    counts = summary.error_counts
    for kind, count in counts.most_common():
        first = next((e for e in summary.error_events if e.kind == kind), None)
        excerpt = ""
        if first and first.raw:
            excerpt = first.raw.strip()
            if len(excerpt) > 100:
                excerpt = excerpt[:100] + "…"
        # Split upstream HTTP errors into one row per status code.
        if kind == "upstream_http_error":
            by_status = {}
            for e in summary.error_events:
                if e.kind == "upstream_http_error" and e.status is not None:
                    by_status[e.status] = by_status.get(e.status, 0) + 1
            for status, scount in sorted(by_status.items()):
                ap(f"| {ERROR_TYPE_LABELS.get(kind, kind)} | {status} | {scount} | `{excerpt}` |")
            unlabeled = count - sum(by_status.values())
            if unlabeled > 0:
                ap(f"| {ERROR_TYPE_LABELS.get(kind, kind)} | - | {unlabeled} | `{excerpt}` |")
            continue
        ap(f"| {ERROR_TYPE_LABELS.get(kind, kind)} | - | {count} | `{excerpt}` |")
    ap("")
    ap("### Provider/model breakdown")
    ap("")
    ap("| Error type | Provider | Model | Count |")
    ap("|---|---|---|---|")
    pm = summary.error_provider_model_counts
    for (kind, provider, model), count in sorted(
        pm.items(),
        key=lambda kv: (-kv[1], kv[0][0], kv[0][1] or "", kv[0][2] or ""),
    ):
        label = ERROR_TYPE_LABELS.get(kind, kind)
        ap(f"| {label} | {provider or '-'} | {model or '-'} | {count} |")
    ap("")
    # Upstream errors broken out by HTTP status code.
    if summary.upstream_error_by_status:
        ap("### Upstream HTTP error breakdown by status")
        ap("")
        ap("| Status | Count | Provider breakdown |")
        ap("|---|---|---|")
        for status, count in sorted(summary.upstream_error_by_status.items()):
            providers = ", ".join(
                f"{p} ({c})"
                for p, c in sorted(
                    summary.upstream_error_by_status_provider.get(status, {}).items(),
                    key=lambda kv: -kv[1],
                )
            )
            ap(f"| {status} | {count} | {providers} |")
        ap("")
    # Enriched stream-error coverage (LP-0MT6322OT00900OX): when stream
    # finish errors carry the informative error payload, report it so the
    # operator can verify informative-error coverage without grepping logs.
    enriched = [
        e for e in summary.error_events
        if e.kind == "stream_finish_error" and e.error_type
    ]
    if enriched:
        types = sorted({e.error_type for e in enriched if e.error_type})
        ap(
            f"- {len(enriched)} of the `stream_finish_error` events carry the enriched error "
            f"payload (types: {', '.join(types) or 'n/a'}) — informative-error fallback is "
            "reaching the log line."
        )
    # Root-cause breakdown (LP-0MUQO862C004UT7T): render the F1 classification
    # for stream errors so the operator sees which residual cause dominates
    # (e.g. a stall-after-content terminal class vs restart kills).
    root_causes = summary.root_cause_counts
    if root_causes:
        ap("### Root-cause breakdown")
        ap("")
        ap("| Error type | Root cause | Count |")
        ap("|---|---|---|")
        for kind in sorted(root_causes):
            label = ERROR_TYPE_LABELS.get(kind, kind)
            for rc, count in sorted(
                root_causes[kind].items(), key=lambda kv: (-kv[1], kv[0])
            ):
                ap(f"| {label} | {rc} | {count} |")
        ap("")
    ap(
        f"- {len(summary.error_events)} error event(s) in window — see `errors.csv` / `errors.json` "
        "and the remediation recommendations below (recovery-first silent continue, informative-error "
        "fallback, local context pressure, upstream HTTP status-specific remediation)."
    )


def _fmt_duration(seconds: float) -> str:
    """Format seconds as ``Hh MMm`` (or ``Ns`` when under a minute)."""
    seconds = round(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


# A window-edge hour bucket shorter than this gets no row of its own
# (LP-0MX1QGIMP008RTS6): its start and end render to the same ``HH:MM`` label
# (the daily ``05:00:01 -> 05:00:01`` window leaves a one-second trailing
# bucket, rendered ``05:00-05:00``), so the row can only ever read as a
# meaningless ``0 %`` hour and skews any average a reader takes over the rows.
# Its activity is still accumulated into the ``Totals`` row and the
# window-level state, so no window figure is lost.
HOUR_ROW_MIN_SECONDS = 60


def _is_degenerate_hour_row(start: datetime, end: datetime) -> bool:
    """True for a sub-minute hour bucket whose ``HH:MM-HH:MM`` label collapses.

    Only a window-edge bucket can be this short (the absolute-hour buckets in
    between are a full hour), and such a sliver renders a label whose start
    and end are the same minute — e.g. ``05:00-05:00`` for the one-second tail
    of the daily ``05:00:01 -> 05:00:01`` window (LP-0MX1QGIMP008RTS6).
    """
    return (end - start).total_seconds() < HOUR_ROW_MIN_SECONDS


def _busy_cell(busy: float, window: float) -> str:
    return f"{_fmt_duration(busy)} ({busy / window * 100:.1f}%)" if window else f"{_fmt_duration(busy)}"


# Per-hour activity columns for the ``## Summary by hour`` table
# (LP-0MTYAZFGN003BYQS): internal counter key -> display label. Counted from
# each event's own timestamp, so long-running sessions contribute to every
# hour they touch instead of only their first-request hour.
ACTIVITY_COLUMNS = (
    ("requests_started", "Requests started"),
    ("local_attempts", "Local attempts"),
    ("local_served", "Local served"),
    ("local_dispatch_attempts", "Local dispatch"),
    ("local_denials", "Lease denials"),
    ("fallbacks", "Fallbacks"),
    ("local_skip", "Local-skip"),
)

# Footnote defining the ``State`` column's vocabulary
# (LP-0MVKUKG3F0035I85). Rendered once, immediately after the table, so the
# operator can decode ``lease-blocked``/``prefill-only-no-decode`` rows without
# consulting REFERENCE.md.
AVAILABILITY_FOOTNOTE = (
    "_Hour state (derived only from the logs; states are not exclusive and are "
    "`+`-joined when several apply):_"
)
AVAILABILITY_STATE_NOTES = (
    (
        aggregation.AVAILABILITY_SERVING,
        "at least one local stream completed (a local `Stream finished`), so the "
        "local model actually decoded tokens.",
    ),
    (
        aggregation.AVAILABILITY_PREFILL_ONLY_NO_DECODE,
        "local work was dispatched (`[local] POST` to llama-server) but no local "
        "stream completed, so prompts were prefilled without any decode.",
    ),
    (
        aggregation.AVAILABILITY_LEASE_BLOCKED,
        "local demand was refused because another session held the local dispatch "
        "lease (`local_dispatch_denied` / `reason=local_lease_active`).",
    ),
    (
        aggregation.AVAILABILITY_IDLE,
        "no local dispatch attempt, no refusal and no completed local stream: no "
        "local demand at all (a wedged or refused hour is never reported idle).",
    ),
)


def _session_classification(s: SessionStats) -> str:
    """Journey classification of one session (``local_only`` / ``fell_back``
    / ``remote_only``), matching the Session summary table's definitions:

    - ``local_only`` — never used a remote provider (``remote_requests == 0``);
    - ``fell_back`` — started local and moved to remote
      (``remote_move_time`` set, LP-0MTFO210Q0044TTF: the session's journey
      applies to the whole session regardless of when the fallback occurred);
    - ``remote_only`` — never used local (``local_requests == 0`` and remote
      traffic).

    The three buckets are mutually exclusive and partition all sessions
    (every session has at least one in-window ``Stream started``).
    """
    if s.remote_requests == 0:
        return "local_only"
    if s.fell_back:
        return "fell_back"
    return "remote_only"


def _hourly_session_classification(sessions: list[SessionStats]) -> dict[datetime, Counter]:
    """Session-classification counts keyed by the session's start hour.

    Each session is counted once, in the **absolute top-of-hour** bucket in
    which its **first request** (first in-window ``Stream started``) began.
    Retained for the JSON summary (``hourly_session_classification``); the
    report table itself now uses the per-hour activity counters
    (LP-0MTYAZFGN003BYQS). Absolute-hour keying matches
    ``BusyStats.hourly_busy``, so a rolling window never collides two
    different days' same hour-of-day.
    """
    by_hour: dict[datetime, Counter] = {}
    for s in sessions:
        key = s.start.replace(minute=0, second=0, microsecond=0)
        by_hour.setdefault(key, Counter())[_session_classification(s)] += 1
    return by_hour


def _append_summary_by_hour(ap, summary: AnalysisResult) -> None:
    """Append the ``## Summary by hour`` table (after the scorecard block).

    The performance scorecard and its detail block are the report's first
    sections (LP-0MW1BUA2M0005QRV, LP-0MW1BUAEG006FMHX); this table follows
    them and still precedes the Session summary.

    One row per **absolute wall-clock hour** of the report window
    (window-bounded buckets, partial first/last hours truncated to the
    window edges, idle hours listed), with a **GPU computing (attributable)**
    column carrying the per-hour `gpu:computing_workload:bool` share (power
    ≥ 90 W **and** ≥ 1 busy local slot) produced only by
    `scripts/gpu_utilisation.py` — the same measure as the scorecard's
    `gpu_busy` row, so the two tables cannot disagree; an hour with no observed
    instants reads `unknown`, never a fabricated `0 %` (LP-0MWG7KQVZ008DBZM).
    Seven per-hour **activity** columns are counted by each
    event's own timestamp (LP-0MTYAZFGN003BYQS): ``Requests started`` (all
    ``Stream started`` events), ``Local attempts`` (``Stream started`` with
    ``provider=local``), ``Local served`` (``Stream finished`` with
    ``provider=local``), ``Fallbacks`` (``Fallback triggered`` events), and
    ``Local-skip`` (``routing_skip_local`` events). ``Local dispatch`` (every
    ``[local] POST`` attempt to llama-server, LP-0MVKUKG3F0035I85) and
    ``Lease denials`` (``local_dispatch_denied`` refusals) were added so the
    ``State`` column's verdict is auditable from the row itself. A window-edge
    bucket shorter than a minute renders no row — its ``HH:MM-HH:MM`` label
    would collapse (``05:00-05:00``) and read as a meaningless ``0 %`` hour
    (LP-0MX1QGIMP008RTS6) — but its activity still counts in the ``Totals``
    row and the window-level state. A **State**
    column (LP-0MVKUKG3F0035I85) sits next to ``Hour``, carrying the
    availability classification (``serving`` / ``prefill-only-no-decode`` /
    ``lease-blocked`` / ``idle``, ``+``-joined when several apply) so an hour
    whose gate was wedged no longer reads as an idle hour; the state
    vocabulary is defined in the footnote printed after the table. Buckets are
    keyed by absolute hour, so a rolling window that straddles an hour emits
    two distinct edge partials rather than two rows sharing one hour-of-day
    bucket. Always rendered — also when the window has no local traffic (the
    attributable column then reads ``unknown`` without GPU telemetry); with no
    events at all the body shows a ``No data`` note. Ends with a Totals row:
    the window-level state (the classification of the summed window evidence),
    the window-level attributable share, and the sum of each activity column
    over the window.
    """
    sessions = list(summary.sessions.values())
    attributable_by_hour = _hourly_attributable(summary.gpu_busy)
    end = summary.window_end
    has_data = bool(sessions) or bool(summary.hourly_activity)

    ap("")
    ap("## Summary by hour")
    ap("")
    # State column (LP-0MVKUKG3F0035I85): per-hour availability classification
    # derived only from the logs (serving / prefill-only-no-decode /
    # lease-blocked / idle), so a wedged gate stops reading as an idle hour.
    # Placed next to ``Hour`` so the operator sees the outage before the
    # activity columns. ``GPU computing (attributable)`` replaces the former
    # log-derived ``Busy``/``%`` pair (LP-0MWG7KQVZ008DBZM): the hourly "how
    # much GPU did we use" figure is now the same attributable share the
    # scorecard reports, not a second, log-only definition.
    ap(
        "| Hour | State | GPU computing (attributable) | "
        + " | ".join(label for _, label in ACTIVITY_COLUMNS)
        + " |"
    )
    ap("|" + "---|" * (3 + len(ACTIVITY_COLUMNS)))
    activity_totals: Counter = Counter()
    window_evidence = Counter()
    if not has_data:
        ap("| _No session data in window._ |" + " - |" * (2 + len(ACTIVITY_COLUMNS)))
    else:
        # Window-bounded hour buckets keyed by ABSOLUTE hour
        # (LP-0MTYAZFGN003BYQS): each bucket's key is the top of its hour, so
        # the two edge partials of a rolling window never share a key and no
        # duration is double-counted. The attributable share covers the same
        # absolute-hour buckets, produced by ``scripts/gpu_utilisation.py``.
        cursor = summary.window_start
        while cursor < end:
            bucket_key = cursor.replace(minute=0, second=0, microsecond=0)
            bucket_end = min(bucket_key + timedelta(hours=1), end)
            counts = summary.hourly_activity.get(bucket_key, Counter())
            for key in aggregation.AVAILABILITY_COUNTERS:
                window_evidence[key] += counts.get(key, 0)
            cells = []
            for key, _label in ACTIVITY_COLUMNS:
                value = counts.get(key, 0)
                activity_totals[key] += value
                cells.append(str(value))
            if _is_degenerate_hour_row(cursor, bucket_end):
                # Sub-minute edge sliver: no row (its label would collapse),
                # but its activity stays in ``activity_totals`` above and its
                # evidence in ``window_evidence``, so ``Totals`` and the
                # window state remain complete (LP-0MX1QGIMP008RTS6).
                cursor = bucket_end
                continue
            state = aggregation.hour_availability(bucket_key, counts).label
            gpu_cell = _hourly_attributable_cell(
                attributable_by_hour.get(int(bucket_key.timestamp()))
            )
            ap(
                f"| {cursor:%H:%M}-{bucket_end:%H:%M} | {state} | {gpu_cell} | "
                + " | ".join(cells)
                + " |"
            )
            cursor = bucket_end

    window_state = aggregation.classify_hour(
        summary.window_start,
        local_dispatch_attempts=window_evidence.get("local_dispatch_attempts", 0),
        local_served=window_evidence.get("local_served", 0),
        local_denials=window_evidence.get("local_denials", 0),
        lease_active_fallbacks=window_evidence.get("lease_active_fallbacks", 0),
    ).label
    window_gpu = summary.gpu_busy
    window_gpu_cell = (
        f"{window_gpu.busy_pct:.1f}%" if window_gpu is not None
        else HOURLY_ATTRIBUTABLE_UNKNOWN
    )
    ap(
        f"| Totals | {window_state} | {window_gpu_cell} | "
        + " | ".join(str(activity_totals.get(key, 0)) for key, _label in ACTIVITY_COLUMNS)
        + " |"
    )
    ap("")
    ap(
        "`GPU computing (attributable)` is the share of that hour in which the "
        "GPU drew ≥ 90 W **and** at least one local llama-server slot was "
        "busy (`gpu:computing_workload:bool`, on a 15 s grid) — our local "
        "model's GPU work, produced only by `scripts/gpu_utilisation.py`. It "
        "is the same measure as the scorecard's `gpu_busy` row, bucketed per "
        "hour, so the two tables cannot disagree. An hour with no observed "
        "instants reads `unknown` (never a fabricated `0 %`), and the "
        "`Totals` cell is the window-level attributable share. A window-edge "
        "sliver shorter than a minute is not given a row of its own — its "
        "`HH:MM-HH:MM` label would collapse (e.g. `05:00-05:00`) and read as a "
        "meaningless `0 %` hour — but its activity is still included in "
        "`Totals` and in the window-level state. The `State` "
        "column and the activity columns remain log-derived from proxy events; "
        "the log-derived `local_busy` (`dispatch → finish`) capacity figure is "
        "reported in the Local model utilization section, not here."
    )
    ap("")
    ap(AVAILABILITY_FOOTNOTE)
    for state_name, note in AVAILABILITY_STATE_NOTES:
        ap(f"- `{state_name}` — {note}")


#: The row label carrying the one reported GPU-activity measure. The docs
#: quote it verbatim (``proxy/tests/test_monitoring_deployment.py``), so it is
#: defined once here rather than repeated in renderers.
GPU_ATTRIBUTABLE_ROW_LABEL = (
    "GPU computing — attributable (power ≥ 90 W and a busy local slot)"
)

#: Rendered in the hourly table when an hour has no observed GPU instants —
#: never a fabricated ``0 %`` (coverage honesty).
HOURLY_ATTRIBUTABLE_UNKNOWN = "unknown"


def _hourly_attributable(gpu: object | None) -> dict[int, object]:
    """Map each absolute hour's unix start to its attributable share.

    The shares come from the single producer via :mod:`gpu_busy`
    (``GpuBusyResult.hourly_shares``), never re-derived here. Empty when the
    window had no GPU telemetry, so every hour reads ``unknown``.
    """
    shares = getattr(gpu, "hourly_shares", None) or []
    return {int(share.hour_start): share for share in shares}


def _hourly_attributable_cell(share: object | None) -> str:
    """Render one hour's attributable figure, or ``unknown`` when unobserved."""
    if share is None:
        return HOURLY_ATTRIBUTABLE_UNKNOWN
    pct = getattr(share, "attributable_pct", None)
    if pct is None:
        return HOURLY_ATTRIBUTABLE_UNKNOWN
    return f"{pct:.1f}%"


def _append_busy_section(ap, summary: AnalysisResult, schedule: bucketing.SlotSchedule) -> None:
    """Append the ``## Local model utilization`` section to the report.

    Busy is the union of **dispatch → finish** intervals (prefill + decode,
    LP-0MVJN9H2I00116FP): at least one local slot occupied from the stream's
    back-calculated dispatch time until its ``Stream finished`` line. The
    definition change is stated in the section header, the previous
    decode-only figure is retained as the labelled **lower bound**, and the
    dispatch → finish union is the labelled **upper bound** (a stream with no
    first-byte line contributes its decode interval only, so the upper bound
    is never overstated). All figures — busy/idle, total compute
    (slot-seconds), concurrency, and the fast/cheap split — are computed on
    the new intervals. The section is omitted when the window has no local
    traffic. (The former hourly busy profile moved above the Session summary
    as the ``## Summary by hour`` table, LP-0MTFO210Q0044TTF; the performance
    scorecard, LP-0MW1BUA2M0005QRV, now precedes it.)
    """
    if summary.busy is None:
        return
    b = summary.busy
    ap("")
    ap("## Local model utilization")
    ap("")
    ap("Busy = at least one local slot active **from dispatch to finish** "
       "(prefill + decode). This redefines busy: it previously counted decode only "
       "(`Stream started` → `Stream finished`), which excluded prompt processing. "
       "The decode-only figure is retained below as the lower bound.")
    ap("")
    ap("| Metric | Total | Standard | Low |")
    ap("|---|---|---|---|")
    fast_win = b.fast_window_seconds or 0.0
    cheap_win = b.cheap_window_seconds or 0.0
    ap(f"| Busy time — upper bound (dispatch → finish) | "
       f"{_busy_cell(b.busy_seconds, b.window_seconds)} | "
       f"{_busy_cell(b.fast_busy_seconds, fast_win)} | {_busy_cell(b.cheap_busy_seconds, cheap_win)} |")
    ap(f"| Decode-only busy — lower bound (`Stream started` → finish) | "
       f"{_busy_cell(b.decode_busy_seconds, b.window_seconds)} | "
       f"{_busy_cell(b.decode_fast_busy_seconds, fast_win)} | "
       f"{_busy_cell(b.decode_cheap_busy_seconds, cheap_win)} |")
    ap(f"| Prefill busy (upper − lower) | {_fmt_duration(b.prefill_busy_seconds)} | - | - |")
    ap(f"| Idle time | {_busy_cell(b.idle_seconds, b.window_seconds)} | "
       f"{_busy_cell(fast_win - b.fast_busy_seconds, fast_win)} | "
       f"{_busy_cell(cheap_win - b.cheap_busy_seconds, cheap_win)} |")
    ap(f"| Streams served | {b.streams} | - | - |")
    ap(f"| Avg stream duration | {b.avg_stream_duration:.1f}s | - | - |")
    ap(f"| Total compute (slot-time) | {_fmt_duration(b.total_compute_seconds)} | - | - |")
    ap(f"| Avg concurrency (while busy) | {b.avg_concurrency:.2f} | - | - |")
    ap(f"| Peak concurrency | {b.peak_concurrency} | - | - |")
    # Attributable GPU computing (power ≥ 90 W and a busy local slot), the one
    # reported GPU-activity measure (LP-0MWG7KQVZ008DBZM). Produced only by
    # ``scripts/gpu_utilisation.py`` and consumed here, never re-derived.
    gpu = summary.gpu_busy
    if gpu is not None:
        gpu_cell = _busy_cell(gpu.busy_seconds, gpu.total_seconds)
        unknown_pct = getattr(gpu, "unknown_pct", 0.0)
        if unknown_pct > 0:
            gpu_cell += f", unknown {unknown_pct:.1f}%"
        ap(f"| {GPU_ATTRIBUTABLE_ROW_LABEL} | {gpu_cell} | - | - |")
    ap("")
    ap(f"_Bounds: lower = {aggregation.BUSY_LOWER_BOUND_LABEL}; upper = "
       f"{aggregation.BUSY_UPPER_BOUND_LABEL}. {b.prefill_extended_streams} of "
       f"{b.streams} stream(s) contributed a measured prefill (a first-byte line); "
       "the rest fall back to their decode interval, so the upper bound is never "
       "overstated. The count covers the paired streams whose busy interval "
       "falls inside the window, so it never exceeds Streams served; the "
       "`Prefill vs decode` Samples column counts first-byte samples anchored "
       "in the window, unfinished streams included, and may legitimately exceed "
       "Streams served._")
    if b.unfinished_streams or b.pre_window_unfinished:
        ap("")
        ap(f"_Note: {b.unfinished_streams} local stream(s) started inside the window "
           "(or within its 1h busy-pairing margin) without a logged "
           "`Stream finished` in the available logs (aborted or still running); "
           "their compute time is unknown, so busy time is a conservative lower bound._")
        if b.pre_window_unfinished:
            ap(f"_Additionally, {b.pre_window_unfinished} pre-window leftover stream(s) "
               f"started more than 1h before the window (from earlier windows) also lack a "
               f"logged `Stream finished`; they do not affect this window's busy time._")
    ap("")
    ap("Method: streams are paired exactly by their per-turn id (`turn=`) and, "
       "for pre-change lines without an id, per session FIFO across the "
       f"margin-widened event stream (48h collection margin, max({log_parser.BUSY_WINDOW_MARGIN} "
       "busy-pairing, 48h mode timeline)), each pair extended back to its "
       "back-calculated dispatch time (`ttft.ts - ttft_ms/1000`) when a "
       "`dispatch_first_byte_ms` line exists, then clipped to the window so "
       "boundary-crossing streams are counted exactly; unfinished streams are those "
       "started inside the window or within its 1h busy-pairing margin with no "
       "logged finish (earlier starts are pre-window leftovers); fast/cheap split "
       "follows the slot schedule.")
    # GPU-based attributable computing note (the single reported measure).
    if gpu is not None:
        ap("")
        ap("_The **GPU computing — attributable** row is the one reported "
           "GPU-activity measure: the share of the window in which the GPU "
           "drew ≥ 90 W **and** at least one local llama-server slot was "
           "busy (`gpu:computing_workload:bool`, evaluated every 15 s) — that "
           "is, our local model's work, not any GPU consumer's. It is "
           "produced only by `scripts/gpu_utilisation.py` and consumed here. "
           "Each 15 s instant across the window is counted as computing, "
           "idle or **unknown**, so a monitoring gap cannot inflate the "
           "figure; the row names the unknown share whenever the window is "
           "not fully observed. A single short task also fills a whole 15 s "
           "instance, so this is not sub-15-second precision. It is "
           "**hardware activity for our workload, not slot occupancy**: the "
           "log-derived `local_busy` (`dispatch → finish`) above is the "
           "capacity/contention figure that gates and alerts quote.")


def _phase_cell(value: float | None) -> str:
    """Format a slot-seconds percentile (``-`` when there are no samples)."""
    return f"{value:.1f}" if value is not None else "-"


def _phase_row(
    label: str,
    stats: aggregation.SlotSecondsStats | None,
    pct: float,
) -> str:
    """One phase row of the ``## Prefill vs decode`` table."""
    if stats is None or not stats.has_samples:
        return f"| {label} | - | - | - | - | - | - | 0 |"
    return (
        f"| {label} | {_fmt_duration(stats.total_seconds)} | {pct:.1f}% | "
        f"{_phase_cell(stats.p10)} | {_phase_cell(stats.p50)} | "
        f"{_phase_cell(stats.p90)} | {_phase_cell(stats.max_seconds)} | "
        f"{stats.count} |"
    )


def _phase_split(busy: aggregation.BusyStats) -> tuple[float, float, float, float]:
    """``(prefill_total, decode_total, combined, prefill_pct)`` in slot-seconds.

    ``combined`` is the measured phase slot-time (prefill + decode) and the
    returned prefill percentage is its complement-base, so
    ``prefill_pct + (100 - prefill_pct) == 100`` exactly.
    """
    prefill = busy.prefill_stats
    decode = busy.decode_stats
    prefill_total = prefill.total_seconds if prefill is not None else 0.0
    decode_total = decode.total_seconds if decode is not None else 0.0
    combined = round(prefill_total + decode_total, 1)
    prefill_pct = round(prefill_total / combined * 100.0, 1) if combined else 0.0
    return prefill_total, decode_total, combined, prefill_pct


def _append_prefill_vs_decode_section(ap, summary: AnalysisResult) -> None:
    """Append the ``## Prefill vs decode`` section to the report.

    Splits local phase **slot time** into prefill (dispatch → first byte) and
    decode (first byte → finish), each as an absolute slot-seconds total and as
    a percentage of the combined phase slot-time (always summing to 100%),
    with p10/p50/p90/max per phase (LP-0MVJNDOUU0059MMO). Every figure is
    slot-seconds — the integral of concurrency — never wall-clock, which the
    header states explicitly. A window without prefill samples prints a named
    reason and points at the llama-server eval-timing diagnostic instead of
    leaving an unattributed blank; a window without local traffic prints a
    named "no local traffic" reason.
    """
    ap("")
    ap("## Prefill vs decode")
    ap("")
    busy = summary.busy
    if busy is None:
        ap(
            "_No local traffic in window: no local slot time to attribute to "
            "prefill or decode._"
        )
        return
    ap(
        "Where local slot time goes, by phase. Every figure here is "
        "**slot-seconds** — the integral of concurrency (the sum of the "
        "per-stream phase durations), **not wall-clock**: two concurrent 10 s "
        "prefills are 20 slot-seconds but only 10 s of wall clock. The phase "
        "totals are therefore not comparable with the wall-clock busy/idle "
        "figures in `## Local model utilization`."
    )
    ap("")
    ap(
        "| Phase | Slot-seconds | % of phase slot-time | p10 (s) | Median (s) "
        "| p90 (s) | Max (s) | Samples |"
    )
    ap("|---|---|---|---|---|---|---|---|")
    prefill = busy.prefill_stats
    decode = busy.decode_stats
    _prefill_total, _decode_total, combined, prefill_pct = _phase_split(busy)
    decode_pct = round(100.0 - prefill_pct, 1) if combined else 0.0
    ap(_phase_row("Prefill (dispatch → first byte)", prefill, prefill_pct))
    ap(_phase_row("Decode (first byte → finish)", decode, decode_pct))
    known = (prefill.count if prefill is not None else 0) + (
        decode.count if decode is not None else 0
    )
    total_pct = "100.0%" if combined else "-"
    ap(f"| Total | {_fmt_duration(combined)} | {total_pct} | - | - | - | - | {known} |")
    ap("")
    ap(
        "Percentages are of the combined measured phase slot-time (prefill + "
        "decode) and always sum to 100.0%. A phase the logs cannot measure is "
        "excluded from the percentiles and totals rather than counted as 0 s."
    )
    unknown_parts: list[str] = []
    if prefill is not None and prefill.unknown_count:
        unknown_parts.append(f"{prefill.unknown_count} unknown prefill")
    if decode is not None and decode.unknown_count:
        unknown_parts.append(
            f"{decode.unknown_count} unknown decode (no `Stream finished`)"
        )
    if unknown_parts:
        ap("")
        ap(
            "_Unknown phase durations (aborted or still-running streams): "
            f"{', '.join(unknown_parts)}; they are excluded from the "
            "percentiles and totals rather than counted as 0 s._"
        )
    if prefill is None or not prefill.has_samples:
        if prefill is None:
            reason = (
                "no local TTFT events were supplied to the analysis, so no "
                "`dispatch_first_byte_ms` first-byte line was available"
            )
        else:
            reason = (
                f"none of the {prefill.stream_count} local stream(s) carried "
                "a `dispatch_first_byte_ms` first-byte line "
                f"({prefill.unknown_count} unknown prefill)"
            )
        if combined:
            tail = (
                f"the decode figures above are {decode_pct:.1f}% of measured "
                "phase slot-time only"
            )
        else:
            tail = "no phase slot time could be measured"
        ap("")
        ap(
            f"_No prefill samples in window — {reason}. Prefill slot-time is "
            f"unattributed; {tail}. For the llama-server-side breakdown see "
            "the `## Decode speed` / `## Prompt eval speed` eval-timing "
            "diagnostic sections._"
        )


def _delta_cell(value: float | None, *, as_percent: bool = False) -> str:
    """Format a cross-check delta (one decimal, always signed).

    ``None`` renders as ``-`` so an unavailable phase never shows a fabricated
    ``0`` or ``100%`` (LP-0MVNWULLI006ZYXX AC4).
    """
    if value is None:
        return "-"
    return f"{value:+,.1f}%" if as_percent else f"{value:+,.1f}"


def _append_engine_cross_check_section(
    ap, summary: AnalysisResult, config: dict | None
) -> None:
    """Append the ``## Engine cross-check`` section to the report.

    Independently validates the report's most consequential local figures: the
    proxy-inferred per-phase slot-seconds from ``## Prefill vs decode`` are
    compared against llama-server's own summed per-task eval durations
    (``prompt eval time`` for prefill, ``eval time`` for decode), with the
    absolute delta and the percentage delta of the engine figure. The engine
    totals come from the same Qwen-attributed, in-window eval lines that feed
    the speed sections, so the port-attribution rules are reused unchanged.

    The section states explicitly that engine figures are **sums of per-task
    durations (slot-seconds), not wall-clock**, and therefore not comparable
    with ``busy_seconds`` / ``busy_pct`` (a merged union) — no arithmetic here
    mixes the two. A phase whose engine or proxy samples are missing renders an
    explicit "unavailable" note with the reason (reusing the parser's named
    empty-window diagnostics) and ``-`` deltas, never a misleading ``0`` or
    ``100%`` (AC 3 / AC 4).
    """
    check = engine_cross_check.compute(summary, config)
    ap("")
    ap("## Engine cross-check")
    ap("")
    ap(
        "Independent validation of the local phase slot-time above: the "
        "proxy-inferred prefill/decode slot-seconds compared against "
        "llama-server's own per-task eval timings, from the same Qwen-port "
        "attributed eval lines that feed `## Decode speed` / `## Prompt eval "
        "speed`."
    )
    ap("")
    ap(engine_cross_check.METRIC_CAVEAT)
    ap("")
    ap(engine_cross_check.WINDOW_APPROXIMATION)
    ap("")
    ap(
        "| Phase | Proxy-inferred slot-seconds | Engine seconds (summed per task) "
        "| Delta (s) | Delta (%) | Samples proxy/engine |"
    )
    ap("|---|---|---|---|---|---|")
    for phase, label in (
        (engine_cross_check.PHASE_PREFILL, "Prefill (`prompt eval time`)"),
        (engine_cross_check.PHASE_DECODE, "Decode (`eval time`)"),
    ):
        entry = check[phase]
        # A phase with no samples on either side renders ``-``, never a 0.
        proxy_cell = f"{entry['proxy_slot_seconds']:,.1f}" if entry["proxy_samples"] else "-"
        engine_cell = f"{entry['engine_seconds']:,.1f}" if entry["engine_samples"] else "-"
        samples_cell = f"{entry['proxy_samples']}/{entry['engine_samples']}"
        ap(
            f"| {label} | {proxy_cell} | {engine_cell} | "
            f"{_delta_cell(entry['delta_seconds'])} | "
            f"{_delta_cell(entry['delta_pct'], as_percent=True)} | {samples_cell} |"
        )
    ap("")
    if check["threshold_enabled"]:
        ap(
            f"Delta is proxy − engine; the percentage is of the engine figure (the "
            f"independent reference). Divergence threshold: **{check['threshold_pct']:.1f}%** "
            "absolute per phase (`local_engine_cross_check_threshold_pct` in "
            "`proxy/config.yaml`); a phase above it raises a warning recommendation."
        )
    else:
        ap(
            "Delta is proxy − engine; the percentage is of the engine figure (the "
            "independent reference). Divergence warnings are disabled "
            "(`local_engine_cross_check_threshold_pct: 0`)."
        )
    ap("")
    ap(engine_cross_check.INTERPRETATION)
    unavailable = [
        (phase, check[phase])
        for phase in engine_cross_check.PHASES
        if not check[phase]["available"]
    ]
    if unavailable:
        ap("")
        for phase, entry in unavailable:
            ap(f"_Unavailable — {phase}: {entry['reason']}._")
    dead = _dead_source_diagnostics(getattr(summary, "speed", None))
    if dead:
        ap("")
        _append_log_source_unhealthy_block(ap, dead)
    if check["divergent_phases"]:
        ap("")
        ap(
            "_Divergent phase(s): "
            + ", ".join(check["divergent_phases"])
            + f" — above the {check['threshold_pct']:.1f}% threshold."
            " See the recommendation in `## Recommendations`._"
        )


def _append_reserve_refusal_section(ap, summary: AnalysisResult) -> None:
    """Append the ``## Reserve-endpoint refusals`` section (LP-0MXHMXRI0009E2QK AC4).

    ``local_admission_reserve admit=false`` lines are the pre-dispatch reserve
    endpoint's refusals — separate from the guard's ``local_dispatch_denied``
    stream, so a window of reserve refusals could otherwise read as a small
    denial count. Renders each refusal's reason, count, per-hour rate and
    pricing basis. Omitted entirely when there are no reserve refusals.
    """
    events = getattr(summary, "local_admission_reserve_refusals", []) or []
    if not events:
        return
    hours = max(
        (summary.window_end - summary.window_start).total_seconds() / 3600.0, 1e-9
    )
    total = len(events)
    by_reason = Counter(getattr(e, "reason", None) or "unknown" for e in events)
    by_basis = Counter(
        getattr(e, "pricing_basis", None) or "unspecified" for e in events
    )
    ap("")
    ap("## Reserve-endpoint refusals (`local_admission_reserve admit=false`)")
    ap("")
    ap(
        f"Reserve refusals in window: **{total}** ({total / hours:.2f}/h); "
        f"dispatch denials: **{summary.dispatch_denied_count}**."
    )
    ap("")
    ap("| Reason | Count | Per hour | Pricing basis |")
    ap("|---|---:|---:|---|")
    for reason in sorted(by_reason, key=lambda k: (-by_reason[k], k)):
        bases = Counter(
            getattr(e, "pricing_basis", None) or "unspecified"
            for e in events
            if (getattr(e, "reason", None) or "unknown") == reason
        )
        basis_txt = ", ".join(f"{b} {n}" for b, n in sorted(bases.items()))
        n = by_reason[reason]
        ap(f"| {reason} | {n} | {n / hours:.2f} | {basis_txt} |")
    ap("")
    ap(
        "**Pricing basis split:** "
        + ", ".join(f"{b} {n}" for b, n in sorted(by_basis.items()))
        + "."
    )


def _append_contention_prediction_section(
    ap, summary: AnalysisResult, speed: llama_log_parser.SpeedStats | None
) -> None:
    """Append the ``## Local contention prediction vs reality`` section (M1-M3).

    LP-0MVGR2OXT0096OGK: measures whether the payload's ``lease_state`` /
    ``prefill_eta_seconds`` signals predict real local contention. Rendered
    after the busy sections so the M2 busy fractions are already on the page;
    the three measurements and the explicit matches/does-not-match verdicts
    follow (the same numbers are also in ``--json`` under
    ``denial_attribution`` and ``prefill_eta_error``). Skipped when the window
    carries neither a denial nor a status poll, so unchanged windows render
    unchanged reports.
    """
    denials = int(summary.dispatch_denied_count)
    statuses = getattr(summary, "status_request_events", []) or []
    if not denials and not statuses:
        return

    att = denial_attribution_json(summary)
    eta = prefill_eta_error_json(summary, speed)
    hours = max((summary.window_end - summary.window_start).total_seconds() / 3600.0, 1e-9)
    busy_pct = summary.busy.busy_pct if summary.busy else 0.0

    ap("")
    ap("## Local contention prediction vs reality")
    ap("")
    ap("Measures whether the payload's `lease_state` / `prefill_eta_seconds` "
       "signals predict **real** local contention (LP-0MVGR2OXT0096OGK). "
       "`local_dispatch_denied` lines carry no `lease_state`, so each denial is "
       "joined to its decision-block `local_admission_guard` record "
       f"(nearest within ±{aggregation.DENIAL_GUARD_JOIN_WINDOW_SECONDS:.0f}s) and "
       "the pool state at denial time is derived from the guard's measured "
       "`busy_slots` / `in_flight_prefills` / `free_slot` fields.")
    ap("")
    ap("### M1 — denial attribution (pool state at denial time)")
    ap("")
    ap("| Hour | Denials | idle_leased | prefill_bound | saturated | unknown | "
       "unattributed | Local busy % |")
    ap("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in att["per_hour"]:
        ap(
            f"| {row['hour']} | {row['denials']} | {row['idle_leased']} | "
            f"{row['prefill_bound']} | {row['saturated']} | {row['unknown']} | "
            f"{row['unattributed']} | {row['busy_pct']:.1f}% |"
        )
    total_row = att["by_verdict"]
    ap(
        f"| **Total** | **{att['denials']}** | **{total_row['idle_leased']}** | "
        f"**{total_row['prefill_bound']}** | **{total_row['saturated']}** | "
        f"**{total_row['unknown']}** | **{att['unattributed']}** | {busy_pct:.1f}% |"
    )
    ap("")
    if att["by_guard_reason"]:
        ap("**Guard reason split (attributed denials):** "
           + ", ".join(f"{k} {v}" for k, v in att["by_guard_reason"].items())
           + ".")
    if att["capacity_hint"]:
        hints = ", ".join(f"{k} {v}" for k, v in att["capacity_hint"].items())
        ap(f"**Payload's own claim (`capacity_hint` over status polls):** {hints}.")
    ap("")
    ap("### M2 — local busy fraction vs denials")
    ap("")
    baseline = CONTENTION_BASELINE
    now_dph = att["denials"] / hours
    base_dph = baseline["denials"] / baseline["hours"]
    ap("| Metric | This window | Baseline (pre-change) |")
    ap("|---|---|---|")
    ap(f"| Window | {_fmt_dt(summary.window_start)} → {_fmt_dt(summary.window_end)} "
       f"({hours:.1f}h) | {baseline['window']} ({baseline['hours']:.0f}h) |")
    ap(f"| Dispatch denials | {att['denials']} | **{baseline['denials']}** |")
    ap(f"| Denials per hour | {now_dph:.1f} | {base_dph:.1f} |")
    ap(f"| Local busy (dispatch → finish) | {busy_pct:.1f}% | {baseline['busy_pct']}% |")
    if att["per_hour"]:
        worst = max(att["per_hour"], key=lambda r: r["denials"])
        worst_cell = (
            f"{worst['hour']} ({worst['denials']} denials at {worst['busy_pct']:.1f}% busy)"
        )
    else:
        worst_cell = "-"
    ap(f"| Worst hour | {worst_cell} | "
       f"{baseline['worst_hour']} ({baseline['worst_hour_denials']} denials at "
       f"{baseline['worst_hour_busy_pct']}% busy) |")
    ap("")
    idle_share = att["idle_leased_share_pct"]
    if idle_share is None:
        denial_verdict_label = "inconclusive"
        denial_sentence = (
            "No denial could be attributed to a guard record — the split is "
            "inconclusive."
        )
    elif idle_share >= IDLE_LEASED_SHARE_THRESHOLD_PCT:
        denial_verdict_label = "does not match reality"
        denial_sentence = (
            f"{idle_share:.1f}% of attributed denials fired while the guard "
            "measured **zero** local work (no slot decoding, no prefill in "
            "flight) — the idle-lease false-busy pattern."
        )
    else:
        denial_verdict_label = "matches reality"
        denial_sentence = (
            f"Only {idle_share:.1f}% of attributed denials fired with the pool "
            "measured idle — most denials tracked genuine prefill/decode work."
        )
    if eta["verdict"] == "bound_holds":
        eta_verdict_label = "holds"
        eta_sentence = (
            "The served p90 stayed within the published cache-cold reference "
            f"bound (observed p90 {eta['observed']['p90']} s ≤ predicted p50 "
            f"{eta['predicted']['p50']} s, n={eta['bound']['observed_samples']})."
        )
    elif eta["verdict"] == "bound_violated":
        eta_verdict_label = "was violated"
        eta_sentence = (
            "Served prefill durations exceeded the published cache-cold "
            f"reference bound (observed p90 {eta['observed']['p90']} s > "
            f"predicted p50 {eta['predicted']['p50']} s, "
            f"n={eta['bound']['observed_samples']}) — the bound is "
            "under-stated on real traffic."
        )
    else:
        eta_verdict_label = "inconclusive"
        eta_sentence = (
            "The bound-vs-served comparison is inconclusive (fewer than "
            f"{eta['bound']['min_samples']} observed dispatches, or no "
            "published polls) so the bound is neither confirmed nor refuted."
        )
    ap(f"**Denial signal (`lease_state`): {denial_verdict_label}.** {denial_sentence}")
    ap(f"**Prefill-ETA bound (`prefill_eta_seconds`, cache-cold reference bound): "
       f"{eta_verdict_label}.** {eta_sentence}")
    if "does not match reality" in denial_verdict_label or eta_verdict_label in (
        "was violated",
        "inconclusive",
    ):
        overall_label = "do not unambiguously match reality"
    else:
        overall_label = "match reality"
    ap(f"**Overall: the pre-change false-busy dispatch failures are driven by "
       f"signals that {overall_label} (denial volume {att['denials']} vs baseline "
       f"{baseline['denials']}, denials/hour {now_dph:.1f} vs {base_dph:.1f}, busy "
       f"{busy_pct:.1f}% vs {baseline['busy_pct']}%).**")
    ap("")
    ap("### M3 — prefill_eta_seconds accuracy (bound vs served remainder, p50/p90)")
    ap("")
    ap("**Comparison: bound vs served remainder.** The first table is the "
       "historical quantile-matched comparison. Read it as *does the published "
       "cache-cold reference bound hold against traffic that actually ran*, not "
       "as a per-request calibration score: the prediction is a cache-cold "
       "reference-prompt **bound** while the observation is the **uncached "
       "remainder** of mostly cache-warm prompts, so a large predicted−observed "
       "gap is expected by construction (the two populations differ). The "
       "verdict is therefore one-sided — `bound_holds` when the served p90 "
       "stays within the published p50, `bound_violated` otherwise, and "
       f"`inconclusive` below {eta['bound']['min_samples']} observed "
       "dispatches.")
    ap("")
    ap("| Quantile | Predicted (status polls) | Observed (prompt eval) | "
       "Error (pred−obs) | Relative |")
    ap("|---|---:|---:|---:|---:|")
    pred = eta["predicted"]
    obs = eta["observed"]
    ap(f"| p50 | {pred['p50'] if pred['p50'] is not None else '-'} s "
       f"(n={pred['samples']}) | {obs['p50'] if obs['p50'] is not None else '-'} s "
       f"(n={obs['samples']}) | {eta['error_p50'] if eta['error_p50'] is not None else '-'} s | "
       f"{eta['relative_error_p50_pct'] if eta['relative_error_p50_pct'] is not None else '-'}% |")
    ap(f"| p90 | {pred['p90'] if pred['p90'] is not None else '-'} s | "
       f"{obs['p90'] if obs['p90'] is not None else '-'} s | "
       f"{eta['error_p90'] if eta['error_p90'] is not None else '-'} s | "
       f"{eta['relative_error_p90_pct'] if eta['relative_error_p90_pct'] is not None else '-'}% |")
    ap("")
    ap("Predicted = the calibrated cache-cold reference bound published on "
       "`status_request` polls; observed = llama-server `prompt eval time` "
       "durations for dispatches that ran. The two streams cannot be paired "
       "1:1 (llama-server eval lines carry no per-line timestamps), so the "
       "comparison is quantile-matched — a cross-population comparison, "
       "labelled and bounded as above.")
    ap(f"**(prefill ETA bound verdict: {eta['verdict']}; observed p90 "
       f"{eta['bound']['observed_p90'] if eta['bound']['observed_p90'] is not None else '-'} s "
       f"vs predicted p50 "
       f"{eta['bound']['predicted_p50'] if eta['bound']['predicted_p50'] is not None else '-'} s, "
       f"margin {'-' if eta['bound']['margin_seconds'] is None else str(eta['bound']['margin_seconds']) + ' s'})**")
    ap("")
    matched = eta["matched"]
    ap("### M3b — matched per-dispatch prefill ETA accuracy (guard decision → "
       "that dispatch's first byte)")
    ap("")
    ap("Predicted = the ETA the admission guard priced **for this dispatch** "
       "(`eta_prefill_s`, the own-prefill term); observed = that same "
       "dispatch's `dispatch_to_first_byte_ms`. Joined on the `session=` id, so "
       "predicted and observed describe the same request — the only comparison "
       "here where the "
       f"{eta['matched']['tolerance_pct']:.0f}% tolerance is a calibration score.")
    ap("")
    ap("| Metric | Value |")
    ap("|---|---:|")
    ap(f"| Matched pairs | {matched['pairs']} "
       f"(admitted {matched['admitted_pairs']}, observe-policy "
       f"{matched['observe_pairs']}) |")
    ap(f"| Enforced refusals (never paired) | "
       f"{matched['enforced_refusals']} |")
    ap(f"| Unmatched dispatches | {matched['unmatched_dispatches']} "
       f"of {matched['dispatches']} |")
    ap(f"| Predicted p50 / p90 | "
       f"{matched['predicted_p50'] if matched['predicted_p50'] is not None else '-'} s / "
       f"{matched['predicted_p90'] if matched['predicted_p90'] is not None else '-'} s |")
    ap(f"| Observed p50 / p90 | "
       f"{matched['observed_p50'] if matched['observed_p50'] is not None else '-'} s / "
       f"{matched['observed_p90'] if matched['observed_p90'] is not None else '-'} s |")
    ap(f"| Relative error p50 / p90 | "
       f"{matched['relative_error_p50_pct'] if matched['relative_error_p50_pct'] is not None else '-'}% / "
       f"{matched['relative_error_p90_pct'] if matched['relative_error_p90_pct'] is not None else '-'}% |")
    ap("")
    # Measured-basis coverage (LP-0MWRQ6LSV009DVP4 AC3/AC4): what share of
    # ETA-priced admissions the guard priced from a MEASUREMENT, plus the
    # p50/p90 of the ABSOLUTE relative error the parent's metric quotes. The
    # 2026-11-21 pre-change baseline (2.3 % measured, p50 863.4 %) is quoted
    # for context so a later run states before/after without re-deriving it.
    basis = eta.get("basis_split") or {}
    basis_share = basis.get("measured_share_pct")
    basis_share_label = (
        f"{basis_share}%" if basis_share is not None else "n/a"
    )
    ap("| Metric | Value |")
    ap("|---|---:|")
    ap(f"| ETA pricing basis (measured / predicted / credited / unknown) | "
       f"{basis.get('measured', 0)} / {basis.get('predicted', 0)} / "
       f"{basis.get('credited', 0)} / {basis.get('unknown', 0)} |")
    ap(f"| Measured-basis share | {basis_share_label} "
       "(2026-11-21 baseline: 2.3 % ladder-gated) |")
    credited_share = basis.get("credited_share_pct")
    ap(f"| Credited share (cross-session measured prefix) | "
       f"{f'{credited_share}%' if credited_share is not None else 'n/a'} |")
    ap(f"| Absolute relative error p50 / p90 | "
       f"{eta['accuracy']['p50_pct'] if eta['accuracy']['p50_pct'] is not None else '-'}% / "
       f"{eta['accuracy']['p90_pct'] if eta['accuracy']['p90_pct'] is not None else '-'}% "
       "(2026-11-21 baseline p50: 863.4 %) |")
    ap("")
    ap("Unmatched dispatches are never folded into the matched figure: an "
       "inert (uncalibrated) guard, or an inactive `observe`-mode decision, "
       "logs no priced ETA and cannot be scored, and an enforced refusal "
       "never owns a first byte. The verdict uses the **median** per-pair "
       "relative error; its p90 is tail-dominated by very fast cache-warm "
       "dispatches (a 0.3 s first byte against a several-second ETA is a huge "
       "percentage). "
       f"**(matched prefill ETA verdict: {matched['verdict']})**")
    ap("**Part of the over-prediction is unobservable prompt-cache warmth, not "
       "calibration error** (LP-0MWRQ6ZID000HZAZ): the ETA prices per-session "
       "KV residency while llama-server's cross-session prompt cache can still "
       "serve a dispatch logged as cold, so a large error is not the "
       "calibration to retune. A measured resident prefix that is available in "
       "the admission path but not wired into the ETA is a separate cause "
       "(LP-0MWRQ6LSV009DVP4).")
    ap("")


def capacity_signals_json(
    summary: AnalysisResult,
    stale_rate_target: float = capacity_signals.DEFAULT_STALE_RATE_TARGET,
) -> dict:
    """The additive ``capacity_signals`` block of the ``--json`` summary.

    LP-0MVU8O4EL005IYP9 AC1.5: mirrors the ``## Local capacity signals``
    section (``slots_stale`` sub-key) so automation can read what the Markdown
    shows. The rate and the target verdict come from the shared derivation
    (``scripts/lib/capacity_signals.py``), so this block and the section can
    never disagree.

    LP-0MVU8O9OC005YQU1 AC2.5 widens the same block **additively**:
    ``capacity_hint`` (counts and shares per token, unexpected tokens included),
    ``saturated_without_live_work`` (count plus its share of all polls and of
    ``saturated`` polls), ``targets`` (every target's observed value and
    verdict — what the section's one-line verdict names) and ``coverage`` (the
    poll span the caveat is about). ``all_targets_met`` is ``null`` on a window
    with no status polls, exactly like ``slots_stale.passed``: the section is
    omitted then, so a consumer must not read a silent ``true`` as an
    all-clear. Existing keys keep their meaning.
    """
    signals = summary.capacity_signals
    hints = signals.hints
    check, targets = _capacity_targets(summary, stale_rate_target)
    coverage = capacity_signals.poll_coverage(
        signals.first_poll_ts,
        signals.last_poll_ts,
        summary.window_start,
        summary.window_end,
    )
    return {
        "slots_stale": {
            "status_polls": signals.status_polls,
            "count": signals.slots_stale,
            "denominator": signals.slots_stale_denominator,
            "rate": check["observed"],
            "target": check["target"],
            "passed": check["passed"] if signals.status_polls else None,
        },
        "capacity_hint": {
            "status_polls": signals.status_polls,
            "counts": dict(hints.counts),
            "shares": dict(hints.shares),
        },
        "saturated_without_live_work": {
            "saturated": hints.saturated,
            "count": hints.saturated_without_live_work,
            "rate_of_polls": hints.violation_share_of_polls,
            "rate_of_saturated": hints.violation_share_of_saturated,
        },
        "targets": targets,
        "all_targets_met": (
            all(target["passed"] for target in targets)
            if signals.status_polls
            else None
        ),
        "coverage": coverage,
    }


def _capacity_targets(
    summary: AnalysisResult,
    stale_rate_target: float = capacity_signals.DEFAULT_STALE_RATE_TARGET,
) -> tuple[dict, list[dict]]:
    """The capacity target checks, shared by the section and the JSON block.

    One list drives both, so the section's verdict and
    ``capacity_signals.targets`` cannot name different misses
    (LP-0MVU8O9OC005YQU1 AC2.4/AC2.5).
    """
    signals = summary.capacity_signals
    check = capacity_signals.stale_rate_check(
        signals.slots_stale,
        signals.slots_stale_denominator,
        stale_rate_target,
    )
    violations = signals.hints.saturated_without_live_work
    targets = [
        {
            "name": "slots_stale rate",
            "target": check["target"],
            "observed": check["observed"],
            "passed": check["passed"],
        },
        {
            "name": "saturated only with live local work",
            "target": 0,
            "observed": violations,
            "passed": violations == 0,
        },
    ]
    return check, targets


def _append_capacity_signals_section(
    ap,
    summary: AnalysisResult,
    stale_rate_target: float = capacity_signals.DEFAULT_STALE_RATE_TARGET,
) -> None:
    """Append the ``## Local capacity signals`` section (AC1.4).

    LP-0MVU8O4EL005IYP9: publishes the ``slots_stale`` (stale-poll) rate for the
    report's own window against its configurable target, immediately after the
    contention-prediction section, so the operator can judge polling-path health
    from the nightly report alone instead of running
    ``scripts/capacity_signal_verification.py`` by hand.

    LP-0MVU8O9OC005YQU1 AC2.4 adds the ``capacity_hint`` distribution (counts
    **and** shares, every token — an unexpected one keeps its own row) and the
    ``saturated``-without-live-work rows (count plus its share of all polls and
    of ``saturated`` polls), followed by a verdict that names each unmet target.
    AC2.7 adds the coverage/caveat text: the polls' own span is stated, and a
    window the retained logs do not span is labelled a **partial** measurement
    rather than published as a complete night.

    Omitted entirely — no heading, no zero-fill — when the window has no status
    polls, so a night with no polls (or no logs at all) renders exactly as it
    did before and the unattended 05:00 run cannot fail on an empty window
    (AC1.8). The figures come from the aggregation's half-open status-poll
    window, which uses the same shared derivation as the standalone tool
    (AC1.1/AC1.3, AC2.2/AC2.3).
    """
    signals = summary.capacity_signals
    if not signals.status_polls:
        return
    hints = signals.hints
    check, targets = _capacity_targets(summary, stale_rate_target)
    excluded = signals.status_polls - signals.slots_stale_denominator
    ap("")
    ap("## Local capacity signals")
    ap("")
    ap("Health of the local status surface (`GET /llama/local/status`) over this "
       "window, measured from the proxy log. Derived by the same implementation "
       "the standalone `scripts/capacity_signal_verification.py` tool uses "
       "(LP-0MVU8O4EL005IYP9), so the two surfaces cannot disagree.")
    ap("")
    ap("### slots_stale — stale-poll rate vs target")
    ap("")
    ap("| Metric | Value |")
    ap("|---|---:|")
    ap(f"| Status polls (`status_request` with `capacity_hint=`) | "
       f"{signals.status_polls:,} |")
    ap(f"| Polls with `slots_stale=true` | {signals.slots_stale:,} |")
    ap(f"| Stale-rate denominator (polls carrying `slots_stale`) | "
       f"{signals.slots_stale_denominator:,} |")
    ap(f"| Stale rate | {check['observed']:.2%} |")
    ap(f"| Target | < {check['target']:.2%} of status polls |")
    ap(f"| Outcome | **{'met' if check['passed'] else 'unmet'}** |")
    ap("")
    if excluded:
        ap(f"{excluded:,} poll(s) carry no `slots_stale` field (schema 1) and "
           "are excluded from the rate rather than counted as fresh.")
        ap("")

    # AC2.4: the full ``capacity_hint`` distribution — counts and shares, every
    # token in its own row (an unexpected token is a vocabulary change worth
    # seeing, never something to drop or re-bucket).
    ap("### capacity_hint — the payload's own claim")
    ap("")
    ap("| `capacity_hint` | Status polls | Share |")
    ap("|---|---:|---:|")
    for token, count in hints.counts.items():
        ap(f"| {token} | {count:,} | {hints.shares[token]:.2%} |")
    ap(f"| **total** | **{signals.status_polls:,}** | **100.00%** |")
    ap("")
    ap("Shares are of all status polls in the window. Every token observed is "
       "listed — a token this report does not know (a new claim name, or "
       "`unknown` for a poll with no readable value) keeps its own row rather "
       "than being dropped or re-bucketed, so a vocabulary change is visible "
       "on the night it lands.")
    ap("")

    # AC2.4: the saturated-without-live-work rows, with both denominators.
    violation_passed = hints.saturated_without_live_work == 0
    ap("### saturated only with live local work")
    ap("")
    ap("| Metric | Value |")
    ap("|---|---:|")
    ap(f"| `capacity_hint=saturated` polls | {hints.saturated:,} |")
    ap(f"| ... with **no** live local work | "
       f"{hints.saturated_without_live_work:,} |")
    ap(f"| Share of status polls | {hints.violation_share_of_polls:.2%} |")
    ap(f"| Share of `saturated` polls | "
       f"{hints.violation_share_of_saturated:.2%} |")
    ap("| Target | 0 violating polls |")
    ap(f"| Outcome | **{'met' if violation_passed else 'unmet'}** |")
    ap("")
    ap("Live work is any of `local_in_flight_requests > 0` (schema 3, "
       "authoritative), `local_active_query=true` or `active_query=true` — the "
       "same rule `scripts/capacity_signal_verification.py` applies, with the "
       "flags as the schema-2 fallback. A truthful status surface reports "
       "`saturated` only while real local streams run, so a violating poll is "
       "the false-`saturated` signal the payload fix targeted. This derivation "
       "uses the status surface's own liveness fields, not an independent GPU "
       "probe.")
    ap("")

    # AC2.4: one line that names each unmet target instead of burying it.
    unmet = [target["name"] for target in targets if not target["passed"]]
    if unmet:
        ap("**Verdict:** unmet — " + "; ".join(unmet) + ".")
    else:
        ap("**Verdict:** met — "
           + "; ".join(target["name"] for target in targets) + ".")
    ap("")

    # AC2.7: state the poll span, and label a truncated window as partial — a
    # retention window that does not reach the report's edges must not read as
    # a complete measurement.
    coverage = capacity_signals.poll_coverage(
        signals.first_poll_ts,
        signals.last_poll_ts,
        summary.window_start,
        summary.window_end,
    )
    if coverage["covered"]:
        ap(f"Coverage: the {signals.status_polls:,} polls span "
           f"{_fmt_ts(signals.first_poll_ts)} → "
           f"{_fmt_ts(signals.last_poll_ts)}, reaching both edges of this "
           f"window (tolerance {coverage['max_gap_seconds'] / 3600:.0f} h).")
    else:
        ap("**Limitation:** the poll data does not span the whole window "
           f"({_fmt_ts(signals.first_poll_ts)} → "
           f"{_fmt_ts(signals.last_poll_ts)} against "
           f"{_fmt_ts(summary.window_start)} → "
           f"{_fmt_ts(summary.window_end)}; "
           f"{coverage['window_start_gap_seconds'] / 3600:.1f} h missing at "
           f"the start, "
           f"{coverage['window_end_gap_seconds'] / 3600:.1f} h at the end). "
           "Log retention does not cover this window, so the distribution "
           "and the violation counts are a **partial** measurement — do not "
           "read them as a complete night.")
    ap("")
    ap("`slots_stale` means the served slot counts *or* the per-slot detail came "
       "from the last-known cache because the fresh `/slots` query failed. It is "
       "a **polling-path** signal, not a capacity verdict: it says whether the "
       "status surface was telling the truth, and it is only comparable between "
       "nights measured on the same build. A stale poll served in under a second "
       "is normally a failure-backoff cache hit.")
    ap("")


def _fmt_tokens(n: int) -> str:
    """Format a token count with comma separators."""
    return f"{n:,}"


def _append_total_tokens_section(ap, summary) -> None:
    """Render the ``## Total tokens`` section immediately before fallback reasons.

    Shows Total (Input + Output = Total) with fast/cheap and by-model
    breakdowns, each with absolute + % share.  Shares are of the grand total
    (``input + output``) so fast% + cheap% = 100% and model %s sum to 100%.
    Rendered every run including zero-traffic windows (``0`` / ``100.0%``
    are well-defined for an empty window and ``_pct`` guards zero division).
    Token totals are summed from authoritative ``tokens=prompt/completion/total``
    on ``Stream finished`` lines (never payload truncation).  Model unknown
    renders as the ``(unknown)`` placeholder from ``aggregation.UNKNOWN_LABEL``.
    """
    grand_input, grand_output, grand_total = summary.total_tokens
    buckets = summary.token_buckets
    fast = buckets.get("fast")
    cheap = buckets.get("cheap")
    # Missing buckets (empty window, single-bucket window) are treated as 0.
    fast_in, fast_out, fast_total = fast if fast is not None else (0, 0, 0)
    cheap_in, cheap_out, cheap_total = cheap if cheap is not None else (0, 0, 0)
    ap("")
    ap("## Total tokens")
    ap("")
    ap("Total = prompt (input) + completion (output) summed from authoritative "
       "``tokens=prompt/completion/total`` on ``Stream finished`` lines.  "
       "Input = sum(prompt), Output = sum(completion), Total = Input + Output.  "
       "Shares are of the grand Total Tokens, so standard% + low% = 100% and model "
       "%s sum to 100%.  Streams without ``tokens=`` contribute ``0`` and are "
       "counted below; sessions without a bucket (unattributed) are excluded from "
       "the bucket share.")
    ap("")
    # Measured-usage coverage (LP-0MVMHNVKT003PRIK AC4): local streams report
    # llama-server's usage block since this work item (the proxy requests
    # ``stream_options.include_usage``), so real local prompt sizes are
    # measurable. A non-zero count means some terminal lines still carry no
    # usage (older rotated logs, providers that omit it, aborted streams).
    # Since LP-0MVMBM6N400541EH the proxy marks those lines explicitly with
    # ``tokens=missing``, so "no data" is distinguishable from "zero tokens"
    # and the per-session count is carried in the *Local model usage by
    # session* coverage table and the per-session CSVs.
    without = getattr(summary, "streams_without_usage", 0)
    measured = getattr(summary, "streams_finished", 0)
    total_finished = measured + without
    if total_finished:
        by_provider = getattr(summary, "streams_without_usage_by_provider", None) or {}
        provider_part = ""
        if without:
            provider_part = " (" + ", ".join(
                f"{provider} {count}"
                for provider, count in sorted(by_provider.items())
            ) + ")"
        ap(
            f"Measured usage: **{measured:,} of {total_finished:,}** "
            f"``Stream finished`` lines carry ``tokens=``."
        )
        ap("")
        ap(
            f"Streams without usage: **{without:,}**{provider_part}. Those lines "
            "carry ``tokens=missing`` (logs written before "
            "LP-0MVMBM6N400541EH simply omit the field). Their context/response "
            "sizes are unknown (not zero) and are excluded from the token "
            "totals and the local prompt-size figures."
        )
        ap("")
    ap("| Kind | Count | % of total |")
    ap("|---|---|---|")
    ap(f"| Input (prompt) | {_fmt_tokens(grand_input)} | {_pct(grand_input, grand_total):.1f}% |")
    ap(f"| Output (completion) | {_fmt_tokens(grand_output)} | {_pct(grand_output, grand_total):.1f}% |")
    ap(f"| Total | **{_fmt_tokens(grand_total)}** | 100.0% |")
    ap("")
    ap("### Tokens — standard vs low")
    ap("")
    ap("Bucketing follows the existing mode-aware fast/cheap logic (mode timeline / "
       "slot schedule keyed by session start; unattributed streams are excluded from "
       "the share).")
    ap("")
    ap("| Bucket | Input | % input | Output | % output | Total | % total |")
    ap("|---|---|---|---|---|---|---|")
    ap(f"| Standard | {_fmt_tokens(fast_in)} | {_pct(fast_in, grand_input):.1f}% | "
       f"{_fmt_tokens(fast_out)} | {_pct(fast_out, grand_output):.1f}% | "
       f"{_fmt_tokens(fast_total)} | {_pct(fast_total, grand_total):.1f}% |")
    ap(f"| Low | {_fmt_tokens(cheap_in)} | {_pct(cheap_in, grand_input):.1f}% | "
       f"{_fmt_tokens(cheap_out)} | {_pct(cheap_out, grand_output):.1f}% | "
       f"{_fmt_tokens(cheap_total)} | {_pct(cheap_total, grand_total):.1f}% |")
    ap("")
    ap("### Tokens — by model")
    ap("")
    ap("Grouped by the ``(provider, model)`` stamped on each ``Stream finished`` "
       "line — the provider/model that actually served the stream — sorted by "
       "Total desc; unknown provider/model render as the placeholder "
       "``(unknown)``. A session that starts local and falls back to a remote "
       "provider therefore splits its tokens across both instead of piling them "
       "onto its initial provider (LP-0MVMHNVKT003PRIK). Local rows are real "
       "measured prompt/completion counts, so they can be compared against "
       "remote rows.")
    ap("")
    if grand_total == 0:
        ap("_No tokens in window._")
    else:
        ap("| Provider | Model | Input | % input | Output | % output | Total | % total |")
        ap("|---|---|---|---|---|---|---|---|")
        for (provider, model), (inp, out, total) in summary.token_by_model.items():
            ap(f"| {provider} | {model} | {_fmt_tokens(inp)} | {_pct(inp, grand_input):.1f}% | "
               f"{_fmt_tokens(out)} | {_pct(out, grand_output):.1f}% | "
               f"{_fmt_tokens(total)} | {_pct(total, grand_total):.1f}% |")


def _pct(part: int, total: int) -> float:
    return (part / total * 100.0) if total else 0.0


AUDIT_SESSION_PREFIX = "audit-"


def _is_audit_session(session: str | None) -> bool:
    """Whether *session* is agent audit traffic rather than user traffic.

    Audit runs (``/skill:audit`` gate sweeps, ``herdr`` child sessions) use
    session ids prefixed ``audit-``. They issue genuine local inference and
    therefore genuinely consume prefill, but they are not the workload the
    prefill budget is priced for (LP-0MVOAQDB4002D56G).
    """
    return bool(session) and str(session).startswith(AUDIT_SESSION_PREFIX)


def _prefill_deadline_by_class(summary: AnalysisResult) -> dict[str, int]:
    """``prefill_deadline_exceeded`` counts split user vs agent-audit traffic."""
    counts = {"user": 0, "audit": 0}
    for event in getattr(summary, "prefill_deadline_events", []) or []:
        key = "audit" if _is_audit_session(getattr(event, "session", None)) else "user"
        counts[key] += 1
    return counts


def _wasted_prefill_tokens(summary: AnalysisResult) -> int:
    """Prefill tokens computed and discarded by deadline cancellations.

    Sums ``new_tokens`` over ``local_eviction_after_acceptance`` events whose
    ``reason`` is ``prefill_deadline``: those are the tokens the GPU had to
    compute for a dispatch that was then abandoned before its first byte
    (parent AC4's waste check). Other eviction reasons are excluded — their
    ``new_tokens`` did not necessarily cost a fresh prefill.

    Token semantics (LP-0MVODJ3P6000AIUM AC5): ``new_tokens`` is the
    **admission-time** value the routing/admission decision priced and the
    dispatch record stored verbatim — never a value recomputed at eviction
    time. An event whose record carried no admission snapshot contributes
    ``0`` (explicit ``unknown`` marker), so the figure can never over-account
    a re-priced prompt.
    """
    total = 0
    for event in getattr(summary, "eviction_after_acceptance_events", []) or []:
        if (getattr(event, "reason", None) or "") != "prefill_deadline":
            continue
        try:
            total += int(getattr(event, "new_tokens", None) or 0)
        except (TypeError, ValueError):
            continue
    return total


def _percentile(values: list[float], pct: float) -> float | None:
    """Return the ``pct``-th percentile of *values* (0–100), or ``None`` when empty."""
    if not values:
        return None
    s = sorted(values)
    k = (pct / 100.0) * (len(s) - 1)
    f = int(k)
    c = f + 1
    if c >= len(s):
        return s[f]
    return s[f] + (k - f) * (s[c] - s[f])


def _ttft_cell(value: float | None) -> str:
    """Format a TTFT value (milliseconds) for the report table."""
    if value is None:
        return "-"
    # Display in milliseconds; values > 1s show seconds
    if value >= 1000:
        return f"{value/1000:.1f}s"
    return f"{value:.0f}ms"


def _ttft_buckets(
    ttft_events: list[log_parser.LogEvent],
    sessions: dict[str, SessionStats],
) -> dict[str, list[float]]:
    """Partition TTFT samples (ms) into ``total`` / ``fast`` / ``cheap`` lists.

    Uses the same mode-aware session bucketing as the rest of the report:
    ``_bucket_key(session.bucket)``, where any non-``cheap`` bucket counts as
    fast. Every sample lands in ``total``; ``fast`` and ``cheap`` partition the
    samples whose session resolves against *sessions*. A sample whose session is
    absent (e.g. a TTFT line whose stream started outside the window) is counted
    in ``total`` only, so ``fast + cheap`` may be less than ``total`` in that
    rare case.
    """
    buckets: dict[str, list[float]] = {"total": [], "fast": [], "cheap": []}
    for event in ttft_events:
        value = event.ttft_ms
        if value is None:
            continue
        buckets["total"].append(value)
        session = sessions.get(event.session) if event.session else None
        if session is not None:
            buckets[_bucket_key(session.bucket)].append(value)
    return buckets


def _append_ttft_section(
    ap,
    ttft_events: list[log_parser.LogEvent],
    sessions: dict[str, SessionStats],
) -> None:
    """Append the ``## Time to first token`` section to the report.

    Shows p10 / median / p90 of TTFT (dispatch → first token), parsed from both
    local ``dispatch_first_byte_ms=`` and remote ``ttft_seconds=`` log lines,
    split into Total / Fast / Cheap rows using the mode-aware session bucketing
    (``_bucket_key``, LP-0MUI56OCI008EGML).
    """
    ap("")
    ap("## Time to first token")
    ap("")
    buckets = _ttft_buckets(ttft_events, sessions)
    if not buckets["total"]:
        ap("_No TTFT data in window._")
        _append_prompt_cache_provenance(ap, ttft_events)
        return
    ap("Percentiles of time from dispatch to first token (ms), from local")
    ap("``dispatch_first_byte_ms=`` and remote ``ttft_seconds=`` log lines.")
    ap("")
    ap("| Bucket | Samples | p10 | Median | p90 |")
    ap("|---|---|---|---|---|")
    for label, bucket_key in (("Total", "total"), ("Fast", "fast"), ("Cheap", "cheap")):
        values = buckets[bucket_key]
        ap(f"| {label} | {len(values)} | "
           f"{_ttft_cell(_percentile(values, 10))} | "
           f"{_ttft_cell(_percentile(values, 50))} | "
           f"{_ttft_cell(_percentile(values, 90))} |")
    ap("")

    _append_prompt_cache_provenance(ap, ttft_events)


def _append_prompt_cache_provenance(
    ap, events: list[log_parser.LogEvent]
) -> None:
    """State the measured/unmeasured prompt-cache split and its reasons.

    The same breakdown the scorecard reason and the ``prompt_cache``
    ``--json`` block read (LP-0MXHNB1IT005A0NU, parent AC3), so the views can
    never disagree. Rendered in the prompt-cache data section (Time to first
    token) exactly when the window logged cache evidence; a window with none
    states nothing rather than a measured ``0``.
    """
    cache = _prompt_cache_measurement_breakdown(events)
    if cache is None:
        return
    dispatches = cache["measured_samples"] + cache["unmeasured_samples"]
    reasons = ", ".join(
        f"{reason} {count}"
        for reason, count in cache["unmeasured_reasons"].items()
    )
    ap(
        "**Prompt-cache measurement:** "
        f"{cache['measured_samples']} of {dispatches} local dispatches "
        "measured a prompt-cache ratio; "
        f"{cache['unmeasured_samples']} were unmeasured"
        + (f" ({reasons})" if reasons else "")
        + ". The scorecard hit ratio is the median of the measured "
        "dispatches only, so an unmeasured window reads `n/a`."
    )


def _append_ttc_section(
    ap,
    sessions: list[SessionStats],
) -> None:
    """Append the ``## Time to completion`` section to the report.

    Shows p10 / median / p90 of session duration (stream-start → stream-end),
    split by Total / Fast / Cheap.
    """
    ap("")
    ap("## Time to completion")
    ap("")
    if not sessions:
        ap("_No sessions in window._")
        return
    ap("Percentiles of session duration (``Stream started`` → last ``Stream finished`` in-window).")
    ap("")
    ap("| Bucket | Sessions | p10 (s) | Median (s) | p90 (s) |")
    ap("|---|---|---|---|---|")
    for label, bucket_key in (("Total", "all"), ("Fast", "fast"), ("Cheap", "cheap")):
        if bucket_key == "all":
            durations = [s.duration_seconds for s in sessions]
        else:
            durations = [s.duration_seconds for s in sessions if _bucket_key(s.bucket) == bucket_key]
        p10 = _percentile(durations, 10)
        med = _percentile(durations, 50)
        p90 = _percentile(durations, 90)
        ap(f"| {label} | {len(durations)} | "
           f"{_speed_cell(p10)} | {_speed_cell(med)} | {_speed_cell(p90)} |")
    ap("")


def _speed_cell(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "-"


def _dead_source_diagnostics(
    speed: llama_log_parser.SpeedStats | None,
) -> list[llama_log_parser.FileDiagnostic]:
    """Diagnostics marking the live llama-server log source as dead."""
    if speed is None:
        return []
    return [
        d
        for d in (getattr(speed, "file_diagnostics", None) or [])
        if d.status == llama_log_parser.STATUS_LOG_SOURCE_DEAD
    ]


def _append_log_source_unhealthy_block(ap, dead: list[llama_log_parser.FileDiagnostic]) -> None:
    """Render the ``log source unhealthy`` block (LP-0MW3EED6R007NQUW).

    Names the resolved log path, its age (last write) and the reason, in the
    same vocabulary as ``/health``'s ``llama_log_source_error`` — so a dead
    engine log source is never reported as an unqualified "no samples" (which
    means "a healthy source saw no traffic in the window").
    """
    ap(
        "**Log source unhealthy** (the same vocabulary as `/health`'s "
        "`llama_log_source_error`)"
    )
    ap("")
    for d in dead:
        age = f" — last write {d.mtime}" if d.mtime else " — no usable mtime"
        ap(f"- Resolved log path: `{d.name}`{age}")
        ap(f"- Status: `{d.status}` — {d.reason}")
    ap("")


def _append_speed_diagnostic(ap, speed: llama_log_parser.SpeedStats) -> None:
    """Render the named, self-diagnosing reason for an empty eval-timing
    window (LP-0MVJNIZRO008S031): the log path scanned, the files found, the
    eval-timing lines matched, and the distinguishing cause(s) — verbosity /
    build, rotation, or attribution failure — instead of an unattributed
    blank.
    """
    ap("")
    ap("**Why no eval-timing samples**")
    ap("")
    ap(f"- Log directory scanned: `{speed.log_dir or '<unknown>'}`")
    if speed.files_discovered:
        ap(
            f"- Files scanned ({len(speed.files_discovered)}): "
            + llama_log_parser._summarise_names(
                [f"`{n}`" for n in speed.files_discovered]
            )
        )
    else:
        ap("- Files scanned: **none**")
    total_eval = sum(d.eval_lines for d in speed.file_diagnostics)
    matched = sum(d.samples_in_window for d in speed.file_diagnostics)
    ap(
        f"- Files parsed: {speed.files_parsed} | skipped: "
        f"{speed.files_skipped} | outside window (rotation): "
        f"{len(speed.outside_window_files)} | unrecognised rotation names: "
        f"{len(speed.ignored_logs)}"
    )
    ap(f"- Eval-timing lines found: {total_eval} | matched to Qwen: {matched}")
    ap("")
    for reason in llama_log_parser.empty_window_reasons(speed):
        ap(f"- {reason}")
    if speed.file_diagnostics:
        rows = [d for d in speed.file_diagnostics if d.status != llama_log_parser.STATUS_OUTSIDE_WINDOW]
        if rows:
            ap("")
            ap("| File | Status | Qwen port (source) | Lines | Eval lines (matched/total) | Samples |")
            ap("|---|---|---|---|---|---|")
            for d in rows:
                port = f"{d.port} ({d.port_source})" if d.port is not None else "-"
                ap(
                    f"| `{d.name}` | {d.status} | {port} | {d.lines_scanned} | "
                    f"{d.eval_lines_matched}/{d.eval_lines} | {d.samples_in_window} |"
                )


def _append_speed_section(
    ap,
    title: str,
    kind: str,
    speed: llama_log_parser.SpeedStats | None,
) -> None:
    """Append a speed section (``## Decode speed`` / ``## Prompt eval speed``)
    to the report, one row per (model, bucket) with samples / median / p90 / p10.

    When the window has no samples the section renders a named,
    self-diagnosing reason (log path, files scanned, lines matched and the
    cause) instead of an unattributed blank (LP-0MVJNIZRO008S031); the
    diagnostic is additive and the table layout is unchanged when samples do
    exist. When the live llama-server log source is dead the section renders
    a ``Log source unhealthy`` block (resolved path + reason) instead of the
    silent "no samples" line, or after the table if frozen samples still
    exist (LP-0MW3EED6R007NQUW).
    """
    ap("")
    ap(f"## {title}")
    ap("")
    if speed is None:
        ap("_No llama-server eval timing samples in window._")
        return
    dead = _dead_source_diagnostics(speed)
    buckets = speed.decode if kind == "decode" else speed.prompt_eval
    total = buckets[TOTAL]
    if total.count == 0:
        if dead:
            _append_log_source_unhealthy_block(ap, dead)
        else:
            ap("_No llama-server eval timing samples in window._")
        _append_speed_diagnostic(ap, speed)
        return
    ap("| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |")
    ap("|---|---|---|---|---|---|")
    for bucket_key in (TOTAL, FAST, CHEAP):
        b = buckets[bucket_key]
        if b.count == 0:
            continue
        # All samples are from the single local model (Qwen); keep the model
        # name generic so a future second local model renders per-model rows.
        label = {"total": "Total", "fast": "Fast", "cheap": "Cheap"}[bucket_key]
        ap(f"| Qwen | {label} | {b.count} | {_speed_cell(b.median)} | "
           f"{_speed_cell(b.p90)} | {_speed_cell(b.p10)} |")
    if dead:
        ap("")
        _append_log_source_unhealthy_block(ap, dead)
    if speed.files_skipped:
        ap("")
        ap(f"_Note: {speed.files_skipped} llama-server log file(s) skipped "
           "(Qwen child port not found)._", )


def _bucket_key(bucket: str | None) -> str:
    return "cheap" if bucket == "cheap" else "fast"


def _ctx_stats(values: list[int]) -> tuple[object, object]:
    """Return (avg, max) for context sizes, or ("-", "-") when empty."""
    if not values:
        return "-", "-"
    return round(sum(values) / len(values)), max(values)


def _bucket_profile(
    sessions: list[SessionStats],
    schedule: bucketing.SlotSchedule,
    fallback_events: list[log_parser.LogEvent],
    routing_skip_events: list[log_parser.LogEvent],
    dispatch_denied_events: list[log_parser.LogEvent],
    mode_map: bucketing.ModeScheduleMap | None = None,
    provider_context_skip_events: list[log_parser.LogEvent] | None = None,
) -> dict:
    """Per-bucket (fast/cheap) totals for the report's summary tables.

    Covers sessions, requests, local/remote split, classification counts,
    context sizes, dispatch denials, and per-reason counters. Events without a
    session (fallbacks, routing skips, provider context skips, dispatch
    denials) are bucketed by their own timestamp using
    :func:`bucketing.bucket_label` (mode timeline, else the configured
    priority window, else the slot schedule; LP-0MVKSXXIR006OBI2).
    """
    def _label_at(ts: datetime) -> str:
        return bucketing.bucket_label(ts, schedule, mode_map)

    buckets = {
        "fast": {
            "sessions": 0, "requests": 0, "local": 0, "remote": 0,
            "local_only": 0, "fell_back": 0, "remote_only": 0,
            "dispatch_denied": 0, "ctx": [],
            "fallback_reasons": Counter(), "routing_skip_reasons": Counter(),
            "provider_context_skips": Counter(),
        },
        "cheap": {
            "sessions": 0, "requests": 0, "local": 0, "remote": 0,
            "local_only": 0, "fell_back": 0, "remote_only": 0,
            "dispatch_denied": 0, "ctx": [],
            "fallback_reasons": Counter(), "routing_skip_reasons": Counter(),
            "provider_context_skips": Counter(),
        },
    }
    for s in sessions:
        b = buckets[_bucket_key(s.bucket)]
        b["sessions"] += 1
        b["requests"] += s.messages
        b["local"] += s.local_requests
        b["remote"] += s.remote_requests
        if s.remote_requests == 0:
            b["local_only"] += 1
        if s.fell_back:
            b["fell_back"] += 1
        if s.local_requests == 0 and s.remote_requests > 0:
            b["remote_only"] += 1
        if s.max_context_size is not None:
            b["ctx"].append(s.max_context_size)
    for ev in fallback_events:
        if not ev.reason:
            continue
        label = _label_at(ev.ts)
        buckets[_bucket_key(label)]["fallback_reasons"][ev.reason] += 1
    for ev in routing_skip_events:
        if not ev.reason:
            continue
        label = _label_at(ev.ts)
        buckets[_bucket_key(label)]["routing_skip_reasons"][ev.reason] += 1
    for ev in dispatch_denied_events:
        label = _label_at(ev.ts)
        buckets[_bucket_key(label)]["dispatch_denied"] += 1
    for ev in provider_context_skip_events or ():
        label = _label_at(ev.ts)
        buckets[_bucket_key(label)]["provider_context_skips"][
            ev.provider or UNKNOWN_LABEL
        ] += 1
    return buckets


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_analysis(
    log_dir: Path,
    window_start: datetime,
    window_end: datetime,
    output_dir: Path,
    config: dict | None = None,
    llama_log_dir: Path | None = None,
    mode_map: bucketing.ModeScheduleMap | None = None,
    stale_rate_target: float = capacity_signals.DEFAULT_STALE_RATE_TARGET,
    metrics_config: str | Path | None = None,
    metrics_state: str | Path | None = None,
    update_metrics: bool = False,
    wasted_compute: wasted_compute.WastedCompute | None = None,
) -> AnalysisRun:
    """Discover log files, stream-parse them, aggregate sessions, and write
    the CSVs and report into ``output_dir``.

    ``llama_log_dir`` defaults to ``log_dir`` (the proxy and llama-server
    logs live in the same directory). llama-server eval-timing samples are
    parsed for the decode/prompt-eval speed sections; missing or unparseable
    llama-server files are skipped, never fatal.

    Fast/cheap bucketing is mode-aware (LP-0MSPZUD4G007IYGH): the mode
    timeline is reconstructed from ``Mode scheduler`` lines in the logs
    (scheduled transitions) plus the ``Grandfathering: enabled; other-mode
    config ... (current=<mode>)`` marker (manual ``POST /admin/set-mode``
    switches, LP-0MT1EE315007AKXG), and each session is bucketed by the
    profile active at its start. ``mode_map``
    may be passed explicitly (tests); otherwise it is built from the
    discovered config profiles. When the logs carry no mode transitions the
    configured ``server.priority_window`` supplies the fast/cheap schedule
    (LP-0MVKSXXIR006OBI2), and only a window with neither signal falls back to
    the legacy slot-schedule attribution.

    ``stale_rate_target`` is the configurable ``slots_stale`` rate target
    (LP-0MVU8O4EL005IYP9 AC1.6, default 5 %): it is threaded into the rendered
    ``## Local capacity signals`` section and carried on the returned
    :class:`AnalysisRun` so ``--json`` evaluates the same target.

    ``metrics_config`` / ``metrics_state`` / ``update_metrics`` are the
    performance scorecard settings (LP-0MW1BUAQD001WL8X): the committed
    defaults path, the live state file path and whether this run records its
    window. They are threaded into :func:`build_report` (the only state write)
    and carried on the returned :class:`AnalysisRun` so ``--json`` reads the
    same history the rendered table used.
    """
    log_dir = Path(log_dir)
    output_dir = Path(output_dir)
    if llama_log_dir is None:
        llama_log_dir = log_dir
    profiles: dict | None = None
    if mode_map is None:
        configs = config_loader.discover_configs()
        profiles = configs["profiles"]
        if config is None:
            config = configs["analysis_config"]
        mode_map = bucketing.ModeScheduleMap.from_profiles(
            configs["profiles"],
            configs["analysis_mode"],
            (config or {}).get("session_slot_pool_size"),
            priority_window=bucketing.PriorityWindow.from_config(config),
        )
    schedule = bucketing.schedule_from_config(config, (config or {}).get("session_slot_pool_size"))

    files = log_parser.discover_log_files(log_dir, window_start)
    # The effective margin covers both the busy-time pairing (1h) and the mode
    # timeline (48h) in a single streaming pass.
    margin = max(log_parser.BUSY_WINDOW_MARGIN, log_parser.MODE_TIMELINE_MARGIN)
    events = chain.from_iterable(
        log_parser.iter_events(
            f, window_start, window_end, margin=margin
        )
        for f in files
    )
    summary = aggregation.aggregate(events, window_start, window_end, schedule, mode_map)

    llama_files = llama_log_parser.discover_llama_logs(llama_log_dir, window_start)
    liveness_window = float(
        (config or {}).get("llama_log_liveness_window_seconds")
        or llama_log_parser.DEFAULT_LIVENESS_WINDOW_SECONDS
    )
    container = (config or {}).get("llama_container_name") or os.environ.get(
        "PODMAN_LC_CONTAINER"
    )
    summary.speed = llama_log_parser.build_speed_stats(
        llama_files,
        window_start,
        window_end,
        schedule,
        mode_map,
        log_dir=llama_log_dir,
        liveness_window_seconds=liveness_window,
        container=container,
    )

    # Attributable GPU-activity share via the single producer
    # (``scripts/gpu_utilisation.py``), best-effort: an unreachable store or a
    # window with no observed instants simply yields no row.
    if summary.busy is not None:
        ws = window_start.timestamp()
        we = window_end.timestamp()
        summary.gpu_busy = gpu_busy.compute_gpu_busy(ws, we)

    output_dir.mkdir(parents=True, exist_ok=True)
    archived_to = _archive_existing_outputs(output_dir)
    write_csvs(summary, output_dir)
    write_error_artifacts(summary, output_dir)
    report_path = output_dir / "report.md"
    report_path.write_text(
        build_report(
            summary,
            config,
            summary.speed,
            mode_map,
            profiles=profiles,
            stale_rate_target=stale_rate_target,
            metrics_config=metrics_config,
            metrics_state=metrics_state,
            update_metrics=update_metrics,
            wasted=wasted_compute,
        ),
        encoding="utf-8",
    )
    return AnalysisRun(
        summary=summary,
        files=files,
        archived_to=archived_to,
        mode_map=mode_map,
        stale_rate_target=stale_rate_target,
        metrics_config=metrics_config,
        metrics_state=metrics_state,
        wasted_compute=wasted_compute,
    )


def provider_context_skips_json(
    summary: AnalysisResult, mode_map: bucketing.ModeScheduleMap | None = None
) -> dict:
    """Provider context-ceiling skip summary for the ``--json`` output.

    LP-0MVMBM1Y3001TPRT: ``routing_skip_provider_context`` events are
    per-request size mismatches against a remote entry's ``max_context_tokens``
    (not provider failures). ``share_of_skips`` uses all skip events
    (``routing_skip_local`` + provider-context) as its denominator, matching
    the report's ``% of skips`` column. An event whose line carried no
    ``limit`` is keyed as ``"(unknown)"`` so the absence is visible instead of
    silently dropped (AC8).
    """
    events = summary.provider_context_skip_events
    schedule = bucketing.schedule_from_config(None, None)
    standard = low = 0
    by_provider: Counter = Counter()
    by_limit: Counter = Counter()
    for ev in events:
        by_provider[ev.provider or UNKNOWN_LABEL] += 1
        by_limit[str(ev.limit) if ev.limit is not None else UNKNOWN_LABEL] += 1
        if bucketing.bucket_label(ev.ts, schedule, mode_map) == "cheap":
            low += 1
        else:
            standard += 1
    total_skips = len(summary.routing_skip_events) + len(events)
    return {
        "total": len(events),
        "share_of_skips": round(len(events) / total_skips, 4) if total_skips else 0.0,
        "standard": standard,
        "low": low,
        "by_provider": dict(by_provider.most_common()),
        "by_limit": dict(by_limit.most_common()),
    }


#: A warm routing-gate request is "cheap" for the warm→remote fallback metric
#: when the gate priced fewer new (uncached) tokens than this (the recorded
#: regression case had new_tokens=4 on a ~34k prompt).
WARM_REMOTE_NEW_TOKENS_THRESHOLD = 5_000


def warm_to_remote_fallback_json(
    summary: AnalysisResult,
    *,
    new_tokens_threshold: int = WARM_REMOTE_NEW_TOKENS_THRESHOLD,
) -> dict:
    """Sessions that started local then went remote on a warm, cheap request.

    LP-0MXUB6XBL009R0HK. A session is counted once when it fell back (started
    local and moved to remote — ``SessionStats.fell_back``) and, at or before
    its remote-move timestamp, either:

    - logged a ``routing_check`` with ``cache_state=warm`` and
      ``0 <= new_tokens < new_tokens_threshold``; or
    - logged a ``local_admission_guard decision=reject`` with
      ``reason=prefill_budget_exceeded`` (the flat cold-prefill cap that
      bounced the recorded warm prompt).

    ``sessions`` is the union of the two causes; the split counts are reported
    alongside and a session matching both appears once in each.
    """
    routing_checks: dict[str, list] = {}
    for ev in getattr(summary, "routing_check_events", []) or []:
        if ev.session:
            routing_checks.setdefault(ev.session, []).append(ev)
    budget_rejects: dict[str, list] = {}
    for ev in getattr(summary, "local_admission_events", []) or []:
        if (
            ev.session
            and getattr(ev, "decision", None) == "reject"
            and (getattr(ev, "reason", None) or "") == "prefill_budget_exceeded"
        ):
            budget_rejects.setdefault(ev.session, []).append(ev)

    warm_small: set[str] = set()
    budget: set[str] = set()
    for session_id, stats in summary.sessions.items():
        if not getattr(stats, "fell_back", False):
            continue
        cutoff = getattr(stats, "remote_move_time", None)
        for ev in routing_checks.get(session_id, []):
            if cutoff is not None and ev.ts > cutoff:
                continue
            if (
                getattr(ev, "cache_state", None) == "warm"
                and ev.new_tokens is not None
                and 0 <= ev.new_tokens < new_tokens_threshold
            ):
                warm_small.add(session_id)
                break
        for ev in budget_rejects.get(session_id, []):
            if cutoff is not None and ev.ts > cutoff:
                continue
            budget.add(session_id)
            break

    matched = warm_small | budget
    return {
        "sessions": len(matched),
        "warm_small_new_tokens_sessions": len(warm_small),
        "prefill_budget_exceeded_sessions": len(budget),
        "new_tokens_threshold": new_tokens_threshold,
        "session_ids": sorted(matched),
    }


def summary_to_json(
    summary: AnalysisResult,
    mode_map: bucketing.ModeScheduleMap | None = None,
    config: dict | None = None,
    stale_rate_target: float = capacity_signals.DEFAULT_STALE_RATE_TARGET,
    *,
    metrics_config: str | Path | None = None,
    metrics_state: str | Path | None = None,
    wasted: wasted_compute.WastedCompute | None = None,
) -> dict:
    """Machine-readable summary of the analysis (one dict; JSON-serialisable).

    ``config`` is optional and only used for the config-driven thresholds
    (currently the engine cross-check divergence threshold); passing it keeps
    ``--json``'s figures identical to the Markdown report's.

    ``stale_rate_target`` is the configured ``slots_stale`` rate target the
    ``capacity_signals`` block is evaluated against (LP-0MVU8O4EL005IYP9 AC1.6);
    it defaults to the reference tool's 5 %.

    ``metrics_config`` / ``metrics_state`` locate the scorecard history the
    ``performance_metrics`` block is derived from (LP-0MW1BUAQD001WL8X AC3);
    both default to the committed defaults plus whatever live state file
    exists, and neither is written here.
    """
    sessions = list(summary.sessions.values())
    local_only = sum(1 for s in sessions if s.remote_requests == 0)
    fell_back = sum(1 for s in sessions if s.fell_back)
    remote_only = sum(1 for s in sessions if s.local_requests == 0 and s.remote_requests > 0)
    total = summary.total_requests
    # Contention-prediction block (LP-0MVGR2OXT0096OGK): computed once here and
    # shared by the three keys so the attribution split never drifts between
    # ``denial_attribution`` and ``status_capacity_hint``.
    _contention = denial_attribution_json(summary)
    # Contended-pricing split (LP-0MVS9YKHL007UBBZ AC2): the same computation
    # feeds the markdown section, so the two views cannot disagree.
    _admission = aggregation.admission_breakdown(summary)
    # Measurement provenance (LP-0MVT2QHMU0008F2V): computed once so the two
    # additive keys below are always consistent with each other.
    _measured_decisions, _unmeasured_reasons = _residency_measurement_breakdown(
        summary
    )
    _warmth_declines = Counter(
        getattr(e, "warmth_decline", None)
        for e in (getattr(summary, "residency_events", []) or [])
        if getattr(e, "warmth_decline", None)
    )
    # The residency_source mix sits beside the decline counts (AC5).
    _residency_sources = Counter(
        getattr(e, "residency_source", None)
        for e in (getattr(summary, "residency_events", []) or [])
        if getattr(e, "residency_source", None)
    )
    # Performance scorecard (LP-0MW1BUAQD001WL8X AC3): the per-metric
    # baseline/target/actual/verdict block plus its verdict counts, derived by
    # the same helpers the rendered table uses.
    _metrics_block = performance_metrics_json(
        summary,
        config,
        mode_map,
        metrics_config=metrics_config,
        metrics_state=metrics_state,
    )
    return {
        "window_start": _fmt_ts(summary.window_start),
        "window_end": _fmt_ts(summary.window_end),
        "sessions": len(sessions),
        "local_only_sessions": local_only,
        "fallback_sessions": fell_back,
        "remote_only_sessions": remote_only,
        "hourly_activity": _hourly_activity_json(summary),
        "hourly_session_classification": _hourly_session_classification_json(sessions),
        "total_requests": total,
        "local_requests": summary.local_requests,
        "remote_requests": summary.remote_requests,
        "fallback_events": len(summary.fallback_events),
        "fallback_rate": round((len(summary.fallback_events) / total) if total else 0.0, 4),
        # Per-session fallback-attribution states (LP-0MVMBMSWR0036RES AC5).
        "fallback_attribution": dict(summary.fallback_attribution_counts.most_common()),
        "contention_dispatch": len(summary.contention_dispatch_events),
        "contention_fallback_after_queue": len(summary.contention_fallback_events),
        # Prefill-ETA admission guard (LP-0MVGDUV5E005UWBQ AC2): verdicts taken
        # at the contention-queue point, and how many of the refusals were
        # actually enforced (``enforced=false`` rows are an ``observe``
        # rollout, i.e. would-be refusals).
        # Warm→remote fallback metric (LP-0MXUB6XBL009R0HK): ADDITIVE — the
        # count of sessions that started local then went remote on warm,
        # cheap-token evidence and/or a prefill_budget_exceeded refusal. No
        # pre-existing key changes value or meaning.
        "warm_to_remote_fallback": warm_to_remote_fallback_json(summary),
        "local_admission_reject": sum(
            1
            for e in getattr(summary, "local_admission_events", []) or []
            if getattr(e, "decision", None) == "reject"
        ),
        "local_admission_reject_enforced": sum(
            1
            for e in getattr(summary, "local_admission_events", []) or []
            if getattr(e, "decision", None) == "reject"
            and getattr(e, "enforced", None) != "false"
        ),
        "local_admission_admit": sum(
            1
            for e in getattr(summary, "local_admission_events", []) or []
            if getattr(e, "decision", None) == "admit"
            and not getattr(e, "reason_inert", None)
        ),
        # Inert admits (LP-0MVZF4SU10032OZH): ``decision=admit`` records the
        # guard did not adjudicate. Additive, so a consumer reading the
        # priced-admit counter above keeps its pre-change meaning.
        "local_admission_inert_admit": sum(
            1
            for e in getattr(summary, "local_admission_events", []) or []
            if getattr(e, "decision", None) == "admit"
            and getattr(e, "reason_inert", None)
        ),
        # Contended-pricing split (LP-0MVS9YKHL007UBBZ AC2): the admit/reject
        # verdicts above, split by the pricing ``rate_bucket`` the ETA was
        # calibrated from and by the admission-conversion harness's new-token
        # bands (with per-band admission → local first-byte conversion). Both
        # are ADDITIVE, and buckets/bands with no verdict are omitted rather
        # than zero-filled.
        "local_admission_by_rate_bucket": _admission["by_rate_bucket"],
        "local_admission_by_token_band": _admission["by_token_band"],
        # Idle-aware local admission (LP-0MVGD9Z8Z0055Y5J AC3): economic
        # bypasses served locally because the GPU was idle.
        "local_idle_admit": len(getattr(summary, "idle_admit_events", []) or []),
        # Residency-aware admission (LP-0MVN1IQTF0037WTG AC5): admission
        # decisions carrying a measured reusable prefix, split by verdict, plus
        # post-acceptance evictions by reason.
        "residency_decisions": len(getattr(summary, "residency_events", []) or []),
        "residency_resident_admits": sum(
            1
            for e in getattr(summary, "residency_events", []) or []
            if getattr(e, "decision", None) == "admit"
        ),
        "residency_evicted_denials": sum(
            1
            for e in getattr(summary, "residency_events", []) or []
            if getattr(e, "decision", None) == "resident_prefix_insufficient"
        ),
        "residency_tenant_limit_denials": sum(
            1
            for e in getattr(summary, "residency_events", []) or []
            if getattr(e, "decision", None) == "tenant_limit"
        ),
        # Measurement provenance (LP-0MVT2QHMU0008F2V AC4, downstream handoff to
        # LP-0MVQ4X1S30034BQ1's classifier): the measured decision count and the
        # per-reason unmeasured breakdown. Both are ADDITIVE — every key above
        # keeps its value and meaning. Reasons are the raw ``measurement=``
        # values; ``unrecorded`` covers lines predating the field.
        "residency_measured_decisions": _measured_decisions,
        "residency_unmeasured_reasons": dict(_unmeasured_reasons),
        # Cross-session warmth decline attribution (LP-0MXM4UGM6004UVXZ AC5):
        # per-window counts of each `warmth_decline=` reason, beside the
        # residency_source mix.
        "residency_source_counts": dict(_residency_sources),
        "residency_warmth_decline_counts": dict(_warmth_declines),
        # Slot-ownership pool exhaustion (LP-0MXHNBSR0001E88G AC4): the number
        # of pool-state changes the proxy logged (``slot_pool_exhausted``,
        # once per onset/change of holders) and the per-endpoint breakdown, so
        # starvation is countable from the report. ADDITIVE — no key above
        # changes meaning or value.
        "residency_pool_exhausted_events": len(
            getattr(summary, "pool_exhausted_events", []) or []
        ),
        "residency_pool_exhausted_by_endpoint": dict(
            Counter(
                ev.endpoint or "none"
                for ev in (getattr(summary, "pool_exhausted_events", []) or [])
            )
        ),
        # Residency-retention effectiveness (parent AC9, LP-0MW3GL0HY000SOMZ):
        # the same nine fields the rendered
        # ``## Residency retention effectiveness`` section shows, plus the
        # frozen pre-change ``baseline`` block (LP-0MW3GK8MX003LLMH), so the
        # follow-up measurement item (LP-0MVZ9U8E7007AXPL) compares windows
        # without parsing Markdown. ADDITIVE — every key above keeps its
        # value and meaning; no pre-change key is renamed, removed or retyped.
        "residency_effectiveness": _residency_effectiveness_json(summary),
        "local_evictions": len(getattr(summary, "eviction_events", []) or []),
        # Parent AC7(a), LP-0MVN4LCQJ0034S5S AC2: accepted dispatches evicted
        # before their first byte. Both keys are ADDITIVE — nothing above
        # changes meaning or value.
        "local_evictions_after_acceptance": len(
            getattr(summary, "eviction_after_acceptance_events", []) or []
        ),
        "local_evictions_after_acceptance_by_reason": dict(
            Counter(
                ev.reason or UNKNOWN_LABEL
                for ev in (
                    getattr(summary, "eviction_after_acceptance_events", []) or []
                )
            )
        ),
        # Wasted-GPU-compute block (LP-0MW2SQNHJ0044PV6): the same figures the
        # rendered summary table, detail section and appendix show. ``None``
        # when this run was not given the analysis (e.g. a library caller);
        # ADDITIVE — no key above changes value or meaning.
        "wasted_compute": wasted.to_json() if wasted is not None else None,
        # LP-0MVOAQDB4002D56G (parent AC4): the prefill-regression checks the
        # 24 h certification needs. All ADDITIVE — no key above changes value
        # or meaning.
        #
        # ``audit`` class = a session id beginning ``audit-`` (agent audit
        # traffic from parallel gate runs); every other session, including an
        # unattributed one, is ``user`` traffic. Both are reported so the
        # re-scoped AC4 can gate on user traffic while showing the total.
        "prefill_deadline_events": len(
            getattr(summary, "prefill_deadline_events", []) or []
        ),
        "prefill_deadline_events_by_class": _prefill_deadline_by_class(summary),
        "prefill_budget_refusals": sum(
            1
            for e in getattr(summary, "local_admission_events", []) or []
            if getattr(e, "decision", None) == "reject"
            and (getattr(e, "reason", None) or "") == "prefill_budget_exceeded"
        ),
        "wasted_prefill_tokens": _wasted_prefill_tokens(summary),
        "provider_exhausted_errors": len(
            getattr(summary, "provider_exhausted_events", []) or []
        ),
        "upstream_status_503_errors": sum(
            1
            for e in getattr(summary, "error_events", []) or []
            if getattr(e, "kind", None) == "upstream_http_error"
            and getattr(e, "status", None) == 503
        ),
        "contention_queued_duration_seconds": round(
            sum(float(e.queued_duration or 0.0) for e in summary.contention_dispatch_events)
            + sum(float(e.queued_duration or 0.0) for e in summary.contention_fallback_events),
            3,
        ),
        "dispatch_denied": summary.dispatch_denied_count,
        # Contention-prediction measurements (LP-0MVGR2OXT0096OGK): M1 denial
        # attribution by guard reason/pool state, the payload's own
        # capacity_hint claim, and M3 predicted-vs-observed prefill ETA error.
        # All ADDITIVE — no key above changes value or meaning.
        "denial_attribution": _contention,
        "prefill_eta_error": prefill_eta_error_json(summary, summary.speed),
        "status_capacity_hint": _contention["capacity_hint"],
        "unattributed_events": summary.unattributed_events,
        # Measured-usage coverage (LP-0MVMHNVKT003PRIK AC4): terminal lines with
        # measured token counts vs. terminal lines with none (unknown, not zero).
        "streams_with_usage": getattr(summary, "streams_finished", 0),
        "streams_without_usage": getattr(summary, "streams_without_usage", 0),
        "streams_without_usage_by_provider": dict(
            getattr(summary, "streams_without_usage_by_provider", None) or {}
        ),
        "hold_cycle_routing_skip_events": summary.hold_cycle_reemission_count,
        "provider_context_skips": provider_context_skips_json(summary, mode_map),
        "standard_sessions": sum(1 for s in sessions if s.bucket != "cheap"),
        "low_priority_sessions": sum(1 for s in sessions if s.bucket == "cheap"),
        "errors": len(summary.error_events),
        "errors_by_type": dict(summary.error_counts.most_common()),
        "errors_by_provider_model": error_provider_model_json(summary),
        "errors_by_root_cause": root_cause_json(summary),
        "compaction": compaction_json(summary),
        "recommendations": len(
            recommendations.generate_recommendations(summary, config, mode_map)
        ),
        "local_busy": _busy_json(summary.busy),
        # Engine cross-check (LP-0MVNWULLI006ZYXX): proxy-inferred phase
        # slot-seconds vs llama-server's summed per-task eval durations, with
        # per-phase availability/reason and the divergent phases. ADDITIVE —
        # every key above keeps its value and meaning.
        "engine_cross_check": engine_cross_check.compute(summary, config),
        "gpu_busy": _gpu_busy_json(summary.gpu_busy) if summary.gpu_busy else None,
        "local_prefill": _prefill_json(summary.busy),
        "decode_speed": _speed_json(summary.speed) if summary.speed else None,
        "prompt_eval_speed": _speed_json(summary.speed, "prompt_eval") if summary.speed else None,
        "ttft": _ttft_json(summary.ttft_events, summary.sessions),
        # Prompt-cache measurement provenance (LP-0MXHNB1IT005A0NU): the same
        # counts the rendered data section states, from the one breakdown
        # helper, so `--json` and the Markdown can never disagree. ADDITIVE —
        # `null` when the window logged no cache evidence, never a fabricated
        # 0. `median_cached_ratio` is measured-only and `median_na_reason`
        # states the absence when it is `null`.
        "prompt_cache": _prompt_cache_measurement_breakdown(summary.ttft_events),
        # Local-turn coverage (LP-0MVM93DE6009JGBU): the same derivation the
        # Markdown section renders, so `--json` consumers need not scrape it.
        "local_turn_coverage": local_turn_coverage(summary),
        # Context size at fallback by percentile band (LP-0MVZ6EAZR001DX5E):
        # the same derivation the Markdown section renders (cohort counts, the
        # ten band rows and the per-band top-two reason shares). ADDITIVE —
        # every key above keeps its value and meaning; an empty window reports
        # an empty band list and zero cohort counts rather than omitting the
        # key.
        CONTEXT_AT_FALLBACK_JSON_KEY: context_at_fallback_by_percentile(summary),
        # Local capacity signals (LP-0MVU8O4EL005IYP9 AC1.5): the same
        # ``slots_stale`` figures and target verdict the Markdown section
        # renders. ADDITIVE — every key above keeps its value and meaning.
        "capacity_signals": capacity_signals_json(summary, stale_rate_target),
        # Performance scorecard (LP-0MW1BUAQD001WL8X AC3): keyed by metric id
        # so an audit can read one metric without scanning a list. ADDITIVE —
        # every key above keeps its value and meaning. The verdict counts are a
        # sibling key (not an entry inside the block, which holds exactly one
        # entry per registered metric) so ``set(block)`` stays the registry.
        "performance_metrics": _metrics_block,
        "performance_metrics_counts": _verdict_counts(_metrics_block),
    }


def _hourly_session_classification_json(sessions: list[SessionStats]) -> list[dict]:
    """JSON-friendly per-hour session-classification counts (absolute hour).

    Keyed by the absolute top-of-hour in which each session's first request
    started (LP-0MTYAZFGN003BYQS); the report table no longer shows these
    columns, but the machine-readable summary keeps the journey split.
    """
    return [
        {
            "hour": _fmt_ts(hour),
            "local_only": counts["local_only"],
            "fell_back": counts["fell_back"],
            "remote_only": counts["remote_only"],
        }
        for hour, counts in sorted(_hourly_session_classification(sessions).items())
    ]


def _hourly_activity_json(summary: AnalysisResult) -> list[dict]:
    """JSON-friendly per-hour activity counters (absolute hour -> counts).

    Mirrors the ``## Summary by hour`` activity columns so agents can query
    per-hour traffic without scraping the Markdown (LP-0MTYAZFGN003BYQS).

    Each entry also carries the hour's local-availability classification
    (LP-0MVKUKG3F0035I85): ``state`` is the rendered ``+``-joined label and
    ``states`` the ordered tuple, accompanied by the raw evidence counters
    (``local_dispatch_attempts`` / ``local_served`` / ``local_denials`` /
    ``lease_active_fallbacks``) so a consumer can audit the verdict instead of
    trusting it.
    """
    entries: list[dict] = []
    for hour, counts in sorted(summary.hourly_activity.items()):
        availability = aggregation.hour_availability(hour, counts)
        entries.append(
            {
                "hour": _fmt_ts(hour),
                "state": availability.label,
                "states": list(availability.states),
                "requests_started": counts.get("requests_started", 0),
                "local_attempts": counts.get("local_attempts", 0),
                "local_served": counts.get("local_served", 0),
                "local_dispatch_attempts": availability.local_dispatch_attempts,
                "local_denials": availability.local_denials,
                "lease_active_fallbacks": availability.lease_active_fallbacks,
                "fallbacks": counts.get("fallbacks", 0),
                "local_skip": counts.get("local_skip", 0),
            }
        )
    return entries


def _ttft_json(
    ttft_events: list[log_parser.LogEvent],
    sessions: dict[str, SessionStats],
) -> dict | None:
    """Machine-readable TTFT summary for ``summary_to_json``.

    Returns p10 / median / p90 in milliseconds for Total/Fast/Cheap buckets
    (Fast/Cheap via mode-aware session bucketing, LP-0MUI56OCI008EGML), with
    ``null`` percentiles for a bucket that has no samples; returns ``None`` when
    no TTFT data is available.
    """
    buckets = _ttft_buckets(ttft_events, sessions)
    if not buckets["total"]:
        return None

    def _stats(values: list[float]) -> dict:
        if not values:
            return {"samples": 0, "p10": None, "median": None, "p90": None}
        return {
            "samples": len(values),
            "p10": round(_percentile(values, 10), 1),
            "median": round(_percentile(values, 50), 1),
            "p90": round(_percentile(values, 90), 1),
        }

    return {
        "total": _stats(buckets["total"]),
        "fast": _stats(buckets["fast"]),
        "cheap": _stats(buckets["cheap"]),
    }


def _phase_json(stats: aggregation.SlotSecondsStats | None) -> dict:
    """JSON-friendly slot-seconds statistics for one local phase.

    Absent stats render as zeros/Nones (no samples), never as a missing key, so
    a JSON consumer can always read ``prefill`` and ``decode``.
    """
    if stats is None:
        return {
            "slot_seconds": 0.0,
            "pct": 0.0,
            "samples": 0,
            "unknown_streams": 0,
            "p10": None,
            "p50": None,
            "p90": None,
            "max_seconds": None,
        }
    return {
        "slot_seconds": stats.total_seconds,
        "pct": 0.0,  # filled by :func:`_prefill_vs_decode_json`
        "samples": stats.count,
        "unknown_streams": stats.unknown_count,
        "p10": stats.p10,
        "p50": stats.p50,
        "p90": stats.p90,
        "max_seconds": stats.max_seconds,
    }


def _prefill_vs_decode_json(busy: aggregation.BusyStats) -> dict:
    """Machine-readable phase slot-time split (LP-0MVJNDOUU0059MMO)."""
    _prefill_total, _decode_total, combined, prefill_pct = _phase_split(busy)
    prefill = _phase_json(busy.prefill_stats)
    decode = _phase_json(busy.decode_stats)
    prefill["pct"] = prefill_pct
    decode["pct"] = round(100.0 - prefill_pct, 1) if combined else 0.0
    return {
        "unit": aggregation.SLOT_SECONDS_UNIT,
        "combined_slot_seconds": combined,
        "prefill": prefill,
        "decode": decode,
    }


def _prefill_json(busy: aggregation.BusyStats | None) -> dict | None:
    """JSON-friendly local prefill statistics for ``summary_to_json``
    (LP-0MVJNW6SN008AKH3).

    ``None`` when the window has no local traffic (mirrors ``local_busy``); a
    zeros/Nones object when there is local traffic but no measurable prefill,
    so a consumer can always read the keys. Every duration is
    **slot-seconds** (the sum of the per-stream prefill work, not the
    wall-clock union on :class:`aggregation.BusyStats`), labelled via
    ``unit``; streams without an observable prefill are counted in
    ``unknown_prefill`` and excluded from the percentiles.
    """
    if busy is None:
        return None
    stats = busy.prefill_stats
    if stats is None or not stats.has_samples:
        return {
            "unit": aggregation.SLOT_SECONDS_UNIT,
            "slot_seconds": 0.0,
            "count": 0,
            "streams": stats.stream_count if stats is not None else 0,
            "unknown_prefill": stats.unknown_count if stats is not None else 0,
            "p10": None,
            "p50": None,
            "p90": None,
            "max_seconds": None,
        }
    return {
        "unit": aggregation.SLOT_SECONDS_UNIT,
        "slot_seconds": stats.total_seconds,
        "count": stats.count,
        "streams": stats.stream_count,
        "unknown_prefill": stats.unknown_count,
        "p10": stats.p10,
        "p50": stats.p50,
        "p90": stats.p90,
        "max_seconds": stats.max_seconds,
    }


def _busy_json(busy: aggregation.BusyStats | None) -> dict | None:
    """JSON-friendly local-model utilization summary (None when no local traffic).

    ``busy_seconds`` is the **dispatch → finish** union
    (LP-0MVJN9H2I00116FP); the retained decode-only union lands in
    ``decode_busy_seconds`` (the labelled lower bound), the wall-clock
    prefill span (upper − lower) in ``prefill_busy_seconds``, and the
    definition marker in ``definition`` so a consumer never needs to infer
    the semantics (LP-0MVJNW6SN008AKH3).
    """
    if busy is None:
        return None
    return {
        "window_seconds": busy.window_seconds,
        "busy_seconds": busy.busy_seconds,
        "busy_pct": round(busy.busy_pct, 1),
        # Busy definition (LP-0MVJNW6SN008AKH3): the dispatch → finish
        # union, with the retained decode-only figure as the lower bound and
        # the wall-clock prefill span (upper − lower) alongside.
        "definition": busy.busy_definition,
        "decode_busy_seconds": busy.decode_busy_seconds,
        "prefill_busy_seconds": busy.prefill_busy_seconds,
        "prefill_extended_streams": busy.prefill_extended_streams,
        "upper_bound_label": aggregation.BUSY_UPPER_BOUND_LABEL,
        "lower_bound_label": aggregation.BUSY_LOWER_BOUND_LABEL,
        "idle_seconds": round(busy.idle_seconds, 1),
        "idle_pct": round(busy.idle_pct, 1),
        "total_compute_seconds": busy.total_compute_seconds,
        "streams": busy.streams,
        "avg_stream_duration_seconds": busy.avg_stream_duration,
        "peak_concurrency": busy.peak_concurrency,
        "avg_concurrency": busy.avg_concurrency,
        "unfinished_streams": busy.unfinished_streams,
        "pre_window_unfinished": busy.pre_window_unfinished,
        "fast_busy_seconds": busy.fast_busy_seconds,
        "cheap_busy_seconds": busy.cheap_busy_seconds,
        "fast_window_seconds": busy.fast_window_seconds,
        "cheap_window_seconds": busy.cheap_window_seconds,
        "hourly_busy": [
            {"hour": _fmt_ts(hour), "seconds": seconds}
            for hour, seconds in busy.hourly_busy
        ],
        # Phase slot-time split (LP-0MVJNDOUU0059MMO): prefill vs decode as
        # slot-seconds and % of combined phase slot-time (sums to 100%).
        "prefill_vs_decode": _prefill_vs_decode_json(busy),
    }


def _gpu_busy_json(gpu: object | None) -> dict | None:
    """JSON-friendly attributable GPU-activity share (the one reported measure).

    The attributable share — ``gpu:computing_workload:bool`` (power ≥ 90 W
    **and** ≥ 1 busy local slot), produced only by
    ``scripts/gpu_utilisation.py`` — is the report's sole GPU-usage figure
    (LP-0MWG7KQVZ008DBZM). Coverage is grid-honest: the ``coverage`` block names
    the expected/observed/computing/idle/unknown sample counts and the
    ``unknown_*`` fields carry the unobserved share, so a monitoring gap can
    never read as idle or inflate the figure. ``hourly`` carries the same
    measure bucketed per absolute hour (``attributable_pct`` is ``null`` for an
    hour with no observed instants). The log-derived ``local_busy``
    (``dispatch → finish``) is a separate ``--json`` key and the capacity figure
    gates quote. Returns ``None`` when the query fails or the window has no
    observed instants.
    """
    if gpu is None:
        return None
    return {
        "computing_fraction": round(gpu.computing_fraction, 4),
        "busy_seconds": round(gpu.busy_seconds, 1),
        "idle_seconds": round(gpu.idle_seconds, 1),
        "unknown_seconds": round(gpu.unknown_seconds, 1),
        "busy_pct": round(gpu.busy_pct, 1),
        "idle_pct": round(gpu.idle_pct, 1),
        "unknown_pct": round(gpu.unknown_pct, 1),
        "total_seconds": round(gpu.total_seconds, 1),
        # Coverage the shares are computed on (grid-honest, LP-0MW5K8YE9001QO39).
        "coverage": {
            "expected_samples": gpu.expected_samples,
            "observed_samples": gpu.observed_samples,
            "computing_samples": gpu.computing_samples,
            "idle_samples": gpu.idle_samples,
            "unknown_samples": gpu.unknown_samples,
        },
        "shares_pct": {
            "computing": round(gpu.busy_pct, 1),
            "idle": round(gpu.idle_pct, 1),
            "unknown": round(gpu.unknown_pct, 1),
        },
        # Per-hour attributable share (the same measure, bucketed by absolute
        # hour): the machine-readable twin of the ``## Summary by hour`` column.
        "hourly": [
            share.to_dict() for share in getattr(gpu, "hourly_shares", None) or []
        ],
        # Smoothed power trace (1-min means of the producer's 15-s series).
        "smoothed_power": [
            {"timestamp": int(ts), "power_watts": round(w, 2)}
            for ts, w in gpu.smoothed_power_values
        ],
    }


def _matched_prefill_eta(summary: AnalysisResult) -> dict:
    """Matched per-dispatch prefill-ETA accuracy (LP-0MVSD5RJW008F1IB AC1).

    Joins each local dispatch's first byte to the ETA the *admission guard
    priced for that same dispatch*: predicted = the guard record's
    ``eta_prefill_s`` (the own-prefill term — not ``projected_wait_s``, which
    adds occupancy the observed first byte already includes once), observed =
    that dispatch's ``dispatch_to_first_byte_ms``. The join key is the
    ``session=`` identifier both lines carry.

    Reporting rules from the brief:

    - a dispatch with no matching guard record is **unmatched** and never
      folded into the matched figure (the guard is inert for uncalibrated
      buckets and logs nothing for inactive observe-mode decisions);
    - observe-policy pairs (a would-be refusal priced without enforcement)
      are valid *pricing* measurements and are included, but counted
      separately from ordinary admitted dispatches so a rollout window stays
      interpretable. The log's ``enforced`` token means "the refusal was
      applied" — it is ``false`` for every admitted request, so the ``policy``
      token decides the split;
    - an **enforced refusal never pairs**: it refused that request, so a later
      first byte in the same session belongs to a different request. Those
      records are counted in ``enforced_refusals`` and excluded from the
      candidate set (the dispatch becomes unmatched);
    - guard records whose priced ETA is ``0`` (the calibration-independent
      cold-prefill budget refusal) are not estimates and are skipped.
    """
    def _num(value) -> float | None:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        return out if math.isfinite(out) else None

    guards: dict[str, list[tuple[datetime, float, str | None]]] = {}
    enforced_refusals = 0
    for event in getattr(summary, "local_admission_events", []) or []:
        session = getattr(event, "session", None)
        eta = _num(getattr(event, "eta_prefill_s", None))
        if not session or eta is None or eta <= 0.0:
            continue
        if getattr(event, "enforced", None) == "true":
            # A refusal that was actually applied: the request did not
            # dispatch, so it is never a pairing candidate.
            enforced_refusals += 1
            continue
        guards.setdefault(session, []).append(
            (event.ts, eta, getattr(event, "policy", None))
        )
    for entries in guards.values():
        entries.sort(key=lambda item: item[0])

    dispatches = 0
    unmatched = 0
    pairs: list[tuple[float, float, str | None]] = []
    for event in getattr(summary, "ttft_events", []) or []:
        if getattr(event, "ttft_source", None) not in (None, "local"):
            continue
        service_ms = _num(getattr(event, "dispatch_to_first_byte_ms", None))
        session = getattr(event, "session", None)
        if service_ms is None or service_ms <= 0.0:
            continue
        dispatches += 1
        candidates = guards.get(session) if session else None
        if not candidates:
            unmatched += 1
            continue
        # The guard fires at admission, before the first byte: take the last
        # decision at or before it (falling back to the earliest recorded one).
        chosen = candidates[0]
        for candidate in candidates:
            if candidate[0] <= event.ts:
                chosen = candidate
        pairs.append((chosen[1], service_ms / 1000.0, chosen[2]))

    predicted = [p for p, _o, _pol in pairs]
    observed = [o for _p, o, _pol in pairs]
    relative = [
        (p - o) / o * 100.0 for p, o in zip(predicted, observed) if o > 0
    ]
    rel_p50 = _percentile(relative, 50)
    rel_p90 = _percentile(relative, 90)
    if not pairs or rel_p50 is None:
        verdict = "inconclusive"
    elif abs(rel_p50) <= PREFILL_ETA_MATCH_TOLERANCE_PCT:
        verdict = "matches_reality"
    elif rel_p50 > 0:
        verdict = "over_predicts"
    else:
        verdict = "under_predicts"

    def _r(value: float | None) -> float | None:
        return round(value, 2) if value is not None else None

    return {
        "pairs": len(pairs),
        "dispatches": dispatches,
        "unmatched_dispatches": unmatched,
        # Mutually exclusive split of the matched pairs: an observe-policy
        # would-be refusal, or an ordinary admitted dispatch. Enforced
        # refusals are excluded from pairing entirely (``enforced_refusals``
        # counts the guard records dropped for that reason).
        "admitted_pairs": sum(1 for _p, _o, pol in pairs if pol != "observe"),
        "observe_pairs": sum(1 for _p, _o, pol in pairs if pol == "observe"),
        "enforced_refusals": enforced_refusals,
        "predicted_p50": _r(_percentile(predicted, 50)),
        "predicted_p90": _r(_percentile(predicted, 90)),
        "observed_p50": _r(_percentile(observed, 50)),
        "observed_p90": _r(_percentile(observed, 90)),
        "relative_error_p50_pct": _r(rel_p50),
        "relative_error_p90_pct": _r(rel_p90),
        "tolerance_pct": PREFILL_ETA_MATCH_TOLERANCE_PCT,
        "verdict": verdict,
    }


def prefill_eta_error_json(
    summary: AnalysisResult, speed: llama_log_parser.SpeedStats | None
) -> dict:
    """M3 (LP-0MVGR2OXT0096OGK): predicted-vs-observed prefill ETA error.

    Two comparisons, because a cache-cold reference bound and a per-request
    estimate answer different questions (LP-0MVSD5RJW008F1IB AC1/AC3):

    - **bound vs served remainder** (the historical quantile-matched table).
      Predicted: every non-``None`` ``prefill_eta_seconds`` published on
      ``status_request`` polls inside the window. Observed: the llama-server
      ``prompt eval time`` durations (seconds) for the dispatches that ran.
      The two streams cannot be joined 1:1 (llama-server eval lines carry no
      per-line timestamps — see REFERENCE.md limitations), so the comparison
      is quantile-matched. The prediction is a cache-cold reference-prompt
      *bound* while the observation is the *uncached remainder* of mostly-warm
      prompts, so a large gap is expected; the only meaningful question is
      whether the bound is **violated** (observed p90 above predicted p50).
      That is reported one-sided as ``bound_holds`` / ``bound_violated`` /
      ``inconclusive`` (below :data:`PREFILL_ETA_BOUND_MIN_SAMPLES` observed
      samples) — never as a two-sided calibration verdict.
    - **matched per-dispatch accuracy** (``matched``): the ETA the guard priced
      for a dispatch vs that same dispatch's ``dispatch_to_first_byte_ms``,
      where the 25 % two-sided tolerance *is* meaningful
      (:func:`_matched_prefill_eta`).

    The pre-existing keys (``predicted`` / ``observed`` / ``error_p50`` /
    ``error_p90`` / ``relative_error_*`` / ``tolerance_pct`` / ``verdict``)
    keep their names and shapes for trend continuity; ``verdict`` now reports
    the one-sided bound test, and ``comparison`` states which comparison it
    describes.
    """
    predicted = sorted(
        float(e.prefill_eta_seconds)
        for e in getattr(summary, "status_request_events", []) or []
        if getattr(e, "prefill_eta_seconds", None) is not None
    )
    observed = sorted(float(v) for v in (getattr(speed, "prompt_eval_seconds", None) or []))
    pred_p50 = _percentile(predicted, 50)
    pred_p90 = _percentile(predicted, 90)
    obs_p50 = _percentile(observed, 50)
    obs_p90 = _percentile(observed, 90)
    # Duration percentiles are reported to 2 dp (seconds) so JSON consumers
    # never see float-representation dust like 8.600000000000001.
    pred_p50 = round(pred_p50, 2) if pred_p50 is not None else None
    pred_p90 = round(pred_p90, 2) if pred_p90 is not None else None
    obs_p50 = round(obs_p50, 2) if obs_p50 is not None else None
    obs_p90 = round(obs_p90, 2) if obs_p90 is not None else None

    def _error(pred: float | None, obs: float | None) -> float | None:
        if pred is None or obs is None:
            return None
        return round(pred - obs, 1)

    def _relative(pred: float | None, obs: float | None) -> float | None:
        if pred is None or obs is None or not obs:
            return None
        return round((pred - obs) / obs * 100.0, 1)

    err_p50 = _error(pred_p50, obs_p50)
    err_p90 = _error(pred_p90, obs_p90)
    rel_p50 = _relative(pred_p50, obs_p50)
    rel_p90 = _relative(pred_p90, obs_p90)
    # One-sided bound test (Q3 = replace the two-sided tolerance here): the
    # cache-cold bound must not be exceeded by the served p90. Below the
    # sample floor the window cannot decide, and ``inconclusive`` says so.
    if (
        pred_p50 is None
        or obs_p90 is None
        or len(observed) < PREFILL_ETA_BOUND_MIN_SAMPLES
    ):
        bound_verdict = "inconclusive"
        bound_holds: bool | None = None
    elif obs_p90 <= pred_p50:
        bound_verdict = "bound_holds"
        bound_holds = True
    else:
        bound_verdict = "bound_violated"
        bound_holds = False
    return {
        "comparison": "bound_vs_served_remainder",
        "predicted": {
            "samples": len(predicted),
            "p50": pred_p50,
            "p90": pred_p90,
        },
        "observed": {
            "samples": len(observed),
            "p50": obs_p50,
            "p90": obs_p90,
        },
        "error_p50": err_p50,
        "error_p90": err_p90,
        "relative_error_p50_pct": rel_p50,
        "relative_error_p90_pct": rel_p90,
        "tolerance_pct": PREFILL_ETA_MATCH_TOLERANCE_PCT,
        # One-sided bound test (AC3): observed p90 must stay within the
        # published p50 bound.
        "bound": {
            "verdict": bound_verdict,
            "holds": bound_holds,
            "predicted_p50": pred_p50,
            "observed_p90": obs_p90,
            "observed_samples": len(observed),
            "min_samples": PREFILL_ETA_BOUND_MIN_SAMPLES,
            "margin_seconds": (
                round(pred_p50 - obs_p90, 2)
                if pred_p50 is not None and obs_p90 is not None
                else None
            ),
        },
        "verdict": bound_verdict,
        # Matched per-dispatch accuracy (AC1): the 25 % two-sided tolerance
        # applies here, where predicted and observed describe one dispatch.
        "matched": _matched_prefill_eta(summary),
        # Measured-basis coverage (LP-0MWRQ6LSV009DVP4 AC3/AC4): the share of
        # ETA-priced admissions backed by a measurement, and the p50/p90 of
        # the **absolute** relative error on matched pairs (the parent's
        # ``prefill_eta_accuracy`` figure and its tail). All ADDITIVE — no key
        # above changes value or meaning.
        "basis_split": aggregation.prefill_eta_basis_share(summary),
        "accuracy": {
            "samples": len(aggregation.prefill_eta_pairs(summary)),
            "p50_pct": aggregation.prefill_eta_accuracy(summary),
            "p90_pct": aggregation.prefill_eta_accuracy_p90(summary),
        },
    }


def denial_attribution_json(summary: AnalysisResult) -> dict:
    """M1/M2 JSON surface (LP-0MVGR2OXT0096OGK): denial attribution split.

    ``local_dispatch_denied`` lines carry no ``lease_state``; each is joined to
    its decision-block ``local_admission_guard`` reject (nearest within
    :data:`aggregation.DENIAL_GUARD_JOIN_WINDOW_SECONDS`, inclusive) and the
    pool-state verdict is derived from the guard's measured fields. Denials
    with no guard in the block are ``unattributed``. Per-hour rows pair the
    attribution split with the hour's local busy fraction (M2 corroboration:
    a denial hour whose busy% is ~0 is a false-busy hour).

    ``capacity_hint`` — the payload field under test — is summarised from the
    ``status_request`` polls so the payload's own claim is compared against
    the measured reality (the same ``denials`` can coincide with an
    ``idle``-claimed pool).
    """
    attrs = getattr(summary, "denial_attributions", []) or []
    statuses = getattr(summary, "status_request_events", []) or []
    denials_total = int(summary.dispatch_denied_count)
    attributed = len(attrs)
    by_verdict: Counter[str] = Counter(a.verdict for a in attrs)
    by_reason: Counter[str] = Counter(a.guard_reason for a in attrs if a.guard_reason)
    capacity: Counter[str] = Counter(e.capacity_hint for e in statuses if e.capacity_hint)

    busy_hourly = dict(
        getattr(getattr(summary, "busy", None), "hourly_busy", []) or []
    )
    denials_by_hour: Counter[datetime] = Counter(
        e.ts.replace(minute=0, second=0, microsecond=0)
        for e in getattr(summary, "dispatch_denied_events", []) or []
    )
    verdicts_by_hour: dict[datetime, Counter[str]] = {}
    for a in attrs:
        hk = a.ts.replace(minute=0, second=0, microsecond=0)
        verdicts_by_hour.setdefault(hk, Counter())[a.verdict] += 1

    per_hour: list[dict] = []
    for hk in sorted(denials_by_hour):
        window_seconds = max(
            0.0,
            (
                min(summary.window_end, hk + timedelta(hours=1))
                - max(summary.window_start, hk)
            ).total_seconds(),
        )
        busy_seconds = float(busy_hourly.get(hk, 0.0))
        vh = verdicts_by_hour.get(hk, Counter())
        row: dict = {
            "hour": _fmt_ts(hk),
            "denials": denials_by_hour[hk],
            "attributed": sum(vh.values()),
            "unattributed": denials_by_hour[hk] - sum(vh.values()),
            "busy_seconds": round(busy_seconds, 1),
            "busy_pct": round(busy_seconds / window_seconds * 100.0, 1) if window_seconds else 0.0,
        }
        for verdict in aggregation.DENIAL_VERDICT_ORDER:
            row[verdict] = vh.get(verdict, 0)
        per_hour.append(row)

    idle_share_pct = (
        round(by_verdict.get(aggregation.DENIAL_VERDICT_IDLE_LEASED, 0) / attributed * 100.0, 1)
        if attributed
        else None
    )
    if not attributed:
        verdict = "inconclusive"
    elif idle_share_pct is not None and idle_share_pct >= IDLE_LEASED_SHARE_THRESHOLD_PCT:
        verdict = "does_not_match_reality"
    else:
        verdict = "matches_reality"

    return {
        "denials": denials_total,
        "attributed": attributed,
        "unattributed": denials_total - attributed,
        "join_window_seconds": aggregation.DENIAL_GUARD_JOIN_WINDOW_SECONDS,
        "idle_leased_share_pct": idle_share_pct,
        "by_verdict": {v: by_verdict.get(v, 0) for v in aggregation.DENIAL_VERDICT_ORDER},
        "by_guard_reason": dict(sorted(by_reason.items(), key=lambda kv: (-kv[1], kv[0]))),
        "per_hour": per_hour,
        "capacity_hint": dict(sorted(capacity.items(), key=lambda kv: (-kv[1], kv[0]))),
        "verdict": verdict,
    }


def compaction_json(summary: AnalysisResult) -> dict:
    """Machine-readable compaction summary for ``summary_to_json``.

    Built from ``AnalysisResult.compaction_events`` and the session stats;
    suitable for ``--json | jq .compaction``. Structure mirrors the report
    section: top-line counts, per-bucket / per-action breakdown, token and
    turn economics, and fallback-avoidance impact. No mode-timeline
    approximation is baked in — it is streaming-discovered at report time.
    """
    events = summary.compaction_events
    impact = aggregation.compaction_impact(summary.sessions, events, None)
    pre_sum = 0
    post_sum = 0
    counted = 0
    for e in events:
        if e.pre_tokens is not None and e.post_tokens is not None:
            pre_sum += e.pre_tokens
            post_sum += e.post_tokens
            counted += 1
    avg_pre = round(pre_sum / counted) if counted else None
    avg_post = round(post_sum / counted) if counted else None
    return {
        "events": len(events),
        "compact_events": sum(1 for e in events if e.kind == "compaction_event"),
        "backstop_events": sum(1 for e in events if e.kind == "compaction_backstop"),
        "churn_events": sum(1 for e in events if e.kind == "compaction_churn"),
        "sessions_with_compaction": impact["sessions_with_compaction"],
        "by_action": impact["by_action"],
        "by_reason": impact["by_reason"],
        "bucket_counts": impact["bucket_counts"],
        "bucket_dry_live": impact["bucket_dry_live"],
        "dry_run": impact["dry_run"],
        "avg_pre_tokens": avg_pre,
        "avg_post_tokens": avg_post,
        "avg_tokens_saved": (avg_pre - avg_post) if (avg_pre is not None and avg_post is not None) else None,
        "stayed_local": impact["stayed_local"],
        "fell_back": impact["fell_back"],
        "would_have_avoided": impact["would_have_avoided"],
        "would_still_fallback": impact["would_still_fallback"],
        "avoided": impact["avoided"],
        "backstop_sessions": impact["backstop_sessions"],
    }


def _speed_json(speed: llama_log_parser.SpeedStats, kind: str = "decode") -> dict:
    """JSON-friendly speed summary (total bucket only), plus the diagnostic
    context that lets an empty window explain itself (LP-0MVJNIZRO008S031):
    the log directory scanned, the files discovered/outside/unrecognised and
    the per-file scan outcomes.
    """
    buckets = speed.decode if kind == "decode" else speed.prompt_eval
    b = buckets[TOTAL]
    out = {
        "samples": b.count,
        "median_tok_s": b.median,
        "p90_tok_s": b.p90,
        "p10_tok_s": b.p10,
        "files_parsed": speed.files_parsed,
        "files_skipped": speed.files_skipped,
    }
    out["log_dir"] = speed.log_dir
    out["files_discovered"] = speed.files_discovered
    out["files_outside_window"] = list(speed.outside_window_files or [])
    out["files_unrecognised"] = list(speed.ignored_logs or [])
    out["qwen3_ports"] = list(speed.qwen3_ports or [])
    out["eval_lines_total"] = sum(d.eval_lines for d in speed.file_diagnostics)
    out["eval_lines_matched"] = sum(d.samples_in_window for d in speed.file_diagnostics)
    out["file_diagnostics"] = [
        {
            "file": d.name,
            "status": d.status,
            "reason": d.reason,
            "port": d.port,
            "port_source": d.port_source,
            "mtime": d.mtime,
            "lines_scanned": d.lines_scanned,
            "eval_lines": d.eval_lines,
            "eval_lines_matched": d.eval_lines_matched,
            "samples_in_window": d.samples_in_window,
            "ports_seen": d.ports_seen,
            "unparsed_timing_lines": d.unparsed_timing_lines,
            "unparsed_timing_sample": d.unparsed_timing_sample,
        }
        for d in speed.file_diagnostics
    ]
    if b.count == 0:
        out["empty_window_reasons"] = llama_log_parser.empty_window_reasons(speed)
    return out
