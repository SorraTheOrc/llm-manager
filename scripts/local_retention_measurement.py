#!/usr/bin/env python3
"""Before/after measurement of local retention and session interleaving.

LP-0MXNUGCYI004WDHM — step 5 of epic LP-0MXNUFNZM003YTA9 ("Keep local work
local"). A deterministic derivation over the proxy log stream for two windows
(baseline and post-change); no proxy state, no live slot, no network.

What it derives (per window)
----------------------------
* completed turns, local share and per-hour turn rates (``Stream finished:``,
  error terminals ``reason=error`` excluded);
* per-session local↔remote transitions, ordered by time within each session;
* ``Fallback triggered … from=local-qwen`` events by reason;
* ``local_admission_guard`` decisions: admits, rejects by reason and the
  cold-priced ``prefill_budget_exceeded`` refusals (``capacity_basis=cold``);
* restore outcomes / hit rate (``explain_virtual_slot_restores.collect``);
* the queue-wait distribution (``queue_wait_ms=`` on ``dispatch_first_byte_ms=``
  lines) with the >100 ms / >1 s / >10 s tails;
* the dispatch ``cache_state`` mix (warm / restored / cold / unknown);
* post-acceptance evictions (``local_eviction_after_acceptance``) by reason and
  the ``measured_cache_abort`` / ``local_dispatch_denied`` /
  ``local_dispatch_yield`` / ``abandoned_slot_drain`` counters;
* log coverage (``scripts/lib/proxy_logs.measure_log_coverage``) and proxy
  restart markers (``Logging initialised … pid=``) inside the window;
* optionally, a subset of an ``analyze_proxy_usage.py --json`` summary
  (``--analyzer-before`` / ``--analyzer-after``) for figures that are not
  cheaply re-derivable here (local busy %, residency admits, analyzer request
  counts).

Synthetic/test sessions
-----------------------
Audit fixtures (``session=audit-…``: lease fixtures, phantom-occupancy and
prefill probes) issue genuine inference but are not operator workload — the
usage report already classifies them as agent-audit traffic
(``.pi/skills/proxy-usage-analysis/scripts/reporting.py::AUDIT_SESSION_PREFIX``).
They are excluded from every metric here by default; the ``unfiltered`` block
keeps the all-session totals so the exclusion delta stays visible, and
``--include-synthetic`` disables the filter. Analyzer-derived figures are over
all sessions (the analyzer has no session filter) and are labelled
``analyzer_all_sessions``.

Usage
-----
    ./scripts/local_retention_measurement.py \\
        --before-start '2026-12-14 18:47:00' --before-end '2026-12-14 21:47:00' \\
        --after-start '2026-12-16 00:32:00' --after-end '2026-12-17 00:32:00' \\
        --analyzer-before /tmp/retention-measure/base.json \\
        --analyzer-after /tmp/retention-measure/post.json \\
        --json
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import explain_virtual_slot_restores as restores  # noqa: E402
from lib.proxy_logs import (  # noqa: E402
    discover_proxy_log_files,
    measure_log_coverage,
    open_proxy_log_text,
    parse_line_timestamp,
)

#: Session-id prefixes for synthetic/test traffic (mirrors the usage report's
#: ``AUDIT_SESSION_PREFIX``). Audit fixtures are agent-audit traffic, not
#: operator workload.
SYNTHETIC_SESSION_PREFIXES: tuple[str, ...] = ("audit-",)

WORK_ITEM = "LP-0MXNUGCYI004WDHM"
TIMESTAMP_FMT = "%Y-%m-%d %H:%M:%S"

_SESSION = re.compile(r"\bsession=(\S+)")
_PROVIDER = re.compile(r"\bprovider=(\S+)")
_REASON = re.compile(r"\breason=(\S+)")
_PID = re.compile(r"\bpid=(\d+)")
_KV = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")

#: Analyzer summary keys carried into the dataset (figures not re-derived
#: from the log line scan here).
_ANALYZER_KEYS = (
    "local_requests",
    "remote_requests",
    "prefill_budget_refusals",
    "local_admission_admit",
    "local_admission_reject",
    "local_admission_reject_enforced",
    "local_idle_admit",
    "local_evictions",
    "local_evictions_after_acceptance",
    "local_evictions_after_acceptance_by_reason",
    "residency_decisions",
    "residency_measured_decisions",
    "residency_resident_admits",
    "fallback_events",
    "prefill_deadline_events",
)


def parse_window_stamp(text: str) -> dt.datetime:
    return dt.datetime.strptime(text, TIMESTAMP_FMT)


def _is_synthetic(session: str | None) -> bool:
    return bool(session) and session.startswith(SYNTHETIC_SESSION_PREFIXES)


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolated percentile of *values* (0–100), ``None`` if empty."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def _sessions_and_transitions(
    turns: dict[str, list[tuple[dt.datetime, str]]],
) -> dict:
    active = [sid for sid, seq in turns.items() if seq]
    with_transitions = 0
    transitions = 0
    local_to_remote = 0
    remote_to_local = 0
    total_turns = 0
    for sid in active:
        seq = [side for _, side in sorted(turns[sid], key=lambda item: item[0])]
        total_turns += len(seq)
        session_transitions = 0
        for before, after in zip(seq, seq[1:]):
            if before == after:
                continue
            session_transitions += 1
            if before == "local":
                local_to_remote += 1
            else:
                remote_to_local += 1
        transitions += session_transitions
        if session_transitions:
            with_transitions += 1
    return {
        "active_sessions": len(active),
        "sessions_with_transitions": with_transitions,
        "share_sessions_with_transitions": (
            _round(with_transitions / len(active)) if active else None
        ),
        "transitions_total": transitions,
        "local_to_remote": local_to_remote,
        "remote_to_local": remote_to_local,
        "transitions_per_active_session": (
            _round(transitions / len(active)) if active else None
        ),
        "transitions_per_100_turns": (
            _round(100.0 * transitions / total_turns) if total_turns else None
        ),
        "completed_turns_in_sessions": total_turns,
    }


def _restarts_in_window(
    log_dir: Path, start: dt.datetime, end: dt.datetime
) -> list[dict]:
    """Proxy restart markers (``Logging initialised … pid=``) inside the window."""
    markers: list[dict] = []
    for path in discover_proxy_log_files(log_dir):
        try:
            fh = open_proxy_log_text(path)
        except OSError:
            continue
        with fh:
            for line in fh:
                if "Logging initialised" not in line:
                    continue
                ts = parse_line_timestamp(line)
                if ts is None or ts < start or ts >= end:
                    continue
                pid = _PID.search(line)
                markers.append(
                    {
                        "at": ts.strftime(TIMESTAMP_FMT),
                        "pid": int(pid.group(1)) if pid else None,
                        "file": path.name,
                    }
                )
    return markers


def _coverage_block(log_dir: Path, start: dt.datetime, end: dt.datetime) -> dict:
    coverage = measure_log_coverage(log_dir, start, end)
    return {
        "complete": coverage.covered,
        "gaps": [
            {
                "before": gap.before.name,
                "before_last": gap.before_last.strftime(TIMESTAMP_FMT),
                "after": gap.after.name,
                "after_first": gap.after_first.strftime(TIMESTAMP_FMT),
                "gap_seconds": round(gap.gap_seconds, 3),
            }
            for gap in coverage.gaps
        ],
        "window_start_gap_seconds": _round(coverage.window_start_gap_seconds),
        "window_end_gap_seconds": _round(coverage.window_end_gap_seconds),
        "segments": [
            {
                "file": span.path.name,
                "first": span.first.strftime(TIMESTAMP_FMT),
                "last": span.last.strftime(TIMESTAMP_FMT),
                "lines": span.line_count,
            }
            for span in coverage.spans
        ],
        "lines_covered": sum(span.line_count for span in coverage.spans),
    }


def _merge_analyzer(path: Path | None) -> dict | None:
    if path is None:
        return None
    raw = json.loads(Path(path).read_text())
    merged: dict = {
        "window_start": raw.get("window_start"),
        "window_end": raw.get("window_end"),
        "session_scope": "all_sessions",
    }
    for key in _ANALYZER_KEYS:
        if key in raw:
            merged[key] = raw[key]
    busy = raw.get("local_busy")
    if isinstance(busy, dict):
        merged["local_busy"] = {
            k: v for k, v in busy.items() if k != "hourly_busy"
        }
    wasted = raw.get("wasted_compute")
    if isinstance(wasted, dict):
        merged["restarts"] = {
            k: wasted.get(k)
            for k in (
                "proxy_restarts_in_window",
                "backend_restarts_in_window",
                "restart_free",
            )
        }
    return merged


def collect_window(
    log_dir: Path,
    start: dt.datetime,
    end: dt.datetime,
    *,
    exclude_synthetic: bool = True,
    analyzer_json: Path | None = None,
) -> dict:
    """Derive the measurement block for one window ``[start, end)``."""
    hours = (end - start).total_seconds() / 3600.0

    # scope index 0 = all sessions, 1 = synthetic excluded
    turn_counts = {0: collections.Counter(), 1: collections.Counter()}
    side_counts = {0: collections.Counter(), 1: collections.Counter()}
    turns_by_session: dict[int, dict[str, list[tuple[dt.datetime, str]]]] = {
        0: collections.defaultdict(list),
        1: collections.defaultdict(list),
    }
    fallbacks = {0: collections.Counter(), 1: collections.Counter()}
    admits = {0: 0, 1: 0}
    reject_reasons = {0: collections.Counter(), 1: collections.Counter()}
    cold_priced = {0: 0, 1: 0}
    cache_state = {0: collections.Counter(), 1: collections.Counter()}
    queue_waits: dict[int, list[float]] = {0: [], 1: []}
    evictions = {0: collections.Counter(), 1: collections.Counter()}
    counters = {0: collections.Counter(), 1: collections.Counter()}

    synthetic_sessions: set[str] = set()
    synthetic_lines = 0
    synthetic_metric_lines = collections.Counter()
    all_lines = 0
    all_sessions: set[str] = set()

    for path in discover_proxy_log_files(log_dir):
        try:
            fh = open_proxy_log_text(path)
        except OSError:
            continue
        with fh:
            for line in fh:
                ts = parse_line_timestamp(line)
                if ts is None or ts < start or ts >= end:
                    continue
                all_lines += 1
                session_match = _SESSION.search(line)
                session = session_match.group(1) if session_match else None
                if session:
                    all_sessions.add(session)
                synthetic = _is_synthetic(session)
                if synthetic:
                    synthetic_lines += 1
                    synthetic_sessions.add(session)
                # (all, measured): every metric is counted twice so the
                # unfiltered totals stay available for the exclusion delta.
                scopes = (0,) if synthetic else (0, 1)

                if "Stream finished" in line:
                    kind = "stream_finished"
                    provider = _PROVIDER.search(line)
                    side = (
                        "local"
                        if provider and provider.group(1) == "local"
                        else "remote"
                    )
                    if "reason=error" in line:
                        for scope in scopes:
                            turn_counts[scope]["error_streams"] += 1
                    else:
                        for scope in scopes:
                            turn_counts[scope][side] += 1
                            side_counts[scope][side] += 1
                            if session:
                                turns_by_session[scope][session].append((ts, side))
                elif "Fallback triggered" in line and "from=local-qwen" in line:
                    kind = "fallback"
                    reason = _REASON.search(line)
                    name = reason.group(1) if reason else "unknown"
                    for scope in scopes:
                        fallbacks[scope][name] += 1
                elif "local_admission_guard" in line:
                    reason = _REASON.search(line)
                    name = reason.group(1) if reason else "unknown"
                    kv = dict(_KV.findall(line))
                    if "decision=admit" in line:
                        kind = "admission_admit"
                        for scope in scopes:
                            admits[scope] += 1
                    elif "decision=reject" in line:
                        kind = "admission_reject"
                        for scope in scopes:
                            reject_reasons[scope][name] += 1
                            if (
                                name == "prefill_budget_exceeded"
                                and kv.get("capacity_basis") == "cold"
                            ):
                                cold_priced[scope] += 1
                    else:
                        kind = None
                elif "queue_wait_ms=" in line and "dispatch_first_byte_ms=" in line:
                    kind = "dispatch"
                    kv = dict(_KV.findall(line))
                    state = kv.get("cache_state", "unknown")
                    try:
                        wait_ms = float(kv["queue_wait_ms"])
                    except (KeyError, ValueError):
                        wait_ms = None
                    for scope in scopes:
                        cache_state[scope][state] += 1
                        if wait_ms is not None:
                            queue_waits[scope].append(wait_ms)
                elif "local_eviction_after_acceptance" in line:
                    kind = "eviction_after_acceptance"
                    reason = _REASON.search(line)
                    name = reason.group(1) if reason else "unknown"
                    for scope in scopes:
                        evictions[scope][name] += 1
                elif "local_dispatch_denied" in line:
                    kind = "dispatch_denied"
                    for scope in scopes:
                        counters[scope]["local_dispatch_denied"] += 1
                elif "local_dispatch_yield" in line:
                    kind = "dispatch_yield"
                    for scope in scopes:
                        counters[scope]["local_dispatch_yield_lines"] += 1
                elif "abandoned_slot_drain" in line:
                    kind = "abandoned_slot_drain"
                    for scope in scopes:
                        counters[scope]["abandoned_slot_drain"] += 1
                elif "measured_cache_abort" in line:
                    kind = "measured_cache_abort"
                    for scope in scopes:
                        counters[scope]["measured_cache_abort"] += 1
                else:
                    kind = None
                if synthetic and kind:
                    synthetic_metric_lines[kind] += 1

    scope = 1 if exclude_synthetic else 0

    local_turns = turn_counts[scope]["local"]
    remote_turns = turn_counts[scope]["remote"]
    total_turns = local_turns + remote_turns
    fallback_total = sum(fallbacks[scope].values())
    reject_total = sum(reject_reasons[scope].values())

    waits = queue_waits[scope]
    per_hour = lambda count: round(count / hours, 3) if hours else None  # noqa: E731

    restore_block = restores.collect(
        log_dir,
        start,
        end - dt.timedelta(seconds=1),
        synthetic_prefixes=SYNTHETIC_SESSION_PREFIXES if exclude_synthetic else (),
    )

    restart_markers = _restarts_in_window(log_dir, start, end)

    result = {
        "window": {
            "start": start.strftime(TIMESTAMP_FMT),
            "end": end.strftime(TIMESTAMP_FMT),
            "hours": round(hours, 3),
        },
        "coverage": _coverage_block(log_dir, start, end),
        "restarts": {
            "proxy_restart_markers": restart_markers,
            "proxy_restart_free": len(restart_markers) == 0,
        },
        "synthetic": {
            "prefixes": list(SYNTHETIC_SESSION_PREFIXES),
            "excluded": exclude_synthetic,
            "sessions": len(synthetic_sessions),
            "lines": synthetic_lines,
            "share_of_lines": _round(synthetic_lines / all_lines, 4) if all_lines else None,
            "metric_lines_by_kind": dict(synthetic_metric_lines),
        },
        "turns": {
            "local": local_turns,
            "remote": remote_turns,
            "total": total_turns,
            "local_share": _round(local_turns / total_turns, 4) if total_turns else None,
            "local_per_hour": per_hour(local_turns),
            "remote_per_hour": per_hour(remote_turns),
            "error_streams": turn_counts[scope]["error_streams"],
        },
        "sessions": _sessions_and_transitions(turns_by_session[scope]),
        "fallbacks": {
            "total": fallback_total,
            "per_hour": per_hour(fallback_total),
            "by_reason": {
                reason: {"count": count, "per_hour": per_hour(count)}
                for reason, count in sorted(
                    fallbacks[scope].items(), key=lambda item: (-item[1], item[0])
                )
            },
        },
        "admission": {
            "admits": admits[scope],
            "rejects": reject_total,
            "rejects_per_hour": per_hour(reject_total),
            "reject_reasons": {
                reason: count
                for reason, count in sorted(
                    reject_reasons[scope].items(), key=lambda item: (-item[1], item[0])
                )
            },
            "cold_priced_prefill_budget_rejects": cold_priced[scope],
            "cold_priced_prefill_budget_per_hour": per_hour(cold_priced[scope]),
            "cold_share_of_rejects": (
                _round(cold_priced[scope] / reject_total, 4) if reject_total else None
            ),
        },
        "restores": restore_block,
        "queue_wait_ms": {
            "n": len(waits),
            "p50": _round(percentile(waits, 50)),
            "p90": _round(percentile(waits, 90)),
            "p99": _round(percentile(waits, 99)),
            "max": _round(max(waits)) if waits else None,
            "over_100ms": sum(1 for value in waits if value > 100.0),
            "over_1s": sum(1 for value in waits if value > 1000.0),
            "over_10s": sum(1 for value in waits if value > 10000.0),
        },
        "dispatch": {
            "total": sum(cache_state[scope].values()),
            "cache_state": {
                state: cache_state[scope].get(state, 0)
                for state in ("warm", "restored", "cold", "unknown")
            },
            "cache_state_share": {
                state: (
                    _round(
                        cache_state[scope].get(state, 0)
                        / sum(cache_state[scope].values()),
                        4,
                    )
                    if sum(cache_state[scope].values())
                    else None
                )
                for state in ("warm", "restored", "cold", "unknown")
            },
        },
        "evictions": {
            "after_acceptance_total": sum(evictions[scope].values()),
            "after_acceptance_per_hour": per_hour(sum(evictions[scope].values())),
            "after_acceptance_by_reason": dict(evictions[scope]),
            "measured_cache_abort": counters[scope].get("measured_cache_abort", 0),
        },
        "counters": {
            "local_dispatch_denied": counters[scope].get("local_dispatch_denied", 0),
            "local_dispatch_yield_lines": counters[scope].get(
                "local_dispatch_yield_lines", 0
            ),
            "abandoned_slot_drain": counters[scope].get("abandoned_slot_drain", 0),
            "measured_cache_abort": counters[scope].get("measured_cache_abort", 0),
        },
        # All-session totals (synthetic included) for the exclusion delta and
        # for comparability with the analyzer's all-session summary.
        "unfiltered": {
            "turns_local": turn_counts[0]["local"],
            "turns_remote": turn_counts[0]["remote"],
            "error_streams": turn_counts[0]["error_streams"],
            "fallbacks": sum(fallbacks[0].values()),
            "admission_rejects": sum(reject_reasons[0].values()),
            "cold_priced_prefill_budget_rejects": cold_priced[0],
            "dispatches": sum(cache_state[0].values()),
            "evictions_after_acceptance": sum(evictions[0].values()),
            "sessions": len(all_sessions),
        },
        "analyzer_all_sessions": _merge_analyzer(analyzer_json),
    }
    return result


def _change_pct(before: float | None, after: float | None) -> float | None:
    if before is None or after is None or before == 0:
        return None
    return round(100.0 * (after - before) / before, 1)


def _rate_delta(before: float | None, after: float | None) -> float | None:
    """Absolute difference of two rates (both already in the same unit)."""
    if before is None or after is None:
        return None
    return round(after - before, 3)


def _pp(before: float | None, after: float | None) -> float | None:
    """Percentage-point difference of two 0–1 shares."""
    if before is None or after is None:
        return None
    return round(100.0 * (after - before), 2)


def compare(before: dict, after: dict) -> dict:
    """Before → after comparison block (rates/shares; raw counts differ in span)."""
    reasons = sorted(
        set(before["fallbacks"]["by_reason"]) | set(after["fallbacks"]["by_reason"])
    )
    by_reason = {}
    for reason in reasons:
        b = before["fallbacks"]["by_reason"].get(reason, {}).get("per_hour", 0.0)
        a = after["fallbacks"]["by_reason"].get(reason, {}).get("per_hour", 0.0)
        by_reason[reason] = {
            "before_per_hour": b,
            "after_per_hour": a,
            "change_pct": _change_pct(b, a),
            "before_count": before["fallbacks"]["by_reason"].get(reason, {}).get(
                "count", 0
            ),
            "after_count": after["fallbacks"]["by_reason"].get(reason, {}).get(
                "count", 0
            ),
        }
    return {
        "local_turn_share": {
            "before": before["turns"]["local_share"],
            "after": after["turns"]["local_share"],
            "delta_pp": _pp(
                before["turns"]["local_share"], after["turns"]["local_share"]
            ),
        },
        "local_turns_per_hour": {
            "before": before["turns"]["local_per_hour"],
            "after": after["turns"]["local_per_hour"],
            "change_pct": _change_pct(
                before["turns"]["local_per_hour"], after["turns"]["local_per_hour"]
            ),
        },
        "remote_turns_per_hour": {
            "before": before["turns"]["remote_per_hour"],
            "after": after["turns"]["remote_per_hour"],
            "change_pct": _change_pct(
                before["turns"]["remote_per_hour"], after["turns"]["remote_per_hour"]
            ),
        },
        "fallback_per_hour": {
            "before": before["fallbacks"]["per_hour"],
            "after": after["fallbacks"]["per_hour"],
            "change_pct": _change_pct(
                before["fallbacks"]["per_hour"], after["fallbacks"]["per_hour"]
            ),
        },
        "fallback_by_reason": by_reason,
        "cold_priced_prefill_budget_per_hour": {
            "before": before["admission"]["cold_priced_prefill_budget_per_hour"],
            "after": after["admission"]["cold_priced_prefill_budget_per_hour"],
            "change_pct": _change_pct(
                before["admission"]["cold_priced_prefill_budget_per_hour"],
                after["admission"]["cold_priced_prefill_budget_per_hour"],
            ),
        },
        "cold_share_of_rejects": {
            "before": before["admission"]["cold_share_of_rejects"],
            "after": after["admission"]["cold_share_of_rejects"],
            "delta_pp": _pp(
                before["admission"]["cold_share_of_rejects"],
                after["admission"]["cold_share_of_rejects"],
            ),
        },
        "restore_hit_rate": {
            "before": before["restores"]["hit_rate"],
            "after": after["restores"]["hit_rate"],
        },
        "evictions_after_acceptance_per_hour": {
            "before": before["evictions"]["after_acceptance_per_hour"],
            "after": after["evictions"]["after_acceptance_per_hour"],
            "change_pct": _change_pct(
                before["evictions"]["after_acceptance_per_hour"],
                after["evictions"]["after_acceptance_per_hour"],
            ),
        },
        "transitions_per_100_turns": {
            "before": before["sessions"]["transitions_per_100_turns"],
            "after": after["sessions"]["transitions_per_100_turns"],
            "delta": _rate_delta(
                before["sessions"]["transitions_per_100_turns"],
                after["sessions"]["transitions_per_100_turns"],
            ),
        },
    }


def render(result: dict) -> str:
    lines: list[str] = ["# Local retention and session-interleaving measurement", ""]
    windows = result["windows"]
    labels = [("before", "Baseline"), ("after", "Post-change")]
    lines += ["| Metric | " + " | ".join(lbl for _, lbl in labels) + " |"]
    lines += ["|---|" + "---:|" * len(labels)]
    for key, label in (
        ("turns", "Completed turns local / remote"),
        ("local_turn_share", "Local turn share"),
        ("fallbacks_per_hour", "Fallbacks / h"),
        ("cold_priced_per_hour", "Cold-priced prefill_budget refusals / h"),
        ("restore_hit_rate", "Restore-hit rate"),
        ("transitions_per_100_turns", "Transitions / 100 turns"),
        ("evictions_per_hour", "Post-acceptance evictions / h"),
        ("queue_p50", "Queue wait p50 / p90 / max (ms)"),
    ):
        cells = []
        for name, _ in labels:
            w = windows[name]
            if key == "turns":
                cells.append(f"{w['turns']['local']} / {w['turns']['remote']}")
            elif key == "local_turn_share":
                share = w["turns"]["local_share"]
                cells.append("n/a" if share is None else f"{share:.1%}")
            elif key == "fallbacks_per_hour":
                cells.append(str(w["fallbacks"]["per_hour"]))
            elif key == "cold_priced_per_hour":
                cells.append(str(w["admission"]["cold_priced_prefill_budget_per_hour"]))
            elif key == "restore_hit_rate":
                hit = w["restores"]["hit_rate"]
                cells.append("n/a" if hit is None else f"{hit:.1%}")
            elif key == "transitions_per_100_turns":
                cells.append(str(w["sessions"]["transitions_per_100_turns"]))
            elif key == "evictions_per_hour":
                cells.append(str(w["evictions"]["after_acceptance_per_hour"]))
            elif key == "queue_p50":
                q = w["queue_wait_ms"]
                cells.append(f"{q['p50']} / {q['p90']} / {q['max']}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    parser.add_argument("--before-start", required=True)
    parser.add_argument("--before-end", required=True)
    parser.add_argument("--after-start", required=True)
    parser.add_argument("--after-end", required=True)
    parser.add_argument("--analyzer-before", type=Path)
    parser.add_argument("--analyzer-after", type=Path)
    parser.add_argument("--include-synthetic", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    exclude_synthetic = not args.include_synthetic
    before = collect_window(
        args.log_dir,
        parse_window_stamp(args.before_start),
        parse_window_stamp(args.before_end),
        exclude_synthetic=exclude_synthetic,
        analyzer_json=args.analyzer_before,
    )
    after = collect_window(
        args.log_dir,
        parse_window_stamp(args.after_start),
        parse_window_stamp(args.after_end),
        exclude_synthetic=exclude_synthetic,
        analyzer_json=args.analyzer_after,
    )
    result = {
        "meta": {
            "work_item": WORK_ITEM,
            "generated_at": dt.datetime.now(dt.UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "log_dir": str(args.log_dir),
            "synthetic_excluded": exclude_synthetic,
            "synthetic_prefixes": list(SYNTHETIC_SESSION_PREFIXES),
            "cli": " ".join(sys.argv),
        },
        "windows": {"before": before, "after": after},
        "comparison": compare(before, after),
    }
    text = json.dumps(result, indent=1, sort_keys=False) + "\n"
    if args.out:
        args.out.write_text(text)
    if args.json:
        sys.stdout.write(text)
    else:
        print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
