#!/usr/bin/env python3
"""Measure the no-remote local admission overrides and last-resort deadline path.

LP-0MXQ2WYXM006ZMSY. Two ladder rungs admit local work when the remote chain
cannot take it, and both were candidates for removal or tightening before the
evidence existed:

* **override** — ``local_admission_guard_local_wait``: the direct prefill-ETA
  guard refuses with ``eta_exceeds_budget_direct``, but the remote chain has no
  capacity, so the request is ADMITTED locally and waits for its own prefill
  instead of being bounced onto a dead chain (LP-0MW0KZR7A003UFQK AC2).
* **last resort** — ``local_last_resort_admit``: the ladder's final rung admits
  against a provably idle GPU and its own ``local_last_resort_deadline_seconds``
  (default 600 s) when the remote chain is measured empty and the GPU has been
  idle beyond ``local_last_resort_idle_seconds`` (default 300 s)
  (LP-0MVWAMY8M001KE4W).

Both rules can only fire when the remote chain is empty at decision time, so
every event this script counts is by construction a no-remote admission; the
no-remote windows are reconstructed by merging those event markers within a
gap bound. The report answers three questions per rule:

1. how often does it admit, and how long does each admission hold a slot
   (admission → first ``lease_released`` for the session, time-ordered join);
2. does the admission serve (``virtual_slot_turn_end``), get evicted
   (``prefill_eta_exceeded`` / ``measured_cache_deficit`` / …), or stay open,
   and did other sessions see prefill-gate waits inside the hold
   (displaced queued work);
3. compared with the normal prefill deadline path (guard rejections, local
   dispatch count, lease-release reason distribution), does the rule create a
   meaningful slot hold or refusal harm?

The join is **time ordered** per session for the reason recorded in
``docs/dev/prefill-eta-eviction-attribution.md``: a session-to-session join
without ordering attributes events that happened *before* an admission to it
(the 2026-12-11 false finding). An unattributed admission is reported as
``open``, never guessed.

Usage:
  ./scripts/measure_no_remote_admission_overrides.py                  # all logs
  ./scripts/measure_no_remote_admission_overrides.py --json
  ./scripts/measure_no_remote_admission_overrides.py \
      --log-dir /var/log/llama-proxy \
      --log-dir ~/proxy-usage-reports/idle-gate-hazard-2026-12-14/raw \
      --since '2026-12-12 00:00' --markdown

Exit codes:
  0 - success (including "no rule events in the window")
  2 - no proxy logs found or bad arguments
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from lib.proxy_logs import discover_proxy_log_files, open_proxy_log_text  # noqa: E402

_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+")
_KV_RE = re.compile(r"\b([a-z_0-9]+)=([^\s,]+)")

#: How far past an admission a terminal ``lease_released`` may still be
#: attributed to it. The last-resort deadline is 600 s; a generous 900 s
#: covers the deadline plus the post-prefill decode without reaching into
#: unrelated history.
LOOKBACK_S = 900.0

#: Rule-event markers are merged into one no-remote window when consecutive
#: markers are closer than this. A window is a measurement aid, not a claim
#: that every moment inside it was remote-empty — the rules only prove the
#: chain was empty at their own decision instants.
WINDOW_GAP_S = 3600.0

#: Below this many rule events per rule, the verdict is "keep": a frequency
#: too low for a policy change to be justified by the measurement, whatever
#: the per-event shape.
MIN_EVENTS_FOR_STRONG_VERDICT = 10

#: A rule holding more than this much TOTAL slot time across the window, with
#: a majority of admissions evicted, is a meaningful slot hold and earns a
#: fix recommendation with a named threshold.
MEANINGFUL_SLOT_HOLD_S = 600.0

#: Release reasons that mean the turn was actually served.
SERVED_REASONS = frozenset({"virtual_slot_turn_end"})

#: Release reasons that mean the *prefill* was abandoned before any useful
#: work — the failure mode a meaningful-slot-hold verdict is about.
PREFILL_EVICT_REASONS = frozenset(
    {
        "prefill_eta_exceeded",
        "measured_cache_deficit",
        "prefill_queue_wait_exceeded",
    }
)

OVERRIDE = "override"
LAST_RESORT = "last_resort"


def _ts(line: str) -> dt.datetime | None:
    m = _TS_RE.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _kv(line: str) -> dict[str, str]:
    return dict(_KV_RE.findall(line))


def _float(kv: dict, key: str) -> float | None:
    try:
        return float(kv.get(key, ""))
    except ValueError:
        return None


def _int(kv: dict, key: str) -> int | None:
    try:
        return int(kv.get(key, ""))
    except ValueError:
        return None


def classify(line: str) -> tuple[str, dict] | None:
    """Return ``(kind, kv)`` for a line that carries a measured event.

    ``kind`` is one of ``override_admit``, ``last_resort_admit``,
    ``lease_released``, ``eviction``, ``dispatch``, ``gate_wait``,
    ``guard_reject``; ``None`` for lines the methodology does not read.
    """
    kv = _kv(line)
    if "local_admission_guard_local_wait" in line:
        return "override_admit", kv
    if "local_last_resort_admit" in line:
        return "last_resort_admit", kv
    if "local_eviction_after_acceptance" in line:
        return "eviction", kv
    if "lease_released" in line and "audit_lease_released" not in line:
        return "lease_released", kv
    if "local_dispatch_outcome" in line and kv.get("outcome") == "local_accepted":
        return "dispatch", kv
    if "prefill_gate_wait_ms" in line:
        return "gate_wait", kv
    if "local_admission_guard" in line and kv.get("decision") == "reject" and kv.get("reason"):
        return "guard_reject", kv
    return None


def collect_lines(
    lines,
    since: dt.datetime | None = None,
    until: dt.datetime | None = None,
    lookback_s: float = LOOKBACK_S,
    gap_s: float = WINDOW_GAP_S,
) -> dict:
    """Run the whole methodology over an iterable of log lines.

    This is the single entry point the tests exercise; ``collect`` only feeds
    it the discovered log files.
    """
    # First pass: keep only in-window events of the kinds we read, ordered.
    events: list[tuple[dt.datetime, str, dict]] = []
    for line in lines:
        stamp = _ts(line)
        if stamp is None:
            continue
        if since is not None and stamp < since:
            continue
        if until is not None and stamp > until:
            continue
        classified = classify(line)
        if classified is None:
            continue
        kind, kv = classified
        session = kv.get("session")
        if kind in ("override_admit", "last_resort_admit", "lease_released", "eviction", "gate_wait") and not session:
            continue
        events.append((stamp, kind, kv))
    events.sort(key=lambda item: item[0])

    admissions: dict[str, list[tuple[dt.datetime, str, dict]]] = defaultdict(list)
    terminals: dict[str, list[tuple[dt.datetime, str]]] = defaultdict(list)
    evictions: dict[str, list[tuple[dt.datetime, str]]] = defaultdict(list)
    gate_waits: list[tuple[dt.datetime, str, float, str]] = []
    release_reasons: Counter = Counter()
    guard_rejections: Counter = Counter()
    local_dispatches = 0
    window_start: dt.datetime | None = None
    window_end: dt.datetime | None = None

    for stamp, kind, kv in events:
        session = kv.get("session")
        if kind == "override_admit":
            admissions[OVERRIDE].append((stamp, session, kv))
        elif kind == "last_resort_admit":
            admissions[LAST_RESORT].append((stamp, session, kv))
        elif kind == "lease_released":
            terminals[session].append((stamp, kv.get("reason") or "unknown"))
            release_reasons[kv.get("reason") or "unknown"] += 1
        elif kind == "eviction":
            evictions[session].append((stamp, kv.get("reason") or "unknown"))
        elif kind == "gate_wait":
            wait_ms = _float(kv, "prefill_gate_wait_ms")
            gate_waits.append((stamp, session, wait_ms or 0.0, kv.get("saturation") or "none"))
        elif kind == "dispatch":
            local_dispatches += 1
        elif kind == "guard_reject":
            guard_rejections[kv.get("reason") or "unknown"] += 1
        if window_start is None or stamp < window_start:
            window_start = stamp
        if window_end is None or stamp > window_end:
            window_end = stamp

    def terminal_after(stamp: dt.datetime, session: str) -> tuple[dt.datetime, str] | None:
        for t, reason in terminals.get(session, []):
            delta = (t - stamp).total_seconds()
            if 0 <= delta <= lookback_s:
                return t, reason
        return None

    def eviction_reason_near(stamp: dt.datetime, session: str) -> str | None:
        best: str | None = None
        for t, reason in evictions.get(session, []):
            delta = (t - stamp).total_seconds()
            if 0 <= delta <= lookback_s:
                best = reason  # time-ordered: nearest wins
        return best

    per_rule: dict[str, dict] = {}
    markers: list[dt.datetime] = []
    for rule in (OVERRIDE, LAST_RESORT):
        rows = []
        for stamp, session, kv in admissions.get(rule, []):
            markers.append(stamp)
            term = terminal_after(stamp, session)
            outcome = "open"
            release_reason = None
            hold_s = None
            if term is not None:
                t, reason = term
                release_reason = reason
                hold_s = round((t - stamp).total_seconds(), 1)
                if reason in SERVED_REASONS:
                    outcome = "served"
                elif reason in PREFILL_EVICT_REASONS:
                    outcome = "evicted"
                else:
                    outcome = "released"
            # Displacement: prefill-gate waits of OTHER sessions inside the
            # hold. A wait that is zero and unsaturated is not evidence.
            hold_end = term[0] if term else stamp + dt.timedelta(seconds=lookback_s)
            displaced = sum(
                1
                for t, other, wait_ms, saturation in gate_waits
                if other != session and stamp <= t <= hold_end and (wait_ms > 0 or saturation != "none")
            )
            row = {
                "ts": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                "session": session,
                "outcome": outcome,
                "release_reason": release_reason,
                "hold_s": hold_s,
                "eviction_reason": eviction_reason_near(stamp, session),
                "displaced_gate_waits": displaced,
            }
            if rule == LAST_RESORT:
                row["estimated_tokens"] = _int(kv, "estimated_tokens")
                row["new_tokens"] = _int(kv, "new_tokens")
                row["idle_seconds"] = _float(kv, "idle_seconds")
                row["deadline_s"] = _float(kv, "deadline_s")
            else:
                row["preference"] = kv.get("preference")
                row["reason"] = kv.get("reason")
            rows.append(row)

        holds = [r["hold_s"] for r in rows if r["hold_s"] is not None]
        evicted = sum(1 for r in rows if r["outcome"] == "evicted")
        per_rule[rule] = {
            "admissions": len(rows),
            "sessions": len({r["session"] for r in rows}),
            "served": sum(1 for r in rows if r["outcome"] == "served"),
            "evicted": evicted,
            "released_other": sum(1 for r in rows if r["outcome"] == "released"),
            "open": sum(1 for r in rows if r["outcome"] == "open"),
            # The prefill deadline is what a tightened deadline would move:
            # count how many admissions were actually released by it.
            "deadline_bound": sum(1 for r in rows if r["release_reason"] == "prefill_eta_exceeded"),
            "evicted_share": (evicted / len(rows)) if rows else None,
            "evicted_slot_hold_s": round(
                sum(r["hold_s"] for r in rows if r["outcome"] == "evicted" and r["hold_s"] is not None),
                1,
            ),
            "slot_hold_total_s": round(sum(holds), 1) if holds else None,
            "slot_hold_p50_s": _median(holds) if holds else None,
            "displaced_gate_waits": sum(r["displaced_gate_waits"] for r in rows),
            "events": rows,
        }

    window_span_s = (
        (window_end - window_start).total_seconds() if window_start is not None and window_end is not None else 0.0
    )
    for rule_stats in per_rule.values():
        holds = rule_stats.get("slot_hold_total_s") or 0.0
        rule_stats["slot_hold_wall_share"] = round(holds / window_span_s, 6) if window_span_s > 0 else None

    markers.sort()
    windows = [
        {
            "start": w["start"].strftime("%Y-%m-%d %H:%M:%S"),
            "end": w["end"].strftime("%Y-%m-%d %H:%M:%S"),
            "duration_s": w["duration_s"],
            "markers": w["markers"],
        }
        for w in build_no_remote_windows(markers, gap_s)
    ]

    return {
        "window_start": window_start.strftime("%Y-%m-%d %H:%M:%S") if window_start else None,
        "window_end": window_end.strftime("%Y-%m-%d %H:%M:%S") if window_end else None,
        "per_rule": per_rule,
        "no_remote_windows": windows,
        "baseline": {
            "local_dispatches": local_dispatches,
            "guard_rejections": dict(guard_rejections),
            "release_reasons": dict(release_reasons),
        },
        "params": {
            "lookback_s": lookback_s,
            "gap_s": gap_s,
            "min_events_for_strong_verdict": MIN_EVENTS_FOR_STRONG_VERDICT,
            "meaningful_slot_hold_s": MEANINGFUL_SLOT_HOLD_S,
        },
    }


def build_no_remote_windows(markers: list[dt.datetime], gap_s: float = WINDOW_GAP_S) -> list[dict]:
    """Merge rule-event markers into maximal windows within *gap_s*.

    Each window is ``{"start", "end", "duration_s", "markers"}`` with datetime
    bounds; the report renders the bounds to strings.
    """
    spans: list[tuple[dt.datetime, dt.datetime, int]] = []
    for marker in sorted(markers):
        if spans and (marker - spans[-1][1]).total_seconds() <= gap_s:
            start, _, count = spans[-1]
            spans[-1] = (start, marker, count + 1)
        else:
            spans.append((marker, marker, 1))
    return [
        {
            "start": start,
            "end": end,
            "duration_s": round((end - start).total_seconds(), 1),
            "markers": count,
        }
        for start, end, count in spans
    ]


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[len(ordered) // 2], 1)


def verdict(result: dict) -> str:
    """Per-rule fix/keep verdict from the measured evidence (AC3)."""
    per = result.get("per_rule") or {}
    parts: list[str] = []
    any_fix = False
    for rule in (OVERRIDE, LAST_RESORT):
        stats = per.get(rule) or {}
        n = stats.get("admissions", 0)
        label = (
            "eta_exceeds_budget_direct override (local_admission_guard_local_wait)"
            if rule == OVERRIDE
            else "last-resort rung (local_last_resort_admit)"
        )
        if n == 0:
            parts.append(f"- **{label}**: KEEP — inert in this window; no evidence.")
            continue
        holds = stats.get("slot_hold_total_s") or 0.0
        share = stats.get("evicted_share")
        share_txt = f"{share:.0%}" if share is not None else "n/a"
        wall = stats.get("slot_hold_wall_share")
        wall_txt = f"{wall * 100:.2f}% of wall-clock" if wall is not None else "n/a"
        bound = stats.get("deadline_bound", 0)
        evict_hold = stats.get("evicted_slot_hold_s") or 0.0
        evidence = (
            f"{n} admission(s) over {stats.get('sessions', 0)} session(s); "
            f"served {stats.get('served', 0)}, prefill-evicted "
            f"{stats.get('evicted', 0)} (evicted slot hold {evict_hold:.1f} s), "
            f"released other {stats.get('released_other', 0)}, open "
            f"{stats.get('open', 0)}; total slot hold {holds:.1f} s "
            f"({wall_txt}, p50 {stats.get('slot_hold_p50_s')} s); "
            f"prefill-deadline-bound releases: {bound}."
        )
        if n < MIN_EVENTS_FOR_STRONG_VERDICT and not (
            share is not None and share > 0.5 and holds > MEANINGFUL_SLOT_HOLD_S
        ):
            parts.append(f"- **{label}**: KEEP — too infrequent to justify a policy change. Evidence: {evidence}")
            continue
        if share is not None and share > 0.5 and holds > MEANINGFUL_SLOT_HOLD_S:
            any_fix = True
            threshold = (
                "remove the override when the remote chain is empty"
                if rule == OVERRIDE
                else "reduce local_last_resort_deadline_seconds below 600 s"
            )
            parts.append(
                f"- **{label}**: FIX — evicted share {share_txt} and total slot "
                f"hold {holds:.1f} s (> {MEANINGFUL_SLOT_HOLD_S:.0f} s bound). "
                f"Recommended bounded change: {threshold}. Evidence: {evidence}"
            )
            continue
        parts.append(
            f"- **{label}**: KEEP — the slot hold is not meaningful (bound: "
            f"≥{MIN_EVENTS_FOR_STRONG_VERDICT} events AND "
            f">{MEANINGFUL_SLOT_HOLD_S:.0f} s with majority eviction). "
            f"Evidence: {evidence}"
        )
    header = (
        "FIX recommended for at least one rule."
        if any_fix
        else "No rule shows a meaningful slot hold or refusal harm: KEEP both, with the evidence above."
    )
    return header + "\n" + "\n".join(parts)


def render_markdown(result: dict) -> str:
    lines = [
        "# No-remote admission override measurement",
        "",
        f"**Window:** {result.get('window_start')} → {result.get('window_end')} "
        "(log timestamps as written by the proxy).",
        "",
        "## No-remote windows",
        "",
        "Rule-event markers merged within "
        f"{result['params']['gap_s']:.0f} s. Both rules can only fire when the "
        "remote chain is empty at decision time, so every marker is a no-remote "
        "instant; the windows are a measurement aid, not a continuous "
        "remote-empty claim.",
        "",
    ]
    if result["no_remote_windows"]:
        lines.append("| Start | End | Duration (s) | Markers |")
        lines.append("|---|---|---|---|")
        for w in result["no_remote_windows"]:
            lines.append(f"| {w['start']} | {w['end']} | {w['duration_s']} | {w['markers']} |")
    else:
        lines.append("_No rule events in the window._")
    lines += ["", "## Per-rule outcomes", ""]
    for rule in (OVERRIDE, LAST_RESORT):
        stats = result["per_rule"].get(rule) or {}
        lines += [
            f"### {rule}",
            "",
            f"- admissions: **{stats.get('admissions', 0)}** ({stats.get('sessions', 0)} sessions)",
            f"- served: {stats.get('served', 0)} · prefill-evicted: "
            f"{stats.get('evicted', 0)} · released other: "
            f"{stats.get('released_other', 0)} · open: {stats.get('open', 0)}",
            f"- evicted share: {stats.get('evicted_share')}",
            f"- slot hold: total {stats.get('slot_hold_total_s')} s · "
            f"p50 {stats.get('slot_hold_p50_s')} s · "
            f"wall-clock share {stats.get('slot_hold_wall_share')}",
            f"- prefill-deadline-bound releases: {stats.get('deadline_bound', 0)}",
            f"- displaced gate waits (other sessions, inside hold): {stats.get('displaced_gate_waits', 0)}",
            "",
        ]
        if stats.get("events"):
            lines.append("| ts | session | outcome | release_reason | hold_s | displaced |")
            lines.append("|---|---|---|---|---|---|")
            for ev in stats["events"]:
                lines.append(
                    f"| {ev['ts']} | {ev['session']} | {ev['outcome']} | "
                    f"{ev['release_reason']} | {ev['hold_s']} | "
                    f"{ev['displaced_gate_waits']} |"
                )
            lines.append("")
    base = result["baseline"]
    lines += [
        "## Baseline",
        "",
        f"- local dispatches (``local_accepted``): {base['local_dispatches']}",
        f"- guard rejections: {base['guard_rejections']}",
        f"- lease-release reasons: {base['release_reasons']}",
        "",
        "## Verdict",
        "",
        verdict(result),
        "",
    ]
    return "\n".join(lines)


def collect(log_dirs: list[Path], since, until, lookback_s, gap_s) -> dict:
    lines = []
    seen_files = 0
    for log_dir in log_dirs:
        for path in discover_proxy_log_files(Path(log_dir)):
            seen_files += 1
            try:
                with open_proxy_log_text(path) as fh:
                    lines.extend(fh)
            except OSError:
                continue
    if not seen_files:
        raise SystemExit("no proxy log files found in: " + ", ".join(map(str, log_dirs)))
    return collect_lines(lines, since=since, until=until, lookback_s=lookback_s, gap_s=gap_s)


def _parse_when(text: str | None) -> dt.datetime | None:
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise SystemExit(f"cannot parse datetime: {text!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--log-dir",
        action="append",
        default=None,
        help="directory of proxy logs (repeatable; default /var/log/llama-proxy)",
    )
    parser.add_argument("--since", help="start of the window, e.g. '2026-12-12 00:00'")
    parser.add_argument("--until", help="end of the window")
    parser.add_argument("--lookback-seconds", type=float, default=LOOKBACK_S)
    parser.add_argument("--gap-seconds", type=float, default=WINDOW_GAP_S)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--output", help="write the report here instead of stdout")
    args = parser.parse_args(argv)

    log_dirs = [Path(p) for p in (args.log_dir or ["/var/log/llama-proxy"])]
    result = collect(
        log_dirs,
        since=_parse_when(args.since),
        until=_parse_when(args.until),
        lookback_s=args.lookback_seconds,
        gap_s=args.gap_seconds,
    )
    if args.json:
        text = json.dumps(result, indent=2)
    else:
        text = render_markdown(result)
    if args.output:
        Path(args.output).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
