#!/usr/bin/env python3
"""Before/after report for the ``local-preferred`` rollout (LP-0MXNUGB970046L8P).

The work-session rollout enables ``X-Local-Preference: local-preferred`` for
pi and herdr/opencode clients, and the server-side policy review
(``docs/dev/local-preferred-rollout.md``) tunes the bounded-deferral
escalation. This tool records what that changes, from ``proxy.log`` alone:

* **queue-wait distribution** — the contention-queue waits, how many ended in a
  dispatch vs ``fallback_after_queue``, the dispatch rate and the
  ``queued_duration`` quantiles;
* **remote moves** — every ``local_preference_resolved`` outcome per
  preference, so the remote share of ``local-preferred`` traffic is measured
  next to the ``remote-ok`` default it replaces;
* **escalation promotions** — how many ``local_deferral_escalated`` promotions
  happened and how many were *sticky repeats* (a promotion with no refusal and
  no local serve in between — the pre-review defect where one spent budget
  locked the session remote for the counter's TTL).

Two comparison modes:

``--after-since/--after-until``
    Compare a post-rollout window against the baseline window
    (``--since/--until``) metric by metric — the before/after record AC5 asks
    for once work clients send the header.

``--compare-preferences``
    Compare the two preference cohorts *inside one window*: ``remote-ok`` (what
    work sessions send before the rollout) against ``local-preferred`` (the
    pinned cohort). This is the measured answer to "what does enabling the
    header do to queue waits and remote moves" on the same traffic mix.

Pure log analysis: it never changes proxy behaviour and never needs the proxy
running. Log discovery, rotation and gzip handling are delegated to
:mod:`scripts.lib.proxy_logs`.

Usage::

    scripts/local_preferred_rollout_report.py \
        --since "2026-12-14 20:00:00" --until "2026-12-14 22:00:00" \
        --compare-preferences

    scripts/local_preferred_rollout_report.py \
        --since "2026-12-14 20:00:00" --until "2026-12-14 22:00:00" \
        --after-since "2026-12-15 12:00:00" --after-until "2026-12-15 14:00:00"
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

_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_PREF_RESOLVED_RE = re.compile(
    r"local_preference_resolved preference=(\S+) outcome=(\S+) reason=(\S+)"
    r"(?:.*?\bsession=(\S+))?"
)
_REQUEST_SESSION_RE = re.compile(r"\bsession=(\S+)")
_DURATION_RE = re.compile(r"queued_duration=([0-9.]+)s")

ESCALATION_TOKEN = "deferral_refusals_exhausted"
LOCAL_PREFERRED = "local-preferred"
REMOTE_OK = "remote-ok"
REMOTE_OUTCOMES = ("remote", "promoted", "exhausted")


def _ts(line: str) -> dt.datetime | None:
    m = _TS_RE.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return round(ordered[index], 2)


def _distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None,
                "p75": None, "p90": None, "max": None}
    return {
        "count": len(values),
        "min": round(min(values), 2),
        "p25": _quantile(values, 0.25),
        "median": _quantile(values, 0.5),
        "p75": _quantile(values, 0.75),
        "p90": _quantile(values, 0.90),
        "max": round(max(values), 2),
    }


def collect(log_dir: Path, since: dt.datetime, until: dt.datetime) -> dict:
    """Collect the rollout metrics for one window."""
    outcomes: dict[str, Counter] = defaultdict(Counter)
    remote_reasons: dict[str, Counter] = defaultdict(Counter)
    sessions: dict[str, set] = defaultdict(set)
    escalation_sessions: set[str] = set()

    queue_waits = 0
    queue_dispatch = 0
    queue_fallback = 0
    dispatch_durations: list[float] = []
    fallback_durations: list[float] = []

    escalation_promotions = 0
    first_escalations = 0
    sticky_repeats = 0

    #: Per-session state for the sticky-repeat classification: True once an
    #: escalation promotion happened and no refusal/local serve has intervened.
    since_refusal_or_local: dict[str, bool] = defaultdict(bool)

    for path in discover_proxy_log_files(log_dir):
        try:
            fh = open_proxy_log_text(path)
        except OSError:
            continue
        with fh:
            for line in fh:
                stamp = _ts(line)
                if stamp is None or stamp < since or stamp > until:
                    continue
                if "local_preference_resolved" in line:
                    m = _PREF_RESOLVED_RE.search(line)
                    if not m:
                        continue
                    preference, outcome, reason = m.group(1), m.group(2), m.group(3)
                    session = m.group(4) or "unknown"
                    outcomes[preference][outcome] += 1
                    sessions[preference].add(session)
                    if outcome in REMOTE_OUTCOMES:
                        remote_reasons[preference][reason] += 1
                    if preference == LOCAL_PREFERRED:
                        escalated = (
                            outcome == "promoted" and reason == ESCALATION_TOKEN
                        )
                        if escalated:
                            escalation_promotions += 1
                            if since_refusal_or_local.get(session):
                                sticky_repeats += 1
                            else:
                                first_escalations += 1
                            since_refusal_or_local[session] = True
                        elif outcome == "local" or outcome == "deferred":
                            since_refusal_or_local[session] = False
                elif "local_only_refused" in line:
                    session_match = _REQUEST_SESSION_RE.search(line)
                    session = session_match.group(1) if session_match else "unknown"
                    since_refusal_or_local[session] = False
                elif "local_deferral_escalated" in line:
                    session_match = _REQUEST_SESSION_RE.search(line)
                    if session_match:
                        escalation_sessions.add(session_match.group(1))
                elif "contention_queue_wait" in line:
                    queue_waits += 1
                elif "contention_queue_dispatch" in line:
                    queue_dispatch += 1
                    d = _DURATION_RE.search(line)
                    if d:
                        dispatch_durations.append(float(d.group(1)))
                elif "contention_queue_fallback_after_queue" in line:
                    queue_fallback += 1
                    d = _DURATION_RE.search(line)
                    if d:
                        fallback_durations.append(float(d.group(1)))

    preferences = {}
    for preference in sorted(set(outcomes) | {LOCAL_PREFERRED, REMOTE_OK}):
        outcome_counts = dict(outcomes.get(preference, Counter()))
        total = sum(outcome_counts.values())
        remote_moves = sum(
            outcome_counts.get(outcome, 0) for outcome in REMOTE_OUTCOMES
        )
        preferences[preference] = {
            "requests": total,
            "sessions": len(sessions.get(preference, set())),
            "outcomes": outcome_counts,
            "local_served": outcome_counts.get("local", 0),
            "remote_moves": remote_moves,
            "remote_share": round(remote_moves / total, 4) if total else None,
            "remote_move_reasons": dict(
                remote_reasons.get(preference, Counter()).most_common()
            ),
        }

    waits_resolved = queue_dispatch + queue_fallback
    return {
        "window": {
            "since": since.strftime("%Y-%m-%d %H:%M:%S"),
            "until": until.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "preferences": preferences,
        "queue": {
            "waits": queue_waits,
            "dispatch": queue_dispatch,
            "fallback": queue_fallback,
            "dispatch_rate": (
                round(queue_dispatch / waits_resolved, 4) if waits_resolved else None
            ),
            "dispatch_durations": _distribution(dispatch_durations),
            "fallback_durations": _distribution(fallback_durations),
        },
        "escalations": {
            "promotions": escalation_promotions,
            "sessions": len(escalation_sessions),
            "first_escalations": first_escalations,
            "sticky_repeats": sticky_repeats,
        },
    }


def _metric_rows(report: dict) -> list[tuple[str, object]]:
    """The headline metrics of one window, as ``(label, value)`` rows."""
    preferred = report["preferences"].get(LOCAL_PREFERRED, {})
    default = report["preferences"].get(REMOTE_OK, {})
    queue = report["queue"]
    escalations = report["escalations"]
    return [
        ("local-preferred requests", preferred.get("requests", 0)),
        ("local-preferred served locally", preferred.get("local_served", 0)),
        ("local-preferred remote moves", preferred.get("remote_moves", 0)),
        ("local-preferred remote share", preferred.get("remote_share")),
        ("remote-ok requests", default.get("requests", 0)),
        ("remote-ok remote moves", default.get("remote_moves", 0)),
        ("remote-ok remote share", default.get("remote_share")),
        ("queue waits", queue["waits"]),
        ("queue dispatches", queue["dispatch"]),
        ("queue fallbacks", queue["fallback"]),
        ("queue dispatch rate", queue["dispatch_rate"]),
        ("queue wait median (s)", queue["fallback_durations"]["median"]),
        ("escalation promotions", escalations["promotions"]),
        ("escalation sticky repeats", escalations["sticky_repeats"]),
    ]


def compare(before: dict, after: dict) -> list[dict]:
    """Row-wise baseline vs after comparison, with a percent change where valid."""
    before_rows = dict(_metric_rows(before))
    rows = []
    for label, after_value in _metric_rows(after):
        before_value = before_rows.get(label)
        delta = None
        pct = None
        if isinstance(before_value, (int, float)) and isinstance(
            after_value, (int, float)
        ):
            delta = round(after_value - before_value, 4)
            if before_value:
                pct = round(delta / before_value, 4)
        rows.append(
            {
                "metric": label,
                "baseline": before_value,
                "after": after_value,
                "delta": delta,
                "pct_change": pct,
            }
        )
    return rows


def preference_comparison(report: dict) -> list[dict]:
    """The two preference cohorts of one window side by side."""
    preferred = report["preferences"].get(LOCAL_PREFERRED, {})
    default = report["preferences"].get(REMOTE_OK, {})
    return [
        {
            "metric": "requests",
            "remote_ok": default.get("requests", 0),
            "local_preferred": preferred.get("requests", 0),
        },
        {
            "metric": "served locally",
            "remote_ok": default.get("local_served", 0),
            "local_preferred": preferred.get("local_served", 0),
        },
        {
            "metric": "remote moves",
            "remote_ok": default.get("remote_moves", 0),
            "local_preferred": preferred.get("remote_moves", 0),
        },
        {
            "metric": "remote share",
            "remote_ok": default.get("remote_share"),
            "local_preferred": preferred.get("remote_share"),
        },
    ]


def _fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def render_markdown(report: dict) -> str:
    window = report["window"]
    queue = report["queue"]
    escalations = report["escalations"]
    lines = [
        f"## Window {window['since']} → {window['until']}",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for label, value in _metric_rows(report):
        lines.append(f"| {label} | {_fmt(value)} |")
    lines += [
        "",
        "Queue-wait duration distribution (seconds):",
        "",
        "| outcome | n | min | p25 | median | p75 | p90 | max |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kind, key in (
        ("dispatch", "dispatch_durations"),
        ("fallback", "fallback_durations"),
    ):
        dist = queue[key]
        lines.append(
            f"| {kind} | {dist['count']} | {_fmt(dist['min'])} | "
            f"{_fmt(dist['p25'])} | {_fmt(dist['median'])} | "
            f"{_fmt(dist['p75'])} | {_fmt(dist['p90'])} | {_fmt(dist['max'])} |"
        )
    lines += [
        "",
        "### Resolution outcomes by preference",
        "",
        "| preference | outcome | requests |",
        "|---|---|---|",
    ]
    for preference, entry in sorted(report["preferences"].items()):
        if not entry["requests"]:
            continue
        for outcome, count in sorted(entry["outcomes"].items()):
            lines.append(f"| {preference} | {outcome} | {count} |")
        for reason, count in entry["remote_move_reasons"].items():
            lines.append(f"| {preference} | remote move: {reason} | {count} |")
    lines.append("")
    lines.append(
        f"Escalations: {escalations['promotions']} promotions on "
        f"{escalations['sessions']} session(s); "
        f"{escalations['first_escalations']} first, "
        f"{escalations['sticky_repeats']} sticky repeat(s)."
    )
    return "\n".join(lines)


def render_comparison(rows: list[dict], *, baseline: str, after: str) -> str:
    lines = [
        f"### Baseline ({baseline}) vs after ({after})",
        "",
        "| metric | baseline | after | delta | % change |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        pct = (
            f"{row['pct_change'] * 100:+.1f} %"
            if isinstance(row["pct_change"], float)
            else "—"
        )
        lines.append(
            f"| {row['metric']} | {_fmt(row['baseline'])} | "
            f"{_fmt(row['after'])} | {_fmt(row['delta'])} | {pct} |"
        )
    return "\n".join(lines)


def render_preference_comparison(rows: list[dict], window: str) -> str:
    lines = [
        f"### Preference cohorts in the window ({window})",
        "",
        "| metric | remote-ok (before) | local-preferred (after) |",
        "|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['metric']} | {_fmt(row['remote_ok'])} | "
            f"{_fmt(row['local_preferred'])} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Before/after report for the local-preferred rollout",
    )
    parser.add_argument(
        "--log-dir", type=Path, default=Path("/var/log/llama-proxy")
    )
    parser.add_argument("--since", required=True)
    parser.add_argument("--until", required=True)
    parser.add_argument("--after-since")
    parser.add_argument("--after-until")
    parser.add_argument("--compare-preferences", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def _parse_dt(value: str) -> dt.datetime:
    return dt.datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    since, until = _parse_dt(args.since), _parse_dt(args.until)
    report = collect(args.log_dir, since, until)

    output: dict = {"baseline": report}
    if args.compare_preferences:
        output["preference_comparison"] = preference_comparison(report)
    if bool(args.after_since) != bool(args.after_until):
        raise SystemExit("--after-since and --after-until must be given together")
    if args.after_since:
        after = collect(args.log_dir, _parse_dt(args.after_since), _parse_dt(args.after_until))
        output["after"] = after
        output["comparison"] = compare(report, after)

    if args.json:
        print(json.dumps(output, indent=2))
        return 0

    print("# local-preferred rollout report")
    print()
    print("## Baseline")
    print()
    print(render_markdown(report))
    if "preference_comparison" in output:
        print()
        print(
            render_preference_comparison(
                output["preference_comparison"],
                f"{report['window']['since']} → {report['window']['until']}",
            )
        )
    if "after" in output:
        print()
        print("## After")
        print()
        print(render_markdown(output["after"]))
        print()
        print(
            render_comparison(
                output["comparison"],
                f"{report['window']['since']} → {report['window']['until']}",
                f"{output['after']['window']['since']} → "
                f"{output['after']['window']['until']}",
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
