#!/usr/bin/env python3
"""Why did requests resolve remote? Deliberate, lost-local, or capacity?

LP-0MXMGBC3Q004XEGX. Raw counts of remote resolutions do not answer the question
that matters. The **same** reason means opposite things depending on the caller's
preference:

| observation | reading |
|---|---|
| ``preference=remote-ok outcome=remote reason=resident_prefix_insufficient`` | policy working: the caller accepted remote |
| ``preference=local-preferred outcome=remote reason=resident_prefix_insufficient`` | a **lost local serve** |
| ``reason=local_concurrency_limit`` / ``local_admission_guard`` | **capacity** forced it |
| ``reason=context_too_large`` | deliberate: the prompt cannot fit locally |

This tool joins nothing by hand: it reads ``local_preference_resolved`` and
classifies every resolution into one of three buckets, reporting counts **and
distinct sessions** (event-weighted rates overstate; see ``docs/dev/metric-units.md``),
then names the largest lost-local cause.

Usage:
  ./scripts/explain_remote_routing.py --hours 1
  ./scripts/explain_remote_routing.py --hours 1 --compare
  ./scripts/explain_remote_routing.py --json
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
_LINE_RE = re.compile(
    r"preference=(\S+)\s+outcome=(\S+)\s+reason=(\S+)"
)
_SESSION_RE = re.compile(r"\bsession=(\S+)")

DELIBERATE = "deliberate"
LOST_LOCAL = "lost_local"
CAPACITY = "capacity"
OTHER = "other"

#: Reasons that describe the proxy's own capacity, not a choice.
CAPACITY_REASONS = frozenset(
    {"local_concurrency_limit", "local_admission_guard", "local_lease_active"}
)
#: Reasons where the prompt itself cannot be served locally.
DELIBERATE_REASONS = frozenset({"context_too_large"})


def _ts(line: str) -> dt.datetime | None:
    m = _TS_RE.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


SERVED = "served"


def classify(preference: str, outcome: str, reason: str) -> str:
    """One of ``served`` / ``deliberate`` / ``lost_local`` / ``capacity`` / ``other``.

    A request that was **served locally** is not a remote resolution at all, so it
    gets its own bucket — otherwise a `local-preferred … local` row reads as a lost
    opportunity, which is the opposite of the truth.

    For the rest, the preference decides the meaning: the same reason is deliberate
    under ``remote-ok`` and a lost opportunity under ``local-preferred``. Capacity
    reasons are capacity regardless, because that is what they describe.
    """
    if outcome in ("local", "pinned"):
        return SERVED
    if reason in CAPACITY_REASONS:
        return CAPACITY
    if reason in DELIBERATE_REASONS:
        return DELIBERATE
    if preference == "local-preferred":
        return LOST_LOCAL
    if preference == "promoted":
        # Any promoted resolution that ended remote is a lost local serve
        # (AC2): the request was pushed off local and never came back.
        return LOST_LOCAL
    if preference == "remote-ok":
        return DELIBERATE
    return OTHER


def collect(log_dir: Path, since: dt.datetime, until: dt.datetime) -> dict:
    rows: Counter[tuple[str, str, str]] = Counter()
    sessions: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    buckets: Counter[str] = Counter()
    bucket_sessions: dict[str, set[str]] = defaultdict(set)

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
                if "local_preference_resolved" not in line:
                    continue
                m = _LINE_RE.search(line)
                if not m:
                    continue
                preference, outcome, reason = m.group(1), m.group(2), m.group(3)
                key = (preference, outcome, reason)
                rows[key] += 1
                s = _SESSION_RE.search(line)
                if s:
                    sessions[key].add(s.group(1))
                bucket = classify(preference, outcome, reason)
                buckets[bucket] += 1
                if s:
                    bucket_sessions[bucket].add(s.group(1))

    local_served = sum(
        c for (pref, out, _r), c in rows.items() if out in ("local", "pinned")
    )
    local_preferred = sum(
        c for (pref, _o, _r), c in rows.items() if pref == "local-preferred"
    )
    return {
        "window_start": since.strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": until.strftime("%Y-%m-%d %H:%M:%S"),
        "resolutions": sum(rows.values()),
        "local_served": local_served,
        "local_preferred": local_preferred,
        "buckets": dict(buckets),
        "bucket_sessions": {k: len(v) for k, v in bucket_sessions.items()},
        "rows": [
            {
                "preference": pref,
                "outcome": out,
                "reason": reason,
                "count": count,
                "sessions": len(sessions[(pref, out, reason)]),
                "bucket": classify(pref, out, reason),
            }
            for (pref, out, reason), count in rows.most_common()
        ],
    }


def verdict(result: dict) -> str:
    total = result["resolutions"]
    if not total:
        return "No routing resolution in the window: nothing to explain."
    buckets = result["buckets"]
    lost = buckets.get(LOST_LOCAL, 0)
    # The largest lost-local cause, by count of events.
    lost_rows = [r for r in result["rows"] if r["bucket"] == LOST_LOCAL]
    worst = max(lost_rows, key=lambda r: r["count"]) if lost_rows else None
    preferred = result.get("local_preferred") or 0
    share = (lost / preferred) if preferred else None
    head = (
        f"{total} resolutions: {result['local_served']} served locally, "
        f"**{lost} lost-local** ({share:.0%} of {preferred} local-preferred)"
        if share is not None
        else f"{total} resolutions: {lost} lost-local"
    )
    if worst is None:
        return f"{head}. No local-preferred request was turned away in this window."
    label = worst["reason"] if worst["reason"] != "none" else f"{worst['outcome']} (no reason recorded)"
    cause_share = (
        f", {worst['count'] / preferred:.0%} of {preferred} local-preferred"
        if preferred
        else ""
    )
    return (
        f"{head}. Largest lost-local cause: **{label}** "
        f"({worst['count']} events on {worst['sessions']} session(s){cause_share})."
    )


def render_markdown(result: dict) -> str:
    lines = [
        "# Why requests resolved remote",
        "",
        verdict(result),
        "",
        "| bucket | events | sessions | meaning |",
        "|---|---|---|---|",
    ]
    meanings = {
        SERVED: "served locally (not a remote resolution)",
        DELIBERATE: "policy working or prompt cannot fit",
        LOST_LOCAL: "a local serve the routing wanted was not achieved",
        CAPACITY: "local capacity refused it",
        OTHER: "unclassified preference",
    }
    for bucket, count in sorted(result["buckets"].items(), key=lambda kv: -kv[1]):
        lines.append(
            f"| {bucket} | {count} | {result['bucket_sessions'].get(bucket, 0)} | "
            f"{meanings.get(bucket, '')} |"
        )
    lines += [
        "",
        "| preference | outcome | reason | events | sessions | bucket |",
        "|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['preference']} | {row['outcome']} | {row['reason']} | "
            f"{row['count']} | {row['sessions']} | {row['bucket']} |"
        )
    lines.append("")
    lines.append(
        "The same reason means opposite things by preference: "
        "`resident_prefix_insufficient` under `remote-ok` is policy working, under "
        "`local-preferred` it is a lost local serve."
    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--start")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    now = dt.datetime.now().replace(microsecond=0)
    since = (
        dt.datetime.strptime(args.start, "%Y-%m-%d %H:%M:%S")
        if args.start
        else now - dt.timedelta(hours=args.hours)
    )
    result = collect(args.log_dir, since, now)
    result["verdict"] = verdict(result)
    if args.compare:
        span = now - since
        prior = collect(args.log_dir, since - span, since)
        prior["verdict"] = verdict(prior)
        result["prior"] = prior

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(render_markdown(result))
        if args.compare:
            print("\n## Prior equal window\n")
            print(render_markdown(result["prior"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
