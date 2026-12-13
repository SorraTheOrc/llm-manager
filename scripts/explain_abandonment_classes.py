#!/usr/bin/env python3
"""Are abandonments ever classified ``starved`` — and could they be?

LP-0MXKO4MTJ000PXXC. The deployed drain fix (``452dce169``) has two halves:

* a **genuine** abandonment defers the session, capped at the measured 6.6 s
  bound (this is measurable, and it works);
* a **starved** abandonment is skipped entirely — the victim of another
  session's prefill is not punished.

AC4 of the measurement item asks for an *explicit zero* on starved refusals. A
zero is only meaningful if the class is **reachable**: if no production path can
ever classify an abandonment as starved, the zero proves nothing and the skip is
dead code.

``starved`` requires, from ``_abandonment_is_starved``:

1. the record carries the guarded path's ``llama_task_id`` marker (its absence
   means an unguarded/legacy caller, which stays conservative ``genuine``);
2. ``llama_task_id`` is ``None`` — no backend task was resolved;
3. ``last_progress <= 0`` — nothing was measured.

This tool reports, per ``(class, reason)``, how often each appears and whether
the reason can structurally reach ``starved`` at all.

Usage:
  ./scripts/explain_abandonment_classes.py --hours 6
  ./scripts/explain_abandonment_classes.py --start '2026-12-12 16:44'
  ./scripts/explain_abandonment_classes.py --json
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

#: Reasons that pass a released dispatch record to the classifier, so they *can*
#: in principle resolve no task id and no progress (i.e. reach ``starved``).
RECORD_BEARING_REASONS = ("no_progress_watchdog", "client_disconnect", "prefill_eta_exceeded")

#: Reasons that pass **no** record, so ``_abandonment_is_starved`` returns False
#: by construction and the entry is always ``genuine``.
RECORD_ABSENT_REASONS = ("orphan_cleanup",)


def _ts(line: str) -> dt.datetime | None:
    m = _TS_RE.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def collect(log_dir: Path, since: dt.datetime, until: dt.datetime) -> dict:
    by_pair: Counter[tuple[str, str]] = Counter()
    internals: Counter[str] = Counter()
    sessions: dict[tuple[str, str], set[str]] = defaultdict(set)
    drain_classes: Counter[str] = Counter()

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
                kv = dict(_KV_RE.findall(line))
                if "abandoned_slot_recorded" in line:
                    pair = (kv.get("class", "unknown"), kv.get("reason", "unknown"))
                    by_pair[pair] += 1
                    internals[f"progress_observed={kv.get('progress_observed', '?')}"] += 1
                    if kv.get("session"):
                        sessions[pair].add(kv["session"])
                elif "abandoned_slot_drain" in line:
                    drain_classes[kv.get("class", "unknown")] += 1

    rows = []
    for (klass, reason), count in sorted(by_pair.items(), key=lambda kv: -kv[1]):
        reachable = reason in RECORD_BEARING_REASONS
        rows.append(
            {
                "class": klass,
                "reason": reason,
                "count": count,
                "sessions": len(sessions[(klass, reason)]),
                "starved_reachable": reachable,
                "why": (
                    "passes a dispatch record, so a missing task id + no progress can "
                    "classify it starved"
                    if reachable
                    else "passes no record — always conservative `genuine` by construction"
                ),
            }
        )

    total = sum(by_pair.values())
    starved = sum(c for (k, _r), c in by_pair.items() if k == "starved")
    return {
        "window_start": since.strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": until.strftime("%Y-%m-%d %H:%M:%S"),
        "abandonments": total,
        "starved": starved,
        "rows": rows,
        "internals": dict(internals),
        "drain_refusal_classes": dict(drain_classes),
        "reachable_reasons_seen": sorted(
            {r for (k, r) in by_pair if r in RECORD_BEARING_REASONS}
        ),
    }


def verdict(result: dict) -> str:
    total = result["abandonments"]
    if not total:
        return "No abandonment was recorded in the window: the class split is unmeasured."
    starved = result["starved"]
    reasons = {r["reason"] for r in result["rows"]}
    reachable = sorted(reasons & set(RECORD_BEARING_REASONS))
    unreachable = sorted(reasons & set(RECORD_ABSENT_REASONS))
    if starved:
        return (
            f"`starved` is **reachable and fired**: {starved} of {total} abandonments. "
            "AC4's zero is then a real measurement, not a vacuous one."
        )
    if not reachable:
        return (
            f"`starved: 0` is **vacuous**: every one of the {total} abandonments came "
            f"from reason(s) {unreachable or sorted(reasons)}, which pass no dispatch "
            "record and are therefore always `genuine`. The starved skip cannot fire "
            "in production and AC4 must not be closed on this zero."
        )
    return (
        f"`starved: 0` is **unproven but reachable**: {total} abandonments came from "
        f"{reachable}, which *can* classify starved (a missing backend task id with no "
        "measured progress), but none did — every entry resolved a task id, so the "
        "skip has not been exercised. Record it as unexercised, not as verified."
    )


def render_markdown(result: dict) -> str:
    lines = [
        "# Is the `starved` abandonment class reachable?",
        "",
        verdict(result),
        "",
        "| class | reason | abandonments | sessions | starved reachable? |",
        "|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['class']} | {row['reason']} | {row['count']} | "
            f"{row['sessions']} | {'yes' if row['starved_reachable'] else '**no**'} |"
        )
    lines += [
        "",
        "Internals: " + (", ".join(f"{k}={v}" for k, v in result["internals"].items()) or "none"),
        "",
        "Drain refusals by class: "
        + (", ".join(f"{k}={v}" for k, v in result["drain_refusal_classes"].items()) or "none"),
        "",
        "`starved` needs three things at once: a record from the guarded routing path, "
        "**no** resolved llama-server task id, and **no** measured progress. A reason "
        "that passes no record can never produce it, so a zero over only such reasons "
        "is vacuous.",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    ap.add_argument("--start")
    ap.add_argument("--hours", type=float, default=6.0)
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
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(render_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
