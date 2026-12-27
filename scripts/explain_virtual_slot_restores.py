#!/usr/bin/env python3
"""Restore outcomes of the per-turn virtual-slot scheduler, and the band it should move.

`LP-0MXPCR9020036LPY`, validating `LP-0MXNUGC3H006THEC`.

The scheduler releases a session's physical slot at turn end
(`lease_released … reason=virtual_slot_turn_end`) and restores its warm snapshot
into any free slot on the next turn. Three outcomes are logged:

| line | meaning |
|---|---|
| `slot_restore success session=… slot=…` | the snapshot was restored |
| `slot_restore_invalidated … reason` | restored but measured as a miss (checkpoint invalidation), falls back to cold, arms a cooldown |
| `slot_restore_skipped … reason=…` | not attempted: `below_break_even`, `no_prediction`, `restore_cooldown`, … |

This tool reports the outcome split, the **restore-hit rate over attempts** (not
over log lines), the skipped reasons, and the local share by prompt-size band for
the same window so the effect sits beside the band it should move.

Usage:
  ./scripts/explain_virtual_slot_restores.py --hours 6
  ./scripts/explain_virtual_slot_restores.py --since "2026-12-15 16:01:00" --json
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
from lib.proxy_logs import discover_proxy_log_files, open_proxy_log_text  # noqa: E402

_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_SESSION = re.compile(r"\bsession=(\S+)")
_REASON = re.compile(r"\breason=(\S+)")

#: Prompt-size band edges used for the local-share table (the bands the routing
#: reports quote).
BANDS = (
    ("<34k", 0, 34_000),
    ("34-64k", 34_000, 64_000),
    ("64-128k", 64_000, 128_000),
    ("128-200k", 128_000, 200_000),
    (">200k", 200_000, float("inf")),
)

#: The 12:00–21:50 (2026-12-15) local-share baselines the bands are compared with.
BASELINE_LOCAL_SHARE = {
    "34-64k": 0.40,
    "64-128k": 0.32,
    "128-200k": 0.10,
    ">200k": 0.0,
}


def _ts(line: str) -> dt.datetime | None:
    m = _TS.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _band(tokens: int) -> str:
    for name, low, high in BANDS:
        if low <= tokens < high:
            return name
    return BANDS[-1][0]


def collect(
    log_dir: Path,
    since: dt.datetime,
    until: dt.datetime,
    synthetic_prefixes: tuple[str, ...] = (),
) -> dict:
    """Collect restore outcomes over ``since..until`` (inclusive).

    ``synthetic_prefixes`` drops any line whose ``session=`` starts with one of
    the given prefixes (synthetic/test audit sessions, e.g. ``audit-``) before
    it is counted, so a measurement can report over the real workload only. The
    default (empty) counts every line — the original behaviour.
    """
    outcomes: collections.Counter[str] = collections.Counter()
    skipped_reasons: collections.Counter[str] = collections.Counter()
    restore_sessions: set[str] = set()
    success_sessions: set[str] = set()
    band_total: collections.Counter[str] = collections.Counter()
    band_local: collections.Counter[str] = collections.Counter()
    turn_ends = 0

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
                s = _SESSION.search(line)
                session = s.group(1) if s else None
                if synthetic_prefixes and session and session.startswith(synthetic_prefixes):
                    continue
                if "slot_restore_skipped" in line:
                    outcomes["skipped"] += 1
                    r = _REASON.search(line)
                    if r:
                        skipped_reasons[r.group(1)] += 1
                    if session:
                        restore_sessions.add(session)
                elif "slot_restore_invalidated" in line:
                    outcomes["invalidated"] += 1
                    if session:
                        restore_sessions.add(session)
                elif "slot_restore success" in line or "slot_restore_success" in line:
                    outcomes["success"] += 1
                    if session:
                        restore_sessions.add(session)
                        success_sessions.add(session)
                elif "reason=virtual_slot_turn_end" in line:
                    turn_ends += 1
                elif "routing_resident_prefix" in line:
                    kv = dict(re.findall(r"\b([a-z_0-9]+)=([^\s]+)", line))
                    try:
                        est = int(kv.get("estimated_tokens", 0))
                    except ValueError:
                        continue
                    b = _band(est)
                    band_total[b] += 1
                    if kv.get("decision") == "admit":
                        band_local[b] += 1

    attempts = outcomes["success"] + outcomes["invalidated"] + outcomes["skipped"]
    return {
        "window_start": since.strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": until.strftime("%Y-%m-%d %H:%M:%S"),
        "outcomes": dict(outcomes),
        "attempts": attempts,
        "hit_rate": (outcomes["success"] / attempts) if attempts else None,
        "success_rate_of_attempted": (
            outcomes["success"] / (outcomes["success"] + outcomes["invalidated"])
            if (outcomes["success"] + outcomes["invalidated"])
            else None
        ),
        "sessions": len(restore_sessions),
        "success_sessions": len(success_sessions),
        "skipped_reasons": dict(skipped_reasons),
        "virtual_slot_turn_ends": turn_ends,
        "local_share": {
            name: {
                "total": band_total[name],
                "local": band_local[name],
                "share": (band_local[name] / band_total[name]) if band_total[name] else None,
                "baseline": BASELINE_LOCAL_SHARE.get(name),
            }
            for name, _, _ in BANDS
        },
    }


def render(result: dict) -> str:
    hit = result["hit_rate"]
    lines = [
        "# Virtual-slot restore outcomes",
        "",
        f"Window {result['window_start']} → {result['window_end']}",
        "",
        f"- restore attempts: **{result['attempts']}** "
        f"(success {result['outcomes'].get('success', 0)}, "
        f"invalidated {result['outcomes'].get('invalidated', 0)}, "
        f"skipped {result['outcomes'].get('skipped', 0)})",
        "- restore-hit rate: " + ("**n/a** (no attempts)" if hit is None else f"**{hit:.1%}**"),
        f"- sessions with a restore attempt: {result['sessions']} "
        f"(with a success: {result['success_sessions']})",
        f"- `virtual_slot_turn_end` releases: {result['virtual_slot_turn_ends']}",
    ]
    if result["skipped_reasons"]:
        lines += ["", "| skipped reason | count |", "|---|---|"]
        for k, v in sorted(result["skipped_reasons"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "| band | local / total | share | baseline |",
        "|---|---|---|---|",
    ]
    for name, row in result["local_share"].items():
        if not row["total"]:
            continue
        share = "n/a" if row["share"] is None else f"{row['share']:.0%}"
        base = "n/a" if row["baseline"] is None else f"{row['baseline']:.0%}"
        lines.append(f"| {name} | {row['local']} / {row['total']} | {share} | {base} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--since")
    ap.add_argument("--until")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    now = (
        dt.datetime.strptime(args.until, "%Y-%m-%d %H:%M:%S")
        if args.until
        else dt.datetime.now().replace(microsecond=0)
    )
    since = (
        dt.datetime.strptime(args.since, "%Y-%m-%d %H:%M:%S")
        if args.since
        else now - dt.timedelta(hours=args.hours)
    )
    result = collect(args.log_dir, since, now)
    print(json.dumps(result, indent=2) if args.json else render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
