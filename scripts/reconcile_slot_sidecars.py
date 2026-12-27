#!/usr/bin/env python3
"""Reconcile saved snapshots against their ratio sidecars on disk.

LP-0MXKS3P0G005MDYM. An unpaired ``.bin`` was indistinguishable from a failed
sidecar write, and a *cumulative* disk ratio ("44 % unpaired") mixes files from
every run since the feature existed, so it cannot say anything about the current
writer. This tool joins the two sources that can:

1. **disk** — which ``.bin`` files have a ``.ratio.json`` beside them, with their
   modification times, so an old unpaired file is visibly old;
2. **log** — every ``slot_save success`` and every sidecar skip/failure line in
   the window, so each save is either paired or has a named reason.

The output is a reconciliation: saves in the window, sidecars that appeared,
and the remainder attributed to a logged branch. An unexplained remainder is the
only thing that justifies calling the writer defective.

Usage:
  ./scripts/reconcile_slot_sidecars.py                # since last restart
  ./scripts/reconcile_slot_sidecars.py --hours 2
  ./scripts/reconcile_slot_sidecars.py --json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from lib.proxy_logs import discover_proxy_log_files, open_proxy_log_text  # noqa: E402

_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+")
_KV_RE = re.compile(r"\b([a-z_0-9]+)=([^\s,]+)")


def _ts(line: str) -> dt.datetime | None:
    m = _TS_RE.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _session_of(name: str) -> str:
    """Session id carried by a snapshot file name (``slot_<session>.bin``)."""
    stem = name[:-4] if name.endswith(".bin") else name
    return stem[len("slot_"):] if stem.startswith("slot_") else stem


def scan_disk(cache_dir: Path) -> dict:
    """Pair each ``.bin`` with its sidecar, keeping mtimes."""
    bins = []
    sidecars = set()
    for path in sorted(cache_dir.glob("*.bin")):
        side = path.with_name(path.name + ".ratio.json")
        if side.exists():
            sidecars.add(path.name)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        bins.append((path.name, mtime, side.exists()))
    # ``paired`` holds the *bin* names that have a sidecar beside them; testing
    # ``name + ".ratio.json" in paired`` was the bug that made every snapshot
    # read as unpaired on the first run of this tool.
    return {"bins": bins, "paired": sidecars}


def collect(log_dir: Path, cache_dir: Path, since: dt.datetime, until: dt.datetime) -> dict:
    saves = 0
    writes = 0
    skips: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    router_skips = 0
    router_failures = 0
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
                kv = _KV_RE.findall(line)
                kv = dict(kv)
                if "slot_save success" in line:
                    saves += 1
                elif "slot_sidecar_written" in line:
                    # Per-save pairing success (LP-0MXKS3P0G005MDYM AC2): the
                    # outcome line the router writes beside each paired save.
                    writes += 1
                elif "slot_sidecar_write_skipped" in line:
                    skips[kv.get("reason", "?")] += 1
                    if kv.get("source") == "router":
                        router_skips += 1
                elif "slot_sidecar_write_failed" in line:
                    failures[kv.get("reason", "?")] += 1
                    # Router-path failures log ``source=dispatch`` (the router
                    # save path) or ``source=router``.
                    if kv.get("source") in ("router", "dispatch"):
                        router_failures += 1

    disk = scan_disk(cache_dir)
    since_epoch = since.timestamp()
    recent = [(name, mtime) for name, mtime, _ in disk["bins"] if mtime >= since_epoch]
    recent_paired = [n for n, _ in recent if n in disk["paired"]]
    recent_sessions = {_session_of(name) for name, _ in recent}
    unpaired_sessions = {
        _session_of(name) for name, _ in recent if name not in disk["paired"]
    }
    older = [(name, mtime) for name, mtime, _ in disk["bins"] if mtime < since_epoch]
    older_unpaired = [n for n, _ in older if n not in disk["paired"]]

    accounted = writes + router_skips + router_failures
    unpaired_events = len(recent) - len(recent_paired)
    return {
        "window_start": since.strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": until.strftime("%Y-%m-%d %H:%M:%S"),
        "saves_logged": saves,
        "sidecar_writes_logged": writes,
        "router_skips_logged": router_skips,
        "router_failures_logged": router_failures,
        "saves_accounted": accounted,
        "saves_unreconciled": max(0, saves - accounted),
        "skips_logged": dict(skips.most_common()),
        "failures_logged": dict(failures.most_common()),
        "snapshots_in_window": len(recent),
        "paired_in_window": len(recent_paired),
        "unpaired_in_window": unpaired_events,
        "unpaired_event_share": (
            round(unpaired_events / len(recent), 4) if recent else None
        ),
        "sessions_in_window": len(recent_sessions),
        "unpaired_sessions_in_window": len(unpaired_sessions),
        "unpaired_session_share": (
            round(len(unpaired_sessions) / len(recent_sessions), 4)
            if recent_sessions
            else None
        ),
        "older_snapshots": len(older),
        "older_unpaired": len(older_unpaired),
        "total_snapshots": len(disk["bins"]),
        "total_sidecars": len(disk["paired"]),
    }


def verdict(result: dict) -> str:
    """Is the writer currently defective, or is the disk ratio just history?"""
    recent = result["snapshots_in_window"]
    unpaired = result["unpaired_in_window"]
    explained = sum(result["skips_logged"].values()) + sum(result["failures_logged"].values())
    old_unpaired = result["older_unpaired"]
    sessions = result.get("sessions_in_window") or 0
    unpaired_sessions = result.get("unpaired_sessions_in_window") or 0
    unreconciled = result.get("saves_unreconciled") or 0
    session_note = (
        f" Session-denominated: {unpaired_sessions} of {sessions} in-window "
        f"session(s) have an unpaired snapshot."
        if sessions
        else ""
    )
    save_note = (
        f" Per-save reconciliation: {result.get('saves_accounted', 0)} of "
        f"{result.get('saves_logged', 0)} logged save(s) map to a named "
        f"sidecar outcome; {unreconciled} unreconciled."
    )
    if recent == 0:
        return (
            f"No snapshot was written in the window; the cumulative disk ratio "
            f"({result['total_snapshots'] - result['total_sidecars']} unpaired of "
            f"{result['total_snapshots']}) is history, not a current writer state."
            + save_note
        )
    rate = unpaired / recent
    if rate <= 0.2:
        return (
            f"Writer is healthy in this window: {recent - unpaired} of {recent} new "
            f"snapshots are paired ({1 - rate:.0%}). The cumulative unpaired share "
            f"({result['total_snapshots'] - result['total_sidecars']} of "
            f"{result['total_snapshots']}) is dominated by {old_unpaired} older file(s), "
            "so it must not be quoted as a current defect."
            + session_note
            + save_note
        )
    return (
        f"Writer is losing pairings: {unpaired} of {recent} new snapshots "
        f"({rate:.0%}) have no sidecar, with {explained} skip/failure line(s) "
        f"({result['skips_logged']}, {result['failures_logged']}) — "
        f"{max(0, unpaired - explained)} unexplained, which is the branch to find."
        + session_note
        + save_note
    )


def _share(value) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def render_markdown(result: dict) -> str:
    lines = [
        "# Snapshot / sidecar reconciliation",
        "",
        verdict(result),
        "",
        "| quantity | value |",
        "|---|---|",
        f"| saves logged | {result['saves_logged']} |",
        f"| sidecar writes logged | {result.get('sidecar_writes_logged', 0)} |",
        f"| saves reconciled to a named outcome | {result.get('saves_accounted', 0)} |",
        f"| saves unreconciled | {result.get('saves_unreconciled', 0)} |",
        f"| skips logged | {result['skips_logged'] or 'none'} |",
        f"| failures logged | {result['failures_logged'] or 'none'} |",
        f"| snapshots written in window | {result['snapshots_in_window']} |",
        f"| of those paired | {result['paired_in_window']} |",
        f"| of those **unpaired** | {result['unpaired_in_window']} |",
        f"| sessions written in window | {result.get('sessions_in_window', 0)} |",
        f"| sessions with an unpaired snapshot | {result.get('unpaired_sessions_in_window', 0)} |",
        f"| unpaired share (events / sessions) | "
        f"{_share(result.get('unpaired_event_share'))} / "
        f"{_share(result.get('unpaired_session_share'))} |",
        f"| older snapshots (before window) | {result['older_snapshots']} |",
        f"| older unpaired (history) | {result['older_unpaired']} |",
        f"| total snapshots / sidecars | {result['total_snapshots']} / {result['total_sidecars']} |",
        "",
        "A cumulative unpaired share mixes every run since the feature existed. Only "
        "snapshots written inside the window speak to the current writer, and only "
        "an unexplained remainder among those justifies calling it defective.",
    ]
    return "\n".join(lines)


def latest_restart(log_dir: Path) -> dt.datetime | None:
    found = []
    for path in discover_proxy_log_files(log_dir):
        try:
            with open_proxy_log_text(path) as fh:
                for line in fh:
                    if "Proxy restart attribution" in line:
                        stamp = _ts(line)
                        if stamp:
                            found.append(stamp)
        except OSError:
            continue
    return max(found) if found else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/home/rgardler/projects/llm/slot-cache"))
    ap.add_argument("--start")
    ap.add_argument("--hours", type=float)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    now = dt.datetime.now().replace(microsecond=0)
    if args.hours:
        since = now - dt.timedelta(hours=args.hours)
    elif args.start:
        since = dt.datetime.strptime(args.start, "%Y-%m-%d %H:%M:%S")
    else:
        since = latest_restart(args.log_dir) or (now - dt.timedelta(hours=1))

    result = collect(args.log_dir, args.cache_dir, since, now)
    result["verdict"] = verdict(result)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(render_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
