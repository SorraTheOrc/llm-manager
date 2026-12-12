#!/usr/bin/env python3
"""Who wrote each snapshot? The proxy, or llama-server's own checkpoints?

LP-0MXKZ90O3006FP1I. llama-server runs with ``--slot-save-path`` (set in
``models.ini`` under ``[global]``), and its log shows ``slot save_slot_ch`` lines
appending context checkpoints to the session's slot file as work happens. Those
files are written by the **engine**, not by the proxy's ``action=save`` call, so
they never get a routing-ratio sidecar and can never be seeded.

Before choosing between "make the proxy the only writer" and "adopt what the
engine wrote", the size of each population has to be known. This tool classifies
every snapshot in a window:

| class | evidence |
|---|---|
| ``proxy_saved`` | a ``slot_save`` line for that session within the tolerance of the file's mtime |
| ``engine_checkpoint`` | no proxy save line, but ``save_slot_ch`` activity around that time |
| ``unknown`` | neither, so the writer is not attributable from logs |

Usage:
  ./scripts/classify_snapshot_writers.py --hours 2
  ./scripts/classify_snapshot_writers.py --start '2026-12-12 22:07:42'
  ./scripts/classify_snapshot_writers.py --json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from lib.proxy_logs import discover_proxy_log_files, open_proxy_log_text  # noqa: E402

_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+")
_SESSION_RE = re.compile(r"\bsession=(\S+)")

#: How far a proxy ``slot_save`` line may be from a file's mtime and still be
#: treated as the cause of that write. Saves are logged immediately around the
#: HTTP call, so this only has to absorb filesystem timestamp granularity.
SAVE_TOLERANCE_S = 30

DEFAULT_CACHE = Path("/home/rgardler/projects/llm/slot-cache")
DEFAULT_LLAMA_LOG = Path("/var/log/llama-proxy/llama-server.log")


def _ts(line: str) -> dt.datetime | None:
    m = _TS_RE.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def proxy_saves(log_dir: Path, since: dt.datetime, until: dt.datetime) -> list[tuple[dt.datetime, str]]:
    """``(timestamp, session)`` for every proxy-initiated slot save in the window."""
    out: list[tuple[dt.datetime, str]] = []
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
                if "slot_save" not in line:
                    continue
                # Both grammars count: ``slot_save success session=…`` and
                # ``slot_save session=… saved=True source=eviction``.
                if "failed" in line:
                    continue
                m = _SESSION_RE.search(line)
                if m:
                    out.append((stamp, m.group(1)))
    return out


def engine_checkpoint_windows(
    llama_log: Path, since: dt.datetime, until: dt.datetime
) -> int:
    """Count ``save_slot_ch`` lines in the window (the engine's own writes).

    llama.cpp lines carry no wall-clock timestamp, so this is a **presence**
    signal for the window, not a per-file attribution. It is enough to say
    whether the engine was writing checkpoints at all while the files appeared.
    """
    if not llama_log or not llama_log.exists():
        return 0
    count = 0
    try:
        with open(llama_log, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if "save_slot_ch" in line or "slot save_slot" in line:
                    count += 1
    except OSError:
        return 0
    return count


def classify(
    cache_dir: Path,
    saves: list[tuple[dt.datetime, str]],
    since: dt.datetime,
    engine_activity: bool,
) -> dict:
    rows = []
    for path in sorted(cache_dir.glob("*.bin")):
        try:
            mtime = dt.datetime.fromtimestamp(path.stat().st_mtime)
        except OSError:
            continue
        if mtime < since:
            continue
        sidecar = path.with_name(path.name + ".ratio.json").exists()
        # The session is embedded in the filename as ``slot_<session>.bin``.
        stem = path.stem
        session = stem[len("slot_"):] if stem.startswith("slot_") else stem
        matched = [
            stamp
            for stamp, saved_session in saves
            if saved_session and (saved_session in session or session[:8] == saved_session[:8])
            and abs((stamp - mtime).total_seconds()) <= SAVE_TOLERANCE_S
        ]
        if matched:
            klass = "proxy_saved"
        elif engine_activity:
            klass = "engine_checkpoint"
        else:
            klass = "unknown"
        rows.append(
            {
                "file": path.name,
                "mtime": mtime.strftime("%Y-%m-%d %H:%M:%S"),
                "session": session,
                "sidecar": sidecar,
                "class": klass,
            }
        )
    return {"rows": rows}


def summarise(result: dict) -> dict:
    rows = result["rows"]
    by_class: dict[str, int] = {}
    paired_by_class: dict[str, int] = {}
    for row in rows:
        by_class[row["class"]] = by_class.get(row["class"], 0) + 1
        if row["sidecar"]:
            paired_by_class[row["class"]] = paired_by_class.get(row["class"], 0) + 1
    return {
        "snapshots": len(rows),
        "by_class": by_class,
        "paired_by_class": paired_by_class,
        "sessions": len({row["session"] for row in rows}),
    }


def verdict(summary: dict) -> str:
    total = summary["snapshots"]
    if not total:
        return "No snapshots were written in the window: nothing to classify."
    classes = summary["by_class"]
    engine = classes.get("engine_checkpoint", 0)
    proxy = classes.get("proxy_saved", 0)
    unknown = classes.get("unknown", 0)
    paired = summary["paired_by_class"].get("engine_checkpoint", 0)
    if engine > proxy:
        return (
            f"**The engine is the dominant writer**: {engine} of {total} snapshots "
            f"have no proxy save beside them ({proxy} proxy-saved, {unknown} "
            f"unattributable), and {paired} of the engine-written files carry a "
            "sidecar. Making the proxy's writer perfect cannot help those files — "
            "they must be adopted, or the engine's saving must be stopped."
        )
    return (
        f"The proxy is the dominant writer: {proxy} of {total} snapshots have a "
        f"matching save line ({engine} engine-only, {unknown} unattributable). "
        "Writer-side fixes are the right lever in this window."
    )


def render_markdown(result: dict, summary: dict) -> str:
    lines = [
        "# Who wrote each snapshot?",
        "",
        verdict(summary),
        "",
        "| class | snapshots | with a sidecar |",
        "|---|---|---|",
    ]
    for klass, n in sorted(summary["by_class"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {klass} | {n} | {summary['paired_by_class'].get(klass, 0)} |")
    lines += [
        "",
        f"{summary['snapshots']} snapshots across {summary['sessions']} sessions.",
        "",
        "| file | mtime | class | sidecar |",
        "|---|---|---|---|",
    ]
    for row in result["rows"][:25]:
        lines.append(
            f"| {row['file'][:52]} | {row['mtime']} | {row['class']} | "
            f"{'yes' if row['sidecar'] else 'no'} |"
        )
    lines.append("")
    lines.append(
        "`engine_checkpoint` means no proxy `slot_save` line sits beside the file's "
        "mtime while the engine's own `save_slot_ch` activity was present — the "
        "signature of a file written by llama-server, which the proxy cannot pair."
    )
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
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--llama-log", type=Path, default=DEFAULT_LLAMA_LOG)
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

    saves = proxy_saves(args.log_dir, since, now)
    engine_activity = engine_checkpoint_windows(args.llama_log, since, now) > 0
    result = classify(args.cache_dir, saves, since, engine_activity)
    summary = summarise(result)
    result["summary"] = summary
    result["verdict"] = verdict(summary)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(render_markdown(result, summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
