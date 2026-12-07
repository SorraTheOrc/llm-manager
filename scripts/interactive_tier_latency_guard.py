#!/usr/bin/env python3
"""Interactive-tier latency guard (AC4 of LP-0MX4UR1ET006Q4XF).

The cheap-refusal conversion (idle-lease reuse, sidecar coverage) may only
trade GPU idle headroom for local share **without** regressing the
interactive tier. This tool produces the two figures that guard asserts, over a
restart-free proxy-log window, so the before/after comparison is one
reproducible command rather than hand-derived numbers:

  * **time to first byte** for the interactive tier (``priority=high``, the CLI
    tier) — p50 / p95 / p99, local dispatches only; and
  * **decode rate** (completion tokens over the first-byte -> finish interval)
    split into turns where the stream was the only local decode (``solo``) and
    turns that overlapped another local decode (``both`` — both slots
    generating), with sample sizes, so a change in the *mix* cannot be mistaken
    for a per-turn regression.

It reads only the existing proxy log surfaces, through the shared
``scripts/lib/proxy_logs`` discovery helper (gzip-aware, rotated-file aware) —
no bespoke one-off parsing:

* ``dispatch_first_byte_ms=... dispatch_to_first_byte_ms=... cache_state=...
  ... priority=... turn=...`` — one line per local dispatch, emitted when the
  first byte arrives, so its timestamp is the first-byte instant;
* ``Stream finished: ... tokens=<prompt>/<completion>/<total> ... provider=local
  ... turn=...`` — one line per completed local stream, stamped at finish.

A dispatch is joined to its completion on ``(session, turn)``. The decode
interval is ``[first-byte timestamp, finish timestamp)``. A turn is ``both``
when its decode interval overlaps any other local turn's decode interval (with
two slots, an overlap can only be on the other slot), else ``solo``. This is
the method recorded in the parent item's cost model
(``36.2 tok/s solo vs 23.4 tok/s both slots generating``).

Usage::

    ./scripts/interactive_tier_latency_guard.py --json \\
        --label pre-change \\
        --since "2026-12-05 11:08:00" --until "2026-12-07 11:08:00"

    # after the change is deployed and a restart-free window has elapsed:
    ./scripts/interactive_tier_latency_guard.py --json \\
        --label post-change \\
        --since "<anchor+1min>" --until "<anchor+24h>"

Exit codes: 0 success; 2 window has no measurable local turns; 1 no logs found
or unexpected error.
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
from lib.proxy_logs import (  # noqa: E402
    iter_proxy_log_lines,
    measure_log_coverage,
    parse_line_timestamp,
)

#: Interactive tier: the CLI / high-priority request class.
INTERACTIVE_PRIORITY = "high"

_TS_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d")

#: Local dispatch line, emitted at first byte. ``turn`` is the join key.
_DISPATCH_RE = re.compile(
    r"dispatch_first_byte_ms=(?P<first_byte>[0-9.]+) "
    r"dispatch_to_first_byte_ms=(?P<service>[0-9.]+) "
    r"cache_state=(?P<state>[A-Za-z]+) "
    r"cached_ratio=(?P<ratio>[0-9.]+) "
    r"queue_wait_ms=(?P<queue_wait>[0-9.]+)"
)
_PRIORITY_RE = re.compile(r"\bpriority=(?P<priority>[A-Za-z]+)")
_TURN_RE = re.compile(r"\bturn=(?P<turn>[0-9a-f]+)")
_SESSION_RE = re.compile(r"\bsession=(?P<session>\S+)")

#: ``Stream finished`` terminal line. Provider may contain spaces; anchor on
#: ``tokens=`` and ``session=`` so a quoted payload cannot be misparsed.
_STREAM_FINISHED_RE = re.compile(
    r"Stream finished: .*?\btokens=(?P<prompt>\d+)/(?P<completion>\d+)/(?P<total>\d+) "
    r"session=(?P<session>\S+) provider=(?P<provider>.+?) model=\S+"
)


def _parse_bound(text: str) -> dt.datetime:
    for fmt in _TS_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(
        f"invalid timestamp {text!r} (expected 'YYYY-MM-DD [HH:MM[:SS]]')"
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100.0
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _dist(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(values),
        "p50": round(_percentile(values, 50), 3),
        "p95": round(_percentile(values, 95), 3),
        "p99": round(_percentile(values, 99), 3),
        "max": round(max(values), 3),
    }


def _mark_overlap(intervals: list[tuple[dt.datetime, dt.datetime]]) -> list[int]:
    """For each interval, the count of *other* intervals it overlaps."""
    overlaps = [0] * len(intervals)
    for i, (start_i, end_i) in enumerate(intervals):
        for j, (start_j, end_j) in enumerate(intervals):
            if i == j:
                continue
            if start_j < end_i and start_i < end_j:
                overlaps[i] += 1
    return overlaps


def analyse(
    log_dir: Path,
    *,
    since: dt.datetime | None = None,
    until: dt.datetime | None = None,
    label: str | None = None,
) -> dict:
    """Return the interactive-tier AC4 metrics for ``[since, until)``."""
    # (session, turn) -> dispatch record
    dispatches: dict[tuple[str, str], dict] = {}
    # (session, turn) -> finish record
    finishes: dict[tuple[str, str], dict] = {}

    first_seen: dt.datetime | None = None
    last_seen: dt.datetime | None = None
    lines_in_window = 0

    for _path, line in iter_proxy_log_lines(log_dir):
        ts = parse_line_timestamp(line)
        if ts is None:
            continue
        if since is not None and ts < since:
            continue
        if until is not None and ts >= until:
            continue
        lines_in_window += 1
        if first_seen is None or ts < first_seen:
            first_seen = ts
        if last_seen is None or ts > last_seen:
            last_seen = ts

        if "Stream finished" in line:
            fm = _STREAM_FINISHED_RE.search(line)
            if not fm or fm.group("provider").strip() != "local":
                continue
            turn_m = _TURN_RE.search(line)
            if not turn_m:
                continue
            key = (fm.group("session"), turn_m.group("turn"))
            finishes[key] = {
                "ts": ts,
                "completion": int(fm.group("completion")),
            }
            continue

        dm = _DISPATCH_RE.search(line)
        if not dm:
            continue
        turn_m = _TURN_RE.search(line)
        session_m = _SESSION_RE.search(line)
        if not turn_m or not session_m:
            continue
        key = (session_m.group("session"), turn_m.group("turn"))
        priority_m = _PRIORITY_RE.search(line)
        dispatches[key] = {
            "ts": ts,
            "first_byte_ms": float(dm.group("first_byte")),
            "service_ms": float(dm.group("service")),
            "cache_state": dm.group("state"),
            "priority": priority_m.group("priority") if priority_m else "unknown",
        }

    # --- First-byte distribution (local dispatches) -----------------------
    all_first_byte = [d["first_byte_ms"] for d in dispatches.values()]
    interactive = [
        d
        for d in dispatches.values()
        if d["priority"] == INTERACTIVE_PRIORITY
    ]
    by_priority: dict[str, int] = {}
    for d in dispatches.values():
        by_priority[d["priority"]] = by_priority.get(d["priority"], 0) + 1

    # --- Decode rate, split by solo / both-slots-generating ---------------
    turns: list[dict] = []
    for key, disp in dispatches.items():
        fin = finishes.get(key)
        if fin is None:
            continue
        decode_s = (fin["ts"] - disp["ts"]).total_seconds()
        if decode_s <= 0:
            continue
        turns.append(
            {
                "key": key,
                "start": disp["ts"],
                "end": fin["ts"],
                "decode_s": decode_s,
                "completion": fin["completion"],
                "rate": fin["completion"] / decode_s,
                "priority": disp["priority"],
            }
        )

    overlaps = _mark_overlap([(t["start"], t["end"]) for t in turns])
    solo = [t for t, o in zip(turns, overlaps, strict=True) if o == 0]
    both = [t for t, o in zip(turns, overlaps, strict=True) if o >= 1]

    def _decode_group(group: list[dict]) -> dict:
        total_tokens = sum(t["completion"] for t in group)
        total_seconds = sum(t["decode_s"] for t in group)
        return {
            "n": len(group),
            "p50_rate": round(_percentile([t["rate"] for t in group], 50), 2),
            "p90_rate": round(_percentile([t["rate"] for t in group], 90), 2),
            "aggregate_rate": (
                round(total_tokens / total_seconds, 2) if total_seconds else None
            ),
            "completion_tokens": total_tokens,
            "decode_seconds": round(total_seconds, 2),
        }

    local_turns = len(turns)
    joined = local_turns
    dispatched = len(dispatches)

    if since is not None and until is not None:
        hours = (until - since).total_seconds() / 3600.0
    elif first_seen is not None and last_seen is not None:
        hours = max((last_seen - first_seen).total_seconds() / 3600.0, 0.0)
    else:
        hours = 0.0

    coverage = measure_log_coverage(log_dir, since, until)
    files_with_lines = len(coverage.spans)
    multi_file = files_with_lines > 1
    result = {
        "label": label,
        "window": {
            "since": since.isoformat(sep=" ") if since else None,
            "until": until.isoformat(sep=" ") if until else None,
            "hours": round(hours, 3),
            "first_seen": first_seen.isoformat(sep=" ") if first_seen else None,
            "last_seen": last_seen.isoformat(sep=" ") if last_seen else None,
            "lines_in_window": lines_in_window,
        },
        "definitions": {
            "interactive_priority": INTERACTIVE_PRIORITY,
            "first_byte_ms": "dispatch_first_byte_ms (local dispatch, queue wait included)",
            "service_ms": "dispatch_to_first_byte_ms (first byte minus queue wait)",
            "decode_rate": "completion tokens / (finish - first-byte) seconds",
            "solo": "no other local decode interval overlaps this turn",
            "both": "at least one other local decode interval overlaps this turn",
        },
        "coverage": {
            "covered": coverage.covered,
            "files_with_lines": files_with_lines,
            "multi_file": multi_file,
        },
        "local_dispatches": dispatched,
        "local_dispatches_joined": joined,
        "join_ratio": round(joined / dispatched, 4) if dispatched else None,
        "by_priority": by_priority,
        "first_byte_ms": {
            "all_local": _dist(all_first_byte),
            "interactive": _dist([d["first_byte_ms"] for d in interactive]),
            "interactive_service": _dist([d["service_ms"] for d in interactive]),
        },
        "decode": {
            "solo": _decode_group(solo),
            "both": _decode_group(both),
            "total": _decode_group(turns),
        },
    }
    return result


def _render(result: dict) -> str:
    w = result["window"]
    fb = result["first_byte_ms"]
    dec = result["decode"]
    lines = [
        f"Interactive-tier latency guard — {result.get('label') or 'window'}",
        f"  window: {w['since']} -> {w['until']} ({w['hours']} h, "
        f"{w['lines_in_window']} lines, {result['coverage']['files_with_lines']} file(s))",
        f"  local dispatches: {result['local_dispatches']} "
        f"(joined to finish {result['local_dispatches_joined']}, "
        f"{result['join_ratio']})",
        "",
        f"  First byte (interactive priority={result['definitions']['interactive_priority']}): "
        f"n={fb['interactive']['n']} p50={fb['interactive']['p50']} ms "
        f"p95={fb['interactive']['p95']} ms p99={fb['interactive']['p99']} ms",
        f"  First byte (all local): n={fb['all_local']['n']} "
        f"p50={fb['all_local']['p50']} ms p95={fb['all_local']['p95']} ms",
        "",
        f"  Decode solo: n={dec['solo']['n']} "
        f"p50={dec['solo']['p50_rate']} tok/s agg={dec['solo']['aggregate_rate']} tok/s",
        f"  Decode both: n={dec['both']['n']} "
        f"p50={dec['both']['p50_rate']} tok/s agg={dec['both']['aggregate_rate']} tok/s",
        f"  Decode total: n={dec['total']['n']} "
        f"p50={dec['total']['p50_rate']} tok/s agg={dec['total']['aggregate_rate']} tok/s",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-dir", default="/var/log/llama-proxy", type=Path)
    parser.add_argument("--since", type=_parse_bound, default=None)
    parser.add_argument("--until", type=_parse_bound, default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    result = analyse(
        args.log_dir,
        since=args.since,
        until=args.until,
        label=args.label,
    )
    if args.json:
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print(_render(result))

    if result["decode"]["total"]["n"] == 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
