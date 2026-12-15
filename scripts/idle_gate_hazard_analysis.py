#!/usr/bin/env python3
"""Re-measure the downtime idle-gate hazard over a proxy log window.

Why this exists (WL-0MXNNWE9C005QDZO)
-------------------------------------

The downtime dispatcher only dispatches to the local model when the operator
looks idle, so the cost of the idle gate is a **hazard**: the share of returning
interactive sessions that are still quiet when the gate is measured. The last
published hazard curve (WL-0MX4UR6LO009OIC1, pre-cache-change 48 h local-Qwen
study) predates the current cache configuration (cache-ram 40,960 MiB, 32
context checkpoints, 655,360-token window, 2 slots), so the curve was re-derived
per threshold. This tool produces that table — and only that table — from the
same log surfaces the sibling analysers use, so a future cache or gate change can
be re-measured without a bespoke parser.

No proxy or dispatcher behaviour is read or changed: this is a read-only
measurement over retained proxy logs.

Definitions (pinned by ``tests/test_idle_gate_hazard_analysis.py``)
-------------------------------------------------------------------

``local turn``
    A local ``Stream started: provider=local ... session=S`` line and that
    session's next ``Stream finished: ... session=S provider=local`` line.
    ``dispatch_first_byte_ms``, ``local_dispatch_outcome`` and
    ``status_request`` lines are tolerated (never open or close a turn) — the
    same log corpus carries all of them interleaved.

``return``
    A local ``Stream finished`` for session S paired with the next local
    ``Stream started`` for the same S inside the window; the **return gap** is
    the elapsed time between the two. Sessions with at least one return are the
    **returning sessions** — the population the idle gate can ever interrupt.

``window [--start, --end)``
    Inclusive at the start, exclusive at the end: a line stamped exactly at
    ``--start`` is in the window, one stamped exactly at ``--end`` is not.

``still-quiet share at T``
    Of all returns, the share whose return gap is **strictly greater** than T
    seconds — at exactly T the session has not returned yet, a hair after T it
    still has not. A gap equal to T is *not* still quiet.

``mid-task share at T``
    Of the returns still quiet at T, the share whose owner was still mid-task:
    the returning turn is followed by at least one further local turn for the
    same session (a later local ``Stream started``). A session that returns and
    then stops was a single-prompt session; the dispatcher interrupted work in
    progress only where the session continued.

``pool quiet window``
    The proxy pool is quiet when **no** local stream is active. A pool quiet
    window opens when the last active local stream finishes and closes at the
    next local ``Stream started`` — or at ``--end`` for the trailing window.
    Leading quiet before the first local start is not a window (there is no
    prior activity to interrupt), and overlapping local streams keep the pool
    busy, so a per-session gap is not a pool quiet window. The share is the
    count of pool quiet windows of at least T seconds (inclusive) over all
    pool quiet windows: this is the share of idle time the gate would have been
    waiting on, not the share of returns.

Timestamps
----------
Gaps are computed from the log's own millisecond clock (the shared
``lib.proxy_logs.parse_line_timestamp`` truncates to whole seconds, and in a
live window a local start and finish routinely share a second — second
truncation would silently reorder them). Every fixture and every reported
threshold is unaffected at the 1 s granularity the table is quoted at.

Discovery reuses the shared :mod:`lib.proxy_logs` implementation: both rotation
schemes (``proxy.log.YYYY-MM-DD_HH`` and ``proxy.log-YYYY-MM-DD_HH``), plain and
``.gz``, plus the live ``proxy.log``. File order is never trusted — an archived
segment's name does not bound its content — so parsed events are sorted by
timestamp before they are paired.

Usage::

    ./scripts/idle_gate_hazard_analysis.py \\
        --log-dir ~/proxy-usage-reports/idle-gate-hazard-2026-12-14/raw \\
        --start "2026-12-12 20:00:00" --end "2026-12-14 20:00:00" \\
        --thresholds 30,45,60,90,180 --json

Exit codes: 0 — measured; 1 — no proxy logs or no lines in the window;
2 — a malformed ``--start``/``--end``/``--thresholds`` argument.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.proxy_logs import iter_proxy_log_lines

#: Thresholds (seconds) the published hazard table is quoted at.
DEFAULT_THRESHOLDS = (30, 45, 60, 90, 180)

_TS_FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d")

#: Log line clock with the millisecond field the proxy's logging format writes
#: (``2026-12-14 14:48:57,204 - INFO - ...``); the fraction is optional so a
#: line without it still parses.
_LINE_TS_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})(?:[,.](\d{1,6}))?"
)

#: Header of a stream line, up to the request payload: the request repr can
#: quote arbitrary text (including a literal ``provider=local``), so every field
#: match is restricted to the structured header.
_REQUEST_FIELD = " request="

#: ``provider=local`` as a field value (not a prefix of another value).
_LOCAL_PROVIDER_RE = re.compile(r"(?<![\w=])provider=local(?=\s|$)")
_SESSION_RE = re.compile(r"(?<![\w-])session=(?P<session>\S+)")

#: Event kinds for the parsed stream lines.
_START = "start"
_FINISH = "finish"


@dataclass(frozen=True)
class Return:
    """One returning session turn: when the session came back and what followed."""

    session: str
    gap_seconds: float
    """Quiet time between the finish and the next local start."""

    mid_task: bool
    """True when the returning turn is followed by a further local turn."""


@dataclass(frozen=True)
class HazardRow:
    """The three published shares at one threshold."""

    threshold_s: int
    still_quiet_count: int
    still_quiet_share_pct: float
    mid_task_count: int
    mid_task_share_pct: float
    pool_quiet_windows_ge: int
    pool_quiet_window_share_pct: float

    def as_dict(self) -> dict:
        return {
            "threshold_s": self.threshold_s,
            "still_quiet_count": self.still_quiet_count,
            "still_quiet_share_pct": self.still_quiet_share_pct,
            "mid_task_count": self.mid_task_count,
            "mid_task_share_pct": self.mid_task_share_pct,
            "pool_quiet_windows_ge": self.pool_quiet_windows_ge,
            "pool_quiet_window_share_pct": self.pool_quiet_window_share_pct,
        }


def _parse_bound(text: str) -> dt.datetime:
    for fmt in _TS_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(
        f"invalid timestamp {text!r} (expected 'YYYY-MM-DD [HH:MM[:SS[.fff]]]')"
    )


def _parse_thresholds(text: str) -> list[int]:
    try:
        thresholds = [int(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid thresholds {text!r} (expected comma-separated seconds)"
        ) from None
    if not thresholds:
        raise argparse.ArgumentTypeError("at least one threshold is required")
    if any(threshold < 0 for threshold in thresholds):
        raise argparse.ArgumentTypeError("thresholds must not be negative")
    return thresholds


def _parse_line_timestamp(line: str) -> dt.datetime | None:
    """Return the line's millisecond-precision timestamp, or ``None``."""
    match = _LINE_TS_RE.match(line)
    if match is None:
        return None
    year, month, day, hour, minute, second, fraction = match.groups()
    microsecond = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return dt.datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second), microsecond
        )
    except ValueError:
        return None


def _header(line: str) -> str:
    """The structured header of a stream line, without the request payload."""
    index = line.find(_REQUEST_FIELD)
    return line if index < 0 else line[:index]


def _session_of(header: str) -> str | None:
    match = _SESSION_RE.search(header)
    return match.group("session") if match else None


def _classify(line: str) -> tuple[dt.datetime, str, str] | None:
    """Return ``(timestamp, kind, session)`` for a local stream line."""
    if "Stream started:" not in line and "Stream finished:" not in line:
        return None
    header = _header(line)
    if _LOCAL_PROVIDER_RE.search(header) is None:
        return None
    session = _session_of(header)
    if session is None:
        return None
    timestamp = _parse_line_timestamp(line)
    if timestamp is None:
        return None
    kind = _START if "Stream started:" in header else _FINISH
    return timestamp, kind, session


def _share(numerator: int, denominator: int) -> float:
    return round(100.0 * numerator / denominator, 2) if denominator else 0.0


def collect_events(log_dir: Path, start: dt.datetime, end: dt.datetime) -> list[tuple]:
    """Return ``(timestamp, order, kind, session)`` for in-window local turns.

    ``order`` preserves source-line order for events sharing a timestamp, so a
    start and a finish in the same second stay in the order the log wrote them.
    """
    events: list[tuple] = []
    for order, (_path, line) in enumerate(iter_proxy_log_lines(log_dir)):
        parsed = _classify(line)
        if parsed is None:
            continue
        timestamp, kind, session = parsed
        if timestamp < start or timestamp >= end:
            continue
        events.append((timestamp, order, kind, session))
    events.sort(key=lambda event: (event[0], event[1]))
    return events


def _returns(events: list[tuple]) -> list[Return]:
    """Pair each in-window local finish with the session's next local start."""
    starts_by_session: dict[str, list[dt.datetime]] = {}
    for timestamp, _order, kind, session in events:
        if kind == _START:
            starts_by_session.setdefault(session, []).append(timestamp)

    returns: list[Return] = []
    pending_finish: dict[str, dt.datetime] = {}
    start_index: dict[str, int] = {}
    for timestamp, _order, kind, session in events:
        if kind == _START:
            index = start_index.get(session, 0)
            start_index[session] = index + 1
            finish = pending_finish.pop(session, None)
            if finish is None:
                continue
            starts = starts_by_session.get(session, [])
            returns.append(
                Return(
                    session=session,
                    gap_seconds=(timestamp - finish).total_seconds(),
                    mid_task=index + 1 < len(starts),
                )
            )
        else:
            pending_finish[session] = timestamp
    return returns


def _pool_quiet_windows(
    events: list[tuple], end: dt.datetime
) -> list[float]:
    """Duration (seconds) of every pool-level quiet window inside the window."""
    windows: list[float] = []
    active: set[str] = set()
    quiet_since: dt.datetime | None = None
    for timestamp, _order, kind, session in events:
        if kind == _START:
            if quiet_since is not None:
                windows.append((timestamp - quiet_since).total_seconds())
                quiet_since = None
            active.add(session)
            continue
        if session in active:
            active.discard(session)
        if not active and quiet_since is None:
            # The last active local stream finished (or a turn whose start fell
            # outside the window finished): the pool is quiet from here.
            quiet_since = timestamp
    if quiet_since is not None:
        windows.append((end - quiet_since).total_seconds())
    return windows


def analyse(
    log_dir: Path,
    start: dt.datetime,
    end: dt.datetime,
    thresholds: list[int],
) -> dict:
    """Return the hazard table for ``[start, end)`` at *thresholds* seconds."""
    events = collect_events(log_dir, start, end)
    returns = _returns(events)
    pool_windows = _pool_quiet_windows(events, end)
    returning_sessions = {ret.session for ret in returns}

    rows = []
    for threshold in thresholds:
        still_quiet = [ret for ret in returns if ret.gap_seconds > threshold]
        mid_task = [ret for ret in still_quiet if ret.mid_task]
        pool_ge = [duration for duration in pool_windows if duration >= threshold]
        rows.append(
            HazardRow(
                threshold_s=threshold,
                still_quiet_count=len(still_quiet),
                still_quiet_share_pct=_share(len(still_quiet), len(returns)),
                mid_task_count=len(mid_task),
                mid_task_share_pct=_share(len(mid_task), len(still_quiet)),
                pool_quiet_windows_ge=len(pool_ge),
                pool_quiet_window_share_pct=_share(len(pool_ge), len(pool_windows)),
            ).as_dict()
        )

    return {
        "window": {"start": start.isoformat(sep=" "), "end": end.isoformat(sep=" ")},
        "thresholds_s": list(thresholds),
        "totals": {
            "returns": len(returns),
            "returning_sessions": len(returning_sessions),
            "pool_quiet_windows": len(pool_windows),
        },
        "hazard": rows,
    }


def _render(report: dict) -> str:
    window = report["window"]
    totals = report["totals"]
    lines = [
        "Downtime idle-gate hazard",
        "=" * 26,
        f"window          : {window['start']} -> {window['end']}",
        f"returns         : {totals['returns']} "
        f"(returning sessions: {totals['returning_sessions']})",
        f"pool quiet      : {totals['pool_quiet_windows']} windows",
        "",
        "| Threshold (s) | Still quiet (%) | Mid-task (%) | Pool quiet >= T (%) |",
        "|--------------:|----------------:|-------------:|--------------------:|",
    ]
    for row in report["hazard"]:
        lines.append(
            f"| {row['threshold_s']} | {row['still_quiet_share_pct']} "
            f"| {row['mid_task_share_pct']} "
            f"| {row['pool_quiet_window_share_pct']} |"
        )
    lines += [
        "",
        "Still quiet: share of returns whose return gap is strictly greater than",
        "the threshold. Mid-task: of those, the share whose session went on to a",
        "further local turn. Pool quiet: share of pool-level quiet windows at or",
        "above the threshold.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="idle_gate_hazard_analysis.py",
        description=(
            "Measure the downtime idle-gate hazard (share of returning "
            "interactive sessions still quiet at a threshold, share of those "
            "still mid-task, and the pool-level quiet-window share) over a "
            "proxy log window (WL-0MXNNWE9C005QDZO)."
        ),
        epilog=(
            "Example: idle_gate_hazard_analysis.py --start '2026-12-12 20:00:00' "
            "--end '2026-12-14 20:00:00' --json"
        ),
    )
    parser.add_argument("--log-dir", default="/var/log/llama-proxy")
    parser.add_argument(
        "--start",
        required=True,
        type=_parse_bound,
        help="inclusive window start (YYYY-MM-DD [HH:MM[:SS]])",
    )
    parser.add_argument(
        "--end",
        required=True,
        type=_parse_bound,
        help="exclusive window end (YYYY-MM-DD [HH:MM[:SS]])",
    )
    parser.add_argument(
        "--thresholds",
        type=_parse_thresholds,
        default=list(DEFAULT_THRESHOLDS),
        help=(
            "comma-separated thresholds in seconds (default "
            + ",".join(str(value) for value in DEFAULT_THRESHOLDS)
            + ")"
        ),
    )
    parser.add_argument(
        "--output", help="write the JSON report here"
    )
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)

    log_dir = Path(args.log_dir)
    if not log_dir.is_dir():
        print(f"error: no proxy logs at {log_dir}", file=sys.stderr)
        return 1
    report = analyse(log_dir, args.start, args.end, args.thresholds)
    empty = report["totals"]["returns"] == 0 and report["totals"]["pool_quiet_windows"] == 0
    if empty:
        print(
            f"error: no local stream activity in {args.start} .. {args.end} "
            "(rotated away?)",
            file=sys.stderr,
        )
    if args.output:
        Path(args.output).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else _render(report))
    return 1 if empty else 0


if __name__ == "__main__":
    sys.exit(main())
