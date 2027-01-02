#!/usr/bin/env python3
"""Measure same-session local re-POSTs after a ``prefill_eta_exceeded`` release.

LP-0MXQ2WU5H003BFA2 AC5: "No prefill_eta_exceeded release is followed by a
same-session local POST within 10 s in a post-change window."

Definitions (the contract the committed window record relies on)
----------------------------------------------------------------
* **Release** — a proxy log line ``lease_released … reason=prefill_eta_exceeded``
  (the no-progress watchdog abort of an accepted local dispatch).
* **Released request** — the prompt fingerprint the released dispatch was
  serving, read from the paired ``local_eviction_after_acceptance …
  reason=prefill_eta_exceeded … prompt_fp=<hex>`` line for the same session
  within 1 s of the release. A release with no paired fingerprint is counted
  ``unattributed`` — neither a silent pass nor a fabricated violation.
* **Same-request local re-POST (an AC5 violation)** — a
  ``local_dispatch_outcome … outcome=local_accepted`` line for the *same
  session* carrying the *same prompt_fp* strictly after the release and at most
  the re-POST window (default 10 s) later. That is the watchdog-released
  request being dispatched locally again.
* **New-request local accept (context, not a violation)** — a same-session
  ``local_accepted`` within the window whose ``prompt_fp`` differs from the
  released one: a newer turn issued after the aborted turn was served by the
  remote fallback, permitted by the prompt-scoped thrash cooldown (AC3).

A release whose dispatch carries the sweep's terminal marker
(``local_dispatch_watchdog_terminal … reason=prefill_eta_exceeded``) is
reported alongside as ``releases_with_terminal_marker``.

Usage::

    python3 proxy/scripts/measure_watchdog_terminal_window.py \\
        --log-dir /var/log/llama-proxy \\
        --start "2026-12-30 12:23:00" --end "2027-01-01 12:23:00" --json

Exit codes: 0 - report emitted (including a zero-release window); 2 - bad
arguments or no readable log file.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

DEFAULT_LOG_DIR = "/var/log/llama-proxy"
DEFAULT_LOG_GLOB = "proxy.log*"
DEFAULT_REPOST_WINDOW_SECONDS = 10.0
#: Tolerance for pairing a release with its own eviction/marker line.
EVENT_PAIR_TOLERANCE_SECONDS = 1.0

_LINE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3}) - [A-Z]+ - "
)
_SESSION_RE = re.compile(r"session=(\S+)")
_FP_RE = re.compile(r"prompt_fp=([0-9a-f]+)")
_TURN_RE = re.compile(r"turn=(\S*)")


class WindowFileError(Exception):
    """A log file named for the measurement is missing or unreadable."""


def parse_timestamp(text: str) -> datetime:
    """Parse ``YYYY-MM-DD HH:MM:SS`` (UTC), the proxy log's timestamp format."""
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _iter_lines(paths):
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise WindowFileError(f"log file not found: {path}")
        try:
            with _open_text(path) as handle:
                yield from handle
        except OSError as exc:  # unreadable / corrupt archive
            raise WindowFileError(f"cannot read log file {path}: {exc}") from exc


def _line_timestamp(line: str) -> datetime | None:
    match = _LINE_RE.match(line)
    if not match:
        return None
    try:
        base = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    return base + timedelta(milliseconds=int(match.group(2)))


def _iter_events(lines, start: datetime, end: datetime, repost_window_seconds: float):
    """Yield ``(kind, timestamp, session, fields)`` inside the scanned span.

    Releases are filtered to ``[start, end)``; marker/eviction pairing and the
    re-POST look-ahead reach slightly beyond the window edges so a release near
    ``end`` is still judged against its full re-POST window.
    """
    tolerance = timedelta(seconds=EVENT_PAIR_TOLERANCE_SECONDS)
    lookahead = timedelta(seconds=repost_window_seconds)
    scan_start = start - tolerance
    scan_end = end + lookahead + tolerance
    for line in lines:
        timestamp = _line_timestamp(line)
        if timestamp is None or timestamp < scan_start or timestamp > scan_end:
            continue
        session_match = _SESSION_RE.search(line)
        if not session_match:
            continue
        session = session_match.group(1)
        fp_match = _FP_RE.search(line)
        prompt_fp = fp_match.group(1) if fp_match else None
        turn_match = _TURN_RE.search(line)
        turn = turn_match.group(1) if turn_match else None
        if "lease_released" in line and "reason=prefill_eta_exceeded" in line:
            if start <= timestamp < end:
                yield "release", timestamp, session, {}
        elif (
            "local_eviction_after_acceptance" in line
            and "reason=prefill_eta_exceeded" in line
            and prompt_fp
        ):
            yield "eviction", timestamp, session, {"prompt_fp": prompt_fp}
        elif (
            "local_dispatch_watchdog_terminal" in line
            and "reason=prefill_eta_exceeded" in line
        ):
            yield "marker", timestamp, session, {}
        elif "local_dispatch_outcome" in line and "outcome=local_accepted" in line:
            yield "accept", timestamp, session, {"prompt_fp": prompt_fp, "turn": turn}


def analyse_lines(
    lines,
    start: datetime,
    end: datetime,
    *,
    repost_window_seconds: float = DEFAULT_REPOST_WINDOW_SECONDS,
) -> dict:
    """Build the AC5 measurement report from an iterable of proxy log lines."""
    releases: list[tuple[datetime, str]] = []
    evictions: dict[str, list[tuple[datetime, str]]] = {}
    markers: dict[str, list[datetime]] = {}
    accepts: dict[str, list[dict]] = {}

    for kind, timestamp, session, fields in _iter_events(
        lines, start, end, repost_window_seconds
    ):
        if kind == "release":
            releases.append((timestamp, session))
        elif kind == "eviction":
            evictions.setdefault(session, []).append((timestamp, fields["prompt_fp"]))
        elif kind == "marker":
            markers.setdefault(session, []).append(timestamp)
        elif kind == "accept":
            accepts.setdefault(session, []).append(
                {
                    "at": timestamp,
                    "prompt_fp": fields.get("prompt_fp"),
                    "turn": fields.get("turn"),
                }
            )

    tolerance = EVENT_PAIR_TOLERANCE_SECONDS

    def _paired(timestamp: datetime, candidates) -> object | None:
        best = None
        for candidate in candidates:
            gap = abs((candidate[0] - timestamp).total_seconds())
            if gap <= tolerance and (best is None or gap < best[0]):
                best = (gap, candidate[1])
        return best[1] if best is not None else None

    def _has_marker(timestamp: datetime, session: str) -> bool:
        return any(
            abs((moment - timestamp).total_seconds()) <= tolerance
            for moment in markers.get(session, [])
        )

    violations: list[dict] = []
    unattributed = 0
    marked = 0
    new_request_accepts = 0

    for released_at, session in releases:
        if _has_marker(released_at, session):
            marked += 1
        released_fp = _paired(released_at, evictions.get(session, []))
        in_window = [
            accept
            for accept in accepts.get(session, [])
            if 0 < (accept["at"] - released_at).total_seconds() <= repost_window_seconds
        ]
        if released_fp is None:
            if in_window:
                unattributed += 1
            continue
        same_request = [
            accept
            for accept in in_window
            if accept.get("prompt_fp") == released_fp
        ]
        if same_request:
            first = min(same_request, key=lambda accept: accept["at"])
            violations.append(
                {
                    "release_at": released_at.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                    "session": session,
                    "prompt_fp": released_fp,
                    "accepted_at": first["at"].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                    "gap_seconds": round(
                        (first["at"] - released_at).total_seconds(), 3
                    ),
                    "turn": first.get("turn"),
                }
            )
        elif in_window:
            new_request_accepts += 1

    return {
        "window": {
            "start": start.strftime("%Y-%m-%d %H:%M:%S"),
            "end": end.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": int((end - start).total_seconds()),
        },
        "repost_window_seconds": repost_window_seconds,
        "releases_total": len(releases),
        "releases_with_terminal_marker": marked,
        "releases_unattributed": unattributed,
        "same_request_repost_count": len(violations),
        "same_request_reposts": violations,
        "new_request_local_accepts": new_request_accepts,
        "zero_same_request_reposts": not violations,
    }


def _discover_logs(log_dir: str, log_glob: str, explicit) -> list[str]:
    if explicit:
        return list(explicit)
    directory = Path(log_dir)
    if not directory.is_dir():
        raise WindowFileError(f"log directory not found: {directory}")
    paths = sorted(
        str(path)
        for path in directory.glob(log_glob)
        if path.is_file() and not path.name.endswith(".jsonl")
    )
    if not paths:
        raise WindowFileError(
            f"no files match {log_glob!r} in {directory}"
        )
    return paths


def analyse_paths(
    paths,
    start: datetime,
    end: datetime,
    *,
    repost_window_seconds: float = DEFAULT_REPOST_WINDOW_SECONDS,
) -> dict:
    """Build the measurement report from log files (plain or ``.gz``)."""
    return analyse_lines(
        _iter_lines(paths),
        start,
        end,
        repost_window_seconds=repost_window_seconds,
    )


def _format_text(report: dict) -> str:
    window = report["window"]
    lines = [
        f"window: {window['start']} -> {window['end']} ({window['seconds']} s)",
        f"repost_window_seconds: {report['repost_window_seconds']:g}",
        f"releases_total: {report['releases_total']}",
        f"releases_with_terminal_marker: {report['releases_with_terminal_marker']}",
        f"releases_unattributed: {report['releases_unattributed']}",
        f"same_request_repost_count: {report['same_request_repost_count']}",
        f"new_request_local_accepts: {report['new_request_local_accepts']}",
        "zero_same_request_reposts: "
        + ("yes" if report["zero_same_request_reposts"] else "no"),
    ]
    for violation in report["same_request_reposts"]:
        lines.append(
            "  violation: release_at={release_at} session={session} "
            "prompt_fp={prompt_fp} accepted_at={accepted_at} gap_s={gap_seconds} "
            "turn={turn}".format(**violation)
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Measure same-session local re-POSTs within a post-release window "
            "after prefill_eta_exceeded watchdog releases (LP-0MXQ2WU5H003BFA2 AC5)."
        )
    )
    parser.add_argument(
        "--log-dir",
        default=DEFAULT_LOG_DIR,
        help=f"proxy log directory (default {DEFAULT_LOG_DIR})",
    )
    parser.add_argument(
        "--log-glob",
        default=DEFAULT_LOG_GLOB,
        help=f"file glob inside --log-dir (default {DEFAULT_LOG_GLOB})",
    )
    parser.add_argument(
        "--log",
        action="append",
        default=[],
        help="explicit log file (repeatable); replaces --log-dir/--log-glob",
    )
    parser.add_argument(
        "--start", required=True, help="window start, 'YYYY-MM-DD HH:MM:SS' (UTC)"
    )
    parser.add_argument(
        "--end", required=True, help="window end, 'YYYY-MM-DD HH:MM:SS' (UTC, exclusive)"
    )
    parser.add_argument(
        "--repost-window-seconds",
        type=float,
        default=DEFAULT_REPOST_WINDOW_SECONDS,
        help=(
            "seconds after a release within which a same-request local accept is "
            f"a violation (default {DEFAULT_REPOST_WINDOW_SECONDS:g})"
        ),
    )
    parser.add_argument("--json", action="store_true", help="emit the JSON report")
    args = parser.parse_args(argv)

    try:
        start = parse_timestamp(args.start)
        end = parse_timestamp(args.end)
    except ValueError:
        print("Error: --start/--end must be 'YYYY-MM-DD HH:MM:SS'", file=sys.stderr)
        return 2
    if end <= start:
        print("Error: --end must be after --start", file=sys.stderr)
        return 2
    if args.repost_window_seconds <= 0:
        print("Error: --repost-window-seconds must be positive", file=sys.stderr)
        return 2

    try:
        paths = _discover_logs(args.log_dir, args.log_glob, args.log)
        report = analyse_paths(
            paths,
            start,
            end,
            repost_window_seconds=args.repost_window_seconds,
        )
    except WindowFileError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    report["files_read"] = len(paths)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_text(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
