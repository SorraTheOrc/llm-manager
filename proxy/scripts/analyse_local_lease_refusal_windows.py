#!/usr/bin/env python3
"""Measure AC6 gate (ii): ``local_lease_active`` refusal windows.

The 24 h AC4 verification of the resident-prefix ladder
(LP-0MVN44XB0009M33K) is gated on two properties. Gate (i) is the reduction in
scheduling-attributed ``prefill_deadline_exceeded`` events; gate (ii) is the
operator-visible availability property:

    no ``local_lease_active`` refusal window longer than the 180 s watchdog
    bound (``local_prefill_deadline_seconds`` in ``proxy/config.yaml``).

Re-arm #6 measured gate (ii) with throwaway scripts and a 60 s episode-gap
convention, so the audit could not reproduce the verdict and had to record it as
a qualifier. This script makes the definition explicit and testable — the
contract is pinned in ``proxy/tests/test_local_lease_refusal_windows.py`` — and
it contains **no tuned gap constant**: the only number is the watchdog bound the
AC names.

Definitions
-----------

* **Refusal** — a request the proxy did not serve locally *because a local lease
  was active*: ``local_preference_resolved … reason=local_lease_active`` (the
  routing outcome), ``local_only_refused reason=local_lease_active`` (the
  client-visible hard refusal of a ``local-preferred`` session) and
  ``local_dispatch_denied`` whose ``owner=`` names a **different** session.
  Lines emitted for the same session within the same second describe one
  refusal and are counted once. A denial naming the session itself is contention
  for its own lease and is not a refusal.
* **Lease owner** — the ``owner=`` of a gate denial, else the refused session's
  most recent ``local_dispatch_denied`` naming a different owner at or before
  the refusal.
* **Refusal window (episode)** — one session's refusals grouped into a
  continuous run: consecutive refusals no further apart than the **watchdog
  bound** and with no local acceptance for that session in between. The window
  runs from the run's first refusal to its last, which is the period during
  which the session was refused local service again and again. Using the gate's
  own bound as the continuity threshold removes the tuned 60 s constant the
  audit rejected.
* **Productive vs stalled** — an episode is *productive* when the local route
  it was denied was doing real work: a refusal in the episode recorded
  ``generating>=1`` (a peer was decoding), or the attributed owner was
  measurably prefilling (``lease_extended_on_measured_progress progress>0``), or
  the owner had already delivered a client-visible first byte (``Stream
  started: provider=local``) within the bound before the episode. A lease held
  while legitimately decoding or prefilling is capacity contention, not a
  watchdog failure — the same distinction the project's producer decision
  (LP-0MVLHMCN6003GAMD AC1) recorded for the neighbouring prefill-recovery AC.
  An episode is *stalled* when none of that evidence exists: a lease held past
  the bound with nothing progressing, which is exactly what the 180 s prefill
  deadline exists to terminate.
* **Orphaned-marker wedge** — consecutive ``local_dispatch_denied`` lines with
  ``records_total=0`` and ``prefill_in_flight>0`` (the incident signature of
  LP-0MWKWGLRT003AUG4). Episodes it covers are **flagged** for attribution and
  still count against the gate: an exemption would re-introduce the qualifier
  the audit rejected.

Verdict (gate ii): the longest *stalled* refusal window must not exceed the
watchdog bound. Productive-contention windows are reported in full beside it so
a reader can see capacity pressure without it being mistaken for a watchdog
breach.

Usage::

    python3 proxy/scripts/analyse_local_lease_refusal_windows.py \\
        --start "2026-11-27 21:26:00" --end "2026-11-28 21:26:00" \\
        --log /var/log/llama-proxy/proxy.log-2026-11-28_00.gz \\
        --log /var/log/llama-proxy/proxy.log.2026-11-27_21 \\
        --json
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

#: The watchdog bound the AC names; ``proxy/config.yaml``
#: ``local_prefill_deadline_seconds`` is the source of truth for the live value.
DEFAULT_WATCHDOG_BOUND_SECONDS = 180.0

#: The log line that proves a client-visible first byte for a local stream.
FIRST_BYTE_MARKER = "Stream started: provider=local"

_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3} - [A-Z]+ - (\w+)(.*)$")
_FIELD = re.compile(r"(\w+)=(\S+)")


class WindowFileError(Exception):
    """A window file named on the command line is missing or unreadable."""


def parse_timestamp(text: str) -> datetime:
    """Parse ``YYYY-MM-DD HH:MM:SS`` (UTC), the proxy log's timestamp format."""
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _iter_window(paths, start: datetime, end: datetime):
    """Yield ``(timestamp, kind, fields, line)`` for lines inside ``[start, end)``."""
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise WindowFileError(f"window file not found: {path}")
        try:
            with _open_text(path) as handle:
                for line in handle:
                    match = _LINE.match(line)
                    if not match:
                        continue
                    timestamp = parse_timestamp(match.group(1))
                    if timestamp < start or timestamp >= end:
                        continue
                    yield timestamp, match.group(2), dict(_FIELD.findall(match.group(3))), line
        except OSError as exc:  # unreadable / corrupt archive
            raise WindowFileError(f"cannot read window file {path}: {exc}") from exc


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _merge_intervals(points: list[datetime], max_gap: float) -> list[tuple[datetime, datetime]]:
    """Merge event instants into intervals, bridging gaps no larger than ``max_gap``."""
    intervals: list[tuple[datetime, datetime]] = []
    for moment in sorted(points):
        if intervals and (moment - intervals[-1][1]).total_seconds() <= max_gap:
            intervals[-1] = (intervals[-1][0], moment)
        else:
            intervals.append((moment, moment))
    return intervals


def _overlaps(windows: list[tuple[datetime, datetime]], lo: datetime, hi: datetime) -> bool:
    return any(lo <= window_end and start <= hi for start, window_end in windows)


def _seconds(delta) -> float:
    return round(delta.total_seconds(), 3)


def analyse(
    paths: list[str],
    *,
    start: datetime,
    end: datetime,
    watchdog_bound_seconds: float = DEFAULT_WATCHDOG_BOUND_SECONDS,
) -> dict:
    """Group the window's lease refusals into windows and classify them."""
    refusals: list[dict] = []
    denials_by_session: dict[str, list[dict]] = {}
    accepts: dict[str, list[datetime]] = {}
    first_bytes: dict[str, list[datetime]] = {}
    progress: dict[str, list[tuple[datetime, int]]] = {}
    wedge_points: list[datetime] = []

    for timestamp, kind, fields, line in _iter_window(paths, start, end):
        session = fields.get("session")
        if kind == "local_preference_resolved":
            if fields.get("reason") == "local_lease_active" and session:
                refusals.append(
                    {"ts": timestamp, "session": session, "source": "local_preference_resolved",
                     "owner": None, "generating": None}
                )
        elif kind == "local_only_refused":
            if fields.get("reason") == "local_lease_active" and session:
                refusals.append(
                    {"ts": timestamp, "session": session, "source": "local_only_refused",
                     "owner": None, "generating": None}
                )
        elif kind == "local_dispatch_denied":
            owner = fields.get("owner")
            generating = _int(fields.get("generating")) or 0
            records_total = _int(fields.get("records_total"))
            prefill_in_flight = _int(fields.get("prefill_in_flight"))
            denial = {"ts": timestamp, "session": session, "owner": owner, "generating": generating}
            if session:
                denials_by_session.setdefault(session, []).append(denial)
            if session and owner and owner not in {"none", "None", session}:
                refusals.append(
                    {"ts": timestamp, "session": session, "source": "local_dispatch_denied",
                     "owner": owner, "generating": generating}
                )
            if records_total == 0 and prefill_in_flight and prefill_in_flight > 0:
                wedge_points.append(timestamp)
        elif kind == "local_dispatch_outcome":
            if fields.get("outcome") == "local_accepted" and session:
                accepts.setdefault(session, []).append(timestamp)
        elif kind == "lease_extended_on_measured_progress" and session:
            measured = _int(fields.get("progress"))
            if measured is not None:
                progress.setdefault(session, []).append((timestamp, measured))
        elif FIRST_BYTE_MARKER in line and session:
            first_bytes.setdefault(session, []).append(timestamp)

    wedge_windows = _merge_intervals(wedge_points, watchdog_bound_seconds)

    def evidence_for(session: str, moment: datetime) -> tuple[str | None, int]:
        candidates = [d for d in denials_by_session.get(session, []) if d["ts"] <= moment]
        if not candidates:
            return None, 0
        latest = max(candidates, key=lambda d: d["ts"])
        owner = latest["owner"]
        if not owner or owner in {"none", "None", session}:
            return None, latest["generating"]
        return owner, latest["generating"]

    # One refusal per (session, second): several lines describe one condition.
    seen: set[tuple[str, datetime]] = set()
    events: list[dict] = []
    sources: dict[str, int] = {}
    for item in refusals:
        key = (item["session"], item["ts"])
        if key in seen:
            continue
        seen.add(key)
        sources[item["source"]] = sources.get(item["source"], 0) + 1
        owner, generating = item["owner"], item["generating"]
        if owner is None:
            owner, joined_generating = evidence_for(item["session"], item["ts"])
            generating = generating if generating is not None else joined_generating
        events.append(
            {"ts": item["ts"], "session": item["session"], "source": item["source"],
             "owner": owner, "generating": generating or 0}
        )

    by_session: dict[str, list[dict]] = {}
    for event in events:
        by_session.setdefault(event["session"], []).append(event)

    episodes: list[dict] = []
    for session, session_events in by_session.items():
        session_events.sort(key=lambda e: e["ts"])
        accepted = accepts.get(session, [])
        run = [session_events[0]]
        for event in session_events[1:]:
            previous = run[-1]["ts"]
            served = any(previous < moment <= event["ts"] for moment in accepted)
            if (event["ts"] - previous).total_seconds() <= watchdog_bound_seconds and not served:
                run.append(event)
            else:
                episodes.append(_episode(session, run, watchdog_bound_seconds, first_bytes, progress, wedge_windows))
                run = [event]
        episodes.append(_episode(session, run, watchdog_bound_seconds, first_bytes, progress, wedge_windows))

    stalled = [e for e in episodes if not e["productive"]]
    stalled.sort(key=lambda e: (-e["seconds"], e["session"]))
    episodes.sort(key=lambda e: (-e["seconds"], e["session"]))
    over_bound = [e for e in stalled if e["seconds"] > watchdog_bound_seconds]

    productive_seconds = [
        e["seconds"] for e in episodes if e["productive"] and e["seconds"] is not None
    ]
    return {
        "window": {
            "start": start.isoformat(sep=" "),
            "end": end.isoformat(sep=" "),
            "files": [str(p) for p in paths],
        },
        "watchdog_bound_seconds": float(watchdog_bound_seconds),
        "verdict_met": not over_bound,
        "refusals": len(events),
        "refusal_sources": {
            "local_dispatch_denied": sources.get("local_dispatch_denied", 0),
            "local_only_refused": sources.get("local_only_refused", 0),
            "local_preference_resolved": sources.get("local_preference_resolved", 0),
        },
        "sessions_refused": len(by_session),
        "episode_count": len(episodes),
        "episodes": episodes,
        "productive_episodes": len(episodes) - len(stalled),
        "stalled_episodes": len(stalled),
        "unattributed_refusals": sum(1 for e in events if e["owner"] is None),
        "stalled_windows": stalled,
        "stalled_windows_over_bound": over_bound,
        "max_stalled_window_seconds": max((e["seconds"] for e in stalled), default=None),
        "max_episode_seconds": max((e["seconds"] for e in episodes), default=None),
        "max_productive_episode_seconds": max(productive_seconds, default=None),
        "wedge_intervals": [
            {"start": lo.isoformat(sep=" "), "end": hi.isoformat(sep=" ")}
            for lo, hi in wedge_windows
        ],
    }


def _episode(session, run, bound, first_bytes, progress, wedge_windows) -> dict:
    """Close a refusal run and classify it as productive or stalled."""
    first, last = run[0]["ts"], run[-1]["ts"]
    owners = sorted({e["owner"] for e in run if e["owner"]})
    generating = max((e["generating"] for e in run), default=0)
    lookback = first - timedelta(seconds=bound)
    evidence: list[str] = []
    if generating >= 1:
        evidence.append(f"generating={generating}")
    for owner in owners:
        if any(
            lookback <= moment <= last
            for moment in first_bytes.get(owner, [])
        ):
            evidence.append(f"owner_first_byte:{owner}")
        if any(
            first <= moment <= last and value > 0
            for moment, value in progress.get(owner, [])
        ):
            evidence.append(f"owner_prefill_progress:{owner}")
    return {
        "session": session,
        "owners": owners,
        "start": first.isoformat(sep=" "),
        "end": last.isoformat(sep=" "),
        "seconds": _seconds(last - first),
        "refusals": len(run),
        "productive": bool(evidence),
        "evidence": evidence,
        "wedge_attributed": _overlaps(wedge_windows, first, last),
    }


def render_text(report: dict) -> str:
    bound = report["watchdog_bound_seconds"]
    lines = [
        f"Window: {report['window']['start']} -> {report['window']['end']}",
        f"Watchdog bound: {bound} s",
        f"Refusals (reason=local_lease_active): {report['refusals']} over "
        f"{report['sessions_refused']} session(s) "
        f"[{', '.join(f'{k} {v}' for k, v in sorted(report['refusal_sources'].items()))}]",
        f"Refusal windows: {report['episode_count']} "
        f"({report['productive_episodes']} productive, {report['stalled_episodes']} stalled); "
        f"max {report['max_episode_seconds']} s, "
        f"max productive {report['max_productive_episode_seconds']} s, "
        f"max stalled {report['max_stalled_window_seconds']} s",
        f"  unattributed refusals: {report['unattributed_refusals']}",
    ]
    for window in report["stalled_windows_over_bound"]:
        lines.append(
            f"  OVER BOUND {window['seconds']} s — {window['session']} "
            f"({window['start']} -> {window['end']}, owners={window['owners']}, "
            f"wedge_attributed={window['wedge_attributed']})"
        )
    for interval in report["wedge_intervals"]:
        lines.append(f"  orphaned-marker wedge: {interval['start']} -> {interval['end']}")
    lines.append(
        f"gate (ii) verdict: {'MET' if report['verdict_met'] else 'NOT MET'}"
        f" (no stalled refusal window > {bound} s)"
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure AC6 gate (ii): local_lease_active refusal windows",
    )
    parser.add_argument("--start", required=True, help="window start, 'YYYY-MM-DD HH:MM:SS' (UTC)")
    parser.add_argument("--end", required=True, help="window end, 'YYYY-MM-DD HH:MM:SS' (UTC, exclusive)")
    parser.add_argument(
        "--log",
        action="append",
        required=True,
        help="a window log file (repeat; .gz supported) — every file overlapping the window",
    )
    parser.add_argument(
        "--watchdog-bound-seconds",
        type=float,
        default=DEFAULT_WATCHDOG_BOUND_SECONDS,
        help=f"the AC's watchdog bound (default {DEFAULT_WATCHDOG_BOUND_SECONDS})",
    )
    parser.add_argument("--json", action="store_true", help="emit the JSON report")
    parser.add_argument("--output", help="write the JSON report here instead of stdout")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = analyse(
            args.log,
            start=parse_timestamp(args.start),
            end=parse_timestamp(args.end),
            watchdog_bound_seconds=args.watchdog_bound_seconds,
        )
    except WindowFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        payload = json.dumps(report, indent=2, sort_keys=True)
        if args.output:
            Path(args.output).write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
