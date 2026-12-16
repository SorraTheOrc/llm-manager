#!/usr/bin/env python3
"""Split ``lease_released`` events into *prefill* and *served* (decode) releases.

LP-0MXKAD9MS0001MOM AC5: the runaway-ETA cut (``reason=prefill_eta_exceeded``)
is a **prefill** bound, so it must only ever fire on a dispatch that has not
produced a client-visible byte. Re-deriving that split from the proxy log is the
only way to tell a genuine prefill abort from a decode abort — the eviction line
alone cannot distinguish them, which is how a mid-stream cut of a 24 t/s decode
was counted as a prefill problem.

Definition
----------

* **Local turn** — a ``Stream started: provider=local … turn=<id>`` line. It
  resets the session's first-byte stamp: a first byte belongs to the *turn* it
  was served for, never to the next one.
* **First byte** — a ``dispatch_first_byte_ms=…`` line for the same session
  while that turn is open (``mark_local_first_byte`` is stamped at that exact
  moment in ``router.py``).
* **Served release** — a ``lease_released … reason=<reason> session=<id>``
  whose session has an open turn with a first byte stamped **at or before** the
  release. ``first_byte_before_release_s`` is that delta; a post-first-byte
  ``prefill_*`` release is the defect this script measures.
* **ReadError** — a ``Stream error … error=ReadError`` line, split by the same
  served/unserved classification, because the measured regression
  (``LP-0MX5CN15F003KJUR``: 10.8 % of local turns unanswered) is downstream of
  the release.

LP-0MXBBYCR8005SCNH folded the original light parser into
:class:`analyse_prefill_deadline_residual.WindowLog` (AC2: one log grammar).
The report's output is unchanged; the events are replayed in source-line order
via each event's ``seq`` so ties and turn rollover behave exactly as before.

Usage
-----

    python3 proxy/scripts/report_served_dispatch_releases.py \
        /var/log/llama-proxy/proxy.log.2026-12-12_04 \
        /var/log/llama-proxy/proxy.log --json

``.gz`` siblings are read transparently. ``--since`` / ``--until`` accept
``YYYY-MM-DD HH:MM:SS`` (log-local) and filter per line, never per file, because
a rotated file routinely holds data past its encoded rotation time.

Baseline recorded on the work item (2026-12-12, 04:00 → 10:36, ~6.5 h): **6 of
6** ``prefill_eta_exceeded`` releases were post-first-byte and all six produced
a ``ReadError``. Post-fix the expected count is 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import analyse_prefill_deadline_residual as residual

#: The prefill-family reasons. A served (post-first-byte) release carrying one
#: of these is the defect: the bound prices a prefill that already finished.
PREFILL_REASONS = (
    "prefill_eta_exceeded",
    "prefill_stalled",
    "prefill_max_exceeded",
    "prefill_queue_wait_exceeded",
)


def analyse(paths: list[str], since: datetime | None = None,
            until: datetime | None = None) -> dict:
    """Return the served-vs-unserved split for *paths* (never raises)."""
    start = since if since is not None else datetime.min
    # ``--until`` is inclusive in this report; WindowLog windows are half-open.
    end = until + timedelta(microseconds=1) if until is not None else datetime.max
    lines = residual.read_log_lines([str(path) for path in paths])
    log = residual.parse_window(lines, start, end, deduplicate=False)

    events: list[tuple[int, str, object]] = []
    for event in log.local_stream_starts:
        events.append((event.seq, "start", event))
    for event in log.lease_releases:
        events.append((event.seq, "release", event))
    for event in log.first_bytes:
        if event.provider == "local":
            events.append((event.seq, "first_byte", event))
    for event in log.stream_errors:
        if event.error == "ReadError":
            events.append((event.seq, "read_error", event))
    events.sort(key=lambda item: item[0])

    # session -> {"first_byte": datetime | None, "turn": str | None}
    turns: dict[str, dict] = {}
    releases_total = 0
    releases_by_reason: dict[str, int] = {}
    served_by_reason: dict[str, int] = {}
    served_events: list[dict] = []
    read_errors = {"total": 0, "served": 0, "unserved": 0}

    for _seq, kind, event in events:
        session = event.session
        if session is None:
            continue
        stamp = event.ts

        if kind == "start":
            turns[session] = {
                "first_byte": None,
                "turn": event.turn,
            }
            continue

        if kind == "release":
            reason = event.reason or "unknown"
            releases_total += 1
            releases_by_reason[reason] = releases_by_reason.get(reason, 0) + 1
            turn = turns.get(session) or {}
            first_byte = turn.get("first_byte")
            if first_byte is not None and first_byte <= stamp:
                served_by_reason[reason] = served_by_reason.get(reason, 0) + 1
                served_events.append(
                    {
                        "ts": stamp.isoformat(sep=" "),
                        "session": session,
                        "turn": turn.get("turn"),
                        "reason": reason,
                        "first_byte_before_release_s": round(
                            (stamp - first_byte).total_seconds(), 3
                        ),
                        "elapsed_s": event.elapsed_s,
                        "stalled_for_s": event.stalled_for_s,
                    }
                )
            continue

        if kind == "first_byte":
            turn = turns.setdefault(session, {"first_byte": None, "turn": None})
            turn["first_byte"] = stamp
            continue

        if kind == "read_error":
            read_errors["total"] += 1
            turn = turns.get(session) or {}
            first_byte = turn.get("first_byte")
            if first_byte is not None and first_byte <= stamp:
                read_errors["served"] += 1
            else:
                read_errors["unserved"] += 1

    served_total = sum(served_by_reason.values())
    return {
        "files": [str(path) for path in paths],
        "lines": log.lines_in_window,
        "since": since.isoformat(sep=" ") if since else None,
        "until": until.isoformat(sep=" ") if until else None,
        "lease_releases": {
            "total": releases_total,
            "by_reason": releases_by_reason,
            "served": {
                "total": served_total,
                "by_reason": served_by_reason,
                "share": round(served_total / releases_total, 4) if releases_total else 0.0,
                "prefill_family": sum(
                    count
                    for reason, count in served_by_reason.items()
                    if reason in PREFILL_REASONS
                ),
            },
            "events": served_events,
        },
        "read_errors": {
            **read_errors,
            "served_share": (
                round(read_errors["served"] / read_errors["total"], 4)
                if read_errors["total"]
                else 0.0
            ),
        },
    }


def _parse_stamp(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def render(report: dict) -> str:
    releases = report["lease_releases"]
    served = releases["served"]
    read_errors = report["read_errors"]
    out = [
        f"files: {', '.join(report['files'])}",
        f"window: {report['since'] or 'start'} → {report['until'] or 'end'} "
        f"({report['lines']} timestamped lines)",
        "",
        f"lease releases: {releases['total']}",
    ]
    for reason, count in sorted(releases["by_reason"].items()):
        post = served["by_reason"].get(reason, 0)
        out.append(f"  {reason:32} {count:5}   post-first-byte: {post}")
    out.append(
        f"post-first-byte releases: {served['total']} "
        f"({served['share'] * 100:.1f} % of all releases; "
        f"prefill-family: {served['prefill_family']})"
    )
    out.append("")
    out.append(
        f"ReadError streams: {read_errors['total']} "
        f"(served {read_errors['served']}, unserved {read_errors['unserved']})"
    )
    if releases["events"]:
        out.append("")
        out.append("post-first-byte releases:")
        for event in releases["events"]:
            out.append(
                f"  {event['ts']}  {event['session']:34} turn={event['turn']}"
                f"  reason={event['reason']}"
                f"  first-byte {event['first_byte_before_release_s']}s earlier"
                f"  elapsed={event['elapsed_s']}s"
            )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Split lease_released events into prefill and served (decode) "
            "releases (LP-0MXKAD9MS0001MOM AC5)."
        )
    )
    parser.add_argument(
        "logs",
        nargs="*",
        default=["/var/log/llama-proxy/proxy.log"],
        help="proxy log files (rotated siblings and .gz accepted)",
    )
    parser.add_argument("--since", help="window start, 'YYYY-MM-DD HH:MM:SS'")
    parser.add_argument("--until", help="window end, 'YYYY-MM-DD HH:MM:SS'")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    paths = [str(Path(p)) for p in (args.logs or ["/var/log/llama-proxy/proxy.log"])]
    report = analyse(paths, _parse_stamp(args.since), _parse_stamp(args.until))
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
