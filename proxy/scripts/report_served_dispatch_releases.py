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
import math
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

#: LP-0MXKM6FHG003LJK1 AC5: the "same-turn" window for an eviction cascade.
CASCADE_WINDOW_SECONDS = 60.0

#: Reasons that are the *same request's* invalidation release rather than an
#: unrelated abort: an invalidated session's eviction follows its own
#: ``lease_released reason=history_mismatch`` (or ``guardrail_*``) within
#: milliseconds, so on turn-less/legacy logs these are not retry cascades.
_INVALIDATION_REASONS = ("history_mismatch",)

#: Normal turn-end / lease-churn releases. A cascade predecessor must be a
#: release that *cut a turn short*: a completed turn's ordinary end release
#: (``virtual_slot_turn_end`` ...) followed by an unrelated eviction on a later
#: request is not an abort cascade.
_NON_ABORT_PREDECESSOR_REASONS = frozenset(
    {
        "virtual_slot_turn_end",
        "request_completed",
        "completed",
        "fairness_yield",
        "idle_timeout",
        "explicit_release",
    }
)


def _is_invalidation_reason(reason: str | None) -> bool:
    if not reason:
        return False
    return reason in _INVALIDATION_REASONS or reason.startswith("guardrail_")


def _percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile (deterministic, no interpolation)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return round(ordered[min(rank - 1, len(ordered) - 1)], 3)


def _cascade_report(log) -> dict:
    """Same-turn ``session_evicted`` cascades (LP-0MXKM6FHG003LJK1 AC5).

    A cascade is a ``lease_released … reason=session_evicted`` whose session
    had a release on an earlier turn within :data:`CASCADE_WINDOW_SECONDS`.
    The predecessor is the most recent non-``session_evicted`` release for the
    same session in that window. Two exclusions keep the definition honest:

    * a predecessor carrying the same ``turn=`` id as the eviction is the
      *same request's* invalidation release, not a retry;
    * on legacy logs without turn ids, the invalidation reasons
      (``history_mismatch`` / ``guardrail_*``) are excluded for the same
      reason — a genuine abort predecessor (``prefill_eta_exceeded``,
      ``decode_stalled`` ...) still pairs;
    * normal turn-end churn (:data:`_NON_ABORT_PREDECESSOR_REASONS`) is not
      an abort: a completed turn's release followed by a later eviction is not
      a cascade of that turn.

    Baseline re-derived on the 2026-12-12 10:36 → 16:06 window: 37 pairs of
    55 evictions (67 %), predecessor ``prefill_eta_exceeded`` 37 of 37, gap
    p50 2.1 s / p90 4.1 s / max 4.2 s, 22 sessions.
    """
    releases = sorted(log.lease_releases, key=lambda e: (e.ts, e.seq))
    evicted = [e for e in releases if e.reason == "session_evicted"]
    pairs: list[dict] = []
    gaps: list[float] = []
    predecessor_reasons: dict[str, int] = {}
    sessions_affected: set[str] = set()

    for event in evicted:
        candidates = [
            prior
            for prior in releases
            if prior.session == event.session
            and prior.reason != "session_evicted"
            and prior.reason not in _NON_ABORT_PREDECESSOR_REASONS
            and (prior.ts, prior.seq) < (event.ts, event.seq)
            and 0.0 <= (event.ts - prior.ts).total_seconds() <= CASCADE_WINDOW_SECONDS
        ]
        if not candidates:
            continue
        predecessor = max(candidates, key=lambda e: (e.ts, e.seq))
        if predecessor.turn and event.turn:
            if predecessor.turn == event.turn:
                continue
        elif _is_invalidation_reason(predecessor.reason):
            continue
        gap = round((event.ts - predecessor.ts).total_seconds(), 3)
        gaps.append(gap)
        predecessor_reasons[predecessor.reason] = (
            predecessor_reasons.get(predecessor.reason, 0) + 1
        )
        sessions_affected.add(event.session)
        pairs.append(
            {
                "ts": event.ts.isoformat(sep=" "),
                "session": event.session,
                "turn": event.turn,
                "predecessor_reason": predecessor.reason,
                "predecessor_ts": predecessor.ts.isoformat(sep=" "),
                "gap_s": gap,
            }
        )

    return {
        "window_seconds": CASCADE_WINDOW_SECONDS,
        "session_evicted_releases": len(evicted),
        "pairs": len(pairs),
        "share": round(len(pairs) / len(evicted), 4) if evicted else 0.0,
        "predecessor_reasons": predecessor_reasons,
        "gap_s": {
            "p50": _percentile(gaps, 50),
            "p90": _percentile(gaps, 90),
            "max": round(max(gaps), 3) if gaps else None,
        },
        "sessions_affected": len(sessions_affected),
        "events": pairs,
    }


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
    for event in log.stream_finishes:
        events.append((event.seq, "finish", event))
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

        if kind == "finish":
            # The turn's stream has completed; a *later* prefill-family release
            # on the session cannot describe this served turn (measured
            # 2026-12-27: prefill_queue_wait_exceeded 2,602.8 s after a finished
            # turn's first byte, elapsed_s absent). Non-prefill turn-end
            # releases below stay served as before.
            turn = turns.get(session)
            if turn is not None and (
                event.turn is None or turn.get("turn") in (None, event.turn)
            ):
                turn["finished_ts"] = stamp
            continue

        if kind == "release":
            reason = event.reason or "unknown"
            releases_total += 1
            releases_by_reason[reason] = releases_by_reason.get(reason, 0) + 1
            turn = turns.get(session) or {}
            first_byte = turn.get("first_byte")
            finished_ts = turn.get("finished_ts")
            delta = (
                (stamp - first_byte).total_seconds()
                if first_byte is not None and first_byte <= stamp
                else None
            )
            # A first byte cannot predate the dispatch's own start: when the
            # release carries elapsed_s, a delta larger than it (beyond a
            # small clock slack) proves the stamp belongs to another turn.
            if (
                delta is not None
                and event.elapsed_s is not None
                and delta > float(event.elapsed_s) + 0.5
            ):
                delta = None
            if (
                delta is not None
                and reason in PREFILL_REASONS
                and finished_ts is not None
                and finished_ts <= stamp
            ):
                delta = None
            if delta is not None:
                served_by_reason[reason] = served_by_reason.get(reason, 0) + 1
                served_events.append(
                    {
                        "ts": stamp.isoformat(sep=" "),
                        "session": session,
                        "turn": turn.get("turn"),
                        "reason": reason,
                        "first_byte_before_release_s": round(delta, 3),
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
            finished_ts = turn.get("finished_ts")
            # Same rule as the release split: a ReadError stamped after the
            # turn's stream finished cannot belong to that served turn.
            if (
                first_byte is not None
                and first_byte <= stamp
                and not (finished_ts is not None and finished_ts <= stamp)
            ):
                read_errors["served"] += 1
            else:
                read_errors["unserved"] += 1

    served_total = sum(served_by_reason.values())
    return {
        "files": [str(path) for path in paths],
        "lines": log.lines_in_window,
        "since": since.isoformat(sep=" ") if since else None,
        "until": until.isoformat(sep=" ") if until else None,
        "session_evicted_cascade": _cascade_report(log),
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
    cascade = report.get("session_evicted_cascade") or {}
    if cascade:
        out.append("")
        out.append(
            f"same-turn session_evicted cascades: {cascade['pairs']} of "
            f"{cascade['session_evicted_releases']} evictions "
            f"({cascade['share'] * 100:.1f} %, window "
            f"{cascade['window_seconds']:.0f} s)"
        )
        if cascade["predecessor_reasons"]:
            out.append(
                "  predecessor reasons: "
                + ", ".join(
                    f"{reason}={count}"
                    for reason, count in sorted(
                        cascade["predecessor_reasons"].items()
                    )
                )
            )
            gaps = cascade["gap_s"]
            out.append(
                f"  gap_s: p50={gaps['p50']} p90={gaps['p90']} max={gaps['max']}"
            )
            out.append(
                f"  sessions affected: {cascade['sessions_affected']}"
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
