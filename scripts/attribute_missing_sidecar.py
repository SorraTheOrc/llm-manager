#!/usr/bin/env python3
"""Attribute ``slot_ratio_seed outcome=missing_sidecar`` lines to a write path.

LP-0MVVI8TEU006KTOZ. The 2026-10-29/30 post-fix window reported 605
``missing_sidecar`` seeds (snapshot present, no ``.ratio.json`` sidecar) and 0
``found``. To pin the writer side rather than guess, this script walks the
proxy logs for a window and, for every ``missing_sidecar`` seed, finds the most
recent successful slot save for that session and classifies it:

* ``eviction``  — ``slot_save session=P ... saved=True source=eviction``
* ``router``    — ``slot_save success session=P slot=N``
* ``no-save-in-window`` — no successful save for ``P`` inside the window

It also tallies the seed-outcome vocabulary, successful saves per path,
persistence skips (e.g. ``slot_busy``) and the per-session attribution. Log
files may be compressed (``.gz``); each file is read exactly once.

Since LP-0MXB3EHKJ004D3YL it additionally classifies each attributed
``missing_sidecar`` seed as **convertible** or **structurally unconvertible**
and projects the seed-hit rate the convertible buckets would deliver. The test
for convertible is explicit: the seed's attributed save had a trustworthy
cached-token count (or stored prefix) at save time, i.e. that save did not log
``slot_sidecar_write_skipped reason=no_trustworthy_count``. A seed whose save
skipped for lack of a count, or which has no successful save in the window, is
structurally unconvertible. The pre-existing output keys are unchanged so the
attribution stays comparable with earlier reports.

Sessions are logged truncated to 8 characters, so attribution is by that
prefix; collisions would only merge two sessions' saves, never invent one.

Usage:
  ./scripts/attribute_missing_sidecar.py \\
      --log-dir /var/log/llama-proxy \\
      --window '2026-10-29T12:58:32,2026-10-30T12:58:32'
  ./scripts/attribute_missing_sidecar.py --log-dir /var/log/llama-proxy \\
      --window '2026-10-29T12:58:32,2026-10-30T12:58:32' --json

Exit codes:
  0 - success (even when a window contains no samples)
  1 - log directory missing / unreadable / unexpected error
  2 - invalid arguments (bad window specification)
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

LINE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3}) - ")
SEED_RE = re.compile(r"slot_ratio_seed outcome=(\w+) session=(\S+)")
EVICT_RE = re.compile(
    r"slot_save session=(\S+) slot=(\S+) reason=(\S+) saved=(True|False) source=eviction"
)
ROUTER_RE = re.compile(r"slot_save success session=(\S+) slot=(\S+)")
SKIP_RE = re.compile(
    r"slot persistence skipped session=(\S+) slot=\S+ reason=(\S+)"
)
# The writer-side pairing skip (LP-0MVVX6RAR002QAUT): emitted immediately after
# a save that had no trustworthy cached-token count. The eviction form carries
# an extra ``pairing=`` field between ``source=`` and ``session=``, so allow it.
SIDECAR_SKIP_RE = re.compile(
    r"slot_sidecar_write_skipped reason=(\S+) source=(\S+).*?session=(\S+)"
)

CONVERTIBLE = "convertible"
UNCONVERTIBLE = "structurally_unconvertible"
# A skip line is logged in the same save call as the save line, so a tight
# pairing window attaches it to exactly that save and never to a later one.
SAVE_SKIP_PAIR_SECONDS = 5.0
STANDARD_BUCKETS = ("eviction", "router", "no-save-in-window")


def parse_ts(line: str) -> dt.datetime | None:
    """Return the line's timestamp (UTC) or ``None`` for an un-timestamped line."""
    match = LINE_RE.match(line)
    if not match:
        return None
    try:
        return dt.datetime.fromisoformat(
            f"{match.group(1)}.{match.group(2)}"
        ).replace(tzinfo=dt.UTC)
    except ValueError:
        return None


def parse_window(spec: str) -> tuple[dt.datetime, dt.datetime]:
    """Parse ``start,end`` (ISO-8601, ``Z``/offset optional) into two UTC times."""
    try:
        start_text, end_text = spec.split(",", 1)
    except ValueError as exc:
        raise ValueError(
            "window must be 'start,end' (e.g. '2026-10-29T12:58:32,2026-10-30T12:58:32')"
        ) from exc
    try:
        start = dt.datetime.fromisoformat(start_text.replace("Z", "+00:00"))
        end = dt.datetime.fromisoformat(end_text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"invalid window timestamp: {exc}") from exc
    if start.tzinfo is None:
        start = start.replace(tzinfo=dt.UTC)
    if end.tzinfo is None:
        end = end.replace(tzinfo=dt.UTC)
    if start >= end:
        raise ValueError("window start must be before window end")
    return start.astimezone(dt.UTC), end.astimezone(dt.UTC)


def iter_log_lines(log_dir: Path):
    """Yield every line from the proxy logs in *log_dir* (``.gz`` aware)."""
    for path in sorted(log_dir.glob("proxy.log*")):
        if not path.is_file():
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        try:
            with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
                yield from handle
        except OSError:
            continue


def analyse(log_dir: Path, start: dt.datetime, end: dt.datetime) -> dict:
    """Return the attribution report for ``[start, end]``."""
    seeds: list[tuple[dt.datetime, str, str]] = []
    saves: list[tuple[dt.datetime, str, str]] = []
    sidecar_skips: list[tuple[dt.datetime, str, str]] = []
    skips: Counter[str] = Counter()

    for line in iter_log_lines(log_dir):
        ts = parse_ts(line)
        if ts is None or ts < start or ts > end:
            continue
        if match := SEED_RE.search(line):
            seeds.append((ts, match.group(1), match.group(2)))
            continue
        if match := EVICT_RE.search(line):
            if match.group(4) == "True":
                saves.append((ts, match.group(1), "eviction"))
            else:
                skips["eviction_save_failed"] += 1
            continue
        if match := ROUTER_RE.search(line):
            saves.append((ts, match.group(1), "router"))
            continue
        if match := SIDECAR_SKIP_RE.search(line):
            if match.group(1) == "no_trustworthy_count":
                sidecar_skips.append((ts, match.group(3), match.group(2)))
            continue
        if match := SKIP_RE.search(line):
            skips[match.group(2)] += 1

    saves_by_session: dict[str, list[tuple[dt.datetime, str]]] = defaultdict(list)
    for ts, session, kind in saves:
        saves_by_session[session].append((ts, kind))
    for entries in saves_by_session.values():
        entries.sort()

    attribution: Counter[str] = Counter()
    per_session: dict[str, Counter[str]] = defaultdict(Counter)
    for ts, outcome, session in seeds:
        if outcome != "missing_sidecar":
            continue
        prior = [kind for (save_ts, kind) in saves_by_session.get(session, []) if save_ts <= ts]
        kind = prior[-1] if prior else "no-save-in-window"
        attribution[kind] += 1
        per_session[session][kind] += 1

    convertibility = _classify_convertibility(seeds, saves, sidecar_skips)
    seed_outcomes = dict(sorted(Counter(o for _, o, _ in seeds).items()))

    return {
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "seed_outcomes": seed_outcomes,
        "successful_saves": dict(sorted(Counter(k for _, _, k in saves).items())),
        "persistence_skips": dict(sorted(skips.items())),
        "missing_sidecar_seeds": sum(attribution.values()),
        "missing_sidecar_attribution": dict(sorted(attribution.items())),
        "distinct_missing_sidecar_sessions": len(per_session),
        "sessions": {
            session: dict(sorted(counts.items()))
            for session, counts in sorted(
                per_session.items(), key=lambda kv: -sum(kv[1].values())
            )
        },
        "missing_sidecar_convertibility": convertibility,
        "seed_hit_rate": _seed_hit_rate(
            seed_outcomes, convertibility["convertible"]
        ),
        "sidecar_write_skips": _sidecar_skip_evidence(sidecar_skips),
    }


def _pair_sidecar_skips(
    saves: list[tuple[dt.datetime, str, str]],
    sidecar_skips: list[tuple[dt.datetime, str, str]],
) -> set[int]:
    """Return the indices of saves that logged a no-count pairing skip.

    A ``slot_sidecar_write_skipped reason=no_trustworthy_count`` line is emitted
    in the same save call as the ``slot_save`` line, so each skip is attached to
    the latest preceding successful save of the same session and writer path
    within :data:`SAVE_SKIP_PAIR_SECONDS`. Anything looser risks borrowing a
    neighbouring save's skip and misclassifying a convertible seed.
    """
    saves_by_session: dict[str, list[tuple[dt.datetime, str, int]]] = defaultdict(list)
    for index, (ts, session, kind) in enumerate(saves):
        saves_by_session[session].append((ts, kind, index))
    for entries in saves_by_session.values():
        entries.sort()

    skipped: set[int] = set()
    for skip_ts, session, source in sidecar_skips:
        for save_ts, kind, index in reversed(saves_by_session.get(session, [])):
            if kind != source or save_ts > skip_ts:
                continue
            if (skip_ts - save_ts).total_seconds() <= SAVE_SKIP_PAIR_SECONDS:
                skipped.add(index)
            break
    return skipped


def _classify_convertibility(
    seeds: list[tuple[dt.datetime, str, str]],
    saves: list[tuple[dt.datetime, str, str]],
    sidecar_skips: list[tuple[dt.datetime, str, str]],
) -> dict:
    """Split the ``missing_sidecar`` seeds into convertible / unconvertible.

    The test for *convertible* is explicit: the seed's attributed save had a
    trustworthy cached-token count (or stored prefix) at save time, i.e. that
    save did **not** log ``slot_sidecar_write_skipped reason=no_trustworthy_count``.
    A seed is *structurally unconvertible* when its save skipped for lack of a
    count (never invent one) or when no successful save exists in the window to
    convert at all (``no-save-in-window``).
    """
    saves_by_session: dict[str, list[tuple[dt.datetime, str, int]]] = defaultdict(list)
    for index, (ts, session, kind) in enumerate(saves):
        saves_by_session[session].append((ts, kind, index))
    for entries in saves_by_session.values():
        entries.sort()
    skipped = _pair_sidecar_skips(saves, sidecar_skips)

    by_bucket: dict[str, dict[str, int]] = {
        bucket: {CONVERTIBLE: 0, UNCONVERTIBLE: 0} for bucket in STANDARD_BUCKETS
    }
    by_mechanism: Counter[str] = Counter()
    for ts, outcome, session in seeds:
        if outcome != "missing_sidecar":
            continue
        attributed: tuple[str, int] | None = None
        for save_ts, kind, index in saves_by_session.get(session, []):
            if save_ts <= ts:
                attributed = (kind, index)
            else:
                break
        if attributed is None:
            by_bucket["no-save-in-window"][UNCONVERTIBLE] += 1
            by_mechanism["no_save_in_window"] += 1
            continue
        kind, index = attributed
        if index in skipped:
            by_bucket[kind][UNCONVERTIBLE] += 1
            by_mechanism[
                "router_zero_token_fallback" if kind == "router"
                else f"{kind}_no_trustworthy_count"
            ] += 1
        else:
            by_bucket[kind][CONVERTIBLE] += 1
            by_mechanism[f"{kind}_pairing"] += 1

    return {
        CONVERTIBLE: sum(counts[CONVERTIBLE] for counts in by_bucket.values()),
        UNCONVERTIBLE: sum(counts[UNCONVERTIBLE] for counts in by_bucket.values()),
        "by_bucket": {
            bucket: dict(sorted(counts.items()))
            for bucket, counts in sorted(by_bucket.items())
        },
        "by_mechanism": dict(sorted(by_mechanism.items())),
    }


def _seed_hit_rate(seed_outcomes: dict[str, int], convertible: int) -> dict:
    """Project the post-change seed-hit rate the convertible buckets deliver.

    The denominator is every seed lookup in the window (the same definition as
    the 48 h 72.5 % baseline and the postfix 77.85 %), so the projection is
    directly comparable with the parent's ``>= 90 %`` bar.
    """
    lookups = sum(seed_outcomes.values())
    found = seed_outcomes.get("found", 0)
    target = 0.90
    hit_rate = found / lookups if lookups else 0.0
    projected = (found + convertible) / lookups if lookups else 0.0
    return {
        "window_seed_lookups": lookups,
        "found": found,
        "hit_rate": round(hit_rate, 6),
        "convertible_gain": convertible,
        "projected_hit_rate": round(projected, 6),
        "target": target,
        "shortfall_pp": round(max(0.0, (target - projected) * 100), 4),
    }


def _sidecar_skip_evidence(
    sidecar_skips: list[tuple[dt.datetime, str, str]],
) -> dict:
    """Summarise the no-trustworthy-count skips as joinable log evidence."""
    by_source: Counter[str] = Counter(source for _, _, source in sidecar_skips)
    by_session: dict[str, Counter[str]] = defaultdict(Counter)
    for _, session, source in sidecar_skips:
        by_session[session][source] += 1
    return {
        "by_source": dict(sorted(by_source.items())),
        "by_session": {
            session: dict(sorted(counts.items()))
            for session, counts in sorted(by_session.items())
        },
    }


def render_text(report: dict) -> str:
    """Render the report as a short human-readable summary."""
    lines = [
        f"window: {report['window']['start']} .. {report['window']['end']}",
        f"seed outcomes: {report['seed_outcomes']}",
        f"successful saves: {report['successful_saves']}",
        f"persistence skips: {report['persistence_skips']}",
        (
            "missing_sidecar attribution: "
            f"{report['missing_sidecar_attribution']} "
            f"(total {report['missing_sidecar_seeds']} across "
            f"{report['distinct_missing_sidecar_sessions']} sessions)"
        ),
        (
            "convertibility: "
            f"convertible={report['missing_sidecar_convertibility'][CONVERTIBLE]} "
            "structurally_unconvertible="
            f"{report['missing_sidecar_convertibility'][UNCONVERTIBLE]} "
            f"by_bucket={report['missing_sidecar_convertibility']['by_bucket']}"
        ),
        (
            "seed hit rate: "
            f"{report['seed_hit_rate']['found']}/"
            f"{report['seed_hit_rate']['window_seed_lookups']} = "
            f"{report['seed_hit_rate']['hit_rate']:.4f} -> projected "
            f"{report['seed_hit_rate']['projected_hit_rate']:.4f} "
            f"(target {report['seed_hit_rate']['target']:.2f})"
        ),
        "per-session attribution:",
    ]
    for session, counts in report["sessions"].items():
        total = sum(counts.values())
        lines.append(f"  {session}: total={total} {counts}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-dir", required=True, help="proxy log directory")
    parser.add_argument(
        "--window", required=True, help="start,end (ISO-8601; Z/offset optional)"
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    log_dir = Path(args.log_dir)
    if not log_dir.is_dir():
        print(f"error: log directory not found: {log_dir}", file=sys.stderr)
        return 1
    try:
        start, end = parse_window(args.window)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = analyse(log_dir, start, end)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
