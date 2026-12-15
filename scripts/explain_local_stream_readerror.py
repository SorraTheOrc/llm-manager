#!/usr/bin/env python3
"""Classify local-stream ``ReadError`` failures by the event that preceded them.

`LP-0MX5CN15F003KJUR` AC1. The intake measured that ~10 % of local turns end in a
client-visible ``ReadError`` and that **99 %** of those follow a proxy-side
prefill-ETA lease release within milliseconds. This tool re-derives that join on
any 24 h proxy-log window and prints, per local ``ReadError``, the preceding event
and its class, so the attribution is reproducible rather than remembered.

Classes (closed vocabulary):

| class | preceding event |
|---|---|
| `prefill_eta_exceeded` | `lease_released … reason=prefill_eta_exceeded` (or an eviction with that reason) in the same session within the join window |
| `prefill_deadline` | the same for `prefill_deadline` / `prefill_stalled` / `prefill_max_exceeded` |
| `other_release` | any other `lease_released`/`local_eviction` in the window |
| `backend_only` | no proxy release preceded it — a genuine backend/connection problem |

Usage:
  ./scripts/explain_local_stream_readerror.py --hours 24
  ./scripts/explain_local_stream_readerror.py --since "2026-12-15 00:00:00"
  ./scripts/explain_local_stream_readerror.py --hours 24 --json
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

#: How far back a release is allowed to be the cause. The intake observed the
#: release 1 ms before the ReadError; 3 s is generous enough for a log-timestamp
#: jitter and tight enough not to borrow a previous turn's release.
JOIN_WINDOW_SECONDS = 3.0

PREFILL_ETA_REASONS = frozenset({"prefill_eta_exceeded"})
PREFILL_BOUND_REASONS = frozenset(
    {"prefill_deadline", "prefill_stalled", "prefill_max_exceeded"}
)
#: Tenancy expiry is also a proxy-side lease release: measured 2026-12-15
#: (08:48 → 14:48) every one of 18 local ReadErrors followed a
#: `tenancy_lease_expired` release with a **0 ms** gap — the same shape as the
#: `prefill_eta_exceeded` cause the intake found, under a different reason.
TENANCY_REASONS = frozenset({"tenancy_lease_expired"})


def _ts(line: str) -> dt.datetime | None:
    m = _TS.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def classify(preceding_reason: str | None) -> str:
    if preceding_reason is None:
        return "backend_only"
    if preceding_reason in PREFILL_ETA_REASONS:
        return "prefill_eta_exceeded"
    if preceding_reason in PREFILL_BOUND_REASONS:
        return "prefill_deadline"
    if preceding_reason in TENANCY_REASONS:
        return "tenancy_lease_expired"
    return "other_release"


def collect(log_dir: Path, since: dt.datetime, until: dt.datetime) -> dict:
    """Scan the log once, joining each local ReadError to its preceding release."""
    releases: dict[str, list[tuple[dt.datetime, str]]] = collections.defaultdict(list)
    read_errors: list[tuple[str, dt.datetime]] = []
    local_turns = 0
    gaps_ms: list[float] = []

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
                if "Stream finished" in line and "provider=local" in line:
                    local_turns += 1
                if "Stream error" in line and "error=ReadError" in line:
                    s = _SESSION.search(line)
                    read_errors.append((s.group(1) if s else "?", stamp))
                    continue
                if "lease_released" in line or "local_eviction" in line:
                    s = _SESSION.search(line)
                    r = _REASON.search(line)
                    if s and r:
                        releases[s.group(1)].append((stamp, r.group(1)))

    for k in releases:
        releases[k].sort()

    classes: collections.Counter[str] = collections.Counter()
    per_reason: collections.Counter[str] = collections.Counter()
    rows = []
    for session, stamp in read_errors:
        best: tuple[dt.datetime, str] | None = None
        for when, reason in releases.get(session, ()):
            if when > stamp:
                break
            delta = (stamp - when).total_seconds()
            if delta <= JOIN_WINDOW_SECONDS:
                best = (when, reason)
        reason = best[1] if best else None
        klass = classify(reason)
        classes[klass] += 1
        if reason:
            per_reason[reason] += 1
        if best is not None:
            gaps_ms.append((stamp - best[0]).total_seconds() * 1000.0)
        rows.append({"session": session, "at": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                     "reason": reason, "class": klass})

    total = len(read_errors)
    return {
        "window_start": since.strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": until.strftime("%Y-%m-%d %H:%M:%S"),
        "local_turns": local_turns,
        "read_errors": total,
        "read_error_share": (total / local_turns) if local_turns else None,
        "classes": dict(classes),
        "reasons": dict(per_reason),
        "median_gap_ms": sorted(gaps_ms)[len(gaps_ms) // 2] if gaps_ms else None,
        "rows": rows[:50],
    }


def render(result: dict) -> str:
    share = result["read_error_share"]
    lines = [
        "# Local stream ReadError attribution",
        "",
        f"Window {result['window_start']} → {result['window_end']}",
        "",
        f"- local turns (`Stream finished … provider=local`): **{result['local_turns']}**",
        f"- local `Stream error … error=ReadError`: **{result['read_errors']}**"
        + (f" ({share:.1%} of local turns)" if share is not None else ""),
        f"- median gap, release → ReadError: "
        f"{'n/a' if result['median_gap_ms'] is None else f'{result['median_gap_ms']:.0f} ms'}",
        "",
        "| class | ReadErrors |",
        "|---|---|",
    ]
    for name in (
        "prefill_eta_exceeded",
        "prefill_deadline",
        "tenancy_lease_expired",
        "other_release",
        "backend_only",
    ):
        if name in result["classes"]:
            lines.append(f"| {name} | {result['classes'][name]} |")
    if result["reasons"]:
        lines += ["", "| preceding reason | ReadErrors |", "|---|---|"]
        for k, v in sorted(result["reasons"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {k} | {v} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    ap.add_argument("--hours", type=float, default=24.0)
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
