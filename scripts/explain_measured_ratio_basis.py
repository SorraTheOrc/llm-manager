#!/usr/bin/env python3
"""Why does a dispatch carry no *measured* cache ratio?

LP-0MXKFVX4G007H15F. Every reuse question on this proxy — the predicted-0.9 vs
delivered-0.13 gap, the value of the credited rungs, whether ownership-only
admission is sound, whether an 8-slot design pays — needs dispatches whose
``cached_ratio`` is **evidence**. Measured share is the gate on all of them.

The line's own vocabulary says which it is:

    cache_ratio_basis = measured    → the ratio is evidence
                      = predicted   → a routing prediction, not a measurement
                      = unavailable → nothing measured, nothing predicted

The chain that produces ``measured`` is short and each link can fail:

1. ``local_measured_cache_abort_enabled`` must be on, so ``return_progress`` is
   injected upstream;
2. llama-server must emit ``prompt_progress`` events for the dispatch;
3. ``MeasuredPrefill.from_progress`` must accept them;
4. ``set_measured_prefill`` stores the latest per ``(model, session)``;
5. ``get_measured_prefill`` must still hold a record for that key **at line
   time** — the value is per session and is only as fresh as the session's last
   measured dispatch.

Link 5 is the interesting one: ``window_ratio_basis`` is resolved at *line* time
from a store keyed by session, so a session's first dispatch can never be
measured and every later dispatch depends on the previous one having captured.

Usage:
  ./scripts/explain_measured_ratio_basis.py                 # since last restart
  ./scripts/explain_measured_ratio_basis.py --hours 6
  ./scripts/explain_measured_ratio_basis.py --json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from lib.proxy_logs import discover_proxy_log_files, open_proxy_log_text  # noqa: E402

_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+")
_TS_KV = re.compile(r"\b([a-z_0-9]+)=([^\s,]+)")

BASES = ("measured", "predicted", "unavailable")


def _ts(line: str) -> dt.datetime | None:
    m = _TS_RE.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def latest_restart(log_dir: Path) -> dt.datetime | None:
    found: list[dt.datetime] = []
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


def collect(log_dir: Path, since: dt.datetime, until: dt.datetime) -> dict:
    overall: Counter[str] = Counter()
    hourly: dict[str, Counter[str]] = defaultdict(Counter)
    per_session: dict[str, Counter[str]] = defaultdict(Counter)
    first_dispatch: dict[str, str] = {}
    progress_events = 0
    unobservable = 0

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
                # Event names as they actually appear in the log
                # (`prefill_progress_measured` is the capture note; there is no
                # event literally called `prompt_progress`).
                if "prefill_progress_measured" in line:
                    progress_events += 1
                    continue
                if "prefill_progress_unobservable" in line:
                    unobservable += 1
                    continue
                if "dispatch_first_byte_ms" not in line:
                    continue
                kv = dict(_TS_KV.findall(line))
                basis = kv.get("cache_ratio_basis") or "none"
                overall[basis] += 1
                hourly[stamp.strftime("%Y-%m-%d %H")][basis] += 1
                session = kv.get("session") or "unknown"
                per_session[session][basis] += 1
                first_dispatch.setdefault(session, basis)

    total = sum(overall.values())
    measured = overall.get("measured", 0)

    # AC2: which basis explains the non-measured population, and is it a defect?
    # A session's FIRST dispatch can never be measured (no prior capture for that
    # session), so those are legitimate. Any *later* dispatch that is not measured
    # lost a measurement that should have been available.
    first_basis = Counter(first_dispatch.values())
    later = Counter()
    for session, counts in per_session.items():
        for basis, n in counts.items():
            n_later = n - (1 if first_dispatch.get(session) == basis else 0)
            if n_later > 0:
                later[basis] += n_later

    return {
        "window_start": since.strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": until.strftime("%Y-%m-%d %H:%M:%S"),
        "dispatches": total,
        "by_basis": dict(overall.most_common()),
        "measured_share": round(measured / total, 4) if total else None,
        "first_dispatch_by_session": dict(first_basis.most_common()),
        "later_dispatches_by_basis": dict(later.most_common()),
        "sessions": len(per_session),
        "sessions_with_any_measured": sum(
            1 for c in per_session.values() if c.get("measured")
        ),
        # Sessions behind each basis: a dispatch count is load, a session count
        # is how many sessions have (or lack) evidence (LP-0MXKQ4L3K008FM9I).
        "sessions_by_basis": {
            basis: sum(1 for c in per_session.values() if c.get(basis))
            for basis in BASES
        },
        "hourly": {
            hour: {
                "n": sum(c.values()),
                "measured_share": round(c.get("measured", 0) / sum(c.values()), 4),
                **dict(c),
            }
            for hour, c in sorted(hourly.items())
        },
        "prefill_progress_measured": progress_events,
        "prefill_progress_unobservable": unobservable,
    }


def verdict(result: dict) -> str:
    """Name the dominant cause of the non-measured population, with counts."""
    total = result["dispatches"]
    measured = (result["by_basis"] or {}).get("measured", 0)
    if not total:
        return "No dispatches in the window: nothing to explain."
    share = measured / total
    firsts = result["first_dispatch_by_session"]
    later = result["later_dispatches_by_basis"]
    first_non = sum(n for b, n in firsts.items() if b != "measured")
    later_non = sum(n for b, n in later.items() if b != "measured")

    if share >= 0.5:
        return (
            f"Measured basis is healthy: {measured} of {total} dispatches "
            f"({share:.0%}) carry evidence, so reuse questions are answerable in "
            "this window."
        )
    if later_non > first_non:
        cause = (
            f"{later_non} of {later_non + (later or {}).get('measured', 0)} "
            "later-than-first dispatches lost a measurement that the session's "
            "earlier dispatch should have supplied (link 5: the per-session store "
            "did not hold a record at line time)"
        )
    else:
        cause = (
            f"{first_non} of the non-measured dispatches are sessions' FIRST "
            "dispatch, where no prior capture can exist by construction — "
            "legitimate, not a defect"
        )
    cause = cause.rstrip(".") + "."
    if result.get("prefill_progress_measured"):
        cause += (
            f" {result['prefill_progress_measured']} `prefill_progress_measured` "
            "captures did occur, so the chain works; the gap is that a capture does "
            "not reach the line for every dispatch."
        )
    if result.get("prefill_progress_unobservable"):
        cause += (
            f" {result['prefill_progress_unobservable']} dispatches reported "
            "`prefill_progress_unobservable`."
        )
    cause = cause.rstrip()
    return (
        f"Measured basis is low: {measured} of {total} dispatches ({share:.0%}). "
        f"Dominant cause: {cause}"
    )


def render_markdown(result: dict) -> str:
    lines = [
        "# Measured cache-ratio basis",
        "",
        f"{result['dispatches']} dispatches over {result['sessions']} sessions "
        f"({result['window_start']} → {result['window_end']}).",
        "",
        "| basis | dispatches (events) | event share | sessions |",
        "|---|---|---|---|",
    ]
    total = result["dispatches"] or 1
    sessions_by_basis = result.get("sessions_by_basis") or {}
    lines[6:6] = []  # header adjustment is done below via the table header
    for basis, n in (result["by_basis"] or {}).items():
        lines.append(
            f"| {basis} | {n} | {n / total:.1%} | {sessions_by_basis.get(basis, 0)} |"
        )
    lines += [
        "",
        "| hour | dispatches | measured % |",
        "|---|---|---|",
    ]
    for hour, row in (result.get("hourly") or {}).items():
        lines.append(f"| {hour} | {row['n']} | {row['measured_share']:.0%} |")
    lines += [
        "",
        "**First dispatch per session (no prior capture possible):** "
        + ", ".join(f"{k}={v}" for k, v in (result["first_dispatch_by_session"] or {}).items()),
        "",
        "**Later dispatches (a measurement was possible):** "
        + ", ".join(f"{k}={v}" for k, v in (result["later_dispatches_by_basis"] or {}).items()),
        "",
        verdict(result),
        "",
        "A session's first dispatch can never be measured — the window ratio is "
        "resolved from a per-session store at line time. Only *later* dispatches "
        "that are non-measured count as lost evidence.",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    ap.add_argument("--since")
    ap.add_argument("--until")
    ap.add_argument("--hours", type=float)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if not discover_proxy_log_files(args.log_dir):
        print(f"no proxy logs under {args.log_dir}", file=sys.stderr)
        return 2

    now = dt.datetime.now().replace(microsecond=0)
    until = dt.datetime.strptime(args.until, "%Y-%m-%d %H:%M:%S") if args.until else now
    if args.hours:
        since = until - dt.timedelta(hours=args.hours)
    elif args.since:
        since = dt.datetime.strptime(args.since, "%Y-%m-%d %H:%M:%S")
    else:
        since = latest_restart(args.log_dir)
        if since is None:
            print("no restart attribution; pass --since or --hours", file=sys.stderr)
            return 2

    result = collect(args.log_dir, since, until)
    result["verdict"] = verdict(result)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(render_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
