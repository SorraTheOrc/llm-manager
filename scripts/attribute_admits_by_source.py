#!/usr/bin/env python3
"""Attribute residency admits to their ladder rung and judge each rung's soundness.

LP-0MXKDLVCA008GFJ9. In the 2026-12-11/12 window **93 % of admissions came from
``session_slot``** — the rung that admits on *ownership only* (``n_past_actual=none``,
no measurement), while the credited rungs (2b/2c) accounted for 86 of 1 316. The
question is whether that is sound local serving or unpriced GPU work.

Two readings are distinguished by data, not opinion:

1. **benign** — ownership-only admits realise reuse as well as credited ones,
   because the dispatcher restores the session's own snapshot before serving;
2. **unpriced risk** — ownership-only admits do not realise reuse, or are evicted
   at the prefill deadline more often, so local serving was granted on no evidence.

The join is **time ordered** per session (nearest preceding admission within a
lookback), for the reason recorded in
``docs/dev/prefill-eta-eviction-attribution.md``: a session-to-session join
without ordering attributes events that happened *before* an admission to it.

Usage:
  ./scripts/attribute_admits_by_source.py                  # since last restart
  ./scripts/attribute_admits_by_source.py --hours 6
  ./scripts/attribute_admits_by_source.py --json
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
_KV_RE = re.compile(r"\b([a-z_0-9]+)=([^\s,]+)")

#: How far back an admission may be and still be treated as the cause of a
#: dispatch or eviction. A dispatch follows its decision within seconds; ten
#: minutes covers a queued request without crossing into unrelated history.
LOOKBACK_S = 600

NO_ADMIT = "no_admit"


def _ts(line: str) -> dt.datetime | None:
    m = _TS_RE.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _kv(line: str) -> dict[str, str]:
    return dict(_KV_RE.findall(line))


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


def _pct(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def collect(log_dir: Path, since: dt.datetime, until: dt.datetime) -> dict:
    admits: dict[str, list[tuple[dt.datetime, str]]] = defaultdict(list)
    measured_dispatches: list[tuple[dt.datetime, str, float]] = []
    dispatched_any: list[str] = []
    evictions: list[tuple[dt.datetime, str, float]] = []
    admit_rows: Counter[str] = Counter()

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
                kv = _kv(line)
                session = kv.get("session")
                if not session:
                    continue
                if "routing_resident_prefix" in line:
                    if kv.get("decision") == "admit":
                        source = kv.get("residency_source") or "unknown"
                        admits[session].append((stamp, source))
                        admit_rows[source] += 1
                    continue
                if "dispatch_first_byte_ms" in line:
                    dispatched_any.append(session)
                    # ``cached_ratio`` here is the ratio the dispatch was PRICED
                    # at unless the basis says measured; only evidence counts.
                    if kv.get("cache_ratio_basis") == "measured":
                        try:
                            ratio = float(kv.get("cached_ratio", "0"))
                        except ValueError:
                            continue
                        measured_dispatches.append((stamp, session, ratio))
                    continue
                if "lease_released" in line and kv.get("reason") == "prefill_eta_exceeded":
                    try:
                        elapsed = float(kv.get("elapsed_s", "0") or 0.0)
                    except ValueError:
                        elapsed = 0.0
                    evictions.append((stamp, session, elapsed))

    def admitting_source(stamp: dt.datetime, session: str) -> str:
        prior = [
            (t, s)
            for t, s in admits.get(session, [])
            if 0 <= (stamp - t).total_seconds() <= LOOKBACK_S
        ]
        return max(prior)[1] if prior else NO_ADMIT

    reuse: dict[str, list[float]] = defaultdict(list)
    for stamp, session, ratio in measured_dispatches:
        reuse[admitting_source(stamp, session)].append(ratio)

    evicted: Counter[str] = Counter()
    evicted_sessions: dict[str, set[str]] = defaultdict(set)
    evicted_cost: dict[str, float] = defaultdict(float)
    for stamp, session, elapsed in evictions:
        src = admitting_source(stamp, session)
        evicted[src] += 1
        evicted_sessions[src].add(session)
        evicted_cost[src] += elapsed

    per_source: dict[str, dict] = {}
    for source, count in admit_rows.most_common():
        ratios = reuse.get(source, [])
        n_admit_sessions = len(
            {sess for sess, rows in admits.items()
             if any(src == source for _, src in rows)}
        )
        per_source[source] = {
            "admits": count,
            # Event-weighted count and the sessions behind it: one long session
            # produces dozens of admit decisions, so ``admits`` alone overstates
            # how many sessions were admitted (LP-0MXKQ4L3K008FM9I).
            "admit_sessions": len(
                {sess for sess, rows in admits.items()
                 if any(src == source for _, src in rows)}
            ),
            "measured_dispatches": len(ratios),
            "reuse_p50": _median(ratios),
            "reuse_share_gt_0_5": _pct(
                sum(1 for r in ratios if r > 0.5) / len(ratios) if ratios else None
            ),
            "evictions": evicted.get(source, 0),
            # AC2: eviction rate per admitted session and the discarded prefill
            # cost (summed lease elapsed_s) for this admit source.
            "eviction_rate_per_admit_session": (
                _pct(len(evicted_sessions.get(source, set())) / n_admit_sessions)
                if n_admit_sessions
                else None
            ),
            "prefill_cost_s": round(evicted_cost.get(source, 0.0), 1),
        }
    for source in (NO_ADMIT,):
        if source in reuse or source in evicted:
            ratios = reuse.get(source, [])
            per_source[source] = {
                "admits": 0,
                "admit_sessions": 0,
                "measured_dispatches": len(ratios),
                "reuse_p50": _median(ratios),
                "reuse_share_gt_0_5": _pct(
                    sum(1 for r in ratios if r > 0.5) / len(ratios) if ratios else None
                ),
                "evictions": evicted.get(source, 0),
            }

    # ADMIT != SERVED. A decision repeats for every request of a session, and an
    # admission does not guarantee the request is dispatched locally (it may be
    # overridden, queued out, or answered remotely). The conversion rate is the
    # figure that says whether an admit rate describes local serving at all.
    # Any local dispatch counts towards "served", not only measured-basis ones:
    # a session that was dispatched at all was served locally, whatever the
    # provenance of its reuse figure.
    dispatched_sessions = set(dispatched_any)
    admit_sessions = set(admits)
    served = {s for s in admit_sessions if s in dispatched_sessions}
    conversion = {
        "admit_sessions": len(admit_sessions),
        "sessions_with_any_dispatch": len(served),
        "admit_session_dispatch_rate": _pct(
            len(served) / len(admit_sessions) if admit_sessions else None
        ),
        "measured_dispatches": len(measured_dispatches),
        "dispatches_per_admit": _pct(
            len(measured_dispatches) / sum(admit_rows.values())
            if admit_rows
            else None
        ),
    }

    return {
        "conversion": conversion,
        "window_start": since.strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": until.strftime("%Y-%m-%d %H:%M:%S"),
        "admits": sum(admit_rows.values()),
        "measured_dispatches": len(measured_dispatches),
        "evictions": len(evictions),
        "per_source": per_source,
        "lookback_s": LOOKBACK_S,
    }


#: Below this many measured dispatches, no per-source reuse comparison is
#: meaningful: single-digit samples invite a conclusion the data cannot carry.
MIN_MEASURED = 30


def verdict(result: dict) -> str:
    """Which reading does the data support — or can it not decide yet?"""
    per = result.get("per_source") or {}
    measured = result.get("measured_dispatches") or 0
    owner = per.get("session_slot") or {}
    credited = [
        v for k, v in per.items() if k not in ("session_slot", NO_ADMIT) and v["admits"]
    ]

    conv = result.get("conversion") or {}
    conv_note = ""
    if conv.get("admit_session_dispatch_rate") is not None:
        conv_note = (
            f" Note that {conv['admit_sessions']} admitted sessions produced "
            f"{conv['measured_dispatches']} measured dispatches and "
            f"{conv['sessions_with_any_dispatch']} of {conv['admit_sessions']} "
            "admitted sessions dispatched locally "
            f"({conv['admit_session_dispatch_rate']:.0%} of admitted sessions were "
            "ever dispatched locally), so the admit count is not a serving count."
        )

    if measured < MIN_MEASURED or not owner.get("measured_dispatches"):
        return (
            f"Undecidable from this window: only {measured} measured dispatches "
            f"({owner.get('measured_dispatches', 0)} attributable to a session_slot "
            f"admit), below the {MIN_MEASURED} needed to compare rungs. "
            f"Ownership-only admits are {owner.get('admits', 0)} of "
            f"{result.get('admits')}; whether they realise reuse is not yet measured."
            + conv_note
        )

    owner_p50 = owner.get("reuse_p50")
    credited_p50s = [c["reuse_p50"] for c in credited if c.get("reuse_p50") is not None]
    if owner_p50 is None or not credited_p50s:
        return (
            "Undecidable: a reuse figure exists for only one rung, so no comparison "
            "between ownership-only and credited admission is possible."
        )
    best_credited = max(credited_p50s)
    if owner_p50 >= best_credited - 0.05:
        return (
            f"Reading 1 (benign): ownership-only admits realise reuse at p50 "
            f"{owner_p50:.2f}, against {best_credited:.2f} for the best credited rung — "
            "the dispatcher restores the session's own snapshot, so admitting on "
            "ownership is a sound proxy and the credited rungs are redundant in practice."
        )
    return (
        f"Reading 2 (unpriced risk): ownership-only admits realise reuse at p50 "
        f"{owner_p50:.2f} against {best_credited:.2f} for the best credited rung — "
        "local serving is being granted without a measurement that holds up."
    )


def render_markdown(result: dict) -> str:
    lines = [
        "# Residency admits by ladder rung",
        "",
        f"{result['admits']} admits, {result['measured_dispatches']} measured "
        f"dispatches, {result['evictions']} prefill-ETA evictions "
        f"({result['window_start']} → {result['window_end']}).",
        "",
        "Rates below are **event-weighted**; the session column beside each is the "
        "honest denominator (LP-0MXKQ4L3K008FM9I).",
        "",
        "| rung | admits (events) | admit sessions | measured dispatches | reuse p50 | share > 0.5 | evictions | eviction rate/session | prefill cost s |",
        "|---|---|---|---|---|---|---|",
    ]
    for source, row in (result.get("per_source") or {}).items():
        lines.append(
            f"| {source} | {row['admits']} | {row.get('admit_sessions', 0)} | "
            f"{row['measured_dispatches']} | "
            f"{_fmt(row['reuse_p50'])} | {_fmt(row['reuse_share_gt_0_5'])} | "
            f"{row['evictions']} | {_fmt(row.get('eviction_rate_per_admit_session'))} | "
            f"{row.get('prefill_cost_s', 0.0)} |"
        )
    conv = result.get("conversion") or {}
    if conv:
        lines.append("")
        lines.append(
            f"**Admit ≠ served:** {conv['admit_sessions']} admitted sessions, "
            f"{conv['measured_dispatches']} measured dispatches "
            f"({_fmt(conv['admit_session_dispatch_rate'], 2)} of admitted sessions "
            "were ever dispatched locally, by any dispatch)."
        )
    lines.append("")
    lines.append(verdict(result))
    lines.append("")
    lines.append(
        "Reuse is taken from `cache_ratio_basis=measured` dispatches only; the "
        "priced ratios are predictions and are excluded. Attribution is "
        f"time ordered with a {result['lookback_s']} s lookback."
    )
    return "\n".join(lines)


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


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
    until = (
        dt.datetime.strptime(args.until, "%Y-%m-%d %H:%M:%S") if args.until else now
    )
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
