#!/usr/bin/env python3
"""Residency effectiveness: does slot ownership actually deliver warm prefixes?

LP-0MXHML0OJ0045WL6. The item opened on a measured collapse — resident
admissions 13.6 % → **0 %** across the 2 × 327,680-token geometry, with 99.1 %
of unmeasured decisions reporting ``unavailable:no_slot``. Three hypotheses were
named and never adjudicated:

| id | hypothesis |
|---|---|
| H1 | **order of operations** — the residency decision runs before the session is assigned a slot, so ``no_slot`` is structural for the first decision of every turn |
| H2 | **long tenancy** — a long-lived session holds a slot, so another session's decision finds the pool exhausted |
| H3 | **no slot affinity** — a dispatch need not use the session's previous slot, so even a measured lookup reads ``n_past_actual=0`` |

This tool adjudicates them from logged evidence only. Each verdict is a stated
rule over counts, not an impression:

- **H1 accepted** when ``no_slot`` decisions are dominated by
  ``no_slot_cause=first_dispatch``; **refuted** when they are dominated by
  ``pool_exhausted`` (a pool someone else holds is not an ordering problem).
- **H2 accepted** when the ``pool_exhausted`` share of no-slot decisions is high
  **and** ownership is concentrated (few sessions hold the slots);
  **refuted** when no-slot decisions do not name a competing holder.
- **H3 accepted** when measured decisions read ``n_past_actual == 0`` in the
  majority; **refuted** when the median measured prefix is materially non-zero.

Usage:
  ./scripts/residency_effectiveness_verdict.py --hours 24
  ./scripts/residency_effectiveness_verdict.py --hours 3 --compare
  ./scripts/residency_effectiveness_verdict.py --hours 24 --json
  # a frozen baseline window, exactly as the item recorded it:
  ./scripts/residency_effectiveness_verdict.py --start "2026-12-10 10:21:29" \
      --until "2026-12-10 13:21:29"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from lib.proxy_logs import discover_proxy_log_files, open_proxy_log_text  # noqa: E402

_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_KV_RE = re.compile(r"\b([a-z_0-9]+)=([^\s]+)")

EVENT = "routing_resident_prefix"
ADMIT_DECISIONS = frozenset({"admit"})

#: The frozen pre-change baseline this item was opened against (2026-12-08 24 h).
BASELINE_ADMIT_SHARE = 0.136
#: The measured collapse (2026-12-10 3 h) that opened the item.
COLLAPSE_ADMIT_SHARE = 0.0


def _ts(line: str) -> dt.datetime | None:
    m = _TS_RE.match(line)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def collect(log_dir: Path, since: dt.datetime, until: dt.datetime) -> dict:
    decisions = 0
    admits = 0
    measurement: Counter[str] = Counter()
    no_slot_cause: Counter[str] = Counter()
    n_past: list[int] = []
    pinned: Counter[str] = Counter()
    owners: Counter[str] = Counter()
    sessions: set[str] = set()
    admit_sessions: set[str] = set()

    for path in discover_proxy_log_files(log_dir):
        try:
            fh = open_proxy_log_text(path)
        except OSError:
            continue
        with fh:
            for line in fh:
                if EVENT not in line:
                    continue
                stamp = _ts(line)
                if stamp is None or stamp < since or stamp > until:
                    continue
                fields = dict(_KV_RE.findall(line))
                decisions += 1
                decision = fields.get("decision", "")
                session = fields.get("session", "unknown")
                sessions.add(session)
                if decision in ADMIT_DECISIONS:
                    admits += 1
                    admit_sessions.add(session)
                measurement[fields.get("measurement", "unknown")] += 1
                if "no_slot_cause" in fields:
                    no_slot_cause[fields["no_slot_cause"]] += 1
                if fields.get("id_slot_pinned"):
                    pinned[fields["id_slot_pinned"]] += 1
                owner = fields.get("slot_owner_session")
                if owner and owner != "none":
                    owners[owner] += 1
                raw = fields.get("n_past_actual")
                if raw is not None and fields.get("measurement") == "measured":
                    try:
                        n_past.append(int(raw))
                    except ValueError:
                        pass

    no_slot_total = sum(
        v for k, v in measurement.items() if k.startswith("unavailable")
    )
    _causes = {
        "first_dispatch": no_slot_cause.get("first_dispatch", 0),
        "pool_exhausted": no_slot_cause.get("pool_exhausted", 0),
        "reassigned_in_turn": no_slot_cause.get("reassigned_in_turn", 0),
    }
    _other = sum(
        v for k, v in no_slot_cause.items() if k not in _causes
    )
    _causes["first_dispatch"] += _other
    _attributed = sum(_causes.values())
    no_slot_causes = _causes
    no_slot_cause_shares = (
        {k: (v / _attributed) for k, v in _causes.items()}
        if _attributed
        else {}
    )
    return {
        "window_start": since.strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": until.strftime("%Y-%m-%d %H:%M:%S"),
        "decisions": decisions,
        "admits": admits,
        "admit_share": (admits / decisions) if decisions else None,
        "decision_sessions": len(sessions),
        "admit_sessions": len(admit_sessions),
        "measurement": dict(measurement),
        "no_slot_total": no_slot_total,
        "no_slot_cause": dict(no_slot_cause),
        "no_slot_share": (no_slot_total / decisions) if decisions else None,
        # Per-cause counts and shares (LP-0MXHML0OJ0045WL6 AC1), the same
        # additive vocabulary the usage report exposes under
        # ``residency_effectiveness`` (`no_slot_causes`, `no_slot_cause_shares`,
        # `slot_pool_exhaustion_share` — reporting.py). Out-of-vocabulary
        # values normalise to `first_dispatch` so the vocabulary cannot widen
        # silently.
        "no_slot_causes": no_slot_causes,
        "no_slot_cause_shares": no_slot_cause_shares,
        "slot_pool_exhaustion_share": no_slot_cause_shares.get("pool_exhausted"),
        "measured_n_past": {
            "n": len(n_past),
            "zero": sum(1 for v in n_past if v == 0),
            "p50": statistics.median(n_past) if n_past else None,
            "max": max(n_past) if n_past else None,
        },
        "pinned": dict(pinned),
        "owners": dict(owners.most_common(10)),
        "owner_sessions": len(owners),
    }


def _share(part: int, whole: int) -> float | None:
    return (part / whole) if whole else None


def verdicts(result: dict) -> dict:
    """Adjudicate H1/H2/H3 from the counts, by the stated rules."""
    causes = result["no_slot_cause"]
    no_slot = sum(causes.values())
    first = causes.get("first_dispatch", 0)
    exhausted = causes.get("pool_exhausted", 0)
    measured = result["measured_n_past"]
    zero_share = _share(measured["zero"], measured["n"])

    # H1 — ordering: no_slot is dominated by the first dispatch of a turn.
    h1 = "accepted" if no_slot and first > exhausted else "refuted"
    # H2 — long tenancy: the pool is held by other sessions. The hypothesis names
    # a *long-lived* holder, so the verdict separates "one session monopolises"
    # (accepted) from "many sessions contend for the slots" (partial) — both make
    # the pool unavailable, and only the first is long tenancy.
    top_share = (
        max(result["owners"].values()) / sum(result["owners"].values())
        if result["owners"]
        else None
    )
    if not no_slot or exhausted < first:
        h2 = "refuted"
    elif top_share is not None and top_share >= 0.5:
        h2 = "accepted"
    else:
        h2 = "partial"
    # H3 — no affinity: measured lookups read zero.
    if measured["n"] == 0:
        h3 = "unmeasured"
    elif zero_share is not None and zero_share > 0.5:
        h3 = "accepted"
    else:
        h3 = "refuted"
    return {
        "H1_order_of_operations": {
            "verdict": h1,
            "evidence": {
                "no_slot_decisions": no_slot,
                "first_dispatch": first,
                "pool_exhausted": exhausted,
                "reassigned_in_turn": causes.get("reassigned_in_turn", 0),
            },
            "rule": "accepted when first_dispatch > pool_exhausted",
        },
        "H2_long_tenancy": {
            "verdict": h2,
            "evidence": {
                "pool_exhausted": exhausted,
                "owner_sessions": result["owner_sessions"],
                "top_owner_share": top_share,
            },
            "rule": (
                "accepted when pool_exhausted >= first_dispatch AND one session "
                "holds >=50 % of owner appearances; partial when the pool is "
                "unavailable but contended by many sessions"
            ),
        },
        "H3_no_slot_affinity": {
            "verdict": h3,
            "evidence": {
                "measured_decisions": measured["n"],
                "n_past_zero": measured["zero"],
                "n_past_p50": measured["p50"],
                "n_past_max": measured["max"],
                "zero_share": zero_share,
            },
            "rule": "accepted when >50 % of measured decisions read n_past_actual=0",
        },
    }


def render_markdown(result: dict) -> str:
    v = result["verdicts"]
    share = result["admit_share"]
    lines = [
        "# Residency effectiveness",
        "",
        f"Window {result['window_start']} → {result['window_end']}",
        "",
        f"- decisions **{result['decisions']}** in {result['decision_sessions']} sessions",
        f"- admits **{result['admits']}**"
        + (f" ({share:.1%})" if share is not None else "")
        + f" in {result['admit_sessions']} sessions",
        f"- baseline this item was opened against: {BASELINE_ADMIT_SHARE:.1%} (frozen),"
        f" collapse {COLLAPSE_ADMIT_SHARE:.1%}",
        f"- no-slot decisions {result['no_slot_total']}"
        + (
            f" ({result['no_slot_share']:.1%} of decisions)"
            if result["no_slot_share"] is not None
            else ""
        ),
        "",
        "| measurement | events |",
        "|---|---|",
    ]
    for key, count in sorted(result["measurement"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {key} | {count} |")
    lines += ["", "| no_slot_cause | events |", "|---|---|"]
    for key, count in sorted(result["no_slot_cause"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {key} | {count} |")
    m = result["measured_n_past"]
    lines += [
        "",
        f"Measured prefix on measured decisions: n={m['n']}, zero={m['zero']}, "
        f"p50={m['p50']}, max={m['max']}.",
        f"Pinned dispatches: {result['pinned'].get('true', 0)} of "
        f"{sum(result['pinned'].values())}.",
        "",
        "## Hypothesis verdicts",
        "",
        "| hypothesis | verdict | evidence |",
        "|---|---|---|",
    ]
    for name, payload in v.items():
        ev = ", ".join(f"{k}={val}" for k, val in payload["evidence"].items())
        lines.append(f"| {name} | **{payload['verdict']}** | {ev} |")
    lines.append("")
    lines.append(
        "Each verdict is the stated rule applied to the counts above, so a reader "
        "can re-derive it without trusting the tool's prose."
    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--start", help="window start (YYYY-MM-DD HH:MM:SS)")
    ap.add_argument("--until", help="window end (default: now)")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    now = (
        dt.datetime.strptime(args.until, "%Y-%m-%d %H:%M:%S")
        if args.until
        else dt.datetime.now().replace(microsecond=0)
    )
    since = (
        dt.datetime.strptime(args.start, "%Y-%m-%d %H:%M:%S")
        if args.start
        else now - dt.timedelta(hours=args.hours)
    )
    result = collect(args.log_dir, since, now)
    result["verdicts"] = verdicts(result)
    if args.compare:
        span = now - since
        prior = collect(args.log_dir, since - span, since)
        prior["verdicts"] = verdicts(prior)
        result["prior"] = prior

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(render_markdown(result))
        if args.compare:
            print("\n## Prior equal window\n")
            print(render_markdown(result["prior"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
