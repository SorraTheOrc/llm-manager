#!/usr/bin/env python3
"""Explain a change in snapshot-seed quality: writer, prefix, or arithmetic?

LP-0MXKOYZ6R0064VVF. After the 2026-12-12 restart the seed-found rate fell
(~73 % -> 32 %) and the credited ratio fell with it (0.90 -> 0.55). Three very
different causes produce that picture, and a single number cannot tell them
apart:

1. **writer** — snapshots are being saved without a sidecar, so a later seed
   legitimately reports ``missing_sidecar``;
2. **prefix** — sidecars exist but no longer prefix-match the incoming
   conversation (``prefix_mismatch`` / ``expired``);
3. **arithmetic** — the seed path credits ``cached_tokens / estimated_tokens``,
   so a **larger incoming prompt** lowers the ratio with nothing wrong at all.

The third is the trap: a doubling of prompt size halves the ratio and looks
exactly like a regression. This analyser reports all three side by side, plus the
first-dispatch/later-dispatch split (a session's first dispatch can never be
seeded, so a restart inflates the ``missing`` share by construction).

Usage:
  ./scripts/explain_seed_quality.py --hours 1
  ./scripts/explain_seed_quality.py --start '2026-12-12 16:44' --end '2026-12-12 17:44'
  ./scripts/explain_seed_quality.py --compare          # this window vs the prior equal one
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

#: Seed outcomes that mean "a snapshot was there but unusable" (writer/prefix),
#: as opposed to "no snapshot at all".
USABLE_CLASSES = ("found",)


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


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _ratio(found: int, total: int) -> float | None:
    return round(found / total, 4) if total else None


def collect(log_dir: Path, since: dt.datetime, until: dt.datetime) -> dict:
    outcomes: Counter[str] = Counter()
    first_outcomes: Counter[str] = Counter()
    later_outcomes: Counter[str] = Counter()
    found_ratios: list[float] = []
    found_ratios_first: list[float] = []
    found_ratios_later: list[float] = []
    estimates: list[float] = []
    seen_sessions: set[str] = set()
    sessions_by_outcome: dict[str, set[str]] = defaultdict(set)
    writer: Counter[str] = Counter()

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
                # ``slot_ratio_seed_capped`` is a different line (a cap applied,
                # not a seed outcome) and must never be counted as an unknown
                # seed (LP-0MX4UR1ET006Q4XF AC1).
                if "slot_ratio_seed " in line:
                    outcome = kv.get("outcome", "unknown")
                    session = kv.get("session", "unknown")
                    outcomes[outcome] += 1
                    sessions_by_outcome[outcome].add(session)
                    is_first = session not in seen_sessions
                    seen_sessions.add(session)
                    (first_outcomes if is_first else later_outcomes)[outcome] += 1
                    if outcome == "found":
                        try:
                            ratio = float(kv.get("cached_ratio", "0"))
                        except ValueError:
                            ratio = 0.0
                        found_ratios.append(ratio)
                        (found_ratios_first if is_first else found_ratios_later).append(ratio)
                elif "routing_check" in line:
                    try:
                        estimates.append(float(kv.get("estimated_tokens", "0")))
                    except ValueError:
                        pass
                elif "slot_sidecar_write_skipped" in line:
                    writer[f"skip:{kv.get('reason', '?')}"] += 1
                elif "slot_sidecar_write_failed" in line:
                    writer[f"fail:{kv.get('reason', '?')}"] += 1
                elif "slot_save success" in line:
                    writer["save_ok"] += 1
                elif "slot_save failed" in line:
                    writer["save_failed"] += 1

    total = sum(outcomes.values())
    found = outcomes.get("found", 0)
    return {
        "window_start": since.strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": until.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": total,
        # Unit note (LP-0MXKQ4L3K008FM9I): ``seeds`` is an EVENT count; the
        # distinct-session denominator is ``sessions`` beside it.
        "sessions": len(seen_sessions),
        "found": found,
        "found_rate": _ratio(found, total),
        "outcomes": dict(outcomes.most_common()),
        # Distinct sessions per outcome: one unpaired snapshot re-logs
        # missing_sidecar on every request from its session, so the event count
        # overstates the number of *affected sessions* by an order of magnitude.
        "sessions_by_outcome": {
            k: len(v) for k, v in sorted(sessions_by_outcome.items(), key=lambda kv: -len(kv[1]))
        },
        "first_dispatch": {
            "seeds": sum(first_outcomes.values()),
            "found": first_outcomes.get("found", 0),
            "found_rate": _ratio(first_outcomes.get("found", 0), sum(first_outcomes.values())),
            "ratio_p50": _median(found_ratios_first),
        },
        "later_dispatch": {
            "seeds": sum(later_outcomes.values()),
            "found": later_outcomes.get("found", 0),
            "found_rate": _ratio(later_outcomes.get("found", 0), sum(later_outcomes.values())),
            "ratio_p50": _median(found_ratios_later),
        },
        "ratio_p50": _median(found_ratios),
        "estimated_tokens_p50": _median(estimates),
        "routing_checks": len(estimates),
        "writer": dict(writer),
    }


def diagnose(result: dict, prior: dict | None = None) -> dict:
    """Name the dominant cause of a seed-quality change, with the numbers."""
    w = result.get("writer") or {}
    outcomes = result.get("outcomes") or {}
    missing_sidecar = outcomes.get("missing_sidecar", 0)
    other_miss = sum(
        v for k, v in outcomes.items() if k not in ("found", "missing_sidecar")
    )

    ratio_now = result.get("ratio_p50")
    est_now = result.get("estimated_tokens_p50")

    arithmetic = False
    if prior and ratio_now and prior.get("ratio_p50") and est_now and prior.get("estimated_tokens_p50"):
        est_growth = est_now / prior["estimated_tokens_p50"]
        ratio_fall = prior["ratio_p50"] / ratio_now
        # A ratio fall that tracks the estimate growth is arithmetic: the same
        # cached prefix is just a smaller share of a bigger prompt.
        arithmetic = est_growth > 1.2 and ratio_fall >= est_growth * 0.7

    if arithmetic:
        cause = "arithmetic"
        detail = (
            f"the incoming prompt grew {est_now / prior['estimated_tokens_p50']:.1f}x "
            f"(p50 {prior['estimated_tokens_p50']:,.0f} -> {est_now:,.0f} tokens) while the "
            f"credit fell {prior['ratio_p50']} -> {ratio_now}; the same cached prefix is "
            "simply a smaller share of a bigger prompt"
        )
    elif missing_sidecar > other_miss:
        cause = "writer"
        affected = (result.get("sessions_by_outcome") or {}).get("missing_sidecar")
        detail = (
            f"{missing_sidecar} of {result['seeds']} seed attempts found a snapshot "
            f"with no sidecar, across **{affected} distinct session(s)** — one unpaired "
            "snapshot re-logs on every request from its session, so the event count "
            f"multiplies the affected sessions (writer skips: "
            f"{w.get('skip:no_trustworthy_count', 0)}, failures: "
            f"{w.get('fail:exception', 0) + w.get('fail:write_returned_false', 0)}, "
            f"saves ok: {w.get('save_ok', 0)})"
        )
    elif other_miss:
        cause = "prefix"
        detail = (
            f"{other_miss} seeds failed on prefix grounds "
            f"({ {k: v for k, v in outcomes.items() if k not in ('found', 'missing_sidecar')} })"
        )
    else:
        cause = "none"
        detail = "no seed failures in the window"

    first = result.get("first_dispatch") or {}
    later = result.get("later_dispatch") or {}
    cold_start = (
        first.get("found_rate") is not None
        and later.get("found_rate") is not None
        and first["found_rate"] < later["found_rate"] - 0.1
    )
    return {
        "cause": cause,
        "detail": detail,
        "cold_start_effect": cold_start,
        "first_found_rate": first.get("found_rate"),
        "later_found_rate": later.get("found_rate"),
    }


def verdict(result: dict, diagnosis: dict) -> str:
    first = result.get("first_dispatch") or {}
    later = result.get("later_dispatch") or {}
    cold = (
        " A cold-start effect is present (first dispatch of a session can never be "
        f"seeded: {first.get('found_rate')} vs {later.get('found_rate')} later), but it "
        "does not explain the later-dispatch rate on its own."
        if diagnosis.get("cold_start_effect")
        else ""
    )
    return (
        f"Seed quality ({result['seeds']} seeds, {result['found_rate']:.0%} found, "
        f"credit p50 {result['ratio_p50']}): dominant cause is "
        f"**{diagnosis['cause']}** — {diagnosis['detail']}.{cold}"
    )


def render_markdown(result: dict, diagnosis: dict) -> str:
    lines = [
        "# Seed quality — writer, prefix, or arithmetic?",
        "",
        verdict(result, diagnosis),
        "",
        f"Event count (seeds): {result.get('seeds', 0)}; distinct sessions: "
        f"{result.get('sessions', 0)} (one session re-logs on every request).",
        "",
        "| outcome | count |",
        "|---|---|",
    ]
    for outcome, n in (result.get("outcomes") or {}).items():
        lines.append(f"| {outcome} | {n} |")
    lines += [
        "",
        "| outcome | distinct sessions |",
        "|---|---|",
    ]
    for outcome, n in (result.get("sessions_by_outcome") or {}).items():
        lines.append(f"| {outcome} | {n} |")
    lines += [
        "",
        "| slice | seeds | found | found % | credit p50 |",
        "|---|---|---|---|---|",
        f"| first dispatch of a session | {result['first_dispatch']['seeds']} | "
        f"{result['first_dispatch']['found']} | "
        f"{_pct(result['first_dispatch']['found_rate'])} | "
        f"{_fmt(result['first_dispatch']['ratio_p50'])} |",
        f"| later dispatch | {result['later_dispatch']['seeds']} | "
        f"{result['later_dispatch']['found']} | "
        f"{_pct(result['later_dispatch']['found_rate'])} | "
        f"{_fmt(result['later_dispatch']['ratio_p50'])} |",
        "",
        f"Incoming prompt size p50: **{_fmt(result.get('estimated_tokens_p50'), 0)}** tokens "
        f"over {result.get('routing_checks')} routing checks — the divisor of every credit.",
        "",
        "Writer evidence: "
        + (", ".join(f"{k}={v}" for k, v in (result.get("writer") or {}).items()) or "none"),
        "",
        "A credit is `cached_tokens / estimated_tokens`. Prompt growth lowers it with "
        "no defect present, which is why it is reported beside the writer and prefix "
        "evidence rather than on its own.",
    ]
    return "\n".join(lines)


def _pct(value) -> str:
    return "—" if value is None else f"{value:.0%}"


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return f"{value:,}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--hours", type=float)
    ap.add_argument("--compare", action="store_true", help="diagnose against the prior equal window")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if not discover_proxy_log_files(args.log_dir):
        print(f"no proxy logs under {args.log_dir}", file=sys.stderr)
        return 2

    now = dt.datetime.now().replace(microsecond=0)
    until = dt.datetime.strptime(args.end, "%Y-%m-%d %H:%M:%S") if args.end else now
    since = (
        dt.datetime.strptime(args.start, "%Y-%m-%d %H:%M:%S")
        if args.start
        else until - dt.timedelta(hours=args.hours or 1)
    )

    result = collect(args.log_dir, since, until)
    prior = None
    if args.compare:
        span = until - since
        prior = collect(args.log_dir, since - span, since)
        result["prior"] = prior
    diagnosis = diagnose(result, prior)
    result["diagnosis"] = diagnosis
    result["verdict"] = verdict(result, diagnosis)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(render_markdown(result, diagnosis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
