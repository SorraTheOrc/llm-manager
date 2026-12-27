#!/usr/bin/env python3
"""Validate the deployed residency chain: one verdict per change, from the log.

`LP-0MXNT19CK007KHUV`. Eight residency changes landed on 2026-12-14. A deployment
is not an effect: each one has a **number that decides it**, and this tool reads
that number from the log and prints one of three verdicts:

- **validated** — the change's own signal is present in the window;
- **unexercised** — the signal never had the inputs it needs (recorded, with why);
- **refuted** — the signal says the change is not working.

Nothing here is inferred: every verdict names the count or percentile it used, and
every baseline is quoted beside it.

Usage:
  ./scripts/validate_residency_chain.py
  ./scripts/validate_residency_chain.py --since "2026-12-14 21:15:43"
  ./scripts/validate_residency_chain.py --since "2026-12-22 10:00:00" \
      --until "2026-12-22 22:00:00"
  ./scripts/validate_residency_chain.py --json
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import re
import statistics
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from explain_virtual_slot_restores import BANDS, BASELINE_LOCAL_SHARE  # noqa: E402
from lib.proxy_logs import discover_proxy_log_files, open_proxy_log_text  # noqa: E402

#: The deploy restart time of each change, oldest first. Each entry names the
#: work item and the log signal that decides whether it did anything.
DEPLOYS: list[tuple[str, str, str]] = [
    ("2026-12-14 00:47:04", "LP-0MXMI4S79001IMJP", "large-append cap"),
    ("2026-12-14 11:49:41", "LP-0MXN6C33G006WO59", "seed coverage bound"),
    ("2026-12-14 12:56:22", "LP-0MXHMXRI0009E2QK", "guard prices proven residency"),
    ("2026-12-14 14:48:44", "LP-0MXNCZJF3004O8VE", "recorded_prefix bound"),
    ("2026-12-14 16:29:09", "LP-0MXMI4T8N006NR8B", "deferred snapshot save"),
    ("2026-12-14 17:57:31", "LP-0MXNI4MCY000Q1NL", "snapshot on turn completion"),
    ("2026-12-14 20:03:05", "LP-0MXMHWQ77004W6LY", "promotion names its reason"),
    ("2026-12-14 21:15:43", "LP-0MXMI4WQ7006KYS4", "free-pool deadline price"),
]

_KV = re.compile(r"\b([a-z_0-9]+)=([^\s]+)")
_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def _ts(line: str) -> str | None:
    m = _TS.match(line)
    return m.group(1) if m else None


def _p50(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _band(tokens: int) -> str:
    for name, low, high in BANDS:
        if low <= tokens < high:
            return name
    return BANDS[-1][0]


def _free_pool_proof_line(kv: dict[str, str], stamp: str) -> dict | None:
    """Return the AC1 proof record if *kv* is a guard line that exercises it.

    AC1 is deliberately narrower than `free_pool`: the gate must be free
    (`busy_slots=0`, `in_flight_prefills=0`), the priority non-interactive, the
    `deadline_capacity_tokens` calibrated and above the flat 25 000 cap, the
    prompt's `new_tokens` above that cap, and `budget_tokens` above it. Any
    guard decision (admit or reject) counts.
    """
    if kv.get("busy_slots") != "0" or kv.get("in_flight_prefills") != "0":
        return None
    cap = kv.get("deadline_capacity_tokens")
    budget = kv.get("budget_tokens")
    try:
        nt = int(kv.get("new_tokens", "0"))
        cap_value = int(cap) if cap is not None else 0
        budget_value = int(budget) if budget is not None else 0
    except ValueError:
        return None
    if kv.get("priority") == "high":
        return None
    if kv.get("deadline_capacity_calibrated") not in (None, "true"):
        return None
    if cap_value <= 25_000 or nt <= 25_000 or budget_value <= 25_000:
        return None
    return {
        "ts": stamp,
        "decision": kv.get("decision"),
        "reason": kv.get("reason"),
        "priority": kv.get("priority"),
        "new_tokens": nt,
        "budget_tokens": budget_value,
        "deadline_capacity_tokens": cap_value,
        "session": kv.get("session"),
    }


#: Baselines quoted beside the AC3 metrics. The seed coverage and abort-rate
#: baselines are the ones named by LP-0MXNT19CK007KHUV; the band baselines are
#: the 2026-12-15 routing bands the tool compares against.
BASELINES = {
    "seed_coverage_p50": 0.335,
    "achieved_reuse_p50": None,
    "measured_cache_abort_per_hour": 4.9,
    "local_share": dict(BASELINE_LOCAL_SHARE),
}

#: Items whose verdict is already settled by a later revert. Their deployed
#: signal is no longer present in a current window, so re-deriving the verdict
#: from the window alone would turn a refutation into a false validation.
REVERTED_ITEMS = {
    "LP-0MXNCZJF3004O8VE": (
        "bound refuted before revert (12 of 42 aborts followed recorded_prefix); "
        "reverted by LP-0MXNT9QQE009RLFE"
    ),
}


#: The moment each signal is valid from: a change can only be judged after it was
#: deployed, so every counter below is gated by its own restart time.
_SIG_SINCE = {item: ts for ts, item, _ in DEPLOYS}

#: LP-0MXNT9QQE009RLFE reverted `recorded_prefix` out of the admission guard's
#: evidence set at this deploy (2026-12-14 23:03:14). The routing ladder keeps
#: the rung, so a later ladder decision can still *say* recorded_prefix while
#: the guard could not have credited it — the rung cannot be the credited
#: source, so an abort after this moment is never attributed to it.
_RECORDED_PREFIX_REVERTED_AT = "2026-12-14 23:03:14"


def _after(stamp: str, item: str) -> bool:
    return stamp >= _SIG_SINCE.get(item, "")


def collect(log_dir: Path, since: str, until: str | None = None) -> dict:
    """Scan every log line at or after *since* once, collecting the signals.

    Each signal is counted only from its **own** deploy time. Judging a change on
    a window that starts before it shipped is how a pre-deploy population gets
    read as a refutation (2026-12-14: 1 713 `reason=none` promotions from before
    the fix made the fix look broken).
    """
    f = collections.Counter()
    coverage: list[float] = []
    reject_zero = reject_credited = 0
    big_reject = big_zero = 0
    free_pool = free_calibrated = free_calibrated_above_cap = 0
    free_budget_max = 0
    abort_on_recorded = 0
    abort_since_bound = 0
    promoted_reasons: collections.Counter[str] = collections.Counter()
    aborts = 0
    abort_within_eta_budget = 0
    prefill_budget_exceeded = 0
    measured_dispatch_reuse: list[float] = []
    band_total: collections.Counter[str] = collections.Counter()
    band_local: collections.Counter[str] = collections.Counter()
    proof_count = 0
    proof_budget_max = 0
    proof_first: dict | None = None
    latest_stamp: str | None = None
    # Abort-to-rung join (LP-0MXNCZJF3004O8VE): was the abort's session credited
    # a `recorded_prefix` residency shortly before it fired?
    sources: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)

    for path in discover_proxy_log_files(log_dir):
        try:
            fh = open_proxy_log_text(path)
        except OSError:
            continue
        with fh:
            for line in fh:
                stamp = _ts(line)
                if stamp is None or stamp < since:
                    continue
                if until is not None and stamp > until:
                    continue
                if latest_stamp is None or stamp > latest_stamp:
                    latest_stamp = stamp
                if "routing_large_append_capped" in line:
                    if _after(stamp, "LP-0MXMI4S79001IMJP"):
                        f["large_append_capped"] += 1
                elif "routing_large_append_full_prefill" in line:
                    if _after(stamp, "LP-0MXMI4S79001IMJP"):
                        f["large_append_full_prefill"] += 1
                elif "slot_ratio_seed_capped" in line:
                    if not _after(stamp, "LP-0MXN6C33G006WO59"):
                        continue
                    kv = dict(_KV.findall(line))
                    try:
                        coverage.append(float(kv.get("coverage", "")))
                    except ValueError:
                        pass
                elif "local_admission_guard" in line and "decision=reject" in line:
                    if not _after(stamp, "LP-0MXHMXRI0009E2QK"):
                        continue
                    kv = dict(_KV.findall(line))
                    if kv.get("reason") == "prefill_budget_exceeded":
                        prefill_budget_exceeded += 1
                        ratio = kv.get("eta_pricing_ratio")
                        if ratio is not None:
                            if float(ratio) == 0.0:
                                reject_zero += 1
                            else:
                                reject_credited += 1
                    try:
                        nt = int(kv.get("new_tokens", 0))
                    except ValueError:
                        nt = 0
                    if nt >= 128_000:
                        big_reject += 1
                        if kv.get("eta_pricing_ratio") == "0.0000":
                            big_zero += 1
                    # free-pool deadline price evidence (LP-0MXMI4WQ7006KYS4)
                    try:
                        busy = int(kv.get("busy_slots", 1))
                        inflight = int(kv.get("in_flight_prefills", 1))
                    except ValueError:
                        busy, inflight = 1, 1
                    if busy == 0 and inflight == 0:
                        free_pool += 1
                        cap = kv.get("deadline_capacity_tokens")
                        budget = kv.get("budget_tokens")
                        if budget:
                            try:
                                free_budget_max = max(free_budget_max, int(budget))
                            except ValueError:
                                pass
                        if cap and cap != "unknown" and budget:
                            free_calibrated += 1
                            if nt > 25_000:
                                free_calibrated_above_cap += 1
                        proof = _free_pool_proof_line(kv, stamp)
                        if proof is not None:
                            proof_count += 1
                            proof_budget_max = max(proof_budget_max, proof["budget_tokens"])
                            if proof_first is None or stamp < proof_first["ts"]:
                                proof_first = proof
                elif "local_admission_guard" in line:
                    kv = dict(_KV.findall(line))
                    proof = _free_pool_proof_line(kv, stamp)
                    if proof is not None:
                        proof_count += 1
                        proof_budget_max = max(proof_budget_max, proof["budget_tokens"])
                        if proof_first is None or stamp < proof_first["ts"]:
                            proof_first = proof
                elif "dispatch_first_byte_ms" in line:
                    kv = dict(_KV.findall(line))
                    if kv.get("cache_ratio_basis") == "measured":
                        try:
                            measured_dispatch_reuse.append(float(kv.get("cached_ratio", "")))
                        except ValueError:
                            pass
                elif "slot_persistence_deferred" in line:
                    if not _after(stamp, "LP-0MXMI4T8N006NR8B"):
                        continue
                    if "deferred_completed" in line:
                        f["deferred_completed"] += 1
                    elif "deferred_abandoned" in line:
                        f["deferred_abandoned"] += 1
                    else:
                        f["deferred_recorded"] += 1
                elif "slot_save" in line and "source=completion" in line:
                    if _after(stamp, "LP-0MXNI4MCY000Q1NL"):
                        f["completion_saves"] += 1
                elif "local_preference_resolved" in line and "outcome=promoted" in line:
                    if not _after(stamp, "LP-0MXMHWQ77004W6LY"):
                        continue
                    kv = dict(_KV.findall(line))
                    promoted_reasons[kv.get("reason", "?")] += 1
                elif "routing_resident_prefix" in line:
                    kv = dict(_KV.findall(line))
                    sess = kv.get("session")
                    src = kv.get("residency_source") or kv.get("source")
                    if sess and src:
                        sources[sess].append((stamp, src))
                    try:
                        band = _band(int(kv.get("estimated_tokens", 0)))
                    except ValueError:
                        band = _band(0)
                    band_total[band] += 1
                    if kv.get("decision") == "admit":
                        band_local[band] += 1
                elif "measured_cache_abort" in line:
                    kv = dict(_KV.findall(line))
                    # The benefit gate logs the same event key when it lets the
                    # dispatch continue (`detail=within_eta_budget`); that is a
                    # diagnostic, not an abort. Only a real abort is counted in
                    # the rate and subjected to the rung join.
                    if (
                        kv.get("detail") == "within_eta_budget"
                        or "continuing local dispatch" in line
                    ):
                        abort_within_eta_budget += 1
                        continue
                    aborts += 1
                    if _after(stamp, "LP-0MXNCZJF3004O8VE"):
                        abort_since_bound += 1
                        sess = kv.get("session")
                        # The PRICED basis wins when the line carries it
                        # (LP-0MXNW7LT6006YC2Q): only `priced_basis=measured`
                        # means the guard had a credit to price from. `cold`
                        # (whole-prompt price) and `unknown` (no measurable
                        # credit) can have no rung blamed for the abort however
                        # the ladder voted. Older lines without the field keep
                        # the ladder-source join.
                        priced = kv.get("priced_basis")
                        if priced is not None and priced != "measured":
                            continue
                        hist = sources.get(sess, [])
                        for when, src in reversed(hist):
                            if (dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
                                - dt.datetime.strptime(when, "%Y-%m-%d %H:%M:%S")).total_seconds() > 600:
                                break
                            if src == "recorded_prefix":
                                # After the revert the guard cannot price from
                                # the rung (LP-0MXNT9QQE009RLFE), so it cannot be
                                # the credited source however the ladder voted.
                                if stamp < _RECORDED_PREFIX_REVERTED_AT:
                                    abort_on_recorded += 1
                                break

    until_effective = until or latest_stamp
    window_hours: float | None = None
    if until_effective:
        try:
            delta = dt.datetime.strptime(until_effective, "%Y-%m-%d %H:%M:%S")
            start = dt.datetime.strptime(since, "%Y-%m-%d %H:%M:%S")
            hours = (delta - start).total_seconds() / 3600.0
            if hours > 0:
                window_hours = round(hours, 4)
        except ValueError:
            window_hours = None

    return {
        "since": since,
        "until": until_effective,
        "window_hours": window_hours,
        "counters": dict(f),
        "seed_coverage_p50": _p50(coverage),
        "seed_coverage_n": len(coverage),
        "guard_size_rejects": {"zero_credit": reject_zero, "credited": reject_credited},
        "big_rejects": {"total": big_reject, "zero_credit": big_zero},
        "free_pool": {
            "lines": free_pool,
            "calibrated": free_calibrated,
            "calibrated_above_cap": free_calibrated_above_cap,
            "budget_max": free_budget_max,
            "proof": {
                "count": proof_count,
                "budget_max": proof_budget_max,
                "first": proof_first,
            },
        },
        "promoted_reasons": dict(promoted_reasons),
        "prefill_budget_exceeded": prefill_budget_exceeded,
        "achieved_reuse_p50": _p50(measured_dispatch_reuse),
        "achieved_reuse_n": len(measured_dispatch_reuse),
        "local_share": {
            name: {
                "total": band_total[name],
                "local": band_local[name],
                "share": (band_local[name] / band_total[name]) if band_total[name] else None,
                "baseline": BASELINE_LOCAL_SHARE.get(name),
            }
            for name, _, _ in BANDS
        },
        "measured_cache_abort": aborts,
        "measured_cache_abort_diagnostics": abort_within_eta_budget,
        "measured_cache_abort_per_hour": (
            round(aborts / window_hours, 2) if window_hours else None
        ),
        "aborts_attributed_to_recorded_prefix": abort_on_recorded,
        "measured_cache_abort_since_deploy": abort_since_bound,
        "baselines": BASELINES,
    }


def verdicts(data: dict) -> list[dict]:
    """One verdict per deployed change, each naming its deciding number."""
    c = data["counters"]
    out: list[dict] = []

    def add(item: str, change: str, verdict: str, deciding: str, note: str = "") -> None:
        out.append(
            {
                "item": item,
                "change": change,
                "verdict": verdict,
                "deciding": deciding,
                "note": note,
            }
        )

    capped = c.get("large_append_capped", 0)
    add(
        "LP-0MXMI4S79001IMJP",
        "large-append cap",
        "validated" if capped else "unexercised",
        f"routing_large_append_capped={capped} (full_prefill={c.get('large_append_full_prefill', 0)})",
        "the append bounds the price instead of zeroing it",
    )

    cov = data["seed_coverage_p50"]
    add(
        "LP-0MXN6C33G006WO59",
        "seed coverage bound",
        "validated" if data["seed_coverage_n"] else "unexercised",
        f"corrected seeds n={data['seed_coverage_n']} coverage p50="
        f"{'n/a' if cov is None else round(cov, 3)} (baseline 0.335)",
    )

    rejects = data["guard_size_rejects"]
    total = rejects["zero_credit"] + rejects["credited"]
    share = (rejects["zero_credit"] / total) if total else None
    big = data["big_rejects"]
    add(
        "LP-0MXHMXRI0009E2QK",
        "guard prices proven residency",
        "validated" if total and rejects["credited"] else "unexercised",
        f"size rejects with credit {rejects['credited']} of {total}"
        + (f" ({1 - share:.0%})" if share is not None else "")
        + f"; >=128k with zero credit {big['zero_credit']} of {big['total']}",
        "baseline: 90 % of size rejects charged zero credit",
    )

    attributed = data["aborts_attributed_to_recorded_prefix"]
    since_aborts = data.get("measured_cache_abort_since_deploy", 0)
    reverted = REVERTED_ITEMS.get("LP-0MXNCZJF3004O8VE")
    if reverted and since_aborts:
        add(
            "LP-0MXNCZJF3004O8VE",
            "recorded_prefix bound",
            "refuted",
            f"{reverted}; in window attributed={attributed} of "
            f"measured_cache_abort events={since_aborts}",
            "an abort whose session was credited recorded_prefix within 10 min",
        )
    else:
        add(
            "LP-0MXNCZJF3004O8VE",
            "recorded_prefix bound",
            "refuted" if attributed else ("validated" if since_aborts else "unexercised"),
            f"aborts attributed to recorded_prefix={attributed} "
            f"(measured_cache_abort in window={since_aborts})",
            "an abort whose session was credited recorded_prefix within 10 min",
        )

    rec = c.get("deferred_recorded", 0)
    done = c.get("deferred_completed", 0)
    add(
        "LP-0MXMI4T8N006NR8B",
        "deferred snapshot save",
        "validated" if rec or done else "unexercised",
        f"deferred recorded={rec} completed={done} abandoned={c.get('deferred_abandoned', 0)}",
    )

    completions = c.get("completion_saves", 0)
    add(
        "LP-0MXNI4MCY000Q1NL",
        "snapshot on turn completion",
        "validated" if completions else "unexercised",
        f"slot_save source=completion={completions}",
    )

    reasons = data["promoted_reasons"]
    named = reasons.get("too_large", 0)
    none = reasons.get("none", 0)
    add(
        "LP-0MXMHWQ77004W6LY",
        "promotion names its reason",
        "validated" if named and not none else ("unexercised" if not reasons else "refuted"),
        f"promoted rows: too_large={named} none={none}",
    )

    fp = data["free_pool"]
    # LP-0MXON3884004OD66: the verdict keys on `budget_tokens > 25000` — the
    # field the free-pool price actually sets. When the collector supplies the
    # AC1 proof block, require a line that meets **every** condition (free
    # gate, non-interactive priority, calibrated capacity above the flat cap,
    # new_tokens above it and budget above it); legacy synthetic data without
    # a `proof` block keeps the budget-only rule.
    if "proof" in fp:
        proof = fp["proof"]
        fired = proof["count"] > 0
        proof_deciding = (
            f" proof lines={proof['count']} proof_budget_max={proof['budget_max']}"
        )
    else:
        fired = fp["budget_max"] > 25_000
        proof_deciding = ""
    add(
        "LP-0MXMI4WQ7006KYS4",
        "free-pool deadline price",
        "validated" if fired else "unexercised",
        f"free-pool guard lines={fp['lines']} budget_max={fp['budget_max']}"
        f"{proof_deciding} "
        f"(calibrated={fp['calibrated']} above-cap={fp['calibrated_above_cap']})",
        "a guard line with budget_tokens > 25000 under the AC1 conditions is the proof it fired",
    )
    return out


def render_markdown(data: dict, rows: list[dict]) -> str:
    lines = [
        "# Residency chain validation",
        "",
        f"Window: since **{data['since']}**",
        "",
        "| item | change | verdict | deciding number |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['item']} | {r['change']} | **{r['verdict']}** | {r['deciding']} |"
        )
    lines.append("")
    counts = collections.Counter(r["verdict"] for r in rows)
    lines.append(
        "Totals: "
        + ", ".join(f"{v}={n}" for v, n in sorted(counts.items()))
        + ". A verdict is one of `validated` (its signal is present), "
        "`unexercised` (the inputs never aligned) or `refuted` (the signal says it "
        "is not working)."
    )
    proof = data.get("free_pool", {}).get("proof", {})
    first = proof.get("first") if proof else None
    if first:
        lines += [
            "",
            "## AC1 proof line",
            "",
            f"`{first['ts']}` session `{first['session']}`: decision={first['decision']} "
            f"reason={first['reason']} priority={first['priority']} "
            f"new_tokens={first['new_tokens']} "
            f"deadline_capacity_tokens={first['deadline_capacity_tokens']} "
            f"**budget_tokens={first['budget_tokens']}**",
        ]
    lines += [
        "",
        "## Chain metrics (AC3)",
        "",
        "| metric | value | baseline |",
        "|---|---|---|",
        f"| seed coverage p50 (n={data.get('seed_coverage_n', 0)}) | "
        f"{data.get('seed_coverage_p50')} | 0.335 |",
        f"| achieved reuse p50 (n={data.get('achieved_reuse_n', 0)}) | "
        f"{data.get('achieved_reuse_p50')} | not recorded |",
        f"| prefill_budget_exceeded | {data.get('prefill_budget_exceeded', 0)} | not recorded |",
        f"| measured_cache_abort / h "
        f"(events={data.get('measured_cache_abort', 0)}, "
        f"diagnostics={data.get('measured_cache_abort_diagnostics', 0)}) | "
        f"{data.get('measured_cache_abort_per_hour')} | 4.9 |",
        f"| too_large promotions | {data.get('promoted_reasons', {}).get('too_large', 0)} "
        f"| not recorded |",
    ]
    for name, row in (data.get("local_share") or {}).items():
        if not row.get("total"):
            continue
        share = row.get("share")
        base = row.get("baseline")
        lines.append(
            f"| local share {name} | {row['local']}/{row['total']} "
            f"({share:.0%}) | {'n/a' if base is None else f'{base:.0%}'} |"
            if share is not None
            else f"| local share {name} | 0/{row['total']} | n/a |"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    ap.add_argument("--since", default=DEPLOYS[0][0])
    ap.add_argument("--until", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    data = collect(args.log_dir, args.since, args.until)
    rows = verdicts(data)
    data["verdicts"] = rows
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(render_markdown(data, rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
