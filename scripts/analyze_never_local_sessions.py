#!/usr/bin/env python3
"""Quantify never-local sessions in a proxy log window.

LP-0MXRHC7HQ005FJGH AC1. For the sessions with zero local turns and
``resident_prefix_insufficient`` decisions, quantify start prompt sizes,
eligible <= 38k turns, and estimated added prefill time under the
first-turn local bootstrap candidate.

Reproducible invocation (evidence window of LP-0MXNUGCYI004WDHM)::

    python3 scripts/analyze_never_local_sessions.py \
        --log-dir /var/log/llama-proxy \
        --start '2026-12-16 00:32:00' --end '2026-12-17 00:32:00' \
        --segment proxy.log.2026-12-16_00.gz \
        --segment proxy.log.2026-12-16_06.gz \
        --segment proxy.log.2026-12-16_12.gz \
        --segment proxy.log.2026-12-16_18.gz \
        --segment proxy.log-2026-12-17_00.gz \
        --json

Deterministic derivation over the proxy log stream; no proxy state, no
live slot, no network. Synthetic ``audit-*`` sessions are excluded from
the measured population (same filter as the local-retention measurement).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import defaultdict
from datetime import datetime

COLD_CAP = 38000          # local_large_context_cold_cache_threshold
COLD_BUDGET = 25000       # local_cold_prefill_budget_tokens (flat guard cap)
# Measured engine prefill rates (docs/dev/compaction-benefit-estimate-2026-11-01.md
# -> docs/dev/prefill-concurrency-2026-11-11.md): solo 253.8 tok/s (20-40k
# regime), 156.2 tok/s (40-80k regime).
TOKS_PER_S_SMALL = 253.8
TOKS_PER_S_LARGE = 156.2

TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3}")
KV = re.compile(r"(\w+)=([^\s]+)")

RE_ROUTING_SKIP = re.compile(r"routing_skip_local\b")
RE_RESIDENT_DEC = re.compile(r"routing_resident_prefix\b")
RE_STREAM = re.compile(r"Stream finished\b")
RE_IDLE_ADMIT_REFUSED = re.compile(r"routing_idle_admit_refused\b")
RE_IDLE_ADMIT = re.compile(r"routing_idle_admit\b")


def kv(line: str) -> dict:
    return dict(KV.findall(line))


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def parse_window(log_dir: str, segments, win_start: datetime, win_end: datetime):
    sessions = defaultdict(lambda: {
        "local_turns": 0,
        "remote_turns": 0,
        "decisions": [],       # (ts, estimated_tokens, residency_source)
        "skips": [],           # (ts, estimated_tokens, reason, preference)
        "idle_refused": [],    # (ts, estimated_tokens, guard_reason)
        "idle_admits": [],     # (ts, estimated_tokens)
        "first_ts": None,
        "first_prompt_tokens": None,
    })
    n_lines = 0
    for seg in segments:
        path = f"{log_dir}/{seg}"
        opener = gzip.open if seg.endswith(".gz") else open
        with opener(path, "rt", errors="replace") as fh:
            for line in fh:
                m = TS.match(line)
                if not m:
                    continue
                ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                if ts < win_start or ts >= win_end:
                    continue
                n_lines += 1
                d = kv(line)
                sess = d.get("session", "")
                if not sess or sess.startswith("audit-"):
                    continue
                s = sessions[sess]
                if s["first_ts"] is None:
                    s["first_ts"] = ts
                if RE_STREAM.search(line):
                    # Measurement-of-record rule: error terminals excluded
                    # (local-retention measurement § 2).
                    if d.get("reason") == "error":
                        pass
                    elif d.get("provider") == "local":
                        s["local_turns"] += 1
                    else:
                        s["remote_turns"] += 1
                elif RE_RESIDENT_DEC.search(line) and d.get(
                    "decision"
                ) == "resident_prefix_insufficient":
                    et = int(d.get("estimated_tokens", 0) or 0)
                    s["decisions"].append((ts, et, d.get("residency_source", "")))
                    if s["first_prompt_tokens"] is None and et:
                        s["first_prompt_tokens"] = et
                elif RE_ROUTING_SKIP.search(line):
                    et = int(d.get("estimated_tokens", 0) or 0)
                    s["skips"].append(
                        (ts, et, d.get("reason", ""), d.get("preference", ""))
                    )
                    if s["first_prompt_tokens"] is None and et:
                        s["first_prompt_tokens"] = et
                elif RE_IDLE_ADMIT_REFUSED.search(line):
                    et = int(d.get("estimated_tokens", 0) or 0)
                    s["idle_refused"].append((ts, et, d.get("reason", "")))
                elif RE_IDLE_ADMIT.search(line):
                    et = int(d.get("estimated_tokens", 0) or 0)
                    s["idle_admits"].append((ts, et))
    return sessions, n_lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--segment", action="append", required=True,
                    help="log segment file name under --log-dir (repeatable)")
    ap.add_argument("--start", required=True, help="window start 'YYYY-MM-DD HH:MM:SS' (UTC)")
    ap.add_argument("--end", required=True, help="window end (half-open)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    win_start = datetime.strptime(args.start, "%Y-%m-%d %H:%M:%S")
    win_end = datetime.strptime(args.end, "%Y-%m-%d %H:%M:%S")
    sessions, n_lines = parse_window(args.log_dir, args.segment, win_start, win_end)
    out = build_report(sessions, n_lines)
    json.dump(out, sys.stdout, indent=1)
    print()
    return 0


def build_report(sessions, n_lines: int) -> dict:
    """Derive the never-local report from parsed per-session logs."""
    out: dict = {"window_lines": n_lines, "sessions_total": len(sessions)}
    total_dec = sum(len(s["decisions"]) for s in sessions.values())
    total_skip_rpi = sum(
        1 for s in sessions.values() for sk in s["skips"]
        if sk[2] == "resident_prefix_insufficient"
    )
    out["sessions_with_decisions"] = sum(
        1 for s in sessions.values() if s["decisions"]
    )
    out["total_rpi_decisions"] = total_dec
    out["total_routing_skip_rpi"] = total_skip_rpi
    out["total_local_turns"] = sum(s["local_turns"] for s in sessions.values())
    out["total_remote_turns"] = sum(s["remote_turns"] for s in sessions.values())

    never_local = {
        sid: s for sid, s in sessions.items()
        if s["local_turns"] == 0 and s["decisions"]
    }
    out["never_local_sessions"] = len(never_local)
    out["never_local_decisions"] = sum(
        len(s["decisions"]) for s in never_local.values()
    )

    rows = []
    for sid, s in sorted(never_local.items(), key=lambda kv: -len(kv[1]["decisions"])):
        ets = [t for (_, t, _) in s["decisions"]]
        rows.append({
            "session": sid,
            "decisions": len(ets),
            "remote_turns": s["remote_turns"],
            "first_ts": str(s["first_ts"]),
            "first_prompt_tokens": s["first_prompt_tokens"],
            "prompt_p50": pct(ets, 50),
            "prompt_p90": pct(ets, 90),
            "prompt_min": min(ets) if ets else None,
            "prompt_max": max(ets) if ets else None,
            "eligible_le_38k": sum(1 for t in ets if 0 < t <= COLD_CAP),
            "eligible_le_25k_budget": sum(1 for t in ets if 0 < t <= COLD_BUDGET),
            "idle_refused": len(s["idle_refused"]),
            "idle_admits": len(s["idle_admits"]),
        })
    out["never_local_rows"] = rows

    out["never_local_eligible_le38_total"] = sum(
        r["eligible_le_38k"] for r in rows
    )
    out["never_local_eligible_le25_total"] = sum(
        r["eligible_le_25k_budget"] for r in rows
    )
    out["never_local_sessions_with_any_le38"] = sum(
        1 for r in rows if r["eligible_le_38k"] > 0
    )
    out["never_local_sessions_with_any_le25"] = sum(
        1 for r in rows if r["eligible_le_25k_budget"] > 0
    )
    first_prompts = [
        r["first_prompt_tokens"] for r in rows if r["first_prompt_tokens"]
    ]
    out["first_prompt_p50"] = pct(first_prompts, 50)
    out["first_prompt_p90"] = pct(first_prompts, 90)

    # Candidate A (first-turn local bootstrap, <= cold cap): added prefill
    # seconds for the first eligible turn of each never-local session.
    est_seconds = 0.0
    for r in rows:
        t = r["first_prompt_tokens"]
        if t and 0 < t <= COLD_CAP:
            rate = TOKS_PER_S_SMALL if t <= 40000 else TOKS_PER_S_LARGE
            est_seconds += t / rate
    out["candidate_a_first_turn_prefill_seconds_total"] = round(est_seconds, 1)

    ref_reasons = defaultdict(int)
    ref_tokens = []
    for s in never_local.values():
        for (_, et, reason) in s["idle_refused"]:
            ref_reasons[reason] += 1
            ref_tokens.append(et)
    out["never_local_idle_refused_by_reason"] = dict(ref_reasons)
    out["never_local_idle_refused_total"] = len(ref_tokens)
    out["never_local_idle_refused_tokens_p50"] = pct(ref_tokens, 50)
    out["never_local_idle_refused_tokens_p90"] = pct(ref_tokens, 90)
    out["never_local_idle_admits_total"] = sum(
        len(s["idle_admits"]) for s in never_local.values()
    )

    pref = defaultdict(int)
    for s in sessions.values():
        for (_, _, reason, p) in s["skips"]:
            if reason == "resident_prefix_insufficient":
                pref[p or "none"] += 1
    out["skip_rpi_by_preference"] = dict(pref)

    # Exact per-decision prompt-token totals for the never-local population, and
    # the cold-prefill time each return-path candidate would add at the measured
    # engine rates (20-40k: 253.8 tok/s, >40k: 156.2 tok/s).
    all_tokens = [
        t for s in never_local.values() for (_, t, _) in s["decisions"] if t > 0
    ]

    def prefill_seconds(t: int) -> float:
        return t / (TOKS_PER_S_SMALL if t <= 40000 else TOKS_PER_S_LARGE)

    out["never_local_prompt_tokens_total"] = sum(all_tokens)
    out["never_local_prompt_tokens_p50"] = pct(all_tokens, 50)
    out["never_local_prompt_tokens_p90"] = pct(all_tokens, 90)
    out["never_local_prompt_tokens_p99"] = pct(all_tokens, 99)
    out["candidate_b_all_decisions_prefill_seconds"] = round(
        sum(prefill_seconds(t) for t in all_tokens), 1
    )
    # Candidate B': force exactly one cold bootstrap turn per never-local session
    # (the most optimistic bounded return path).
    first_turn_seconds = sum(
        prefill_seconds(t) for t in first_prompts if t
    )
    out["candidate_b_one_turn_per_session_prefill_seconds"] = round(
        first_turn_seconds, 1
    )

    nl_pref = defaultdict(int)
    for s in never_local.values():
        for (_, _, reason, p) in s["skips"]:
            if reason == "resident_prefix_insufficient":
                nl_pref[p or "none"] += 1
    out["never_local_skip_rpi_by_preference"] = dict(nl_pref)

    return out


if __name__ == "__main__":
    sys.exit(main())
