#!/usr/bin/env python3
"""Attribute every prefill-ETA eviction to the rule that admitted the work.

LP-0MXIW5Y69002FRRC. The proxy releases a local lease with
``reason=prefill_eta_exceeded`` when a prefill cannot finish inside the
deadline. The event names the session but **not** the admission decision that
let the request run, so ``prefill_eta_exceeded`` has been a single undifferentiated
counter: it cannot say whether the residency ladder admitted lost work or
whether some other rung did, and it cannot distinguish the two fixes that are
completely different in kind:

* **oversized** — the prompt was admitted even though the predicted prefill
  (``eta_prefill_s``) already exceeded the deadline. The gate was wrong to let
  it in; the fix is an admission rule.
* **eta_error** — the prediction said it would finish in time and the prefill
  overran. The admission was reasonable; the fix is ETA calibration.

The join is per session, **time-ordered**, nearest preceding admission decision
within a bounded lookback, so an attribution is always traceable to one line and
an unattributable eviction is reported as ``unattributed`` rather than guessed.

The time ordering is load-bearing, not incidental: joining *session to session*
without it attributes an eviction that happened **before** a session was ever
admitted to that later admission. Doing exactly that produced a false "60 % of
``recorded_prefix`` admits are evicted" finding on 2026-12-11
(LP-0MXJ28XA6005N055); the time-ordered join shows 0 of 164 evictions follow a
residency admit at all.

Usage:
  ./scripts/prefill_eta_eviction_attribution.py                 # since last restart
  ./scripts/prefill_eta_eviction_attribution.py --hours 3
  ./scripts/prefill_eta_eviction_attribution.py --json
  ./scripts/prefill_eta_eviction_attribution.py --since '2026-12-11 09:07' --markdown

Exit codes:
  0 - success (including "no evictions in the window")
  2 - no proxy logs found or bad arguments
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from lib.proxy_logs import discover_proxy_log_files, open_proxy_log_text  # noqa: E402

_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+")
_RESTART_RE = re.compile(r"Proxy restart attribution")
_KV_RE = re.compile(r"\b([a-z_0-9]+)=([^\s,]+)")

EVICTION = "prefill_eta_exceeded"

#: Rules that can put a request on the local GPU, newest-wins per session. The
#: residency line is checked before the router lines because it is emitted first
#: in the same decision and carries the authoritative verdict.
_ADMISSION_RULES = (
    ("routing_economic_bypass_local", None, "economic_bypass"),
    ("routing_idle_admit ", None, "idle_admit"),
    ("routing_last_resort", None, "last_resort"),
    ("routing_force_local", None, "forced_local"),
    ("local_admission_guard", None, "admission_guard"),
    ("routing_skip_local", None, "router_skip"),
    # The ordinary predicted-ratio admission path: a local dispatch priced from
    # the routing prediction with no residency-ladder or guard line of its own.
    ("routing_check", None, "predicted_ratio"),
)

#: How far back to look for the admitting decision of a session. A dispatch
#: decision immediately precedes its request; ten minutes covers a queued
#: request without attributing across sessions' unrelated history.
LOOKBACK_S = 600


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
                    if _RESTART_RE.search(line):
                        stamp = _ts(line)
                        if stamp:
                            found.append(stamp)
        except OSError:
            continue
    return max(found) if found else None


def _rule_of(line: str) -> str | None:
    """The rule a decision line belongs to, or ``None``.

    A **refusal** is labelled ``refused:<reason>`` rather than attributed as an
    admission: when the nearest decision before an eviction is a refusal, the
    request ran locally anyway through a fallback path, and calling that
    refusal an "admitting rule" would hide the interesting case — the one where
    the ladder said no and the work happened regardless.
    """
    kv = _kv(line)
    if "routing_resident_prefix" in line:
        if kv.get("decision") == "admit":
            # Carry the admit SOURCE: rung 2b (``recorded_prefix``) and rung 2c
            # (``routing_credit``) draw their credit from different stores and
            # must be judged separately (LP-0MXJ28XA6005N055 AC2).
            return f"residency_admit:{kv.get('residency_source') or 'unknown'}"
        return f"refused:{kv.get('residency_cause') or 'resident_prefix'}"
    if "local_admission_guard" in line:
        if kv.get("decision") == "admit":
            return f"admission_guard:{kv.get('reason') or 'admit'}"
        return f"refused:guard_{kv.get('reason') or 'reject'}"
    if "routing_skip_local" in line:
        return f"refused:{kv.get('reason') or 'skip_local'}"
    for needle, event, name in _ADMISSION_RULES:
        if event is not None:
            continue
        if needle in line:
            return name
    return None


def classify(eviction: dict, admission: dict | None) -> str:
    """``oversized`` / ``eta_error`` / ``unattributed``."""
    if admission is None:
        return "unattributed"
    eta = admission.get("eta_prefill_s")
    deadline = admission.get("deadline_s")
    if eta is None or deadline is None:
        # No prediction to compare: the eviction is real but the admission
        # basis is unknown, which is a different (weaker) statement than
        # "unattributed" — the rule is known, its price is not.
        return "no_prediction"
    try:
        if float(eta) > float(deadline):
            return "oversized"
    except (TypeError, ValueError):
        return "no_prediction"
    return "eta_error"


def analyse(log_dir: Path, since: dt.datetime, until: dt.datetime) -> dict:
    evictions: list[dict] = []
    # session -> [(ts, rule, kv)] admission decisions seen so far
    decisions: dict[str, list[tuple[dt.datetime, str, dict]]] = defaultdict(list)
    # session -> [(ts, outcome)] slot_ratio_seed restore outcomes (AC1)
    seed_outcomes: dict[str, list[tuple[dt.datetime, str]]] = defaultdict(list)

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
                if "lease_released" in line and kv.get("reason") == EVICTION:
                    evictions.append({"ts": stamp, "session": session, **kv})
                    continue
                if "slot_ratio_seed outcome=" in line and session:
                    seed_outcomes[session].append(
                        (stamp, kv.get("outcome", "unknown"))
                    )
                    continue
                rule = _rule_of(line)
                if rule and session:
                    decisions[session].append((stamp, rule, kv))

    for ev in evictions:
        candidates = [
            (stamp, rule, kv)
            for stamp, rule, kv in decisions.get(ev["session"], [])
            if 0 <= (ev["ts"] - stamp).total_seconds() <= LOOKBACK_S
        ]
        best = (
            max(
                candidates,
                # Lines are timestamped to the second: within the same second a
                # specific admission rule (guard/residency) beats the generic
                # predicted-ratio routing_check emitted 1 ms earlier.
                key=lambda c: (c[0], 0 if c[1] == "predicted_ratio" else 1),
            )
            if candidates
            else None
        )
        ev["admission_rule"] = best[1] if best else None
        ev["admission_kv"] = best[2] if best else {}
        ev["classification"] = classify(ev, best[2] if best else None)
        # AC1: restore outcome for a residency admit (was a slot_ratio_seed
        # restore attempted for this session before the eviction, and found?).
        seed_cand = [
            (stamp, outcome)
            for stamp, outcome in seed_outcomes.get(ev["session"], [])
            if 0 <= (ev["ts"] - stamp).total_seconds() <= LOOKBACK_S
        ]
        best_seed = max(seed_cand, key=lambda c: c[0]) if seed_cand else None
        ev["restore_outcome"] = best_seed[1] if best_seed else None

    def elapsed(rows):
        vals = []
        for r in rows:
            try:
                vals.append(float(r.get("elapsed_s", "")))
            except (TypeError, ValueError):
                continue
        return vals

    by_rule = Counter(e["admission_rule"] or "unattributed" for e in evictions)
    by_class = Counter(e["classification"] for e in evictions)
    per_rule: dict[str, dict] = {}
    for rule in by_rule:
        rows = [e for e in evictions if (e["admission_rule"] or "unattributed") == rule]
        vals = elapsed(rows)
        per_rule[rule] = {
            "count": len(rows),
            "elapsed_mean_s": round(statistics.mean(vals), 1) if vals else None,
            "elapsed_median_s": round(statistics.median(vals), 1) if vals else None,
            "elapsed_max_s": round(max(vals), 1) if vals else None,
            "classes": dict(Counter(e["classification"] for e in rows)),
        }

    # AC2: eviction rate per admitted session, split by admit source.
    admitted_sessions: dict[str, set[str]] = defaultdict(set)
    for sess, rows in decisions.items():
        for _stamp, rule, _adm_kv in rows:
            if not rule.startswith("refused:"):
                admitted_sessions[rule].add(sess)
    evicted_sessions: dict[str, set[str]] = defaultdict(set)
    for e in evictions:
        if e["admission_rule"]:
            evicted_sessions[e["admission_rule"]].add(e["session"] or "")
    eviction_rate = {
        rule: round(
            len(evicted_sessions.get(rule, set())) / len(sessions_set), 4
        )
        for rule, sessions_set in sorted(admitted_sessions.items())
        if sessions_set
    }
    admitted_sessions_by_rule = {
        rule: len(sessions_set) for rule, sessions_set in sorted(admitted_sessions.items())
    }
    evicted_sessions_by_rule = {
        rule: len(s) for rule, s in sorted(evicted_sessions.items())
    }
    recorded_prefix_restore = Counter(
        e["restore_outcome"] or "none"
        for e in evictions
        if e["admission_rule"] == "residency_admit:recorded_prefix"
    )

    hours = max((until - since).total_seconds() / 3600.0, 1e-9)

    def _num(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _band(tokens: float | None) -> str:
        if tokens is None:
            return "unknown"
        if tokens < 10_000:
            return "lt_10k"
        if tokens < 30_000:
            return "10k_30k"
        if tokens < 60_000:
            return "30k_60k"
        return "ge_60k"

    def _err_stats(pairs: list[tuple[float, float]]) -> dict | None:
        if not pairs:
            return None
        errs = sorted(obs - eta for eta, obs in pairs)
        idx = min(len(errs) - 1, int(round(0.9 * (len(errs) - 1))))
        return {
            "samples": len(pairs),
            "median_predicted_s": round(statistics.median([p[0] for p in pairs]), 1),
            "median_observed_s": round(statistics.median([p[1] for p in pairs]), 1),
            "median_error_s": round(statistics.median(errs), 1),
            "p90_error_s": round(errs[idx], 1),
        }

    error_pairs: list[tuple[float, float]] = []
    error_by_band: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for e in evictions:
        eta = _num(e["admission_kv"].get("eta_prefill_s"))
        obs = _num(e.get("elapsed_s"))
        if eta is None or obs is None:
            continue
        error_pairs.append((eta, obs))
        error_by_band[_band(_num(e["admission_kv"].get("new_tokens")))].append((eta, obs))

    return {
        "window_start": since.strftime("%Y-%m-%d %H:%M:%S"),
        "window_end": until.strftime("%Y-%m-%d %H:%M:%S"),
        "hours": round(hours, 2),
        "evictions": len(evictions),
        "evictions_per_h": round(len(evictions) / hours, 1),
        "by_admission_rule": dict(by_rule.most_common()),
        "by_classification": dict(by_class.most_common()),
        "per_rule": per_rule,
        "admitted_sessions_by_rule": admitted_sessions_by_rule,
        "evicted_sessions_by_rule": evicted_sessions_by_rule,
        "eviction_rate_by_rule": eviction_rate,
        "recorded_prefix_restore_outcomes": dict(recorded_prefix_restore),
        "eta_error_stats": _err_stats(error_pairs),
        "eta_error_by_prompt_shape": {
            band: stats
            for band, rows in sorted(error_by_band.items())
            if (stats := _err_stats(rows)) is not None
        },
        "elapsed_median_s": (
            round(statistics.median(elapsed(evictions)), 1)
            if elapsed(evictions)
            else None
        ),
        "sessions": len({e["session"] for e in evictions if e["session"]}),
        "detail": [
            {
                "ts": e["ts"].strftime("%H:%M:%S"),
                "session": e["session"],
                "elapsed_s": e.get("elapsed_s"),
                "admission_rule": e["admission_rule"],
                "classification": e["classification"],
                "new_tokens": e["admission_kv"].get("new_tokens"),
                "eta_prefill_s": e["admission_kv"].get("eta_prefill_s"),
                "deadline_s": e["admission_kv"].get("deadline_s"),
                "restore_outcome": e.get("restore_outcome"),
            }
            for e in evictions
        ],
    }


def markdown(result: dict) -> str:
    lines = [
        f"# Prefill-ETA evictions {result['window_start']} → {result['window_end']}",
        "",
        f"{result['evictions']} evictions in {result['hours']} h "
        f"({result['evictions_per_h']}/h) across {result['sessions']} sessions; "
        f"median lease {result['elapsed_median_s']} s of discarded work.",
        "",
        "| admitting rule | count | median s | max s | oversized | eta_error | no prediction |",
        "|---|---|---|---|---|---|---|",
    ]
    for rule, data in sorted(result["per_rule"].items(), key=lambda kv: -kv[1]["count"]):
        cls = data["classes"]
        lines.append(
            f"| {rule} | {data['count']} | {data['elapsed_median_s']} | "
            f"{data['elapsed_max_s']} | {cls.get('oversized', 0)} | "
            f"{cls.get('eta_error', 0)} | {cls.get('no_prediction', 0)} |"
        )
    lines.append("")
    if result.get("eviction_rate_by_rule"):
        lines += [
            "## Eviction rate per admitted session, by admit source (AC2)",
            "",
            "| admit source | admitted sessions | evicted sessions | eviction rate |",
            "|---|---:|---:|---:|",
        ]
        ev = result.get("evicted_sessions_by_rule", {})
        for rule, admitted in result["eviction_rate_by_rule"].items():
            n_ev = ev.get(rule, 0)
            lines.append(f"| {rule} | {result['admitted_sessions_by_rule'].get(rule, 0)} | {n_ev} | {admitted * 100:.1f} % |")
        lines.append("")
        if result.get("recorded_prefix_restore_outcomes"):
            lines.append(
                "restore outcomes for evicted recorded_prefix admits: "
                + ", ".join(f"{k} {v}" for k, v in result["recorded_prefix_restore_outcomes"].items())
                + "."
            )
            lines.append("")
    if result.get("eta_error_stats"):
        s = result["eta_error_stats"]
        lines += [
            "## Predicted-vs-observed prefill error (evicted population)",
            "",
            f"{s['samples']} evictions carry both a predicted `eta_prefill_s` and an "
            f"observed `elapsed_s`: median predicted {s['median_predicted_s']} s, "
            f"median observed {s['median_observed_s']} s, median error "
            f"(observed - predicted) {s['median_error_s']} s, p90 error {s['p90_error_s']} s.",
            "",
            "| prompt shape (new_tokens) | evictions | median error s | p90 error s |",
            "|---|---:|---:|---:|",
        ]
        for band, b in result.get("eta_error_by_prompt_shape", {}).items():
            lines.append(
                f"| {band} | {b['samples']} | {b['median_error_s']} | {b['p90_error_s']} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=Path("/var/log/llama-proxy"))
    ap.add_argument("--since", help="window start (default: last restart attribution)")
    ap.add_argument("--until", help="window end (default: now)")
    ap.add_argument("--hours", type=float, help="look back N hours from --until")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    if not discover_proxy_log_files(args.log_dir):
        print(f"no proxy logs under {args.log_dir}", file=sys.stderr)
        return 2

    now = dt.datetime.now().replace(microsecond=0)
    until = now
    if args.until:
        until = dt.datetime.strptime(args.until, "%Y-%m-%d %H:%M:%S")
    since = None
    if args.hours:
        since = until - dt.timedelta(hours=args.hours)
    elif args.since:
        since = dt.datetime.strptime(args.since, "%Y-%m-%d %H:%M:%S")
    else:
        since = latest_restart(args.log_dir)
        if since is None:
            print("no restart attribution; pass --since or --hours", file=sys.stderr)
            return 2

    result = analyse(args.log_dir, since, until)
    if args.json:
        print(json.dumps(result, indent=2))
    elif args.markdown:
        print(markdown(result))
    else:
        print(markdown(result))
        print(json.dumps({k: v for k, v in result.items() if k != "detail"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
