#!/usr/bin/env python3
"""Evaluate the pre-registered slot steal/reuse verdict for one 24 h window.

Why this exists (LP-0MXBDSR3L003TNUT)
------------------------------------

The steal rule is committed *before* the measurement window is read
(``.pi/skills/proxy-usage-analysis/REFERENCE.md``, section "Pre-registered steal
threshold", parent LP-0MVWPK2VH008YWBD), so the verdict may be tightened but
never loosened. It was still a hand-run exercise: two PromQL queries, two
arithmetic steps, one prose verdict. This tool makes it one command.

The committed reuse-share query carried a defect that this tool's pinned
expressions correct::

    sum(rate(llama_prefix_cache_reuse_total{outcome="reused"}[24h]))
      / clamp_min(sum(rate(llama_prefix_cache_reuse_total[24h])), 1)

``clamp_min`` clamps a **per-second rate** to a minimum of 1, so for real
traffic the denominator was always 1 and the expression stopped being a share —
it returned 0.0342 for a window whose counters say 2956 / 3172 = 0.932, i.e. a
spurious "reuse ≤ 50 %" and a manufactured "steal is real" verdict. Both terms
are now ``increase(...[24h])``; the one-sided ``clamp_min(..., 1)`` denominator
guard is kept so a zero-turn window cannot divide by zero, and a zero-count
window is reported ``n/a`` (never a fabricated 0).

What is measured
----------------

* ``reuse_share`` — ``reused / clamp_min(total, 1)``, i.e.
  ``reused / (reused + cold)`` over the exact window (the committed definition:
  "share of served local streams that reused any prefix, 1 = all reused").
* ``steals_per_100_local_turns`` — ``100 * steals / clamp_min(total, 1)``, the
  committed expression, plus the per-``reason`` steal split.
* condition (a) — ``>= 5`` steals per 100 local turns.
* condition (b) — size-filtered aggregate prefix reuse ``<= 50 %`` for prompts
  ``> 20,000`` tokens, sustained across at least two sessions. The figure comes
  from ``scripts/size_filtered_prefix_reuse.py`` for the identical window (the
  live counter carries no prompt-size label); without it, condition (b) is
  ``n/a`` — never inferred from the whole-window share.

Pre-registered constants (source of truth: the REFERENCE.md section named
above). They are pinned by ``tests/test_slot_steal_verdict.py`` against that
document, so loosening either the code or the doc fails the suite.

Missing/empty series render ``n/a`` and an explicit ``not demonstrated``
outcome — never ``0`` and never ``met``.

Usage::

    ./scripts/slot_steal_verdict.py --window-end "2026-12-11 00:00" --json

Exit codes: 0 — a report was produced (including ``n/a`` verdicts);
1 — Prometheus unreachable (the report is still printed, with ``n/a``);
2 — usage/window error (the window must be the committed 24 h).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shlex
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from size_filtered_prefix_reuse import analyse as size_filtered_analyse  # noqa: E402

# ---------------------------------------------------------------------------
# Pre-registered rule — REFERENCE.md, "Pre-registered steal threshold".
# ---------------------------------------------------------------------------

#: (a) steal/eviction events per 100 local turns at or above which steal is real.
STEAL_PER_100_TURNS_THRESHOLD = 5.0
#: (b) size-filtered aggregate prefix reuse (%) at or below which steal is real.
LARGE_PROMPT_REUSE_THRESHOLD_PCT = 50.0
#: (b) prompt-size cut in tokens (strict ``>``), the pre-registered wording.
LARGE_PROMPT_MIN_TOKENS = 20_000
#: The pre-registered measurement window, in hours.
WINDOW_HOURS = 24

#: (b) "sustained across at least two sessions sharing a pool of one".
CONDITION_B_MIN_SESSIONS = 2

WINDOW_SECONDS = WINDOW_HOURS * 3600
#: PromQL range selector for the committed window (verbatim ``[24h]``).
WINDOW_RANGE = f"[{WINDOW_HOURS}h]"
#: Allowed drift, in seconds, between an explicit ``--start/--end`` and 24 h.
WINDOW_TOLERANCE_S = 1.0

DEFAULT_PROMETHEUS_URL = "http://127.0.0.1:9090"
DEFAULT_PROMETHEUS_TIMEOUT = 10.0
DEFAULT_LOG_DIR = "/var/log/llama-proxy"

REUSE_COUNTER = "llama_prefix_cache_reuse_total"
STEAL_COUNTER = "llama_slot_steal_total"
OUTCOME_REUSED = "reused"
OUTCOME_COLD = "cold"

REFERENCE_DOC = ".pi/skills/proxy-usage-analysis/REFERENCE.md"
SOURCE_OF_TRUTH = (
    f"{REFERENCE_DOC} — section 'Pre-registered steal threshold'"
)
REUSE_DEFINITION = (
    "share of served local streams that reused any prefix (1 = all reused): "
    "reused / (reused + cold)"
)
LOCAL_TURNS_DEFINITION = (
    "every counted stream — a served local stream is either reused or cold, so "
    "local turns = reused + cold = sum(increase(llama_prefix_cache_reuse_total))"
)

_TS_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d")


# ---------------------------------------------------------------------------
# Pinned expressions — the executable form of the committed queries.
# ---------------------------------------------------------------------------


def reuse_numerator_query(window_range: str = WINDOW_RANGE) -> str:
    """``sum(increase(...{outcome="reused"}[24h]))`` — reused streams."""
    return f'sum(increase({REUSE_COUNTER}{{outcome="{OUTCOME_REUSED}"}}{window_range}))'


def reuse_denominator_query(window_range: str = WINDOW_RANGE) -> str:
    """``sum(increase(...[24h]))`` — every counted stream (local turns)."""
    return f"sum(increase({REUSE_COUNTER}{window_range}))"


def cold_query(window_range: str = WINDOW_RANGE) -> str:
    """``sum(increase(...{outcome="cold"}[24h]))`` — full re-prefills."""
    return f'sum(increase({REUSE_COUNTER}{{outcome="{OUTCOME_COLD}"}}{window_range}))'


def steals_query(window_range: str = WINDOW_RANGE) -> str:
    """``sum(increase(llama_slot_steal_total[24h]))`` — steal/eviction events."""
    return f"sum(increase({STEAL_COUNTER}{window_range}))"


def steal_split_query(window_range: str = WINDOW_RANGE) -> str:
    """Steal/eviction increase per eviction ``reason``."""
    return f"sum by (reason) (increase({STEAL_COUNTER}{window_range}))"


def reuse_share_expression(window_range: str = WINDOW_RANGE) -> str:
    """The committed reuse-share query, corrected to ``increase`` (AC-pinned)."""
    return (
        f'sum(increase({REUSE_COUNTER}{{outcome="{OUTCOME_REUSED}"}}{window_range}))\n'
        f"  / clamp_min(sum(increase({REUSE_COUNTER}{window_range})), 1)"
    )


def steals_per_100_expression(window_range: str = WINDOW_RANGE) -> str:
    """The committed steals-per-100-local-turns query."""
    return (
        f"100 * sum(increase({STEAL_COUNTER}{window_range}))\n"
        f"  / clamp_min(sum(increase({REUSE_COUNTER}{window_range})), 1)"
    )


# ---------------------------------------------------------------------------
# Prometheus access (read-only: one instant GET per expression).
# ---------------------------------------------------------------------------


def prometheus_query(
    prometheus_url: str,
    query: str,
    when: dt.datetime,
    timeout: float = DEFAULT_PROMETHEUS_TIMEOUT,
) -> tuple[list[dict] | None, str | None, bool]:
    """Evaluate *query* at *when*; return ``(result, reason, reachable)``.

    ``result`` is ``None`` whenever the figure is unavailable, and *reason* says
    why — a missing series, an unreachable endpoint and a malformed response are
    all unavailability, never a guessed value. *reachable* is ``False`` only for
    a transport failure, so the caller can distinguish "no data" (a legitimate
    ``n/a`` verdict) from "Prometheus is down" (an error exit).
    """
    # Event timestamps are naive local time; ``timestamp()`` maps them the same
    # way the operator's shell clock does.
    params = urllib.parse.urlencode({"query": query, "time": f"{when.timestamp():.0f}"})
    url = f"{prometheus_url.rstrip('/')}/api/v1/query?{params}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        return None, f"prometheus unreachable at {prometheus_url}: {exc}", False
    except (ValueError, UnicodeDecodeError) as exc:
        return None, f"prometheus response was not valid JSON: {exc}", True
    if not isinstance(payload, dict) or payload.get("status") != "success":
        error = payload.get("error") if isinstance(payload, dict) else payload
        return None, f"prometheus query failed: {error!r}", True
    result = (payload.get("data") or {}).get("result") or []
    if not result:
        return None, "no series in the window", True
    return result, None, True


def _sample_value(item: dict) -> float | None:
    """Read one instant vector sample's numeric value, or ``None``."""
    try:
        value = float(item["value"][1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _scalar_query(
    prometheus_url: str,
    query: str,
    when: dt.datetime,
    timeout: float,
) -> tuple[float | None, str | None, bool]:
    """As :func:`prometheus_query`, reduced to one scalar."""
    result, reason, reachable = prometheus_query(prometheus_url, query, when, timeout)
    if result is None:
        return None, reason, reachable
    value = _sample_value(result[0])
    if value is None:
        return None, f"prometheus returned an unreadable sample for {query}", reachable
    return value, None, reachable


# ---------------------------------------------------------------------------
# Arithmetic — the committed definitions, with the zero-denominator guard.
# ---------------------------------------------------------------------------


def reuse_share(reused: float | None, total: float | None) -> float | None:
    """``reused / clamp_min(total, 1)``; ``None`` for an empty window.

    ``clamp_min`` exists for division safety, not for reporting: a window that
    counted no stream is ``n/a``, because "0 % reuse" would be a fabricated
    figure rather than evidence of thrash.
    """
    if reused is None or total is None or total <= 0:
        return None
    return reused / max(total, 1.0)


def steals_per_100_local_turns(
    steals: float | None, local_turns: float | None
) -> float | None:
    """``100 * steals / clamp_min(local_turns, 1)``; ``None`` for an empty window."""
    if steals is None or local_turns is None or local_turns <= 0:
        return None
    return 100.0 * steals / max(local_turns, 1.0)


def _percent(share: float | None) -> float | None:
    return None if share is None else round(share * 100.0, 2)


# ---------------------------------------------------------------------------
# The two pre-registered conditions and the verdict.
# ---------------------------------------------------------------------------


def evaluate_condition_a(
    observed: float | None, *, reason: str | None = None
) -> dict:
    """Condition (a): ``>= 5`` steal events per 100 local turns."""
    condition = {
        "id": "a",
        "description": (
            f"at least {STEAL_PER_100_TURNS_THRESHOLD:g} steal events per 100 local turns"
        ),
        "threshold": STEAL_PER_100_TURNS_THRESHOLD,
        "comparison": ">=",
        "observed": observed,
        "status": "n/a",
        "met": False,
        "detail": reason or "no steal/local-turn series in the window",
    }
    if observed is None:
        return condition
    met = observed >= STEAL_PER_100_TURNS_THRESHOLD
    condition["status"] = "met" if met else "not met"
    condition["met"] = met
    condition["detail"] = (
        f"{observed:.4g} steals per 100 local turns "
        f"{'>=' if met else '<'} {STEAL_PER_100_TURNS_THRESHOLD:g}"
    )
    return condition


def evaluate_condition_b(
    reuse_pct: float | None,
    sessions_in_cohort: int | None,
    *,
    reason: str | None = None,
) -> dict:
    """Condition (b): size-filtered reuse ``<= 50 %`` across >= 2 sessions."""
    condition = {
        "id": "b",
        "description": (
            f"aggregate prefix reuse <= {LARGE_PROMPT_REUSE_THRESHOLD_PCT:g} % for "
            f"prompts > {LARGE_PROMPT_MIN_TOKENS:,} tokens, sustained across at least "
            f"{CONDITION_B_MIN_SESSIONS} sessions"
        ),
        "threshold": LARGE_PROMPT_REUSE_THRESHOLD_PCT,
        "comparison": "<=",
        "min_prompt_tokens": LARGE_PROMPT_MIN_TOKENS,
        "min_sessions": CONDITION_B_MIN_SESSIONS,
        "observed": reuse_pct,
        "sessions_in_cohort": sessions_in_cohort,
        "status": "n/a",
        "met": False,
        "detail": reason or "size-filtered reuse for prompts > 20,000 tokens unavailable",
    }
    if reuse_pct is None:
        return condition
    if sessions_in_cohort is None or sessions_in_cohort < CONDITION_B_MIN_SESSIONS:
        condition["status"] = "not met"
        condition["detail"] = (
            f"{reuse_pct:.2f} % reuse for prompts > {LARGE_PROMPT_MIN_TOKENS:,} tokens, "
            f"but {sessions_in_cohort or 0} session(s) in the cohort — a single session "
            "cannot demonstrate a steal"
        )
        return condition
    met = reuse_pct <= LARGE_PROMPT_REUSE_THRESHOLD_PCT
    condition["status"] = "met" if met else "not met"
    condition["met"] = met
    condition["detail"] = (
        f"{reuse_pct:.2f} % reuse for prompts > {LARGE_PROMPT_MIN_TOKENS:,} tokens "
        f"{'<=' if met else '>'} {LARGE_PROMPT_REUSE_THRESHOLD_PCT:g} % "
        f"across {sessions_in_cohort} session(s)"
    )
    return condition


def compute_verdict(conditions: dict[str, dict]) -> dict:
    """One-line verdict: either condition holding means steal is real."""
    met = [condition["id"] for condition in conditions.values() if condition["status"] == "met"]
    unavailable = [
        condition["id"] for condition in conditions.values() if condition["status"] == "n/a"
    ]
    if met:
        status = "demonstrated"
        headline = "steal DEMONSTRATED"
    elif unavailable:
        # Insufficient evidence must never read as a clean "not demonstrated".
        status = "not demonstrated (insufficient data)"
        headline = "steal NOT demonstrated (insufficient data)"
    else:
        status = "not demonstrated"
        headline = "steal NOT demonstrated"
    evidence = "; ".join(
        f"({condition['id']}) {condition['detail']}" for condition in conditions.values()
    )
    return {"status": status, "one_line": f"{headline} — {evidence}"}


# ---------------------------------------------------------------------------
# Condition (b)'s size-filtered figure (reuses the tested sibling tool).
# ---------------------------------------------------------------------------


def size_filtered_figure(
    log_dir: Path | str | None,
    *,
    start: dt.datetime,
    end: dt.datetime,
    enabled: bool,
    timeout: float,
) -> dict:
    """Return condition (b)'s size-filtered reuse percentage, or why not."""
    figure = {
        "available": False,
        "reuse_pct": None,
        "sessions_in_cohort": None,
        "samples": None,
        "min_prompt_tokens": LARGE_PROMPT_MIN_TOKENS,
        "source": "scripts/size_filtered_prefix_reuse.py",
        "definition": None,
        "reason": None,
    }
    if not enabled:
        figure["reason"] = "size-filtered figure not computed (--no-size-filtered)"
        return figure
    if log_dir is None or not Path(log_dir).is_dir():
        figure["reason"] = f"no proxy logs at {log_dir}"
        return figure
    try:
        report = size_filtered_analyse(
            Path(log_dir),
            since=start,
            until=end,
            min_prompt_tokens=LARGE_PROMPT_MIN_TOKENS,
            inclusive=False,
            prometheus_url=None,
            prometheus_timeout=timeout,
        )
    except Exception as exc:  # never let an analysis failure fabricate a figure
        figure["reason"] = f"size-filtered analysis failed: {exc}"
        return figure
    cohort = report.get("cohort") or {}
    figure["samples"] = cohort.get("samples")
    figure["sessions_in_cohort"] = cohort.get("sessions_in_cohort")
    figure["definition"] = (report.get("definition") or {}).get("recorded_for_condition_b")
    reuse_pct = cohort.get("aggregate_reuse_pct")
    if reuse_pct is None or not cohort.get("samples"):
        figure["reason"] = (
            "empty size-filtered cohort — no measured prompt above "
            f"{LARGE_PROMPT_MIN_TOKENS:,} tokens in the window"
        )
        return figure
    figure["available"] = True
    figure["reuse_pct"] = reuse_pct
    return figure


# ---------------------------------------------------------------------------
# Report assembly.
# ---------------------------------------------------------------------------


def parse_bound(text: str) -> dt.datetime:
    """Parse a window bound (ISO 8601, or ``YYYY-MM-DD HH:MM[:SS]``)."""
    try:
        return dt.datetime.fromisoformat(text)
    except ValueError:
        pass
    for fmt in _TS_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"could not parse time {text!r} (use 'YYYY-MM-DD HH:MM[:SS]')")


def resolve_window(
    *,
    window_end: str | None = None,
    start: str | None = None,
    end: str | None = None,
    now: dt.datetime | None = None,
) -> tuple[dt.datetime, dt.datetime]:
    """Resolve the one pre-registered 24 h window ``[start, end)``."""
    now = now or dt.datetime.now()
    if window_end is not None and (start is not None or end is not None):
        raise ValueError("--window-end cannot be combined with --start/--end")
    if window_end is not None:
        end_dt = parse_bound(window_end)
        start_dt = end_dt - dt.timedelta(hours=WINDOW_HOURS)
    elif start is not None or end is not None:
        if start is None or end is None:
            raise ValueError("--start and --end must be given together")
        start_dt = parse_bound(start)
        end_dt = parse_bound(end)
        if end_dt <= start_dt:
            raise ValueError("--end must be after --start")
        span_s = (end_dt - start_dt).total_seconds()
        if abs(span_s - WINDOW_SECONDS) > WINDOW_TOLERANCE_S:
            raise ValueError(
                f"the pre-registered window is {WINDOW_HOURS} h; got {span_s / 3600:.3f} h "
                "(use --window-end for a rolling window)"
            )
    else:
        end_dt = now
        start_dt = end_dt - dt.timedelta(hours=WINDOW_HOURS)
    if end_dt > now:
        raise ValueError(
            f"window end {end_dt.isoformat(sep=' ')} is in the future: the "
            f"{WINDOW_HOURS} h pre-registered window must be complete"
        )
    return start_dt, end_dt


def build_report(
    *,
    start: dt.datetime,
    end: dt.datetime,
    prometheus_url: str,
    prometheus_timeout: float = DEFAULT_PROMETHEUS_TIMEOUT,
    log_dir: Path | str | None = DEFAULT_LOG_DIR,
    size_filtered: bool = True,
) -> dict:
    """Query both counters for ``[start, end)`` and evaluate the rule."""
    reachable = True
    values: dict[str, float | None] = {}
    reasons: dict[str, str | None] = {}
    for key, query in (
        ("reused", reuse_numerator_query()),
        ("cold", cold_query()),
        ("total", reuse_denominator_query()),
        ("steals", steals_query()),
    ):
        value, reason, ok = _scalar_query(prometheus_url, query, end, prometheus_timeout)
        reachable = reachable and ok
        values[key] = value
        reasons[key] = reason

    split_rows, split_reason, split_ok = prometheus_query(
        prometheus_url, steal_split_query(), end, prometheus_timeout
    )
    reachable = reachable and split_ok
    per_reason: dict[str, float] = {}
    for row in split_rows or []:
        reason_label = (row.get("metric") or {}).get("reason") or "unknown"
        value = _sample_value(row)
        if value is None:
            continue
        per_reason[reason_label] = round(per_reason.get(reason_label, 0.0) + value, 3)
    per_reason = dict(sorted(per_reason.items(), key=lambda item: (-item[1], item[0])))

    reused, cold, total, steals = (
        values["reused"],
        values["cold"],
        values["total"],
        values["steals"],
    )
    share = reuse_share(reused, total)
    per_100 = steals_per_100_local_turns(steals, total)
    outcome_sum = None if reused is None or cold is None else reused + cold
    matches = (
        None
        if outcome_sum is None or total is None
        else abs(outcome_sum - total) <= 1e-6 * max(1.0, abs(total))
    )

    figure = size_filtered_figure(
        log_dir,
        start=start,
        end=end,
        enabled=size_filtered,
        timeout=prometheus_timeout,
    )
    conditions = {
        "a": evaluate_condition_a(
            per_100,
            reason=None
            if per_100 is not None
            else (reasons["steals"] or reasons["total"] or "no steal/local-turn series"),
        ),
        "b": evaluate_condition_b(
            figure["reuse_pct"],
            figure["sessions_in_cohort"],
            reason=figure["reason"],
        ),
    }

    return {
        "tool": "slot_steal_verdict.py",
        "generated_at": dt.datetime.now().isoformat(sep=" ", timespec="seconds"),
        "command": None,
        "label": None,
        "source_of_truth": SOURCE_OF_TRUTH,
        "window": {
            "start": start.isoformat(sep=" "),
            "end": end.isoformat(sep=" "),
            "hours": WINDOW_HOURS,
            "range": WINDOW_RANGE,
            "seconds": WINDOW_SECONDS,
            "query_time": end.isoformat(sep=" "),
        },
        "thresholds": {
            "steals_per_100_local_turns": STEAL_PER_100_TURNS_THRESHOLD,
            "large_prompt_reuse_pct": LARGE_PROMPT_REUSE_THRESHOLD_PCT,
            "large_prompt_min_tokens": LARGE_PROMPT_MIN_TOKENS,
            "window_hours": WINDOW_HOURS,
            "condition_b_min_sessions": CONDITION_B_MIN_SESSIONS,
        },
        "prometheus": {
            "url": prometheus_url,
            "reachable": reachable,
            "timeout_s": prometheus_timeout,
        },
        "reuse_share": share,
        "reuse_share_pct": _percent(share),
        "reuse": {
            "reused": reused,
            "cold": cold,
            "total": total,
            "outcome_sum": outcome_sum,
            "outcome_sum_matches_total": matches,
            "definition": REUSE_DEFINITION,
            "numerator_query": reuse_numerator_query(),
            "denominator_query": reuse_denominator_query(),
            "pinned_expression": reuse_share_expression(),
            "unavailable_reason": reasons["reused"] or reasons["total"],
        },
        "steals_per_100_local_turns": per_100,
        "steals": {
            "total": steals,
            "local_turns": total,
            "local_turns_definition": LOCAL_TURNS_DEFINITION,
            "numerator_query": steals_query(),
            "denominator_query": reuse_denominator_query(),
            "pinned_expression": steals_per_100_expression(),
            "split_query": steal_split_query(),
            "split_unavailable_reason": split_reason,
            "unavailable_reason": reasons["steals"] or reasons["total"],
        },
        "per_reason_steal_split": per_reason,
        "size_filtered": figure,
        "conditions": conditions,
        "verdict": compute_verdict(conditions),
    }


# ---------------------------------------------------------------------------
# Rendering.
# ---------------------------------------------------------------------------


def _oneline(expression: str) -> str:
    """Collapse a two-line pinned expression onto one rendering line."""
    return " ".join(part.strip() for part in expression.splitlines())


def _render(report: dict) -> str:
    window = report["window"]
    reuse = report["reuse"]
    steals = report["steals"]
    conditions = report["conditions"]
    verdict = report["verdict"]
    lines = [
        "Pre-registered slot steal/reuse verdict",
        "=" * 40,
        f"window          : {window['start']} -> {window['end']} "
        f"({window['hours']} h, {window['range']})",
        f"prometheus      : {report['prometheus']['url']} "
        f"({'reachable' if report['prometheus']['reachable'] else 'UNREACHABLE'})",
        f"command         : {report['command']}",
        "",
    ]
    if report["reuse_share"] is None:
        lines.append(
            f"reuse share     : n/a — {reuse['unavailable_reason']}"
        )
    else:
        lines.append(
            f"reuse share     : {report['reuse_share_pct']} % "
            f"(reused {reuse['reused']:,.1f} / total {reuse['total']:,.1f})"
        )
    if report["steals_per_100_local_turns"] is None:
        lines.append(f"steals          : n/a — {steals['unavailable_reason']}")
    else:
        lines.append(
            f"steals          : {steals['total']:,.1f} per window = "
            f"{report['steals_per_100_local_turns']:.4g} per 100 local turns "
            f"(local turns {steals['local_turns']:,.1f})"
        )
    if report["per_reason_steal_split"]:
        split = ", ".join(
            f"{reason} {count:g}" for reason, count in report["per_reason_steal_split"].items()
        )
        lines.append(f"per reason      : {split}")
    else:
        lines.append(
            f"per reason      : n/a — {steals['split_unavailable_reason'] or 'no steal series'}"
        )
    lines.append("")
    for condition_id in ("a", "b"):
        condition = conditions[condition_id]
        lines.append(f"condition ({condition_id})   : {condition['status']} — {condition['detail']}")
    lines.append("")
    lines.append(f"verdict         : {verdict['one_line']}")
    lines.append("")
    lines.append(f"queries         : reuse  {_oneline(reuse['pinned_expression'])}")
    lines.append(f"                  steals {_oneline(steals['pinned_expression'])}")
    lines.append(f"source of truth : {report['source_of_truth']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="slot_steal_verdict.py",
        description=(
            "Evaluate the pre-registered slot steal/reuse verdict for one exact "
            "24 h window (a) steals per 100 local turns and (b) size-filtered "
            "reuse for prompts > 20,000 tokens."
        ),
        epilog=(
            "Example: slot_steal_verdict.py --window-end '2026-12-11 00:00' --json"
        ),
    )
    parser.add_argument(
        "--window-end",
        help="end of the 24 h window (default: now); the window starts 24 h earlier",
    )
    parser.add_argument(
        "--start",
        help="explicit window start (requires --end; the span must be exactly 24 h)",
    )
    parser.add_argument(
        "--end",
        help="explicit window end (requires --start; must not be in the future)",
    )
    parser.add_argument(
        "--prometheus-url",
        default=DEFAULT_PROMETHEUS_URL,
        help=f"Prometheus base URL (default {DEFAULT_PROMETHEUS_URL})",
    )
    parser.add_argument(
        "--prometheus-timeout",
        type=float,
        default=DEFAULT_PROMETHEUS_TIMEOUT,
        help=f"Prometheus request timeout in seconds (default {DEFAULT_PROMETHEUS_TIMEOUT:g})",
    )
    parser.add_argument(
        "--log-dir",
        default=DEFAULT_LOG_DIR,
        help=(
            "proxy log directory for condition (b)'s size-filtered figure "
            f"(default {DEFAULT_LOG_DIR})"
        ),
    )
    parser.add_argument(
        "--no-size-filtered",
        action="store_true",
        help=(
            "skip the size-filtered figure; condition (b) is then n/a, never "
            "inferred from the whole-window counter share and never met"
        ),
    )
    parser.add_argument("--label", help="free-form label recorded in the output")
    parser.add_argument("--output", help="write the JSON report here")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)

    try:
        start, end = resolve_window(
            window_end=args.window_end, start=args.start, end=args.end
        )
    except ValueError as exc:
        parser.error(str(exc))

    report = build_report(
        start=start,
        end=end,
        prometheus_url=args.prometheus_url,
        prometheus_timeout=args.prometheus_timeout,
        log_dir=args.log_dir,
        size_filtered=not args.no_size_filtered,
    )
    report["label"] = args.label
    report["command"] = " ".join(
        [
            "scripts/slot_steal_verdict.py",
            *(
                [f"--start {shlex.quote(args.start)}", f"--end {shlex.quote(args.end)}"]
                if args.start is not None
                else [f"--window-end {shlex.quote(args.window_end or 'now')}"]
            ),
            f"--prometheus-url {shlex.quote(args.prometheus_url)}",
            f"--prometheus-timeout {args.prometheus_timeout:g}",
            f"--log-dir {shlex.quote(str(args.log_dir))}",
            *(["--no-size-filtered"] if args.no_size_filtered else []),
            *([f"--label {shlex.quote(args.label)}"] if args.label else []),
        ]
    )
    if args.output:
        Path(args.output).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else _render(report))
    return 0 if report["prometheus"]["reachable"] else 1


if __name__ == "__main__":
    sys.exit(main())
