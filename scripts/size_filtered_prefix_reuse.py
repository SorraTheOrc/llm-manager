#!/usr/bin/env python3
"""Reproduce pre-registered condition (b): prefix reuse for prompts > 20 000 tokens.

Why this exists (LP-0MXBDSSHG001GI86)
-------------------------------------

The pre-registered steal rule (``.pi/skills/proxy-usage-analysis/REFERENCE.md``,
parent LP-0MVWPK2VH008YWBD) makes condition (b) actionable only if the
**size-filtered** reuse figure can be recomputed for an arbitrary window:

    (b) measured aggregate prefix reuse ≤ 50 % for prompts > 20,000 tokens,
        sustained across at least two sessions sharing a pool of one.

The nightly report's ``prompt_cache_hit_ratio`` is a **median over every prompt
size** — it carries no prompt-size cut — and the ``llama_prefix_cache_reuse_total``
counter carries no prompt-size label (cardinality), so neither answers (b)
directly. The raw material is the per-dispatch ``dispatch_first_byte_ms`` line,
which already carries the proxy's prompt estimate, its measured ``cached_ratio``
and the session::

    dispatch_first_byte_ms=65394.3 dispatch_to_first_byte_ms=65392.6 \\
      cache_state=restored cached_ratio=0.879 queue_wait_ms=1.7 \\
      session=<uuid> model=<m> priority=<p> estimated_tokens=58797 turn=<8 hex>

This tool filters those lines by prompt size and reports the aggregate reuse
share, its sample count and the per-session breakdown, plus a cross-check of the
**whole-window** (unfiltered) reuse share against the Prometheus counter.

Definitions (recorded verbatim in the output)
---------------------------------------------

``prompt_tokens``
    ``estimated_tokens=`` on the dispatch line — the proxy's routing-time prompt
    estimate. It is what the dispatch line carries; the completion line's
    measured usage is not joined in, so a dispatch is counted once, at dispatch
    time, exactly like the counter.
``measured ratio``
    a prediction is not evidence, so only a **measured** cache ratio enters the
    cohort: ``window_cached_ratio`` when ``window_ratio_basis=measured``, else
    ``cached_ratio`` when ``cache_ratio_basis=measured`` — the same rule the
    nightly report's ``prompt_cache_hit_ratio`` applies (LP-0MXHNAX6N000XIZ7).
    A predicted, absent or pre-provenance (``unrecorded``) ratio is excluded and
    counted with its reason; it is never read as a cold (0 %) sample.
``aggregate reuse`` (the recorded definition for condition (b))
    token-weighted: ``sum(prompt_tokens × cached_ratio) / sum(prompt_tokens)``.
    This is "aggregate prefix reuse" as the pre-registered rule words it.
``stream reuse``
    share of cohort dispatches with ``cached_ratio > 0`` — the like-for-like
    counterpart of the counter (``outcome="reused"`` = any reused prefix), used
    only for the whole-window cross-check.
``filter boundary``
    strict ``prompt_tokens > --min-prompt-tokens`` by default, matching the
    pre-registered "``> 20,000`` tokens" wording: a dispatch estimated at
    exactly 20 000 tokens is **out**. ``--inclusive`` flips it to ``>=``, and
    whichever is in force is printed.

A dispatch with no numeric ``cached_ratio=`` (or no **measured** one) is
**excluded** from the cohort and from the denominator — never counted as a cold
(0 %) sample — and is reported in ``excluded.unmeasured`` with its reason. An
empty cohort renders ``n/a``, never ``0 %``.

Usage::

    ./scripts/size_filtered_prefix_reuse.py \\
        --since "2026-12-10 00:00" --until "2026-12-11 00:00" --json

Exit codes: 0 — measured; 1 — no proxy logs in the window or unexpected error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shlex
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.proxy_logs import (
    iter_proxy_log_lines,
    measure_log_coverage,
    parse_line_timestamp,
)

#: Default prompt-size boundary (tokens), the pre-registered condition (b) cut.
DEFAULT_MIN_PROMPT_TOKENS = 20_000
#: Default tolerance (percentage points) between the logged whole-window reuse
#: share and the Prometheus counter share before the divergence is flagged.
DEFAULT_CROSS_CHECK_TOLERANCE_PP = 10.0
DEFAULT_PROMETHEUS_URL = "http://127.0.0.1:9090"
#: Counter behind the cross-check (no prompt-size label, by design).
REUSE_COUNTER = "llama_prefix_cache_reuse_total"
#: Pre-registered condition (b) reuse ceiling (%).
CONDITION_B_THRESHOLD_PCT = 50.0
#: Sessions required for "sustained across at least two sessions".
CONDITION_B_MIN_SESSIONS = 2

_TS_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d")

#: Local dispatch anchor. ``dispatch_to_first_byte_ms`` does not contain this
#: substring, and quoting cannot confuse it: ``Stream finished`` lines (whose
#: request payloads may quote arbitrary fields) are skipped before matching.
_DISPATCH_ANCHOR_RE = re.compile(r"\bdispatch_first_byte_ms=[0-9.]+")
_SESSION_RE = re.compile(r"\bsession=([A-Za-z0-9_.-]+)")
#: ``estimated_tokens`` is optional in the grammar; a dispatch without it is an
#: unknown-size dispatch (excluded and counted), not a mis-banded one.
_ESTIMATED_TOKENS_RE = re.compile(r"\bestimated_tokens=(\d+)")
#: ``\b`` keeps this from matching inside ``window_cached_ratio=``.
_CACHED_RATIO_RE = re.compile(r"\bcached_ratio=([0-9.]+)")
_WINDOW_CACHED_RATIO_RE = re.compile(r"\bwindow_cached_ratio=([0-9.]+)")
_WINDOW_RATIO_BASIS_RE = re.compile(r"\bwindow_ratio_basis=(\w+)")
_CACHE_RATIO_BASIS_RE = re.compile(r"\bcache_ratio_basis=(\w+)")
#: Basis token stamped when a cache figure is a measurement.
_CACHE_RATIO_BASIS_MEASURED = "measured"
#: Reason for a dispatch line that predates the provenance stamp.
_UNRECORDED_BASIS = "unrecorded"

#: ``session=unknown`` is the proxy's unattributed marker: such a dispatch stays
#: in the aggregate but can never certify a session.
_UNKNOWN_SESSION = "unknown"


def _parse_bound(text: str) -> dt.datetime:
    for fmt in _TS_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(
        f"invalid timestamp {text!r} (expected 'YYYY-MM-DD [HH:MM[:SS]]')"
    )


def _pct(share: float | None) -> float | None:
    return None if share is None else round(share * 100.0, 1)


def _measured_ratio(line: str) -> float | None:
    """The dispatch's **measured** cache ratio, ``None`` when there is none.

    Mirrors the nightly report's ``_measured_cache_ratio``: the resolved window
    ratio wins when it is a measurement (it already folds in the observed
    prefill), else an explicitly ``measured`` ``cached_ratio``. A predicted or
    pre-provenance ratio returns ``None`` — the cohort never treats it as a
    cold ``0.0``.
    """
    window_basis = _WINDOW_RATIO_BASIS_RE.search(line)
    window_ratio = _WINDOW_CACHED_RATIO_RE.search(line)
    if window_basis and window_basis.group(1) == _CACHE_RATIO_BASIS_MEASURED and window_ratio:
        return float(window_ratio.group(1))
    basis = _CACHE_RATIO_BASIS_RE.search(line)
    cached_ratio = _CACHED_RATIO_RE.search(line)
    if basis and basis.group(1) == _CACHE_RATIO_BASIS_MEASURED and cached_ratio:
        return float(cached_ratio.group(1))
    return None


def _unmeasured_reason(line: str) -> str:
    """Why the dispatch carries no measured ratio (the provenance token)."""
    basis = _CACHE_RATIO_BASIS_RE.search(line) or _WINDOW_RATIO_BASIS_RE.search(line)
    return basis.group(1) if basis else _UNRECORDED_BASIS


def _new_session_row(session: str) -> dict:
    return {
        "session": session,
        "samples": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0.0,
        "reused_samples": 0,
        "cold_samples": 0,
    }


def _prometheus_query(
    prometheus_url: str, query: str, when: dt.datetime, timeout: float
) -> tuple[float | None, str | None]:
    """Evaluate *query* at *when*; return ``(value, reason_if_unavailable)``.

    A missing series, an unreachable endpoint and a malformed response are all
    reported as an unavailability **reason** — the caller never substitutes a
    guessed figure for a failed cross-check.
    """
    # Log timestamps are naive local time; ``timestamp()`` maps them the same
    # way the operator's shell clock does.
    params = urllib.parse.urlencode({"query": query, "time": f"{when.timestamp():.0f}"})
    url = f"{prometheus_url.rstrip('/')}/api/v1/query?{params}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        return None, f"prometheus unreachable at {prometheus_url}: {exc}"
    except (ValueError, UnicodeDecodeError) as exc:
        return None, f"prometheus response was not valid JSON: {exc}"
    if not isinstance(payload, dict) or payload.get("status") != "success":
        return None, f"prometheus query failed: {payload.get('error') if isinstance(payload, dict) else payload!r}"
    result = (payload.get("data") or {}).get("result") or []
    if not result:
        return None, f"no {REUSE_COUNTER} sample in the window"
    try:
        value = float(result[0]["value"][1])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return None, f"prometheus returned an unreadable {REUSE_COUNTER} sample: {exc}"
    return value, None


def _cross_check(
    *,
    whole_window_samples: int,
    whole_window_reused: int,
    since: dt.datetime,
    until: dt.datetime,
    prometheus_url: str | None,
    tolerance_pp: float,
    timeout: float,
) -> dict:
    """Compare logged whole-window stream reuse with the Prometheus counter."""
    lookback_s = max(int(round((until - since).total_seconds())), 1)
    query = (
        f'sum(increase({REUSE_COUNTER}{{outcome="reused"}}[{lookback_s}s]))'
        f" / clamp_min(sum(increase({REUSE_COUNTER}[{lookback_s}s])), 1)"
    )
    logged_pct = (
        _pct(whole_window_reused / whole_window_samples) if whole_window_samples else None
    )
    check: dict = {
        "available": False,
        "query": query,
        "prometheus_url": prometheus_url,
        "evaluated_at": until.isoformat(sep=" "),
        "whole_window_logged_samples": whole_window_samples,
        "whole_window_logged_stream_reuse_pct": logged_pct,
        "prometheus_stream_reuse_pct": None,
        "divergence_pp": None,
        "tolerance_pp": tolerance_pp,
        "within_tolerance": None,
        "reason": None,
    }
    if prometheus_url is None:
        check["reason"] = "cross-check disabled (--no-prometheus)"
        return check
    value, reason = _prometheus_query(prometheus_url, query, until, timeout)
    if value is None:
        check["reason"] = reason
        return check
    counter_pct = _pct(value)
    check["available"] = True
    check["prometheus_stream_reuse_pct"] = counter_pct
    if logged_pct is None:
        check["reason"] = (
            "no logged dispatch with a cached_ratio in the window, so no "
            "log-side share to compare"
        )
        return check
    check["divergence_pp"] = round(logged_pct - counter_pct, 1)
    check["within_tolerance"] = abs(check["divergence_pp"]) <= tolerance_pp
    if not check["within_tolerance"]:
        check["reason"] = (
            f"logged whole-window reuse {logged_pct}% and {REUSE_COUNTER} "
            f"{counter_pct}% differ by {abs(check['divergence_pp'])} pp "
            f"(tolerance {tolerance_pp} pp)"
        )
    return check


def analyse(
    log_dir: Path,
    *,
    since: dt.datetime,
    until: dt.datetime,
    min_prompt_tokens: int = DEFAULT_MIN_PROMPT_TOKENS,
    inclusive: bool = False,
    prometheus_url: str | None = DEFAULT_PROMETHEUS_URL,
    cross_check_tolerance_pp: float = DEFAULT_CROSS_CHECK_TOLERANCE_PP,
    prometheus_timeout: float = 5.0,
) -> dict:
    """Return the size-filtered reuse figures for the window ``[since, until)``."""
    sessions: dict[str, dict] = {}
    samples = 0
    reused_samples = 0
    prompt_tokens = 0
    cached_tokens = 0.0
    ratios: list[float] = []
    unknown_session_samples = 0

    dispatches_total = 0
    below_or_at_boundary = 0
    unknown_prompt_size = 0
    unmeasured_reasons: dict[str, int] = {}

    # Whole-window (unfiltered) view for the counter cross-check.
    whole_samples = 0
    whole_reused = 0

    first_seen: dt.datetime | None = None
    last_seen: dt.datetime | None = None
    lines_in_window = 0

    for _path, line in iter_proxy_log_lines(log_dir):
        ts = parse_line_timestamp(line)
        if ts is None or ts < since or ts >= until:
            continue
        lines_in_window += 1
        if first_seen is None:
            first_seen = ts
        last_seen = ts
        # Completion lines may quote arbitrary fields inside ``request=[...]``.
        if "Stream finished" in line or not _DISPATCH_ANCHOR_RE.search(line):
            continue
        dispatches_total += 1
        ratio = _measured_ratio(line)
        if ratio is not None:
            whole_samples += 1
            if ratio > 0.0:
                whole_reused += 1
        size_match = _ESTIMATED_TOKENS_RE.search(line)
        size = int(size_match.group(1)) if size_match else None
        session_match = _SESSION_RE.search(line)
        session = session_match.group(1) if session_match else None

        if size is None:
            unknown_prompt_size += 1
            continue
        if (size < min_prompt_tokens) or (not inclusive and size == min_prompt_tokens):
            below_or_at_boundary += 1
            continue
        if ratio is None:
            reason = _unmeasured_reason(line)
            unmeasured_reasons[reason] = unmeasured_reasons.get(reason, 0) + 1
            continue

        samples += 1
        ratios.append(ratio)
        prompt_tokens += size
        cached_tokens += size * ratio
        if ratio > 0.0:
            reused_samples += 1
        if session and session != _UNKNOWN_SESSION:
            row = sessions.setdefault(session, _new_session_row(session))
            row["samples"] += 1
            row["prompt_tokens"] += size
            row["cached_tokens"] += size * ratio
            if ratio > 0.0:
                row["reused_samples"] += 1
            else:
                row["cold_samples"] += 1
        else:
            unknown_session_samples += 1

    aggregate_share = round(cached_tokens / prompt_tokens, 4) if prompt_tokens else None
    stream_share = round(reused_samples / samples, 4) if samples else None

    session_rows = []
    for row in sessions.values():
        row = dict(row)
        row["cached_tokens"] = round(row["cached_tokens"], 1)
        row["aggregate_reuse_share"] = (
            round(row["cached_tokens"] / row["prompt_tokens"], 4) if row["prompt_tokens"] else None
        )
        row["aggregate_reuse_pct"] = _pct(row["aggregate_reuse_share"])
        row["stream_reuse_share"] = round(row["reused_samples"] / row["samples"], 4)
        session_rows.append(row)
    session_rows.sort(key=lambda row: (-row["samples"], row["session"]))
    sessions_in_cohort = len(session_rows)

    aggregate_pct = _pct(aggregate_share)
    condition_b: dict = {
        "metric": "aggregate_reuse_share",
        "threshold_pct": CONDITION_B_THRESHOLD_PCT,
        "required_sessions": CONDITION_B_MIN_SESSIONS,
        "sessions_in_cohort": sessions_in_cohort,
        "aggregate_reuse_pct": aggregate_pct,
        "sustained_across_sessions": (
            sessions_in_cohort >= CONDITION_B_MIN_SESSIONS and bool(samples)
        ),
        "status": "n/a",
        "reason": None,
    }
    if not samples or aggregate_pct is None:
        condition_b["reason"] = (
            "no dispatch with a prompt estimate above the boundary and a "
            "measured cached_ratio in the window"
        )
    elif sessions_in_cohort < CONDITION_B_MIN_SESSIONS:
        condition_b["status"] = "not_met"
        condition_b["reason"] = (
            f"only {sessions_in_cohort} session(s) contributed a dispatch to the "
            f"cohort; condition (b) requires at least two sessions sharing a "
            f"pool of one"
        )
    elif aggregate_pct <= CONDITION_B_THRESHOLD_PCT:
        condition_b["status"] = "demonstrated"
        condition_b["reason"] = (
            f"aggregate reuse {aggregate_pct}% is at or below the "
            f"{CONDITION_B_THRESHOLD_PCT}% threshold across "
            f"{sessions_in_cohort} sessions"
        )
    else:
        condition_b["status"] = "not_met"
        condition_b["reason"] = (
            f"aggregate reuse {aggregate_pct}% exceeds the "
            f"{CONDITION_B_THRESHOLD_PCT}% threshold"
        )

    if inclusive:
        comparison = ">="
        description = (
            f"prompt_tokens >= {min_prompt_tokens:,} (inclusive: a dispatch "
            f"estimated at exactly {min_prompt_tokens:,} tokens is included)"
        )
    else:
        comparison = ">"
        description = (
            f"prompt_tokens > {min_prompt_tokens:,} (strictly greater: a "
            f"dispatch estimated at exactly {min_prompt_tokens:,} tokens is "
            f"excluded)"
        )

    coverage = measure_log_coverage(log_dir, since, until)
    hours = (until - since).total_seconds() / 3600.0

    return {
        "label": None,
        "window": {
            "since": since.isoformat(sep=" "),
            "until": until.isoformat(sep=" "),
            "hours": round(hours, 3),
            "first_seen": first_seen.isoformat(sep=" ") if first_seen else None,
            "last_seen": last_seen.isoformat(sep=" ") if last_seen else None,
            "lines_in_window": lines_in_window,
        },
        "filter": {
            "min_prompt_tokens": min_prompt_tokens,
            "comparison": comparison,
            "inclusive": inclusive,
            "description": description,
            "prompt_tokens_source": (
                "estimated_tokens= on the dispatch_first_byte_ms line (the "
                "proxy's routing-time prompt estimate)"
            ),
        },
        "definition": {
            "reuse": (
                "aggregate token-weighted prefix reuse: "
                "sum(prompt_tokens * measured_ratio) / sum(prompt_tokens)"
            ),
            "measured_ratio": (
                "window_cached_ratio when window_ratio_basis=measured, else "
                "cached_ratio when cache_ratio_basis=measured; a predicted or "
                "unrecorded ratio is excluded, never read as cold"
            ),
            "recorded_for_condition_b": "aggregate_reuse_share",
            "stream_reuse": (
                "share of cohort dispatches with measured_ratio > 0 (the "
                "counter-comparable definition, used for the whole-window "
                "cross-check)"
            ),
            "threshold_pct": CONDITION_B_THRESHOLD_PCT,
            "condition_b": (
                "aggregate reuse <= 50 % for prompts above the boundary, "
                "sustained across at least two sessions sharing a pool of one"
            ),
        },
        "cohort": {
            "samples": samples,
            "sessions_in_cohort": sessions_in_cohort,
            "unknown_session_samples": unknown_session_samples,
            "reused_samples": reused_samples,
            "cold_samples": samples - reused_samples,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": round(cached_tokens, 1),
            "aggregate_reuse_share": aggregate_share,
            "aggregate_reuse_pct": aggregate_pct,
            "stream_reuse_share": stream_share,
            "stream_reuse_pct": _pct(stream_share),
            "median_cached_ratio": (round(statistics.median(ratios), 3) if ratios else None),
        },
        "excluded": {
            "dispatches_total": dispatches_total,
            "below_or_at_boundary": below_or_at_boundary,
            "unknown_prompt_size": unknown_prompt_size,
            "unmeasured": sum(unmeasured_reasons.values()),
            "unmeasured_reasons": dict(sorted(unmeasured_reasons.items())),
        },
        "sessions": session_rows,
        "condition_b": condition_b,
        "cross_check": _cross_check(
            whole_window_samples=whole_samples,
            whole_window_reused=whole_reused,
            since=since,
            until=until,
            prometheus_url=prometheus_url,
            tolerance_pp=cross_check_tolerance_pp,
            timeout=prometheus_timeout,
        ),
        "coverage": {
            "covered": coverage.covered,
            "files_with_lines": len(coverage.spans),
            "gaps": [
                {
                    "after": gap.after.name,
                    "before": gap.before.name,
                    "gap_seconds": round(gap.gap_seconds, 1),
                }
                for gap in coverage.gaps
            ],
        },
    }


def _render(report: dict) -> str:
    window = report["window"]
    cohort = report["cohort"]
    condition = report["condition_b"]
    check = report["cross_check"]
    excluded = report["excluded"]
    aggregate = cohort["aggregate_reuse_pct"]
    lines = [
        "Size-filtered prefix reuse (pre-registered condition (b))",
        "=" * 55,
        f"window          : {window['since']} -> {window['until']} ({window['hours']} h)",
        f"command         : {report.get('command')}",
        f"filter          : {report['filter']['description']}",
        f"prompt size from : {report['filter']['prompt_tokens_source']}",
        f"reuse definition: {report['definition']['reuse']}",
        f"recorded as     : {report['definition']['recorded_for_condition_b']}",
        "",
        f"cohort samples  : {cohort['samples']} dispatches from "
        f"{cohort['sessions_in_cohort']} session(s)",
        (
            "aggregate reuse : n/a (empty cohort — not 0 %)"
            if aggregate is None
            else f"aggregate reuse : {aggregate} % "
            f"(sum(cached)/sum(prompt) = {cohort['cached_tokens']:,.1f}/{cohort['prompt_tokens']:,})"
        ),
        (
            "stream reuse    : n/a"
            if cohort["stream_reuse_pct"] is None
            else f"stream reuse    : {cohort['stream_reuse_pct']} % "
            f"({cohort['reused_samples']} of {cohort['samples']} dispatches with measured_ratio > 0)"
        ),
        (
            "median ratio    : n/a"
            if cohort["median_cached_ratio"] is None
            else f"median ratio    : {cohort['median_cached_ratio']:.3f}"
        ),
        f"excluded        : at/below boundary {excluded['below_or_at_boundary']}, "
        f"prompt size unknown {excluded['unknown_prompt_size']}, "
        f"no measured ratio {excluded['unmeasured']}"
        + (
            f" ({', '.join(f'{reason} {count}' for reason, count in excluded['unmeasured_reasons'].items())})"
            if excluded["unmeasured_reasons"]
            else ""
        ),
        f"coverage        : {'covered' if report['coverage']['covered'] else 'GAPS'} "
        f"(adjacent-file gaps: {len(report['coverage']['gaps'])})",
        "",
        "per session     :",
    ]
    if not report["sessions"]:
        lines.append("  (none)")
    for row in report["sessions"]:
        pct = row["aggregate_reuse_pct"]
        lines.append(
            f"  {row['session']:<20}: {row['samples']} sample(s), "
            f"reuse {'n/a' if pct is None else f'{pct} %'}, "
            f"{row['reused_samples']} reused / {row['cold_samples']} cold"
        )
    if cohort["unknown_session_samples"]:
        lines.append(
            f"  {'(unattributed)':<20}: {cohort['unknown_session_samples']} sample(s) "
            "cannot certify a session"
        )
    lines.extend(
        [
            "",
            f"condition (b)   : {condition['status']} — {condition['reason']}",
        ]
    )
    if check["available"] and check["divergence_pp"] is not None:
        lines.append(
            f"cross-check     : logged {check['whole_window_logged_stream_reuse_pct']} % vs "
            f"{REUSE_COUNTER} {check['prometheus_stream_reuse_pct']} % "
            f"(divergence {check['divergence_pp']} pp, tolerance {check['tolerance_pp']} pp, "
            f"{'within' if check['within_tolerance'] else 'OUTSIDE'} tolerance)"
        )
        lines.append(f"  query         : {check['query']}")
    else:
        lines.append(
            f"cross-check     : n/a — {check['reason']} "
            f"(logged {check['whole_window_logged_stream_reuse_pct']} % whole-window stream reuse)"
        )
        lines.append(f"  query         : {check['query']}")
    if report["coverage"]["gaps"]:
        lines.append("")
        lines.append("WARNING: the window is not fully covered by the retained logs:")
        for gap in report["coverage"]["gaps"]:
            lines.append(
                f"  {gap['before']} -> {gap['after']} ({gap['gap_seconds']} s missing)"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="size_filtered_prefix_reuse.py",
        description=(
            "Compute the size-filtered prefix-reuse figure for pre-registered "
            "condition (b) (prompts over a token boundary), its per-session "
            "breakdown and a Prometheus cross-check (LP-0MXBDSSHG001GI86)."
        ),
        epilog=(
            "Example: size_filtered_prefix_reuse.py --since '2026-12-10 00:00' "
            "--until '2026-12-11 00:00' --min-prompt-tokens 20000 --json"
        ),
    )
    parser.add_argument("--log-dir", default="/var/log/llama-proxy")
    parser.add_argument("--since", required=True, help="inclusive lower bound")
    parser.add_argument("--until", required=True, help="exclusive upper bound")
    parser.add_argument(
        "--min-prompt-tokens",
        type=int,
        default=DEFAULT_MIN_PROMPT_TOKENS,
        help=(
            "prompt-size boundary in tokens (default "
            f"{DEFAULT_MIN_PROMPT_TOKENS}); the default cut is strict '>'"
        ),
    )
    parser.add_argument(
        "--inclusive",
        action="store_true",
        help="use '>=' instead of the default strict '>' size cut",
    )
    parser.add_argument(
        "--prometheus-url",
        default=DEFAULT_PROMETHEUS_URL,
        help=f"Prometheus base URL for the cross-check (default {DEFAULT_PROMETHEUS_URL})",
    )
    parser.add_argument(
        "--no-prometheus",
        action="store_true",
        help="skip the cross-check and report it explicitly unavailable",
    )
    parser.add_argument(
        "--cross-check-tolerance-pp",
        type=float,
        default=DEFAULT_CROSS_CHECK_TOLERANCE_PP,
        help=(
            "allowed divergence in percentage points between the logged "
            f"whole-window reuse and the counter (default {DEFAULT_CROSS_CHECK_TOLERANCE_PP})"
        ),
    )
    parser.add_argument(
        "--prometheus-timeout",
        type=float,
        default=5.0,
        help="Prometheus request timeout in seconds (default 5)",
    )
    parser.add_argument("--label", help="free-form label recorded in the output")
    parser.add_argument("--output", help="write the JSON report here")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)

    log_dir = Path(args.log_dir)
    if not log_dir.is_dir():
        print(f"error: no proxy logs at {log_dir}", file=sys.stderr)
        return 1
    report = analyse(
        log_dir,
        since=_parse_bound(args.since),
        until=_parse_bound(args.until),
        min_prompt_tokens=args.min_prompt_tokens,
        inclusive=args.inclusive,
        prometheus_url=None if args.no_prometheus else args.prometheus_url,
        cross_check_tolerance_pp=args.cross_check_tolerance_pp,
        prometheus_timeout=args.prometheus_timeout,
    )
    report["label"] = args.label
    report["command"] = " ".join(
        [
            "scripts/size_filtered_prefix_reuse.py",
            f"--log-dir {shlex.quote(str(args.log_dir))}",
            f"--since {shlex.quote(args.since)}",
            f"--until {shlex.quote(args.until)}",
            f"--min-prompt-tokens {args.min_prompt_tokens}",
            *(["--inclusive"] if args.inclusive else []),
            *(["--no-prometheus"] if args.no_prometheus else [f"--prometheus-url {args.prometheus_url}"]),
            f"--cross-check-tolerance-pp {args.cross_check_tolerance_pp}",
        ]
    )
    if report["window"]["lines_in_window"] == 0:
        print(
            f"error: no log lines in {args.since} .. {args.until} (rotated away?)",
            file=sys.stderr,
        )
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        return 1
    if args.output:
        Path(args.output).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
