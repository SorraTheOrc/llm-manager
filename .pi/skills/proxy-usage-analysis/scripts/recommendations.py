"""Rule-based, data-backed recommendations for the usage analysis report.

Each recommendation cites the aggregates that support it (fallback counts and
reasons, context sizes vs configured limits, fast/cheap fallback rates), so an
operator can judge whether a change is warranted. The rules encode the proxy
operator's domain knowledge:

- ``local_concurrency_limit`` / ``local_lease_active`` / ``slot_exhaustion``
  fallbacks indicate slot pool contention → raise the slot pool / schedule.
- ``large_context_bypass`` (or any reason containing ``large_context``)
  indicates prompts that cannot fit or would contend the KV cache → reduce
  prompt size or rebalance slots against per-slot context; the context ceiling
  itself is fixed by the model and the hardware (see
  ``FORBIDDEN_CTX_ADVICE``).
- ``context_too_large`` (legacy ``warm_cache_bypass`` in rotated logs)
  indicates the prompt context exceeded the per-slot hard cap → the same
  fixed-ceiling levers; oversized prompts stay remote by design.
- Provider context-ceiling skips (``routing_skip_provider_context``,
  ``provider_context_exceeded``) indicate a remote entry's
  ``max_context_tokens`` was exceeded → raise that entry's limit, reorder the
  chain, or reduce prompt size.
- Context pressure: sessions whose max context approaches the per-slot
  context limit (``local_model_ctx_size / slots``) → prompt compaction, or
  slot-count rebalancing within the fixed model context.
- Fast vs cheap fallback-rate imbalance → adjust ``slot_schedule`` entries.
- Remote-side errors (HTTP 4xx/5xx, empty responses, timeouts) are
  informational: check the remote provider configuration.
- The proxy's own request-budget skip (``provider_budget_exhausted``) is
  pacing on a healthy provider, not an upstream 429, and gets its own
  informational recommendation so the two can never be conflated.

**Never advise raising the local context size (LP-0MW2BD6G8001E960).** The
local context is bounded by the model (Qwen, 262144 native) and by the Strix
Halo unified-memory budget, so "raise the ctx-size" is advice the operator
cannot act on. Every large-context rule names the levers that do exist —
client-side prompt compaction, slot-count versus per-slot-context rebalancing
*within* the fixed total, and accepting the remote bypass — and
``FORBIDDEN_CTX_ADVICE`` is the single list a test pins that rule to.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import bucketing
import engine_cross_check
import llama_log_parser
from aggregation import (
    CONTEXT_PRESSURE_THRESHOLD_RATIO,
    FALLBACK_ATTRIBUTION_LEASE_DENIED,
    FALLBACK_ATTRIBUTION_UNATTRIBUTED,
    ROOT_CAUSE_OTHER,
    ROOT_CAUSE_REMOTE,
    ROOT_CAUSE_RESTART,
    ROOT_CAUSE_STALL,
    AnalysisResult,
)
from log_parser import CONTEXT_TOO_LARGE, is_provider_budget_reason

# Reasons that point at local slot pool contention.
SLOT_CONTENTION_REASONS = {
    "local_concurrency_limit",
    "local_lease_active",
    "slot_exhaustion",
    "slot_saturated",
    "local_dispatch_denied",
    # LP-0MSORQVK50012Q4D: after the bounded contention queue, only
    # requests that exceeded the wait/depth caps still fall back — a
    # (hopefully reduced) subset of the old immediate-fallback behavior.
    "fallback_after_queue",
}

# Reasons that point at remote provider issues (informational).
REMOTE_ERROR_REASONS = (
    "http",
    "empty_response",
    "timeout",
    "exhausted",
    "unavailable",
    "500",
    "502",
    "503",
    "504",
    "429",
    "400",
    "401",
    "403",
)

MIN_EVENTS = 1
REASON_SHARE = 0.20
# Provider context-ceiling skips (LP-0MVMBM1Y3001TPRT) are a distinct, directly
# actionable size signal (a named provider entry could not take the prompt), so
# they earn advice at a lower share of fallbacks than the routing-preference
# reasons above.
PROVIDER_CONTEXT_SHARE = 0.10
FALLBACK_RATE_LOW = 0.10
FALLBACK_RATE_HIGH = 0.30
#: Aliased to the scorecard metric's threshold (LP-0MWJOUYUL0005H95) so the
#: recommendation and the reported ``context_pressure`` share can never
#: disagree about what "pressure" means — one constant, two consumers.
CONTEXT_PRESSURE_RATIO = CONTEXT_PRESSURE_THRESHOLD_RATIO
CONTEXT_CRITICAL_RATIO = 0.95
IMBALANCE_RATIO = 1.5
IMBALANCE_MIN_SESSIONS = 3

#: Advice that must never reach a report: the local context size is fixed by
#: the model (Qwen, 262144 native) and the Strix Halo unified-memory budget, so
#: telling the operator to raise it is unactionable noise that used to be
#: repeated nightly (LP-0MW2BD6G8001E960). Each entry is a phrase an operator
#: could act on wrongly; ``models.ini`` is included because every "raise the
#: ctx-size" sentence used to point at it. Pinned by
#: ``tests/test_no_ctx_size_advice.py``, which scans every generated
#: recommendation, so a future rule cannot reintroduce the advice silently.
FORBIDDEN_CTX_ADVICE = (
    "models.ini",
    "raise the local ctx-size",
    "raise local ctx-size",
    "raise the local model ctx-size",
    "raise the local model's ctx-size",
    "raising the local ctx-size",
    "raising local ctx-size",
    "raising the local model ctx-size",
    "increase the local ctx-size",
    "increase local ctx-size",
    "increase the local model ctx-size",
    "increasing the local ctx-size",
    "increasing the local model ctx-size",
    "larger per-slot context reduces pressure",
    "raise ctx-size",
    "raising ctx-size",
)


def ctx_advice_in(text: str) -> str | None:
    """Return the first forbidden context-size phrase in *text*, if any.

    Case-insensitive so capitalisation cannot smuggle the advice back in.
    """
    lowered = (text or "").lower()
    for phrase in FORBIDDEN_CTX_ADVICE:
        if phrase in lowered:
            return phrase
    return None


@dataclass
class Recommendation:
    severity: str  # "high" | "medium" | "info"
    title: str
    detail: str
    evidence: str


def _pct(part: int, total: int) -> float:
    return (part / total * 100.0) if total else 0.0


def _bucket_key(bucket: str | None) -> str:
    return "cheap" if bucket == "cheap" else "fast"


def _dn(total: int, fast: int, cheap: int) -> str:
    """Format a total as a fast/cheap split with shares of the total."""
    return f"Fast {fast} ({_pct(fast, total):.1f}%) / Cheap {cheap} ({_pct(cheap, total):.1f}%)"


def _reason_counts_by_bucket(
    result: AnalysisResult,
    schedule,
    mode_map: bucketing.ModeScheduleMap | None = None,
) -> dict[str, Counter]:
    """Per-bucket fallback-reason counts (combined global + per-session).

    Mirrors ``_combined_reason_counts``: per-session reasons are bucketed by
    the session's bucket, global fallback events by their own timestamp
    (:func:`bucketing.bucket_label` — mode timeline, else the configured
    priority window, else the slot schedule).
    """
    buckets: dict[str, Counter] = {"fast": Counter(), "cheap": Counter()}
    for s in result.sessions.values():
        if s.fallback_reason:
            buckets[_bucket_key(s.bucket)][s.fallback_reason] += 1
    for ev in result.fallback_events:
        if ev.reason:
            label = bucketing.bucket_label(ev.ts, schedule, mode_map)
            buckets[_bucket_key(label)][ev.reason] += 1
    return buckets


def _combined_reason_counts(result: AnalysisResult) -> Counter:
    """Global fallback-event reasons + per-session attributed reasons.

    Per-session reasons are often (but not always) the same event as a global
    fallback line; the heuristic deliberately counts both so a single clear
    signal is never missed. Shares are computed against the combined total.

    Since LP-0MVMBMSWR0036RES a session's reason is sourced from its own
    evidence only (see :func:`aggregation._attribute_fallback`): a session with
    no ``Fallback triggered`` line of its own never inherits a neighbour's
    reason. Sessions labelled ``lease_denied`` do contribute a reason
    (``local_lease_active``) because the local-dispatch refusal is real
    evidence; ``unattributed`` and ``no_remote_fallback`` sessions contribute
    nothing.
    """
    counts: Counter = Counter()
    for s in result.sessions.values():
        if s.fallback_reason:
            counts[s.fallback_reason] += 1
    for ev in result.fallback_events:
        if ev.reason:
            counts[ev.reason] += 1
    return counts


def _attribution_coverage(result: AnalysisResult) -> str:
    """One-sentence coverage note for reason-count evidence.

    Returns an empty string when every session that moved to remote had own
    evidence, so a report over a clean window is unchanged; otherwise it names
    how many sessions were lease-denied or unattributed so the cited counts are
    not read as complete (LP-0MVMBMSWR0036RES AC5).
    """
    counts = result.fallback_attribution_counts
    lease = counts.get(FALLBACK_ATTRIBUTION_LEASE_DENIED, 0)
    unattributed = counts.get(FALLBACK_ATTRIBUTION_UNATTRIBUTED, 0)
    if not lease and not unattributed:
        return ""
    return (
        f" Session attribution coverage: {lease} session(s) lease/concurrency "
        f"denied (`local_lease_active`) and {unattributed} unattributed (no own "
        f"fallback evidence)."
    )


def _slot_counts(
    config: dict | None,
    result: AnalysisResult,
    mode_map: bucketing.ModeScheduleMap | None = None,
) -> tuple[int | None, int | None]:
    if mode_map is not None:
        fast = mode_map.schedules.get("fast")
        cheap = mode_map.schedules.get("cheap")
        return (
            fast.fast_slots if fast is not None else None,
            cheap.fast_slots if cheap is not None else None,
        )
    if config:
        schedule = bucketing.schedule_from_config(config, config.get("session_slot_pool_size"))
        return schedule.fast_slots, schedule.cheap_slots
    # Fall back to the slot counts observed per bucket in the data.
    fast_slots = {s.slots for s in result.sessions.values() if s.bucket == "fast" and s.slots}
    cheap_slots = {s.slots for s in result.sessions.values() if s.bucket == "cheap" and s.slots}
    return (sorted(fast_slots)[-1] if fast_slots else None), (
        sorted(cheap_slots)[-1] if cheap_slots else None
    )


def _bucket_stats(result: AnalysisResult) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for s in result.sessions.values():
        b = stats.setdefault(s.bucket or "fast", {"sessions": 0, "fell_back": 0, "requests": 0})
        b["sessions"] += 1
        b["requests"] += s.messages
        if s.fell_back:
            b["fell_back"] += 1
    for b in stats.values():
        b["fallback_rate"] = (b["fell_back"] / b["sessions"]) if b["sessions"] else 0.0
    return stats


def generate_recommendations(
    result: AnalysisResult,
    config: dict | None,
    mode_map: bucketing.ModeScheduleMap | None = None,
) -> list[Recommendation]:
    recs: list[Recommendation] = []

    sessions = list(result.sessions.values())
    total_requests = result.total_requests
    reason_counts = _combined_reason_counts(result)
    total_fallbacks = sum(reason_counts.values())
    fallback_rate = (total_fallbacks / total_requests) if total_requests else 0.0
    fast_slots, cheap_slots = _slot_counts(config, result, mode_map)
    bucket_stats = _bucket_stats(result)
    schedule = bucketing.schedule_from_config(
        config, (config or {}).get("session_slot_pool_size")
    )
    bucket_reasons = _reason_counts_by_bucket(result, schedule, mode_map)

    slot_counts_str = _slot_counts_str(fast_slots, cheap_slots)
    cfg_ctx = (config or {}).get("local_model_ctx_size")
    # Session-attribution coverage for the evidence strings below: empty when
    # every session that moved to remote had own evidence (LP-0MVMBMSWR0036RES).
    attribution_note = _attribution_coverage(result)

    recs.extend(_error_recommendations(result))
    recs.extend(_engine_cross_check_recommendations(result, config))
    recs.extend(_log_source_recommendations(result))

    # --- 1. Slot pool contention ------------------------------------------
    contention = sum(reason_counts[r] for r in SLOT_CONTENTION_REASONS)
    if contention >= MIN_EVENTS and _pct(contention, total_fallbacks) >= REASON_SHARE * 100:
        breakdown = ", ".join(
            f"{r}: {reason_counts[r]}" for r in sorted(reason_counts) if r in SLOT_CONTENTION_REASONS and reason_counts[r]
        )
        contention_fast = sum(bucket_reasons["fast"][r] for r in SLOT_CONTENTION_REASONS)
        contention_cheap = sum(bucket_reasons["cheap"][r] for r in SLOT_CONTENTION_REASONS)
        recs.append(
            Recommendation(
                severity="high",
                title="Raise session_slot_pool_size (slot pool contention)",
                detail=(
                    "Local dispatch is frequently denied or deferred because all slots are busy. "
                    "Increase the slot pool (`session_slot_pool_size` in proxy/config.yaml) or the "
                    "slot counts in the `slot_schedule` entries; the pool must stay aligned with "
                    "llama-server's `--parallel` flag."
                ),
                evidence=(
                    f"{contention} of {total_fallbacks} fallback events ({_pct(contention, total_fallbacks):.1f}%) "
                    f"were slot-contention related ({breakdown}). "
                    f"{_dn(contention, contention_fast, contention_cheap)}. "
                    f"Current slot counts: {slot_counts_str}.{attribution_note}"
                ),
            )
        )

    # --- 2. Large-context bypass -------------------------------------------
    large_ctx = sum(
        reason_counts[r] for r in reason_counts if r and "large_context" in r.lower()
    )
    if large_ctx >= MIN_EVENTS and _pct(large_ctx, total_fallbacks) >= REASON_SHARE * 100:
        large_ctx_fast = sum(
            bucket_reasons["fast"][r]
            for r in bucket_reasons["fast"]
            if r and "large_context" in r.lower()
        )
        large_ctx_cheap = sum(
            bucket_reasons["cheap"][r]
            for r in bucket_reasons["cheap"]
            if r and "large_context" in r.lower()
        )
        thresholds = (
            f"Configured thresholds: cold={config.get('local_large_context_cold_cache_threshold')}, "
            f"warm={config.get('local_large_context_warm_cache_threshold')}, "
            f"session_slot_max_prompt_tokens={config.get('session_slot_max_prompt_tokens')}."
            if config
            else "See proxy/config.yaml for current routing thresholds."
        )
        recs.append(
            Recommendation(
                severity="high",
                title="Large-context bypass: prompts exceed the fixed per-slot context",
                detail=(
                    "Requests are being bypassed to remote providers because their contexts exceed the "
                    "large-context routing thresholds, which are clamped to the per-slot context. The "
                    "context ceiling is fixed by the model and the hardware available (a native model "
                    "context shared across the slot pool), so it cannot simply be raised. The levers "
                    "that exist are reducing prompt size (client-side compaction), rebalancing slot "
                    "count against per-slot context within that fixed total, and accepting the remote "
                    "bypass for genuinely oversized prompts."
                ),
                evidence=(
                    f"{large_ctx} of {total_fallbacks} fallback events ({_pct(large_ctx, total_fallbacks):.1f}%) "
                    f"were `large_context_bypass`. {_dn(large_ctx, large_ctx_fast, large_ctx_cheap)}. {thresholds}"
                ),
            )
        )

    # --- 3. Context-too-large bypass -----------------------------------------
    # ``context_too_large`` is the current name for the warm-cache hard-cap
    # skip (renamed from ``warm_cache_bypass``, LP-0MSF8XDG7000PERM); the log
    # parser normalizes the legacy value, so only the current name is counted.
    warm = reason_counts.get(CONTEXT_TOO_LARGE, 0)
    if warm >= MIN_EVENTS and _pct(warm, total_fallbacks) >= REASON_SHARE * 100:
        warm_fast = bucket_reasons["fast"].get(CONTEXT_TOO_LARGE, 0)
        warm_cheap = bucket_reasons["cheap"].get(CONTEXT_TOO_LARGE, 0)
        recs.append(
            Recommendation(
                severity="medium",
                title="Context-too-large bypass is the dominant fallback reason",
                detail=(
                    "The router skipped local because the estimated prompt context exceeded the "
                    "hard per-slot capacity (`local_large_context_warm_cache_threshold`, clamped to "
                    "local_model_ctx_size / slots). This is a context-size signal, not a cache-warmth "
                    "problem. The per-slot ceiling is fixed by the model and the hardware available, "
                    "so it cannot simply be raised: reduce prompt size (client-side compaction) or "
                    "rebalance slot count against per-slot context within the fixed total. Prompts "
                    "that stay above the ceiling are served remotely by design."
                ),
                evidence=(
                    f"{warm} of {total_fallbacks} fallback events ({_pct(warm, total_fallbacks):.1f}%) "
                    f"had reason `{CONTEXT_TOO_LARGE}`. {_dn(warm, warm_fast, warm_cheap)}."
                ),
            )
        )

    # --- 4. Provider context-ceiling skips ----------------------------------
    # ``routing_skip_provider_context`` (LP-0MVMBM1Y3001TPRT): the estimated
    # prompt exceeded a remote entry's ``max_context_tokens``, so that entry was
    # skipped for this request. Unlike the reason-count rules above this is
    # driven by the events themselves (they carry provider, estimate and
    # ceiling), which makes the advice name the actual limit that was hit
    # instead of inferring it from a reason string.
    ctx_skips = list(result.provider_context_skip_events)
    # Share of fallbacks: a provider-context skip is not itself a ``Fallback
    # triggered`` event, so a window where every request was served after a
    # chain skip has no fallback denominator — the skips then are the whole
    # signal and count as 100%.
    share_denominator = total_fallbacks or len(ctx_skips)
    if ctx_skips and _pct(len(ctx_skips), share_denominator) >= PROVIDER_CONTEXT_SHARE * 100:
        provider_counts = result.provider_context_skip_provider_counts
        limit_counts = result.provider_context_skip_limit_counts
        bucket_split = {"fast": 0, "cheap": 0}
        for ev in ctx_skips:
            label = bucketing.bucket_label(ev.ts, schedule, mode_map)
            bucket_split["cheap" if label == "cheap" else "fast"] += 1
        providers_str = ", ".join(
            f"{provider}: {count}" for provider, count in provider_counts.most_common()
        )
        if limit_counts:
            limits_str = ", ".join(
                f"{limit}" if limit is not None else "not logged"
                for limit, _ in limit_counts.most_common()
            )
        else:
            limits_str = "not logged"
        recs.append(
            Recommendation(
                severity="medium",
                title="Provider entries skip prompts above their context ceiling",
                detail=(
                    "The routing chain skipped one or more remote entries because the "
                    "estimated prompt exceeded that entry's `max_context_tokens` "
                    "(`provider_context_exceeded`). The request is still served by the "
                    "next eligible provider, so this is a chain-cost/latency signal, not "
                    "an outage: each skip walks the chain further. Consider raising the "
                    "entry's `max_context_tokens` where the provider allows it, placing a "
                    "larger-context entry earlier in the chain, or reducing prompt size "
                    "(compaction) so oversized sessions stop exhausting the chain."
                ),
                evidence=(
                    f"{len(ctx_skips)} provider context-ceiling skip(s) "
                    f"({_pct(len(ctx_skips), share_denominator):.1f}% of {share_denominator} "
                    f"fallback events). By provider: {providers_str}. "
                    f"{_dn(len(ctx_skips), bucket_split['fast'], bucket_split['cheap'])}. "
                    f"Ceiling(s) hit (`limit`): {limits_str}."
                ),
            )
        )

    # --- 5. Context pressure ------------------------------------------------
    if cfg_ctx is not None or mode_map is not None:
        pressured = []
        for s in sessions:
            if not s.max_context_size or not s.slots:
                continue
            if mode_map is not None:
                # Per-session context comes from the profile active for that
                # session (per-period ctx_size when pinned, else the profile's
                # global local_model_ctx_size): 262144 for cheap (2 slots),
                # 131072 for fast (3 slots).
                per_slot_ctx = s.ctx_size if s.ctx_size is not None else mode_map.ctx_for(s.bucket)
            else:
                per_slot_ctx = cfg_ctx
            if per_slot_ctx is None:
                continue
            per_slot = per_slot_ctx / s.slots
            ratio = s.max_context_size / per_slot
            if ratio >= CONTEXT_PRESSURE_RATIO:
                pressured.append((s.session_id, s.max_context_size, per_slot, ratio, s.bucket))
        if pressured:
            worst = max(pressured, key=lambda t: t[3])
            critical = any(t[3] >= CONTEXT_CRITICAL_RATIO for t in pressured)
            pressured_fast = sum(1 for t in pressured if _bucket_key(t[4]) == "fast")
            pressured_cheap = len(pressured) - pressured_fast
            recs.append(
                Recommendation(
                    severity="high" if critical else "medium",
                    title="Context sizes approaching per-slot limits",
                    detail=(
                        "Some sessions reach contexts near the effective per-slot context "
                        "(local_model_ctx_size / active slots), which can force `large_context_bypass` "
                        "or degrade local performance. The model context is fixed by the model and the "
                        "hardware available, so the levers are prompt compaction on the client side "
                        "and rebalancing slot count against per-slot context within that fixed total — "
                        "not a larger context."
                    ),
                    evidence=(
                        f"{len(pressured)} session(s) peaked at >= {int(CONTEXT_PRESSURE_RATIO * 100)}% of "
                        "per-slot context; worst: session " + worst[0][:8] + f" at {worst[1]} tokens "
                        f"(per-slot {worst[2]:.0f}, {worst[3] * 100:.0f}%). "
                        f"{_dn(len(pressured), pressured_fast, pressured_cheap)}. "
                        f"Configured local_model_ctx_size={cfg_ctx}."
                    ),
                )
            )

    # --- 6. Fast/cheap imbalance -------------------------------------------
    buckets = [b for b in bucket_stats.values() if b["sessions"] >= IMBALANCE_MIN_SESSIONS]
    if len(buckets) == 2:
        low, high = sorted(buckets, key=lambda b: b["fallback_rate"])
        ratio = (high["fallback_rate"] / low["fallback_rate"]) if low["fallback_rate"] > 0 else float("inf")
        if ratio >= IMBALANCE_RATIO:
            low_name = next(n for n, b in bucket_stats.items() if b is low)
            high_name = next(n for n, b in bucket_stats.items() if b is high)
            total_fb = sum(b["fell_back"] for b in bucket_stats.values())
            total_sess = sum(b["sessions"] for b in bucket_stats.values())
            recs.append(
                Recommendation(
                    severity="medium",
                    title="Fast/cheap fallback-rate imbalance in the slot schedule",
                    detail=(
                        f"{high_name} mode sessions fall back at a much higher rate than "
                        f"{low_name} mode sessions. Consider raising the slot count for the "
                        f"{high_name} mode `slot_schedule` entry (and keep `--parallel` aligned)."
                    ),
                    evidence=(
                        f"{high_name} mode fallback rate {high['fallback_rate'] * 100:.1f}% "
                        f"({high['fell_back']}/{high['sessions']} sessions) vs {low_name} mode "
                        f"{low['fallback_rate'] * 100:.1f}% ({low['fell_back']}/{low['sessions']}); "
                        f"overall {_pct(total_fb, total_sess):.1f}% ({total_fb}/{total_sess}). "
                        f"Current slot counts: {slot_counts_str}."
                    ),
                )
            )

    # --- 7. Proxy request-budget pacing (informational) ---------------------
    # The proxy's own per-provider RPM budget skip is a pre-flight pacing
    # decision on a healthy provider, NOT an upstream rate-limit rejection.
    # Its reason name contains ``exhausted``, which ``REMOTE_ERROR_REASONS``
    # also matches, so section 8 excludes it explicitly and it is reported
    # here instead (LP-0MVMBM8YS003Y2JG AC4/AC7).
    budget_reasons = {
        r: count
        for r, count in reason_counts.items()
        if is_provider_budget_reason(r)
    }
    budget_skips = sum(budget_reasons.values())
    if budget_skips >= MIN_EVENTS and _pct(budget_skips, total_fallbacks) >= REASON_SHARE * 100:
        budget_fast = sum(bucket_reasons["fast"][r] for r in budget_reasons)
        budget_cheap = sum(bucket_reasons["cheap"][r] for r in budget_reasons)
        breakdown = ", ".join(
            f"{r}: {budget_reasons[r]}"
            for r in sorted(budget_reasons, key=lambda r: -budget_reasons[r])
        )
        recs.append(
            Recommendation(
                severity="info",
                title="Proxy request-budget pacing (not an upstream 429)",
                detail=(
                    "Requests were passed to the next provider because the proxy's own "
                    "per-provider request budget (`rate_limit_rpm` and its reserve/wait "
                    "settings) was exhausted before dispatch. This is pre-flight pacing "
                    "on a healthy provider, not an upstream HTTP 429 rate-limit response "
                    "— upstream 429s surface separately as `upstream_http_error status=429` "
                    "events. If the volume is unwanted, raise that entry's "
                    "`rate_limit_rpm`, or reorder the chain so a larger-budget entry is "
                    "tried first. Worked examples of the wait/reserve knobs are in "
                    "`proxy/README.md` (`provider_rate_limit_wait_*`)."
                ),
                evidence=(
                    f"{budget_skips} of {total_fallbacks} fallback events "
                    f"({_pct(budget_skips, total_fallbacks):.1f}%) were proxy budget skips "
                    f"({breakdown}). "
                    f"{_dn(budget_skips, budget_fast, budget_cheap)}."
                ),
            )
        )

    # --- 8. Remote provider errors (informational) ---------------------------
    remote_errors = [
        r
        for r in reason_counts
        if r
        and not is_provider_budget_reason(r)
        and any(tok in r.lower() for tok in REMOTE_ERROR_REASONS)
    ]
    if remote_errors:
        counts = ", ".join(f"{r}: {reason_counts[r]}" for r in sorted(remote_errors, key=lambda r: -reason_counts[r]))
        remote_fast = sum(bucket_reasons["fast"][r] for r in remote_errors)
        remote_cheap = sum(bucket_reasons["cheap"][r] for r in remote_errors)
        remote_total = sum(reason_counts[r] for r in remote_errors)
        recs.append(
            Recommendation(
                severity="info",
                title="Remote provider errors observed",
                detail=(
                    "These fallback reasons originate from remote providers (HTTP errors, empty "
                    "responses, timeouts). They are not slot-related; check the remote provider "
                    "configuration, credentials, and rate limits."
                ),
                evidence=(
                    f"Fallback events with remote-error reasons: {counts}. "
                    f"{_dn(remote_total, remote_fast, remote_cheap)}."
                ),
            )
        )

    # --- 9. No change needed --------------------------------------------------
    if not recs and fallback_rate < FALLBACK_RATE_LOW:
        fast_fb_total = sum(bucket_reasons["fast"].values())
        cheap_fb_total = sum(bucket_reasons["cheap"].values())
        recs.append(
            Recommendation(
                severity="info",
                title="No configuration changes needed",
                detail=(
                    "Local models handled the window with a low fallback rate and no concerning "
                    "patterns were detected. Re-run this skill after any configuration change to "
                    "verify the effect."
                ),
                evidence=(
                    f"Fallback rate {fallback_rate * 100:.1f}% ({total_fallbacks}/{total_requests} "
                    f"events per request); {_dn(total_fallbacks, fast_fb_total, cheap_fb_total)}. "
                    "No slot contention, large-context, or warm-cache issues detected."
                ),
            )
        )

    return recs


def _upstream_429_detail(
    count: int, prov_str: str, et_str: str, error_types: Counter
) -> str:
    """Compose the 429 remediation detail from the error types present.

    Mirrors the proxy's precedence (``proxy/proxy/provider.py``):
    ``_usage_limit_reset_seconds`` is evaluated before
    ``_is_free_usage_limit_error``, so a ``GoUsageLimitError`` takes the
    account-level usage-limit reset quarantine (LP-0MSLJPOCC0001ROJ). A
    ``FreeUsageLimitError`` only reaches the 3-hour per-model cooldown
    (LP-0MRGU0I91006ODFD) when no reset can be computed. The log parser
    extracts only ``error.type`` (not ``metadata.limitName`` or the reset
    duration), so the quarantine duration is described, not echoed. An
    unrecognised error type keeps the generic quota wording — no mechanism is
    fabricated.
    """
    types_lower = {et.lower() for et in error_types}
    mechanisms: list[str] = []
    if "gousagelimiterror" in types_lower:
        mechanisms.append(
            "an account-level usage-limit reset quarantine (LP-0MSLJPOCC0001ROJ), "
            "computed from the error message's reset time or `metadata.limitName` "
            "(daily/weekly/monthly) plus a 2-minute safety margin"
        )
    if "freeusagelimiterror" in types_lower:
        mechanisms.append(
            "a 3-hour per-model cooldown (LP-0MRGU0I91006ODFD) when no reset "
            "duration can be computed"
        )

    prefix = f"{count} upstream HTTP 429 event(s) from {prov_str} (error types: {et_str}). "
    if not mechanisms:
        return prefix + (
            "These are upstream rate-limit responses; check the upstream "
            "provider quota or usage limits."
        )

    if len(mechanisms) == 1:
        mechanism_clause = f"The proxy applies {mechanisms[0]}"
    else:
        mechanism_clause = f"The proxy applies {mechanisms[0]} and {mechanisms[1]}"
    return (
        prefix
        + mechanism_clause
        + ". This is intended to suppress repeat fallbacks; if 429s persist, "
        "check the upstream provider quota or usage limits."
    )


# Actionable follow-up per residual root cause (LP-0MUQO862C004UT7T). The
# recovery-first + informative-error strategy is shipped; these describe
# what, if anything, remains actionable for the dominant residual cause.
_ROOT_CAUSE_ACTIONS = {
    ROOT_CAUSE_STALL: (
        "the upstream stalled after content was delivered, so re-route is "
        "impossible and the informative error is the correct terminal outcome "
        "(by design; no proxy-side action)"
    ),
    ROOT_CAUSE_RESTART: (
        "in-flight local streams were killed by a mode-switch / llama-server "
        "restart; the bounded drain bounds the window (LP-0MUQO862J001VBWU)"
    ),
    ROOT_CAUSE_REMOTE: (
        "the remote provider chain was exhausted; the client-side retry of "
        "the proxy stream error closes the loop (LP-0MUQO862N002559W)"
    ),
    ROOT_CAUSE_OTHER: (
        "no restart correlation or known enriched type; inspect the raw "
        "evidence in errors.csv"
    ),
}


def _error_recommendations(result: AnalysisResult) -> list[Recommendation]:
    """Remediation recommendations driven by the parsed error events.

    Mirrors the Aug 3 error-analysis plan (LP-0MSDFKCK4007CPMY): stream
    finish errors are adoption-aware — recovery-first silent continue and
    informative-error fallback are already shipped, so the recommendation
    states the strategy is live and breaks the residual events down by the
    F1 root-cause classification (LP-0MUQO862C004UT7T); slot_save ReadTimeouts
    point at local ctx-size pressure; upstream 429s follow the proxy's own
    precedence: a usage-limit error with a computable reset
    (``GoUsageLimitError``, and ``FreeUsageLimitError`` when the body carries
    a reset) takes the account-level reset quarantine (LP-0MSLJPOCC0001ROJ),
    while a ``FreeUsageLimitError`` without one falls back to the 3-hour
    per-model cooldown (LP-0MRGU0I91006ODFD); backend_retry timeouts are
    informational (upstream instability).
    """
    recs: list[Recommendation] = []
    if not result.error_events:
        return recs

    counts = result.error_counts
    total = len(result.error_events)

    stream_finish = counts.get("stream_finish_error", 0)
    stream_err = counts.get("stream_error", 0)
    slot_save = counts.get("slot_save_error", 0)
    backend_retry = counts.get("backend_retry", 0)
    if stream_finish > 0:
        provider_detail = ""
        pm = Counter(
            (e.provider, e.model)
            for e in result.error_events
            if e.kind == "stream_finish_error" and (e.provider or e.model)
        )
        if pm:
            top = ", ".join(f"{p}/{m}" if p and m else (p or m) for (p, m), _ in pm.most_common(3))
            provider_detail = f" Affected: {top}."
        # Informative-error coverage (LP-0MT6322OT00900OX): when the stream
        # finish errors carry the enriched payload, the strategy is live and
        # no longer needs adopting (LP-0MUQO862C004UT7T).
        enriched = [
            e for e in result.error_events
            if e.kind == "stream_finish_error" and e.error_type
        ]
        if enriched:
            payload_note = (
                f"{len(enriched)} of {stream_finish} carry the enriched error payload "
                "(type/message/suggested-action) in the log and client-visible SSE event."
            )
            strategy_note = (
                "Recovery-first re-route (LP-0MSETOTWY000SU0Z) and informative-error "
                "fallback (LP-0MT60S55M000TK1H) are already implemented and shipped, so "
                "the strategy is live — no adoption is required."
            )
            title = (
                "Stream finish errors: recovery-first + informative-error strategy "
                "is live"
            )
        else:
            payload_note = (
                "Log lines carry no error payload; enriched coverage cannot be verified."
            )
            strategy_note = (
                "Recovery-first re-route and informative-error fallback cannot be "
                "verified from these logs (no enriched payload present)."
            )
            title = (
                "Stream finish errors: recovery-first + informative-error coverage "
                "unverified"
            )
        # Residual events broken down by the F1 root-cause classification, so
        # the recommendation names the dominant residual cause and what (if
        # anything) remains actionable instead of prescribing shipped strategy.
        breakdown = result.root_cause_counts.get("stream_finish_error", {})
        breakdown_str = ", ".join(
            f"{rc} {n}"
            for rc, n in sorted(breakdown.items(), key=lambda kv: (-kv[1], kv[0]))
        ) or "unavailable (events not classified)"
        if breakdown:
            dominant = max(breakdown.items(), key=lambda kv: (kv[1], kv[0]))[0]
            dominant_note = (
                f"Dominant residual cause: {dominant} — "
                f"{_ROOT_CAUSE_ACTIONS.get(dominant, 'inspect errors.csv')}."
            )
        else:
            dominant_note = (
                "Residual root causes were not classified for these events "
                "(classification runs during aggregation)."
            )
        recs.append(
            Recommendation(
                severity="high",
                title=title,
                detail=(
                    f"{stream_finish} stream(s) ended with the synthetic `finish_reason: error` event. "
                    f"{payload_note} {strategy_note} "
                    f"Residual events by root cause: {breakdown_str}. {dominant_note}"
                ),
                evidence=(
                    f"{stream_finish} of {total} error events ({_pct(stream_finish, total):.1f}%) were "
                    f"`stream_finish_error` ({stream_err} `stream_error` proxy exceptions)."
                    f"{provider_detail} Root-cause split: {breakdown_str}."
                ),
            )
        )

    if slot_save > 0:
        recs.append(
            Recommendation(
                severity="medium",
                title="slot_save failures (ReadTimeout): local context pressure",
                detail=(
                    f"{slot_save} `slot_save failed` event(s) (typically ReadTimeout/ReadTimeout) indicate "
                    "the local llama-server slot persistence is struggling, often under large-context "
                    "pressure. Reduce prompt size with client-side prompt compaction so fewer "
                    "oversized prompts hit local slots; the local context itself is fixed by the model "
                    "and the hardware available."
                ),
                evidence=f"{slot_save} of {total} error events ({_pct(slot_save, total):.1f}%) were `slot_save_error`.",
            )
        )

    # Break out upstream errors by status code and error type.
    upstream_by_status: dict[int, dict] = {}
    for e in result.error_events:
        if e.kind == "upstream_http_error" and e.status is not None:
            upstream_by_status.setdefault(e.status, {"count": 0, "error_types": Counter(), "providers": set()})
            upstream_by_status[e.status]["count"] += 1
            if e.error:
                upstream_by_status[e.status]["error_types"][e.error] += 1
            if e.provider:
                upstream_by_status[e.status]["providers"].add(e.provider)

    if upstream_by_status:
        # Build one recommendation per status code bucket.
        for status, info in sorted(upstream_by_status.items()):
            count = info["count"]
            error_types = info["error_types"]
            providers = info["providers"]
            et_str = ", ".join(
                f"{et} ({c})" for et, c in error_types.most_common(5)
            ) if error_types else "none extracted"
            prov_str = ", ".join(sorted(providers)) if providers else "unknown"

            # Status-specific remediation.
            if status == 429:
                severity = "medium"
                title = "Upstream HTTP 429: rate limiting active"
                detail = _upstream_429_detail(count, prov_str, et_str, error_types)
            elif status == 402:
                severity = "high"
                title = "Upstream HTTP 402: payment/balance required"
                detail = (
                    f"{count} upstream HTTP 402 event(s) from {prov_str} "
                    f"(error types: {et_str}). This indicates an account balance or subscription issue "
                    f"with the upstream provider — not a transient error. Top up the account, switch "
                    f"to a different provider tier, or adjust routing to avoid this provider."
                )
            elif status == 400:
                severity = "medium"
                title = "Upstream HTTP 400: bad request"
                detail = (
                    f"{count} upstream HTTP 400 event(s) from {prov_str} "
                    f"(error types: {et_str}). These are client-side errors — check the request "
                    f"payload, credentials, or model identifier being sent."
                )
            elif status in (500, 502, 503, 504):
                severity = "medium"
                title = f"Upstream HTTP {status}: server error"
                detail = (
                    f"{count} upstream HTTP {status} event(s) from {prov_str} "
                    f"(error types: {et_str}). These are server-side errors from the upstream provider. "
                    f"Monitor for clustering; persistent errors suggest a provider outage."
                )
            else:
                severity = "medium"
                title = f"Upstream HTTP {status}: unexpected status"
                detail = (
                    f"{count} upstream HTTP {status} event(s) from {prov_str} "
                    f"(error types: {et_str}). Check upstream provider docs for this status code."
                )

            recs.append(
                Recommendation(
                    severity=severity,
                    title=title,
                    detail=detail,
                    evidence=f"{count} of {total} error events ({_pct(count, total):.1f}%) were `upstream_http_error` status={status} ({et_str}). Providers: {prov_str}.",
                )
            )

    if backend_retry > 0:
        recs.append(
            Recommendation(
                severity="info",
                title="backend_retry timeouts: upstream instability",
                detail=(
                    f"{backend_retry} `backend_retry` event(s) (ConnectTimeout/ReadError) show upstream "
                    "connectivity issues during the retry backoff. These are transient unless they "
                    "cluster; monitor the next window and check upstream health if they persist."
                ),
                evidence=f"{backend_retry} of {total} error events ({_pct(backend_retry, total):.1f}%) were `backend_retry`.",
            )
        )

    return recs


def _engine_cross_check_recommendations(
    result: AnalysisResult, config: dict | None
) -> list[Recommendation]:
    """Warn when proxy slot-time and engine eval timings diverge (AC 6).

    The cross-check compares the report's proxy-inferred phase slot-seconds
    with llama-server's own summed per-task eval durations
    (``engine_cross_check``, LP-0MVNWULLI006ZYXX). A structural skew is
    expected, so the warning only fires when a phase's **absolute** percentage
    delta exceeds ``local_engine_cross_check_threshold_pct`` (default 25 %,
    ``0`` disables). A phase diverging by at least twice the threshold is
    escalated to ``high``: at that size the gap is no longer the expected
    per-stream vs per-task difference and points at an accounting problem.
    """
    check = engine_cross_check.compute(result, config)
    divergent = check.get("divergent_phases") or []
    if not divergent:
        return []

    threshold = check["threshold_pct"]
    rows = []
    escalated = False
    for phase in divergent:
        entry = check[phase]
        delta_pct = entry["delta_pct"]
        escalated = escalated or abs(delta_pct) >= threshold * engine_cross_check.HIGH_SEVERITY_MULTIPLIER
        rows.append(
            f"{phase}: proxy {entry['proxy_slot_seconds']:.1f}s vs engine "
            f"{entry['engine_seconds']:.1f}s ({delta_pct:+.1f}%)"
        )

    return [
        Recommendation(
            severity="high" if escalated else "medium",
            title=(
                "Engine cross-check divergence: proxy slot-time and "
                "llama-server eval timings disagree"
            ),
            detail=(
                "The report's proxy-inferred phase slot-seconds and llama-server's "
                "own summed per-task eval durations diverge beyond the configured "
                "threshold. Both figures are slot-seconds (sums of durations), not "
                "wall-clock, and neither is comparable with `busy_seconds`. "
                f"{engine_cross_check.INTERPRETATION} "
                "If the divergence persists across windows, check for queueing/"
                "retries/cancelled work on the proxy side or unattributed local "
                "traffic on the engine side; tune "
                "`local_engine_cross_check_threshold_pct` in proxy/config.yaml "
                "only once the expected structural skew is understood."
            ),
            evidence=(
                f"{', '.join(rows)} — absolute percentage delta above the "
                f"{threshold:.1f}% threshold "
                "(`local_engine_cross_check_threshold_pct`)."
            ),
        )
    ]


def _log_source_recommendations(result: AnalysisResult) -> list[Recommendation]:
    """Warn when the llama-server log source is dead (LP-0MW3EED6R007NQUW).

    The Decode speed / Prompt eval speed / Engine cross-check sections are fed
    by llama-server's eval-timing log. When that live log source is absent,
    stale beyond the liveness window, or has no live writer, the parser
    records it under ``skipped_log_source_dead``; the recommendation names the
    resolved path and the reason in the same vocabulary as ``/health``'s
    ``llama_log_source_error``, so an empty report is never mistaken for a
    quiet window.
    """
    speed = getattr(result, "speed", None)
    dead = [
        d
        for d in (getattr(speed, "file_diagnostics", None) or [])
        if d.status == llama_log_parser.STATUS_LOG_SOURCE_DEAD
    ]
    if not dead:
        return []
    rows = [f"{d.name}: {d.reason}" for d in dead]
    return [
        Recommendation(
            severity="high",
            title=(
                "Log source unhealthy: the llama-server log source is dead — "
                "the speed and cross-check sections cannot carry samples"
            ),
            detail=(
                "The Decode speed / Prompt eval speed / Engine cross-check "
                "sections are fed by llama-server's eval-timing log; the live "
                "log is absent, stale beyond the liveness window, or has no "
                "live writer, so 'no samples' means the source is dead, not "
                "that the window was quiet. This is the same condition "
                "/health reports as `llama_log_source_error` "
                "(`llama_log_source_unhealthy`). Check where llama-server's "
                "output actually goes (for a containerised backend resolve it "
                "with `podman exec <container> readlink /proc/<pid>/fd/1`), "
                "re-attach the log relay, and confirm `/health` clears the "
                "error before trusting the next speed window."
            ),
            evidence=("; ".join(rows) + " — status `skipped_log_source_dead`."),
        )
    ]


def _slot_counts_str(fast_slots: int | None, cheap_slots: int | None) -> str:
    if fast_slots is not None and cheap_slots is not None:
        return f"{fast_slots} fast / {cheap_slots} cheap"
    if fast_slots is not None:
        return f"{fast_slots} (single bucket)"
    return "see proxy/config.yaml slot_schedule"
