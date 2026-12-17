"""Chunked cache reuse (``n_cache_reuse``) measurement arithmetic.

LP-0MXI5Z0FA005QQGE (cache-efficiency lever L2).  ``n_cache_reuse`` enables
llama-server's chunked prefix reuse: when the *new* prompt's remaining tokens
appear later in the slot's cached prompt, llama-server shifts that cached KV
chunk into the new position instead of re-prefilling it.

This module is the pure half of the measurement: marker parsing and byte-span
attribution, the correctness gate (reuse-on vs reuse-off completions must be
identical), the per-(shape, threshold) reuse fraction against the in-run
reuse-off baseline, the shift-cost decomposition, and the go/no-go
recommendation.  The HTTP driver lives in
:mod:`benchmarks.slot_save_restore_benchmark` (mode ``cache-reuse``) so no
second driver is built.

Safety comes first: a bad shift on this hybrid attention + recurrent build can
corrupt rather than merely slow, so :func:`correctness_gate` runs before any
reuse-fraction or cost claim and a mismatch fails the run with the offending
prompt recorded.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

MEASUREMENT = "chunked_cache_reuse"

#: The invalidation item's five shapes plus one that actually exercises the
#: chunk-reuse mechanism.  ``removed_mid_block`` is the cached prompt with an
#: extra middle span that the new prompt omits: llama-server advances through
#: the extra span and shifts the matching suffix into place.  A changed head
#: (``prefix_drift``) is the opposite direction: the new prompt starts with
#: tokens the cached prompt never contained, which is why it is measured too.
SHAPES: tuple[str, ...] = (
    "exact_replay",
    "one_turn_extension",
    "prefix_drift",
    "removed_mid_block",
    "cold_control",
    "cross_slot",
)

SAME_SLOT = "same_slot"
CROSS_SLOT = "cross_slot"
SKIPPED_NO_SECOND_SLOT = "skipped:no_second_slot"

DEFAULT_THRESHOLDS: tuple[int, ...] = (64, 256, 1024)
BASELINE_THRESHOLD = 0

REUSE_OFF = "reuse_off"
REUSE_ON = "reuse_on"

REUSING_CHUNK = "reusing_chunk"
TRYING_REUSE = "trying_reuse"
UNSUPPORTED = "cache_reuse_unsupported"

_RE_REUSING = re.compile(
    r"reusing chunk with size (\d+), shifting KV cache "
    r"\[(\d+), (\d+)\) -> \[(\d+), (\d+)\)"
)
_RE_TRYING = re.compile(r"trying to reuse chunks with size > (\d+), n_past = (\d+)")
_RE_UNSUPPORTED = re.compile(r"cache reuse is not supported - ignoring n_cache_reuse = (\d+)")
_RE_SLOT = re.compile(r"\bslot\s+\S+:\s+id\s+(\d+)\s+\|\s+task\s+(-?\d+)\s+\|")


def parse_thresholds(spec: str | Sequence[int] | None = None) -> tuple[int, ...]:
    """Parse a ``--thresholds`` spec (comma-separated positive ints)."""
    if spec is None:
        return DEFAULT_THRESHOLDS
    if isinstance(spec, str):
        tokens = [token.strip() for token in spec.split(",") if token.strip()]
    else:
        tokens = list(spec)
    if not tokens:
        return DEFAULT_THRESHOLDS
    out: list[int] = []
    for token in tokens:
        try:
            value = int(token)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid cache-reuse threshold {token!r}: must be a positive integer") from exc
        if value <= 0:
            raise ValueError(f"invalid cache-reuse threshold {token!r}: must be a positive integer")
        if value not in out:
            out.append(value)
    return tuple(sorted(out))


def parse_markers(text: str) -> list[dict[str, Any]]:
    """Every cache-reuse marker in *text*, in order, with its offset.

    ``reusing chunk with size N, shifting KV cache [a, b) -> [c, d)`` is the
    AC4 confirmation that a block was actually shifted (never inferred from a
    latency or token-count delta).  ``trying to reuse chunks`` and the
    unsupported warning are recorded when present.  The slot id and task id
    from the log line prefix are captured so a marker can be attributed to the
    slot that produced it, not only to a byte span.
    """
    out: list[dict[str, Any]] = []
    for line_match in re.finditer(r"[^\n]*(?:\n|$)", text):
        line = line_match.group(0)
        if not line:
            continue
        base = line_match.start()
        slot_match = _RE_SLOT.search(line)
        slot_id = int(slot_match.group(1)) if slot_match else None
        task_id = int(slot_match.group(2)) if slot_match else None
        for match in _RE_REUSING.finditer(line):
            size, head_c, head_c_end, head_p, head_p_end = (int(g) for g in match.groups())
            out.append(
                {
                    "kind": REUSING_CHUNK,
                    "offset": base + match.start(),
                    "size": size,
                    "head_c": head_c,
                    "head_c_end": head_c_end,
                    "head_p": head_p,
                    "head_p_end": head_p_end,
                    "kv_shift": head_p - head_c,
                    "slot_id": slot_id,
                    "task_id": task_id,
                }
            )
        for match in _RE_TRYING.finditer(line):
            out.append(
                {
                    "kind": TRYING_REUSE,
                    "offset": base + match.start(),
                    "threshold": int(match.group(1)),
                    "n_past": int(match.group(2)),
                    "slot_id": slot_id,
                    "task_id": task_id,
                }
            )
        for match in _RE_UNSUPPORTED.finditer(line):
            out.append(
                {
                    "kind": UNSUPPORTED,
                    "offset": base + match.start(),
                    "threshold": int(match.group(1)),
                    "slot_id": slot_id,
                    "task_id": task_id,
                }
            )
    return sorted(out, key=lambda marker: marker["offset"])


def attribute(
    markers: Sequence[dict[str, Any]],
    spans: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Attribute every marker to the one attempt whose byte span contains it.

    A marker whose line carries a slot id is only attributed to a span for the
    same slot: production traffic on the other slot can log inside the same
    byte span, and counting that as our reuse would be a false confirmation.
    Anything outside every matching span is returned as ``unattributed``.
    """
    by_attempt: dict[Any, list[dict[str, Any]]] = {}
    unattributed: list[dict[str, Any]] = []
    for marker in markers:
        owner = None
        offset = marker.get("offset", -1)
        marker_slot = marker.get("slot_id")
        for span in spans:
            if not (span["start"] <= offset < span["end"]):
                continue
            span_slot = span.get("slot_id")
            if marker_slot is not None and span_slot is not None and marker_slot != span_slot:
                continue
            owner = span.get("attempt", span.get("id"))
            break
        if owner is None:
            unattributed.append(marker)
        else:
            by_attempt.setdefault(owner, []).append(marker)
    return {"by_attempt": by_attempt, "unattributed": unattributed}


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[mid], 4)
    return round((ordered[mid - 1] + ordered[mid]) / 2, 4)


def _stats(values: Sequence[float]) -> tuple[float | None, float | None]:
    return _mean(values), _median(values)


def _completion(attempt: dict[str, Any]) -> dict[str, Any]:
    return attempt.get("completion") if isinstance(attempt.get("completion"), dict) else {}


def _key(attempt: dict[str, Any]) -> tuple[str, Any, Any]:
    return (
        str(attempt.get("shape", "unknown")),
        attempt.get("band"),
        attempt.get("target_tokens"),
    )


def _cell_key(shape: str, target_tokens: Any, threshold: int) -> str:
    return f"{shape}|{target_tokens}|threshold={threshold}"


def _output(completion: dict[str, Any]) -> tuple[Any, Any]:
    return completion.get("content"), completion.get("reasoning_content")


def correctness_gate(attempts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """AC1: reuse-on and reuse-off completions must be identical, shape by shape.

    A missing baseline or a non-ok completion is a failure to verify, not a
    pass: the gate is only green when comparisons ran and none diverged.  A
    mismatch records the offending prompt itself (plus its sha256) so the
    failure can be reproduced.
    """
    baselines: dict[tuple[str, Any, Any], dict[str, Any]] = {}
    for attempt in attempts:
        if str(attempt.get("slot_relation", "")).startswith("skipped"):
            continue
        if int(attempt.get("threshold") or 0) == BASELINE_THRESHOLD:
            baselines[_key(attempt)] = attempt

    comparisons = 0
    checked_shapes: set[str] = set()
    mismatches: list[dict[str, Any]] = []
    for attempt in attempts:
        if str(attempt.get("slot_relation", "")).startswith("skipped"):
            continue
        threshold = int(attempt.get("threshold") or 0)
        if threshold <= 0:
            continue
        shape, _band, target = _key(attempt)
        checked_shapes.add(shape)
        base = baselines.get(_key(attempt))
        prompt = attempt.get("replay_prompt") or (base or {}).get("replay_prompt")
        prompt_sha = (
            sha256(prompt.encode("utf-8")).hexdigest()
            if isinstance(prompt, str)
            else attempt.get("prompt_sha256")
        )
        record = {
            "shape": shape,
            "target_tokens": target,
            "threshold": threshold,
            "slot_relation": attempt.get("slot_relation"),
            "prompt_sha256": prompt_sha,
            "offending_prompt": prompt,
        }
        if base is None:
            mismatches.append({**record, "reason": "missing_baseline"})
            continue
        base_completion = _completion(base)
        reuse_completion = _completion(attempt)
        if base_completion.get("outcome") != "ok" or reuse_completion.get("outcome") != "ok":
            mismatches.append(
                {
                    **record,
                    "reason": (
                        "completion_not_ok: "
                        f"baseline={base_completion.get('outcome')} "
                        f"reuse={reuse_completion.get('outcome')}"
                    ),
                    "baseline_content": base_completion.get("content"),
                    "reuse_content": reuse_completion.get("content"),
                }
            )
            continue
        comparisons += 1
        if _output(base_completion) != _output(reuse_completion):
            mismatches.append(
                {
                    **record,
                    "reason": "output_diverged",
                    "baseline_content": base_completion.get("content"),
                    "reuse_content": reuse_completion.get("content"),
                    "baseline_reasoning_content": base_completion.get("reasoning_content"),
                    "reuse_reasoning_content": reuse_completion.get("reasoning_content"),
                }
            )
    checked = bool(checked_shapes)
    return {
        "checked": checked,
        "ok": checked and not mismatches,
        "comparisons": comparisons,
        "shapes_checked": sorted(checked_shapes),
        "mismatches": mismatches,
    }


def _marker_chunks(attempt: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        marker
        for marker in attempt.get("markers") or []
        if marker.get("kind") == REUSING_CHUNK
    ]


def _cell(
    shape: str,
    target_tokens: Any,
    threshold: int,
    baselines: Sequence[dict[str, Any]],
    ons: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    base_ok = [a for a in baselines if _completion(a).get("outcome") == "ok"]
    on_ok = [a for a in ons if _completion(a).get("outcome") == "ok"]

    def values(rows: Sequence[dict[str, Any]], key: str) -> list[float]:
        out: list[float] = []
        for row in rows:
            value = _num(_completion(row).get(key))
            if value is not None:
                out.append(value)
        return out

    base_by_band = {a.get("band"): a for a in base_ok}
    pairs = [
        (base_by_band[a.get("band")], a)
        for a in on_ok
        if a.get("band") in base_by_band
    ]

    ratio_deltas: list[float] = []
    token_deltas: list[float] = []
    recovered_tokens_sum = 0.0
    net_saved_ms: list[float] = []
    avoided_ms: list[float] = []
    shift_overhead_ms: list[float] = []
    for base, on in pairs:
        bc = _completion(base)
        oc = _completion(on)
        base_ratio = _num(bc.get("cached_ratio"))
        on_ratio = _num(oc.get("cached_ratio"))
        if base_ratio is not None and on_ratio is not None:
            ratio_deltas.append(on_ratio - base_ratio)
        base_tokens = _num(bc.get("cached_tokens"))
        on_tokens = _num(oc.get("cached_tokens"))
        if base_tokens is not None and on_tokens is not None:
            delta_tokens = on_tokens - base_tokens
            token_deltas.append(delta_tokens)
            recovered_tokens_sum += delta_tokens
        base_ms = _num(bc.get("prompt_ms"))
        on_ms = _num(oc.get("prompt_ms"))
        base_n = _num(bc.get("prompt_n"))
        on_n = _num(oc.get("prompt_n"))
        if base_ms is not None and on_ms is not None:
            net_saved_ms.append(base_ms - on_ms)
        if (
            base_ms is not None
            and on_ms is not None
            and base_n is not None
            and on_n is not None
            and base_n > 0
        ):
            avoided_tokens = max(0.0, base_n - on_n)
            avoided_ms.append(base_ms * avoided_tokens / base_n)
            shift_overhead_ms.append(on_ms - base_ms * on_n / base_n)

    chunk_sizes: list[int] = []
    for attempt in ons:
        chunk_sizes.extend(int(marker.get("size") or 0) for marker in _marker_chunks(attempt))
    confirmed_tokens_sum = sum(chunk_sizes)

    base_ratio_mean, base_ratio_median = _stats(values(base_ok, "cached_ratio"))
    on_ratio_mean, on_ratio_median = _stats(values(on_ok, "cached_ratio"))
    base_cached_mean, base_cached_median = _stats(values(base_ok, "cached_tokens"))
    on_cached_mean, on_cached_median = _stats(values(on_ok, "cached_tokens"))
    base_prompt_n_mean, base_prompt_n_median = _stats(values(base_ok, "prompt_n"))
    on_prompt_n_mean, on_prompt_n_median = _stats(values(on_ok, "prompt_n"))
    base_ms_mean, base_ms_median = _stats(values(base_ok, "prompt_ms"))
    on_ms_mean, on_ms_median = _stats(values(on_ok, "prompt_ms"))

    log_matches_signal: bool | None = None
    if pairs:
        log_matches_signal = abs(recovered_tokens_sum - confirmed_tokens_sum) <= max(
            16.0, 0.05 * max(1.0, sum(chunk_sizes) or recovered_tokens_sum)
        )

    return {
        "shape": shape,
        "target_tokens": target_tokens,
        "threshold": threshold,
        "reuse_enabled": True,
        "attempts": len(ons),
        "measured_attempts": len(on_ok),
        "baseline_attempts": len(baselines),
        "baseline_measured_attempts": len(base_ok),
        "mean_cached_ratio": on_ratio_mean,
        "median_cached_ratio": on_ratio_median,
        "baseline_mean_cached_ratio": base_ratio_mean,
        "baseline_median_cached_ratio": base_ratio_median,
        "cached_ratio_delta_mean": _mean(ratio_deltas),
        "cached_ratio_delta_median": _median(ratio_deltas),
        "mean_cached_tokens": on_cached_mean,
        "median_cached_tokens": on_cached_median,
        "baseline_mean_cached_tokens": base_cached_mean,
        "baseline_median_cached_tokens": base_cached_median,
        "cached_tokens_delta_mean": _mean(token_deltas),
        "mean_prompt_n": on_prompt_n_mean,
        "median_prompt_n": on_prompt_n_median,
        "baseline_mean_prompt_n": base_prompt_n_mean,
        "baseline_median_prompt_n": base_prompt_n_median,
        "log_confirmed_chunks_sum": len(chunk_sizes),
        "log_confirmed_tokens_sum": confirmed_tokens_sum,
        "log_confirmed_chunk_sizes": chunk_sizes,
        "token_signal_recovered_tokens_sum": round(recovered_tokens_sum, 3),
        "log_confirmed_matches_token_signal": log_matches_signal,
        "baseline_prompt_ms_mean": base_ms_mean,
        "baseline_prompt_ms_median": base_ms_median,
        "reuse_on_prompt_ms_mean": on_ms_mean,
        "reuse_on_prompt_ms_median": on_ms_median,
        "net_prompt_ms_saved_mean": _mean(net_saved_ms),
        "net_prompt_ms_saved_median": _median(net_saved_ms),
        "re_prefill_cost_avoided_ms_mean": _mean(avoided_ms),
        "re_prefill_cost_avoided_ms_median": _median(avoided_ms),
        "estimated_shift_overhead_ms_mean": _mean(shift_overhead_ms),
        "estimated_shift_overhead_ms_median": _median(shift_overhead_ms),
        "slot_relations": sorted({str(a.get("slot_relation")) for a in ons}),
        "slot_ids": sorted({a.get("slot_id") for a in ons if a.get("slot_id") is not None}),
    }


def _threshold_summary(threshold: int, cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    threshold_cells = [c for c in cells if c["threshold"] == threshold]
    triggering = [c for c in threshold_cells if (c.get("log_confirmed_chunks_sum") or 0) > 0]
    net_values = [
        c["net_prompt_ms_saved_mean"]
        for c in triggering
        if c.get("net_prompt_ms_saved_mean") is not None
    ]
    ratio_deltas = [
        c["cached_ratio_delta_mean"]
        for c in threshold_cells
        if c.get("cached_ratio_delta_mean") is not None
    ]
    return {
        "threshold": threshold,
        "cells": len(threshold_cells),
        "triggering_shapes": sorted({c["shape"] for c in triggering}),
        "log_confirmed_chunks_sum": sum(c.get("log_confirmed_chunks_sum") or 0 for c in threshold_cells),
        "log_confirmed_tokens_sum": sum(c.get("log_confirmed_tokens_sum") or 0 for c in threshold_cells),
        "token_signal_recovered_tokens_sum": round(
            sum(c.get("token_signal_recovered_tokens_sum") or 0 for c in threshold_cells), 3
        ),
        "max_cached_ratio_delta_mean": max(ratio_deltas) if ratio_deltas else None,
        "best_net_prompt_ms_saved_mean": max(net_values) if net_values else None,
        "sum_net_prompt_ms_saved_mean": _mean(net_values) if net_values else None,
    }


def _server_support(attempts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What llama-server said about ``n_cache_reuse`` on the reuse-on requests.

    A ``cache reuse is not supported - ignoring n_cache_reuse = N`` warning is
    the server refusing the request field outright (on this hybrid Qwen35
    build it comes from ``llama_kv_cache::get_can_shift()`` being false under
    M-RoPE's ``n_pos_per_embd() > 1``).  When that line appears, no chunk was
    shifted and any reuse-fraction claim would be meaningless; the gate and
    measurement must report the refusal instead.
    """
    reuse_on_attempts = [
        a
        for a in attempts
        if not str(a.get("slot_relation", "")).startswith("skipped")
        and int(a.get("threshold") or 0) > 0
    ]
    unsupported_markers: list[dict[str, Any]] = []
    for attempt in reuse_on_attempts:
        for marker in attempt.get("markers") or []:
            if marker.get("kind") == UNSUPPORTED:
                unsupported_markers.append(
                    {
                        "threshold": marker.get("threshold"),
                        "slot_id": marker.get("slot_id"),
                        "offset": marker.get("offset"),
                    }
                )
    return {
        "supported": len(unsupported_markers) == 0,
        "reuse_on_requests": len(reuse_on_attempts),
        "unsupported_markers": len(unsupported_markers),
        "unsupported_thresholds": sorted(
            {m["threshold"] for m in unsupported_markers if m.get("threshold") is not None}
        ),
        "warning": (
            "llama-server logged 'cache reuse is not supported - ignoring n_cache_reuse' "
            f"on {len(unsupported_markers)} reuse-on request(s)"
            if unsupported_markers
            else None
        ),
    }


def _recommendation(
    correctness: dict[str, Any],
    threshold_summaries: Sequence[dict[str, Any]],
    cells: Sequence[dict[str, Any]],
    server_support: dict[str, Any] | None = None,
) -> dict[str, Any]:
    server_support = server_support or {"supported": True, "unsupported_markers": 0}
    if not server_support.get("supported", True):
        return {
            "decision": "no_go",
            "chosen_threshold": None,
            "failure_mode": "cache_reuse_unsupported",
            "rationale": (
                "llama-server refused the per-request n_cache_reuse field on "
                f"{server_support.get('unsupported_markers', 0)} reuse-on request(s) "
                "('cache reuse is not supported - ignoring n_cache_reuse'), so no chunk "
                "was shifted; chunked KV reuse is structurally unavailable on this build "
                "and configuration (llama_kv_cache::get_can_shift() is false under "
                "M-RoPE's n_pos_per_embd() > 1). Do not retry this lever until the "
                "engine or model geometry changes."
            ),
            "evidence": {
                "correctness": correctness,
                "server_support": server_support,
                "thresholds": list(threshold_summaries),
            },
            "follow_up_required": False,
        }
    if not correctness.get("checked") or not correctness.get("ok"):
        return {
            "decision": "no_go",
            "chosen_threshold": None,
            "failure_mode": "correctness_gate_failed",
            "rationale": (
                "Correctness gate failed: reuse-on and reuse-off completions diverged "
                f"({len(correctness.get('mismatches') or [])} mismatch(es)); do not enable "
                "n_cache_reuse on this build."
            ),
            "evidence": {"correctness": correctness},
            "follow_up_required": False,
        }
    if not any(
        (s.get("log_confirmed_chunks_sum") or 0) > 0 for s in threshold_summaries
    ):
        return {
            "decision": "no_go",
            "chosen_threshold": None,
            "failure_mode": "no_chunk_reuse_observed",
            "rationale": (
                "No threshold produced a server-log 'reusing chunk' line on the measured "
                "shapes, so chunked reuse is not triggered by this workload."
            ),
            "evidence": {"thresholds": list(threshold_summaries)},
            "follow_up_required": False,
        }
    candidates = [
        s
        for s in threshold_summaries
        if (s.get("log_confirmed_chunks_sum") or 0) > 0
        and (s.get("token_signal_recovered_tokens_sum") or 0) > 0
        and (s.get("best_net_prompt_ms_saved_mean") or 0) > 0
        and (s.get("max_cached_ratio_delta_mean") or 0) > 0
    ]
    if not candidates:
        return {
            "decision": "no_go",
            "chosen_threshold": None,
            "failure_mode": "shift_cost_exceeds_savings",
            "rationale": (
                "Chunk reuse was logged, but no threshold showed a positive net prompt-time "
                "saving against the in-run reuse-off baseline; the shift cost outweighs the "
                "re-prefill it avoids."
            ),
            "evidence": {"thresholds": list(threshold_summaries)},
            "follow_up_required": False,
        }
    best = max(
        candidates,
        key=lambda s: (
            s.get("token_signal_recovered_tokens_sum") or 0,
            s.get("best_net_prompt_ms_saved_mean") or 0,
            s.get("threshold") or 0,
        ),
    )
    threshold = int(best["threshold"])
    triggering = ", ".join(best.get("triggering_shapes") or [])
    cell = next(
        (
            c
            for c in cells
            if c["threshold"] == threshold
            and (c.get("log_confirmed_chunks_sum") or 0) > 0
        ),
        {},
    )
    return {
        "decision": "go",
        "chosen_threshold": threshold,
        "failure_mode": None,
        "rationale": (
            f"Correctness gate passed ({correctness.get('comparisons', 0)} comparisons) and "
            f"n_cache_reuse={threshold} recovered "
            f"{best.get('token_signal_recovered_tokens_sum', 0)} tokens "
            f"({best.get('log_confirmed_chunks_sum', 0)} log-confirmed chunks on {triggering}) "
            f"with net prompt-time saving {best.get('best_net_prompt_ms_saved_mean')} ms "
            f"({cell.get('shape')} best cell)."
        ),
        "evidence": {
            "correctness": correctness,
            "thresholds": list(threshold_summaries),
            "chosen_cell": cell,
        },
        "follow_up": (
            f"File a follow-up to enable per-request n_cache_reuse={threshold} in the proxy "
            "request body (proxy/proxy/router_helpers.py) behind a rollout gate."
        ),
        "follow_up_required": True,
    }


def summarise(
    attempts: Iterable[dict[str, Any]],
    *,
    thresholds: Sequence[int] | None = None,
    build_info: str | None = None,
    unattributed_markers: int = 0,
) -> dict[str, Any]:
    attempts = list(attempts)
    non_skipped = [
        a for a in attempts if not str(a.get("slot_relation", "")).startswith("skipped")
    ]
    skipped = [
        a for a in attempts if str(a.get("slot_relation", "")).startswith("skipped")
    ]
    threshold_list = sorted(
        set(thresholds)
        if thresholds
        else {int(a.get("threshold") or 0) for a in non_skipped if int(a.get("threshold") or 0) > 0}
    )

    grouped: dict[tuple[str, Any, Any], dict[str, list[dict[str, Any]]]] = {}
    for attempt in non_skipped:
        key = _key(attempt)
        bucket = grouped.setdefault(key, {"baseline": [], "reuse": []})
        if int(attempt.get("threshold") or 0) == BASELINE_THRESHOLD:
            bucket["baseline"].append(attempt)
        else:
            bucket["reuse"].append(attempt)

    cells: dict[str, dict[str, Any]] = {}
    for (shape, band, target), groups in grouped.items():
        by_threshold: dict[int, list[dict[str, Any]]] = {}
        for attempt in groups["reuse"]:
            by_threshold.setdefault(int(attempt.get("threshold") or 0), []).append(attempt)
        for threshold in threshold_list:
            ons = by_threshold.get(threshold, [])
            if not ons:
                continue
            cells[_cell_key(shape, target, threshold)] = _cell(
                shape, target, threshold, groups["baseline"], ons
            )

    cell_list = list(cells.values())
    threshold_summaries = [
        _threshold_summary(threshold, cell_list) for threshold in threshold_list
    ]
    correctness = correctness_gate(attempts)
    server_support = _server_support(attempts)
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "measurement": MEASUREMENT,
        "build_info": build_info,
        "thresholds": list(threshold_list),
        "baseline_threshold": BASELINE_THRESHOLD,
        "shapes": list(SHAPES),
        "attempts": len(attempts),
        "shapes_attempted": sorted({str(a.get("shape")) for a in non_skipped}),
        "shapes_skipped": sorted({str(a.get("shape")) for a in skipped}),
        "skipped_no_second_slot": sum(
            1 for a in skipped if a.get("slot_relation") == SKIPPED_NO_SECOND_SLOT
        ),
        "unattributed_markers": int(unattributed_markers),
        "server_support": server_support,
        "correctness": correctness,
        "cells": dict(sorted(cells.items())),
        "thresholds_summary": threshold_summaries,
    }
    result["recommendation"] = _recommendation(
        correctness, threshold_summaries, cell_list, server_support
    )
    result["verdict"] = result["recommendation"]["rationale"]
    return result


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    return "—" if value is None else f"{value:.1%}"


def _pair(mean: Any, median: Any, digits: int = 1) -> str:
    if mean is None and median is None:
        return "—"
    return f"{_fmt(mean, digits)} / {_fmt(median, digits)}"


def render_markdown(result: dict[str, Any]) -> str:
    correctness = result.get("correctness") or {}
    recommendation = result.get("recommendation") or {}
    lines = [
        "# Chunked cache reuse (n_cache_reuse)",
        "",
        f"Build: {result.get('build_info') or 'unknown'}",
        f"Run label: {result.get('run_label', '—')}",
        f"Llama-server log: {result.get('llama_log') or '—'}",
        f"Thresholds swept: {', '.join(str(t) for t in result.get('thresholds') or [])} "
        f"(baseline threshold {result.get('baseline_threshold', 0)})",
        "",
        "## Gate and recommendation",
        "",
        f"Correctness gate (AC1): {'PASS' if correctness.get('ok') else 'FAIL'} — "
        f"{correctness.get('comparisons', 0)} comparisons, "
        f"{len(correctness.get('mismatches') or [])} mismatch(es), "
        f"shapes checked: {', '.join(correctness.get('shapes_checked') or []) or '—'}",
        f"Server support: {'supported' if (result.get('server_support') or {}).get('supported', True) else 'UNSUPPORTED'} — "
        f"{(result.get('server_support') or {}).get('warning') or 'no refusal warning logged'}",
        f"Unattributed log markers: {result.get('unattributed_markers', 0)}",
        f"**Decision: {str(recommendation.get('decision', 'unknown')).upper()}**"
        + (
            f" — chosen threshold n_cache_reuse={recommendation.get('chosen_threshold')}"
            if recommendation.get("chosen_threshold") is not None
            else ""
        )
        + (
            f" — failure mode: {recommendation.get('failure_mode')}"
            if recommendation.get("failure_mode")
            else ""
        ),
        "",
        str(recommendation.get("rationale") or ""),
        "",
        "## Reuse fraction and shift cost per shape and threshold",
        "",
        "Cached ratio and prompt wall time are shown as mean / median. Shift cost is the "
        "reuse-on prompt wall time beyond the residual prefill expected at the baseline "
        "rate; avoided re-prefill is the baseline prompt time for the tokens no longer "
        "processed; net saved = avoided - shift overhead.",
        "",
        "| shape | tokens | threshold | base cached ratio | reuse cached ratio | delta ratio | base prompt ms | reuse prompt ms | net saved ms | avoided ms | shift overhead ms | log chunks | log tokens |",
        "|---|---|---:|---|---|---|---|---|---|---|---|---:|---:|",
    ]
    for cell in (result.get("cells") or {}).values():
        lines.append(
            f"| {cell['shape']} | {cell['target_tokens']} | {cell['threshold']} | "
            f"{_pair(cell['baseline_mean_cached_ratio'], cell['baseline_median_cached_ratio'], 3)} | "
            f"{_pair(cell['mean_cached_ratio'], cell['median_cached_ratio'], 3)} | "
            f"{_pair(cell['cached_ratio_delta_mean'], cell['cached_ratio_delta_median'], 3)} | "
            f"{_pair(cell['baseline_prompt_ms_mean'], cell['baseline_prompt_ms_median'])} | "
            f"{_pair(cell['reuse_on_prompt_ms_mean'], cell['reuse_on_prompt_ms_median'])} | "
            f"{_pair(cell['net_prompt_ms_saved_mean'], cell['net_prompt_ms_saved_median'])} | "
            f"{_pair(cell['re_prefill_cost_avoided_ms_mean'], cell['re_prefill_cost_avoided_ms_median'])} | "
            f"{_pair(cell['estimated_shift_overhead_ms_mean'], cell['estimated_shift_overhead_ms_median'])} | "
            f"{cell['log_confirmed_chunks_sum']} | {cell['log_confirmed_tokens_sum']} |"
        )
    if result.get("shapes_skipped"):
        lines.append("")
        lines.append(
            "Skipped shapes (recorded, not dropped): "
            + ", ".join(result["shapes_skipped"])
        )
    mismatches = correctness.get("mismatches") or []
    if mismatches:
        lines.extend(["", "## Correctness mismatches", ""])
        for mismatch in mismatches:
            prompt = mismatch.get("offending_prompt")
            excerpt = (prompt[:200] + "…") if isinstance(prompt, str) and len(prompt) > 200 else prompt
            lines.append(
                f"- {mismatch.get('shape')} threshold {mismatch.get('threshold')}: "
                f"{mismatch.get('reason')} (prompt sha256 {mismatch.get('prompt_sha256')}); "
                f"offending prompt excerpt: {excerpt!r}"
            )
    return "\n".join(lines) + "\n"


def write_artifact(result: dict[str, Any], output_dir: Path | str, run_label: str) -> Path:
    directory = Path(output_dir) / str(run_label)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cache_reuse.json").write_text(json.dumps(result, indent=2) + "\n")
    (directory / "cache-reuse-report.md").write_text(render_markdown(result))
    return directory
