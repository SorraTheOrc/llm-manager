"""Restore hit-rate and cost: the paired cold-vs-restored comparison.

LP-0MVKU2IOR000T1OD (measurement 2 of the virtual-slot spike, parent
LP-0MVGD9ZKI004ETTE). The load-bearing question is whether a restore **actually
avoids re-prefill**, and what it costs — not whether a restore returned HTTP 200.

Hit is therefore derived from **tokens**, never from latency::

    cached_tokens = prompt_total - timings.prompt_n
    cached_ratio = cached_tokens / prompt_total

A restore that returns OK and then re-prefills the whole prompt is a **miss**:
that is exactly how a hybrid-attention model "silently ignores" a snapshot, and
it is the distinction between "restore is broken" (non-200) and "restore is
ignored" (200 + full re-prefill). Latency is reported beside the hit signal,
never used as its definition.

Everything here is pure so the arithmetic is testable without a GPU.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

HIT = "hit"
PARTIAL = "partial"
MISS = "miss"
NO_MEASUREMENT = "no_measurement"
RESTORE_FAILED = "restore_failed"
CLEAR_NOT_PROVEN = "clear_not_proven"


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(0, min(len(ordered) - 1, round(pct / 100.0 * (len(ordered) - 1))))
    return ordered[rank]


def cached_tokens(prompt_total: Any, prompt_n: Any) -> tuple[int | None, float | None]:
    """``(cached_tokens, cached_ratio)``; ``None`` when either side is missing.

    ``prompt_n == 0`` is a **full** hit: the restored KV satisfied the entire
    prompt. This mirrors ``slot_cache_ratio``/``derive_cached`` so the spike and
    the production metric cannot drift apart.
    """
    total = _num(prompt_total)
    processed = _num(prompt_n)
    if total is None or processed is None or total <= 0:
        return None, None
    cached = max(0.0, total - max(0.0, processed))
    return int(cached), round(cached / total, 4)


def classify(row: dict[str, Any], hit_threshold: float = 0.9) -> dict[str, Any]:
    """Label one replay: ``hit`` / ``partial`` / ``miss`` / undecidable."""
    out: dict[str, Any] = {
        "outcome": row.get("outcome"),
        "prompt_total": row.get("prompt_total"),
        "prompt_n": row.get("prompt_n"),
        "first_byte_s": _num(row.get("first_byte_s", row.get("elapsed_s"))),
    }
    cached, ratio = cached_tokens(row.get("prompt_total"), row.get("prompt_n"))
    out["cached_tokens"] = cached
    out["cached_ratio"] = ratio
    if row.get("outcome") not in (None, "ok"):
        out["class"] = NO_MEASUREMENT
        out["why"] = f"completion_{row.get('outcome')}"
    elif ratio is None:
        out["class"] = NO_MEASUREMENT
        out["why"] = "no_prompt_token_counts"
    elif ratio >= hit_threshold:
        out["class"] = HIT
    elif ratio <= 0.0:
        out["class"] = MISS
    else:
        out["class"] = PARTIAL
    return out


def pair_summary(
    pairs: Iterable[dict[str, Any]],
    hit_threshold: float = 0.9,
) -> dict[str, Any]:
    """Aggregate paired ``cold``/``restored`` attempts into the spike's table.

    Each input pair carries ``band``/``target_tokens`` plus a ``cold`` row and a
    ``restored`` row (which may additionally carry ``restore_outcome`` and
    ``clear_proven``). The clear proof is part of the result, because a pair
    measured without clearing the slot compares a prefix against itself and
    proves nothing.
    """
    by_size: dict[str, list[dict[str, Any]]] = {}
    for pair in pairs:
        key = str(pair.get("target_tokens") or pair.get("band") or "unknown")
        by_size.setdefault(key, []).append(pair)

    cells: dict[str, dict[str, Any]] = {}
    for key, group in sorted(by_size.items(), key=_sort_key):
        cold_s: list[float] = []
        restored_s: list[float] = []
        classes: dict[str, int] = {}
        clears_proven = 0
        restores_ok = 0
        disagreements: list[str] = []

        for pair in group:
            cold = classify(pair.get("cold") or {}, hit_threshold)
            cold_s += [v for v in [cold["first_byte_s"]] if v is not None]

            restored_row = pair.get("restored") or {}
            if pair.get("clear_proven"):
                clears_proven += 1
            if restored_row.get("restore_outcome") in (None, "ok"):
                restores_ok += 1
            restored = classify(restored_row, hit_threshold)
            restored_s += [v for v in [restored["first_byte_s"]] if v is not None]
            classes[restored["class"]] = classes.get(restored["class"], 0) + 1

            # Cross-check the response's own cached-token figure against the
            # token-derived one; a disagreement is recorded, never averaged.
            response_cached = _num(
                (restored_row.get("usage_details") or {}).get("cached_tokens")
            )
            if response_cached is not None and restored["cached_tokens"] is not None:
                if abs(response_cached - restored["cached_tokens"]) > 1:
                    disagreements.append(
                        f"ratio_vs_usage: derived={restored['cached_tokens']} "
                        f"usage={int(response_cached)}"
                    )

        attempts = len(group)
        cold_p50 = percentile(cold_s, 50)
        restored_p50 = percentile(restored_s, 50)
        speedup = (
            round(cold_p50 / restored_p50, 2)
            if cold_p50 and restored_p50 and restored_p50 > 0
            else None
        )
        cells[key] = {
            "attempts": attempts,
            "hit_rate": round(classes.get(HIT, 0) / attempts, 4) if attempts else None,
            "classes": classes,
            "restores_ok": restores_ok,
            "clear_proven": clears_proven,
            "cold_first_byte_s_p50": cold_p50,
            "restored_first_byte_s_p50": restored_p50,
            "speedup_factor": speedup,
            "median_cached_ratio": percentile(
                [
                    r
                    for r in (
                        classify(p.get("restored") or {}, hit_threshold)["cached_ratio"]
                        for p in group
                    )
                    if r is not None
                ],
                50,
            ),
            "cross_check_disagreements": disagreements,
        }

    total = sum(c["attempts"] for c in cells.values())
    hits = sum(c["classes"].get(HIT, 0) for c in cells.values())
    unproven = sum(c["attempts"] - c["clear_proven"] for c in cells.values())
    return {
        "schema_version": SCHEMA_VERSION,
        "measurement": "restore_hit_rate",
        "hit_threshold": hit_threshold,
        "attempts": total,
        "hit_rate": round(hits / total, 4) if total else None,
        "clear_unproven_attempts": unproven,
        "by_size": cells,
    }


def _sort_key(item: tuple[str, Any]) -> tuple[int, float | str]:
    value = _num(item[0])
    return (0, value) if value is not None else (1, item[0])


def verdict_line(result: dict[str, Any]) -> str:
    """One sentence: does a restore avoid re-prefill, and by how much (AC5-style)."""
    cells = result.get("by_size") or {}
    if not cells:
        return "No paired attempts: nothing to conclude about restore hit-rate."
    speeds = [
        (k, c["speedup_factor"])
        for k, c in cells.items()
        if c.get("speedup_factor") is not None
    ]
    best = max(speeds, key=lambda kv: kv[1]) if speeds else None
    rate = result.get("hit_rate")
    if rate is None:
        return "Hit-rate undecidable: no attempt carried both prompt token counts."
    tail = (
        f"; fastest size {best[0]} tokens at {best[1]}x"
        if best
        else "; no size produced a usable speed-up"
    )
    unproven = result.get("clear_unproven_attempts") or 0
    warn = (
        f" ({unproven} attempt(s) did not prove the slot was cleared first, so "
        "those pairs prove nothing)" if unproven else ""
    )
    if rate >= 0.5:
        return (
            f"Restore avoids re-prefill: overall hit-rate {rate:.0%} at "
            f"threshold {result.get('hit_threshold')}{tail}{warn}."
        )
    return (
        f"Restore does NOT reliably avoid re-prefill: overall hit-rate {rate:.0%} "
        f"at threshold {result.get('hit_threshold')}{tail}{warn}."
    )


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Restore cost and hit-rate (cold vs restored, paired)",
        "",
        verdict_line(result),
        "",
        "| tokens | attempts | hit-rate | hit | partial | miss | cold p50 s | restored p50 s | speed-up | clears proven |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, cell in (result.get("by_size") or {}).items():
        cls = cell["classes"]
        lines.append(
            f"| {key} | {cell['attempts']} | {_pct(cell['hit_rate'])} | "
            f"{cls.get(HIT, 0)} | {cls.get(PARTIAL, 0)} | {cls.get(MISS, 0)} | "
            f"{_fmt(cell['cold_first_byte_s_p50'])} | "
            f"{_fmt(cell['restored_first_byte_s_p50'])} | "
            f"{_fmt(cell['speedup_factor'], 2)} | "
            f"{cell['clear_proven']}/{cell['attempts']} |"
        )
    disagreements = [
        d
        for cell in (result.get("by_size") or {}).values()
        for d in cell["cross_check_disagreements"]
    ]
    lines.append("")
    if disagreements:
        lines.append(
            f"Cross-check disagreements ({len(disagreements)}): "
            + "; ".join(disagreements[:5])
        )
    else:
        lines.append("Cross-check: token-derived cached ratio agreed with usage details.")
    lines.append("")
    lines.append(
        "Hit is token-derived (`cached_tokens = prompt_total - prompt_n`), never "
        "latency-derived: a restore that returns OK and re-prefills the whole "
        "prompt is a miss."
    )
    return "\n".join(lines)


def _pct(value: Any) -> str:
    return "—" if value is None else f"{value:.0%}"


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def write_artifact(result: dict[str, Any], output_dir: Path | str, run_label: str) -> Path:
    directory = Path(output_dir) / str(run_label)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "restore.json").write_text(json.dumps(result, indent=2) + "\n")
    (directory / "restore-report.md").write_text(render_markdown(result))
    return directory
