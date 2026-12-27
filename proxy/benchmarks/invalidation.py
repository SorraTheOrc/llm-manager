"""Restored-cache invalidation: shapes, log attribution and the drift guard.

LP-0MVKU2J0T0023RRW (measurement 3 of the virtual-slot spike, parent
LP-0MVGD9ZKI004ETTE). The spike's hypothesis: this build is Qwen hybrid
attention + recurrent/SWA, so llama.cpp invalidates its own context checkpoints
and a restored snapshot may be rejected or only partially usable.

Two things make this measurement different from the restore hit-rate one:

* **Shape.** A restore is not one thing. The follow-up may be an exact replay, a
  one-turn extension (the real session pattern), a drifted prompt head, or a
  forced cross-slot restore. Averaging them hides the effect the spike is looking
  for, so every figure is reported per ``(shape, size, slot relation)`` and
  same-slot / cross-slot are **never merged**.
* **Attribution.** llama-server lines carry no timestamps, so a marker can only
  be tied to an attempt by **byte offset**. Each attempt records the log span it
  covers; a marker that falls in no span is reported as unattributed rather than
  guessed into the nearest attempt.

The token-derived hit signal from :mod:`restore_hit` stays the primary evidence:
markers explain *why* a replay was a hit or miss, they do not overrule it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from benchmarks import restore_hit

SCHEMA_VERSION = 1

#: The five restore shapes. ``cold_control`` and ``prefix_drift`` exist to catch
#: over-crediting: neither should ever restore successfully.
SHAPES: tuple[str, ...] = (
    "exact_replay",
    "one_turn_extension",
    "prefix_drift",
    "cold_control",
    "cross_slot",
)

#: Shapes that exist to FAIL. They are reported and they drive the drift guard,
#: but they must never enter the cross-slot vs same-slot comparison: including
#: them drags the same-slot mean toward zero and can invert the conclusion
#: ("cross-slot is better than same-slot, 100 % vs 50 %" on a run where both
#: scored 100 % — LP-0MXKCXNRV001U271).
CONTROL_SHAPES: tuple[str, ...] = ("prefix_drift", "cold_control")

SAME_SLOT = "same_slot"
CROSS_SLOT = "cross_slot"
SKIPPED_NO_SECOND_SLOT = "skipped:no_second_slot"

#: llama.cpp markers that explain a replay. Matched as plain substrings: the
#: wording is stable across builds, the surrounding numbers are not.
MARKERS: tuple[tuple[str, str], ...] = (
    ("forcing full prompt re-processing", "full_reprocessing"),
    ("erased invalidated context checkpoint", "checkpoint_erased"),
    ("restored context checkpoint", "checkpoint_restored"),
    ("invalidated context checkpoint", "checkpoint_invalidated"),
)

_RE_N_PAST = re.compile(r"\bn_past\s*=\s*(\d+)")


def parse_markers(text: str) -> list[dict[str, Any]]:
    """Every invalidation marker in *text*, in order, with its offsets.

    ``n_past`` lines are recorded too: they are llama.cpp's own statement of how
    much of the prompt the slot already held, which corroborates the token-derived
    ratio.
    """
    out: list[dict[str, Any]] = []
    for match in _RE_N_PAST.finditer(text):
        out.append(
            {
                "kind": "n_past",
                "offset": match.start(),
                "n_past": int(match.group(1)),
            }
        )
    for needle, kind in MARKERS:
        start = 0
        while True:
            at = text.find(needle, start)
            if at < 0:
                break
            out.append({"kind": kind, "offset": at})
            start = at + len(needle)
    return sorted(out, key=lambda m: m["offset"])


def attribute(markers: Sequence[dict[str, Any]], spans: Sequence[dict[str, Any]]) -> dict:
    """Assign each marker to the attempt whose byte span contains it.

    *spans* are dicts with ``attempt`` (an index or id), ``start`` and ``end``
    byte offsets. Returns ``{"by_attempt": {...}, "unattributed": [...]}`` — the
    unattributed list is what AC4 counts, and a non-empty one means the spans do
    not cover the log, not that the markers are noise.
    """
    by_attempt: dict[Any, list[dict[str, Any]]] = {}
    unattributed: list[dict[str, Any]] = []
    for marker in markers:
        owner = None
        for span in spans:
            if span["start"] <= marker["offset"] < span["end"]:
                owner = span["attempt"]
                break
        if owner is None:
            unattributed.append(marker)
        else:
            by_attempt.setdefault(owner, []).append(marker)
    return {"by_attempt": by_attempt, "unattributed": unattributed}


def drift_guard(cells: dict[str, dict[str, Any]], max_ok_rate: float = 0.05) -> dict:
    """AC3: the prefix-drift shape must (almost) always fail to restore.

    A non-zero restore-OK rate for a **deliberately broken** head means the hit
    signal is crediting something it should not — the measurement is then
    untrustworthy in the direction that matters most (over-crediting).
    """
    rows = [c for key, c in cells.items() if key.split("|")[0] == "prefix_drift"]
    if not rows:
        return {
            "checked": False,
            "ok": True,
            "why": "prefix_drift shape not run — over-crediting guard not exercised",
        }
    hits = sum(r.get("classes", {}).get(restore_hit.HIT, 0) for r in rows)
    attempts = sum(r.get("attempts", 0) for r in rows)
    rate = (hits / attempts) if attempts else 0.0
    ok = rate <= max_ok_rate
    return {
        "checked": True,
        "ok": ok,
        "hit_rate": round(rate, 4),
        "max_ok_rate": max_ok_rate,
        "why": (
            "prefix drift credited a hit — the restore signal is over-crediting"
            if not ok
            else "prefix drift correctly earned no credit"
        ),
    }


def build_cells(attempts: Iterable[dict[str, Any]], hit_threshold: float = 0.9) -> dict:
    """Aggregate attempts into ``"<shape>|<tokens>|<slot relation>"`` cells.

    Keying on the shape *and* the slot relation is what keeps same-slot and
    cross-slot apart: the slot relation is the production variable the spike must
    separate from hybrid invalidation, and a merged row would answer neither.
    """
    cells: dict[str, dict[str, Any]] = {}
    for attempt in attempts:
        shape = attempt.get("shape", "unknown")
        relation = attempt.get("slot_relation", SAME_SLOT)
        key = f"{shape}|{attempt.get('target_tokens', 'unknown')}|{relation}"
        cell = cells.setdefault(
            key,
            {
                "shape": shape,
                "target_tokens": attempt.get("target_tokens"),
                "slot_relation": relation,
                "attempts": 0,
                "classes": {},
                "markers": {},
                "restore_ok": 0,
                "slot_ids": [],
            },
        )
        cell["attempts"] += 1
        replay = restore_hit.classify(attempt.get("restored") or {}, hit_threshold)
        cell["classes"][replay["class"]] = cell["classes"].get(replay["class"], 0) + 1
        if (attempt.get("restore") or {}).get("outcome") in (None, "ok"):
            cell["restore_ok"] += 1
        if attempt.get("slot_id") is not None:
            cell["slot_ids"].append(attempt["slot_id"])
        for marker in attempt.get("markers") or []:
            cell["markers"][marker["kind"]] = cell["markers"].get(marker["kind"], 0) + 1
        cell["cached_ratios"] = cell.get("cached_ratios", []) + [
            r for r in [replay["cached_ratio"]] if r is not None
        ]

    for cell in cells.values():
        n = cell.pop("attempts")
        ratios = cell.pop("cached_ratios", [])
        cell["attempts"] = n
        cell["restore_ok_rate"] = round(cell["restore_ok"] / n, 4) if n else None
        cell["hit_rate"] = (
            round(cell["classes"].get(restore_hit.HIT, 0) / n, 4) if n else None
        )
        cell["full_reprocessing_rate"] = (
            round(
                cell["markers"].get("full_reprocessing", 0) / n, 4
            )
            if n
            else None
        )
        cell["median_cached_ratio"] = restore_hit.percentile(ratios, 50)
        cell["tokens_reprocessed_median"] = _reprocessed_median(ratios)
        cell["slot_ids"] = sorted(set(cell["slot_ids"]))
    return dict(sorted(cells.items()))


def _reprocessed_median(ratios: Sequence[float]) -> float | None:
    """Median fraction of the prompt that had to be re-processed.

    Derived from the cached ratio rather than re-measuring: ``1 - cached_ratio``
    is exactly the share the model had to evaluate again.
    """
    if not ratios:
        return None
    return round(1.0 - restore_hit.percentile(ratios, 50), 4)


def summarise(
    attempts: Iterable[dict[str, Any]],
    *,
    hit_threshold: float = 0.9,
    unattributed_markers: int = 0,
    attempted_shapes: Sequence[str] | None = None,
) -> dict[str, Any]:
    attempts = list(attempts)
    cells = build_cells(attempts, hit_threshold)
    shapes = attempted_shapes or sorted({a.get("shape", "unknown") for a in attempts})
    skipped = [a for a in attempts if str(a.get("slot_relation", "")).startswith("skipped")]
    return {
        "schema_version": SCHEMA_VERSION,
        "measurement": "restored_cache_invalidation",
        "hit_threshold": hit_threshold,
        "attempts": len(attempts),
        "shapes_attempted": list(shapes),
        "shapes_skipped": sorted({a["shape"] for a in skipped}),
        "skipped_no_second_slot": sum(
            1 for a in attempts if a.get("slot_relation") == SKIPPED_NO_SECOND_SLOT
        ),
        "unattributed_markers": unattributed_markers,
        "cells": cells,
        "drift_guard": drift_guard(cells),
    }


def slot_relation_verdict(result: dict[str, Any]) -> str:
    """AC5: one sentence naming the cross-slot vs same-slot invalidation delta."""
    same = _mean_rate(result, SAME_SLOT)
    cross = _mean_rate(result, CROSS_SLOT)
    if same is None or cross is None:
        return (
            "Cannot state a cross-slot vs same-slot delta: one relation has no "
            "measured attempt outside the control shapes (see shapes_skipped)."
        )
    delta = cross - same
    # A LOWER cross-slot hit-rate is WORSE: fewer of the prompt's tokens were
    # reusable, so more had to be re-prefilled. The sign is easy to invert here,
    # which is why the renderer prints both rates beside the direction.
    direction = (
        "worse" if delta < -0.02 else ("better" if delta > 0.02 else "no different")
    )
    contributing = contributing_shapes(result, SAME_SLOT)
    if direction == "worse":
        implication = (
            "so the per-restore re-prefill cost is dominated by slot churn, not by "
            "the hybrid architecture"
        )
    elif cross >= 0.5 and same >= 0.5:
        implication = (
            "so restored prefixes are fully reusable either way and neither slot "
            "affinity nor the hybrid architecture limits reuse"
        )
    elif direction == "better":
        implication = (
            "so slot affinity is not what limits reuse; look at prompt shape or the "
            "admission path instead"
        )
    else:
        implication = (
            "so the per-restore re-prefill cost is attributable to the hybrid "
            "architecture rather than to slot affinity"
        )
    return (
        f"Cross-slot invalidation is {direction} than same-slot "
        f"(hit-rate {cross:.0%} vs {same:.0%}, delta {delta:+.0%}; "
        f"same-slot from {', '.join(contributing) or 'no shapes'}), {implication}."
    )


def _mean_rate(result: dict[str, Any], relation: str) -> float | None:
    """Mean hit-rate for *relation*, **excluding** the control shapes.

    The comparison is about restores that are supposed to work. A deliberately
    broken shape (prefix drift) or a no-snapshot baseline (cold control) scores
    zero by design, so including it compares an effect against its own absence
    and can reverse the answer.
    """
    rates = [
        c["hit_rate"]
        for c in (result.get("cells") or {}).values()
        if c.get("slot_relation") == relation
        and c.get("hit_rate") is not None
        and c.get("shape") not in CONTROL_SHAPES
    ]
    if not rates:
        return None
    return sum(rates) / len(rates)


def contributing_shapes(result: dict[str, Any], relation: str) -> list[str]:
    """The shapes that fed the verdict for *relation* (so the figure is auditable)."""
    return sorted(
        {
            c["shape"]
            for c in (result.get("cells") or {}).values()
            if c.get("slot_relation") == relation
            and c.get("hit_rate") is not None
            and c.get("shape") not in CONTROL_SHAPES
        }
    )


def render_markdown(result: dict[str, Any]) -> str:
    guard = result.get("drift_guard") or {}
    lines = [
        "# Restored-cache invalidation (hybrid-attention behaviour)",
        "",
        slot_relation_verdict(result),
        "",
        f"Over-crediting guard (prefix drift): "
        f"{'PASS' if guard.get('ok') else 'FAIL'} — {guard.get('why')}",
        f"Unattributed markers: {result.get('unattributed_markers', 0)}",
        "",
        "| shape | tokens | slot relation | attempts | hit-rate | partial | miss | restore-OK | full re-proc | median re-proc'd | slot ids |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _key, cell in (result.get("cells") or {}).items():
        classes = cell.get("classes", {})
        lines.append(
            f"| {cell['shape']} | {cell['target_tokens']} | {cell['slot_relation']} | "
            f"{cell['attempts']} | {_pct(cell['hit_rate'])} | "
            f"{classes.get(restore_hit.PARTIAL, 0)} | {classes.get(restore_hit.MISS, 0)} | "
            f"{_pct(cell['restore_ok_rate'])} | {_pct(cell['full_reprocessing_rate'])} | "
            f"{_fmt(cell['tokens_reprocessed_median'])} | "
            f"{','.join(str(s) for s in cell['slot_ids']) or '—'} |"
        )
    if result.get("shapes_skipped"):
        lines.append("")
        lines.append(
            "Skipped shapes (recorded, not dropped): "
            + ", ".join(result["shapes_skipped"])
        )
    lines.append("")
    lines.append(
        "Hit is token-derived; markers explain the why and never overrule it. "
        "Same-slot and cross-slot rows are never merged."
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
    (directory / "invalidation.json").write_text(json.dumps(result, indent=2) + "\n")
    (directory / "invalidation-report.md").write_text(render_markdown(result))
    return directory
