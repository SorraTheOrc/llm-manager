"""Memory and page-cache pressure for N snapshots.

LP-0MVKU49K1002FJ2X (measurement 4 of the virtual-slot spike, parent
LP-0MVGD9ZKI004ETTE). Holding 8 session snapshots instead of 2 is a *capacity*
decision, so the spike needs the resource cost stated in the units that actually
bind: per-snapshot footprint, bytes per token, aggregate on-disk growth, the host
`MemAvailable` delta as the page cache fills, and read-back bandwidth — the term
that decides restore cost as snapshots grow.

Two fidelity rules from the spike's convention are enforced here rather than
left to the reader:

* **VRAM is reported as non-available, not as a number.** The ROCm reading on
  this host is known-degraded (~0.2 GB); printing it would be a false figure, so
  it is recorded with an explicit ``graded: false`` marker.
* **The run is bounded.** A measurement that fills the page cache and harms live
  inference is not a measurement, so a byte budget derived from
  ``MemAvailable`` is enforced and an early stop is *recorded as truncation*
  rather than silently showing a shorter table.

Everything here is pure; the driver in the harness supplies readings.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

#: Snapshots the virtual-slot prototype would hold (spike geometry).
TARGET_N = 8

#: Fraction of ``MemAvailable`` a measurement may claim. A quarter leaves live
#: inference its headroom while still being large enough to observe cache growth.
DEFAULT_BUDGET_FRACTION = 0.25

#: The ~0.2 GB ROCm reading on this host is known-degraded; it is reported and
#: never graded (spike fidelity convention).
VRAM_GRADED = False


def parse_meminfo(text: str) -> dict[str, int]:
    """Parse ``/proc/meminfo`` (or a captured copy) into KiB integers.

    Only ``kB``-suffixed lines are parsed; anything else is ignored rather than
    coerced, so a format change cannot silently produce a wrong number.
    """
    out: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.strip().split()
        if len(parts) == 2 and parts[1] == "kB":
            try:
                out[key.strip()] = int(parts[0])
            except ValueError:
                continue
    return out


def budget_bytes(mem_available_kib: int, max_write_mib: float | None = None,
                 fraction: float = DEFAULT_BUDGET_FRACTION) -> dict[str, Any]:
    """How many bytes of snapshots this run may write, and why.

    An explicit ``max_write_mib`` wins (the operator's guard); otherwise a
    fraction of ``MemAvailable`` is used so the measurement cannot starve live
    inference. ``reason`` records which rule applied.
    """
    if max_write_mib is not None:
        return {
            "bytes": int(max_write_mib * 1024 * 1024),
            "reason": "explicit --max-write-mib",
            "mem_available_kib": mem_available_kib,
        }
    bytes_ = int(max(0, mem_available_kib) * 1024 * fraction)
    return {
        "bytes": bytes_,
        "reason": f"{fraction:.0%} of MemAvailable",
        "mem_available_kib": mem_available_kib,
    }


def plan_saves(
    sizes_bytes: Sequence[int | None],
    budget: dict[str, Any],
) -> dict[str, Any]:
    """Which snapshots fit the budget; the rest are recorded as truncated.

    Truncation is a *result*: a table that silently stops at snapshot 5 while
    claiming N=8 would misreport the capacity requirement.
    """
    allowed: list[int] = []
    spent = 0
    for index, size in enumerate(sizes_bytes):
        if size is None:
            continue
        if spent + int(size) > budget["bytes"]:
            break
        allowed.append(index)
        spent += int(size)
    return {
        "allowed_indices": allowed,
        "planned_bytes": spent,
        "budget_bytes": budget["bytes"],
        "budget_reason": budget["reason"],
        "truncated": len(allowed) < len([s for s in sizes_bytes if s is not None]),
        "truncated_at": (len(allowed) if len(allowed) < len(sizes_bytes) else None),
    }


def read_bandwidth_mib_s(size_bytes: int, elapsed_s: float) -> float | None:
    """Sequential read-back rate — the term that dominates restore cost."""
    if elapsed_s is None or elapsed_s <= 0 or size_bytes is None:
        return None
    return round((size_bytes / (1024 * 1024)) / elapsed_s, 1)


def summarise(
    entries: Iterable[dict[str, Any]],
    *,
    before: dict[str, int],
    after: dict[str, int],
    budget: dict[str, Any],
    n_target: int = TARGET_N,
    vram_mib: float | None = None,
) -> dict[str, Any]:
    """Build the ``memory.json`` body from per-snapshot readings.

    Each entry carries ``size_bytes``, optional ``prompt_tokens`` and
    ``read_elapsed_s``. ``before``/``after`` are parsed ``/proc/meminfo``
    snapshots around the whole run.
    """
    entries = list(entries)
    sizes = [e["size_bytes"] for e in entries if e.get("size_bytes")]
    total = sum(sizes)
    bandwidths = [
        b
        for b in (
            read_bandwidth_mib_s(e.get("size_bytes"), e.get("read_elapsed_s"))
            for e in entries
        )
        if b is not None
    ]
    per_token = []
    for entry in entries:
        size, tokens = entry.get("size_bytes"), entry.get("prompt_tokens")
        if size and tokens:
            per_token.append(size / tokens)

    cached_before = before.get("Cached")
    cached_after = after.get("Cached")
    avail_before = before.get("MemAvailable")
    avail_after = after.get("MemAvailable")

    mean_size = (total / len(sizes)) if sizes else None
    return {
        "schema_version": SCHEMA_VERSION,
        "measurement": "memory_page_cache_pressure",
        "snapshots": len(entries),
        "n_target": n_target,
        "budget": budget,
        "on_disk": {
            "total_bytes": total,
            "total_mib": round(total / (1024 * 1024), 1) if total else None,
            "mean_bytes": round(mean_size, 0) if mean_size else None,
            "mean_mib": round(mean_size / (1024 * 1024), 1) if mean_size else None,
            "bytes_per_token_mean": (
                round(sum(per_token) / len(per_token), 2) if per_token else None
            ),
        },
        "page_cache": {
            "cached_kib_before": cached_before,
            "cached_kib_after": cached_after,
            "cached_delta_kib": (
                cached_after - cached_before
                if cached_before is not None and cached_after is not None
                else None
            ),
            "mem_available_kib_before": avail_before,
            "mem_available_kib_after": avail_after,
            "mem_available_delta_kib": (
                avail_after - avail_before
                if avail_before is not None and avail_after is not None
                else None
            ),
        },
        "read_back": {
            "samples": len(bandwidths),
            "mib_s_p50": _percentile(bandwidths, 50),
            "mib_s_min": min(bandwidths) if bandwidths else None,
        },
        "extrapolation": _extrapolate(mean_size, n_target),
        "vram": {
            "mib": vram_mib,
            "graded": VRAM_GRADED,
            "note": (
                "ROCm reading on this host is known-degraded (~0.2 GB); reported "
                "for completeness and explicitly NOT graded"
            ),
        },
    }


def _extrapolate(mean_size: float | None, n_target: int) -> dict[str, Any]:
    if not mean_size:
        return {"n_target": n_target, "total_gib": None, "per_n": {}}
    return {
        "n_target": n_target,
        "total_gib": round(mean_size * n_target / (1024 ** 3), 2),
        "per_n": {
            str(n): round(mean_size * n / (1024 ** 3), 2) for n in (2, 4, 8, 16)
        },
    }


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(0, min(len(ordered) - 1, round(pct / 100.0 * (len(ordered) - 1))))
    return ordered[rank]


def verdict_line(result: dict[str, Any]) -> str:
    """One sentence: can this host hold N snapshots, and what does it cost."""
    disk = result.get("on_disk") or {}
    extra = result.get("extrapolation") or {}
    cache = result.get("page_cache") or {}
    parts = []
    if disk.get("mean_mib") is not None:
        parts.append(
            f"one snapshot is {disk['mean_mib']} MiB ({disk.get('bytes_per_token_mean')} B/token)"
        )
    if extra.get("total_gib") is not None:
        parts.append(
            f"{extra['n_target']} of them total {extra['total_gib']} GiB on disk"
        )
    if cache.get("mem_available_delta_kib") is not None:
        parts.append(
            f"MemAvailable moved {cache['mem_available_delta_kib'] / 1024:+.0f} MiB"
        )
    if result.get("budget", {}).get("reason"):
        parts.append(f"measured under a {result['budget']['reason']} budget")
    if not parts:
        return "No snapshots measured: nothing to conclude about capacity."
    return "; ".join(parts) + "."


def render_markdown(result: dict[str, Any]) -> str:
    disk = result.get("on_disk") or {}
    cache = result.get("page_cache") or {}
    read = result.get("read_back") or {}
    extra = result.get("extrapolation") or {}
    vram = result.get("vram") or {}
    lines = [
        "# Memory and page-cache pressure for N snapshots",
        "",
        verdict_line(result),
        "",
        "| metric | value |",
        "|---|---|",
        f"| snapshots measured | {result.get('snapshots')} of {result.get('n_target')} |",
        f"| on-disk total | {disk.get('total_mib')} MiB |",
        f"| mean snapshot | {disk.get('mean_mib')} MiB |",
        f"| bytes per token | {disk.get('bytes_per_token_mean')} |",
        f"| page cache delta | {cache.get('cached_delta_kib')} KiB |",
        f"| MemAvailable delta | {cache.get('mem_available_delta_kib')} KiB |",
        f"| read-back p50 | {read.get('mib_s_p50')} MiB/s (n={read.get('samples')}) |",
        f"| extrapolated N=8 | {extra.get('total_gib')} GiB |",
    ]
    for n, gib in (extra.get("per_n") or {}).items():
        lines.append(f"| extrapolated N={n} | {gib} GiB |")
    lines.append(
        f"| VRAM | {vram.get('mib')} MiB — **graded: {vram.get('graded')}** |"
    )
    lines.append("")
    if result.get("budget", {}).get("truncated"):
        lines.append(
            f"**Truncated** at snapshot {result['budget'].get('truncated_at')} by the "
            f"write budget ({result['budget'].get('budget_reason')}) — the table is "
            "shorter than N by design, not by failure."
        )
    lines.append("")
    lines.append(
        "VRAM is reported as non-available rather than guessed: the ROCm reading "
        "on this host is known-degraded."
    )
    return "\n".join(lines)


def write_artifact(result: dict[str, Any], output_dir: Path | str, run_label: str) -> Path:
    directory = Path(output_dir) / str(run_label)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "memory.json").write_text(json.dumps(result, indent=2) + "\n")
    (directory / "memory-report.md").write_text(render_markdown(result))
    return directory
