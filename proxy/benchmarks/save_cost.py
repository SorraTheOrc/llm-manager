"""Slot-save cost measurement: aggregation and the ``save.json`` artifact.

LP-0MVKU2ID0005FOJN (measurement 1 of the virtual-slot spike, parent
LP-0MVGD9ZKI004ETTE). The save/restore harness already issues a save and
records one row per attempt; what the spike needs is the **cost table**:
per-size p50/p90/max save seconds, on-disk size, bytes per token against the
profile's physical KV expectation, and a success rate with every failure
retained in its outcome class (``timeout`` in particular — the intermittent
ReadTimeouts are a result, not noise to retry away).

Everything here is pure: it consumes rows and returns the artifact, so the
arithmetic is testable without a GPU, a server or a 0.5 GiB snapshot.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

OUTCOME_OK = "ok"

#: Failure classes retained verbatim. A retry would erase exactly the signal
#: this measurement exists to capture, so the count is reported, never retried.
FAILURE_CLASSES = ("timeout", "http_error", "exception", "skipped")


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile; ``None`` for an empty sample."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(0, min(len(ordered) - 1, round(pct / 100.0 * (len(ordered) - 1))))
    return ordered[rank]


#: Only rows describing the save itself belong in the cost table. The driver
#: appends the completion that precedes each save so the pair is auditable, and a
#: completion's latency is a *prefill* (tens of seconds), not a save (sub-second).
#: Mixing them inflated p90/max by two orders of magnitude on the first real run.
SAVE_ACTION = "save"


def save_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The save attempts in *rows*, excluding completions and other actions."""
    return [r for r in rows if (r.get("action") or SAVE_ACTION) == SAVE_ACTION]


def save_cell(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one size's save attempts into its cost row."""
    rows = save_rows(rows)
    outcomes = Counter(str(row.get("outcome") or "unknown") for row in rows)
    ok_rows = [row for row in rows if row.get("outcome") == OUTCOME_OK]
    ok = len(ok_rows)
    seconds = [s for s in (_num(r.get("elapsed_s")) for r in ok_rows) if s is not None]
    sizes = [n for n in (_num(r.get("snapshot_bytes")) for r in ok_rows) if n is not None]
    tokens = [
        n
        for n in (
            _num(r.get("prompt_total") or r.get("target_tokens") or r.get("fixture_tokens"))
            for r in ok_rows
        )
        if n and n > 0
    ]

    bytes_per_token = None
    if sizes and tokens and len(sizes) == len(tokens):
        ratios = [size / tok for size, tok in zip(sizes, tokens)]
        bytes_per_token = round(sum(ratios) / len(ratios), 2)

    return {
        "attempts": len(rows),
        "ok": ok,
        "success_rate": round(ok / len(rows), 4) if rows else None,
        "outcomes": dict(outcomes),
        "failures": {
            cls: outcomes.get(cls, 0) for cls in FAILURE_CLASSES if outcomes.get(cls)
        },
        "save_s_p50": percentile(seconds, 50),
        "save_s_p90": percentile(seconds, 90),
        "save_s_max": max(seconds) if seconds else None,
        "snapshot_bytes_mean": (
            round(sum(sizes) / len(sizes)) if sizes else None
        ),
        "snapshot_mib_mean": (
            round(sum(sizes) / len(sizes) / (1024 * 1024), 1) if sizes else None
        ),
        "bytes_per_token": bytes_per_token,
    }


def summarise_saves(
    rows: Iterable[dict[str, Any]],
    *,
    kv_bytes_per_token: float | None = None,
) -> dict[str, Any]:
    """Build the ``save.json`` body from raw save rows.

    *kv_bytes_per_token* is the profile's physical expectation (from
    ``proxy/benchmarks/kv_memory_table.py``); when supplied, the measured
    bytes/token carries its ratio against it, so a snapshot that is
    unexpectedly large or small is visible rather than plausible.
    """
    rows = list(rows)
    by_size: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = str(row.get("target_tokens") or row.get("band") or "unknown")
        by_size.setdefault(key, []).append(row)

    cells: dict[str, dict[str, Any]] = {}
    for key, group in sorted(by_size.items(), key=lambda kv: _sort_key(kv[0])):
        cell = save_cell(group)
        if kv_bytes_per_token and cell["bytes_per_token"]:
            cell["bytes_per_token_vs_kv_table"] = round(
                cell["bytes_per_token"] / float(kv_bytes_per_token), 3
            )
        cells[key] = cell

    total = len(rows)
    total_ok = sum(1 for r in rows if r.get("outcome") == OUTCOME_OK)
    assert len(rows) == total  # explicit: no retries, no silent drops
    return {
        "schema_version": SCHEMA_VERSION,
        "measurement": "slot_save_cost",
        "attempts": total,
        "ok": total_ok,
        "success_rate": round(total_ok / total, 4) if total else None,
        "failures_total": total - total_ok,
        "by_size": cells,
        "kv_bytes_per_token_expected": kv_bytes_per_token,
    }


def _sort_key(key: str) -> tuple[int, float | str]:
    value = _num(key)
    return (0, value) if value is not None else (1, key)


def render_markdown(result: dict[str, Any]) -> str:
    """The markdown table the spike's results doc quotes."""
    lines = [
        "# Slot save cost",
        "",
        f"{result.get('attempts')} attempts, {result.get('ok')} ok "
        f"({result.get('success_rate')}), failures retained by class "
        f"({result.get('failures_total')}).",
        "",
        "| tokens | attempts | ok | save p50 s | p90 s | max s | MiB | B/token | vs KV table | failures |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, cell in result.get("by_size", {}).items():
        failures = ", ".join(f"{k}={v}" for k, v in cell.get("failures", {}).items()) or "—"
        lines.append(
            f"| {key} | {cell['attempts']} | {cell['ok']} | "
            f"{_fmt(cell['save_s_p50'])} | {_fmt(cell['save_s_p90'])} | "
            f"{_fmt(cell['save_s_max'])} | {_fmt(cell['snapshot_mib_mean'], 1)} | "
            f"{_fmt(cell['bytes_per_token'], 2)} | "
            f"{_fmt(cell.get('bytes_per_token_vs_kv_table'), 3)} | {failures} |"
        )
    lines.append("")
    lines.append(
        "Every failure is counted in its class and never retried: the "
        "intermittent save ReadTimeout is part of the measured cost."
    )
    return "\n".join(lines)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def write_artifact(
    result: dict[str, Any],
    output_dir: Path | str,
    run_label: str,
) -> Path:
    """Write ``<output_dir>/<run-label>/save.json`` + ``report.md``."""
    directory = Path(output_dir) / str(run_label)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "save.json").write_text(json.dumps(result, indent=2) + "\n")
    (directory / "save-report.md").write_text(render_markdown(result))
    return directory
