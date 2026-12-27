#!/usr/bin/env python3
"""Render context-ladder measurement records to a Markdown table.

Work item LP-0MXGHV3DB0040X1Z. The harness
(``scripts/ctx_ladder_harness.py``) emits one JSON object per measured size;
this reporter turns those records into the table a reviewer reads, following the
capture → records → render pattern of
``scripts/slot_geometry_ab_report.py`` (record files first, rendering second, so
the table is reproducible from the committed artefacts alone).

Usage::

    python3 scripts/ctx_ladder_report.py \
        --records benchmark-results/ctx-ladder/

    # Machine-readable pass-through
    python3 scripts/ctx_ladder_report.py --records <file-or-dir> --json

Exit codes: 0 records found and rendered; 1 no records or malformed input.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

COLUMNS = (
    "ctx",
    "per-slot",
    "role",
    "GTT used/total",
    "RSS steady/HWM",
    "MemAvailable warm",
    "Headroom vs floor",
    "prompt-eval tok/s",
    "decode tok/s",
    "cached_ratio",
    "cache states",
    "allocation",
    "verdict",
)


class RecordError(ValueError):
    """A record file is missing, unreadable or not a ladder record."""


def _record_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            files.extend(sorted(p for p in path.glob("*.json") if p.is_file()))
        elif path.is_file():
            files.append(path)
        else:
            raise RecordError(f"no such record path: {path}")
    return files


def load_records(paths: Iterable[Path]) -> list[dict]:
    """Load one-or-more record files (or directories of them), ladder-ordered."""
    records: list[dict] = []
    for path in _record_files(paths):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise RecordError(f"cannot read {path}: {exc}") from exc
        except ValueError as exc:
            raise RecordError(f"{path} is not valid JSON: {exc}") from exc
        # A committed measurement record holds every size in one file as a
        # ``records`` array; the harness emits one dict per file. Accept both
        # so the aggregate record renders from the committed artefact alone.
        if isinstance(payload, dict) and "records" in payload and "ctx_size" not in payload:
            payload = payload["records"]
        if isinstance(payload, list):
            records.extend(
                item
                for item in payload
                if isinstance(item, dict) and "ctx_size" in item
            )
            continue
        if not isinstance(payload, dict) or "ctx_size" not in payload:
            continue  # a directory may hold unrelated JSON; skip it
        records.append(payload)
    records.sort(key=lambda r: (int(r.get("ctx_size") or 0), str(r.get("measured_at") or "")))
    return records


def _fmt(value: Any, digits: int | None = None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}" if digits is not None else f"{float(value):g}"
    return str(value)


def _headroom_margin(record: dict) -> float | None:
    verdict = record.get("verdict") or {}
    for criterion in verdict.get("criteria") or []:
        if criterion.get("name") == "headroom_floor":
            value, threshold = criterion.get("value_mib"), criterion.get("threshold_mib")
            if value is not None and threshold is not None:
                return float(value) - float(threshold)
    return None


def _verdict_cell(record: dict) -> str:
    verdict = record.get("verdict")
    if not isinstance(verdict, dict):
        return "n/a"
    if verdict.get("passed"):
        return "PASS"
    failing = verdict.get("failing") or []
    return "FAIL (" + ", ".join(str(name) for name in failing) + ")" if failing else "FAIL"


def _row(record: dict) -> list[str]:
    geometry = record.get("geometry") or {}
    memory = record.get("memory") or {}
    throughput = record.get("throughput") or {}
    cache = record.get("cache") or {}
    allocation = record.get("allocation") or {}

    prompt_eval = (throughput.get("prompt_eval_tok_s") or {}).get("median")
    decode = (throughput.get("decode_tok_s") or {}).get("median")
    allocation_cell = (
        "ok"
        if allocation.get("ok") and not allocation.get("failures")
        else f"FAIL ({allocation.get('failures') or 0})"
    )
    return [
        _fmt(record.get("ctx_size")),
        _fmt(geometry.get("per_slot_ctx")),
        str(record.get("role") or "n/a"),
        f"{_fmt(memory.get('gtt_used_mib'))}/{_fmt(memory.get('gtt_total_mib'))}",
        f"{_fmt(memory.get('rss_steady_mib'))}/{_fmt(memory.get('rss_high_water_mib'))}",
        _fmt(memory.get("mem_available_warm_mib"), 1),
        _fmt(_headroom_margin(record), 1),
        _fmt(prompt_eval, 1),
        _fmt(decode, 1),
        _fmt(cache.get("cached_ratio"), 3),
        _fmt(cache.get("cache_state_samples")),
        allocation_cell,
        _verdict_cell(record),
    ]


def render_markdown(records: Sequence[dict]) -> str:
    """Render records as a GitHub-flavoured Markdown table."""
    header = "| " + " | ".join(COLUMNS) + " |"
    separator = "|" + "|".join("---" for _ in COLUMNS) + "|"
    rows = ["| " + " | ".join(_row(record)) + " |" for record in records]
    return "\n".join([header, separator, *rows])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render ctx-ladder JSON records as a Markdown table."
    )
    parser.add_argument(
        "--records",
        nargs="+",
        type=Path,
        required=True,
        help="record JSON files and/or directories of them",
    )
    parser.add_argument("--json", action="store_true", help="emit the loaded records")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        records = load_records(args.records)
    except RecordError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not records:
        print(
            "no ladder records found in: "
            + ", ".join(str(path) for path in args.records),
            file=sys.stderr,
        )
        return 1

    if args.json:
        print(json.dumps({"records": records}, indent=2))
    else:
        print(render_markdown(records))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
