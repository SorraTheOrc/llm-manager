#!/usr/bin/env python3
"""Increment measurement harness for the Qwen4 context ladder.

Work item LP-0MXGHV3DB0040X1Z (child 2 of LP-0MXFC2R2Q001QFV1). The ladder and
its predicted residency come from F1
(``docs/dev/context-budget-model-LP-0MXGHV2KI005HGO5.md``); this harness is the
instrument that measures one rung at a time and records a verdict a reviewer
can read from the JSON alone.

What one run does
-----------------
1. **Refuse a contended host.** The quiet-window preflight is the project's
   existing gate (``scripts/slot_sweep_preflight.py``, ``evaluate_quiet``): every
   local slot free, no owner session, no in-flight slot, the host idle for
   ``--min-idle-seconds``. A contended host is never measured.
2. **Snapshot the pre-run state.** The committed preset's bytes, its
   ``ctx-size`` for ``[Qwen]`` and the running server's ``/props`` geometry.
3. **Per rung, apply ``LLAMA_CTX_SIZE=<size>`` through ``start-llama.sh``.** The
   committed preset is never edited; the override is applied as ``--ctx-size``
   on the launch. Router mode (no model argument) is the production launch, so
   llama-server applies every per-model key in ``models.ini`` plus the
   ``[global] ngl``; a one-token completion naming the model forces the load so
   the requested geometry is verified against ``/props`` *before* any
   measurement (per-slot ``n_ctx`` and slot count). A silently ignored override
   fails the run instead of producing a record for the wrong window.
4. **Warm the prompt cache** with a full-length prompt, then send the same
   prompt again and sample ``MemAvailable`` while it is in flight. That sample
   is the headroom the verdict uses: it is the figure taken *after* the cache
   is warm, exactly what the acceptance criterion names.
5. **Record one JSON object per size** — measurement timestamp, harness git
   revision, exact command line, GTT total/used, per-buffer figures from the
   loader log, RSS steady and high-water, warm ``MemAvailable``, prompt-eval and
   decode throughput, ``n_ctx`` per slot, and ``cached_ratio`` plus
   cache-state counts parsed from the llama-server log.
6. **Restore the pre-run preset and ctx-size on success, on failure and on
   interrupt** (``RestoreGuard``): stop the ladder server, rewrite the preset
   bytes if they changed, remove temporary preset copies and relaunch the
   pre-run stack at its pre-run window.

The pass/fail rule (declared here so it cannot move after a measurement)
------------------------------------------------------------------------
A rung **passes** only when all three criteria hold:

* ``headroom_floor`` — warm ``MemAvailable`` >= the floor in F1's register
  (15,292.3 MiB, 12 % of ``MemTotal``). Because the sample is taken with the
  cache already warm, the measured figure is already net of ``cache-ram``; the
  floor is compared directly.
* ``allocation`` — the loader log shows no allocation failure.
* ``cached_ratio`` — the rung's ratio is not more than ``CACHED_RATIO_TOLERANCE``
  (0.05 absolute, five percentage points) below the 262,144 baseline. The
  tolerance is declared here, not fitted after the fact: the per-rung sample is
  a handful of full-length prompts, so a sub-five-point difference is noise,
  while the parent item's cache-thrash risk is a coarse fall (0.98+ to ~0.90)
  that the band still catches. The measurement child may lower it, but the
  default is fixed in the committed harness.

There is no averaging: any failing criterion fails the rung, and the failing
criterion's name is in the JSON (``verdict.failing``).

Usage::

    # One command per increment; the 262144 baseline is measured first when
    # it is not among --size and no --baseline-record is supplied.
    python3 scripts/ctx_ladder_harness.py --size 524288

    # Whole ladder in one run
    python3 scripts/ctx_ladder_harness.py --all

    # Reuse an existing baseline record
    python3 scripts/ctx_ladder_harness.py --size 622592 \
        --baseline-record benchmark-results/ctx-ladder/262144-...json

    # Show the plan without touching the host
    python3 scripts/ctx_ladder_harness.py --dry-run

Exit codes: 0 measured (the verdicts are in the records), 2 usage error,
3 host not quiet (refused), 1 any other harness/host failure.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import context_budget_model  # noqa: E402
import prompt_cache_analysis as pc  # noqa: E402
from prompt_cache_analysis import collect as collect_cache_metrics  # noqa: E402
from prompt_cache_analysis import summarise as summarise_cache_metrics  # noqa: E402
from slot_geometry_arm import GeometryProbeError, probe_llama_geometry  # noqa: E402
from slot_sweep_preflight import evaluate_quiet, fetch_status  # noqa: E402

SCHEMA_VERSION = 1
WORK_ITEM = "LP-0MXGHV3DB0040X1Z"

#: The reference rung every cache comparison is made against.
BASELINE_CTX = 262_144
#: The fixed geometry (parent constraint: 2 slots, q8_0 KV; not a variable).
SLOTS = 2
#: Absolute ``cached_ratio`` tolerance vs the 262144 baseline (see module doc).
CACHED_RATIO_TOLERANCE = 0.05
#: Output headroom below the per-slot clamp; mirrors
#: ``proxy.provider._LOCAL_ROUTING_OUTPUT_HEADROOM`` (and slot_geometry_arm).
PROMPT_HEADROOM = 4096

DEFAULT_PORT = 8080
DEFAULT_MODEL = "Qwen"
DEFAULT_PROXY_URL = "http://127.0.0.1:8000"
DEFAULT_MIN_IDLE_SECONDS = 120.0
DEFAULT_MODELS_INI = REPO_ROOT / "models.ini"
DEFAULT_START_SCRIPT = REPO_ROOT / "start-llama.sh"
DEFAULT_START_PROXY = REPO_ROOT / "proxy" / "scripts" / "start-proxy.sh"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmark-results" / "ctx-ladder"
DEFAULT_LARGE_TOKENS = 10_000
#: Output tokens requested per measurement prompt. One token would leave the
#: decode rate unmeasurable (llama-server logs no ``eval time`` line for a
#: single token); 64 gives a real decode sample at negligible cost.
DECODE_SAMPLE_TOKENS = 64
#: ``start-llama.sh`` load mode used for every rung (see LadderServer).
SERVER_MODE = "router"

#: Readiness budget for ``/props`` after a rung's server launch. With a warm
#: page cache the 58 GiB preset maps in seconds, but a post-reboot cold load is
#: documented at ~7-8 min (LP-0MXFC28I70071WZQ), so the budget allows 30 min
#: (900 x 2 s). A server that is genuinely dead still fails loudly, just later.
DEFAULT_READY_ATTEMPTS = 900
DEFAULT_READY_DELAY_S = 2.0
DEFAULT_PROMPT_TIMEOUT_S = 1800.0
#: A cold load of the 58 GiB preset can take minutes; the warm-up request blocks.
DEFAULT_LOAD_TIMEOUT_S = 1800.0
DEFAULT_RESTORE_TIMEOUT_S = 600.0


class HarnessError(RuntimeError):
    """A host interaction could not be completed."""


class GeometryMismatchError(HarnessError):
    """The server's ``/props`` geometry does not match the requested window."""


class ContentionRefusedError(HarnessError):
    """The host is not quiet; measuring would record a contended run."""


class LadderInputError(HarnessError):
    """The ladder/register input is missing or unusable."""


# ---------------------------------------------------------------------------
# ladder inputs (F1's register, read-only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rung:
    ctx_size: int
    role: str


@lru_cache(maxsize=1)
def _budget_inputs() -> dict:
    try:
        return context_budget_model.load_inputs(REPO_ROOT)
    except Exception as exc:
        raise LadderInputError(
            f"cannot read the F1 context-budget register: {exc}"
        ) from exc


def headroom_floor_mib() -> float:
    """The declared headroom floor (12 % of MemTotal), from F1's register."""
    return float(_budget_inputs()["headroom_floor_mib"]["value"])


def ladder_rungs() -> list[Rung]:
    """The named ladder from F1, in measurement order."""
    return [Rung(ctx_size=int(ctx), role=str(role)) for role, ctx in context_budget_model.LADDER]


def _roles_for(sizes: Sequence[int]) -> dict[int, str]:
    roles = {rung.ctx_size: rung.role for rung in ladder_rungs()}
    return {
        int(ctx): roles.get(int(ctx), "baseline" if int(ctx) == BASELINE_CTX else "increment")
        for ctx in sizes
    }


# ---------------------------------------------------------------------------
# geometry verification (/props before measuring)
# ---------------------------------------------------------------------------


def verify_geometry(probe: dict, requested_ctx: int, slots: int = SLOTS) -> dict:
    """Verify the requested ``ctx-size`` actually took effect.

    llama-server derives per-slot context as ``ctx_size // parallel``; the
    ground truth is ``/props`` (``total_slots`` +
    ``default_generation_settings.n_ctx``), read through
    :func:`slot_geometry_arm.probe_llama_geometry`. Any disagreement raises
    :class:`GeometryMismatchError` with every reason, so a silently ignored
    ``LLAMA_CTX_SIZE`` can never produce a record labelled with the wrong
    window.
    """
    if not isinstance(probe, dict):
        raise GeometryMismatchError(f"/props returned {type(probe).__name__}, not an object")

    reasons: list[str] = []
    actual_slots = int(probe.get("slots") or 0)
    expected_per_slot = int(requested_ctx) // int(slots)
    per_slot = probe.get("per_slot_ctx")
    per_slot_list = list(probe.get("per_slot_ctx_list") or [])

    if actual_slots != int(slots):
        reasons.append(f"slot count {actual_slots} != expected {slots}")
    if len(set(per_slot_list)) > 1:
        reasons.append(f"per-slot n_ctx differs between slots: {per_slot_list}")
    if per_slot is None:
        reasons.append("per-slot n_ctx missing from /props")
    elif int(per_slot) != expected_per_slot:
        reasons.append(
            f"per-slot n_ctx {int(per_slot)} != expected {expected_per_slot} "
            f"(requested ctx-size {int(requested_ctx)} with {slots} slots)"
        )

    if reasons:
        raise GeometryMismatchError("; ".join(reasons))

    return {
        "requested_ctx": int(requested_ctx),
        "slots": actual_slots,
        "per_slot_ctx": int(per_slot),
        "per_slot_ctx_list": per_slot_list or [int(per_slot)] * actual_slots,
        "source": str(probe.get("source") or "props"),
        "verified": True,
    }


# ---------------------------------------------------------------------------
# quiet-window preflight (reuses slot_sweep_preflight.evaluate_quiet)
# ---------------------------------------------------------------------------


def preflight_verdict(
    status: dict | None,
    *,
    error: str | None = None,
    min_idle_seconds: float = DEFAULT_MIN_IDLE_SECONDS,
) -> dict:
    """Evaluate the quiet-window predicate over ``/llama/local/status``.

    A missing status is fail-closed: without the payload the harness cannot
    prove the host is quiet, so it refuses rather than measuring a contended
    run.
    """
    if status is None:
        detail = error or "no status payload"
        return {
            "quiet": False,
            "reasons": [f"status_unavailable: {detail}"],
            "checks": {"status_unavailable": {"ok": False, "detail": detail}},
            "inputs": {},
            "min_idle_seconds": float(min_idle_seconds),
        }
    return evaluate_quiet(status, min_idle_seconds)


def ensure_quiet(
    status: dict | None,
    *,
    error: str | None = None,
    min_idle_seconds: float = DEFAULT_MIN_IDLE_SECONDS,
) -> dict:
    """Raise :class:`ContentionRefusedError` naming every non-quiet clause."""
    verdict = preflight_verdict(status, error=error, min_idle_seconds=min_idle_seconds)
    if not verdict["quiet"]:
        raise ContentionRefusedError(
            "host is not quiet — refusing to measure a contended run: "
            + "; ".join(verdict["reasons"])
        )
    return verdict


# ---------------------------------------------------------------------------
# pass/fail rule
# ---------------------------------------------------------------------------


def _round(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def evaluate_verdict(
    record: dict,
    *,
    floor_mib: float,
    baseline: dict | None = None,
    cached_ratio_tolerance: float = CACHED_RATIO_TOLERANCE,
) -> dict:
    """Apply the declared pass/fail rule to one measured record.

    All three criteria must hold; a failure is never averaged away. The
    baseline rung is its own reference (it cannot regress against itself); a
    non-baseline rung without a baseline ratio cannot prove the cache rule and
    therefore fails rather than passing by default.
    """
    memory = record.get("memory") or {}
    cache = record.get("cache") or {}
    allocation = record.get("allocation") or {}

    warm_mem_available = memory.get("mem_available_warm_mib")
    floor = float(floor_mib)
    headroom_met = warm_mem_available is not None and float(warm_mem_available) >= floor
    headroom_detail = (
        f"{float(warm_mem_available):.1f} MiB warm MemAvailable vs floor {floor:.1f} MiB"
        if warm_mem_available is not None
        else "warm MemAvailable was not measured"
    )

    failures = int(allocation.get("failures") or 0)
    allocation_met = bool(allocation.get("ok", failures == 0)) and failures == 0
    allocation_detail = (
        "no allocation failure"
        if allocation_met
        else f"{failures} allocation failure(s) in the loader log"
    )

    ratio = cache.get("cached_ratio")
    base_ratio = ((baseline or {}).get("cache") or {}).get("cached_ratio")
    if base_ratio is None and (
        record.get("ctx_size") == BASELINE_CTX or record.get("role") == "baseline"
    ):
        base_ratio = ratio
    if ratio is None or base_ratio is None:
        regression = None
        cache_met = False
        cache_detail = (
            "cached_ratio was not measured"
            if ratio is None
            else "no 262144 baseline cached_ratio is available"
        )
    else:
        regression = float(base_ratio) - float(ratio)
        cache_met = regression <= float(cached_ratio_tolerance) + 1e-9
        cache_detail = (
            f"{float(base_ratio):.4f} -> {float(ratio):.4f} "
            f"regressed {regression:+.4f} (tolerance {float(cached_ratio_tolerance):.4f})"
        )

    criteria = [
        {
            "name": "headroom_floor",
            "met": bool(headroom_met),
            "value_mib": warm_mem_available,
            "threshold_mib": floor,
            "detail": headroom_detail,
        },
        {
            "name": "allocation",
            "met": bool(allocation_met),
            "failures": failures,
            "detail": allocation_detail,
        },
        {
            "name": "cached_ratio",
            "met": bool(cache_met),
            "value": _round(ratio),
            "baseline": _round(base_ratio),
            "tolerance": float(cached_ratio_tolerance),
            "regression": _round(regression),
            "detail": cache_detail,
        },
    ]
    failing = [c["name"] for c in criteria if not c["met"]]
    return {"passed": not failing, "failing": failing, "criteria": criteria}


# ---------------------------------------------------------------------------
# llama-server log parsing
# ---------------------------------------------------------------------------

_BUFFER_RE = re.compile(
    r"(?P<device>ROCm0|ROCm_Host|CPU_Mapped|CPU|Vulkan0)\s+"
    r"(?P<buffer>[A-Za-z_][A-Za-z_ ]*?)\s+buffer size =\s*(?P<mib>[0-9.]+) MiB"
)
_CACHE_STATE_RE = re.compile(r"cache state: (?P<prompts>\d+) prompts")
_ALLOC_FAIL_RE = re.compile(
    r"(?i)(failed to allocate|unable to allocate|out of memory|"
    r"ggml_backend_\w+_buffer_type_alloc_buffer.*failed)"
)


def _read_log_lines(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", errors="replace") as fh:  # type: ignore[operator]
            return fh.readlines()
    except OSError:
        return []


def _empty_stats() -> dict:
    return {"samples": 0, "median": 0.0, "p10": 0.0, "p90": 0.0}


def _warm_cached_ratio(lines: Sequence[str], large_tokens: int) -> float | None:
    """Cached ratio of the **last full-length task** in the log.

    The run sends one cold full-length prompt (which fills the cache) and then
    the same prompt again. The second task is the warm one the verdict must
    judge, so its own ``(total - prefilled) / total`` is used rather than the
    cold+warm aggregate (which would dilute a real warm regression). The
    prompt/task regexes are the parser's own (``prompt_cache_analysis``), so the
    two definitions cannot drift.
    """
    tasks: dict[tuple[str, str], dict] = {}
    order = 0
    for line in lines:
        new_prompt = pc._NEW_PROMPT_RE.search(line)
        if new_prompt:
            order += 1
            tasks[(new_prompt.group("slot"), new_prompt.group("task"))] = {
                "total": int(new_prompt.group("tokens")),
                "prefilled": 0,
                "order": order,
            }
            continue
        progress = pc._PROGRESS_RE.search(line) or pc._DONE_RE.search(line)
        if progress:
            key = (progress.group("slot"), progress.group("task"))
            task = tasks.setdefault(
                key,
                {"total": int(progress.group("n_tokens")), "prefilled": 0, "order": order},
            )
            task["prefilled"] += int(progress.group("batch"))

    candidates = [task for task in tasks.values() if task["total"] >= large_tokens]
    if not candidates:
        return None
    warm = max(candidates, key=lambda task: task["order"])
    if warm["total"] <= 0:
        return None
    return round(max(0.0, (warm["total"] - warm["prefilled"]) / warm["total"]), 4)


_TASK_IN_LINE_RE = re.compile(r"\btask (?P<task>\d+) \|")


def _eval_lines(lines: Sequence[str]) -> list[dict]:
    """Every ``prompt eval time`` / ``eval time`` line, in log order.

    This build (b13115) prints per-task timing but not the
    ``new prompt, n_ctx_slot`` / ``prompt processing progress`` vocabulary the
    shared parser keys on, so task attribution here is by line order: the cold
    full-length prompt is the last large prefill, and the next prompt-eval line
    is the warm re-send of the same prompt.
    """
    out: list[dict] = []
    for line in lines:
        match = pc._EVAL_RE.search(line)
        if not match:
            continue
        task = _TASK_IN_LINE_RE.search(line)
        out.append(
            {
                "task": task.group("task") if task else None,
                "kind": match.group("kind"),
                "ms": float(match.group("ms")),
                "tokens": int(match.group("tokens")),
                "tok_s": float(match.group("tok_s")),
            }
        )
    return out


def _stats(values: Sequence[float]) -> dict:
    if not values:
        return _empty_stats()
    ordered = sorted(values)
    def _pct(p: float) -> float:
        idx = min(len(ordered) - 1, max(0, int(round(p * (len(ordered) - 1)))))
        return round(ordered[idx], 2)
    return {
        "samples": len(ordered),
        "median": round(statistics.median(ordered), 2),
        "p10": _pct(0.10),
        "p90": _pct(0.90),
    }


def _fallback_timings(lines: Sequence[str], large_tokens: int) -> dict:
    """Timings and cached ratio derived from eval lines alone.

    ``cached_ratio`` is ``1 - warm_evaluated / cold_evaluated`` for the same
    full-length prompt: the cold send prefills the whole prompt, the warm send
    prefills only the uncached remainder.
    """
    evals = _eval_lines(lines)
    prompt_evals = [e for e in evals if e["kind"] == "prompt eval time"]
    result: dict = {
        "prompt_eval_tok_s": _empty_stats(),
        "decode_tok_s": _empty_stats(),
        "cached_ratio": None,
        "first_byte_ms": {"cold": None, "warm": None},
    }

    cold_index = None
    for index, entry in enumerate(prompt_evals):
        if entry["tokens"] >= large_tokens:
            cold_index = index
    if cold_index is not None:
        cold = prompt_evals[cold_index]
        result["prompt_eval_tok_s"] = _stats([entry["tok_s"] for entry in
                                              prompt_evals[cold_index:]
                                              if entry["tokens"] >= large_tokens])
        result["first_byte_ms"]["cold"] = round(cold["ms"], 1)
        warm = prompt_evals[cold_index + 1] if cold_index + 1 < len(prompt_evals) else None
        if warm is not None and cold["tokens"] > 0:
            result["first_byte_ms"]["warm"] = round(warm["ms"], 1)
            if warm["tokens"] < cold["tokens"]:
                result["cached_ratio"] = round(
                    max(0.0, 1.0 - warm["tokens"] / cold["tokens"]), 4
                )

    decode = [e for e in evals if e["kind"] == "eval time" and e["tokens"] > 0 and e["ms"] > 0]
    result["decode_tok_s"] = _stats([e["tok_s"] for e in decode])
    return result


def parse_llama_log(log_path: Path, *, large_tokens: int = DEFAULT_LARGE_TOKENS) -> dict:
    """Parse one llama-server log for the cache/throughput/buffer figures.

    The cache summary is the project's existing parser
    (``scripts/prompt_cache_analysis.py``). ``cached_ratio`` is the **warm**
    full-length task's ratio (see :func:`_warm_cached_ratio`);
    ``aggregate_cached_ratio`` carries the parser's cold+warm ``reuse_pct`` for
    transparency. Cache-state counts use the same log lines as the daily report.
    """
    log_path = Path(log_path)
    empty = {
        "cached_ratio": 0.0,
        "aggregate_cached_ratio": 0.0,
        "cache_state_samples": 0,
        "cache_state_prompt_counts": {},
        "cache_prompts_max": 0,
        "cache_peak_mib": 0.0,
        "evictions": 0,
        "prompt_eval_tok_s": _empty_stats(),
        "decode_tok_s": _empty_stats(),
        "first_byte_ms": {"cold": None, "warm": None},
        "cached_ratio_source": "unavailable",
        "buffers": [],
        "allocation_ok": True,
        "allocation_failures": 0,
    }
    if not log_path.exists():
        return empty

    metrics = collect_cache_metrics(
        log_path.parent, patterns=[log_path.name], large_tokens=large_tokens
    )
    summary = summarise_cache_metrics(metrics, large_tokens)
    lines = _read_log_lines(log_path)
    aggregate_ratio = round(float(summary["reuse_pct"]) / 100.0, 4)
    warm_ratio = _warm_cached_ratio(lines, large_tokens)
    fallback = _fallback_timings(lines, large_tokens)
    ratio_source = "task-progress"
    if warm_ratio is None and fallback["cached_ratio"] is not None:
        warm_ratio = fallback["cached_ratio"]
        ratio_source = "eval-line-prefill"
    # The eval-line fallback is authoritative for throughput: it is restricted
    # to the full-length prefill and the generated tokens, whereas the shared
    # parser can only attribute timing to tasks it recognises (this build's
    # vocabulary leaves it with a stray warm-up line).
    prompt_eval_tok_s = (
        fallback["prompt_eval_tok_s"]
        if fallback["prompt_eval_tok_s"].get("samples")
        else summary["prompt_eval_tok_s"]
    )
    decode_tok_s = (
        fallback["decode_tok_s"]
        if fallback["decode_tok_s"].get("samples")
        else summary["decode_tok_s"]
    )

    prompt_counts: Counter[str] = Counter()
    buffers: list[dict] = []
    allocation_failures = 0
    for line in lines:
        state = _CACHE_STATE_RE.search(line)
        if state:
            prompt_counts[state.group("prompts")] += 1
        buffer = _BUFFER_RE.search(line)
        if buffer:
            buffers.append(
                {
                    "device": buffer.group("device"),
                    "buffer": buffer.group("buffer").strip(),
                    "mib": float(buffer.group("mib")),
                }
            )
        if _ALLOC_FAIL_RE.search(line):
            allocation_failures += 1

    return {
        "cached_ratio": warm_ratio if warm_ratio is not None else aggregate_ratio,
        "aggregate_cached_ratio": aggregate_ratio,
        "cache_state_samples": int(summary["cache_states"]),
        "cache_state_prompt_counts": dict(sorted(prompt_counts.items())),
        "cache_prompts_max": int(summary["cache_prompts_max"]),
        "cache_peak_mib": float(summary["cache_peak_mib"]),
        "evictions": int(summary["evictions"]),
        "prompt_eval_tok_s": prompt_eval_tok_s,
        "decode_tok_s": decode_tok_s,
        "first_byte_ms": fallback["first_byte_ms"],
        "cached_ratio_source": ratio_source,
        "buffers": buffers,
        "allocation_ok": allocation_failures == 0,
        "allocation_failures": allocation_failures,
    }


# ---------------------------------------------------------------------------
# record contract
# ---------------------------------------------------------------------------


def build_record(
    *,
    ctx_size: int,
    role: str,
    slots: int,
    geometry: dict,
    host: dict,
    log_data: dict,
    measured_at: str,
    harness_revision: str,
    command_line: str,
) -> dict:
    """Compose the single JSON object emitted for one measured size."""
    return {
        "schema_version": SCHEMA_VERSION,
        "work_item": WORK_ITEM,
        "kind": "measured",
        "ctx_size": int(ctx_size),
        "role": role,
        "slots": int(slots),
        "server_mode": SERVER_MODE,
        "geometry": geometry,
        "measured_at": measured_at,
        "harness_git_revision": harness_revision,
        "command_line": command_line,
        "memory": {
            "mem_total_mib": host.get("mem_total_mib"),
            "mem_available_warm_mib": host.get("mem_available_mib"),
            "rss_steady_mib": host.get("rss_steady_mib"),
            "rss_high_water_mib": host.get("rss_high_water_mib"),
            "gtt_total_mib": host.get("gtt_total_mib"),
            "gtt_used_mib": host.get("gtt_used_mib"),
            "buffers": list(log_data.get("buffers") or []),
        },
        "throughput": {
            "prompt_eval_tok_s": log_data.get("prompt_eval_tok_s") or _empty_stats(),
            "decode_tok_s": log_data.get("decode_tok_s") or _empty_stats(),
            "first_byte_ms": log_data.get("first_byte_ms")
            or {"cold": None, "warm": None},
        },
        "cache": {
            "cached_ratio": log_data.get("cached_ratio"),
            "cached_ratio_source": log_data.get("cached_ratio_source"),
            "cache_state_samples": log_data.get("cache_state_samples"),
            "cache_state_prompt_counts": log_data.get("cache_state_prompt_counts") or {},
            "cache_prompts_max": log_data.get("cache_prompts_max"),
            "cache_peak_mib": log_data.get("cache_peak_mib"),
            "evictions": log_data.get("evictions"),
        },
        "allocation": {
            "ok": bool(log_data.get("allocation_ok", True)),
            "failures": int(log_data.get("allocation_failures") or 0),
        },
        # Attached by run_ladder once a baseline is available; a bare record
        # (e.g. just written) is not yet evaluated.
        "verdict": None,
    }


def write_record(record: dict, out_dir: Path) -> Path:
    """Write one record as a single JSON object; returns the path written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = str(record.get("measured_at") or "unknown")
    safe_stamp = re.sub(r"[^0-9A-Za-z]+", "", stamp)
    path = out_dir / f"{int(record['ctx_size'])}-{safe_stamp}.json"
    path.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def write_records(records: Iterable[dict], out_dir: Path) -> list[Path]:
    return [write_record(record, out_dir) for record in records]


# ---------------------------------------------------------------------------
# restore guard
# ---------------------------------------------------------------------------


class RestoreGuard:
    """Restore the pre-run preset and ctx-size on every exit path.

    The guard is deliberately dumb about *how* the server is restored: it calls
    the injected ``stop_server`` and ``restore_server(prerun_ctx_size)``
    callables, so the success / failure / interrupt paths are unit-testable
    without touching the host. Restoration is idempotent and collects errors
    instead of raising, so a failed restart cannot stop the preset bytes from
    being restored (and the failure is recorded, not swallowed).
    """

    def __init__(
        self,
        *,
        preset_path: Path,
        preset_bytes: bytes,
        prereun_ctx_size: int | None,
        stop_server: Callable[[], None],
        restore_server: Callable[[int | None], None],
        temp_paths: Iterable[Path] = (),
    ) -> None:
        self.preset_path = Path(preset_path)
        self.preset_bytes = bytes(preset_bytes)
        self.prereun_ctx_size = prereun_ctx_size
        self._stop_server = stop_server
        self._restore_server = restore_server
        self._temp_paths = [Path(p) for p in temp_paths]
        self.result: dict | None = None

    def track_temp_paths(self, paths: Iterable[Path]) -> None:
        """Add preset copies created by this run for removal on restore."""
        self._temp_paths.extend(Path(p) for p in paths)

    def __enter__(self) -> RestoreGuard:
        return self

    def __exit__(self, exc_type, exc, _tb) -> bool:
        self.restore("failure" if exc_type else "success")
        return False  # never suppress the exception

    def restore(self, reason: str = "explicit") -> dict:
        if self.result is not None:
            return {**self.result, "already_restored": True}

        actions: list[str] = []
        errors: list[str] = []

        try:
            self._stop_server()
            actions.append("stop_server")
        except Exception as exc:
            errors.append(f"stop_server: {exc}")

        try:
            if self.preset_path.read_bytes() != self.preset_bytes:
                self.preset_path.write_bytes(self.preset_bytes)
                actions.append("preset_restored")
        except OSError as exc:
            errors.append(f"preset: {exc}")

        for path in self._temp_paths:
            try:
                if path.exists():
                    path.unlink()
                    actions.append(f"removed:{path.name}")
            except OSError as exc:
                errors.append(f"remove {path}: {exc}")

        try:
            self._restore_server(self.prereun_ctx_size)
            actions.append("server_restored")
        except Exception as exc:
            errors.append(f"restore_server: {exc}")

        self.result = {
            "restored": not errors,
            "reason": reason,
            "prereun_ctx_size": self.prereun_ctx_size,
            "actions": actions,
            "errors": errors,
            "already_restored": False,
        }
        return self.result


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


@dataclass
class HarnessPorts:
    """All host interactions, injected so the run is testable with fakes."""

    start_server: Callable[[int], None]
    stop_server: Callable[[], None]
    probe: Callable[[], dict | None]
    send_prompt: Callable[[int, Callable[[], None] | None], None]
    sample_host: Callable[[], dict]
    read_log: Callable[[], Path]
    now: Callable[[], str]
    revision: Callable[[], str]
    command_line: Callable[[], str]


def _wait_for_probe(
    ports: HarnessPorts,
    attempts: int,
    delay_s: float,
    sleep: Callable[[float], None],
) -> dict:
    last: Any = None
    for _ in range(max(1, int(attempts))):
        try:
            last = ports.probe()
        except Exception as exc:
            last = exc
        if (
            isinstance(last, dict)
            and last.get("slots")
            and last.get("per_slot_ctx")
        ):
            return last
        sleep(delay_s)
    raise HarnessError(
        f"llama-server did not report a usable geometry after {attempts} probes "
        f"(last: {last!r})"
    )


def _max_present(*values: Any) -> Any:
    present = [v for v in values if v is not None]
    return max(present) if present else None


def run_ladder(
    ctx_sizes: Sequence[int],
    ports: HarnessPorts,
    *,
    floor_mib: float,
    slots: int = SLOTS,
    prompt_headroom: int = PROMPT_HEADROOM,
    cached_ratio_tolerance: float = CACHED_RATIO_TOLERANCE,
    baseline_ctx: int = BASELINE_CTX,
    baseline_record: dict | None = None,
    roles: dict[int, str] | None = None,
    max_ready_attempts: int = DEFAULT_READY_ATTEMPTS,
    ready_delay_s: float = DEFAULT_READY_DELAY_S,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Measure every requested rung, in order, returning one record each.

    The caller owns the restore guard (``with RestoreGuard(...):``): a raising
    rung propagates after its server is stopped, and the guard's context exit
    performs the pre-run restore on that path too.
    """
    role_map = roles if roles is not None else _roles_for(ctx_sizes)
    baseline = baseline_record
    records: list[dict] = []

    for raw_ctx in ctx_sizes:
        ctx_size = int(raw_ctx)
        # A failing start has nothing to stop; every path after it is wrapped.
        ports.start_server(ctx_size)
        try:
            probe = _wait_for_probe(ports, max_ready_attempts, ready_delay_s, sleep)
            geometry = verify_geometry(probe, ctx_size, slots)

            prompt_tokens = ctx_size // int(slots) - int(prompt_headroom)
            if prompt_tokens <= 0:
                raise LadderInputError(
                    f"ctx-size {ctx_size} leaves no prompt room after the "
                    f"{prompt_headroom}-token output headroom"
                )
            # First prompt fills the prompt cache; the second is the warm one.
            ports.send_prompt(prompt_tokens, None)
            warm_samples: list[dict] = []
            ports.send_prompt(
                prompt_tokens, lambda: warm_samples.append(ports.sample_host())
            )
            host_warm = warm_samples[-1] if warm_samples else ports.sample_host()
            host_after = ports.sample_host()
            warm_mem = host_warm.get("mem_available_mib")
            host = dict(host_after)
            host["mem_available_mib"] = (
                warm_mem if warm_mem is not None else host_after.get("mem_available_mib")
            )
            host["rss_high_water_mib"] = _max_present(
                host_warm.get("rss_high_water_mib"),
                host_after.get("rss_high_water_mib"),
            )

            log_data = parse_llama_log(Path(ports.read_log()))
            record = build_record(
                ctx_size=ctx_size,
                role=role_map.get(ctx_size, "increment"),
                slots=slots,
                geometry=geometry,
                host=host,
                log_data=log_data,
                measured_at=ports.now(),
                harness_revision=ports.revision(),
                command_line=ports.command_line(),
            )
            record["verdict"] = evaluate_verdict(
                record,
                floor_mib=floor_mib,
                baseline=baseline,
                cached_ratio_tolerance=cached_ratio_tolerance,
            )
            records.append(record)
            if ctx_size == baseline_ctx:
                # A freshly measured baseline always wins over a supplied record.
                baseline = record
        finally:
            # Keep the measurement error: a stop failure must not mask it. The
            # caller's RestoreGuard retries the stop and records the outcome.
            pending_exception = sys.exc_info()[0] is not None
            try:
                ports.stop_server()
            except Exception:
                if not pending_exception:
                    raise

    return records


# ---------------------------------------------------------------------------
# production ports (subprocess / urllib / proc / sysfs)
# ---------------------------------------------------------------------------


def read_meminfo() -> dict:
    out: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
                out[parts[0].rstrip(":")] = float(parts[1]) / 1024.0  # KiB -> MiB
    except OSError:
        pass
    return out


def _parent_map() -> dict[int, int]:
    """pid -> ppid for every readable process (``/proc/<pid>/stat`` field 4)."""
    out: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # comm may contain spaces/parentheses, so split after the last ') '.
        tail = stat.rfind(") ")
        if tail < 0:
            continue
        fields = stat[tail + 2 :].split()
        if len(fields) < 2:
            continue
        try:
            out[int(entry.name)] = int(fields[1])
        except ValueError:
            continue
    return out


def family_pids(root_pid: int | None) -> list[int]:
    """``root_pid`` plus all of its descendants.

    In router mode the model runs in a child process, so the router's own RSS
    is a few tens of MiB; the rung's resident set is the family total.
    """
    if not root_pid:
        return []
    parents = _parent_map()
    family = [int(root_pid)]
    changed = True
    while changed:
        changed = False
        for pid, ppid in parents.items():
            if ppid in family and pid not in family:
                family.append(pid)
                changed = True
    return family


def read_proc_family_status(root_pid: int | None) -> dict:
    """Summed ``VmRSS`` and peak ``VmHWM`` across a process family."""
    totals: dict[str, float] = {}
    for pid in family_pids(root_pid):
        one = read_proc_status(pid)
        if "VmRSS" in one:
            totals["VmRSS"] = totals.get("VmRSS", 0.0) + one["VmRSS"]
        if "VmHWM" in one:
            totals["VmHWM"] = max(totals.get("VmHWM", 0.0), one["VmHWM"])
    return totals


def read_proc_status(pid: int | None) -> dict:
    out: dict[str, float] = {}
    if not pid:
        return out
    try:
        for line in Path(f"/proc/{int(pid)}/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, _, rest = line.partition(":")
                out[key] = float(rest.split()[0]) / 1024.0  # KiB -> MiB
    except (OSError, ValueError, IndexError):
        pass
    return out


def read_gtt() -> dict:
    base = Path("/sys/class/drm/card0/device")

    def _one(name: str) -> float | None:
        try:
            return float((base / name).read_text().strip()) / (1024.0 * 1024.0)
        except (OSError, ValueError):
            return None

    return {
        "gtt_used_mib": _one("mem_info_gtt_used"),
        "gtt_total_mib": _one("mem_info_gtt_total"),
    }


def find_process(needles: Sequence[str]) -> int | None:
    """Find a process whose ``/proc/<pid>/cmdline`` contains every needle.

    Deliberately a targeted scan (never a blanket ``pkill``): the harness only
    signals the specific PID it found, so it cannot take the proxy — or any
    other consumer's process — down by name.
    """
    me = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        cmdline = raw.replace(b"\x00", b" ").decode("utf-8", "replace")
        if all(needle in cmdline for needle in needles):
            return pid
    return None


def terminate_pid(pid: int, timeout_s: float = 30.0) -> None:
    """SIGTERM then (only if needed) SIGKILL one specific PID."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError as exc:
        raise HarnessError(f"cannot signal PID {pid}: {exc}") from exc

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not Path(f"/proc/{pid}").exists():
            return
        time.sleep(0.5)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def read_preset_ctx(preset_path: Path, model: str = DEFAULT_MODEL) -> int | None:
    """Read ``[model] ctx-size`` from the committed preset (read-only)."""
    try:
        text = Path(preset_path).read_text(encoding="utf-8")
    except OSError:
        return None
    in_section = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_section = stripped[1:-1].strip().lower() == model.lower()
            continue
        if in_section and stripped.lower().startswith("ctx-size"):
            _, _, value = stripped.partition("=")
            try:
                return int(value.strip())
            except ValueError:
                return None
    return None


class LadderServer:
    """Launch one ``start-llama.sh`` server per rung (never edits models.ini).

    Router mode (``start-llama.sh`` with no model argument) is used
    deliberately: it is the production launch, so llama-server applies every
    per-model key in ``models.ini`` (``flash-attn``, ``cache-ram``,
    ``ctx-checkpoints``, ``cache-type-k/v``, load/lazy mode, ``override-tensor``)
    plus the ``[global] ngl``. The single-model branch is the *embeddings*
    launcher — it forces ``--embeddings --pooling mean`` and defaults ``ngl``
    to 0 — so it measures a CPU-only embeddings server, not the live chat
    geometry. The router defers the load to the first request, so ``start``
    sends a one-token completion naming the model before ``/props`` is probed;
    the override is the ``LLAMA_CTX_SIZE`` environment variable either way.
    """""

    def __init__(
        self,
        *,
        port: int,
        models_ini: Path,
        start_script: Path = DEFAULT_START_SCRIPT,
        model: str = DEFAULT_MODEL,
        log_path: Path | None = None,
    ) -> None:
        self.port = int(port)
        self.models_ini = Path(models_ini)
        self.start_script = Path(start_script)
        self.model = model
        self.log_path = Path(
            log_path or (REPO_ROOT / "benchmark-results" / "ctx-ladder" / "llama-server.log")
        )
        self._proc: subprocess.Popen | None = None
        self._log_file = None

    def start(self, ctx_size: int) -> None:
        env = os.environ.copy()
        env.update(
            {
                "PORT": str(self.port),
                "LLAMA_CTX_SIZE": str(int(ctx_size)),
                "LLAMA_CTX_MODEL": self.model,
                "LLAMA_PARALLEL": str(SLOTS),
                "LLAMA_MODELS_PRESET": str(self.models_ini),
            }
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # One log per run (append), so the parser sees only this rung's lines.
        run_log = self.log_path.with_name(f"llama-server-{ctx_size}.log")
        try:
            run_log.unlink()
        except FileNotFoundError:
            pass
        self._log_file = open(run_log, "ab")
        self.log_path = run_log
        # Router mode (no model argument) is the production launch: every
        # per-model key in models.ini ([Qwen] flash-attn, cache-ram,
        # ctx-checkpoints, cache-type-k/v, load/lazy mode, override-tensor) and
        # the [global] ngl are applied by llama-server itself. The single-model
        # branch of start-llama.sh is the *embeddings* launcher (it forces
        # --embeddings --pooling mean and defaults ngl to 0), so it measures a
        # CPU-only embeddings server rather than the live chat geometry
        # (observed 2026-12-09, LP-0MXGHV4620098YTL).
        self._proc = subprocess.Popen(
            ["bash", str(self.start_script)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        self._wait_listening()
        self._load_model()

    def _wait_listening(self, timeout_s: float = 300.0) -> None:
        """Wait until the router answers ``/health`` (it loads lazily)."""
        deadline = time.monotonic() + float(timeout_s)
        url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise HarnessError(
                    f"start-llama.sh (router mode) exited with "
                    f"{self._proc.returncode} before listening on port {self.port}"
                )
            try:
                with urllib.request.urlopen(url, timeout=3.0):
                    return
            except Exception:
                time.sleep(1.0)
        raise HarnessError(
            f"llama-server router did not answer /health on port {self.port} "
            f"within {timeout_s:.0f}s"
        )

    def _load_model(self) -> None:
        """Force the router to load ``self.model`` at the requested geometry.

        The router defers the load to the first request, so a tiny completion
        naming the model makes ``/props`` report real slot geometry *before*
        the measurement prompts run. One output token keeps the warm-up
        negligible against the full-length prompts that follow.
        """
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": "warm-up"}],
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=DEFAULT_LOAD_TIMEOUT_S
            ) as response:
                response.read()
        except Exception as exc:  # noqa: BLE001 - surfaced as a harness failure
            raise HarnessError(
                f"the router could not load {self.model!r} for the rung: {exc}"
            ) from exc

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        # The start script forks the backend; make sure it is gone too.
        pid = find_process(["llama-server", f"--port {self.port}"])
        if pid is not None:
            terminate_pid(pid)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None


def probe_server(port: int, model: str = DEFAULT_MODEL) -> dict | None:
    try:
        return probe_llama_geometry(f"http://127.0.0.1:{port}", model=model)
    except GeometryProbeError:
        return None


def build_prompt(prompt_tokens: int, tokens_per_repeat: int | None) -> tuple[str, int]:
    """Build a filler prompt of approximately ``prompt_tokens`` tokens.

    ``tokens_per_repeat`` is the server's own token count for one filler
    sentence (``/tokenize``); when it is unavailable the fallback assumes ~2
    tokens per word (18 tokens per sentence) so the prompt trends *under* the
    per-slot clamp instead of being rejected for overshoot. The authoritative
    length is the ``task.n_tokens`` line the server logs and the harness parses.
    """
    filler = "The quick brown fox jumps over the lazy dog. "
    per_repeat = int(tokens_per_repeat) if tokens_per_repeat else 18
    repeats = max(1, int(prompt_tokens) // max(1, per_repeat))
    return filler * repeats, repeats


def _tokenize_count(
    port: int, text: str, *, model: str | None = None, timeout_s: float = 30.0
) -> int | None:
    """Count tokens with the server's own tokenizer, or None when unavailable.

    Router mode requires the model name (``/tokenize`` answers
    ``model name is missing from the request`` without it), and the length this
    returns directly sets the full-length prompt size, so it must be supplied.
    """
    body: dict = {"content": text}
    if model:
        body["model"] = model
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            data = json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None
    tokens = data.get("tokens") if isinstance(data, dict) else data
    return len(tokens) if isinstance(tokens, list) and tokens else None


def send_full_length_prompt(
    port: int,
    prompt_tokens: int,
    on_in_flight: Callable[[], None] | None,
    *,
    model: str | None = None,
    timeout_s: float = DEFAULT_PROMPT_TIMEOUT_S,
) -> None:
    """Send one near-full-length prompt to llama-server.

    The prompt is sized with the server's tokenizer (``/tokenize``) so it lands
    just under the per-slot clamp. The ``on_in_flight`` callback fires while
    the prompt is being prefilled, which is the moment the warm-cache
    ``MemAvailable`` must be sampled.
    """
    filler = "The quick brown fox jumps over the lazy dog. "
    prompt, _repeats = build_prompt(
        prompt_tokens, _tokenize_count(port, filler, model=model)
    )
    body: dict = {
        "prompt": prompt,
        "n_predict": DECODE_SAMPLE_TOKENS,
        "temperature": 0.0,
        "stream": False,
    }
    if model:
        # Router mode routes on the model name; without it the router may
        # autoload the wrong preset.
        body["model"] = model
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    timer = None
    if on_in_flight is not None:
        timer = threading.Timer(1.0, on_in_flight)
        timer.daemon = True
        timer.start()
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            response.read()
    finally:
        if timer is not None:
            timer.cancel()


def health_reachable(url: str, timeout_s: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=timeout_s):
            return True
    except (urllib.error.URLError, OSError):
        return False


def wait_for_health(url: str, timeout_s: float = DEFAULT_RESTORE_TIMEOUT_S) -> bool:
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        if health_reachable(url):
            return True
        time.sleep(2.0)
    return False


def stop_prerun_stack(proxy_url: str = DEFAULT_PROXY_URL, port: int = DEFAULT_PORT) -> None:
    """Stop the pre-run proxy/llama-server so the ladder owns the host.

    The proxy is signalled by its own PID (found by scanning ``/proc``), which
    runs its graceful shutdown and stops the backend and TTS with it. If no
    proxy is found, only an exact ``llama-server --port <port>`` PID is
    signalled. No process-name-wide kill is ever issued.
    """
    proxy_pid = find_process(["uvicorn", "proxy.server"])
    if proxy_pid is not None:
        terminate_pid(proxy_pid, timeout_s=60.0)
    backend_pid = find_process(["llama-server", f"--port {port}"])
    if backend_pid is not None:
        terminate_pid(backend_pid, timeout_s=60.0)

    # Fail closed if a supervisor respawns the backend: measuring around a
    # live server would record a contended host under the wrong geometry.
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if find_process(["llama-server", f"--port {port}"]) is None:
            return
        time.sleep(0.5)
    raise HarnessError(
        f"a llama-server is still listening on port {port} after stop — "
        "refusing to measure a contended host"
    )


def restore_env(
    prerun_ctx_size: int | None,
    preset_ctx_size: int | None,
    base_env: dict | None = None,
) -> dict:
    """Environment for the pre-run restart.

    The override is removed when the pre-run window equals the committed
    preset's window (the preset is the source of truth). When the pre-run
    server ran at a *different* window (e.g. a scheduler override was active),
    the override is re-applied so restore really returns to the pre-run
    ``ctx-size`` rather than to the preset default.
    """
    env = dict(os.environ if base_env is None else base_env)
    env.pop("LLAMA_CTX_SIZE", None)
    env.pop("LLAMA_CTX_MODEL", None)
    if prerun_ctx_size is None:
        return env
    if preset_ctx_size is None or int(prerun_ctx_size) != int(preset_ctx_size):
        env["LLAMA_CTX_SIZE"] = str(int(prerun_ctx_size))
        env["LLAMA_CTX_MODEL"] = DEFAULT_MODEL
    return env


def restart_prerun_stack(
    prerun_ctx_size: int | None,
    *,
    preset_ctx_size: int | None = None,
    start_proxy: Path = DEFAULT_START_PROXY,
    proxy_url: str = DEFAULT_PROXY_URL,
    timeout_s: float = DEFAULT_RESTORE_TIMEOUT_S,
) -> dict:
    """Relaunch the pre-run stack at its pre-run window.

    ``prerun_ctx_size is None`` means no server was running before the run, so
    restoring means leaving it stopped. Otherwise the restarted proxy serves
    the pre-run ``ctx-size`` (``restore_env`` decides whether that needs the
    override) — never a ladder size.
    """
    if prerun_ctx_size is None:
        return {"restarted": False, "reason": "no pre-run server was running"}

    env = restore_env(prerun_ctx_size, preset_ctx_size)
    started = subprocess.run(
        [
            "bash",
            str(start_proxy),
            "--restart",
            "--reason",
            f"ctx-ladder restore (ctx-size {prerun_ctx_size})",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=120.0,
    )
    healthy = wait_for_health(proxy_url, timeout_s=timeout_s)
    if started.returncode != 0 or not healthy:
        raise HarnessError(
            f"pre-run stack did not come back (start-proxy exit {started.returncode}, "
            f"health={'ok' if healthy else 'unreachable'})"
        )
    return {"restarted": True, "ctx_size": int(prerun_ctx_size)}


def git_revision() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def utc_now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _install_signal_handlers() -> None:
    """Turn SIGTERM/SIGHUP into KeyboardInterrupt so the guard runs."""

    def _raise(_signum, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _raise)
        except (ValueError, OSError):
            pass  # not the main thread, or the signal is unsupported


def snapshot_prerun(
    *,
    preset_path: Path = DEFAULT_MODELS_INI,
    port: int = DEFAULT_PORT,
    model: str = DEFAULT_MODEL,
) -> dict:
    """Read the pre-run preset bytes, preset ctx-size and running geometry."""
    preset_bytes = Path(preset_path).read_bytes()
    preset_ctx = read_preset_ctx(preset_path, model=model)
    probe = probe_server(port, model=model)
    server_was_running = probe is not None
    prerun_ctx = None
    if probe is not None:
        slots = int(probe.get("slots") or 0)
        per_slot = probe.get("per_slot_ctx")
        if slots > 0 and per_slot:
            prerun_ctx = slots * int(per_slot)
    return {
        "preset_bytes": preset_bytes,
        "preset_ctx_size": preset_ctx,
        "prerun_ctx_size": prerun_ctx if server_was_running else None,
        "server_was_running": server_was_running,
        "probe": probe,
    }


def _temp_presets() -> list[Path]:
    import tempfile

    return sorted(Path(tempfile.gettempdir()).glob("llama-models-ctx.*.ini"))


def production_ports(
    *,
    port: int,
    model: str,
    server: LadderServer,
    command_line: str,
) -> HarnessPorts:
    def _sample_host() -> dict:
        pid = find_process(["llama-server", f"--port {port}"])
        mem = read_meminfo()
        rss = read_proc_family_status(pid)
        gtt = read_gtt()
        return {
            "mem_total_mib": mem.get("MemTotal"),
            "mem_available_mib": mem.get("MemAvailable"),
            "rss_steady_mib": rss.get("VmRSS"),
            "rss_high_water_mib": rss.get("VmHWM"),
            "gtt_used_mib": gtt["gtt_used_mib"],
            "gtt_total_mib": gtt["gtt_total_mib"],
        }

    return HarnessPorts(
        start_server=server.start,
        stop_server=server.stop,
        probe=lambda: probe_server(port, model),
        send_prompt=lambda tokens, cb: send_full_length_prompt(
            port, tokens, cb, model=model
        ),
        sample_host=_sample_host,
        read_log=lambda: server.log_path,
        now=utc_now,
        revision=git_revision,
        command_line=lambda: command_line,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure one context ladder increment (or the whole ladder) and emit "
            "one JSON record per size with an explicit pass/fail verdict."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--size", type=int, action="append", dest="sizes", default=[])
    parser.add_argument("--all", action="store_true", help="measure every rung in F1's ladder")
    parser.add_argument("--baseline", type=int, default=BASELINE_CTX)
    parser.add_argument(
        "--baseline-record",
        type=Path,
        help="an existing 262144 record to compare a single increment against",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--proxy-url", default=DEFAULT_PROXY_URL)
    parser.add_argument("--preset", type=Path, default=DEFAULT_MODELS_INI)
    parser.add_argument("--start-script", type=Path, default=DEFAULT_START_SCRIPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--floor-mib",
        type=float,
        default=None,
        help="override the headroom floor (default: F1's register)",
    )
    parser.add_argument(
        "--cached-ratio-tolerance",
        type=float,
        default=CACHED_RATIO_TOLERANCE,
    )
    parser.add_argument("--min-idle-seconds", type=float, default=DEFAULT_MIN_IDLE_SECONDS)
    parser.add_argument(
        "--ready-attempts",
        type=int,
        default=DEFAULT_READY_ATTEMPTS,
        help=(
            "how many 2 s /props probes to allow a rung's server to come up "
            f"(default: {DEFAULT_READY_ATTEMPTS}, ~30 min)"
        ),
    )
    parser.add_argument(
        "--skip-quiet-check",
        action="store_true",
        help="measure even when /llama/local/status cannot prove a quiet host",
    )
    parser.add_argument(
        "--no-restore-server",
        action="store_true",
        help="restore the preset but leave the pre-run proxy stopped",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true", help="emit the records as JSON")
    return parser


def _resolved_sizes(args: argparse.Namespace) -> list[int]:
    if args.all:
        return [rung.ctx_size for rung in ladder_rungs()]
    sizes = [int(s) for s in args.sizes]
    if not sizes:
        raise LadderInputError("pass --size <ctx-size> (repeatable) or --all")
    if (
        args.baseline not in sizes
        and args.baseline_record is None
    ):
        # A single increment still needs its reference rung; measure it first.
        sizes.insert(0, int(args.baseline))
    return sizes


def _dry_run_text(sizes: Sequence[int], *, port: int, preset: Path, start_script: Path) -> str:
    lines = [
        "ctx-ladder harness plan (dry run — nothing is started)",
        f"  preset      : {preset}",
        f"  start script: {start_script} (LLAMA_CTX_SIZE per rung; preset never edited)",
        f"  port        : {port}",
        f"  slots       : {SLOTS}  prompt headroom: {PROMPT_HEADROOM}",
        f"  floor       : {headroom_floor_mib():.1f} MiB  cached_ratio tolerance: {CACHED_RATIO_TOLERANCE}",
        "  rungs:",
    ]
    roles = _roles_for(sizes)
    for ctx in sizes:
        lines.append(
            f"    {ctx:>8}  ({roles.get(int(ctx), 'increment')}, "
            f"{int(ctx) // SLOTS} per slot)"
        )
    lines.append(
        "  command: PORT=<port> LLAMA_CTX_SIZE=<rung> LLAMA_PARALLEL=2 "
        "bash start-llama.sh  (router mode; a warm-up completion loads Qwen)"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.dry_run and not args.sizes and not args.all:
            sizes = [rung.ctx_size for rung in ladder_rungs()]
        else:
            sizes = _resolved_sizes(args)
    except LadderInputError as exc:
        parser.error(str(exc))
        return 2  # pragma: no cover - argparse.error exits

    if args.dry_run:
        print(
            _dry_run_text(
                sizes,
                port=args.port,
                preset=args.preset,
                start_script=args.start_script,
            )
        )
        return 0

    try:
        floor = args.floor_mib if args.floor_mib is not None else headroom_floor_mib()
    except LadderInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    command_line = " ".join([sys.executable, str(Path(__file__).resolve())] + list(
        sys.argv[1:] if argv is None else argv
    ))

    baseline_record = None
    if args.baseline_record is not None:
        try:
            baseline_record = json.loads(
                Path(args.baseline_record).read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            print(f"ERROR: cannot read baseline record: {exc}", file=sys.stderr)
            return 2
        if not isinstance(baseline_record, dict) or "cache" not in baseline_record:
            print(
                "ERROR: --baseline-record is not a ctx-ladder record (no cache block)",
                file=sys.stderr,
            )
            return 2

    try:
        if not args.skip_quiet_check:
            status, error = fetch_status(f"{args.proxy_url.rstrip('/')}/llama/local/status")
            ensure_quiet(status, error=error, min_idle_seconds=args.min_idle_seconds)
    except ContentionRefusedError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3

    _install_signal_handlers()

    snapshot = snapshot_prerun(preset_path=args.preset, port=args.port, model=args.model)
    temp_before = set(_temp_presets())

    server = LadderServer(
        port=args.port,
        models_ini=args.preset,
        start_script=args.start_script,
        model=args.model,
    )
    ports = production_ports(
        port=args.port, model=args.model, server=server, command_line=command_line
    )

    guard = RestoreGuard(
        preset_path=args.preset,
        preset_bytes=snapshot["preset_bytes"],
        prereun_ctx_size=snapshot["prerun_ctx_size"],
        stop_server=server.stop,
        restore_server=(
            (lambda _ctx: None)
            if args.no_restore_server
            else (
                lambda ctx: restart_prerun_stack(
                    ctx, preset_ctx_size=snapshot["preset_ctx_size"]
                )
            )
        ),
    )

    try:
        stop_prerun_stack(args.proxy_url, args.port)
        with guard:
            records = run_ladder(
                sizes,
                ports,
                floor_mib=floor,
                slots=SLOTS,
                cached_ratio_tolerance=args.cached_ratio_tolerance,
                baseline_ctx=args.baseline,
                baseline_record=baseline_record,
                max_ready_attempts=args.ready_attempts,
            )
            # Temporary preset copies created by start-llama.sh belong to this
            # run; list them before the guard restores anything.
            guard.track_temp_paths(sorted(set(_temp_presets()) - temp_before))
            paths = write_records(records, args.out_dir)
    except KeyboardInterrupt:
        print("interrupted — pre-run state restored", file=sys.stderr)
        return 1
    except HarnessError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if guard.result is None:
            guard.restore("failure")

    restore = guard.result or {}
    if not restore.get("restored", True):
        print(
            "WARNING: restore reported errors: " + "; ".join(restore.get("errors", [])),
            file=sys.stderr,
        )

    if args.json:
        print(json.dumps({"records": records, "restore": restore}, indent=2))
    else:
        for record, path in zip(records, paths, strict=False):
            verdict = record["verdict"]
            state = "PASS" if verdict["passed"] else "FAIL (" + ", ".join(verdict["failing"]) + ")"
            print(
                f"{record['ctx_size']:>8} {record['role']:<18} "
                f"warm MemAvailable {record['memory']['mem_available_warm_mib']} MiB  "
                f"cached_ratio {record['cache']['cached_ratio']}  {state}"
            )
            print(f"         record: {path}")
        print(f"restore: {'ok' if restore.get('restored') else 'ERRORS'} ({restore.get('reason')})")
    # A failed restore leaves the host in the wrong state; the measurements are
    # still reported, but the run must not look successful.
    return 0 if restore.get("restored", True) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
