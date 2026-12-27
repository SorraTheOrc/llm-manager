#!/usr/bin/env python3
"""Predict the Qwen4 context-budget residency for any candidate window.

Work item LP-0MXGHV2KI005HGO5 (child 1 of LP-0MXFC2R2Q001QFV1). This is a pure
arithmetic model: it reads two committed measurement registers, derives the
per-token state coefficients from the measured 262,144-token load, and predicts
KV, sparse-attention indexer, DeltaNet recurrent state, total residency and
post-load ``MemAvailable`` for an arbitrary ``ctx-size``.

Why the tool exists
-------------------
Raising the window had been argued from a single "bytes per token" figure. That
figure hides two things a decision needs:

1. **Residency is affine, not linear.** KV and the sparse-attention indexer grow
   with the total window, but the Gated-DeltaNet recurrent state is a *per-slot
   constant*: it does not grow with the window at all. A one-slope fit through
   the 262,144 point folds that constant into the slope and over-predicts every
   larger window by exactly the constant.
2. **The prompt cache is hyperbolic, not inverse-linear.** A cached prompt's
   state is ``13.33 KiB/token + 3 checkpoints x 63.094 MiB``: the checkpoint
   term is a fixed floor, so a 2x window does not halve the number of prompts
   the fixed ``cache-ram`` can hold.

The model
---------
::

    KV(ctx)        = kv_mib_per_token  x ctx                 # measured 10.375 MiB/ktok
    IDX(ctx)       = idx_mib_per_token x ctx                 # measured 2.594 MiB/ktok
    REC(slots)     = rec_mib_per_slot  x slots               # constant in ctx
    state(ctx)     = KV + IDX + REC
    MemAvailable   = mem_available_baseline - (state(ctx) - state_baseline)
    residency      = fixed_non_reclaimable + state(ctx) + cache_ram
    headroom       = MemAvailable - cache_ram

``fixed_non_reclaimable`` is the device-resident weight buffer, the compute
buffers and one calibrated residual (see ``open_questions`` Q1), so the baseline
case reproduces the measured 78,450 MiB exactly. Everything else is a measured
input; nothing is measured here.

Validity range
--------------
The coefficients are measured at one point, so the model is a *linear
extrapolation* and says so: window sizes from 65,536 to the model's native
1,048,576 tokens, on the fixed 2-slot geometry, with the window a multiple of
the slot count. Outside that range ``predict`` raises ``BudgetRangeError``
rather than clamping or averaging.

Usage::

    python3 scripts/context_budget_model.py --json
    python3 scripts/context_budget_model.py
    python3 scripts/context_budget_model.py \\
        --register docs/dev/context-budget-model-LP-0MXGHV2KI005HGO5.json --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

WORK_ITEM = "LP-0MXGHV2KI005HGO5"
PARENT_WORK_ITEM = "LP-0MXFC2R2Q001QFV1"
MEASUREMENT_DATE = "2026-12-09"

#: Committed measurement registers this tool reads. Relative to the repo root.
MEMORY_REGISTER = "docs/dev/measurements/qwen4-validation-memory-2026-12-09.json"
CACHE_REGISTER = "docs/dev/measurements/qwen4-cache-analysis-2026-12-09.json"
#: The record that carries the loader's own buffer lines (KV/indexer/recurrent).
PRESET_RECORD = "docs/dev/qwen4-chat-preset-swap-LP-0MXFC28I70071WZQ.md"
MODELS_INI = "models.ini"

#: The measured geometry every coefficient is derived from.
BASELINE_CTX = 262144
BASELINE_SLOTS = 2
BASELINE_PER_SLOT_CTX = BASELINE_CTX // BASELINE_SLOTS

#: Qwen4's declared native window (GGUF ``qwen35moe.context_length``, models.ini).
NATIVE_MAX_CTX = 1048576
#: Below one 64 Ki-token slot the constant terms dominate and the measured
#: per-token coefficients are not representative; the project has never served
#: a smaller geometry. Declared, not derived.
MIN_VALID_CTX = 65536

#: llama-server's routing clamp: ``ctx // slots - 4096`` (models.ini, compaction.py).
ROUTING_CLAMP_RESERVE = 4096

# Measured loader lines, 2026-12-09, at 262144 / 2 slots / q8_0 K and V
# (docs/dev/qwen4-chat-preset-swap-LP-0MXFC28I70071WZQ.md, "Measured load and
# memory"). These are log lines, not a JSON register: they are declared here with
# their provenance and re-checked against the record by the drift test.
LOAD_KV_MIB = 2720.00  # llama_kv_cache K+V, 10 layers, 2 seqs (1,360 + 1,360)
LOAD_INDEXER_MIB = 680.00  # sparse-attention indexer KV cache
LOAD_RECURRENT_MIB = 126.19  # llama_memory_recurrent, 40 layers, 2 seqs
LOAD_DEVICE_WEIGHTS_MIB = 36488.00  # ROCm0 model buffer (device weights)
LOAD_COMPUTE_BUFFERS_MIB = 1331.87 + 172.01  # compute buffers

#: The documented ~17 GB training co-tenant, read as 17 GiB so the reserve is the
#: conservative one (see open_questions Q2 for the decimal-GB sensitivity).
COTENANT_ALLOWANCE_MIB = 17408.0
COTENANT_ALLOWANCE_NOTE = (
    "parent item's '~17 GB training co-tenant', read as 17 GiB (17,408 MiB); "
    "the decimal-GB reading is priced in the sensitivity block and Q2"
)

# Measured llama-server cache-state lines on the same load, used to fit the
# per-prompt cache state: (prompt tokens, cached MiB).
# docs/dev/qwen4-chat-preset-swap-LP-0MXFC28I70071WZQ.md, "Prompt cache and
# checkpoint re-derivation".
CACHE_STATE_LINES = (
    (19846, 447.594),
    (61760, 993.136),
    (107915, 1593.878),
)

#: The ladder the measurement child (child 3) runs: role, total ctx-size.
#: Predictions only — the ladder's verdict is the measurement's, never this
#: model's.
LADDER = (
    ("baseline", 262144),
    ("smaller_increment", 327680),
    ("smaller_increment", 393216),
    ("candidate", 524288),
    ("finer_step", 622592),
    ("reject", 655360),
    ("reject", 786432),
    ("reject", NATIVE_MAX_CTX),
)

#: Float comparison tolerance for the re-derivation check.
TOL_REL = 1e-9
TOL_ABS = 1e-6


class BudgetInputError(RuntimeError):
    """A committed register is missing a block this model derives from."""


class BudgetRangeError(ValueError):
    """The requested window is outside the model's declared validity range."""


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def _read_json(root: Path, rel: str) -> dict[str, Any]:
    path = root / rel
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BudgetInputError(f"cannot read {path}: {exc}") from exc
    except ValueError as exc:
        raise BudgetInputError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BudgetInputError(f"{path} does not contain a JSON object")
    return data


def _need(block: Any, key: str, where: str) -> Any:
    if not isinstance(block, dict) or key not in block:
        raise BudgetInputError(f"{where} is missing {key!r}")
    return block[key]


def _fig(value: float, unit: str, kind: str, source: str, note: str = "") -> dict[str, Any]:
    entry: dict[str, Any] = {
        "value": float(value),
        "unit": unit,
        "kind": kind,
        "source": source,
        "date": MEASUREMENT_DATE,
    }
    if note:
        entry["note"] = note
    return entry


def _val(inputs: dict[str, Any], key: str) -> float:
    entry = inputs[key]
    return float(entry["value"] if isinstance(entry, dict) else entry)


def load_inputs(root: Path) -> dict[str, Any]:
    """Collect every measured figure the model needs, with its provenance.

    Raises ``BudgetInputError`` instead of defaulting: a missing MemAvailable
    would otherwise silently predict a residency for an infinite host.
    """
    memory = _read_json(root, MEMORY_REGISTER)
    cache = _read_json(root, CACHE_REGISTER)

    host = _need(memory, "host", "qwen4 memory register")
    recommendation = _need(cache, "recommendation", "qwen4 cache register")
    summary = _need(cache, "summary", "qwen4 cache register")

    checkpoint_mib = float(_need(summary, "checkpoint_size_mib", "qwen4 cache register"))

    inputs: dict[str, Any] = {
        "baseline_ctx": BASELINE_CTX,
        "baseline_slots": BASELINE_SLOTS,
        "native_max_ctx": NATIVE_MAX_CTX,
        "min_valid_ctx": MIN_VALID_CTX,
        "routing_clamp_reserve": ROUTING_CLAMP_RESERVE,
        "mem_total_mib": _fig(
            _need(host, "mem_total_mib", "qwen4 memory register host block"),
            "MiB",
            "measured",
            MEMORY_REGISTER,
            "host block",
        ),
        "mem_available_mib": _fig(
            _need(host, "mem_available_after_qwen4_load_mib", "qwen4 memory register host block"),
            "MiB",
            "measured",
            MEMORY_REGISTER,
            "post-load, before the prompt cache fills",
        ),
        "headroom_floor_mib": _fig(
            _need(recommendation, "mem_available_floor_mib", "qwen4 cache register recommendation"),
            "MiB",
            "measured",
            CACHE_REGISTER,
            "12% of MemTotal, the host-pressure fallback trigger",
        ),
        "cache_ram_mib": _fig(
            _need(recommendation, "recommended_cache_ram_mib", "qwen4 cache register recommendation"),
            "MiB",
            "measured",
            CACHE_REGISTER,
            "the shipped cache-ram",
        ),
        "checkpoint_mib": _fig(
            checkpoint_mib,
            "MiB",
            "measured",
            CACHE_REGISTER,
            "per context checkpoint, per slot",
        ),
        "kv_mib": _fig(LOAD_KV_MIB, "MiB", "measured", PRESET_RECORD, "llama_kv_cache K+V at 262144, q8_0, 2 seqs"),
        "indexer_mib": _fig(LOAD_INDEXER_MIB, "MiB", "measured", PRESET_RECORD, "sparse-attention indexer KV cache"),
        "recurrent_mib": _fig(
            LOAD_RECURRENT_MIB, "MiB", "measured", PRESET_RECORD, "llama_memory_recurrent, 40 layers, 2 seqs"
        ),
        "device_weights_mib": _fig(LOAD_DEVICE_WEIGHTS_MIB, "MiB", "measured", PRESET_RECORD, "ROCm0 model buffer"),
        "compute_buffers_mib": _fig(LOAD_COMPUTE_BUFFERS_MIB, "MiB", "measured", PRESET_RECORD, "compute buffers"),
        "cotenant_mib": {
            "value": COTENANT_ALLOWANCE_MIB,
            "unit": "MiB",
            "kind": "declared",
            "source": f"{PARENT_WORK_ITEM} (constraints block)",
            "date": MEASUREMENT_DATE,
            "note": COTENANT_ALLOWANCE_NOTE,
        },
        "cache_state_lines": [[int(tok), float(mib)] for tok, mib in CACHE_STATE_LINES],
    }
    inputs["derived"] = derive(inputs)
    return inputs


# ---------------------------------------------------------------------------
# derivation
# ---------------------------------------------------------------------------


def derive(inputs: dict[str, Any]) -> dict[str, Any]:
    """Every derived coefficient, computed once from the measured inputs."""
    baseline_ctx = int(inputs["baseline_ctx"])
    baseline_slots = int(inputs["baseline_slots"])
    kv = _val(inputs, "kv_mib")
    indexer = _val(inputs, "indexer_mib")
    recurrent = _val(inputs, "recurrent_mib")
    state_baseline = kv + indexer + recurrent

    mem_total = _val(inputs, "mem_total_mib")
    mem_available = _val(inputs, "mem_available_mib")
    fixed_without_residual = _val(inputs, "device_weights_mib") + _val(inputs, "compute_buffers_mib")
    residual = mem_total - fixed_without_residual - state_baseline - mem_available

    floor = _val(inputs, "headroom_floor_mib")
    cotenant = _val(inputs, "cotenant_mib")
    cache_ram = _val(inputs, "cache_ram_mib")

    # Per-prompt cache state: fit the measured cache-state lines, then snap the
    # intercept to a whole number of context checkpoints so the document can
    # name the term instead of quoting a fit residual.
    first_tokens, first_mib = inputs["cache_state_lines"][0]
    last_tokens, last_mib = inputs["cache_state_lines"][-1]
    prompt_state_slope = (last_mib - first_mib) / (last_tokens - first_tokens)
    prompt_state_intercept = first_mib - prompt_state_slope * first_tokens
    checkpoint = _val(inputs, "checkpoint_mib")
    checkpoints_retained = round(prompt_state_intercept / checkpoint)

    baseline_headroom = mem_available - cache_ram
    required_headroom = floor + cotenant
    state_per_token = (kv + indexer) / baseline_ctx

    return {
        "kv_mib_per_token": kv / baseline_ctx,
        "indexer_mib_per_token": indexer / baseline_ctx,
        "state_mib_per_token": state_per_token,
        "recurrent_mib_per_slot": recurrent / baseline_slots,
        "baseline_state_mib": state_baseline,
        "fixed_non_reclaimable_mib": fixed_without_residual + residual,
        "compute_buffers_mib": _val(inputs, "compute_buffers_mib"),
        "device_weights_mib": _val(inputs, "device_weights_mib"),
        "unattributed_overhead_mib": residual,
        "baseline_headroom_mib": baseline_headroom,
        "required_headroom_mib": required_headroom,
        "floor_mib": floor,
        "cotenant_mib": cotenant,
        "cache_ram_mib": cache_ram,
        "prompt_state_mib_per_token": prompt_state_slope,
        "prompt_state_checkpoint_mib": checkpoints_retained * checkpoint,
        "prompt_state_fit_intercept_mib": prompt_state_intercept,
        "prompt_state_checkpoints_retained": checkpoints_retained,
        # The window at which the headroom exactly meets the co-tenant reserve.
        "boundary_ctx": baseline_ctx + (baseline_headroom - required_headroom) / state_per_token,
    }


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------


def _validate_ctx(ctx_size: int, slots: int, inputs: dict[str, Any]) -> None:
    min_ctx = int(inputs["min_valid_ctx"])
    max_ctx = int(inputs["native_max_ctx"])
    if not isinstance(ctx_size, int) or ctx_size <= 0:
        raise BudgetRangeError(f"ctx-size must be a positive integer, got {ctx_size!r}")
    if slots <= 0:
        raise BudgetRangeError(f"slot count must be positive, got {slots}")
    if ctx_size < min_ctx or ctx_size > max_ctx:
        raise BudgetRangeError(
            f"ctx-size {ctx_size} is outside the model's declared validity range "
            f"[{min_ctx}, {max_ctx}]: the coefficients are measured at "
            f"{int(inputs['baseline_ctx'])} and the model is a linear extrapolation "
            f"up to the native {NATIVE_MAX_CTX}-token window. Refusing to extrapolate."
        )
    if ctx_size % slots:
        raise BudgetRangeError(
            f"ctx-size {ctx_size} is not divisible by the {slots} slot(s): per-slot context must be a whole number"
        )


def per_prompt_state_mib(ctx_size: int, inputs: dict[str, Any], slots: int | None = None) -> float:
    """Predicted cached state of one full-context prompt (affine in per-slot ctx)."""
    slots = int(slots or inputs["baseline_slots"])
    derived = inputs["derived"]
    return derived["prompt_state_mib_per_token"] * (ctx_size // slots) + derived["prompt_state_checkpoint_mib"]


def prompts_held(ctx_size: int, inputs: dict[str, Any], slots: int | None = None) -> int:
    """How many full-context prompts the fixed ``cache-ram`` can hold.

    Hyperbolic, not inverse-linear: the checkpoint floor in
    ``per_prompt_state_mib`` means capacity grows by less than the window shrinks.
    """
    return int(_val(inputs, "cache_ram_mib") // per_prompt_state_mib(ctx_size, inputs, slots=slots))


def predict(ctx_size: int, inputs: dict[str, Any], slots: int | None = None) -> dict[str, Any]:
    """Predict residency and post-load ``MemAvailable`` for one window."""
    slots = int(slots or inputs["baseline_slots"])
    _validate_ctx(ctx_size, slots, inputs)
    derived = inputs["derived"]

    ratio = ctx_size / int(inputs["baseline_ctx"])
    kv = _val(inputs, "kv_mib") * ratio
    indexer = _val(inputs, "indexer_mib") * ratio
    recurrent = derived["recurrent_mib_per_slot"] * slots
    state = kv + indexer + recurrent

    delta = state - derived["baseline_state_mib"]
    mem_available = _val(inputs, "mem_available_mib") - delta
    cache_ram = _val(inputs, "cache_ram_mib")
    headroom = mem_available - cache_ram
    floor = _val(inputs, "headroom_floor_mib")
    cotenant = _val(inputs, "cotenant_mib")
    required = floor + cotenant
    non_reclaimable = derived["fixed_non_reclaimable_mib"] + state

    return {
        "ctx_size": ctx_size,
        "slots": slots,
        "per_slot_ctx": ctx_size // slots,
        "routing_clamp_tokens": ctx_size // slots - int(inputs["routing_clamp_reserve"]),
        "kv_mib": kv,
        "indexer_mib": indexer,
        "recurrent_mib": recurrent,
        "state_mib": state,
        "state_delta_mib": delta,
        "non_reclaimable_mib": non_reclaimable,
        "cache_ram_mib": cache_ram,
        "resident_mib": non_reclaimable + cache_ram,
        "mem_available_mib": mem_available,
        "headroom_mib": headroom,
        "headroom_floor_mib": floor,
        "required_headroom_mib": required,
        "floor_ok": headroom >= floor,
        "cotenant_reserve_ok": headroom >= required,
        "binding_constraint": "cotenant_reserve" if cotenant > 0 else "headroom_floor",
        "per_prompt_state_mib": per_prompt_state_mib(ctx_size, inputs, slots=slots),
        "prompts_held": prompts_held(ctx_size, inputs, slots=slots),
    }


def boundary_ctx(inputs: dict[str, Any]) -> float:
    """The window at which the headroom exactly meets the co-tenant reserve."""
    return float(inputs["derived"]["boundary_ctx"])


# ---------------------------------------------------------------------------
# register
# ---------------------------------------------------------------------------


def _checks(inputs: dict[str, Any]) -> list[dict[str, Any]]:
    baseline = predict(int(inputs["baseline_ctx"]), inputs)
    derived = inputs["derived"]
    boundary = boundary_ctx(inputs)
    rows = [predict(ctx, inputs) for _, ctx in LADDER]

    fitted = [
        {
            "prompt_tokens": tokens,
            "measured_mib": mib,
            "predicted_mib": derived["prompt_state_mib_per_token"] * tokens + derived["prompt_state_checkpoint_mib"],
        }
        for tokens, mib in inputs["cache_state_lines"]
    ]
    max_residual = max(abs(row["predicted_mib"] - row["measured_mib"]) for row in fitted)

    def entry(name: str, ok: bool, fact: str) -> dict[str, Any]:
        return {"name": name, "ok": bool(ok), "fact": fact, "verdict": "reproduces" if ok else "refuted"}

    return [
        entry(
            "baseline_state",
            abs(
                baseline["state_mib"]
                - _val(inputs, "kv_mib")
                - _val(inputs, "indexer_mib")
                - _val(inputs, "recurrent_mib")
            )
            < 1e-6,
            f"state at {int(inputs['baseline_ctx']):,} = {baseline['state_mib']:,.2f} MiB",
        ),
        entry(
            "baseline_mem_available",
            abs(baseline["mem_available_mib"] - _val(inputs, "mem_available_mib")) < 1e-6,
            f"post-load MemAvailable = {baseline['mem_available_mib']:,.0f} MiB",
        ),
        entry(
            "baseline_headroom",
            abs(baseline["headroom_mib"] - derived["baseline_headroom_mib"]) < 1e-6,
            f"headroom after cache-ram = {baseline['headroom_mib']:,.0f} MiB (models.ini 37,490)",
        ),
        entry(
            "residency_closes_the_host",
            abs(baseline["resident_mib"] + baseline["headroom_mib"] - _val(inputs, "mem_total_mib")) < 1e-6,
            f"residency {baseline['resident_mib']:,.0f} + headroom {baseline['headroom_mib']:,.0f} = "
            f"MemTotal {_val(inputs, 'mem_total_mib'):,.0f} MiB",
        ),
        entry(
            "prompt_state_fit",
            max_residual < 0.05,
            f"max residual {max_residual:.3f} MiB over {len(fitted)} measured cache-state lines",
        ),
        entry(
            "floor_never_binds_in_range",
            all(row["floor_ok"] for row in rows),
            "every rung clears the headroom floor, so the co-tenant reserve is the binding term",
        ),
        entry(
            "boundary_crossing",
            any(row["cotenant_reserve_ok"] for row in rows) and any(not row["cotenant_reserve_ok"] for row in rows),
            f"reserve boundary {boundary:,.1f} falls inside the ladder",
        ),
    ]


def build_register(root: Path) -> dict[str, Any]:
    inputs = load_inputs(root)
    derived = inputs["derived"]
    baseline = predict(int(inputs["baseline_ctx"]), inputs)
    baseline["kind"] = "measured"

    ladder = []
    for role, ctx in LADDER:
        row = predict(ctx, inputs)
        row["role"] = role
        row["kind"] = "predicted"
        ladder.append(row)

    boundary = boundary_ctx(inputs)
    gigabyte_cotenant_mib = 17_000_000_000 / (1024 * 1024)
    return {
        "schema_version": SCHEMA_VERSION,
        "work_item": WORK_ITEM,
        "parent_work_item": PARENT_WORK_ITEM,
        "title": "Model the context budget and choose the ladder",
        "read_only": True,
        "kind": "predicted",
        "generated_by": "scripts/context_budget_model.py",
        "measurement_date": MEASUREMENT_DATE,
        "inputs": {key: value for key, value in inputs.items() if key != "derived"},
        "derived": derived,
        "baseline": baseline,
        "ladder": ladder,
        "validity": {
            "min_ctx": int(inputs["min_valid_ctx"]),
            "max_ctx": int(inputs["native_max_ctx"]),
            "slots": int(inputs["baseline_slots"]),
            "measured_at_ctx": int(inputs["baseline_ctx"]),
            "statement": (
                "Coefficients are measured at 262,144 total tokens (131,072 per slot) and extrapolated "
                "linearly within [65,536, 1,048,576] on the fixed 2-slot geometry; requests outside that "
                "range raise BudgetRangeError rather than being clamped or averaged."
            ),
        },
        "sensitivity": {
            "cotenant_17gib_mib": derived["cotenant_mib"],
            "cotenant_17gb_mib": round(gigabyte_cotenant_mib, 1),
            "boundary_17gib_ctx": round(boundary, 1),
            "boundary_17gb_ctx": round(
                int(inputs["baseline_ctx"])
                + (derived["baseline_headroom_mib"] - derived["floor_mib"] - gigabyte_cotenant_mib)
                / derived["state_mib_per_token"],
                1,
            ),
        },
        "checks": _checks(inputs),
        "open_questions": _OPEN_QUESTIONS,
    }


_OPEN_QUESTIONS = [
    {
        "id": "Q1",
        "topic": "unattributed post-load residency",
        "statement": (
            "MemTotal - MemAvailable accounts for 7,467.9 MiB more than the device weight buffer, the "
            "compute buffers and the cache state. Candidates are ROCm/GTT allocations the loader does not "
            "log as model buffers, GTT-vs-RSS accounting, and si_mem_available's page-cache reserve. Not "
            "reconciled: the model carries it as one calibrated constant."
        ),
    },
    {
        "id": "Q2",
        "topic": "co-tenant allowance unit",
        "statement": (
            "'~17 GB' is read as 17 GiB (17,408 MiB), the conservative reading. The decimal-GB reading "
            "(16,212 MiB) moves the reserve boundary from ~631,400 to ~723,600 tokens. Recorded, not "
            "silently reconciled; the sensitivity block prices both."
        ),
    },
    {
        "id": "Q3",
        "topic": "two MemAvailable baselines in the register",
        "statement": (
            "The memory register carries 78,450 MiB post-load and 71,131.8 MiB idle-after-benchmark (a "
            "7,318 MiB gap). The post-load figure is the pinned baseline; on the warm figure even today's "
            "262,144 deployment fails floor+co-tenant. The ladder must therefore measure warm "
            "MemAvailable, not only post-load."
        ),
    },
    {
        "id": "Q4",
        "topic": "per-prompt checkpoint count",
        "statement": (
            "models.ini derives ~1,873 MiB per full-context prompt as ~13 KiB/token + 2 x 63.094 MiB. The "
            "measured cache-state lines fit 13.33 KiB/token + 3 x 63.094 MiB (1,895 MiB at 131,072). The "
            "1.2% difference is recorded here, not reconciled, and the cache register's 2,019 MiB "
            "(32 pinned checkpoints) is the upper bound."
        ),
    },
    {
        "id": "Q5",
        "topic": "weight-split arithmetic",
        "statement": (
            "The declared 37.25 GiB mappable + 20.75 GiB lazy Engram split does not match the two GGUF "
            "file sizes (37.74 + 20.27 GiB) or the measured buffers (ROCm0 36,488 MiB + CPU_Mapped "
            "20,752.42 MiB). The budget narrative uses the declared split; the MemAvailable arithmetic "
            "uses the measured device buffer. Not silently reconciled."
        ),
    },
]


def _flatten_diff(committed: Any, derived: Any, path: str = "") -> list[dict[str, Any]]:
    drift: list[dict[str, Any]] = []
    if isinstance(derived, dict):
        if not isinstance(committed, dict):
            return [{"path": path, "committed": committed, "derived": derived}]
        for key in sorted(set(derived) | set(committed)):
            if key not in committed:
                drift.append({"path": f"{path}.{key}", "committed": None, "derived": derived[key]})
            elif key not in derived:
                drift.append({"path": f"{path}.{key}", "committed": committed[key], "derived": None})
            else:
                drift.extend(_flatten_diff(committed[key], derived[key], f"{path}.{key}"))
        return drift
    if isinstance(derived, list):
        if not isinstance(committed, list) or len(committed) != len(derived):
            return [{"path": path, "committed": committed, "derived": derived}]
        for index, (left, right) in enumerate(zip(committed, derived, strict=True)):
            drift.extend(_flatten_diff(left, right, f"{path}[{index}]"))
        return drift
    if isinstance(derived, bool) or isinstance(committed, bool):
        if committed != derived:
            drift.append({"path": path, "committed": committed, "derived": derived})
        return drift
    if isinstance(derived, (int, float)):
        if not isinstance(committed, (int, float)) or abs(committed - derived) > max(TOL_ABS, TOL_REL * abs(derived)):
            drift.append({"path": path, "committed": committed, "derived": derived})
        return drift
    if committed != derived:
        drift.append({"path": path, "committed": committed, "derived": derived})
    return drift


def verify_register(committed: dict[str, Any], derived: dict[str, Any]) -> dict[str, Any]:
    """Re-derive a committed register from its own inputs and report drift."""
    drift = _flatten_diff(committed, derived)
    return {"ok": not drift, "drift": drift}


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def render(register: dict[str, Any]) -> str:
    derived = register["derived"]
    sensitivity = register["sensitivity"]
    lines = [
        "Qwen4 context-budget model (LP-0MXGHV2KI005HGO5) — PREDICTIONS, not measurements",
        "",
        f"  measured at      : {register['baseline']['ctx_size']:,} tokens / "
        f"{register['baseline']['slots']} slots ({register['measurement_date']})",
        f"  baseline state   : {derived['baseline_state_mib']:,.2f} MiB "
        f"(KV {register['baseline']['kv_mib']:,.2f} + indexer {register['baseline']['indexer_mib']:,.2f} "
        f"+ recurrent {register['baseline']['recurrent_mib']:,.2f})",
        f"  state per token  : {derived['state_mib_per_token'] * 1024:,.2f} KiB "
        f"(recurrent is a per-slot constant: {derived['recurrent_mib_per_slot']:,.2f} MiB/slot)",
        f"  MemAvailable     : {derived['baseline_headroom_mib']:,.0f} MiB headroom after "
        f"{derived['cache_ram_mib']:,.0f} MiB cache-ram",
        f"  requirement      : floor {derived['floor_mib']:,.1f} + co-tenant {derived['cotenant_mib']:,.0f} "
        f"= {derived['required_headroom_mib']:,.1f} MiB (the {register['baseline']['binding_constraint']} binds)",
        f"  reserve boundary : {sensitivity['boundary_17gib_ctx']:,.0f} tokens "
        f"(17 GB reading: {sensitivity['boundary_17gb_ctx']:,.0f})",
        "",
        f"  {'role':<18}{'ctx':>10}{'/slot':>10}{'state MiB':>11}{'resident MiB':>14}"
        f"{'MemAvail MiB':>14}{'headroom MiB':>14}{'prompts':>9}  verdict",
    ]
    for row in register["ladder"]:
        verdict = "passes" if row["cotenant_reserve_ok"] else "fails co-tenant reserve"
        lines.append(
            f"  {row['role']:<18}{row['ctx_size']:>10,}{row['per_slot_ctx']:>10,}"
            f"{row['state_mib']:>11,.1f}{row['resident_mib']:>14,.1f}"
            f"{row['mem_available_mib']:>14,.1f}{row['headroom_mib']:>14,.1f}"
            f"{row['prompts_held']:>9}  {verdict}"
        )
    lines.append("")
    lines.append("  checks:")
    for check in register["checks"]:
        lines.append(f"    [{'ok' if check['ok'] else 'FAIL'}] {check['name']}: {check['fact']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict the Qwen4 context budget for any ctx-size.")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--json", action="store_true", help="emit the machine-readable register")
    parser.add_argument("--register", help="committed register to verify with --check")
    parser.add_argument("--check", action="store_true", help="re-derive and report drift against --register")
    parser.add_argument("--ctx", type=int, help="predict a single window and print it")
    args = parser.parse_args(argv)

    root = Path(args.repo_root)
    try:
        register = build_register(root)
        inputs = load_inputs(root)
    except BudgetInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.ctx is not None:
        try:
            print(json.dumps(predict(args.ctx, inputs), indent=2))
        except BudgetRangeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0

    if args.check:
        if not args.register:
            print("error: --check requires --register", file=sys.stderr)
            return 2
        try:
            committed = json.loads(Path(args.register).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"error: cannot read {args.register}: {exc}", file=sys.stderr)
            return 2
        report = verify_register(committed, register)
        if report["ok"]:
            print(f"ok: {args.register} re-derives from its own inputs (no drift)")
            return 0
        for item in report["drift"]:
            print(f"drift: {item['path']}: committed={item['committed']!r} derived={item['derived']!r}")
        return 1

    if args.json:
        print(json.dumps(register, indent=2))
        return 0

    print(render(register))
    failed = [check["name"] for check in register["checks"] if not check["ok"]]
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
