#!/usr/bin/env python3
"""Fidelity checks for the Qwen4 validation record (LP-0MXFC2BIF002GNC1).

The record's value is that its numbers stay attached to the artefacts that
produced them, and that the derived cache sizing is arithmetic, not prose. This
module makes those promises executable:

1. **Controlled A/B ratios recompute** from the committed benchmark JSONs and
   appear in the document (decode, prefill and first-byte deltas).
2. **The cache re-derivation recomputes** from the committed
   `prompt_cache_analysis.py --recommend` output: the shipped 40,960 MiB, the
   checkpoint-bound per-prompt term and the host-floor arithmetic.
3. **Occupancy and eviction figures are the measured ones** (peak prompts,
   cache peak, zero evictions).
4. **The quality smoke set passes for both models** and the record says so.
5. **The monitoring window correction is present** in both the record and
   `monitoring/llama_memory_alerts.yaml`, so the 38 GiB load transient cannot
   silently re-arm a load-time page.
6. **Memory figures match the committed sampler register.**

No model, GPU or live log is needed: the committed artefacts are the record.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = REPO_ROOT / "docs" / "dev" / "measurements"
RECORD = REPO_ROOT / "docs" / "dev" / "qwen4-validation-LP-0MXFC2BIF002GNC1.md"


def _load(name: str) -> dict:
    return json.loads((MEASUREMENTS / name).read_text())


@pytest.fixture(scope="module")
def record() -> str:
    return RECORD.read_text()


def _ratio(a: float, b: float) -> str:
    return f"{a / b:.2f}×"


def test_record_and_artefacts_exist(record):
    assert RECORD.exists()
    for name in (
        "qwen4-validation-benchmark-standard.json",
        "qwen4-validation-benchmark-large.json",
        "qwen36-validation-benchmark-standard.json",
        "qwen36-validation-benchmark-large.json",
        "qwen4-validation-quality-smoke.json",
        "qwen36-validation-quality-smoke.json",
        "qwen4-cache-analysis-2026-12-09.json",
        "qwen4-validation-memory-2026-12-09.json",
        "llama-server.qwen4-cache-probe-2026-12-09.log",
    ):
        assert (MEASUREMENTS / name).exists(), f"missing artefact {name}"


def test_short_prompt_ab_ratios_recompute(record):
    """Decode and TTFT ratios in the record come from the committed runs."""
    q4 = _load("qwen4-validation-benchmark-standard.json")["summary"]
    q36 = _load("qwen36-validation-benchmark-standard.json")["summary"]
    assert q4["ttft_source"] == q36["ttft_source"] == "stream"

    decode_ratio = _ratio(q4["avg_tokens_per_second"], q36["avg_tokens_per_second"])
    ttft_ratio = _ratio(
        q4["avg_time_to_first_token_seconds"],
        q36["avg_time_to_first_token_seconds"],
    )
    assert decode_ratio in record, f"decode ratio {decode_ratio} not in record"
    assert ttft_ratio in record, f"TTFT ratio {ttft_ratio} not in record"


def test_large_prompt_ttft_ratios_recompute(record):
    """The three large-prompt first-byte deltas are reproducible."""
    q4 = _load("qwen4-validation-benchmark-large.json")["requests"]
    q36 = _load("qwen36-validation-benchmark-large.json")["requests"]
    assert len(q4) == len(q36) == 3
    for a, b in zip(q4, q36):
        # Same fixture, same completion length: only the model differs.
        assert a["completion_tokens"] == b["completion_tokens"]
        ratio = _ratio(a["time_to_first_token_seconds"], b["time_to_first_token_seconds"])
        assert ratio in record, f"large-prompt TTFT ratio {ratio} not in record"


def test_cache_derivation_reproduces_shipped_value(record):
    """The re-run recommendation is the deployed 40,960 MiB, by construction."""
    analysis = _load("qwen4-cache-analysis-2026-12-09.json")
    rec = analysis["recommendation"]
    summary = analysis["summary"]

    # Checkpoint-bound per-prompt term comes from the engine's measured lines.
    assert summary["checkpoint_size_mib"] == 63.094
    assert summary["checkpoints_per_slot_max"] == 32
    per_prompt = round(32 * 63.094, 1)
    assert rec["per_prompt_state_mib"] == per_prompt == 2019.0
    assert rec["per_prompt_source"] == "checkpoint_overhead"

    # Derivation: per_prompt x target x margin, rounded up to whole GiB.
    raw = per_prompt * rec["target_prompts"] * rec["margin"]
    assert rec["raw_cache_mib"] == pytest.approx(raw, abs=0.1)
    expected_cache = -(-int(raw) // 1024) * 1024  # ceil to GiB
    assert rec["recommended_cache_ram_mib"] == expected_cache == 40960

    # Host floor arithmetic.
    assert rec["mem_available_floor_fraction"] == 0.12
    assert rec["mem_available_floor_mib"] == pytest.approx(0.12 * 127436, abs=0.1)
    assert rec["projected_free_after_cache_mib"] == pytest.approx(78450 - 40960, abs=0.1)
    assert rec["headroom_safe"] is True

    for rendered in ("40,960", "2,019.0", "15,292", "37,490"):
        assert rendered in record, f"{rendered} missing from the record"


def test_occupancy_and_eviction_are_measured(record):
    """No eviction at the derived cap; peak occupancy is the measured one."""
    summary = _load("qwen4-cache-analysis-2026-12-09.json")["summary"]
    assert summary["evictions"] == 0
    assert summary["cache_states"] > 0
    assert summary["cache_peak_mib"] == 4378.1
    assert summary["cache_prompts_max"] == 12
    assert summary["cache_limit_mib"] == 40960.0
    assert "4,378.1" in record
    assert "12" in record
    assert "Evictions observed" in record


def test_quality_smoke_passes_on_both_models(record):
    """No quality regression: both smoke artefacts are a clean sweep."""
    for name in (
        "qwen4-validation-quality-smoke.json",
        "qwen36-validation-quality-smoke.json",
    ):
        data = _load(name)
        assert data["summary"]["failed"] == 0
        assert data["summary"]["passed"] == data["summary"]["total"] == 7
        assert all(r["passed"] for r in data["results"])
        assert data["config"]["thinking"] == "disabled"
    assert "7 / 7" in record


def test_monitoring_window_covers_the_load_transient(record):
    """Both RSS rules must outlast the measured 38 GiB load high-water."""
    memory = _load("qwen4-validation-memory-2026-12-09.json")
    assert memory["qwen4_live_server"]["vmhwm_gib"] == 38.0
    assert "38.0 GiB" in record

    alerts = yaml.safe_load((REPO_ROOT / "monitoring" / "llama_memory_alerts.yaml").read_text())
    rules = {
        rule["alert"]: rule
        for group in alerts["groups"]
        for rule in group["rules"]
    }
    for name in ("LlamaMemoryHighWarning", "LlamaMemoryHighCritical"):
        assert rules[name]["for"] == "10m", f"{name} window must survive a load"
    assert "10 minutes" in record


def test_memory_register_matches_the_documented_figures(record):
    """Steady RSS, GTT and the sampler peak are the committed measurements."""
    memory = _load("qwen4-validation-memory-2026-12-09.json")
    live = memory["qwen4_live_server"]
    assert live["vmhwm_gib"] == 38.0
    assert live["vmrss_gib"] == pytest.approx(4.79, abs=0.01)
    assert live["gtt_resident_mib"] == pytest.approx(45570.8, abs=0.1)
    assert live["benchmark_sweep"]["rss_mib_peak"] == pytest.approx(7697.6, abs=0.1)
    # The document quotes the same figures (UK-formatted).
    assert "38.0 GiB" in record
    assert "4.8 GiB" in record
    assert "44.5 GiB" in record
    assert "7.7 GiB" in record
