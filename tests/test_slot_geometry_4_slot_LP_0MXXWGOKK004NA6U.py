#!/usr/bin/env python3
"""Derived geometry at the 4-slot, 655,360-token configuration.

LP-0MXXWGOKK004NA6U changes one knob — ``server.session_slot_pool_size``
2 -> 4 — and leaves the total window and every threshold/queue knob
unchanged. These tests pin the *derived* geometry the proxy actually computes:

* per-slot context  655,360 // 4 = 163,840
* routing clamp     163,840 - 4,096 = 159,744
* effective warm    min(physical clamp, economic ceiling, absolute) = 159,744
                    (the physical clamp binds at 4 slots; the configured
                    absolute stays 300,000 as the upper bound)
* tenancy bound     the slot count (4) because ``local_session_tenants`` is
                    deliberately absent from ``proxy/config.yaml``
* compaction        ``ratio x effective_per_slot_threshold`` = 0.7 x 159,744

They also fail if a current-geometry surface regresses to the retired 2-slot
numbers (327,680 per slot / 323,584 clamp).
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

import sys

sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy.compaction import compaction_trigger_tokens  # noqa: E402
from proxy.provider import (  # noqa: E402
    _effective_large_context_thresholds,
    _get_active_local_slots,
    effective_large_context_economic_ceiling,
    effective_per_slot_threshold,
    validate_local_routing_config,
)
from proxy.router_helpers import resolve_session_tenants  # noqa: E402
from proxy.virtual_slot_scheduler import geometry_summary  # noqa: E402

EXPECTED_SLOTS = 4
TOTAL_CTX = 655_360
PER_SLOT_CTX = 163_840
ROUTING_CLAMP = 159_744
COLD_THRESHOLD = 38_000
CONFIGURED_WARM_ABS = 300_000
ECONOMIC_CEILING_RATIO = 0.4578


@pytest.fixture(scope="module")
def config() -> dict:
    return yaml.safe_load((REPO_ROOT / "proxy" / "config.yaml").read_text(encoding="utf-8"))


def test_only_the_slot_count_moved(config) -> None:
    """AC1: session_slot_pool_size is 4; every other geometry knob is unchanged."""
    srv = config["server"]

    assert srv["session_slot_pool_size"] == EXPECTED_SLOTS
    assert srv["local_model_ctx_size"] == TOTAL_CTX
    assert srv["local_large_context_warm_cache_threshold"] == CONFIGURED_WARM_ABS
    assert srv["local_large_context_cold_cache_threshold"] == COLD_THRESHOLD
    assert srv["local_large_context_economic_ceiling_ratio"] == ECONOMIC_CEILING_RATIO
    # The tenancy bound must stay derived (absent) so it follows the pool.
    assert "local_session_tenants" not in srv


def test_derived_geometry_at_four_slots(config) -> None:
    """AC1: per-slot 163,840, clamp 159,744, effective warm 159,744."""
    assert _get_active_local_slots(config) == EXPECTED_SLOTS
    assert TOTAL_CTX // EXPECTED_SLOTS == PER_SLOT_CTX
    assert effective_per_slot_threshold(TOTAL_CTX, EXPECTED_SLOTS) == ROUTING_CLAMP

    cold, warm = _effective_large_context_thresholds(config)
    # The economic ceiling still resolves to the configured absolute (upper
    # bound), but the physical clamp binds at 4 slots.
    assert effective_large_context_economic_ceiling(config) == CONFIGURED_WARM_ABS
    assert cold == COLD_THRESHOLD
    assert warm == ROUTING_CLAMP
    assert cold < warm < CONFIGURED_WARM_ABS


def test_tenancy_bound_follows_the_slot_count(config) -> None:
    """Derived tenancy bound is 4 ("N tenants, N slots")."""
    assert resolve_session_tenants(config) == EXPECTED_SLOTS


def test_virtual_slot_geometry_summary_reports_four_slots(config) -> None:
    """The virtual-slot scheduler preserves the 4 x 163,840 geometry."""
    assert geometry_summary(config) == {
        "physical_slots": EXPECTED_SLOTS,
        "total_context_tokens": TOTAL_CTX,
        "per_slot_context_tokens": PER_SLOT_CTX,
    }


def test_compaction_trigger_uses_the_four_slot_clamp(config) -> None:
    """Compaction mirrors the routing clamp (ctx // slots - 4096)."""
    enabled = copy.deepcopy(config)
    enabled["server"]["compaction_trigger_ratio"] = 0.7

    assert compaction_trigger_tokens("fast", enabled) == round(0.7 * ROUTING_CLAMP)
    assert compaction_trigger_tokens("fast", config) == 0


def test_startup_validation_accepts_the_four_slot_config(config) -> None:
    """The 4-slot geometry clears the minimum routing threshold."""
    assert validate_local_routing_config(config) == []


@pytest.mark.parametrize(
    ("rel_path", "needles"),
    [
        (
            "proxy/README.md",
            ("4 slots", "163,840", "159,744"),
        ),
        (
            "docs/llama-router.md",
            ("4 slots", "159744"),
        ),
        (
            "models.ini",
            ("163,840", "159,744"),
        ),
        (
            "proxy/config.yaml",
            ("163,840", "159,744"),
        ),
    ],
)
def test_current_geometry_surfaces_state_the_four_slot_numbers(
    rel_path: str, needles: tuple[str, ...]
) -> None:
    """AC1/AC5: operator-facing geometry surfaces name the new numbers."""
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    for needle in needles:
        assert needle in text, f"{rel_path} does not state {needle!r}"


@pytest.mark.parametrize(
    "rel_path",
    ("proxy/README.md", "docs/llama-router.md", "models.ini", "proxy/config.yaml"),
)
def test_current_geometry_surfaces_do_not_claim_the_stale_two_slot_geometry(
    rel_path: str,
) -> None:
    """Stale current-tense 2-slot claims must be retired, not carried over."""
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    stale_phrases = (
        "split across 2 slots",
        "at the shipped 2 slots",
        "session_slot_pool_size stays 2",
        "session_slot_pool_size: 2 on",
        "i.e. 2)",
    )
    for phrase in stale_phrases:
        assert phrase not in text, f"{rel_path} still claims {phrase!r} as current"
