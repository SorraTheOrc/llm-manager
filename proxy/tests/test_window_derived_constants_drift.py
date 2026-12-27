#!/usr/bin/env python3
"""Drift guard: every constant derived from the model context window agrees.

Work item LP-0MXGHV5TT0045D1W (child 5 of LP-0MXFC2R2Q001QFV1). Raising
``models.ini`` ``[Qwen] ctx-size`` alone is not enough: nothing derives
``proxy/config.yaml``'s ``local_model_ctx_size`` from ``models.ini`` at startup
(``config_merge.py`` only hashes the preset), so a half-applied window change
leaves the router clamping on the old window and silently diverting long
prompts to a remote provider.

This guard therefore reads the window from ``models.ini`` — the source of truth
an operator edits — and checks every surface that is a function of it:

* ``proxy/config.yaml`` ``local_model_ctx_size`` (same number, both directions);
* the routing clamp ``ctx_size // slots - 4096`` (``provider.py``'s function,
  not a copied literal);
* the warm/cold routing band: the economic ceiling is the ratio applied to the
  window, the physical clamp caps it, and the band stays non-empty;
* the compaction trigger ``ratio x effective_per_slot_threshold``;
* the slot-persistence cap (``session_slot_max_prompt_tokens``), which must
  never fall below the routing cap it mirrors;
* the monitoring thresholds, checked against the *measured* GTT, RSS and
  ``MemAvailable`` from the committed context-ladder record;
* the measurement record itself, so the preset and the evidence cannot drift.

Deliberately excluded: ``docs/dev/context-budget.thresholds.json`` is the
pi-session *startup context surface* budget in bytes (measured by the
framework's context-audit skill, enforced by ``.githooks/pre-push``), not a
model-window constant. The final test pins that distinction so a future window
change is not silently expected to touch it.
"""

from __future__ import annotations

import configparser
import io
import json
import sys
import tokenize
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy.compaction import compaction_trigger_tokens  # noqa: E402
from proxy.provider import (  # noqa: E402
    _LOCAL_ROUTING_OUTPUT_HEADROOM,
    _effective_large_context_thresholds,
    effective_per_slot_threshold,
    validate_local_routing_config,
)

MODELS_INI = REPO_ROOT / "models.ini"
PROXY_CONFIG = REPO_ROOT / "proxy" / "config.yaml"
MEASUREMENT_RECORD = (
    REPO_ROOT / "docs" / "dev" / "ctx-ladder-measurement-LP-0MXGHV4620098YTL.json"
)
THRESHOLDS_JSON = REPO_ROOT / "docs" / "dev" / "context-budget.thresholds.json"
LLAMA_ALERTS = REPO_ROOT / "monitoring" / "llama_memory_alerts.yaml"
HOST_ALERTS = REPO_ROOT / "monitoring" / "host_memory_alerts.yaml"

#: The live geometry is the 4-slot pool at the adopted 655,360 window
#: (LP-0MXXWGOKK004NA6U; it was 2 at the window raise, q8_0 K/V).
EXPECTED_SLOTS = 4
#: Rounding tolerance for the economic ceiling: the configured absolute is the
#: ratio's product rounded down to a clean thousand.
CEILING_ROUNDING_TOKENS = 1000


def preset_ctx_size() -> int:
    """The window an operator reads from the live preset."""
    parser = configparser.ConfigParser(interpolation=None)
    with open(MODELS_INI, encoding="utf-8") as fh:
        parser.read_file(fh)
    assert "Qwen" in parser.sections(), "models.ini has no [Qwen] section"
    return int(parser["Qwen"]["ctx-size"])


def proxy_config() -> dict:
    """The live proxy configuration."""
    return yaml.safe_load(PROXY_CONFIG.read_text(encoding="utf-8"))


def server_cfg() -> dict:
    """The ``server`` block of the live proxy configuration."""
    return proxy_config()["server"]


def measurement_record() -> dict:
    """The committed context-ladder measurement record."""
    return json.loads(MEASUREMENT_RECORD.read_text(encoding="utf-8"))


def adopted_rung() -> dict:
    """The measured ladder rung the record adopted."""
    record = measurement_record()
    adopted = record["adoption"]["ctx_size"]
    return next(r for r in record["ladder"] if r["ctx_size"] == adopted)


def alert_rules(path: Path) -> list[dict]:
    """Every rule in a Prometheus rule file."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [rule for group in doc["groups"] for rule in group["rules"]]


def rule_by_name(path: Path, name: str) -> dict:
    """The rule called *name* in *path*."""
    for rule in alert_rules(path):
        if rule.get("alert") == name:
            return rule
    raise AssertionError(f"{path.name} has no alert rule {name}")


# --- the window itself ----------------------------------------------------


def test_proxy_window_matches_the_preset() -> None:
    """config.yaml must serve the window models.ini serves, in both directions."""
    ctx = preset_ctx_size()
    cfg = server_cfg()

    assert cfg["local_model_ctx_size"] == ctx, (
        "proxy/config.yaml local_model_ctx_size "
        f"({cfg['local_model_ctx_size']}) disagrees with models.ini "
        f"[Qwen] ctx-size ({ctx}): nothing derives one from the other at "
        "startup, so routing would clamp on the stale window"
    )


def test_slot_geometry_is_the_fixed_four_slot_pool() -> None:
    """The derived constants below assume the 4-slot pool."""
    assert server_cfg()["session_slot_pool_size"] == EXPECTED_SLOTS


def test_routing_clamp_follows_the_window() -> None:
    """The clamp is the documented formula run through the real function."""
    ctx = preset_ctx_size()
    slots = server_cfg()["session_slot_pool_size"]
    expected = ctx // slots - _LOCAL_ROUTING_OUTPUT_HEADROOM

    assert effective_per_slot_threshold(ctx, slots) == expected
    assert expected == 159_744, "documented clamp at the adopted window, 4 slots"


def test_warm_threshold_is_capped_by_the_physical_clamp_at_four_slots() -> None:
    """The configured warm absolute stays the ceiling; the clamp binds at 4 slots."""
    cfg = proxy_config()
    srv = cfg["server"]
    ctx = preset_ctx_size()
    slots = srv["session_slot_pool_size"]
    clamp = effective_per_slot_threshold(ctx, slots)
    product = srv["local_large_context_economic_ceiling_ratio"] * ctx
    warm = srv["local_large_context_warm_cache_threshold"]
    _, effective_warm = _effective_large_context_thresholds(cfg)

    assert warm <= product + CEILING_ROUNDING_TOKENS, (
        "the configured warm cap exceeds the economic ceiling the ratio "
        f"produces ({product:.0f}); startup would warn that the ceiling "
        "shadows it"
    )
    assert warm > product - CEILING_ROUNDING_TOKENS, (
        "the warm cap is below the ceiling the ratio produces, so the window "
        "raise did not reach the routing threshold"
    )
    assert clamp < warm, "the physical clamp binds at the 4-slot geometry"
    assert effective_warm == clamp


def test_routing_band_resolves_to_the_derived_values() -> None:
    """cold < warm <= clamp, resolved through the production code path."""
    cfg = proxy_config()
    srv = cfg["server"]
    cold, warm = _effective_large_context_thresholds(cfg)
    clamp = effective_per_slot_threshold(
        preset_ctx_size(), srv["session_slot_pool_size"]
    )

    assert cold == srv["local_large_context_cold_cache_threshold"]
    # At 4 slots the physical clamp is the binding term; the configured
    # warm absolute (300,000) stays an upper bound.
    assert warm == clamp
    assert 0 < cold < warm <= clamp, (
        "the (cold, warm] band must stay non-empty below the physical clamp"
    )


def test_startup_validation_reports_no_inconsistency() -> None:
    """The shipped config passes the router's own consistency check."""
    assert validate_local_routing_config(proxy_config()) == []


# --- compaction -----------------------------------------------------------


def test_compaction_trigger_is_derived_from_the_new_clamp() -> None:
    """Compaction keeps its formula; only its window input moved."""
    cfg = proxy_config()
    ctx = preset_ctx_size()
    slots = cfg["server"]["session_slot_pool_size"]
    clamp = effective_per_slot_threshold(ctx, slots)

    enabled = json.loads(json.dumps(cfg))
    enabled["server"]["compaction_trigger_ratio"] = 0.7
    trigger = compaction_trigger_tokens("fast", enabled)

    assert trigger == round(0.7 * clamp)
    assert trigger == 111_821, "documented trigger at the adopted 4-slot geometry"
    # Shipped config disables compaction; that must not hide the derivation.
    assert compaction_trigger_tokens("fast", cfg) == 0


# --- slot persistence -----------------------------------------------------


def test_slot_persistence_cap_is_derived_not_pinned() -> None:
    """Persistence follows the routing cap, so it must not lag the window."""
    srv = server_cfg()
    ctx = preset_ctx_size()
    clamp = effective_per_slot_threshold(ctx, srv["session_slot_pool_size"])

    assert srv["session_slot_max_prompt_tokens"] == 0, (
        "a pinned persistence cap does not follow the window; 0 derives it "
        "from the routing cap (provider.compute_hard_routing_cap)"
    )
    assert clamp > 0


@pytest.mark.parametrize(
    "module",
    ["provider.py", "session.py", "compaction.py"],
)
def test_live_path_has_no_hardcoded_per_slot_window(module: str) -> None:
    """No stale per-slot literal survives on the live routing path.

    The old window's per-slot values (131,072 / 126,976) may appear in
    explanatory comments and docstrings — they explain history — but a live
    code path that hard-codes one would clamp against a window the preset no
    longer serves.
    """
    source = (REPO_ROOT / "proxy" / "proxy" / module).read_text(encoding="utf-8")
    code_tokens = [
        token.string
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type
        not in (tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE)
    ]
    code = "\n".join(code_tokens)

    for stale in ("262144", "131072", "126976"):
        assert stale not in code, (
            f"{module} hard-codes the pre-raise window value {stale} on a live "
            "code path; derive it from the configured ctx-size instead"
        )


# --- monitoring -----------------------------------------------------------


def test_host_gtt_thresholds_still_clear_the_measured_residency() -> None:
    """The measured GTT at the adopted window stays under the warning."""
    rung = adopted_rung()
    gtt = rung["gtt_used_mib"]
    mem_total = record_inputs_mem_total()

    assert gtt / mem_total < 0.50, (
        f"measured GTT {gtt:.1f} MiB is already at the 50 % warning of "
        f"MemTotal {mem_total:.0f} MiB — re-size the host rule before shipping"
    )
    assert rule_by_name(HOST_ALERTS, "GpuGttVsHostRamHighWarning")["expr"]
    assert "0.50" in rule_by_name(HOST_ALERTS, "GpuGttVsHostRamHighWarning")["expr"]
    assert (
        "0.65"
        in rule_by_name(HOST_ALERTS, "GpuGttVsHostRamHighCritical")["expr"]
    )


def test_host_memavailable_floor_matches_the_measured_headroom() -> None:
    """Warm MemAvailable at the adopted window clears the 12 % floor widely."""
    rung = adopted_rung()
    mem_total = record_inputs_mem_total()
    floor_fraction = 0.12
    floor = floor_fraction * mem_total

    assert rung["mem_available_warm_mib"] > 4 * floor, (
        "measured warm MemAvailable is close to the host-pressure floor: the "
        "adopted window leaves less headroom than the rule assumes"
    )
    assert "0.12" in rule_by_name(
        HOST_ALERTS, "HostMemoryAvailableLowWarning"
    )["expr"]


def test_llama_rss_budget_is_not_window_derived() -> None:
    """RSS models mapped weight pages, so the window must not move it."""
    rung = adopted_rung()
    rule = rule_by_name(LLAMA_ALERTS, "LlamaMemoryHighWarning")
    budget_mib = 42 * 1024

    assert "42 * 1024 * 1024 * 1024" in rule["expr"]
    assert rung["rss_steady_mib"] < 0.75 * budget_mib, (
        "steady-state RSS at the adopted window already exceeds the warning "
        "budget, which would mean the mmap/lazy path is holding pages"
    )
    assert rung["rss_high_water_mib"] < budget_mib, (
        "load high-water RSS exceeds the resident-weight budget"
    )


# --- the evidence ---------------------------------------------------------


def test_preset_matches_the_measurement_record() -> None:
    """The window and cache the preset serves are the measured adoption."""
    record = measurement_record()
    parser = configparser.ConfigParser(interpolation=None)
    with open(MODELS_INI, encoding="utf-8") as fh:
        parser.read_file(fh)
    qwen = parser["Qwen"]

    assert int(qwen["ctx-size"]) == record["adoption"]["ctx_size"]
    assert int(qwen["cache-ram"]) == record["host_geometry"]["cache_ram_mib"]
    # The ladder record was measured at the 2-slot geometry; pin it to the
    # geometry it recorded, not the live slot count that moved later.
    record_slots = record["host_geometry"]["slots"]
    assert record["adoption"]["per_slot_ctx"] == int(qwen["ctx-size"]) // record_slots


def test_agent_context_budget_is_not_a_window_constant() -> None:
    """The thresholds JSON sizes agent docs in bytes, not model tokens."""
    budget = json.loads(THRESHOLDS_JSON.read_text(encoding="utf-8"))

    assert set(budget) == {"global_agents", "project_agents", "skills_prose", "total"}
    for value in budget.values():
        assert isinstance(value, int)
        # Byte budgets are thousands, not the hundreds of thousands a token
        # window would be; a window-sized number here means the file was
        # repurposed and the pre-push context gate no longer measures what it
        # claims.
        assert value < 100_000, (
            f"{value} in the agent context budget looks like a token window, "
            "not a byte budget — this file is not a model-window surface"
        )


def record_inputs_mem_total() -> float:
    """``MemTotal`` as recorded by the ladder's rung measurements."""
    rungs = measurement_record()["records"]
    totals = {round(r["memory"]["mem_total_mib"], 1) for r in rungs}
    assert len(totals) == 1, f"MemTotal changed across rungs: {totals}"
    return totals.pop()


if __name__ == "__main__":  # pragma: no cover - convenience for operators
    raise SystemExit(pytest.main([__file__, "-v"]))
