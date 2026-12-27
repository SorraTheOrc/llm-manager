"""
Tests for per-slot context-aware routing threshold clamping.

Regression for the misleading "maximum output token limit" truncation bug
(LP-0MSAZXXDY005AWA1): models.ini [global] ctx-size is ignored by llama.cpp
router (only [*] sections are the global preset), so the Qwen3 child ran
without --ctx-size and auto-sized per-slot context to 262144/slots (32-44K),
while routing thresholds (60000 cold / 100000 warm) assumed 65K per slot.
Oversized prompts were routed local and hit context exhaustion
(finish_reason=length), which pi surfaces as the misleading output-limit
error.

The fix clamps the effective routing thresholds to the actual per-slot
context so oversized prompts fall through to remote BEFORE hitting context
exhaustion.
"""
import pytest
from proxy.provider import (
    _effective_large_context_thresholds,
    _get_active_local_slots,
    _should_skip_local,
)


class TestGetActiveLocalSlots:
    def test_returns_pool_size_when_no_schedule(self):
        config = {"server": {"session_slot_pool_size": 6}}
        assert _get_active_local_slots(config) == 6

    def test_defaults_to_one(self):
        assert _get_active_local_slots({"server": {}}) == 1

    def test_flat_config(self):
        config = {"session_slot_pool_size": 4}
        assert _get_active_local_slots(config) == 4

    def test_ignores_legacy_slot_scheduler_attribute(self, monkeypatch):
        """Regression (LP-0MTZRM5HV0007S0V): the time-based slot scheduler
        was removed, so a lingering ``slot_scheduler`` attribute must not
        override the profile's static ``session_slot_pool_size``."""
        config = {"server": {"session_slot_pool_size": 6}}
        sched = type("S", (), {"get_active_slot": lambda self, now=None: 8})()
        import proxy.server as srv_mod

        monkeypatch.setattr(srv_mod, "slot_scheduler", sched, raising=False)
        assert _get_active_local_slots(config) == 6


class TestEffectiveLargeContextThresholds:
    """Effective cold/warm thresholds must clamp to the actual per-slot
    context so oversized prompts fall through to remote before hitting
    context exhaustion."""

    def test_no_ctx_size_keeps_configured_thresholds(self):
        """Without local_model_ctx_size, thresholds pass through unchanged."""
        config = {"server": {
            "local_large_context_cold_cache_threshold": 60000,
            "local_large_context_warm_cache_threshold": 100000,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        assert cold == 60000
        assert warm == 100000

    def test_ctx_size_8_slots_clamps_warm_to_per_slot(self):
        """With total ctx 262144 and 8 slots, per-slot = 32768. The warm
        threshold must be clamped below that (with output headroom) so a
        43K-token prompt is skipped instead of routed local."""
        config = {"server": {
            "local_large_context_cold_cache_threshold": 20000,
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 8,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        assert warm < 32768
        assert warm >= 28000  # headroom ~4K

    def test_ctx_size_6_slots_clamps_higher(self):
        """6 slots -> per-slot = 43690, so warm clamps higher than 8-slot."""
        config = {"server": {
            "local_large_context_cold_cache_threshold": 20000,
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 6,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        assert 32768 < warm <= 43690

    def test_skips_oversized_prompt_that_previously_truncated(self):
        """Repro of the observed failure: prompt 43,737 tokens, warm cache
        ratio 0.96. Previously (warm=100000) it was routed local and
        truncated at the 43,776-token slot. With clamped thresholds the
        oversized prompt must be skipped."""
        config = {"server": {
            "local_large_context_cold_cache_threshold": 60000,
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 8,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        from proxy.provider import update_cached_ratio
        update_cached_ratio("Qwen3", "sess_a", cached_tokens=96, prompt_tokens=100)
        phrase = "test message content for token estimation "
        body = {"messages": [{"role": "user", "content": phrase * 7300}]}  # ~43.7K tokens
        skip, _ = _should_skip_local(
            "Qwen3", "sess_a", body, cold, warm_cache_threshold=warm
        )
        assert skip is True


class TestColdWarmBandReachable:
    """The cached_ratio routing check (Check 2 in _should_skip_local) must be
    reachable: cold must stay BELOW the clamped warm threshold so the
    (cold, warm] band has non-zero width (LP-0MSI2M5BT004BCDP).

    LP-0MSAZXXDY005AWA1 clamped BOTH thresholds to the per-slot cap, so
    cold == warm collapsed the band and Check 2 became unreachable dead
    code. Only WARM (the hard capacity limit) is clamped now; COLD is the
    economic new-token threshold."""

    def _production_config(self):
        """Mirror the live proxy/config.yaml routing settings (fast-mode
        default profile; cold raised 30000→38000, LP-0MSOMVOPH004ATAK;
        ctx 262144 per operator supersede LP-0MSY0SDAS0031Y7F)."""
        return {"server": {
            "local_large_context_cold_cache_threshold": 38000,
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 3,
        }}

    def test_production_config_returns_cold_below_warm(self):
        """AC1: under the production config, cold < warm so the band exists.

        262144 ctx / 3 slots = 87381 per-slot, minus 4096 headroom =
        83285 cap. Cold (38000) must stay below the clamped warm (83285).
        """
        cold, warm = _effective_large_context_thresholds(self._production_config())
        assert cold == 38000
        assert warm == 83285
        assert cold < warm

    def test_only_warm_is_clamped_cold_passes_through(self):
        """COLD is an economic threshold and must NOT be clamped to the
        per-slot cap; only WARM (the hard capacity limit) is clamped."""
        config = {"server": {
            "local_large_context_cold_cache_threshold": 15000,
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 131072,
            "session_slot_pool_size": 3,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        assert cold == 15000  # untouched
        assert warm == 39594  # clamped to per-slot cap
        assert cold < warm

    def test_check2_warm_ratio_routes_local_in_band(self):
        """AC2: a request in the (cold, warm] band with a warm cache (high
        ratio) stays local — Check 2 computes new_tokens = estimated *
        (1 - ratio) <= cold."""
        config = self._production_config()
        cold, warm = _effective_large_context_thresholds(config)
        from proxy.provider import update_cached_ratio

        # In-band prompt (39K est, band (38000, 39594]) with 60% cached ->
        # 15.6K new tokens <= cold 38000, so routes local.
        update_cached_ratio("Qwen3", "band_sess", cached_tokens=60, prompt_tokens=100)
        body = {"messages": [{"role": "user", "content": "x " * 39000}]}  # ~39K est
        skip, _ = _should_skip_local(
            "Qwen3", "band_sess", body, cold, warm_cache_threshold=warm
        )
        assert skip is False

    def test_check2_cold_ratio_bypasses_in_band(self):
        """AC2: the same band request with a cold cache (ratio 0 -> all 39K
        tokens are new) bypasses local: new_tokens > cold."""
        config = self._production_config()
        cold, warm = _effective_large_context_thresholds(config)
        from proxy.provider import update_cached_ratio

        # Cold cache (ratio 0.0): unknown session defaults to conservative.
        body = {"messages": [{"role": "user", "content": "x " * 39000}]}  # ~39K est
        skip, _ = _should_skip_local(
            "Qwen3", "never_seen", body, cold, warm_cache_threshold=warm
        )
        assert skip is True

    def test_check2_warm_ratio_high_new_tokens_bypasses(self):
        """AC2: even with a warm cache, if the uncached (new) token count
        still exceeds cold, local is bypassed inside the band."""
        config = self._production_config()
        cold, warm = _effective_large_context_thresholds(config)
        from proxy.provider import update_cached_ratio

        # 39.5K estimate (in band), ratio 0.03 -> ~38.3K new tokens still
        # > cold 38000, so local is bypassed despite a warm-ish cache.
        update_cached_ratio("Qwen3", "band_sess2", cached_tokens=3, prompt_tokens=100)
        body = {"messages": [{"role": "user", "content": "x " * 39500}]}  # ~39.5K est
        skip, _ = _should_skip_local(
            "Qwen3", "band_sess2", body, cold, warm_cache_threshold=warm
        )
        assert skip is True

    def test_35k_cold_cache_now_routes_local(self):
        """AC3 (fast mode): a cold-cache prompt at ~35K tokens now routes
        local — below the raised cold threshold 38000 (was bypassed at
        30000, LP-0MSOMVOPH004ATAK)."""
        config = self._production_config()
        cold, warm = _effective_large_context_thresholds(config)
        # Cold cache: unknown session, ratio defaults to 0.0 (conservative).
        body = {"messages": [{"role": "user", "content": "x " * 35000}]}  # ~35K est
        skip, _ = _should_skip_local(
            "Qwen3", "never_seen", body, cold, warm_cache_threshold=warm
        )
        assert skip is False

    def test_45k_cold_cache_still_bypasses(self):
        """AC3 (fast mode): a cold-cache prompt at ~45K tokens still
        bypasses local — above the per-slot warm clamp 39594
        (context_too_large, physical capacity; AC2 of
        LP-0MSOMVOPH004ATAK)."""
        config = self._production_config()
        cold, warm = _effective_large_context_thresholds(config)
        body = {"messages": [{"role": "user", "content": "x " * 45000}]}  # ~45K est
        skip, _ = _should_skip_local(
            "Qwen3", "never_seen", body, cold, warm_cache_threshold=warm
        )
        assert skip is True


class TestCheapModeColdThreshold:
    """Cold-cache threshold for the CHEAP profile (LP-0MSOMVOPH004ATAK,
    reverted, then re-raised).

    Cheap mode runs 2 slots x 262144 (per-period ctx override), so the
    effective warm threshold resolves to min(100000, 262144//2 - 4096 =
    126976) = 100000. Post-deploy validation (LP-0MSRM54YO007YG0K AC6/AC7)
    showed the raised cheap cold 60000 breached the cheap queue guardrails on
    two consecutive nights, so it was reverted to 30000, then re-raised to
    38000 (LP-0MSY0V4ZO002ANPL). The safe-level investigation
    (LP-0MT50SMU1005ZAD6) pins cheap cold at 42000 (LP-0MT50WCCP000DU00):
    42K < warm 100000, < boot-transient clamp 61440, and < the do-not-raise
    boundary 46000 — the (42000, 100000] band never collapses (dead-code
    guard LP-0MSI2M5BT004BCDP). Fast/default stay at 38000 (cheap-only
    change).
    """

    def _cheap_config(self):
        """Mirror the live proxy/config-cheap.yaml routing settings (cold
        raised to 42000 per LP-0MT50WCCP000DU00; economic-bypass recovery
        flag per LP-0MU5A4QBR003YJM0)."""
        return {"server": {
            "local_large_context_cold_cache_threshold": 42000,
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 131072,
            "session_slot_pool_size": 2,
            "local_large_context_economic_bypass_serves_local": True,
        }}

    def test_cheap_cold_below_effective_warm(self):
        """AC1 (cheap mode): cold 42000 < effective warm.

        The cheap schedule entries carry ctx_size 262144, so the warm
        clamp resolves to min(100000, 262144//2 - 4096) = 100000. Cold
        42000 stays below it; the (42000, 100000] band is non-empty.
        """
        from proxy.provider import _effective_large_context_thresholds

        config = self._cheap_config()
        cold, warm = _effective_large_context_thresholds(config)
        # Static pool 2 @ 131072 → per-slot cap 61440; warm clamps to it.
        assert warm == 61440
        assert cold == 42000
        assert cold < warm

    def test_cheap_cold_below_production_effective_warm(self):
        """AC1 (cheap mode): cold 42000 < effective warm.

        The production cheap profile has local_model_ctx_size 262144 and 2
        slots (LP-0MTO8SZ8K0080RHT), so the warm clamp resolves to
        min(100000, 262144//2 - 4096) = 100000. Cold 42000 stays below it;
        the (42000, 100000] band is non-empty. No live scheduler is involved
        (slot_schedule removed, LP-0MTZRM5HV0007S0V).
        """
        from proxy.provider import _effective_large_context_thresholds

        config = {"server": {
            "local_large_context_cold_cache_threshold": 42000,
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 2,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        assert warm == 100000  # min(100000, 262144//2 - 4096)
        assert cold == 42000
        assert cold < warm

    def test_cheap_cold_below_boot_transient_clamp(self):
        """AC1 (cheap mode): cold 42000 stays below the boot-transient
        clamp 61440 (2x65536 before the catch-up restart,
        LP-0MSMZOAJW002UR2A) so the band never collapses even then."""
        from proxy.provider import effective_per_slot_threshold

        boot_transient_clamp = effective_per_slot_threshold(65536 * 2, 2)
        assert boot_transient_clamp == 61440
        assert 42000 < boot_transient_clamp

    def test_cheap_35k_cold_cache_now_routes_local(self):
        """AC3 (cheap mode): a cold-cache prompt at ~35K tokens routes
        local — below the raised cold 42000, 35K new tokens are under the
        threshold (recaptured band (42K, 100K]; 35K < 42K so it routes
        local, LP-0MT50WCCP000DU00)."""
        from proxy.provider import (
            _economic_bypass_serves_local,
            _effective_large_context_thresholds,
            _should_skip_local,
        )

        config = self._cheap_config()
        cold, warm = _effective_large_context_thresholds(config)
        body = {"messages": [{"role": "user", "content": "x " * 35000}]}  # ~35K est
        skip, _ = _should_skip_local(
            "Qwen3", "never_seen", body, cold, warm_cache_threshold=warm,
            economic_bypass_serves_local=_economic_bypass_serves_local(config),
        )
        assert skip is False

    def test_cheap_45k_economic_bypass_served_locally(self):
        """AC1 (cheap mode, LP-0MU5A4QBR003YJM0): a cold-cache prompt at
        ~45K tokens (above cold 42000, below warm 61440) is an economic
        bypass — with the cheap profile's recovery flag the request proceeds
        to local (skip=False) rather than falling back to a paid remote."""
        from proxy.provider import (
            _economic_bypass_serves_local,
            _effective_large_context_thresholds,
            _should_skip_local,
        )

        config = self._cheap_config()
        cold, warm = _effective_large_context_thresholds(config)
        body = {"messages": [{"role": "user", "content": "x " * 45000}]}  # ~45K est
        skip, reason = _should_skip_local(
            "Qwen3", "never_seen", body, cold, warm_cache_threshold=warm,
            economic_bypass_serves_local=_economic_bypass_serves_local(config),
        )
        assert skip is False
        assert reason is None

    def test_fast_45k_economic_bypass_still_skips(self):
        """AC2 (fast mode, LP-0MU5A4QBR003YJM0): the same ~45K economic
        bypass without the recovery flag (fast/default) still skips local
        (large_context_bypass) and falls back to remote for tail latency."""
        from proxy.provider import _effective_large_context_thresholds, _should_skip_local

        config = self._cheap_config()
        cold, warm = _effective_large_context_thresholds(config)
        body = {"messages": [{"role": "user", "content": "x " * 45000}]}  # ~45K est
        skip, reason = _should_skip_local(
            "Qwen3", "never_seen", body, cold, warm_cache_threshold=warm,
            economic_bypass_serves_local=False,
        )
        assert skip is True
        assert reason == "large_context_bypass"

    def test_cheap_110k_cold_cache_still_bypasses(self):
        """AC3 (both modes): a cold-cache prompt at ~110K tokens still
        bypasses — above the warm 61440 (context_too_large, physical
        capacity) with or without the recovery flag."""
        from proxy.provider import _effective_large_context_thresholds, _should_skip_local

        config = self._cheap_config()
        cold, warm = _effective_large_context_thresholds(config)
        body = {"messages": [{"role": "user", "content": "x " * 110000}]}  # ~110K est
        for flag in (True, False):
            skip, reason = _should_skip_local(
                "Qwen3", "never_seen", body, cold, warm_cache_threshold=warm,
                economic_bypass_serves_local=flag,
            )
            assert skip is True, f"physical capacity must bypass (flag={flag})"
            assert reason == "context_too_large"

    def test_cheap_cold_cache_band_served_locally(self):
        """AC1 (cheap mode): inside the (42000, 61440] band with a cold
        cache, a prompt whose new tokens exceed cold 42000 is recovered
        locally (skip=False) with the recovery flag; without it, it
        bypasses."""
        from proxy.provider import (
            _economic_bypass_serves_local,
            _effective_large_context_thresholds,
            _should_skip_local,
        )

        config = self._cheap_config()
        cold, warm = _effective_large_context_thresholds(config)
        # 43K is in (42000, 61440]; cold cache -> 43K new tokens > cold 42000
        body = {"messages": [{"role": "user", "content": "x " * 43000}]}  # ~43K est
        skip_cheap, reason_cheap = _should_skip_local(
            "Qwen3", "never_seen", body, cold, warm_cache_threshold=warm,
            economic_bypass_serves_local=_economic_bypass_serves_local(config),
        )
        assert skip_cheap is False
        assert reason_cheap is None
        skip_fast, reason_fast = _should_skip_local(
            "Qwen3", "never_seen", body, cold, warm_cache_threshold=warm,
            economic_bypass_serves_local=False,
        )
        assert skip_fast is True
        assert reason_fast == "large_context_bypass"


class TestGetActiveLocalCtxSize:
    """Per-period ctx_size resolution (LP-0MSLNK96T0018W4D)."""

    def test_falls_back_to_config(self):
        """No live scheduler → static local_model_ctx_size from config."""
        from proxy.provider import _get_active_local_ctx_size

        config = {"server": {"local_model_ctx_size": 131072}}
        assert _get_active_local_ctx_size(config) == 131072

    def test_flat_config(self):
        from proxy.provider import _get_active_local_ctx_size

        config = {"local_model_ctx_size": 262144}
        assert _get_active_local_ctx_size(config) == 262144

    def test_zero_when_unset(self):
        from proxy.provider import _get_active_local_ctx_size

        assert _get_active_local_ctx_size({"server": {}}) == 0

    def test_ignores_legacy_scheduler_ctx_override(self, monkeypatch):
        """Regression (LP-0MTZRM5HV0007S0V): a lingering scheduler providing
        a per-period ctx must be ignored — the static config wins."""
        from proxy.provider import _get_active_local_ctx_size

        config = {"server": {"local_model_ctx_size": 131072}}
        sched = type("S", (), {"get_active_ctx_size": lambda self, now=None: 262144})()
        import proxy.server as srv_mod

        monkeypatch.setattr(srv_mod, "slot_scheduler", sched, raising=False)
        assert _get_active_local_ctx_size(config) == 131072

    def test_scheduler_none_uses_config(self, monkeypatch):
        """No scheduler attribute → the static local_model_ctx_size applies."""
        from proxy.provider import _get_active_local_ctx_size

        config = {"server": {"local_model_ctx_size": 131072}}
        import proxy.server as srv_mod

        monkeypatch.setattr(srv_mod, "slot_scheduler", None, raising=False)
        assert _get_active_local_ctx_size(config) == 131072


class TestEffectiveLargeContextThresholdsPerMode:
    """Thresholds must use the active mode profile's static (ctx_size,
    slots) — the time-based slot scheduler was removed
    (LP-0MTZRM5HV0007S0V)."""

    def test_cheap_2slots_262144(self):
        """Cheap: 2 slots @ 262144 → per-slot cap 126,976."""
        from proxy.provider import _effective_large_context_thresholds

        config = {"server": {
            "local_large_context_cold_cache_threshold": 60000,
            "local_large_context_warm_cache_threshold": 200000,
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 2,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        # 262144 // 2 - 4096 = 126976 → warm clamped down to the per-slot cap.
        assert warm == 126976
        assert cold == 60000  # cold stays as the economic threshold

    def test_fast_3slots_131072(self):
        """Fast/default: 3 slots @ 131072 → per-slot cap 39,594."""
        from proxy.provider import _effective_large_context_thresholds

        config = {"server": {
            "local_large_context_cold_cache_threshold": 60000,
            "local_large_context_warm_cache_threshold": 200000,
            "local_model_ctx_size": 131072,
            "session_slot_pool_size": 3,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        # 131072 // 3 - 4096 = 39594
        assert warm == 39594
        assert cold == 60000


class TestEffectiveLargeContextThresholds1Slot:
    """1-slot profile routing thresholds (LP-0MU1RXF6R004S8XL).

    The 1-slot profile runs with 262144 ctx / 1 slot = 258048 per-slot cap.
    The configured warm threshold (100000) is BELOW this cap, so it stays
    unchanged. This is intentional: compaction handles sessions between
    the trigger (0.70 × 100000 = 70000) and the warm threshold.
    """

    def test_1slot_warm_not_clamped(self):
        """1-slot: 262144 ctx / 1 slot → per-slot cap 258048.

        The warm config (100000) is below the cap, so it passes through
        unchanged — the clamp is min(100000, 258048) = 100000 (no expansion).
        """
        from proxy.provider import _effective_large_context_thresholds

        config = {"server": {
            "local_large_context_cold_cache_threshold": 38000,
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 1,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        # 262144 // 1 - 4096 = 258048; min(100000, 258048) = 100000
        assert warm == 100000
        assert cold == 38000

    def test_1slot_min_only_never_expansion(self):
        """AC4: The clamp is min-only — more context per slot does NOT
        raise the threshold above the configured warm value."""
        from proxy.provider import _effective_large_context_thresholds

        config = {"server": {
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 1,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        # The per-slot cap is 258048, but warm config (100000) is binding.
        assert warm == 100000
        assert warm <= 258048  # never expands above config

    def test_1slot_cold_below_warm(self):
        """AC1: cold 38000 < warm 100000 — the (cold, warm] band exists."""
        from proxy.provider import _effective_large_context_thresholds

        config = {"server": {
            "local_large_context_cold_cache_threshold": 38000,
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 1,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        assert cold < warm
        assert cold == 38000
        assert warm == 100000

    def test_1slot_large_prompt_routed_remote(self):
        """AC2: A prompt above the warm threshold is routed remote
        (context_too_large) even on 1-slot with high per-slot capacity."""
        from proxy.provider import _effective_large_context_thresholds, _should_skip_local

        config = {"server": {
            "local_large_context_cold_cache_threshold": 38000,
            "local_large_context_warm_cache_threshold": 100000,
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 1,
        }}
        cold, warm = _effective_large_context_thresholds(config)
        # 110K > warm 100K → context_too_large → skip local
        body = {"messages": [{"role": "user", "content": "x " * 110000}]}
        skip, _ = _should_skip_local(
            "Qwen3", "large_sess", body, cold, warm_cache_threshold=warm
        )
        assert skip is True


# ---------------------------------------------------------------------------
# LP-0MVTV6F65005HKQZ — pin the derivations a single-slot switch produces
# ---------------------------------------------------------------------------
# ``docs/dev/single-slot-impact.md`` cites the numbers below, so the suite must
# pin them at BOTH geometries rather than leaving them derived by hand.
# Geometry: ctx 262144, cold 38000, economic ceiling ratio 0.4578, absolute
# warm cap 120000 (mirrors ``proxy/config.yaml`` via
# ``config_test_utils.geometry_config``).

#: Derivation -> {slot count: pinned value}.
#: Re-derived with the 655,360-token window (LP-0MXGHV5TT0045D1W):
#:   physical clamp = 655360 // slots - 4096 -> 651,264 at 1 slot, 323,584 at 2
#:   economic ceiling = round(0.4578 x 655360) = 300,024, bounded down by the
#:   configured absolute 300,000, so warm is 300,000 at both geometries.
#: The relationship the tests guard is unchanged: the physical clamp is never
#: the binding term at 1 or 2 slots, and the absolute cap dominates.
_PINNED_DERIVATIONS: dict[str, dict[int, int]] = {
    "physical per-slot clamp": {1: 651264, 2: 323584},
    "effective warm ceiling": {1: 300000, 2: 300000},
    "cold threshold": {1: 38000, 2: 38000},
    "hard-routing cap": {1: 0, 2: 0},
}


def _derivation_message(
    derivation: str, slots: int, expected: int, actual: int
) -> str:
    """Actionable failure message naming the derivation and BOTH geometries."""
    pinned = ", ".join(
        f"{count} slot(s)={value}"
        for count, value in _PINNED_DERIVATIONS[derivation].items()
    )
    return (
        f"{derivation} @{slots} slot(s) (ctx=655360): expected {expected}, "
        f"got {actual} — pinned derivations are {pinned}; "
        "docs/dev/single-slot-impact.md cites these values"
    )


class TestSingleSlotThresholdDerivations:
    """LP-0MVTV6F65005HKQZ AC1-AC3: pin what a switch to a single slot does to
    the four routing-threshold derivations.

    A single slot doubles the per-slot context (258048 vs 126976) but must NOT
    raise the effective warm ceiling: the economic term
    (``round(0.4578 x 262144) = 120010``) capped by the absolute
    ``local_large_context_warm_cache_threshold`` (120000) binds below the
    physical clamp at 1 slot, and the physical clamp binds below the ceiling at
    2 slots. Cold is an economic new-token threshold and is untouched by the
    slot count, so the ``(cold, warm]`` band stays non-empty at both
    geometries.
    """

    @pytest.mark.parametrize("slots", [1, 2])
    def test_four_derivations_pinned_per_geometry(self, slots):
        """AC1: physical clamp, effective warm ceiling, cold and hard-routing
        cap all resolve to the pinned value at 1 and at 2 slots."""
        from config_test_utils import geometry_config
        from proxy.provider import (
            _effective_large_context_thresholds,
            compute_hard_routing_cap,
            effective_per_slot_threshold,
        )

        config = geometry_config(slots)

        from config_test_utils import SHIPPED_ROUTING_GEOMETRY

        ctx = int(SHIPPED_ROUTING_GEOMETRY["local_model_ctx_size"])
        clamp = effective_per_slot_threshold(ctx, slots)
        expected_clamp = _PINNED_DERIVATIONS["physical per-slot clamp"][slots]
        assert clamp == expected_clamp, _derivation_message(
            "physical per-slot clamp", slots, expected_clamp, clamp
        )

        cold, warm = _effective_large_context_thresholds(config)

        expected_warm = _PINNED_DERIVATIONS["effective warm ceiling"][slots]
        assert warm == expected_warm, _derivation_message(
            "effective warm ceiling", slots, expected_warm, warm
        )

        expected_cold = _PINNED_DERIVATIONS["cold threshold"][slots]
        assert cold == expected_cold, _derivation_message(
            "cold threshold", slots, expected_cold, cold
        )

        cap = compute_hard_routing_cap("fast", config)
        expected_cap = _PINNED_DERIVATIONS["hard-routing cap"][slots]
        assert cap == expected_cap, _derivation_message(
            "hard-routing cap", slots, expected_cap, cap
        )

    def test_absolute_warm_cap_dominates_physical_clamp_at_1_slot(self):
        """AC2: at 1 slot the physical clamp (651264) is NOT the binding term;
        the economic ceiling (300024) is capped to 300000 by the absolute warm
        config, so doubling per-slot context raises no routing threshold."""
        from config_test_utils import geometry_config
        from proxy.provider import (
            _effective_large_context_thresholds,
            effective_large_context_economic_ceiling,
            effective_per_slot_threshold,
        )

        ratio_ceiling = round(0.4578 * 655360)
        assert ratio_ceiling == 300024, (
            "economic ceiling ratio term @both geometries (ctx=655360): "
            f"round(0.4578 x 655360) must be 300024, got {ratio_ceiling}"
        )

        ceiling_1 = effective_large_context_economic_ceiling(geometry_config(1))
        assert ceiling_1 == 300000, (
            "economic ceiling after the absolute warm cap @1 slot "
            f"(ctx=655360, slots=1): expected 300000 "
            f"(min(300024, absolute 300000)), got {ceiling_1}; "
            "the absolute local_large_context_warm_cache_threshold must dominate"
        )

        clamp_1 = effective_per_slot_threshold(655360, 1)
        assert clamp_1 == _PINNED_DERIVATIONS["physical per-slot clamp"][1], (
            "physical per-slot clamp @1 slot (ctx=262144, slots=1): expected "
            f"{_PINNED_DERIVATIONS['physical per-slot clamp'][1]}, got {clamp_1}"
        )

        _, warm_1 = _effective_large_context_thresholds(geometry_config(1))
        _, warm_2 = _effective_large_context_thresholds(geometry_config(2))

        assert warm_1 == 300000, (
            "effective warm ceiling @1 slot (ctx=655360, slots=1): expected "
            f"300000, got {warm_1} — the absolute cap must dominate"
        )
        assert warm_1 < clamp_1, (
            "absolute-cap dominance @1 slot (ctx=262144, slots=1): warm "
            f"({warm_1}) must stay below the physical clamp ({clamp_1}); "
            "otherwise the physical term is the binding one"
        )
        assert warm_2 == warm_1, (
            "warm ceiling across geometries (1 slot vs 2 slots, ctx=262144): "
            f"expected equal ({warm_1} == {warm_2}) — doubling per-slot "
            "context must not raise a routing threshold on its own"
        )

    def test_cold_warm_band_non_empty_and_cold_slot_invariant(self):
        """AC3: the ``(cold, warm]`` band stays non-empty at 1 slot and cold is
        unchanged by the slot count (cold is an economic new-token threshold,
        never clamped or scaled)."""
        from config_test_utils import geometry_config
        from proxy.provider import _effective_large_context_thresholds

        cold_1, warm_1 = _effective_large_context_thresholds(geometry_config(1))
        cold_2, warm_2 = _effective_large_context_thresholds(geometry_config(2))

        assert cold_1 == cold_2 == 38000, (
            "cold threshold across geometries (1 slot vs 2 slots, ctx=262144): "
            f"expected cold == 38000 at both, got {cold_1} (1 slot) and "
            f"{cold_2} (2 slots) — the slot count must not move cold"
        )
        assert cold_1 < warm_1, (
            "(cold, warm] band @1 slot (ctx=262144, slots=1): expected "
            f"cold 38000 < warm 120000, got cold {cold_1} / warm {warm_1} — "
            "a collapsed band makes the cached_ratio check unreachable "
            "(LP-0MSI2M5BT004BCDP)"
        )
        assert cold_2 < warm_2, (
            "(cold, warm] band @2 slots (ctx=262144, slots=2): expected "
            f"cold 38000 < warm 120000, got cold {cold_2} / warm {warm_2}"
        )
