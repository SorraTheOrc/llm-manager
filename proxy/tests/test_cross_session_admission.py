"""Admission must be able to act on cross-session warmth (LP-0MXLSILDX006NBWU).

The pricing fix credited warmth another session measured, but the gate kept
refusing on `n_past_actual=0`: the warmth lives in llama-server's **global**
prompt cache, not in this session's slot. Measured 2026-13-12: 13 credits at
0.70–0.81 fired and none converted into an admit.
"""

from __future__ import annotations

import pytest

from proxy import provider

MODEL = "Qwen"
SESSION = "herdr-cross-session-test"
CONVERSATION = [
    {"role": "system", "content": "You are a careful assistant."},
    {"role": "user", "content": "a question"},
]


class _Slot:
    def __init__(self, context_tokens):
        self.context_tokens = context_tokens
        # LP-0MXUAJQS60060IO4: the fixture value is the resident prefix.
        self.cached_prefix_tokens = context_tokens
        self.owner_session = SESSION
        self.is_processing = False


class _View:
    known = True

    def __init__(self, slot):
        self._slot = slot

    def slot_for_session(self, session_id, endpoint=None):
        return self._slot


def _facts(**kw):
    params = dict(
        view=_View(_Slot(0)),
        model_name=MODEL,
        messages=CONVERSATION,
    )
    params.update(kw)
    return provider.resolve_resident_prefix(SESSION, 20_000, **params)


def test_a_cross_session_credit_admits_an_empty_slot():
    facts = _facts(cross_session_ratio=0.75)

    assert facts.source == provider.RESIDENCY_SOURCE_CROSS_SESSION
    assert facts.reuse_ratio == pytest.approx(0.75)
    assert facts.n_past_actual == 15_000
    assert facts.resident is True


def test_no_credit_keeps_todays_refusal():
    """AC3: never fabricate residency."""
    for credit in (None, 0.0):
        facts = _facts(cross_session_ratio=credit)

        assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
        assert facts.n_past_actual == 0
        assert facts.reuse_ratio == 0.0


def test_the_credit_is_clamped():
    assert _facts(cross_session_ratio=1.4).reuse_ratio == 1.0


def test_min_ratio_still_applies():
    """AC4: a weak credit does not admit — the ladder's threshold is unchanged."""
    facts = _facts(cross_session_ratio=0.2)

    assert facts.reuse_ratio == pytest.approx(0.2)
    # The gate compares this against ``resident_prefix_min_ratio`` (default 0.5);
    # the ladder is what enforces it, and the facts simply report the credit.
    assert facts.reuse_ratio < 0.5


def test_a_live_measurement_still_beats_the_cross_session_credit():
    facts = _facts(view=_View(_Slot(10_000)), cross_session_ratio=0.75)

    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
    assert facts.n_past_actual == 10_000


def test_the_source_is_in_the_resident_whitelist():
    """The whitelist trap that shipped twice: a new rung must be a member."""
    facts = provider.ResidentPrefixFacts(
        n_past_actual=15_000, reuse_ratio=0.75, slot_owner_session=SESSION,
        source=provider.RESIDENCY_SOURCE_CROSS_SESSION,
    )
    assert facts.resident is True


def test_the_pricing_and_gate_credits_are_the_same_value():
    """One measurement, handed to both paths — they must not disagree."""
    source = (provider.__file__)
    text = open(source).read()

    assert "_cross_session_ratio = _warm" in text
    assert text.count("cross_session_ratio=_cross_session_ratio") >= 2


def test_the_cross_session_rung_outranks_the_routing_credit():
    """Attribution, not just admission.

    The pricing path folds the cross-session credit into the routing ratio, so
    rung 2c would otherwise claim it and `residency_source=cross_session` would
    never appear — measured on the first deploy: 60 warmth credits, 0
    cross_session admits.
    """
    facts = _facts(cross_session_ratio=0.75, routing_cached_ratio=0.75)

    assert facts.source == provider.RESIDENCY_SOURCE_CROSS_SESSION


def test_the_routing_credit_still_fires_when_no_warmth_exists():
    """The reordering must not disable rung 2c."""
    facts = _facts(cross_session_ratio=None, routing_cached_ratio=0.6)

    assert facts.source == provider.RESIDENCY_SOURCE_ROUTING_CREDIT


def test_rung_order_is_pinned_in_the_source():
    """2d before 2c, so the specific source wins over the general one."""
    text = open(provider.__file__).read()

    assert text.index("Rung 2d") < text.index("Rung 2c")


# ---------------------------------------------------------------------------
# Widened trigger (LP-0MXM1R2C70041LXK)
#
# The rung used to require an exactly empty slot, so it missed the case that
# dominates volume: a session holding *some* of the prompt, not enough of it.
# Measured 2026-12-13: 453 credits computed, 2 decisions reached the rung, ~1,200
# requests resolved remote on `resident_prefix_insufficient`.
# ---------------------------------------------------------------------------


def test_a_cross_session_credit_rescues_an_insufficient_own_measurement():
    """Own slot holds 20 %; the shared cache offers 80 % — admit on the better one."""
    facts = _facts(view=_View(_Slot(4_000)), cross_session_ratio=0.8)

    assert facts.source == provider.RESIDENCY_SOURCE_CROSS_SESSION
    assert facts.reuse_ratio == pytest.approx(0.8)


def test_a_credit_weaker_than_the_own_measurement_never_fires():
    """It can only improve the outcome — never worsen it."""
    facts = _facts(view=_View(_Slot(4_000)), cross_session_ratio=0.1)

    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
    assert facts.n_past_actual == 4_000


def test_a_sufficient_own_measurement_still_wins():
    """Own slot holds 60 % (above the 0.5 threshold): rung 1 answers."""
    facts = _facts(view=_View(_Slot(12_000)), cross_session_ratio=0.9)

    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
    assert facts.n_past_actual == 12_000


def test_the_trigger_threshold_comes_from_the_ladder():
    """A raised ``min_ratio`` widens the trigger, as the ladder intends."""
    facts = provider.resolve_resident_prefix(
        SESSION,
        20_000,
        view=_View(_Slot(12_000)),  # own = 0.6
        model_name=MODEL,
        messages=CONVERSATION,
        cross_session_ratio=0.9,
        warmth_trigger_min_ratio=0.8,  # own 0.6 is now "insufficient"
    )

    assert facts.source == provider.RESIDENCY_SOURCE_CROSS_SESSION


def test_no_credit_still_refuses_an_insufficient_own_measurement():
    facts = _facts(view=_View(_Slot(4_000)), cross_session_ratio=None)

    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
    assert facts.reuse_ratio == pytest.approx(0.2)


def test_the_measured_cache_abort_backstop_stays_armed():
    """AC5: the over-credit backstop is armed in the shipped config and aborts a fake-warm dispatch."""
    from pathlib import Path

    import yaml

    from proxy import measured_cache_abort

    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    server = cfg.get("server", {}) or {}
    assert server.get("local_measured_cache_abort_enabled", True) is True

    settings = measured_cache_abort.AbortSettings.from_config(cfg, model=MODEL)
    assert settings.enabled is True

    # Fake-warm credit: priced a small new-token count, measured cold. With the
    # benefit gate unconfigured (no deadline budget keys) the deficit bound alone
    # decides and releases the dispatch early.
    progress = {"total": 20000, "cache": 0, "processed": 20000}
    bare = measured_cache_abort.AbortSettings.from_config({"server": {}}, model=MODEL)
    assert bare.enabled is True
    decision = measured_cache_abort.decide_measured_cache_abort(progress, 1000, bare)
    assert decision.abort is True
    assert decision.reason == measured_cache_abort.MEASURED_CACHE_DEFICIT_REASON
