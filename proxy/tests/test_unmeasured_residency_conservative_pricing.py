"""Unmeasured residency is priced conservatively (LP-0MWM0CT2J006H0RX).

The group-2 ``prefill_deadline`` event (2026-11-17 09:50:49) priced a
43 319-token prompt with ``cached_ratio=0.99474`` (228 new tokens) from a
prior-turn/predicted ratio, forecast ``eta_prefill_s=89.4`` and then stalled
the full ``elapsed_s=180.1`` deadline. The ladder had resolved
``residency_source=session_slot`` / ``measurement=unavailable:no_prior_measurement``
(no measured prefix for THIS prompt), so the assumed-warm ratio was not
evidence.

The fix prices an explicitly unmeasured prompt at the conservative assumed
cached ratio (whole prompt cold) while keeping a genuinely measured-warm
prompt on its measured cheap price byte-for-byte. ``local_eta_pricing_basis:
predicted`` remains the byte-for-byte rollback.

These tests also pin AC4's other rows: the signed forecast error is recorded on
the eviction line, and the pre-existing ``prefill_eta_exceeds_deadline`` bound
still fires with ``deadline_capacity_tokens``.
"""

from __future__ import annotations

import logging

import pytest

from proxy import admission_events, prefill_eta

MODEL = "Qwen3"
#: The group-2 mispriced event: 43 319 estimated tokens, 228 priced new.
INCIDENT_TOKENS = 43_319
INCIDENT_RATIO = 0.99474
INCIDENT_NEW = 228
INCIDENT_ETA_S = 89.4
INCIDENT_ELAPSED_S = 180.1


@pytest.fixture(autouse=True)
def _clean_calibration():
    prefill_eta.reset()
    yield
    prefill_eta.reset()


def _cfg(**server_overrides) -> dict:
    server = {
        "session_slot_pool_size": 1,
        "contention_queue_policy": "queue",
        "contention_queue_max_wait_seconds": 30,
        "contention_queue_max_depth": 8,
        "local_prefill_deadline_seconds": 180,
        # The group-2 flat cold cap.
        "local_cold_prefill_budget_tokens": 25_000,
        "local_admission_guard_min_samples": 5,
        # Isolate the own-prefill/deadline bound from the free-pool raise.
        "local_free_pool_deadline_price": False,
        "local_admission_guard_budget_safety_fraction": 0.95,
    }
    server.update(server_overrides)
    return {"server": server}


def _seed_bucket(tokens: int = INCIDENT_TOKENS, ms_per_token: float = 3.9) -> None:
    """Calibrate both the genuinely-cold and mixed windows for the bucket."""
    for _ in range(8):
        prefill_eta.record_cold_measured_sample(
            MODEL, tokens, 0.0, tokens, tokens * ms_per_token
        )
        prefill_eta.record_dispatch_sample(MODEL, tokens, 0.0, tokens * ms_per_token)


# ---------------------------------------------------------------------------
# AC2/AC4 — unmeasured residency is priced conservatively
# ---------------------------------------------------------------------------


def test_the_group2_mispriced_case_is_priced_cold_not_99_5_percent_warm():
    """43 319 unmeasured tokens may never be priced as 228 new on an assumption."""
    _seed_bucket()
    decision = prefill_eta.evaluate_admission(
        _cfg(),
        MODEL,
        INCIDENT_TOKENS,
        INCIDENT_RATIO,
        "low",
        busy_slots=0,
        in_flight_prefills=0,
        residency_measured=False,
        measured_n_past=None,
    )

    assert decision.new_tokens == INCIDENT_TOKENS
    assert decision.eta_pricing_ratio == pytest.approx(0.0)
    assert decision.pricing_basis == prefill_eta.PRICING_BASIS_COLD_ASSUMED
    assert decision.admit is False
    assert decision.reason == "prefill_budget_exceeded"


def test_unmeasured_residency_under_a_measured_basis_is_whole_prompt_cold():
    """Even below the flat cap, the conservative price is the whole prompt."""
    _seed_bucket()
    decision = prefill_eta.evaluate_admission(
        _cfg(local_cold_prefill_budget_tokens=0),
        MODEL,
        INCIDENT_TOKENS,
        INCIDENT_RATIO,
        "low",
        busy_slots=0,
        in_flight_prefills=0,
        residency_measured=False,
        measured_n_past=None,
    )

    assert decision.new_tokens == INCIDENT_TOKENS
    assert decision.eta_pricing_ratio == pytest.approx(0.0)
    # The cold forecast cannot under-forecast the cold work: it is priced at
    # the cold upper bound rather than the 89.4 s warm assumption.
    assert decision.eta_prefill_seconds is not None
    assert decision.eta_prefill_seconds != pytest.approx(INCIDENT_ETA_S, rel=0.1)


def test_a_measured_warm_prompt_keeps_its_cheap_price_byte_for_byte():
    """A genuinely warm prompt (cache ~ 0.999 x total) prices as before."""
    _seed_bucket()
    cfg = _cfg()
    measured_n_past = round(0.999 * INCIDENT_TOKENS)
    expected_new = INCIDENT_TOKENS - measured_n_past
    expected_ratio = measured_n_past / INCIDENT_TOKENS

    decision = prefill_eta.evaluate_admission(
        cfg,
        MODEL,
        INCIDENT_TOKENS,
        INCIDENT_RATIO,
        "low",
        busy_slots=0,
        in_flight_prefills=0,
        residency_measured=True,
        measured_n_past=measured_n_past,
    )
    expected_eta, _coeffs = prefill_eta.estimate_prefill_seconds(
        MODEL, INCIDENT_TOKENS, expected_ratio, cfg
    )

    assert decision.new_tokens == expected_new
    assert decision.eta_pricing_ratio == pytest.approx(expected_ratio)
    assert decision.eta_pricing_basis == prefill_eta.ETA_PRICING_BASIS_MEASURED
    assert decision.pricing_basis == prefill_eta.PRICING_BASIS_MEASURED
    assert decision.eta_prefill_seconds == pytest.approx(expected_eta)
    assert decision.admit is True


def test_conservative_assumption_is_the_documented_zero_bound():
    assert prefill_eta.ASSUMED_UNMEASURED_CACHED_RATIO == 0.0


# ---------------------------------------------------------------------------
# Rollback and legacy byte-for-byte
# ---------------------------------------------------------------------------


def test_predicted_basis_rollback_restores_predicted_ratio_pricing():
    _seed_bucket()
    decision = prefill_eta.evaluate_admission(
        _cfg(local_eta_pricing_basis="predicted"),
        MODEL,
        INCIDENT_TOKENS,
        INCIDENT_RATIO,
        "low",
        busy_slots=0,
        in_flight_prefills=0,
        residency_measured=False,
        measured_n_past=None,
    )

    assert decision.new_tokens == round(INCIDENT_TOKENS * (1 - INCIDENT_RATIO))
    assert decision.eta_pricing_ratio == pytest.approx(INCIDENT_RATIO)


def test_legacy_no_signal_path_keeps_the_predicted_ratio():
    """``residency_measured=None`` is the pre-change no-signal contract."""
    decision = prefill_eta.evaluate_admission(
        _cfg(
            local_cold_prefill_budget_tokens=0,
            local_prefill_deadline_seconds=0,
        ),
        MODEL,
        INCIDENT_TOKENS,
        INCIDENT_RATIO,
        "low",
    )
    assert decision.eta_pricing_ratio == pytest.approx(INCIDENT_RATIO)


# ---------------------------------------------------------------------------
# AC4 — forecast error recorded on the eviction line
# ---------------------------------------------------------------------------


def test_eviction_line_records_the_signed_forecast_error(caplog):
    caplog.set_level(logging.INFO, logger="llama-proxy")
    srv = type("Srv", (), {"logger": logging.getLogger("llama-proxy")})()
    record = {
        "estimated_tokens": INCIDENT_TOKENS,
        "new_tokens": INCIDENT_NEW,
        "eta_prefill_s": INCIDENT_ETA_S,
        "slot_id": 1,
        "llama_task_id": None,
        "first_byte_seen": False,
    }

    emitted = admission_events.record_eviction_after_acceptance(
        srv,
        "sess-group2",
        admission_events.EVICTION_PREFILL_DEADLINE,
        record,
        elapsed_s=INCIDENT_ELAPSED_S,
    )
    assert emitted is True
    line = next(
        r.getMessage()
        for r in caplog.records
        if "local_eviction_after_acceptance" in r.getMessage()
    )
    # 180.1 - 89.4 = 90.7 s overrun; 90.7 / 89.4 = 1.01454...
    assert "eta_forecast_error_s=90.7" in line
    assert "eta_forecast_error_ratio=1.015" in line


def test_eviction_line_renders_unknown_when_no_forecast_exists(caplog):
    caplog.set_level(logging.INFO, logger="llama-proxy")
    srv = type("Srv", (), {"logger": logging.getLogger("llama-proxy")})()
    record = {
        "estimated_tokens": 1_000,
        "new_tokens": 1_000,
        "eta_prefill_s": None,
        "slot_id": None,
        "llama_task_id": None,
        "first_byte_seen": False,
    }

    admission_events.record_eviction_after_acceptance(
        srv,
        "sess-no-eta",
        admission_events.EVICTION_PREFILL_DEADLINE,
        record,
        elapsed_s=120.0,
    )
    line = next(
        r.getMessage()
        for r in caplog.records
        if "local_eviction_after_acceptance" in r.getMessage()
    )
    assert "eta_forecast_error_s=unknown" in line
    assert "eta_forecast_error_ratio=unknown" in line


# ---------------------------------------------------------------------------
# AC4 — the pre-existing deadline bound still fires with its capacity field
# ---------------------------------------------------------------------------


def test_prefill_eta_exceeds_deadline_still_fires_with_capacity_tokens():
    """The deadline bound keeps its own reason and ``deadline_capacity_tokens``."""
    cfg = _cfg(
        local_cold_prefill_budget_tokens=0,
        local_prefill_deadline_seconds=90,
        local_admission_guard_budget_safety_fraction=0.0,
    )
    for _ in range(8):
        prefill_eta.record_cold_measured_sample(
            MODEL, 12_000, 0.0, 12_000, 12_000 * 3.9
        )
        prefill_eta.record_dispatch_sample(
            MODEL, 12_000, 0.0, 12_000 * 3.9
        )
    capacity = prefill_eta.deadline_capacity(MODEL, 12_000, cfg)
    assert capacity.tokens is not None

    decision = prefill_eta.evaluate_admission(
        cfg,
        MODEL,
        12_000,
        0.95,
        "low",
        # Occupied gate ahead pushes the time-to-first-byte past the deadline
        # while the request itself still fits the cold token capacity.
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=80.0,
        residency_measured=False,
        measured_n_past=None,
    )

    assert decision.admit is False
    assert decision.reason == "prefill_eta_exceeds_deadline"
    assert decision.deadline_capacity_tokens == capacity.tokens
    assert decision.new_tokens == 12_000
