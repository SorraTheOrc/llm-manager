"""A free pool may price up to what the deadline actually affords.

LP-0MXMI4WQ7006KYS4. The flat 25 000-token cold cap is ~1.8x tighter than the
171 s deadline it protects (logged `deadline_capacity_tokens` 46 153), and
measured 2026-12-14 68 % of size refusals happened with `busy_slots=0` — a
prefill started there blocks nothing. After `LP-0MXMHWQ77004W6LY` named every
promotion, the entire lost-local class read `too_large`.

The change is deliberately narrow: a **free prefill gate**, a
**non-interactive** caller and a resolvable cold capacity, or the flat cap
stands. The gate is the PREFILL gate (`in_flight_prefills` /
`gate_occupancy`), not `busy_slots` (`LP-0MXUAJS6G005RHW3`): a slot running a
decode is busy but not prefilling. Every decision line names whether the cap
was raised and, when it was not, which guard held it (`budget_cap_reason`).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import prefill_eta  # noqa: E402

MODEL = "Qwen"


def _config(free_pool_price: bool = True, **extra) -> dict:
    server = {
        "local_cold_prefill_budget_tokens": 25_000,
        "local_prefill_deadline_seconds": 180,
        "local_admission_guard_budget_safety_fraction": 0.95,
        "local_admission_guard_policy": "reject",
        "local_admission_guard_min_samples": 5,
        "local_free_pool_deadline_price": free_pool_price,
    }
    server.update(extra)
    return {"server": server}


def _calibrate_cold(ms_per_token: float = 3.9) -> None:
    """Seed a calibrated cold bucket at *ms_per_token* (default 3.9 = the logged rate).

    ``reset()`` first: the calibration windows are process-global, and a
    randomised test order otherwise mixes another file's samples into this one.
    """
    prefill_eta.reset()
    prefill_eta.record_cold_measured_sample(
        MODEL, 60_000, 0.0, 60_000, 60_000 * ms_per_token
    )
    for _ in range(5):
        prefill_eta.record_cold_measured_sample(
            MODEL, 60_000, 0.0, 60_000, 60_000 * ms_per_token
        )


@pytest.fixture(autouse=True)
def _clean_calibration():
    prefill_eta.reset()
    yield
    prefill_eta.reset()


def _decide(config, *, tokens, priority="medium", busy=0, in_flight=0):
    return prefill_eta.evaluate_admission(
        config,
        MODEL,
        tokens,
        0.0,
        priority,
        busy_slots=busy,
        in_flight_prefills=in_flight,
        residency_measured=False,
    )


# ---------------------------------------------------------------------------
# AC1 — the free pool prices to the deadline
# ---------------------------------------------------------------------------


def test_a_free_pool_uses_the_deadline_cap_not_the_flat_cap():
    """The compared budget is the deadline capacity, not the flat 25 000."""
    _calibrate_cold(3.9)
    capacity = prefill_eta.deadline_capacity(MODEL, 40_000, _config()).tokens
    assert capacity is not None and capacity > 25_000, "the fixture must clear the flat cap"

    decision = _decide(_config(), tokens=40_000)

    assert decision.budget_tokens == capacity
    assert decision.free_pool_deadline_price is True


def test_a_free_pool_no_longer_refuses_the_band_the_deadline_affords():
    """A 30k prompt is no longer refused by the flat cap on a free pool."""
    _calibrate_cold(3.9)

    decision = _decide(_config(), tokens=30_000)

    assert decision.reason != "prefill_budget_exceeded"


def test_the_same_prompt_is_refused_when_the_pool_is_busy_or_the_key_is_off():
    """The change is the free pool, not a wider cap: both controls still refuse."""
    _calibrate_cold(3.9)
    assert (
        _decide(_config(), tokens=30_000, busy=1, in_flight=1).reason
        == "prefill_budget_exceeded"
    )
    assert _decide(_config(free_pool_price=False), tokens=30_000).reason == "prefill_budget_exceeded"


def test_the_derived_number_is_used_not_a_constant():
    """A slow cold rate collapses the ceiling — that is the point."""
    _calibrate_cold(6.8)  # 171 s / 6.8 ms = ~25 100 tokens
    capacity = prefill_eta.deadline_capacity(MODEL, 30_000, _config()).tokens
    assert capacity is not None and capacity < 30_000

    decision = _decide(_config(), tokens=30_000)

    assert decision.reason == "prefill_budget_exceeded"
    # The deadline price can only ever RAISE the cap: a slow rate does not make
    # the ceiling tighter than the flat cap an operator configured.
    assert decision.budget_tokens == max(25_000, capacity)
    assert decision.budget_tokens == 25_000


# ---------------------------------------------------------------------------
# AC2 — interactive priority keeps the flat cap
# ---------------------------------------------------------------------------


def test_high_priority_keeps_the_flat_cap_when_the_pool_is_free():
    _calibrate_cold(3.9)
    capacity = prefill_eta.deadline_capacity(MODEL, 30_000, _config()).tokens
    assert capacity is not None and capacity > 25_000
    decision = _decide(_config(), tokens=30_000, priority="high")

    assert decision.reason == "prefill_budget_exceeded"
    assert decision.budget_tokens == 25_000
    assert decision.free_pool_deadline_price is False
    assert decision.budget_cap_reason == "interactive_priority"
    assert decision.deadline_capacity_tokens == capacity


@pytest.mark.parametrize("priority", ["medium", "low"])
def test_non_interactive_priorities_may_use_the_deadline_price(priority):
    _calibrate_cold(3.9)
    decision = _decide(_config(), tokens=30_000, priority=priority)

    assert decision.reason != "prefill_budget_exceeded"


# ---------------------------------------------------------------------------
# AC3 — a contended pool keeps the flat cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("busy", [1, 2])
def test_a_busy_pool_keeps_the_flat_cap(busy):
    """A genuinely busy PREFILL gate keeps the flat cap (`in_flight>=1`)."""
    _calibrate_cold(3.9)
    capacity = prefill_eta.deadline_capacity(MODEL, 30_000, _config()).tokens
    assert capacity is not None and capacity > 25_000
    decision = _decide(_config(), tokens=30_000, busy=busy, in_flight=1)

    assert decision.reason in ("prefill_budget_exceeded",)
    assert decision.budget_tokens == 25_000
    assert decision.budget_cap_reason == "prefill_gate_busy"
    assert decision.deadline_capacity_tokens == capacity


def test_a_decoder_only_busy_slot_is_a_free_prefill_gate():
    """LP-0MXUAJS6G005RHW3: a slot running a decode is not a busy prefill gate.

    Production 2026-12-19 alternated between `busy_slots=0` (cap raised to
    46 153) and `busy_slots=1 in_flight_prefills=0 gate_occupancy=0` (cap fell
    back to 25 000) on the same session, refusing 30 869/32 036/36 178-token
    prompts that fit the deadline it protects. Prefills are serialised and
    decoding is not, so a decoder-only neighbour blocks no prefill gate.
    """
    _calibrate_cold(3.9)
    capacity = prefill_eta.deadline_capacity(MODEL, 30_000, _config()).tokens
    assert capacity is not None and capacity > 25_000
    decision = _decide(_config(), tokens=30_000, busy=1)

    assert decision.reason != "prefill_budget_exceeded"
    assert decision.budget_tokens == capacity
    assert decision.free_pool_deadline_price is True
    assert decision.budget_cap_reason == "free_pool_deadline_price"
    assert decision.deadline_capacity_tokens == capacity


def test_an_in_flight_prefill_keeps_the_flat_cap():
    _calibrate_cold(3.9)
    decision = _decide(_config(), tokens=30_000, in_flight=1)

    assert decision.reason == "prefill_budget_exceeded"
    assert decision.budget_tokens == 25_000
    assert decision.budget_cap_reason == "prefill_gate_busy"


# ---------------------------------------------------------------------------
# AC4/AC7 — calibrated only, and a rollback key
# ---------------------------------------------------------------------------


def test_an_uncalibrated_bucket_uses_the_default_rate_capacity():
    """LP-0MXOF6MMF003ZGCB: the cold window never calibrates, so the free-pool
    price uses the same default rate the guard already prices cold prompts
    with (3.9 ms/token -> 46 153 at the 180 s deadline)."""
    decision = _decide(_config(), tokens=30_000)

    assert decision.free_pool_deadline_price is True
    assert decision.budget_tokens > 25_000
    assert decision.reason != "prefill_budget_exceeded"
    assert decision.deadline_capacity_calibrated is False
    assert decision.budget_cap_reason == "free_pool_deadline_price"


def test_an_uncalibrated_capacity_can_never_refuse():
    """AC5 in the other direction: an uncalibrated capacity is never exceeded."""
    decision = _decide(_config(), tokens=200_000, busy=1)

    assert decision.reason != "prefill_eta_exceeds_capacity"


def test_the_rollback_key_restores_the_flat_cap_everywhere():
    _calibrate_cold(3.9)
    decision = _decide(_config(free_pool_price=False), tokens=30_000)

    assert decision.reason == "prefill_budget_exceeded"
    assert decision.budget_tokens == 25_000
    assert decision.free_pool_deadline_price is False
    assert decision.budget_cap_reason == "free_pool_price_disabled"
    assert decision.deadline_capacity_tokens is not None


def test_the_code_default_is_off():
    """A deployment that never opts in keeps byte-identical legacy behaviour."""
    assert prefill_eta._free_pool_deadline_price_enabled({}) is False
    assert prefill_eta._free_pool_deadline_price_enabled(None) is False


def test_the_shipped_config_enables_it():
    import yaml

    config = yaml.safe_load((REPO_ROOT / "proxy" / "config.yaml").read_text())
    assert config["server"]["local_free_pool_deadline_price"] is True


def test_a_raised_cap_reports_the_capacity_it_used():
    """LP-0MXON3884004OD66: the line must not say budget=46153 and cap=unknown."""
    decision = _decide(_config(), tokens=30_000)

    assert decision.free_pool_deadline_price is True
    assert decision.deadline_capacity_tokens is not None
    assert decision.deadline_capacity_tokens >= decision.budget_tokens


def test_the_validator_keys_the_free_pool_verdict_on_the_budget():
    """A firing rule must not read `unexercised` because the cap field was stale."""
    import importlib.util

    script = REPO_ROOT / "scripts" / "validate_residency_chain.py"
    spec = importlib.util.spec_from_file_location("vrc", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fake = {
        "counters": {},
        "seed_coverage_p50": None,
        "seed_coverage_n": 0,
        "guard_size_rejects": {"zero_credit": 0, "credited": 0},
        "big_rejects": {"total": 0, "zero_credit": 0},
        "free_pool": {"lines": 15, "calibrated": 0, "calibrated_above_cap": 0, "budget_max": 46153},
        "promoted_reasons": {},
        "measured_cache_abort": 0,
        "aborts_attributed_to_recorded_prefix": 0,
        "measured_cache_abort_since_deploy": 0,
    }
    rows = mod.verdicts(fake)
    row = next(r for r in rows if r["item"] == "LP-0MXMI4WQ7006KYS4")
    assert row["verdict"] == "validated"


def test_a_refused_free_pool_prompt_reports_the_capacity_it_compared():
    """LP-0MXOQYD96006WUYL: the refusal line must not say cap=unknown."""
    decision = _decide(_config(), tokens=60_000)  # above the raised 46 153 cap

    assert decision.reason == "prefill_budget_exceeded"
    assert decision.free_pool_deadline_price is True
    assert decision.deadline_capacity_tokens is not None
    assert decision.deadline_capacity_tokens >= decision.budget_tokens
    assert decision.cold_ms_per_token is not None


# ---------------------------------------------------------------------------
# LP-0MXUAJS6G005RHW3 — the line names the cap and WHY it is what it is
# ---------------------------------------------------------------------------


def test_unresolvable_deadline_capacity_keeps_the_flat_cap_with_reason():
    """No deadline means no capacity to price to; the flat cap holds and the
    line says why instead of silently reporting an unexplained 25 000."""
    _calibrate_cold(3.9)
    decision = _decide(_config(local_prefill_deadline_seconds=0), tokens=30_000)

    assert decision.reason == "prefill_budget_exceeded"
    assert decision.budget_tokens == 25_000
    assert decision.deadline_capacity_tokens is None
    assert decision.budget_cap_reason == "capacity_unresolved"


def test_a_deadline_capacity_not_above_the_flat_cap_keeps_it_flat():
    """The rung is raise-only: a slow cold rate that affords less than the flat
    cap must not tighten the configured cap, and the reason says so."""
    _calibrate_cold(8.0)  # ~19 230 tokens at 180 s: below the 25 000 flat cap
    capacity = prefill_eta.deadline_capacity(MODEL, 30_000, _config()).tokens
    assert capacity is not None and capacity <= 25_000
    decision = _decide(_config(), tokens=30_000)

    assert decision.reason == "prefill_budget_exceeded"
    assert decision.budget_tokens == 25_000
    assert decision.deadline_capacity_tokens == capacity
    assert decision.free_pool_deadline_price is False
    assert decision.budget_cap_reason == "capacity_not_above_flat_cap"


def test_the_decision_line_names_the_cap_and_why_it_was_or_was_not_raised(
    caplog,
):
    """AC1/AC2: the decision line carries `budget_tokens` matching the cap
    actually used, the resolved deadline capacity, and `budget_cap_reason`."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _calibrate_cold(3.9)
    capacity = prefill_eta.deadline_capacity(MODEL, 30_000, _config()).tokens
    assert capacity is not None and capacity > 25_000

    def _line(decision, session):
        prefill_eta.record_guard_decision(
            decision, session_id=session, model=MODEL, priority="low"
        )
        return next(
            r.getMessage() for r in caplog.records
            if r.getMessage().startswith("local_admission_guard decision=")
            and f"session={session}" in r.getMessage()
        )

    raised = _line(_decide(_config(), tokens=30_000), "raised")
    assert f"budget_tokens={capacity}" in raised
    assert f"deadline_capacity_tokens={capacity}" in raised
    assert "free_pool_deadline_price=true" in raised
    assert "budget_cap_reason=free_pool_deadline_price" in raised
    assert "deadline_capacity_calibrated=true" in raised

    interactive = _line(
        _decide(_config(), tokens=30_000, priority="high"), "interactive"
    )
    assert "budget_tokens=25000" in interactive
    assert f"deadline_capacity_tokens={capacity}" in interactive
    assert "free_pool_deadline_price=false" in interactive
    assert "budget_cap_reason=interactive_priority" in interactive

    busy = _line(
        _decide(_config(), tokens=30_000, busy=1, in_flight=1), "busy"
    )
    assert "budget_tokens=25000" in busy
    assert f"deadline_capacity_tokens={capacity}" in busy
    assert "free_pool_deadline_price=false" in busy
    assert "budget_cap_reason=prefill_gate_busy" in busy


def test_the_uncalibrated_raised_line_says_the_capacity_is_uncalibrated(
    caplog,
):
    """The default-rate capacity raises the cap; the line also says it did not
    come from a calibrated cold window, so the source is attributable."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    decision = _decide(_config(), tokens=30_000)
    capacity = prefill_eta.deadline_capacity(MODEL, 30_000, _config()).tokens
    assert capacity == 46_153  # 180 s / 3.9 ms default cold rate
    prefill_eta.record_guard_decision(
        decision, session_id="uncalibrated", model=MODEL, priority="low"
    )
    line = next(
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("local_admission_guard decision=")
    )
    assert f"budget_tokens={capacity}" in line
    assert "free_pool_deadline_price=true" in line
    assert "budget_cap_reason=free_pool_deadline_price" in line
    assert "deadline_capacity_calibrated=false" in line
