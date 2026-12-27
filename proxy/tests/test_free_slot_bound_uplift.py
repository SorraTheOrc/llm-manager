"""Free-slot bound uplift on the contended direct-dispatch path.

LP-0MXBETZGJ004QT8G (parent LP-0MX5CN1ST00631Q7 AC3). The decomposition and
correlation finding (LP-0MXBETWJE003WR8U) named the **occupancy hold** as the
driving term of the 429 -> 766 within-budget ETA/deadline refusal rise: 97.3 %
of those refusals were on the direct (free-slot) path with ``gate_occupancy=1``
and the 30 s queue-wait bound governing, while the free-gate deadline-bound
uplift (``local_admission_guard_free_gate_deadline_budget``) only fired when
``gate_occupancy == 0`` -- a condition never met on that path because a slot
was always prefilling in the other pool slot.

The disposition fix extends the same existing rung to the direct free-slot
path when the gate holds one in-flight prefill (the request has a free slot
and waits only behind that occupant, so the deadline-relative safety budget is
the honest bound). It must not widen the queue-entry path, the legacy
unobserved-gate caller, the rollback, or the deadline/safety bounds.
"""

from __future__ import annotations

from unittest.mock import patch

import proxy.provider as provider
import pytest

from proxy import prefill_eta

MODEL = "Qwen3"
#: Tokens whose calibrated own-ETA (~56.2 s) doubled behind one occupant
#: (~112.4 s) is inside the 114 s deadline-relative safety budget but well
#: above the 30 s queue-wait budget.
TOKENS = 12_000
MS_PER_TOKEN = 3.9


def _cfg(**server_overrides) -> dict:
    server = {
        "session_slot_pool_size": 2,
        "contention_queue_policy": "queue",
        "contention_queue_max_wait_seconds": 30,
        "contention_queue_max_depth": 4,
        "local_prefill_deadline_seconds": 120,
        "local_admission_guard_budget_safety_fraction": 0.95,
        "local_admission_guard_free_gate_deadline_budget": True,
    }
    server.update(server_overrides)
    return {"provider_cooldown_seconds": 60, "server": server}


def _seed_calibration(tokens: int = TOKENS) -> None:
    for _ in range(6):
        prefill_eta.record_dispatch_sample(
            MODEL, tokens, 0.0, tokens * MS_PER_TOKEN
        )


@pytest.fixture(autouse=True)
def _clean_state():
    prefill_eta.reset()
    yield
    prefill_eta.reset()


def test_direct_free_slot_with_contended_gate_uses_the_deadline_bound():
    """The driver: free_slot + one in-flight prefill flips the 30 s refusal."""
    _seed_calibration()

    decision = prefill_eta.evaluate_admission(
        _cfg(),
        MODEL,
        TOKENS,
        0.0,
        "low",
        busy_slots=1,
        in_flight_prefills=1,
        free_slot=True,
    )

    assert decision.admit is True
    assert decision.reason == "within_budget"
    assert decision.gate_occupancy == 1
    assert decision.budget_seconds == pytest.approx(30.0)
    assert decision.bound_seconds == pytest.approx(114.0)
    assert decision.projected_wait_seconds < decision.prefill_deadline_seconds


def test_direct_free_slot_uplift_uses_measured_occupant_hold():
    """The occupancy hold (not only the symmetric floor) stays in the price."""
    _seed_calibration(tokens=6_000)

    decision = prefill_eta.evaluate_admission(
        _cfg(),
        MODEL,
        6_000,
        0.0,
        "low",
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=40.0,
        free_slot=True,
    )

    assert decision.admit is True
    assert decision.reason == "within_budget"
    assert decision.occupant_hold_seconds == pytest.approx(40.0)
    assert decision.eta_occupancy_seconds == pytest.approx(40.0)
    assert decision.bound_seconds == pytest.approx(114.0)


def test_direct_free_slot_uplift_still_refuses_at_the_deadline():
    """Admitting under the safety budget never crosses the hard deadline."""
    _seed_calibration(tokens=13_000)

    decision = prefill_eta.evaluate_admission(
        _cfg(),
        MODEL,
        13_000,
        0.0,
        "low",
        busy_slots=1,
        in_flight_prefills=1,
        free_slot=True,
    )

    assert decision.admit is False
    assert decision.reason == "prefill_eta_exceeds_deadline"
    assert decision.projected_wait_seconds >= decision.prefill_deadline_seconds


def test_direct_free_slot_uplift_still_refuses_the_flat_cold_budget():
    """The flat cold-prefill cap is unchanged on the direct path."""
    _seed_calibration()

    decision = prefill_eta.evaluate_admission(
        _cfg(local_cold_prefill_budget_tokens=5_000),
        MODEL,
        TOKENS,
        0.0,
        "low",
        busy_slots=1,
        in_flight_prefills=1,
        free_slot=True,
    )

    assert decision.admit is False
    assert decision.reason == "prefill_budget_exceeded"


def test_queue_entry_contended_admission_keeps_the_queue_bound():
    """The queue-entry path (no free slot) keeps the 30 s bound."""
    _seed_calibration()

    decision = prefill_eta.evaluate_admission(
        _cfg(),
        MODEL,
        TOKENS,
        0.0,
        "low",
        busy_slots=1,
        in_flight_prefills=1,
    )

    assert decision.admit is False
    assert decision.reason == "eta_exceeds_budget"
    assert decision.bound_seconds == pytest.approx(30.0)


def test_direct_free_slot_uplift_follows_the_rollback_switch():
    """``local_admission_guard_free_gate_deadline_budget: false`` restores 30 s."""
    _seed_calibration()

    decision = prefill_eta.evaluate_admission(
        _cfg(local_admission_guard_free_gate_deadline_budget=False),
        MODEL,
        TOKENS,
        0.0,
        "low",
        busy_slots=1,
        in_flight_prefills=1,
        free_slot=True,
    )

    assert decision.admit is False
    assert decision.reason == "eta_exceeds_budget"
    assert decision.bound_seconds == pytest.approx(30.0)


def test_direct_free_slot_with_legacy_unobserved_gate_keeps_the_queue_bound():
    """A legacy caller that cannot observe the prefill gate is unchanged."""
    _seed_calibration()

    decision = prefill_eta.evaluate_admission(
        _cfg(),
        MODEL,
        TOKENS,
        0.0,
        "low",
        busy_slots=1,
        free_slot=True,
    )

    assert decision.admit is False
    assert decision.reason == "eta_exceeds_budget"
    assert decision.bound_seconds == pytest.approx(30.0)


def test_direct_free_slot_with_free_gate_still_uses_the_deadline_bound():
    """The pre-existing ``gate_occupancy == 0`` branch is unchanged."""
    _seed_calibration()

    decision = prefill_eta.evaluate_admission(
        _cfg(),
        MODEL,
        TOKENS,
        0.0,
        "low",
        busy_slots=0,
        in_flight_prefills=0,
        free_slot=True,
    )

    assert decision.admit is True
    assert decision.reason == "within_budget"
    assert decision.gate_occupancy == 0
    assert decision.bound_seconds == pytest.approx(114.0)


@pytest.mark.asyncio
async def test_provider_direct_guard_passes_free_slot_to_the_bound():
    """The direct dispatch caller's ``free_slot=True`` reaches the bound."""
    _seed_calibration()

    with (
        patch("proxy.provider.expected_cached_ratio", lambda *a, **k: 0.0),
        patch(
            "proxy.provider._resolve_eta_residency",
            lambda *a, **k: (None, None),
        ),
        patch("proxy.provider._local_gate_occupancy", lambda *a, **k: (1, 1)),
        patch("proxy.provider._local_occupant_occupancy", lambda *a, **k: None),
    ):
        direct = await provider._prefill_admission_guard(
            _cfg(),
            {"name": "local-llama", "llama_model": MODEL},
            TOKENS,
            "session-direct",
            priority="low",
            max_local=2,
            endpoint="http://localhost:8080",
            reason_label="eta_exceeds_budget_direct",
            free_slot=True,
        )
        queued = await provider._prefill_admission_guard(
            _cfg(),
            {"name": "local-llama", "llama_model": MODEL},
            TOKENS,
            "session-queue",
            priority="low",
            max_local=2,
            endpoint="http://localhost:8080",
        )

    assert direct is not None
    assert direct.admit is True
    assert direct.bound_seconds == pytest.approx(114.0)
    assert queued is not None
    assert queued.admit is False
    assert queued.reason == "eta_exceeds_budget"
    assert queued.bound_seconds == pytest.approx(30.0)
