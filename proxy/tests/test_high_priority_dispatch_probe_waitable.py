"""High-priority dispatch admission probes are waitable, not budget_s=0 refusals.

LP-0MXRHA5NO0051675. The 2026-12-17 02:35 dispatch probes (``estimated_tokens=9600``,
``priority=high`` — the downtime mapping of a critical work item) were refused
``prefill_eta_exceeds_deadline`` with ``budget_s=0.0`` while one of two slots
was busy. ``high`` never queues, so its queue-wait budget is 0 by definition;
the guard bounds it by the prefill deadline and its deadline-relative safety
budget instead.

The proxy-side semantics pinned here:

- a high-priority probe that finds a FREE, unoccupied prefill gate and whose
  own prefill fits the deadline is admitted (the free slot absorbs it);
- a high-priority probe whose own prefill fits but whose projected wait is
  pushed over the bound by an occupied prefill gate is a *waitable* temporal
  deferral — ``reason=eta_exceeds_budget`` carrying the enforced bound as
  ``budget_s`` (non-zero) and a bounded ``retry_after_s``;
- genuinely oversized prompts (over the cold-prefill cap / deadline capacity)
  and prompts whose OWN prefill exceeds the deadline keep the existing reason
  vocabulary;
- low/medium behaviour is unchanged.
"""

from __future__ import annotations

import pytest

from proxy import admission_reserve, prefill_eta

MODEL = "Qwen"
PROBE_TOKENS = 9_600
DEADLINE = 180.0
SAFETY_FRACTION = 0.95
EFFECTIVE_BOUND = DEADLINE * SAFETY_FRACTION  # 171 s
COLD_CAP = 25_000


def _cfg(**server_overrides) -> dict:
    """The shipped guard settings for the incident configuration."""
    server = {
        "local_admission_guard_policy": "reject",
        "local_admission_guard_min_samples": 5,
        "local_prefill_deadline_seconds": DEADLINE,
        "local_admission_guard_budget_safety_fraction": SAFETY_FRACTION,
        "local_admission_guard_free_gate_deadline_budget": True,
        "local_cold_prefill_budget_tokens": COLD_CAP,
        "contention_queue_max_wait_seconds": 30,
        "local_dispatch_kind_min_free_slots": {"implement": 1},
    }
    server.update(server_overrides)
    return {"server": server}


def _calibrate(rate_ms_per_token: float = 1.46, tokens: int = PROBE_TOKENS) -> None:
    """Seed a calibrated solitary window (the probe prices ~14 s)."""
    for _ in range(6):
        prefill_eta.record_dispatch_sample(
            MODEL, tokens, 0.0, tokens * rate_ms_per_token, contended=False
        )


@pytest.fixture(autouse=True)
def _isolate_state():
    prefill_eta.reset()
    admission_reserve.reset()
    yield
    prefill_eta.reset()
    admission_reserve.reset()


def _probe(**overrides) -> dict:
    body = {
        "estimated_tokens": PROBE_TOKENS,
        "priority": "high",
        "kind": "implement",
        "dry_run": True,
    }
    body.update(overrides)
    return body


def test_high_priority_probe_admits_with_one_busy_slot_and_one_free():
    """AC1: the free slot absorbs the probe when its own prefill fits."""
    _calibrate()

    status, payload = admission_reserve.reserve(
        _probe(),
        _cfg(),
        model=MODEL,
        busy_slots=1,
        in_flight_prefills=0,
        occupant_prefill_seconds=0.0,
        total_slots=2,
    )

    assert status == 200
    assert payload["admit"] is True
    assert payload["reason"] != "prefill_eta_exceeds_deadline"
    assert payload["projected_wait_s"] < DEADLINE
    assert payload["free_slots"] == 1
    assert payload["kind_applied"] == "implement"
    assert payload["admission_bound_s"] == pytest.approx(EFFECTIVE_BOUND, abs=0.1)


def test_high_priority_probe_ignores_a_stale_hold_when_the_gate_is_observed_free():
    """AC1: an observed free prefill gate has no occupant to wait behind.

    A foreign record still lacking ``first_byte_seen`` can price a stale lease
    hold (~980 s in the incident); when the occupancy probe observed NO
    prefill in flight, claiming one is ahead contradicts the gate observation
    and must not price a never-queue request out of the free slot.
    """
    _calibrate()

    status, payload = admission_reserve.reserve(
        _probe(),
        _cfg(),
        model=MODEL,
        busy_slots=1,
        in_flight_prefills=0,
        occupant_prefill_seconds=982.0,
        total_slots=2,
    )

    assert status == 200
    assert payload["admit"] is True
    assert payload["projected_wait_s"] < DEADLINE


def test_high_priority_probe_behind_an_occupied_prefill_gate_is_waitable():
    """AC1: an own-prefill that fits, pushed over by the gate, defers waitably."""
    _calibrate()

    status, payload = admission_reserve.reserve(
        _probe(),
        _cfg(),
        model=MODEL,
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=982.0,
        total_slots=2,
    )

    assert status == 429
    assert payload["admit"] is False
    # Waitable temporal deferral, NOT the deadline refusal with budget_s=0.0.
    assert payload["reason"] == "eta_exceeds_budget"
    assert payload["reason"] != "prefill_eta_exceeds_deadline"
    assert payload["budget_s"] == pytest.approx(EFFECTIVE_BOUND, abs=0.1)
    assert payload["budget_s"] > 0.0
    assert payload["admission_bound_s"] == pytest.approx(EFFECTIVE_BOUND, abs=0.1)
    # Bounded retry advice derived from the real overshoot, not the own ETA.
    assert 1 <= payload["retry_after_s"] <= 60
    assert payload["retry_after_s"] == 60
    assert payload["free_slots"] == 1
    assert payload["kind_applied"] == "implement"


def test_high_priority_probe_refused_over_the_cold_prefill_cap():
    """AC2: a prompt over the flat cold-prefill cap keeps its own refusal."""
    _calibrate(tokens=30_000)

    status, payload = admission_reserve.reserve(
        _probe(estimated_tokens=30_000),
        _cfg(),
        model=MODEL,
        busy_slots=1,
        in_flight_prefills=0,
        occupant_prefill_seconds=0.0,
        total_slots=2,
    )

    assert status == 429
    assert payload["admit"] is False
    assert payload["reason"] == "prefill_budget_exceeded"


def test_high_priority_probe_refused_above_deadline_token_capacity():
    """AC2: a prompt above the deadline's token capacity stays refused."""
    _calibrate(rate_ms_per_token=3.9, tokens=60_000)
    for _ in range(6):
        prefill_eta.record_cold_measured_sample(
            MODEL, 60_000, 0.0, 60_000, 60_000 * 3.9
        )

    status, payload = admission_reserve.reserve(
        _probe(estimated_tokens=60_000),
        _cfg(local_cold_prefill_budget_tokens=100_000),
        model=MODEL,
        busy_slots=1,
        in_flight_prefills=0,
        occupant_prefill_seconds=0.0,
        total_slots=2,
    )

    assert status == 429
    assert payload["admit"] is False
    assert payload["reason"] in (
        "prefill_eta_exceeds_deadline",
        "prefill_eta_exceeds_safety_budget",
        "prefill_eta_exceeds_capacity",
        "prefill_budget_exceeded",
    )


def test_high_priority_own_prefill_over_the_deadline_keeps_the_deadline_reason():
    """The reclassification is only for waits the occupied gate caused."""
    _calibrate(rate_ms_per_token=3.9, tokens=60_000)
    for _ in range(6):
        prefill_eta.record_cold_measured_sample(
            MODEL, 60_000, 0.0, 60_000, 60_000 * 3.9
        )

    status, payload = admission_reserve.reserve(
        _probe(estimated_tokens=60_000),
        _cfg(local_cold_prefill_budget_tokens=100_000),
        model=MODEL,
        busy_slots=0,
        in_flight_prefills=0,
        occupant_prefill_seconds=0.0,
        total_slots=2,
    )

    assert status == 429
    assert payload["admit"] is False
    assert payload["reason"] in (
        "prefill_eta_exceeds_deadline",
        "prefill_eta_exceeds_safety_budget",
    )


@pytest.mark.parametrize("priority", ["low", "medium"])
def test_low_and_medium_probe_refusals_are_unchanged(priority):
    """AC3: low/medium keep their queue-budget refusal and eta-based hint."""
    _calibrate()

    status, payload = admission_reserve.reserve(
        _probe(priority=priority),
        _cfg(),
        model=MODEL,
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=982.0,
        total_slots=2,
    )

    assert status == 429
    assert payload["admit"] is False
    assert payload["reason"] == "prefill_eta_exceeds_deadline"
    assert payload["budget_s"] == pytest.approx(30.0, abs=0.1)
    assert payload["queue_eta_s"] > DEADLINE
    # The historical eta-derived hint (own ETA ~14 s minus the 30 s budget).
    assert payload["retry_after_s"] == 1


def test_low_priority_queue_budget_refusal_is_unchanged():
    """AC3: a low/medium refusal against the queue budget keeps its shape."""
    _calibrate()

    # Own prefill only (~14 s) is inside 30 s; behind the occupied gate the
    # projected wait (~28 s) still fits the 30 s queue budget -> admit path
    # exercised separately. Here make the gate hold big enough for the queue
    # budget to refuse (own eta 14 s > 30? no: force eta over the budget).
    _calibrate(rate_ms_per_token=3.9, tokens=PROBE_TOKENS)

    status, payload = admission_reserve.reserve(
        _probe(priority="low"),
        _cfg(),
        model=MODEL,
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=0.0,
        total_slots=2,
    )

    assert status == 429
    assert payload["reason"] == "eta_exceeds_budget"
    assert payload["budget_s"] == pytest.approx(30.0, abs=0.1)


def test_decision_level_high_priority_deferral_reports_the_enforced_bound():
    """The guard decision itself carries the waitable shape (in-loop parity)."""
    _calibrate()

    decision = prefill_eta.evaluate_admission(
        _cfg(),
        MODEL,
        PROBE_TOKENS,
        0.0,
        "high",
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=982.0,
    )

    assert decision.admit is False
    assert decision.active is True
    assert decision.reason == "eta_exceeds_budget"
    assert decision.budget_seconds == pytest.approx(EFFECTIVE_BOUND, abs=0.1)
    assert decision.bound_seconds == pytest.approx(EFFECTIVE_BOUND, abs=0.1)


def test_high_priority_observe_policy_admits_the_waitable_deferral():
    _calibrate()

    decision = prefill_eta.evaluate_admission(
        _cfg(local_admission_guard_policy="observe"),
        MODEL,
        PROBE_TOKENS,
        0.0,
        "high",
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=982.0,
    )

    assert decision.admit is True
    assert decision.reason == "eta_exceeds_budget"
