"""Budget measured occupant service, not the adaptive lease ceiling
(LP-0MWL0LX3B004U3OR).

Root cause: ``_live_prefill_remaining_seconds`` priced each live occupant at
``max(measured remaining prefill, remaining dispatch-lease hold)``. The lease
hold is an adaptive *retention* ceiling (base 180 s + estimated prompt tokens x
0.015 s, capped at 1500 s), ~4x the measured prefill rate, so a nearly-done
occupant was priced at its minutes-long ceiling. Measured 2026-11-17 18:12:56:
a 49-new-token follow-up turn was refused at ``occupant_hold_s=316.9`` (the
occupant's lease) against an occupant that served its first byte 3.7 s after
dispatch.

The fix caps the lease hold by ``max(R * k, FLOOR)`` -- the occupant's measured
remaining prefill ``R`` -- while keeping the raw ceiling for a record with
**no** measured progress signal (the ``LP-0MVV29YDQ00437N6`` under-pricing
cure).

AC map:

- **AC1 / AC2** -- the incident regression and the ``max(R * k, FLOOR)`` bound.
- **AC3** -- a no-signal occupant still prices its lease ceiling (cure kept).
- **AC4** -- the guard log exposes the priced components (service vs lease).
- **AC5** -- inactive / first-byte records contribute nothing.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest
from proxy.router_helpers import (
    OCCUPANT_LEASE_HOLD_FLOOR_SECONDS,
    OCCUPANT_LEASE_HOLD_SERVICE_MULTIPLIER,
    _live_prefill_occupancy,
    _live_prefill_remaining_seconds,
    _occupant_hold_breakdown,
    _occupant_prefill_remaining_seconds,
)

from proxy import prefill_eta

_MODEL = "Qwen3"
#: The seeded contended rate (ms/token). The estimator applies its own
#: conservatism factor on top; every assertion is a bound, never an exact fit.
_MS_PER_TOKEN = 2.5
_BUCKET0_SEED_TOKENS = 8_000
_BUCKET1_SEED_TOKENS = 40_000


def _cfg(**server_overrides) -> dict:
    server = {
        "session_slot_pool_size": 2,
        "contention_queue_policy": "queue",
        "contention_queue_max_wait_seconds": 180,
        "contention_queue_max_depth": 2,
        "local_prefill_deadline_seconds": 180,
        # The incident's log showed ``deadline_budget_s=171.0`` (0.95 x 180).
        "local_admission_guard_budget_safety_fraction": 0.95,
    }
    server.update(server_overrides)
    return {"provider_cooldown_seconds": 60, "server": server}


@pytest.fixture(autouse=True)
def _clean_calibration():
    prefill_eta.reset()
    yield
    prefill_eta.reset()


def _seed(*token_counts: int) -> None:
    """Calibrate the solitary and contended windows for each bucket.

    The cold measured window is seeded too: a ``new_tokens`` at or above
    ``COLD_MIN_PROCESSED_TOKENS`` is re-priced from it (the same re-basis the
    ``test_occupant_remaining_rebase`` fixtures apply).
    """
    for tokens in token_counts:
        for _ in range(6):
            prefill_eta.record_dispatch_sample(
                _MODEL, tokens, 0.0, tokens * _MS_PER_TOKEN, contended=True
            )
            prefill_eta.record_dispatch_sample(
                _MODEL, tokens, 0.0, tokens * _MS_PER_TOKEN
            )
            prefill_eta.record_cold_measured_sample(
                _MODEL, tokens, 0.0, tokens, tokens * _MS_PER_TOKEN
            )


def _occupant(
    *,
    new_tokens,
    now: float,
    started_ago: float = 2.0,
    lease_away: float | None = None,
    eta: float = 120.0,
    first_byte: bool = False,
    active: bool = True,
) -> dict:
    """A live dispatch record shaped like the proxy's ``_dispatch_evidence``."""
    record = {
        "active": active,
        "first_byte_seen": first_byte,
        "eta_prefill_s": eta,
        "started_at": now - started_ago,
        "new_tokens": new_tokens,
        "cached_ratio": 0.0,
        "model_name": _MODEL,
        "endpoint": None,
        "backend": "http://192.0.2.9:8080",
    }
    if lease_away is not None:
        record["expires_at"] = now + lease_away
    return record


def _srv(records: dict) -> SimpleNamespace:
    return SimpleNamespace(local_dispatch_records=records)


# ---------------------------------------------------------------------------
# AC1 / AC2 -- the incident: measured service bounds the lease ceiling
# ---------------------------------------------------------------------------

def test_incident_small_newcomer_is_admitted_despite_the_lease_ceiling():
    """The 2026-11-17 18:12:56 shape: a nearly-done occupant whose adaptive
    lease ceiling is ~317 s must not price a 49-new-token newcomer out.

    Before the fix the occupant contributed its raw lease (317 s), so the
    newcomer's projected wait cleared the deadline budget and it was refused
    with ``prefill_eta_exceeds_deadline``. After the fix the same record prices
    at the measured remaining prefill bound.
    """
    _seed(_BUCKET0_SEED_TOKENS)
    now = time.monotonic()
    # 2 s into a 9k-token prefill; adaptive lease = 180 + 9000 x 0.015 ~= 315 s.
    occupant = _occupant(new_tokens=9_000, started_ago=2.0, now=now, lease_away=317.0)
    service = _occupant_prefill_remaining_seconds(occupant, None, now)
    assert service is not None

    occupancy = _live_prefill_remaining_seconds(_srv({"occ": occupant}), now=now)

    # Never the raw ceiling; bounded by max(R*k, floor) and at least R.
    assert occupancy < 317.0
    assert occupancy >= service - 0.05
    assert occupancy <= (
        max(
            service * OCCUPANT_LEASE_HOLD_SERVICE_MULTIPLIER,
            OCCUPANT_LEASE_HOLD_FLOOR_SECONDS,
        )
        + 0.05
    )

    decision = prefill_eta.evaluate_admission(
        _cfg(),
        _MODEL,
        49,
        0.0,
        "low",
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=occupancy,
    )
    assert decision.admit is True, decision
    assert decision.reason != "prefill_eta_exceeds_deadline"
    # AC2: the newcomer's own prefill, plus the bounded occupant, fits the
    # deadline budget the incident refused against.
    assert decision.projected_wait_seconds < decision.deadline_budget_seconds

    # Control: pricing the raw ceiling is exactly the incident refusal.
    control = prefill_eta.evaluate_admission(
        _cfg(),
        _MODEL,
        49,
        0.0,
        "low",
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=317.0,
    )
    assert control.admit is False
    assert control.projected_wait_seconds >= control.deadline_budget_seconds


def test_priced_term_is_bounded_by_the_measured_service():
    """AC1: for measured remaining prefill ``R`` the term is
    ``R <= priced <= max(R*k, floor)`` -- never the raw ``expires_at``."""
    _seed(_BUCKET0_SEED_TOKENS, _BUCKET1_SEED_TOKENS)
    now = time.monotonic()
    for new_tokens, lease_away in (
        (500, 300.0),
        (2_000, 317.0),
        (9_000, 317.0),
        (20_000, 100.0),
        (60_000, 5.0),
    ):
        record = _occupant(
            new_tokens=new_tokens,
            started_ago=2.0,
            now=now,
            lease_away=lease_away,
        )
        service = _occupant_prefill_remaining_seconds(record, None, now)
        assert service is not None, new_tokens
        measured_service, lease, priced = _occupant_hold_breakdown(record, None, now)

        assert measured_service == pytest.approx(service)
        assert lease == pytest.approx(lease_away, abs=0.5)
        assert priced >= service - 0.05
        assert priced <= (
            max(
                service * OCCUPANT_LEASE_HOLD_SERVICE_MULTIPLIER,
                OCCUPANT_LEASE_HOLD_FLOOR_SECONDS,
            )
            + 0.05
        )


# ---------------------------------------------------------------------------
# AC3 -- the LP-0MVV29YDQ00437N6 under-pricing cure is preserved
# ---------------------------------------------------------------------------

def test_no_progress_signal_keeps_the_raw_lease_ceiling():
    """AC3: an occupant whose remaining prefill is *unobservable* must still be
    priced at its lease ceiling -- the cure must never be relaxed to zero."""
    _seed(_BUCKET0_SEED_TOKENS)
    now = time.monotonic()
    record = _occupant(new_tokens=None, started_ago=2.0, now=now, lease_away=45.0)

    assert _occupant_prefill_remaining_seconds(record, None, now) is None
    assert _live_prefill_remaining_seconds(
        _srv({"occ": record}), now=now
    ) == pytest.approx(45.0, abs=0.5)


def test_no_signal_lease_beyond_the_budget_still_refuses():
    """AC3: the 2026-10-28 cure still refuses a queue that the holder's lease
    outlasts -- the new bound only applies to *measured* progress."""
    _seed(_BUCKET0_SEED_TOKENS)
    now = time.monotonic()
    record = _occupant(new_tokens=None, now=now, lease_away=200.0)
    hold = _live_prefill_remaining_seconds(_srv({"occ": record}), now=now)

    decision = prefill_eta.evaluate_admission(
        # A long deadline leaves the queue-wait budget as the binding bound, so
        # the refusal is attributable to the queue term, not the deadline.
        _cfg(contention_queue_max_wait_seconds=30, local_prefill_deadline_seconds=600),
        _MODEL,
        49,
        0.0,
        "low",
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=hold,
    )

    assert decision.admit is False
    assert decision.reason == "eta_exceeds_budget"


# ---------------------------------------------------------------------------
# AC4 -- the priced components are attributable from one log line
# ---------------------------------------------------------------------------

def test_breakdown_sums_the_components_across_records():
    """AC4: the worker returns the measured service, raw lease and priced term
    split per component, summed over the live occupants."""
    _seed(_BUCKET0_SEED_TOKENS)
    now = time.monotonic()
    measured = _occupant(new_tokens=2_000, started_ago=2.0, now=now, lease_away=200.0)
    no_signal = _occupant(new_tokens=None, started_ago=1.0, now=now, lease_away=30.0)

    occ = _live_prefill_occupancy(_srv({"a": measured, "b": no_signal}), now=now)

    a_service, a_lease, a_priced = _occupant_hold_breakdown(measured, None, now)
    b_service, b_lease, b_priced = _occupant_hold_breakdown(no_signal, None, now)

    assert occ.measured_service_seconds == pytest.approx(a_service + b_service)
    assert occ.lease_hold_seconds == pytest.approx(a_lease + b_lease, abs=0.5)
    assert occ.total_seconds == pytest.approx(a_priced + b_priced, abs=0.5)


def _guard_line(caplog) -> str:
    return next(
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("local_admission_guard")
    )


def test_guard_log_exposes_the_priced_components(caplog):
    """AC4: ``occupant_service_s`` vs ``occupant_lease_s`` proves an over-priced
    refusal from one line -- minutes of lease against seconds of measured
    service with a small priced hold."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed(_BUCKET0_SEED_TOKENS)
    decision = prefill_eta.evaluate_admission(
        _cfg(),
        _MODEL,
        49,
        0.0,
        "low",
        busy_slots=1,
        in_flight_prefills=1,
        occupant_prefill_seconds=15.0,
    )

    prefill_eta.record_guard_decision(
        decision,
        session_id="s-incident",
        occupant_service_seconds=2.5,
        occupant_lease_seconds=317.0,
    )

    line = _guard_line(caplog)
    assert "occupant_hold_s=15.0" in line
    assert "occupant_service_s=2.5" in line
    assert "occupant_lease_s=317.0" in line


# ---------------------------------------------------------------------------
# AC5 -- the existing filter is unchanged
# ---------------------------------------------------------------------------

def test_inactive_and_first_byte_records_contribute_nothing():
    """AC5: an inactive record or one that already served its first byte owes
    no occupancy, whatever its lease says."""
    _seed(_BUCKET0_SEED_TOKENS)
    now = time.monotonic()
    records = {
        "inactive": _occupant(
            new_tokens=9_000, now=now, lease_away=300.0, active=False
        ),
        "generating": _occupant(
            new_tokens=9_000, now=now, lease_away=300.0, first_byte=True
        ),
    }

    assert _live_prefill_remaining_seconds(_srv(records), now=now) == 0.0
