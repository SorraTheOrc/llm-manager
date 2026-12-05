"""Priced components on the admission decision and its log line
(LP-0MWLZGI7B0097D15).

A refusal — or a surprising admit — must be reconcilable arithmetically from
the single ``local_admission_guard`` line, without re-deriving the calibration:

    base_prefill_ms
      + coded_tokens       * coded_ms_per_token
      + new_tokens         * prefill_ms_per_token
    == eta_prefill_s * 1000

Acceptance criteria covered here:

- AC1: ``AdmissionDecision`` carries ``coded_tokens``, ``coded_ms_per_token``,
  ``prefill_ms_per_token`` (and ``base_prefill_ms``), populated from the
  coefficients that actually priced the request, and ``0.0`` on the decisions
  that never costed the prompt (no priced ETA: ``policy_off``, ``no_budget``,
  the token-count refusals).
- AC2: the ``local_admission_guard`` line exposes ``coded_tokens=``,
  ``coded_ms_per_token=`` and ``prefill_ms_per_token=`` while keeping every
  pre-existing field and the historical meaning of ``eta_prefill_s``.
- AC3: the logged components reconcile to ``eta_prefill_s`` for a warm case,
  a cold case and a measured-basis case.
"""

from __future__ import annotations

import logging
import re

import pytest

from proxy import prefill_eta

MODEL = "Qwen3"

#: The line is rounded (`eta_prefill_s=%.1f`), so a reconciliation read back
#: from the text can differ from the exact price by half the last digit.
_LOG_RECONCILE_TOLERANCE_S = 0.1


@pytest.fixture(autouse=True)
def _clean_calibration():
    prefill_eta.reset()
    yield
    prefill_eta.reset()


def _cfg(**server_overrides) -> dict:
    server = {
        "session_slot_pool_size": 1,
        "contention_queue_policy": "queue",
        "contention_queue_max_wait_seconds": 60,
        "contention_queue_max_depth": 8,
        # Isolate the pricing behaviour: the deadline bound is covered by
        # tests/test_prefill_eta_deadline.py.
        "local_prefill_deadline_seconds": 0,
    }
    server.update(server_overrides)
    return {"server": server}


# Ground truth for an identifiable bucket-0 window: a per-request overhead,
# a cheap coded rate and the shipped cold rate. Seeding the window from this
# model makes the two per-token rates distinguishable.
_BASE_MS = 200.0
_CODED_MS = 0.05
_PREFILL_MS = 3.9


def _seed_mixed_bucket0(count: int = 2) -> None:
    """Seed bucket 0 with warm and cold shapes (identifiable, calibrated)."""
    for tokens, ratio in ((7049, 0.993), (7999, 0.993), (6000, 0.0), (12000, 0.0)):
        coded = int(tokens * ratio)
        new = tokens - coded
        service_ms = _BASE_MS + _CODED_MS * coded + _PREFILL_MS * new
        for _ in range(count):
            prefill_eta.record_dispatch_sample(MODEL, tokens, ratio, service_ms)


def _seed_cold_bucket(tokens: int, count: int = 6, ms_per_token: float = 3.9) -> None:
    """Seed the genuinely-cold window for *tokens*' bucket (and the solitary one)."""
    for _ in range(count):
        prefill_eta.record_cold_measured_sample(
            MODEL, tokens, 0.0, tokens, tokens * ms_per_token
        )
        prefill_eta.record_dispatch_sample(
            MODEL, tokens, 0.0, tokens * ms_per_token
        )


def _reconcile_seconds(decision: prefill_eta.AdmissionDecision) -> float:
    """The ETA rebuilt from the decision's own priced components."""
    return (
        decision.base_prefill_ms
        + decision.coded_tokens * decision.coded_ms_per_token
        + decision.new_tokens * decision.prefill_ms_per_token
    ) / 1000.0


def _guard_line(caplog) -> str:
    return next(
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("local_admission_guard decision=")
    )


# ---------------------------------------------------------------------------
# AC1/AC3: the decision carries the price it used — warm case
# ---------------------------------------------------------------------------

def test_warm_decision_carries_the_coefficients_that_priced_it():
    """A warm admit reports ``coded_tokens`` and both per-token rates."""
    _seed_mixed_bucket0()
    decision = prefill_eta.evaluate_admission(_cfg(), MODEL, 12_000, 0.9, "low")

    assert decision.calibrated is True
    assert decision.eta_prefill_seconds is not None
    assert decision.eta_prefill_seconds > 0.0
    # ``coded_tokens`` is the exact term the pricer multiplied by
    # ``coded_ms_per_token``: ``prompt_tokens * priced_ratio``.
    assert decision.coded_tokens == pytest.approx(12_000 * 0.9, abs=1e-6)
    assert decision.eta_pricing_ratio == pytest.approx(0.9, abs=1e-6)
    assert decision.coded_ms_per_token > 0.0
    assert decision.prefill_ms_per_token > 0.0
    # The rates are the ones the fitted window produced for this prompt.
    coeffs = prefill_eta.coefficients(MODEL, 12_000, _cfg(), cached_ratio=0.9)
    assert decision.coded_ms_per_token == pytest.approx(
        coeffs.coded_ms_per_token, rel=1e-12
    )
    assert decision.prefill_ms_per_token == pytest.approx(
        coeffs.prefill_ms_per_token, rel=1e-12
    )
    assert decision.base_prefill_ms == pytest.approx(coeffs.base_prefill_ms, rel=1e-12)


def test_warm_components_reconcile_to_the_priced_eta():
    """AC3: the warm components sum to ``eta_prefill_s``."""
    _seed_mixed_bucket0()
    decision = prefill_eta.evaluate_admission(_cfg(), MODEL, 12_000, 0.9, "low")

    assert _reconcile_seconds(decision) == pytest.approx(
        decision.eta_prefill_seconds, rel=1e-9, abs=1e-9
    )


# ---------------------------------------------------------------------------
# AC1/AC3: cold case (a refusal)
# ---------------------------------------------------------------------------

def test_cold_refusal_carries_the_coefficients_that_priced_it():
    """AC3: a cold refusal reconciles from the logged components alone."""
    _seed_cold_bucket(100_000)
    decision = prefill_eta.evaluate_admission(_cfg(), MODEL, 100_000, 0.0, "low")

    assert decision.admit is False
    assert decision.reason in ("eta_exceeds_budget", "prefill_eta_exceeds_safety_budget")
    # A cache-cold prompt sees no coded term; the whole prompt is new tokens.
    assert decision.coded_tokens == pytest.approx(0.0, abs=1e-9)
    assert decision.new_tokens == 100_000
    assert decision.coded_ms_per_token > 0.0
    assert decision.prefill_ms_per_token > 0.0
    assert _reconcile_seconds(decision) == pytest.approx(
        decision.eta_prefill_seconds, rel=1e-9, abs=1e-9
    )


# ---------------------------------------------------------------------------
# AC1/AC3: measured-basis case
# ---------------------------------------------------------------------------

def test_measured_basis_coded_tokens_is_the_measured_prefix():
    """AC3: on the measured basis ``coded_tokens`` is the measured reuse.

    ``priced_ratio = reusable / prompt_tokens``, so the logged ``coded_tokens``
    equals the measured resident prefix — exactly what
    ``eta_pricing_basis=measured`` promises — and the components still
    reconcile.
    """
    _seed_mixed_bucket0()
    _seed_cold_bucket(100_000)
    decision = prefill_eta.evaluate_admission(
        _cfg(), MODEL, 100_000, 0.0, "low", measured_n_past=98_000
    )

    assert decision.eta_pricing_basis == prefill_eta.ETA_PRICING_BASIS_MEASURED
    assert decision.coded_tokens == pytest.approx(98_000.0, abs=1e-6)
    assert decision.new_tokens == 2_000
    assert _reconcile_seconds(decision) == pytest.approx(
        decision.eta_prefill_seconds, rel=1e-9, abs=1e-9
    )


# ---------------------------------------------------------------------------
# AC1: the paths that never costed the prompt report zero, not a guess
# ---------------------------------------------------------------------------

def test_policy_off_decision_reports_no_priced_components():
    """``policy_off`` never costed the prompt ⇒ every component is ``0.0``."""
    _seed_mixed_bucket0()
    decision = prefill_eta.evaluate_admission(
        _cfg(local_admission_guard_policy="off"), MODEL, 12_000, 0.9, "low"
    )

    assert decision.reason == "policy_off"
    assert decision.eta_prefill_seconds is None
    assert decision.coded_tokens == 0.0
    assert decision.coded_ms_per_token == 0.0
    assert decision.prefill_ms_per_token == 0.0
    assert decision.base_prefill_ms == 0.0


def test_token_count_refusal_reports_no_priced_components():
    """The flat cold-prefill cap refuses on a token count, not a price."""
    _seed_mixed_bucket0()
    decision = prefill_eta.evaluate_admission(
        _cfg(local_cold_prefill_budget_tokens=1_000), MODEL, 12_000, 0.9, "low"
    )

    assert decision.reason == "prefill_budget_exceeded"
    assert decision.eta_prefill_seconds is None
    assert decision.coded_tokens == 0.0
    assert decision.coded_ms_per_token == 0.0
    assert decision.prefill_ms_per_token == 0.0


def test_insufficient_samples_still_reports_the_price_it_costed():
    """An inert admit that did cost the prompt keeps its components.

    ``insufficient_samples`` is inert (it never refuses) but the prompt *was*
    priced with the default coefficients and that price is on the decision, so
    the line must remain reconcilable.
    """
    prefill_eta.record_dispatch_sample(MODEL, 12_000, 0.9, 1_000.0)  # 1 sample
    decision = prefill_eta.evaluate_admission(_cfg(), MODEL, 12_000, 0.9, "low")

    assert decision.reason == "insufficient_samples"
    assert decision.eta_prefill_seconds is not None
    assert decision.coded_tokens == pytest.approx(12_000 * 0.9, abs=1e-6)
    assert decision.coded_ms_per_token == prefill_eta.DEFAULT_CODED_MS_PER_TOKEN
    assert decision.prefill_ms_per_token > 0.0
    assert _reconcile_seconds(decision) == pytest.approx(
        decision.eta_prefill_seconds, rel=1e-9, abs=1e-9
    )


# ---------------------------------------------------------------------------
# AC2/AC3: the log line
# ---------------------------------------------------------------------------

#: Every field the line carried before this change. None may be renamed, and
#: the new fields are appended after all of them.
_PRE_EXISTING_FIELDS = (
    "decision=",
    "reason=",
    "enforced=",
    "eta_prefill_s=",
    "eta_occupancy_s=",
    "occupant_hold_s=",
    "projected_wait_s=",
    "budget_s=",
    "bound_s=",
    "deadline_s=",
    "deadline_budget_s=",
    "new_tokens=",
    "budget_tokens=",
    "deadline_capacity_tokens=",
    "capacity_basis=",
    "cold_ms_per_token=",
    "capacity_priced_tokens=",
    "rate_bucket=",
    "contended_samples=",
    "cold_samples=",
    "busy_slots=",
    "in_flight_prefills=",
    "gate_occupancy=",
    "free_slot=",
    "priority=",
    "policy=",
    "model=",
    "samples=",
    "provider=",
    "session=",
    "eta_pricing_basis=",
    "eta_pricing_ratio=",
)


def _logged_float(line: str, field: str) -> float:
    match = re.search(rf"\b{re.escape(field)}=([\d.]+)", line)
    assert match is not None, f"{field} missing from: {line}"
    return float(match.group(1))


def test_guard_line_exposes_the_priced_components_additively(caplog):
    """AC2: the new fields are on the line, after every pre-existing one."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_mixed_bucket0()
    decision = prefill_eta.evaluate_admission(_cfg(), MODEL, 12_000, 0.9, "low")

    prefill_eta.record_guard_decision(decision, session_id="s-components")

    line = _guard_line(caplog)
    for field in _PRE_EXISTING_FIELDS:
        assert field in line, f"pre-existing field {field} dropped from: {line}"
    for field in (
        "coded_tokens=",
        "coded_ms_per_token=",
        "prefill_ms_per_token=",
        "base_prefill_ms=",
    ):
        assert field in line, f"new field {field} missing from: {line}"
    # Additive: the new fields come after the last pre-existing field, so a
    # positional reader keeps the field it always read.
    assert line.index("eta_pricing_ratio=") < line.index("coded_tokens=")
    # ``new_tokens`` keeps its own value and meaning (it is not shadowed).
    assert _logged_float(line, "new_tokens") == float(decision.new_tokens)


def test_guard_line_components_reconcile_for_the_warm_case(caplog):
    """AC3: the logged components rebuild ``eta_prefill_s`` for a warm admit."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_mixed_bucket0()
    decision = prefill_eta.evaluate_admission(_cfg(), MODEL, 12_000, 0.9, "low")

    prefill_eta.record_guard_decision(decision, session_id="s-warm")
    line = _guard_line(caplog)

    rebuilt = (
        _logged_float(line, "base_prefill_ms")
        + _logged_float(line, "coded_tokens")
        * _logged_float(line, "coded_ms_per_token")
        + _logged_float(line, "new_tokens")
        * _logged_float(line, "prefill_ms_per_token")
    ) / 1000.0
    assert rebuilt == pytest.approx(
        _logged_float(line, "eta_prefill_s"), abs=_LOG_RECONCILE_TOLERANCE_S
    )


def test_guard_line_components_reconcile_for_the_cold_case(caplog):
    """AC3: the same identity holds on a cold refusal."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_cold_bucket(100_000)
    decision = prefill_eta.evaluate_admission(_cfg(), MODEL, 100_000, 0.0, "low")

    assert decision.admit is False
    prefill_eta.record_guard_decision(decision, session_id="s-cold")
    line = _guard_line(caplog)

    assert "decision=reject" in line
    rebuilt = (
        _logged_float(line, "base_prefill_ms")
        + _logged_float(line, "coded_tokens")
        * _logged_float(line, "coded_ms_per_token")
        + _logged_float(line, "new_tokens")
        * _logged_float(line, "prefill_ms_per_token")
    ) / 1000.0
    assert rebuilt == pytest.approx(
        _logged_float(line, "eta_prefill_s"), abs=_LOG_RECONCILE_TOLERANCE_S
    )


def test_inert_zero_component_line_reconciles_trivially(caplog):
    """A never-priced decision logs zero components, never a stale rate."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    decision = prefill_eta.evaluate_admission(
        _cfg(local_admission_guard_policy="off"), MODEL, 12_000, 0.9, "low"
    )

    prefill_eta.record_guard_decision(decision, session_id="s-off")
    line = _guard_line(caplog)

    assert _logged_float(line, "coded_tokens") == 0.0
    assert _logged_float(line, "coded_ms_per_token") == 0.0
    assert _logged_float(line, "prefill_ms_per_token") == 0.0
    assert _logged_float(line, "eta_prefill_s") == 0.0
