"""Per-request fixed overhead in the prefill-ETA fit (LP-0MWLZGHN50003SKC).

The pre-change regression fitted two coefficients, so a per-request fixed
overhead was absorbed into the cached per-token rate. With warm samples
dominating, ``coded_ms_per_token`` climbed towards its old 3.0 ms/token ceiling
and a 99 %-cached follow-up (49 new tokens behind a 7.9 k prompt) was priced at
~22.6 s instead of the ~0.4 s it measured.

This module pins the intercept model:

    eta_ms = base_prefill_ms
           + coded_tokens * coded_ms_per_token
           + new_tokens   * prefill_ms_per_token

- AC1: the three coefficients are recovered from an identifiable rolling
  window, and a degenerate window falls back to the legacy two-coefficient fit
  (``base_prefill_ms == 0.0``) so cold pricing stays byte-for-byte.
- AC2: the pinned warm case prices below 5 s, and a fully cached prompt is
  priced at the fixed-overhead bound only (and does not double when the prompt
  doubles at identical ``new_tokens``).
- AC3: the revised cached-rate ceiling clamps the cached coefficient while
  ``MIN_CODED_MS_PER_TOKEN`` still bounds it from below.
- AC4: the percentile uplift scales the token terms only and never inflates the
  intercept.
- AC5: the cold ETA for a 25 k prompt is not reduced.
"""

from __future__ import annotations

import pytest

from proxy import prefill_eta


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
        # Isolate the budget/pricing behaviour (the deadline bound is covered
        # by tests/test_prefill_eta_deadline.py).
        "local_prefill_deadline_seconds": 0,
    }
    server.update(server_overrides)
    return {"server": server}


#: Ground truth for the identifiable mixed window: a 200 ms per-request
#: overhead, near-instant cached service and the shipped cold rate.
_BASE_MS = 200.0
_CODED_MS = 0.05
_PREFILL_MS = 3.9


def _seed_identifiable_window(
    base_ms: float = _BASE_MS,
    coded_ms: float = _CODED_MS,
    prefill_ms: float = _PREFILL_MS,
    count: int = 2,
) -> None:
    """Seed a bucket-0 window with mixed prompt sizes and cache states.

    Each ``(tokens, ratio)`` shape is a distinct point in ``(coded, new)``
    space, so the three coefficients are identifiable; the recorded service is
    generated from the ground-truth model. The canonical ``coded``/``new`` are
    computed exactly as :func:`prefill_eta.record_dispatch_sample` does so the
    seeded service is consistent with the stored sample.
    """
    # (tokens, cached_ratio): two warm, two cold shapes, all in bucket 0.
    for tokens, ratio in ((7049, 0.993), (7999, 0.993), (6000, 0.0), (12000, 0.0)):
        coded = int(tokens * ratio)
        new = tokens - coded
        service_ms = base_ms + coded_ms * coded + prefill_ms * new
        for _ in range(count):
            prefill_eta.record_dispatch_sample("Qwen3", tokens, ratio, service_ms)


# ---------------------------------------------------------------------------
# AC1: three-coefficient fit + degenerate fallback
# ---------------------------------------------------------------------------

def test_fit_recovers_the_per_request_overhead_and_per_token_rates():
    """AC1: an identifiable window yields the intercept and both rates
    (each scaled by the conservatism factor)."""
    _seed_identifiable_window()

    coeffs = prefill_eta.coefficients("Qwen3", 7_900, _cfg())

    assert coeffs.calibrated is True
    assert coeffs.base_prefill_ms == pytest.approx(
        _BASE_MS * prefill_eta.CONSERVATISM_FACTOR, rel=1e-6
    )
    assert coeffs.coded_ms_per_token == pytest.approx(
        _CODED_MS * prefill_eta.CONSERVATISM_FACTOR, rel=1e-6
    )
    assert coeffs.prefill_ms_per_token == pytest.approx(
        _PREFILL_MS * prefill_eta.CONSERVATISM_FACTOR, rel=1e-6
    )


def test_degenerate_window_falls_back_to_the_two_coefficient_fit():
    """AC1: an all-cold, variable-size window cannot identify the intercept.

    It falls back to the legacy through-origin fit: ``base_prefill_ms`` is the
    structural 0.0 of the no-intercept model (whose slope absorbs the
    overhead), and the fitted rate is exactly the legacy least-squares value.
    This is what keeps the conservative/cold rows byte-for-byte unchanged.
    """
    tokens_ms = {6_000: 6_000 * 3.0, 8_000: 8_000 * 4.0, 12_000: 12_000 * 5.0}
    for tokens, service_ms in tokens_ms.items():
        for _ in range(2):
            prefill_eta.record_dispatch_sample("Qwen3", tokens, 0.0, service_ms)

    coeffs = prefill_eta.coefficients("Qwen3", 8_000, _cfg())

    assert coeffs.calibrated is True
    # No intercept on the legacy fallback, and the cached rate keeps its
    # default (the window is every-sample cache-cold).
    assert coeffs.base_prefill_ms == 0.0
    assert coeffs.coded_ms_per_token == prefill_eta.DEFAULT_CODED_MS_PER_TOKEN
    # Legacy through-origin rate: sum(new*ms) / sum(new^2) x conservatism.
    denominator = sum(new * new for new in (6_000, 6_000, 8_000, 8_000, 12_000, 12_000))
    numerator = sum(
        new * ms
        for new, ms in (
            (6_000, tokens_ms[6_000]), (6_000, tokens_ms[6_000]),
            (8_000, tokens_ms[8_000]), (8_000, tokens_ms[8_000]),
            (12_000, tokens_ms[12_000]), (12_000, tokens_ms[12_000]),
        )
    )
    assert coeffs.prefill_ms_per_token == pytest.approx(
        (numerator / denominator) * prefill_eta.CONSERVATISM_FACTOR, rel=1e-9
    )


def test_admission_decision_carries_the_priced_overhead():
    """AC1: ``AdmissionDecision`` carries the intercept it priced with."""
    _seed_identifiable_window()

    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 7_900, 0.994, "low")
    eta, coeffs = prefill_eta.estimate_prefill_seconds("Qwen3", 7_900, 0.994, _cfg())

    assert decision.admit is True
    assert decision.base_prefill_ms == pytest.approx(coeffs.base_prefill_ms)
    assert decision.base_prefill_ms > 0.0
    assert decision.eta_prefill_seconds == pytest.approx(eta)


def test_projected_wait_includes_the_overhead():
    """AC1: the projected wait's own-prefill term includes the intercept."""
    _seed_identifiable_window()

    projected = prefill_eta.projected_wait_seconds("Qwen3", 7_900, 0.994, 0, _cfg())
    eta, coeffs = prefill_eta.estimate_prefill_seconds("Qwen3", 7_900, 0.994, _cfg())

    assert projected.coefficients.base_prefill_ms > 0.0
    assert projected.own_prefill_seconds == pytest.approx(eta)
    assert projected.projected_seconds == pytest.approx(eta)


# ---------------------------------------------------------------------------
# AC2: the warm case and the fixed-overhead bound
# ---------------------------------------------------------------------------

def test_pinned_warm_followup_is_priced_below_five_seconds():
    """AC2 (parent AC1): the 7.9 k / 99 %-cached / 49-new-token prompt.

    The pre-fix two-coefficient arithmetic priced this shape at ~22.6 s once
    the cached coefficient absorbed the fixed overhead; with the intercept it
    costs the near-instant cached service plus one small overhead.
    """
    _seed_identifiable_window()

    # ``estimate_prefill_seconds`` splits a float prompt into coded/new; the
    # pinned shape is the 7.9 k prompt with 49 new tokens.
    coded = 7_900 * 0.994
    new = 7_900 - coded
    eta, coeffs = prefill_eta.estimate_prefill_seconds("Qwen3", 7_900, 0.994, _cfg())

    assert round(new) == 47, "the pinned case must be a ~49-new-token follow-up"
    assert coeffs.calibrated is True
    assert eta < 5.0
    expected_ms = (
        coeffs.base_prefill_ms
        + coded * coeffs.coded_ms_per_token
        + new * coeffs.prefill_ms_per_token
    )
    assert eta == pytest.approx(expected_ms / 1000.0)


def test_fully_cached_prompt_prices_at_the_fixed_overhead_bound_only():
    """AC2 (parent AC2): ``cached_ratio == 1.0`` / ``new_tokens == 0``.

    The price stays under a documented small bound and doubling the prompt at
    identical ``new_tokens`` does not double it (the overhead is per request,
    not per token).
    """
    _seed_identifiable_window()

    eta, coeffs = prefill_eta.estimate_prefill_seconds("Qwen3", 7_900, 1.0, _cfg())
    eta_double, _ = prefill_eta.estimate_prefill_seconds("Qwen3", 15_800, 1.0, _cfg())

    assert coeffs.calibrated is True
    assert eta < 2.0
    assert eta_double < 4.0
    # Doubling the prompt cannot double the ETA: it increases only the cheap
    # cached term, never the per-request overhead.
    assert eta_double < 2.0 * eta


# ---------------------------------------------------------------------------
# AC3: revised cached-rate ceiling
# ---------------------------------------------------------------------------

def test_cached_rate_ceiling_is_revised_and_the_floor_is_unchanged():
    """AC3: the cached-rate ceiling is lowered with the intercept present; the
    floor still bounds the cached rate from below."""
    assert prefill_eta.MAX_CODED_MS_PER_TOKEN == 0.5
    assert prefill_eta.MAX_CODED_MS_PER_TOKEN < 3.0, "ceiling must be revised down"
    assert prefill_eta.MIN_CODED_MS_PER_TOKEN == 0.05
    assert prefill_eta.MIN_BASE_PREFILL_MS <= prefill_eta.DEFAULT_BASE_PREFILL_MS
    assert prefill_eta.DEFAULT_BASE_PREFILL_MS <= prefill_eta.MAX_BASE_PREFILL_MS


def test_fitted_cached_rate_is_clamped_to_the_revised_ceiling():
    """AC3: an over-priced cached fit is clamped to the revised range while the
    intercept is still fitted, so warm service cannot masquerade as a cold
    rate."""
    # A window whose cached service is far above plausible: the fitted coded
    # rate (5.0 x 1.2 = 6.0 ms/token) must clamp to the revised ceiling.
    _seed_identifiable_window(coded_ms=5.0)

    coeffs = prefill_eta.coefficients("Qwen3", 7_900, _cfg())

    assert coeffs.calibrated is True
    assert coeffs.coded_ms_per_token == prefill_eta.MAX_CODED_MS_PER_TOKEN
    assert coeffs.coded_ms_per_token >= prefill_eta.MIN_CODED_MS_PER_TOKEN
    # The intercept is still fitted independently of the cached-rate clamp.
    assert coeffs.base_prefill_ms == pytest.approx(
        _BASE_MS * prefill_eta.CONSERVATISM_FACTOR, rel=1e-6
    )


# ---------------------------------------------------------------------------
# AC4: the percentile uplift never inflates the fixed overhead
# ---------------------------------------------------------------------------

def _seed_cold_identifiable_window() -> None:
    """Seed the cold window with an identifiable intercept and a heavy tail.

    Shapes share a 60 k prompt size (one bucket) but vary cache state and
    ``processed`` so ``(coded, new)`` is full-rank. Services come from the
    ground-truth model; four small samples against two large ones give the
    window a right tail wide enough to trigger the conservative uplift.
    """
    base_ms, coded_ms, prefill_ms = 300.0, 0.05, 3.9
    for coded, new, count in (
        (1_000, 32_000, 4),
        (3_000, 50_000, 1),
        (5_000, 63_000, 1),
    ):
        ratio = coded / 60_000
        service_ms = base_ms + coded_ms * coded + prefill_ms * new
        for _ in range(count):
            prefill_eta.record_cold_measured_sample(
                "Qwen3", 60_000, ratio, new, service_ms
            )


def test_percentile_uplift_scales_token_terms_only():
    """AC4: the uplift multiplies the token terms and leaves the intercept
    exactly as fitted, so a warm prompt at the percentile floor is not
    re-inflated by the fixed overhead."""
    _seed_cold_identifiable_window()

    uplifted = prefill_eta.coefficients("Qwen3", 32_768, _cfg())
    rollback = prefill_eta.coefficients(
        "Qwen3", 32_768, _cfg(local_admission_guard_eta_percentile=0)
    )

    assert uplifted.calibrated is True
    assert uplifted.uplift > 1.0
    assert uplifted.percentile_ms is not None
    # The fixed overhead is identical with and without the uplift ...
    assert uplifted.base_prefill_ms == rollback.base_prefill_ms
    assert uplifted.base_prefill_ms > 0.0
    # ... and both token terms carry exactly the uplift factor (no clamping).
    assert uplifted.coded_ms_per_token == pytest.approx(
        rollback.coded_ms_per_token * uplifted.uplift, rel=1e-9
    )
    assert uplifted.prefill_ms_per_token == pytest.approx(
        rollback.prefill_ms_per_token * uplifted.uplift, rel=1e-9
    )
    # The intercept is never multiplied by the uplift.
    assert uplifted.base_prefill_ms != pytest.approx(
        rollback.base_prefill_ms * uplifted.uplift
    )


# ---------------------------------------------------------------------------
# AC5: cold pricing is not reduced
# ---------------------------------------------------------------------------

def test_cold_eta_for_a_25k_prompt_is_not_reduced():
    """AC5 (parent AC5): a 25 k cache-cold prompt keeps its pre-change ETA.

    25 k is below the conservative floor, so it prices from the mixed window;
    the all-cold window is the degenerate fallback (no intercept), and the ETA
    is exactly ``25_000 * 3.9 * 1.2 ms = 117 s`` — never reduced.
    """
    for _ in range(6):
        prefill_eta.record_dispatch_sample("Qwen3", 25_000, 0.0, 25_000 * 3.9)

    eta, coeffs = prefill_eta.estimate_prefill_seconds("Qwen3", 25_000, 0.0, _cfg())

    assert coeffs.base_prefill_ms == 0.0
    assert eta == pytest.approx(
        25_000 * prefill_eta.DEFAULT_PREFILL_MS_PER_TOKEN
        * prefill_eta.CONSERVATISM_FACTOR / 1000.0
    )
    assert eta == pytest.approx(117.0)
