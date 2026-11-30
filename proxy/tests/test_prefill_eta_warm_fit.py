"""Warm-prompt calibration pins: the 22.6 s failure mode (LP-0MWLZGGH30032K4E).

Parent: LP-0MWL0VHOY0065EI8 — a warm 99 %-cached follow-up (49 new tokens
behind a 7.9 k prompt) was priced near the cold rate (``eta_prefill_s=22.6``
against a measured first byte of 436 ms), so it was refused behind any
occupant and unattended dispatched panes died after a handful of turns.

This module is the calibration *pin* for that failure mode and for the target
numbers the intercept fit (LP-0MWLZGHN50003SKC) must deliver:

- AC1: the PRE-FIX two-coefficient arithmetic (``coded*coded_ms +
  new*prefill_ms``, old 3.0 ms/token cached ceiling) reproduces **22.6 s**
  from a seeded warm-dominant window, documented here as the failure mode.
- AC2 (parent AC1/AC2): a warm request whose bucket measures sub-second
  service prices well under 5 s, within the documented conservatism factor of
  that measured service; a fully cached prompt prices at the fixed-overhead
  bound only and does not double when the prompt doubles at identical
  ``new_tokens``.
- AC3 (parent AC3): admission parity — for a calibrated window, every warm row
  (``cached_ratio >= 0.95``) is priced at or below the documented conservatism
  factor of its own ``dispatch_first_byte_ms``.
- AC5: cold pricing is pinned, not reduced — a 25 k cache-cold prompt keeps its
  previous ETA (``test_prefill_eta_conservative.py`` and
  ``test_prefill_eta_cold_fit.py`` are unaffected by this module and stay
  green in the same run).

Both seeded windows go through the public recording API
(:func:`prefill_eta.record_dispatch_sample`) so the production fit path is
what is exercised, never a poke at private state.
"""

from __future__ import annotations

import pytest

from proxy import prefill_eta

# ---------------------------------------------------------------------------
# Documented constants (provenance for every bound asserted below)
# ---------------------------------------------------------------------------

#: Pinned warm follow-up shape: a 7.9 k prompt with 49 new tokens, i.e. a
#: ``cached_ratio`` of ~0.994 — the shape the production guard refused.
PINNED_TOKENS = 7_900
PINNED_NEW_TOKENS = 49
PINNED_CACHED_RATIO = 1.0 - PINNED_NEW_TOKENS / PINNED_TOKENS
#: Measured ``dispatch_first_byte_ms`` of the pinned follow-up (production
#: observation 2026-11-17): ~0.04 ms/token, i.e. near-instant cached service.
PINNED_MEASURED_SERVICE_MS = 436.0

#: The pre-fix cached-token ceiling (revised to ``MAX_CODED_MS_PER_TOKEN`` by
#: LP-0MWLZGHN50003SKC). A warm-dominated window pushed the fitted cached rate
#: towards this value, which is what absorbed the per-request fixed overhead.
LEGACY_MAX_CODED_MS_PER_TOKEN = 3.0
#: The pre-conservatism cached/prefill rates the PRE-FIX warm-dominant window
#: fitted. ``2.38 ms/token`` is ~61 % of the 3.9 ms/token cold rate; with the
#: 1.2 conservatism factor it becomes 2.856 ms/token (73 % of cold) — the
#: "priced at ~74 % of cold rate" figure in the parent brief.
LEGACY_FITTED_CODED_MS_PER_TOKEN = 2.38
LEGACY_FITTED_PREFILL_MS_PER_TOKEN = 3.25
#: The pre-fix own-prefill ETA the parent brief recorded for the pinned shape.
LEGACY_FAILURE_ETA_S = 22.6
#: "Near cold rate" for the assertion below: the pre-fix price must be at
#: least this many times the measured service (it was ~52x).
NEAR_COLD_RATE_MIN_FACTOR = 20.0

#: Target warm bound (parent AC1): a sub-second-service bucket must price the
#: pinned follow-up well under 5 s, not near the 22.6 s cold-rate figure.
WARM_ETA_BOUND_S = 5.0
#: The documented conservatism factor the estimate is allowed to reach
#: relative to the measured service (parent AC3). A one-sided over-estimate is
#: the safe direction, so the bound is an upper bound, not a target.
WARM_PRICE_TO_MEASURED_FACTOR = prefill_eta.CONSERVATISM_FACTOR
#: Per-request fixed-overhead bound for a fully cached prompt (parent AC2):
#: the fitted intercept plus the cheap cached term is ~0.5 s for 7.9 k tokens;
#: 2.0 s is the documented ceiling that keeps it far from a cold prefill.
FIXED_OVERHEAD_BOUND_S = 2.0

#: The 25 k cache-cold ETA the conservative work already pinned:
#: ``25_000 tokens x 3.9 ms/token x 1.2 conservatism = 117.0 s``.
COLD_25K_ETA_S = 117.0

# ---------------------------------------------------------------------------
# Post-fix ground truth for the sub-second-service window
# ---------------------------------------------------------------------------

#: Ground-truth per-token rates of the post-fix window. The cached rate stays
#: above ``MIN_CODED_MS_PER_TOKEN / CONSERVATISM_FACTOR`` and the prefill rate
#: above ``MIN_PREFILL_MS_PER_TOKEN / CONSERVATISM_FACTOR`` so the fitted
#: coefficients are not clamp-adjusted, which keeps the conservatism-factor
#: parity assertion exact (AC3).
_WARM_CODED_MS_PER_TOKEN = 0.045
_WARM_PREFILL_MS_PER_TOKEN = 0.9


def _pinned_coded_tokens() -> int:
    """Cached token count exactly as :func:`record_dispatch_sample` stores it."""
    return int(PINNED_TOKENS * PINNED_CACHED_RATIO)


#: Intercept derived (not chosen) so the pinned shape measures exactly
#: ``PINNED_MEASURED_SERVICE_MS``: the seeded service IS the production
#: measurement it pins, so the 1.2x parity is against the observed 436 ms.
_WARM_BASE_PREFILL_MS = PINNED_MEASURED_SERVICE_MS - (
    _WARM_CODED_MS_PER_TOKEN * _pinned_coded_tokens()
    + _WARM_PREFILL_MS_PER_TOKEN * PINNED_NEW_TOKENS
)

#: ``(prompt_tokens, cached_ratio, count)`` rows of the sub-second-service
#: calibration table: warm rows (``cached_ratio >= 0.95``) plus one cold row so
#: the three-coefficient fit is full-rank. Every row's measured service is the
#: ground-truth model's own price, so the fit recovers it exactly.
_WARM_CALIBRATION_ROWS = (
    (PINNED_TOKENS, PINNED_CACHED_RATIO, 2),
    (12_000, 0.99, 2),
    (15_000, 0.96, 1),
    (6_000, 0.95, 1),
    (12_000, 0.0, 1),
)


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
        # Isolate the pricing/fit behaviour (the deadline bound has its own
        # module, tests/test_prefill_eta_deadline.py).
        "local_prefill_deadline_seconds": 0,
    }
    server.update(server_overrides)
    return {"server": server}


def _coded_and_new(tokens: int, cached_ratio: float) -> tuple[int, int]:
    """Split *tokens* the way :func:`record_dispatch_sample` stores a sample."""
    coded = int(tokens * cached_ratio)
    return coded, tokens - coded


def _model_service_ms(tokens: int, cached_ratio: float) -> float:
    """Service time the sub-second ground-truth model records for a row."""
    coded, new = _coded_and_new(tokens, cached_ratio)
    return (
        _WARM_BASE_PREFILL_MS
        + _WARM_CODED_MS_PER_TOKEN * coded
        + _WARM_PREFILL_MS_PER_TOKEN * new
    )


def _seed_sub_second_warm_window() -> int:
    """Record the post-fix sub-second-service calibration window.

    Returns the number of samples recorded. Warm samples dominate (5 of 7) and
    the pinned follow-up's own measurement (436 ms) is the window's smallest
    service, i.e. the bucket really is sub-second for the pinned shape.
    """
    recorded = 0
    for tokens, cached_ratio, count in _WARM_CALIBRATION_ROWS:
        service_ms = _model_service_ms(tokens, cached_ratio)
        for _ in range(count):
            prefill_eta.record_dispatch_sample(
                "Qwen3", tokens, cached_ratio, service_ms
            )
            recorded += 1
    return recorded


#: ``(prompt_tokens, cached_ratio, count)`` rows of the PRE-FIX warm-dominant
#: window. Warm rows dominate (8 of 10) and their recorded service is the slow
#: warm service the mis-pricing era measured, which is exactly the evidence
#: that inflated the cached coefficient.
_FAILURE_MODE_ROWS = (
    (PINNED_TOKENS, PINNED_CACHED_RATIO, 3),
    (12_000, 0.97, 2),
    (6_000, 0.95, 2),
    (15_000, 0.96, 1),
    (6_100, 0.0, 1),
    (12_000, 0.0, 1),
)


def _seed_failure_mode_window() -> list[tuple[int, float, float]]:
    """Record the PRE-FIX warm-dominant window; return its ``(tokens, ratio,
    service_ms)`` rows so the legacy arithmetic can be recomputed from exactly
    the samples the production window holds.

    The services are generated from the pre-fix window's own fitted model
    (``ms = 2.38*coded + 3.25*new``), so the legacy through-origin fit recovers
    those rates exactly and the reconstructed price is the production figure
    rather than an approximation of it.
    """
    rows: list[tuple[int, float, float]] = []
    for tokens, cached_ratio, count in _FAILURE_MODE_ROWS:
        coded, new = _coded_and_new(tokens, cached_ratio)
        service_ms = (
            LEGACY_FITTED_CODED_MS_PER_TOKEN * coded
            + LEGACY_FITTED_PREFILL_MS_PER_TOKEN * new
        )
        for _ in range(count):
            prefill_eta.record_dispatch_sample(
                "Qwen3", tokens, cached_ratio, service_ms
            )
            rows.append((tokens, cached_ratio, service_ms))
    return rows


# ---------------------------------------------------------------------------
# Test-local reproduction of the PRE-FIX two-coefficient arithmetic (AC1)
# ---------------------------------------------------------------------------

def _legacy_two_coefficient_fit(
    rows: list[tuple[int, float, float]],
) -> tuple[float, float]:
    """Solve ``a*coded + b*new ~ ms`` through the origin, the pre-fix model.

    This is the arithmetic ``prefill_eta._fit`` used before the intercept
    existed: no fixed-overhead term, so every millisecond of per-request
    overhead had to be absorbed by the token rates. ``a``/``b`` are returned
    BEFORE the conservatism factor, matching the pre-fix fit's internals.
    """
    sum_cc = sum_cn = sum_nn = sum_cm = sum_nm = 0.0
    for tokens, cached_ratio, service_ms in rows:
        coded, new = _coded_and_new(tokens, cached_ratio)
        sum_cc += coded * coded
        sum_cn += coded * new
        sum_nn += new * new
        sum_cm += coded * service_ms
        sum_nm += new * service_ms
    det = sum_cc * sum_nn - sum_cn * sum_cn
    fitted_coded = (sum_cm * sum_nn - sum_nm * sum_cn) / det
    fitted_prefill = (sum_cc * sum_nm - sum_cn * sum_cm) / det
    return fitted_coded, fitted_prefill


def _legacy_two_coefficient_price(
    rows: list[tuple[int, float, float]],
    tokens: int,
    cached_ratio: float,
) -> tuple[float, float, float]:
    """Price *tokens*/*cached_ratio* with the PRE-FIX arithmetic.

    Returns ``(seconds, coded_ms_per_token, prefill_ms_per_token)``. Applies
    the same scaling the pre-fix :func:`_fit_coefficients_from_samples` did:
    conservatism factor, then the clamps of that era — including the old
    ``LEGACY_MAX_CODED_MS_PER_TOKEN`` ceiling, which the intercept change
    revised. Reproducing the ceiling is essential: the failure mode was the
    *combination* of an inflated cached rate and a ceiling high enough to let
    it stand.
    """
    fitted_coded, fitted_prefill = _legacy_two_coefficient_fit(rows)
    coded_ms = min(
        LEGACY_MAX_CODED_MS_PER_TOKEN,
        max(
            prefill_eta.MIN_CODED_MS_PER_TOKEN,
            fitted_coded * prefill_eta.CONSERVATISM_FACTOR,
        ),
    )
    prefill_ms = min(
        prefill_eta.MAX_PREFILL_MS_PER_TOKEN,
        max(
            prefill_eta.MIN_PREFILL_MS_PER_TOKEN,
            fitted_prefill * prefill_eta.CONSERVATISM_FACTOR,
        ),
    )
    coded, new = _coded_and_new(tokens, cached_ratio)
    seconds = (coded * coded_ms + new * prefill_ms) / 1000.0
    return seconds, coded_ms, prefill_ms


# ---------------------------------------------------------------------------
# AC1: the pre-fix failure mode is reproducible from a warm-dominant window
# ---------------------------------------------------------------------------

def test_legacy_arithmetic_reproduces_the_22_6_second_failure_mode():
    """AC1 (parent AC1): the pre-fix price of the pinned follow-up is 22.6 s.

    The failure mode, recorded so a future regression is recognised as a
    regression rather than a new finding: a warm-dominant window (8 of 10
    samples are ``cached_ratio >= 0.95``) whose slow warm service inflates the
    cached-token rate to ~2.86 ms/token — 73 % of the 3.9 ms/token cold rate —
    and the pre-fix ceiling of 3.0 ms/token lets that stand. Priced at the
    ``cached_ratio`` the production refusal logged, that is ~52x the measured
    436 ms first byte: near the cold rate, not near the measured service.
    """
    rows = _seed_failure_mode_window()

    warm_rows = [row for row in rows if row[1] >= prefill_eta.WARM_CACHE_RATIO]
    assert len(rows) >= prefill_eta.MIN_CALIBRATION_SAMPLES
    assert len(warm_rows) > len(rows) - len(warm_rows), "window must be warm-dominant"

    seconds, coded_ms, prefill_ms = _legacy_two_coefficient_price(
        rows, PINNED_TOKENS, PINNED_CACHED_RATIO
    )

    # The pre-fix rates: ~2.86 ms/token cached (73 % of cold) and the cold
    # per-token rate for the 49 new tokens.
    assert coded_ms == pytest.approx(2.856, abs=1e-6)
    assert prefill_ms == pytest.approx(3.9, abs=1e-6)
    assert coded_ms / prefill_ms > 0.7, "the cached rate absorbed the overhead"

    # The documented failure-mode figure, plus the ±1 s the item allows.
    assert seconds == pytest.approx(LEGACY_FAILURE_ETA_S, abs=1.0)
    # "Near cold rate", i.e. not within any sane factor of the measurement.
    assert seconds * 1000.0 >= NEAR_COLD_RATE_MIN_FACTOR * PINNED_MEASURED_SERVICE_MS
    # The ceiling revision (3.0 -> 0.5) is part of the fix, not incidental.
    assert LEGACY_MAX_CODED_MS_PER_TOKEN > prefill_eta.MAX_CODED_MS_PER_TOKEN


# ---------------------------------------------------------------------------
# AC2: the warm target numbers (parent AC1/AC2)
# ---------------------------------------------------------------------------

def test_pinned_warm_followup_prices_within_the_measured_service_factor():
    """AC2 (parent AC1): sub-second-service bucket ⇒ well under 5 s.

    The seeded window's pinned shape measures exactly the production 436 ms,
    so the estimate must sit within the documented conservatism factor of it —
    not near the 22.6 s cold-rate figure the previous test pins.
    """
    _seed_sub_second_warm_window()

    eta, coeffs = prefill_eta.estimate_prefill_seconds(
        "Qwen3", PINNED_TOKENS, PINNED_CACHED_RATIO, _cfg()
    )

    assert coeffs.calibrated is True
    # The fixed overhead is modelled explicitly, not absorbed by the rates.
    assert coeffs.base_prefill_ms > 0.0
    assert eta < WARM_ETA_BOUND_S
    assert eta <= (
        WARM_PRICE_TO_MEASURED_FACTOR * PINNED_MEASURED_SERVICE_MS / 1000.0
    ) * (1.0 + 1e-9)
    # Concretely: conservatism x the measured 436 ms.
    assert eta == pytest.approx(0.5232, abs=1e-6)


def test_fully_cached_prompt_prices_at_the_fixed_overhead_bound_only():
    """AC2 (parent AC2): ``cached_ratio == 1.0`` / ``new_tokens == 0``.

    The price stays at the documented fixed-overhead bound, and doubling the
    prompt at identical ``new_tokens`` adds only the cheap cached term — never
    a second per-request overhead, so the ETA does not double.
    """
    _seed_sub_second_warm_window()

    eta, coeffs = prefill_eta.estimate_prefill_seconds(
        "Qwen3", PINNED_TOKENS, 1.0, _cfg()
    )
    eta_double, _ = prefill_eta.estimate_prefill_seconds(
        "Qwen3", PINNED_TOKENS * 2, 1.0, _cfg()
    )

    assert coeffs.calibrated is True
    assert eta <= FIXED_OVERHEAD_BOUND_S
    assert eta_double < 2.0 * eta, "a per-request overhead must not scale with size"
    # The size increase costs exactly the cached term for the extra tokens.
    assert eta_double - eta == pytest.approx(
        PINNED_TOKENS * coeffs.coded_ms_per_token / 1000.0, rel=1e-9
    )


# ---------------------------------------------------------------------------
# AC3: admission parity with the measured service (parent AC3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "tokens,cached_ratio,count",
    [row for row in _WARM_CALIBRATION_ROWS if row[1] >= 0.95],
)
def test_warm_row_prices_within_the_conservatism_factor_of_its_measured_service(
    tokens, cached_ratio, count
):
    """AC3 (parent AC3): warm rows stay at or below the conservatism factor.

    Each warm row is its own calibration-table line: the measured
    ``dispatch_first_byte_ms`` is the seeded service and the priced ETA must
    not exceed ``CONSERVATISM_FACTOR x`` it. The window is an exact fit, so
    every row lands exactly on the factor — proof the estimate tracks the
    measurement rather than a bucket-wide cold rate.
    """
    samples = _seed_sub_second_warm_window()
    assert samples >= prefill_eta.resolve_config(_cfg()).min_samples

    measured_ms = _model_service_ms(tokens, cached_ratio)
    eta, coeffs = prefill_eta.estimate_prefill_seconds(
        "Qwen3", tokens, cached_ratio, _cfg()
    )

    assert coeffs.calibrated is True
    eta_over_measured = eta * 1000.0 / measured_ms
    assert eta_over_measured <= WARM_PRICE_TO_MEASURED_FACTOR * (1.0 + 1e-9)
    # Conservatism is one-sided: the estimate never under-prices the service.
    assert eta_over_measured >= 1.0


# ---------------------------------------------------------------------------
# AC5: cold pricing is pinned, not reduced (parent AC5)
# ---------------------------------------------------------------------------

def test_cold_25k_pricing_is_not_reduced_by_the_warm_fit():
    """AC5 (parent AC5): a 25 k cache-cold prompt keeps its previous ETA.

    25 k is below the conservative percentile floor, so it prices from the
    mixed window; an all-cold window cannot identify an intercept and keeps
    the legacy through-origin rates (``base_prefill_ms == 0.0``), so the price
    is exactly the pre-change 117.0 s — never reduced.
    """
    for _ in range(6):
        prefill_eta.record_dispatch_sample("Qwen3", 25_000, 0.0, 25_000 * 3.9)

    eta, coeffs = prefill_eta.estimate_prefill_seconds("Qwen3", 25_000, 0.0, _cfg())

    assert coeffs.base_prefill_ms == 0.0
    assert eta >= COLD_25K_ETA_S - 1e-9
    assert eta == pytest.approx(COLD_25K_ETA_S)
