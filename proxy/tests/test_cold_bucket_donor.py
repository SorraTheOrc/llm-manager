"""The cold-rate bucket must be known on the free-gate path.

LP-0MXNUGADE008126B. `local_free_pool_deadline_price` needs a calibrated cold
bucket; cold samples only accumulate for genuinely-cold LARGE prefills
(`processed_tokens >= COLD_MIN_PROCESSED_TOKENS`, 32 000), so a free-pool request
— by definition one that got through, with small `new_tokens` — always landed in a
bucket with no cold samples and `deadline_capacity_tokens=unknown`
(measured 2026-12-15: `unknown` **iff** `busy_slots=0 and in_flight_prefills=0`,
while every busy-pool line showed 46 153).

The fix borrows the **largest calibrated** bucket's cold window, which is
conservative by construction: per-token prefill cost grows with context length.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import prefill_eta  # noqa: E402

MODEL = "Qwen"


@pytest.fixture(autouse=True)
def _clean():
    prefill_eta.reset()
    yield
    prefill_eta.reset()


def _calibrate_large_bucket(tokens: int = 60_000, ms_per_token: float = 3.9) -> None:
    """Cold samples only in the large bucket, as production produces them."""
    for _ in range(6):
        prefill_eta.record_cold_measured_sample(
            MODEL, tokens, 0.0, tokens, tokens * ms_per_token
        )


def test_a_small_prompt_borrows_the_large_cold_bucket():
    _calibrate_large_bucket()

    capacity = prefill_eta.deadline_capacity(MODEL, 5_000, None)

    assert capacity.calibrated is True
    assert capacity.tokens, "a small prompt must see a known deadline capacity"


def test_the_borrowed_value_is_the_same_rate_as_the_large_prompt():
    """One cold basis: the small prompt is not priced from a different rate."""
    _calibrate_large_bucket()

    small = prefill_eta.deadline_capacity(MODEL, 5_000, None)
    large = prefill_eta.deadline_capacity(MODEL, 60_000, None)

    assert small.cold_ms_per_token == pytest.approx(large.cold_ms_per_token)
    assert small.tokens == large.tokens


def test_no_cold_samples_anywhere_still_reports_uncalibrated():
    """The donor fallback never manufactures a calibrated build from nothing."""
    capacity = prefill_eta.deadline_capacity(MODEL, 5_000, None)

    assert capacity.calibrated is False, "no donor exists, nothing is calibrated"


def test_the_own_bucket_still_wins_when_it_is_calibrated():
    """Injected directly: the 32k cold predicate means production cannot seed it."""
    _calibrate_large_bucket()
    from proxy import prefill_eta as pe

    own_bucket = pe.bucket_for(5_000)
    pe._cold_samples[(MODEL, own_bucket)] = [
        (0, 5_000, 5_000 * 2.0) for _ in range(6)
    ]

    own = pe.deadline_capacity(MODEL, 5_000, None)

    assert own.calibrated is True
    # The own bucket's faster rate is used, not the borrowed slower one.
    assert own.cold_ms_per_token is not None and own.cold_ms_per_token < 3.9


def test_the_donor_is_the_largest_calibrated_bucket():
    """With two calibrated cold buckets the most conservative one is borrowed."""
    for _ in range(6):
        prefill_eta.record_cold_measured_sample(MODEL, 40_000, 0.0, 40_000, 40_000 * 3.9)
    for _ in range(6):
        prefill_eta.record_cold_measured_sample(MODEL, 200_000, 0.0, 200_000, 200_000 * 6.0)

    capacity = prefill_eta.deadline_capacity(MODEL, 5_000, None)

    # ~6 ms/token, not ~3.9 — the slower (larger-context) basis.
    assert capacity.cold_ms_per_token is not None
    assert capacity.cold_ms_per_token > 5.0


def test_the_free_pool_deadline_price_can_now_fire():
    """The end that matters: a free pool prices up to the deadline capacity."""
    _calibrate_large_bucket(tokens=60_000)
    config = {
        "server": {
            "local_cold_prefill_budget_tokens": 25_000,
            "local_prefill_deadline_seconds": 180,
            "local_admission_guard_budget_safety_fraction": 0.95,
            "local_admission_guard_policy": "reject",
            "local_admission_guard_min_samples": 5,
            "local_free_pool_deadline_price": True,
        }
    }
    capacity = prefill_eta.deadline_capacity(MODEL, 30_000, config)
    assert capacity.tokens is not None and capacity.tokens > 25_000

    decision = prefill_eta.evaluate_admission(
        config,
        MODEL,
        30_000,
        0.0,
        "medium",
        busy_slots=0,
        in_flight_prefills=0,
        residency_measured=False,
    )

    assert decision.free_pool_deadline_price is True
    assert decision.budget_tokens == capacity.tokens
    assert decision.reason != "prefill_budget_exceeded"
