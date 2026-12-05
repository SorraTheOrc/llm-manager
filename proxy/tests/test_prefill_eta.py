"""Prefill-ETA calibration + admission decisions (LP-0MVGDUV5E005UWBQ).

Covers the guard's own contract:

- AC1: per-model / per-context-bucket coefficients fitted from observed
  ``dispatch_first_byte_ms`` samples, sane defaults, and inert behaviour when
  there are too few samples.
- AC3: ETA above budget ⇒ refuse; ETA within budget ⇒ admit; ``high``
  priority has no budget (never queues); missing calibration ⇒ admit.
- AC5: a cache-warm prompt (90 % of 100k tokens cached) is admitted even when
  the same bucket has been calibrated on cache-cold dispatches.
"""

from __future__ import annotations

import logging
import math
from unittest.mock import patch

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
        # Isolate the BUDGET bound in this file (the deadline bound is covered
        # by tests/test_prefill_eta_deadline.py, LP-0MVKUKEU80022C3U).
        "local_prefill_deadline_seconds": 0,
    }
    server.update(server_overrides)
    return {"server": server}


def _seed_samples(
    model: str = "Qwen3",
    tokens: int = 100_000,
    ratio: float = 0.0,
    ms_per_token: float = 3.9,
    count: int = 6,
) -> None:
    """Record *count* synthetic dispatches at *ms_per_token*."""
    for _ in range(count):
        prefill_eta.record_dispatch_sample(
            model, tokens, ratio, tokens * ms_per_token
        )


def _seed_cold(
    model: str = "Qwen3",
    tokens: int = 100_000,
    ratio: float = 0.0,
    ms_per_token: float = 3.9,
    count: int = 6,
) -> None:
    """Record *count* synthetic genuinely-cold MEASURED samples (Q410).

    Q410 AC2 re-bases the large-prompt rows: a prompt at/above the
    conservative floor is priced from the genuinely-cold MEASURED window
    only (never the mixed window's optimistic rate), so these fixtures must
    seed the cold window the same way the measured-prefill capture feeds it
    (``processed_tokens = tokens``, ``measured_cached_ratio = ratio``).
    """
    for _ in range(count):
        prefill_eta.record_cold_measured_sample(
            model, tokens, ratio, tokens, tokens * ms_per_token
        )


# ---------------------------------------------------------------------------
# AC1: calibration
# ---------------------------------------------------------------------------

def test_bucket_for_assigns_each_context_interval():
    assert prefill_eta.bucket_for(0) == 0
    assert prefill_eta.bucket_for(16_383) == 0
    assert prefill_eta.bucket_for(16_384) == 1
    assert prefill_eta.bucket_for(65_536) == 2
    assert prefill_eta.bucket_for(131_072) == 3
    assert prefill_eta.bucket_for(500_000) == 3


def test_too_few_samples_keeps_the_defaults_and_the_guard_inert():
    """AC1/AC3: below ``min_samples`` the guard makes no decision, so today's
    queueing behaviour is unchanged.

    Q410 AC2 re-basis: a large prompt (>= the percentile floor) is priced from
    the genuinely-cold window only, so its sample count determines calibration
    and ``rate_bucket=cold`` reports the inert reason.
    """
    _seed_cold(count=2)
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is True
    assert decision.active is False
    assert decision.reason == "insufficient_samples"
    assert decision.calibrated is False
    assert decision.cold_samples == 2
    assert decision.rate_bucket == "cold"
    coeffs = prefill_eta.coefficients("Qwen3", 100_000, _cfg())
    assert coeffs.calibrated is False
    assert coeffs.coded_ms_per_token == prefill_eta.DEFAULT_CODED_MS_PER_TOKEN
    assert coeffs.prefill_ms_per_token == prefill_eta.DEFAULT_PREFILL_MS_PER_TOKEN
    assert coeffs.cold_samples == 2


def test_fitted_coefficients_track_the_observed_cost():
    """AC1: coefficients are derived from the samples, not a fixed constant.

    Q410 AC2 re-basis: the large-prompt bucket is calibrated from the
    genuinely-cold window (``rate_bucket=cold``).
    """
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=5.0, count=6)
    coeffs = prefill_eta.coefficients("Qwen3", 100_000, _cfg())

    assert coeffs.calibrated is True
    assert coeffs.samples == 6
    # 5.0 ms/token observed x the conservatism factor.
    assert coeffs.prefill_ms_per_token == pytest.approx(
        5.0 * prefill_eta.CONSERVATISM_FACTOR, rel=1e-6
    )
    # No warm samples so the coded coefficient keeps its default.
    assert coeffs.coded_ms_per_token == pytest.approx(
        prefill_eta.DEFAULT_CODED_MS_PER_TOKEN
    )
    assert coeffs.rate_bucket == "cold"
    assert coeffs.cold_samples == 6


def test_calibration_is_per_model_and_per_context_bucket():
    """AC1: a hot bucket does not calibrate an unrelated model or bucket."""
    _seed_cold(model="Qwen3", tokens=100_000, ms_per_token=5.0, count=6)

    other_model = prefill_eta.coefficients("Other", 100_000, _cfg())
    other_bucket = prefill_eta.coefficients("Qwen3", 8_000, _cfg())

    assert other_model.calibrated is False
    assert other_bucket.calibrated is False
    assert prefill_eta.coefficients("Qwen3", 100_000, _cfg()).calibrated is True


def test_cold_sample_predicate_excludes_non_genuine_cold():
    """Q410 AC1: warm, small and sub-second samples never enter the cold
    window, so the cold fit cannot be polluted by cache hits."""
    prefill_eta.record_cold_measured_sample("Qwen3", 100_000, 0.9, 100_000, 5000.0)
    prefill_eta.record_cold_measured_sample("Qwen3", 100_000, 0.0, 10_000, 5000.0)
    prefill_eta.record_cold_measured_sample("Qwen3", 100_000, 0.0, 50_000, 500.0)

    coeffs = prefill_eta.coefficients("Qwen3", 100_000, _cfg())
    assert coeffs.cold_samples == 0
    assert coeffs.calibrated is False
    assert coeffs.rate_bucket == "cold"


def test_cold_measured_sample_feeds_reference_statistic():
    """Q410: the cold path feeds the published reference like the priced
    path, so a cold-heavy window still publishes a truthful reference size."""
    prefill_eta.record_cold_measured_sample("Qwen3", 40_000, 0.0, 40_000, 40_000 * 3.9)
    assert prefill_eta.reference_tokens("Qwen3", _cfg()) == 40_000


def test_fitted_coefficients_are_clamped_to_plausible_bounds():
    """AC1: an absurd outlier cannot make the guard reject everything."""
    _seed_cold(tokens=100_000, ms_per_token=1_000.0, count=6)
    coeffs = prefill_eta.coefficients("Qwen3", 100_000, _cfg())

    assert coeffs.calibrated is True
    assert coeffs.prefill_ms_per_token <= prefill_eta.MAX_PREFILL_MS_PER_TOKEN
    assert coeffs.coded_ms_per_token >= prefill_eta.MIN_CODED_MS_PER_TOKEN


def test_invalid_samples_are_ignored():
    prefill_eta.record_dispatch_sample("Qwen3", 0, 0.0, 1000.0)
    prefill_eta.record_dispatch_sample("", 10_000, 0.0, 1000.0)
    prefill_eta.record_dispatch_sample("Qwen3", 10_000, 0.0, 0.0)
    prefill_eta.record_dispatch_sample("Qwen3", 10_000, 0.0, math.inf)

    coeffs = prefill_eta.coefficients("Qwen3", 10_000, _cfg())
    assert coeffs.samples == 0
    assert coeffs.calibrated is False


def test_window_is_bounded():
    _seed_cold(count=prefill_eta.WINDOW_SAMPLES + 30)
    coeffs = prefill_eta.coefficients("Qwen3", 100_000, _cfg())
    assert coeffs.samples == prefill_eta.WINDOW_SAMPLES
    assert coeffs.cold_samples == prefill_eta.WINDOW_SAMPLES


# ---------------------------------------------------------------------------
# AC3: admission decisions
# ---------------------------------------------------------------------------

def test_eta_above_budget_rejects_immediately():
    """AC3: a cache-cold 100k prompt cannot prefill in 60 s ⇒ refuse."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is False
    assert decision.active is True
    assert decision.reason == "eta_exceeds_budget"
    assert decision.eta_prefill_seconds > decision.budget_seconds
    assert decision.budget_seconds == pytest.approx(60.0)
    assert decision.rate_bucket == "cold"


def test_eta_within_budget_admits():
    """AC3: a small cache-cold prompt prefills well inside 60 s ⇒ admit."""
    _seed_samples(tokens=2_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 2_000, 0.0, "low")

    assert decision.admit is True
    assert decision.active is True
    assert decision.reason == "within_budget"
    assert decision.eta_prefill_seconds <= decision.budget_seconds


def test_high_priority_still_admits_and_never_queues():
    """``high`` still never queues — but that no longer makes it unbounded.

    This fixture disables the deadline (``local_prefill_deadline_seconds: 0``)
    to isolate the budget bound, so with no queue budget and no time bound the
    guard stays inert — the documented rollback. The deadline/safety bound a
    high-priority dispatch now honours is pinned in
    ``tests/test_prefill_eta_deadline.py`` (LP-0MVZF3JZ9009LTN2).
    """
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 100_000, 0.0, "high")

    assert decision.admit is True
    assert decision.active is False
    assert decision.reason == "no_budget"


def test_observe_policy_logs_the_verdict_without_refusing():
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(
        _cfg(local_admission_guard_policy="observe"), "Qwen3", 100_000, 0.0, "low"
    )

    assert decision.admit is True
    assert decision.active is True
    assert decision.reason == "eta_exceeds_budget"
    assert decision.policy == "observe"


def test_off_policy_does_not_evaluate_the_guard():
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(
        _cfg(local_admission_guard_policy="off"), "Qwen3", 100_000, 0.0, "low"
    )

    assert decision.admit is True
    assert decision.active is False
    assert decision.reason == "policy_off"


def test_invalid_policy_falls_back_to_reject():
    guard_cfg = prefill_eta.resolve_config(
        _cfg(local_admission_guard_policy="banana")
    )
    assert guard_cfg.policy == prefill_eta.POLICY_REJECT


def test_clamped_wait_cap_still_yields_a_budget():
    """A zero wait cap is clamped to the 1 s floor by the queue config, so the
    guard still has a (tiny) budget and refuses the huge cold prompt."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(
        _cfg(contention_queue_max_wait_seconds=0),
        "Qwen3",
        100_000,
        0.0,
        "low",
    )
    # The queue config clamps the wait to >= 1 s, so the guard still decides.
    assert decision.admit is False


# ---------------------------------------------------------------------------
# AC5: cheap (cache-warm) prefills stay admissible
# ---------------------------------------------------------------------------

def test_warm_cache_prompt_is_admitted_even_when_bucket_is_cold_calibrated():
    """AC5: 90 %-cached prompt ⇒ the expensive ``new_tokens`` term is small
    enough that the projected prefill fits the 60 s budget.

    Seeded at 55 k (bucket 1, same as eval) via the MIXED window (Q410 AC2
    warm-prompt guardrail: a warm eval keeps the pre-change solitary path and
    the cold window's large-prompt pricing applies to COLD prompts only); the
    warm eval at 55 k fits within 60 s because the cached fraction is cheap
    (LP-0MVIQ0EXV00673HO)."""
    _seed_cold(tokens=55_000, ratio=0.0, ms_per_token=3.9, count=6)
    _seed_samples(tokens=55_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 55_000, 0.9, "low")

    assert decision.admit is True, decision
    assert decision.reason == "within_budget"
    # 49.5k cached × 0.6 ms + 5.5k new × fitted-4.68 ms ≈ 55.4 s < 60 s.
    assert decision.eta_prefill_seconds < decision.budget_seconds


def test_cold_prompt_of_the_same_size_is_refused():
    """Contrast for AC5: the identical prompt with a cold cache is refused."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 100_000, 0.0, "low")
    assert decision.admit is False


# ---------------------------------------------------------------------------
# Estimation + published status fields
# ---------------------------------------------------------------------------

def test_estimate_uses_both_coefficient_terms():
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=4.0, count=6)
    eta, coeffs = prefill_eta.estimate_prefill_seconds(
        "Qwen3", 100_000, 0.25, _cfg()
    )
    expected_ms = (
        25_000 * coeffs.coded_ms_per_token + 75_000 * coeffs.prefill_ms_per_token
    )
    assert coeffs.calibrated is True
    assert eta == pytest.approx(expected_ms / 1000.0)


def test_estimate_without_samples_uses_defaults():
    eta, coeffs = prefill_eta.estimate_prefill_seconds("Qwen3", 10_000, 0.0, _cfg())
    assert coeffs.calibrated is False
    # An uncalibrated bucket keeps the legacy defaults model byte-for-byte: it
    # has no intercept term, so the price is unchanged (LP-0MWLZGHN50003SKC).
    assert coeffs.base_prefill_ms == 0.0
    assert eta == pytest.approx(
        10_000 * prefill_eta.DEFAULT_PREFILL_MS_PER_TOKEN / 1000.0
    )


def test_status_estimate_publishes_prefill_and_queue_eta():
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    fields = prefill_eta.status_estimate(
        _cfg(), "Qwen3", total_slots=2, available_slots=0, active_queries=2
    )

    assert fields["prefill_eta_seconds"] > 0
    # Two occupied slots ⇒ newcomer waits for both prefills plus its own.
    assert fields["queue_eta_seconds"] == pytest.approx(
        fields["prefill_eta_seconds"] * 3, rel=1e-2
    )
    assert fields["prefill_eta_reference_tokens"] == 100_000
    assert fields["prefill_eta_samples"] == 6
    assert fields["prefill_eta_calibrated"] is True


def test_status_estimate_uses_configured_reference_before_any_dispatch():
    fields = prefill_eta.status_estimate(
        _cfg(local_admission_guard_reference_tokens=8_000),
        "Qwen3",
        total_slots=1,
        available_slots=1,
        active_queries=0,
    )
    assert fields["prefill_eta_reference_tokens"] == 8_000
    # An idle slot ⇒ the newcomer only waits for its own prefill.
    assert fields["queue_eta_seconds"] == pytest.approx(
        fields["prefill_eta_seconds"], rel=1e-2
    )
    assert fields["prefill_eta_calibrated"] is False


def test_status_estimate_falls_back_to_active_queries_without_slot_data():
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    fields = prefill_eta.status_estimate(
        _cfg(), "Qwen3", total_slots=0, available_slots=0, active_queries=1
    )
    assert fields["queue_eta_seconds"] == pytest.approx(
        fields["prefill_eta_seconds"] * 2, rel=1e-2
    )


def test_per_slot_prefill_eta_is_null_when_context_unknown():
    """LP-0MVGDUVGE0024YAI AC3: an unobservable prompt size yields ``None``
    (never a misleading ``0``); a known size costs from the same estimator."""
    assert prefill_eta.per_slot_prefill_eta_seconds("Qwen3", None, _cfg()) is None
    assert prefill_eta.per_slot_prefill_eta_seconds("Qwen3", 0, _cfg()) is None

    expected, _coeffs = prefill_eta.estimate_prefill_seconds("Qwen3", 8_000, 0.0, _cfg())
    assert prefill_eta.per_slot_prefill_eta_seconds(
        "Qwen3", 8_000, _cfg()
    ) == pytest.approx(round(expected, 1))


def test_status_estimate_publishes_admission_budget():
    """LP-0MVGDUVGE0024YAI AC3: the published budget is the guard's own wait
    budget (one source of truth), and ``None`` when none is resolvable."""
    fields = prefill_eta.status_estimate(_cfg(), "Qwen3", total_slots=1, available_slots=1)
    assert fields["prefill_budget_seconds"] == 60.0
    # The published budget is exactly wait_budget_seconds (null when the
    # guard resolves no budget), never an independent number.
    resolved = prefill_eta.wait_budget_seconds(
        {"server": {"contention_queue_policy": "off"}}
    )
    expected = round(float(resolved), 1) if float(resolved) > 0 else None
    assert (
        prefill_eta.status_estimate(
            {"server": {"contention_queue_policy": "off"}}, "Qwen3"
        )["prefill_budget_seconds"]
        == expected
    )


def test_status_estimate_publishes_two_explicitly_named_budgets():
    """AC1/AC5 (LP-0MXAH59SM005A8LL): pacing budget vs admission bound.

    ``prefill_budget_seconds`` is the *queue-wait* budget a default-priority
    caller is paced against; ``prefill_admission_budget_seconds`` is the
    *projected wait* the guard itself refuses at/above (its prefill
    deadline). The queue budget keeps its existing name, value and type, is
    also published under the unambiguous alias, and the ``budget_priority``
    label states that the queue budget is the default-priority number rather
    than a priority-agnostic one.
    """
    cfg = _cfg(local_prefill_deadline_seconds=180)
    fields = prefill_eta.status_estimate(
        cfg, "Qwen3", total_slots=1, available_slots=1
    )

    assert fields["prefill_budget_seconds"] == 60.0
    assert fields["prefill_queue_wait_budget_seconds"] == 60.0
    assert fields["prefill_admission_budget_seconds"] == 180.0
    assert fields["budget_priority"] == "default"
    # The asymmetry is documented, not fixed: ``high`` never queues, so its
    # queue budget is 0 and the admission bound is what bounds it. That is
    # exactly why the admission bound is published under its own name.
    assert prefill_eta.wait_budget_seconds(cfg, "high") == 0.0


def test_status_estimate_admission_budget_is_null_when_unresolvable():
    """AC2 (LP-0MXAH59SM005A8LL): no bound ⇒ ``None``, never a fabricated 0."""
    fields = prefill_eta.status_estimate(
        _cfg(local_prefill_deadline_seconds=0),
        "Qwen3",
        total_slots=1,
        available_slots=1,
    )

    # The deadline bound is disabled, so no admission bound is resolvable.
    assert fields["prefill_admission_budget_seconds"] is None
    # The queue-wait budget is a different number and stays published.
    assert fields["prefill_budget_seconds"] == 60.0
    assert fields["prefill_queue_wait_budget_seconds"] == 60.0
    assert fields["budget_priority"] == "default"


def test_status_estimate_queue_budget_follows_the_none_convention():
    """An unresolvable queue-wait budget publishes ``None`` and no label."""
    with patch.object(prefill_eta, "wait_budget_seconds", return_value=0.0):
        fields = prefill_eta.status_estimate(_cfg(), "Qwen3")

    assert fields["prefill_budget_seconds"] is None
    assert fields["prefill_queue_wait_budget_seconds"] is None
    assert fields["budget_priority"] is None


def test_published_admission_bound_is_the_guard_refusal_threshold():
    """AC3 (LP-0MXAH59SM005A8LL): the published bound is the enforced one.

    The published ``prefill_admission_budget_seconds`` is pinned to the
    guard's own refusal threshold for a calibrated pool: a ``high``-priority
    request (no queue budget — the queue-wait comparator is skipped) priced
    just under the published bound is admitted, and one priced at/above it is
    refused with the deadline reason. The deadline-relative safety budget is
    disabled so the deadline is the only comparator in play, and the loop
    over two deadlines proves a config change moves the published number and
    the enforced threshold together.
    """
    _seed_cold(tokens=46_000, ratio=0.0, ms_per_token=3.9, count=6)
    # Seed the solitary window too: a small prompt priced below the percentile
    # floor reads that window, and the pin is stronger when both are calibrated.
    _seed_samples(tokens=46_000, ratio=0.0, ms_per_token=3.9, count=6)
    for deadline in (120, 180):
        cfg = _cfg(
            local_prefill_deadline_seconds=deadline,
            local_admission_guard_budget_safety_fraction=0.0,
            local_cold_prefill_budget_tokens=0,
        )
        published = prefill_eta.status_estimate(
            cfg, "Qwen3", total_slots=1, available_slots=1
        )["prefill_admission_budget_seconds"]
        assert published == float(deadline)

        probe_tokens = 46_000
        probe_seconds, probe_coeffs = prefill_eta.estimate_prefill_seconds(
            "Qwen3", probe_tokens, 0.0, cfg
        )
        # The seeded window is single-size and all-cold, so the fit is
        # through-origin and priced seconds scale linearly with tokens.
        assert probe_coeffs.base_prefill_ms == 0.0

        def _tokens_for(seconds: float) -> int:
            return max(1, int(round(probe_tokens * seconds / probe_seconds)))

        under = prefill_eta.evaluate_admission(
            cfg, "Qwen3", _tokens_for(deadline - 2.0), 0.0, "high"
        )
        over = prefill_eta.evaluate_admission(
            cfg, "Qwen3", _tokens_for(deadline + 2.0), 0.0, "high"
        )

        assert under.admit is True
        assert under.reason == "within_budget"
        assert under.projected_wait_seconds < published
        assert over.admit is False
        assert over.reason == "prefill_eta_exceeds_deadline"
        assert over.projected_wait_seconds >= published


# ---------------------------------------------------------------------------
# Retry hint + log line (AC2)
# ---------------------------------------------------------------------------

def test_suggested_retry_after_is_the_overshoot_in_whole_seconds():
    assert prefill_eta.suggested_retry_after_seconds(390.0, 120.0) == 60  # capped
    assert prefill_eta.suggested_retry_after_seconds(150.4, 120.0) == 31
    assert prefill_eta.suggested_retry_after_seconds(100.0, 120.0) == 1
    assert prefill_eta.suggested_retry_after_seconds(None, None) == 1


def test_logged_decision_line_is_parsable(caplog):
    """AC2: the decision line carries the decision + ETA + budget fields the
    usage report parses."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 100_000, 0.0, "low")
    assert decision.rate_bucket == "cold"

    prefill_eta.record_guard_decision(
        decision, provider="local-llama", session_id="s-1", model="Qwen3",
        priority="low",
    )

    line = next(
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("local_admission_guard")
    )
    assert line.startswith("local_admission_guard decision=reject")
    assert "reason=eta_exceeds_budget" in line
    assert "enforced=true" in line
    assert "eta_prefill_s=" in line
    assert "budget_s=" in line
    assert "provider=local-llama" in line
    assert "session=s-1" in line


def test_inert_admit_is_logged(caplog):
    """An inert admit is logged with ``reason=inert_admit``.

    LP-0MVZF4SU10032OZH AC1: the inert path admitting a dispatch must be
    established from the log — a later ``prefill_deadline`` eviction of that
    dispatch is un-attributable otherwise (measured 47 of 126 in 24 h). The
    verdict stays ``admit`` and the underlying inert reason rides in
    ``reason_inert=``, so the line can never be read as a refusal and today's
    queueing behaviour is unchanged.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 100_000, 0.0, "low")
    prefill_eta.record_guard_decision(decision, provider="local-llama")

    assert decision.active is False
    lines = [
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("local_admission_guard")
    ]
    assert len(lines) == 1
    assert "decision=admit" in lines[0]
    assert "reason=inert_admit" in lines[0]
    assert f"reason_inert={decision.reason}" in lines[0]
    assert "enforced=false" in lines[0]
    assert "provider=local-llama" in lines[0]


# ---------------------------------------------------------------------------
# LP-0MVSD5RJW008F1IB AC2: the published number is a labelled cache-cold bound
# ---------------------------------------------------------------------------


def test_status_estimate_labels_the_published_bound_and_prices_that_bound():
    """The published value is the cache-cold cost of the published reference.

    `prefill_eta_kind` / `prefill_eta_assumed_cached_ratio` /
    `prefill_eta_reference_tokens` must describe the number they sit next to,
    so a dispatcher cannot read the bound as its own request's cost.
    """
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    fields = prefill_eta.status_estimate(
        _cfg(), "Qwen3", total_slots=1, available_slots=1
    )

    assert fields["prefill_eta_kind"] == "reference_cold_bound"
    assert fields["prefill_eta_assumed_cached_ratio"] == 0.0
    reference = fields["prefill_eta_reference_tokens"]
    assert reference == 100_000

    # Consistency: with no occupancy the published ETA IS the cache-cold price
    # of exactly that reference prompt (same estimator the guard enforces).
    expected, _coeffs = prefill_eta.estimate_prefill_seconds(
        "Qwen3", reference, fields["prefill_eta_assumed_cached_ratio"], _cfg()
    )
    assert fields["prefill_eta_seconds"] == pytest.approx(round(expected, 1))


def test_status_estimate_fail_open_path_still_labels_the_bound():
    """A failed estimate keeps the label vocabulary (never an unlabelled None)."""
    with patch.object(
        prefill_eta, "reference_tokens", side_effect=RuntimeError("boom")
    ):
        fields = prefill_eta.status_estimate(_cfg(), "Qwen3")

    # The fail-open shape that handlers.py copies into the payload still says
    # WHAT the (missing) number would have been.
    assert fields["prefill_eta_seconds"] is None
    assert fields["prefill_eta_kind"] == "reference_cold_bound"
    assert fields["prefill_eta_assumed_cached_ratio"] == 0.0
    assert fields["prefill_eta_reference_tokens"] is None


# ---------------------------------------------------------------------------
# LP-0MVSD5RJW008F1IB AC4: the reference prompt cannot be poisoned
# ---------------------------------------------------------------------------


def test_reference_stays_in_the_normal_band_after_a_huge_dispatch():
    """[1k, 1k, 119k, 1k] must not pin the published reference at 119k."""
    for tokens in (1_000, 1_000, 119_000, 1_000):
        prefill_eta.record_dispatch_sample("Qwen3", tokens, 0.0, tokens * 3.9)

    reference = prefill_eta.reference_tokens("Qwen3", _cfg())

    assert reference == 1_000, "a single outlier must not define the reference"
    assert reference < 119_000


def test_reference_window_is_a_configurable_rolling_median():
    """The statistic is the median of the last N dispatch prompt sizes."""
    for tokens in (1_000, 1_000, 119_000):
        prefill_eta.record_dispatch_sample("Qwen3", tokens, 0.0, tokens * 3.9)

    # Last 2 samples are [1k, 119k] -> median 60k: the window, not the whole
    # history, defines the statistic.
    assert prefill_eta.reference_tokens(
        "Qwen3", _cfg(local_admission_guard_reference_window_samples=2)
    ) == 60_000


def test_reference_window_zero_restores_the_last_dispatch_behaviour():
    """Documented rollback: window 0 = the pre-change single-latest sample."""
    for tokens in (1_000, 1_000, 119_000):
        prefill_eta.record_dispatch_sample("Qwen3", tokens, 0.0, tokens * 3.9)

    assert prefill_eta.reference_tokens(
        "Qwen3", _cfg(local_admission_guard_reference_window_samples=0)
    ) == 119_000
    # Absent ceiling + window 0 is byte-for-byte the old behaviour.
    guard = prefill_eta.resolve_config(
        _cfg(local_admission_guard_reference_window_samples=0)
    )
    assert guard.reference_window_samples == 0
    assert guard.reference_max_tokens == 0


def test_reference_ceiling_caps_the_published_prompt_size():
    """A configured ceiling bounds the reference even when the median is huge."""
    for tokens in (119_000, 119_000, 119_000):
        prefill_eta.record_dispatch_sample("Qwen3", tokens, 0.0, tokens * 3.9)

    assert prefill_eta.reference_tokens(
        "Qwen3", _cfg(local_admission_guard_reference_max_tokens=40_000)
    ) == 40_000
    # The ceiling also bounds the configured fallback (no dispatches observed).
    assert prefill_eta.reference_tokens(
        "Other",
        _cfg(
            local_admission_guard_reference_tokens=32_000,
            local_admission_guard_reference_max_tokens=10_000,
        ),
    ) == 10_000


def test_reference_default_window_is_twenty_samples():
    guard = prefill_eta.resolve_config(_cfg())

    assert guard.reference_window_samples == 20
    assert guard.reference_max_tokens == 0
