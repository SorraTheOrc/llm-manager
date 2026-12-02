#!/usr/bin/env python3
"""Artefact-contract tests for the residency-retention post-deploy 24 h window.

LP-0MVZ9U8E7007AXPL measures the residency-retention deploy
(``LP-0MVZ9TQX4000DPTS``, 2026-11-29T23:41:37Z) over a 24 h window that starts
at least 24 h after it, and commits the evidence as
``docs/dev/residency-retention-postdeploy-window-2026-11-30-to-12-01.{md,json}``.
Its ACs are numbers with explicit verdict rules, so they are pinned here instead
of trusted to prose:

1. **The window is what it claims.** Exactly 24 h, half-open, starting ≥ 24 h
   after the deploy, inside a restart-free run with 0 restarts in-window (AC1,
   description precondition 3).
2. **The primary metric recomputes.** Input + output == total, and the
   percentage change against the frozen baseline matches the report; the gain is
   in input tokens, not output (AC2).
3. **The secondary metric and its corroboration are both reported.** GPU busy
   falls and the log-derived local busy figure is present beside it (AC3).
4. **The validity gate is explicit.** Measured-ratio coverage is judged on the
   producer-confirmed **measurable** denominator and clears the 5 % gate there,
   while the all-decisions share stays published beside it as context — so the
   window is creditable and the re-basing can never be silent (AC4).
5. **Confounds are published.** Request volume, local turn share and
   tokens-per-local-turn are present so a demand swing cannot pass as a
   residency win (AC5).
6. **Supporting metrics are reported, not gated.** The three that fell are
   pinned; the two that rose are pinned as flagged regressions (AC6).
7. **The calendar records the measurement** and no longer advertises the
   anchor-form window that cannot satisfy the deploy+24 h precondition (AC1).

No production log is read: the committed artefacts are the record.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs" / "dev"

DOC_PATH = DOCS_DIR / "residency-retention-postdeploy-window-2026-11-30-to-12-01.md"
DATASET_PATH = DOCS_DIR / "residency-retention-postdeploy-window-2026-11-30-to-12-01.json"
CALENDAR_PATH = DOCS_DIR / "measurement-windows.md"

WORK_ITEM = "LP-0MVZ9U8E7007AXPL"

WINDOW_START = datetime(2026, 11, 30, 23, 42, 0)
WINDOW_END = datetime(2026, 12, 1, 23, 42, 0)
DEPLOY_ANCHOR = datetime(2026, 11, 29, 23, 41, 37)

#: Frozen pre-change baseline (scripts/residency_baseline.py).
BASELINE_LOCAL_TOKENS = 37_954_924
BASELINE_GPU_BUSY_PCT = 66.4
BASELINE_MEASURED_SHARE_PCT = 0.7

#: AC2/AC3/AC4(a) thresholds, exactly as the work item states them.
PRIMARY_MET_PCT = 15.0
SECONDARY_MET_PP = 5.0
MEASURED_SHARE_GATE_PCT = 5.0

#: The follow-ups this window raised (separate discovered-from items).
FOLLOW_UPS = ("LP-0MX5CMQY1005FDLM", "LP-0MX5CN15F003KJUR", "LP-0MX5CN1ST00631Q7")


@pytest.fixture(scope="module")
def dataset() -> dict:
    return json.loads(DATASET_PATH.read_text())


@pytest.fixture(scope="module")
def doc() -> str:
    return DOC_PATH.read_text()


def test_dataset_and_doc_are_committed_and_linked(doc):
    assert DATASET_PATH.is_file(), "dataset must be committed under docs/dev/"
    assert DOC_PATH.is_file(), "record must be committed under docs/dev/"
    assert "[`residency-retention-postdeploy-window-2026-11-30-to-12-01.json`]" in doc


def test_window_is_exactly_24_hours_and_half_open(dataset):
    meta = dataset["meta"]
    start = datetime.strptime(meta["window_start"], "%Y-%m-%d %H:%M:%S")
    end = datetime.strptime(meta["window_end"], "%Y-%m-%d %H:%M:%S")
    assert start == WINDOW_START
    assert end == WINDOW_END
    assert end - start == timedelta(hours=24)
    assert meta["window_hours"] == 24.0


def test_window_starts_at_least_24_hours_after_the_deploy(dataset):
    """Description precondition 3: churn and warm-up must sit outside the window."""
    meta = dataset["meta"]
    deploy = datetime.strptime(
        meta["deploy_anchor"]["process_start"], "%Y-%m-%dT%H:%M:%SZ"
    )
    assert deploy == DEPLOY_ANCHOR
    start = datetime.strptime(meta["window_start"], "%Y-%m-%d %H:%M:%S")
    assert start - deploy >= timedelta(hours=24)
    # ... while still living inside the restart-free run, warm after the anchor.
    measurement_anchor = datetime.strptime(
        meta["measurement_anchor"]["process_start"], "%Y-%m-%dT%H:%M:%SZ"
    )
    assert start > measurement_anchor


def test_window_is_restart_free(dataset):
    """AC1/AC4(d): no proxy and no backend restart inside the window."""
    validity = dataset["validity"]
    assert validity["restart_free"] is True
    assert validity["proxy_restarts_in_window"] == 0
    assert validity["backend_restarts_in_window"] == 0
    # AC4(d) — no multi-hour outage: every hourly bucket served local turns.
    assert len(dataset["hourly_activity"]) >= 24
    assert all(hour["local_served"] > 0 for hour in dataset["hourly_activity"])


def test_primary_metric_recomputes_and_clears_the_bar(dataset):
    """AC2: local tokens processed, with input/output reported separately."""
    tokens = dataset["local_tokens"]
    assert tokens["total"] == tokens["input"] + tokens["output"]
    assert tokens["baseline_total"] == BASELINE_LOCAL_TOKENS

    change_pct = (tokens["total"] - tokens["baseline_total"]) / tokens["baseline_total"] * 100
    assert change_pct == pytest.approx(51.8, abs=0.1)
    assert change_pct >= PRIMARY_MET_PCT, "the number clears the ≥ +15 % bar"
    # A residency win shows up as input, not output.
    assert tokens["input"] > tokens["baseline_input"]
    assert tokens["output"] < tokens["baseline_output"]


def test_secondary_metric_is_reported_with_corroboration(dataset):
    """AC3: power-based GPU busy vs baseline, beside the log-derived figure."""
    gpu = dataset["gpu_busy"]
    delta_pp = gpu["busy_pct"] - BASELINE_GPU_BUSY_PCT
    assert delta_pp == pytest.approx(-20.7, abs=0.1)
    assert delta_pp < SECONDARY_MET_PP, "the secondary verdict is 'not met'"
    # The log-derived corroboration must be present, not implied.
    local_busy = dataset["local_busy"]
    assert local_busy["definition"] == "dispatch_to_finish"
    assert local_busy["busy_pct"] > 0
    assert local_busy["busy_seconds"] == pytest.approx(local_busy["busy_pct"] / 100 * 86_400, rel=0.01)


def test_validity_gate_passes_on_the_measurable_denominator(dataset):
    """AC4(a): coverage clears the gate on measurable decisions only.

    Producer decision 2026-12-02: decisions with nothing to measure
    (`no_slot`, `no_prior_measurement`) leave the denominator; everything else
    — including `stale_view`, a defect on a decision that could have been
    measured — stays in it. Both shares are published so the reading is
    auditable either way.
    """
    residency = dataset["residency"]
    validity = dataset["validity"]

    # All-decisions share (context, not gated).
    recomputed_all = residency["measured"] / residency["decisions"] * 100
    assert recomputed_all == pytest.approx(residency["measured_share_pct"], abs=1e-3)
    assert recomputed_all == pytest.approx(validity["measured_share_all_pct"], abs=1e-3)
    assert recomputed_all < MEASURED_SHARE_GATE_PCT, (
        "the all-decisions share is still below the gate — that is the context row"
    )

    # Measurable denominator (the gate).
    unmeasured = residency["unmeasured_reasons"]
    unmeasurable = (
        unmeasured["unavailable:no_slot"]
        + unmeasured["unavailable:no_prior_measurement"]
    )
    assert residency["unmeasurable"] == unmeasurable == 5_050
    assert residency["measurable"] == residency["decisions"] - unmeasurable == 1_375

    recomputed_measurable = residency["measured"] / residency["measurable"] * 100
    assert recomputed_measurable == pytest.approx(
        residency["measured_share_measurable_pct"], abs=1e-3
    )
    assert recomputed_measurable == pytest.approx(validity["measured_share_measurable_pct"], abs=1e-3)
    assert recomputed_measurable >= MEASURED_SHARE_GATE_PCT, "the gate is met"
    assert validity["gate_met"] is True
    assert validity["measured_share_gate_pct"] == MEASURED_SHARE_GATE_PCT
    assert "measurable" in validity["denominator"]
    # The unmeasured remainder is attributed, not unexplained.
    assert sum(unmeasured.values()) + residency["measured"] == residency["decisions"]


def test_validity_gate_passes_on_the_other_three_checks(dataset):
    """AC4(b)/(c)/(d): only coverage fails."""
    assert dataset["supporting"]["streams_without_usage_by_provider"]["local"] <= 11 * 2
    validity = dataset["validity"]
    assert validity["slots_stale"]["passed"] is True


def test_confounds_are_published_so_a_volume_swing_cannot_pass_as_a_win(dataset):
    """AC5: request volume, local turn share and tokens-per-local-turn."""
    volume = dataset["volume"]
    request_change_pct = (volume["requests"] - volume["baseline_requests"]) / volume["baseline_requests"] * 100
    assert request_change_pct == pytest.approx(-44.4, abs=0.1)
    assert abs(request_change_pct) > 20, "beyond ±20 % must be flagged, and it is"

    tokens = dataset["local_tokens"]
    per_local_turn = tokens["total"] / volume["local_requests"]
    baseline_per_local_turn = tokens["baseline_total"] / volume["baseline_local_requests"]
    # The move is more local share, not more context per turn.
    assert per_local_turn < baseline_per_local_turn
    assert volume["local_requests"] > volume["baseline_local_requests"]


def test_supporting_metrics_are_reported_not_gated(dataset):
    """AC6: the three that fell, and the two that rose as flagged regressions."""
    supporting = dataset["supporting"]
    effectiveness = dataset["residency_effectiveness"]
    baseline = effectiveness["baseline"]

    assert supporting["post_acceptance_evictions"] < baseline["post_acceptance_evictions"]
    assert supporting["wasted_prefill_tokens"] < baseline["wasted_prefill_tokens"]
    assert (
        effectiveness["resident_prefix_insufficient_skips"]
        < baseline["resident_prefix_insufficient_skips"]
    )
    # Retention is demonstrably live.
    assert effectiveness["resident_admits"] > 10 * baseline["resident_admits"]
    assert effectiveness["evicted_denials"] < baseline["evicted_denials"]

    # The two rises are pinned: a drift back to the baseline must fail here.
    assert effectiveness["within_budget_refusals"] > baseline["within_budget_refusals"]
    assert supporting["stream_error_rate_pct"] > 3.0
    assert supporting["errors_by_provider_model"]["stream_error"]["local"]["Qwen3"] == 330


def test_doc_records_the_verdict_and_the_follow_ups(doc):
    """AC2/AC4/AC7: the verdict is readable without opening the report."""
    calendar = CALENDAR_PATH.read_text()
    assert "WINDOW VALID" in doc
    assert "**met**" in doc
    assert "AC4(a)" in doc
    assert "measurable" in doc
    # The superseded all-decisions reading is recorded, not erased.
    assert "1.84 %" in doc
    assert "8.58 %" in doc
    assert "Window VALID" in calendar
    for follow_up in FOLLOW_UPS:
        assert follow_up in doc, f"{follow_up} must be named in the record"


def test_calendar_records_the_measured_window():
    """AC1: the shared calendar bills this window and drops the stale re-arm."""
    calendar = CALENDAR_PATH.read_text()
    assert "### 3.4 Measured windows" in calendar
    measured_section = calendar.split("### 3.4", 1)[1]
    assert WORK_ITEM in measured_section
    assert "2026-11-30T23:42:00Z → 2026-12-01T23:42:00Z" in measured_section
    # The superseded anchor-form arm must no longer be advertised as current.
    assert "`startOn` = **`2026-12-01T14:47:00Z`** (window start + 24 h); arming comment recorded" not in calendar
