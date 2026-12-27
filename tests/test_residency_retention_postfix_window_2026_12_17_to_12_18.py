#!/usr/bin/env python3
"""Artefact-contract tests for the residency-retention post-fix 24 h window.

LP-0MXBECQ8Z001UGBO re-measures the three residency shares on a fresh 24 h
window after the Option 2 refresh-path hardening fix (LP-0MXBECO6U003HK6O,
``1c213ffca``) deployed at ``2026-12-17T21:54:38Z`` (loaded build
``b34c4f407``), and commits the evidence as
``docs/dev/residency-retention-postfix-window-2026-12-17-to-12-18.{md,json}``.

Its ACs are numbers and explicit verdicts, so they are pinned here instead of
trusted to prose:

1. **The window is fresh, exactly 24 h and restart-free.** Half-open
   ``2026-12-17T21:55:00Z -> 2026-12-18T21:55:00Z``; starts after the fix
   anchor; 0 proxy/backend restarts in window; complete log coverage.
2. **Each share recomputes from counts.** ``measured_ratio_share_measurable``,
   the ``stale_view`` share of decisions and the ``no_prior_measurement`` share
   of decisions are recomputed against the reference values, with counts and
   denominators pinned beside them.
3. **The residuals are attributed, and the dominant-cause movement is stated.**
   ``refresh_stalled`` was 83.1 % of ``stale_view`` at the reference window and
   is 0 here; every movement carries an explicit
   improved/unchanged/regressed verdict, and the dominant-cause verdict is
   ``improved`` / consistent with the mechanism.
4. **No contradiction is silently explained away.** The doc states there is no
   contradiction with the diagnosis, records the 287 child-port fallback
   warnings observed in-window, and records the remaining
   ``no_slot``/``pool_exhausted`` residual (linked LP-0MXHML0OJ0045WL6).
5. **The calendar records the measurement.** ``measurement-windows.md`` lists
   the closed window in § 3.4 and refreshes the live anchor to the attributed
   post-window restart.

No production log is read: the committed artefacts are the record.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs" / "dev"

DOC_PATH = DOCS_DIR / "residency-retention-postfix-window-2026-12-17-to-12-18.md"
DATASET_PATH = DOCS_DIR / "residency-retention-postfix-window-2026-12-17-to-12-18.json"
CALENDAR_PATH = DOCS_DIR / "measurement-windows.md"

WORK_ITEM = "LP-0MXBECQ8Z001UGBO"
PARENT_ITEM = "LP-0MX5CMQY1005FDLM"

WINDOW_START = datetime(2026, 12, 17, 21, 55, 0)
WINDOW_END = datetime(2026, 12, 18, 21, 55, 0)
ANCHOR_RESTART = datetime(2026, 12, 17, 21, 54, 38)
POST_WINDOW_RESTART = datetime(2026, 12, 18, 21, 59, 59)

#: Reference values from the post-deploy window (2026-11-30 -> 2026-12-01).
REF_MEASURED_SHARE_PCT = 8.58
REF_MEASURED_COUNT = 118
REF_MEASURABLE_COUNT = 1_375
REF_STALE_VIEW_PCT = 19.6
REF_STALE_VIEW_COUNT = 1_257
REF_NO_PRIOR_PCT = 24.1
REF_NO_PRIOR_COUNT = 1_546
REF_DECISIONS = 6_425
REF_REFRESH_STALLED_DECISIONS = 1_045
REF_REFRESH_STALLED_SHARE_PCT = 83.1

GATE_PCT = 5.0


@pytest.fixture(scope="module")
def dataset() -> dict:
    return json.loads(DATASET_PATH.read_text())


@pytest.fixture(scope="module")
def doc() -> str:
    return DOC_PATH.read_text()


def test_dataset_and_doc_are_committed_and_linked(doc):
    assert DATASET_PATH.is_file(), "dataset must be committed under docs/dev/"
    assert DOC_PATH.is_file(), "record must be committed under docs/dev/"
    assert (
        "[`residency-retention-postfix-window-2026-12-17-to-12-18.json`]"
        in doc
    )
    assert WORK_ITEM in doc and PARENT_ITEM in doc


def test_window_is_exactly_24_hours_and_fresh_after_the_fix(dataset):
    meta = dataset["meta"]
    start = datetime.strptime(meta["window_start"], "%Y-%m-%d %H:%M:%S")
    end = datetime.strptime(meta["window_end"], "%Y-%m-%d %H:%M:%S")
    assert start == WINDOW_START
    assert end == WINDOW_END
    assert end - start == timedelta(hours=24)
    assert meta["window_hours"] == 24.0
    assert meta["reference_window"] == "2026-11-30 23:42:00 -> 2026-12-01 23:42:00"

    anchor = meta["deploy_anchor"]
    assert anchor["loaded_build"] == "b34c4f407"
    assert anchor["fix_commit"] == "1c213ffca"
    assert anchor["fix_item"] == "LP-0MXBECO6U003HK6O"
    assert anchor["pid"] == 742459
    assert anchor["startup_logged"] == "2026-12-17T21:54:38Z"
    assert ANCHOR_RESTART < WINDOW_START


def test_window_is_restart_free_and_post_window_restart_is_outside(dataset):
    validity = dataset["validity"]
    assert validity["restart_free"] is True
    assert validity["proxy_restarts_in_window"] == 0
    assert validity["backend_restarts_in_window"] == 0
    assert validity["log_coverage"]["complete"] is True
    assert validity["log_coverage"]["measured_hours"] == 24.0
    assert validity["log_coverage"]["gaps"] == []

    post = dataset["meta"]["post_window_restart"]
    assert post["startup_logged"] == "2026-12-18T21:59:59Z"
    assert post["pid"] == 1287165
    assert POST_WINDOW_RESTART > WINDOW_END, (
        "a restart after the window closed does not void it; one inside would"
    )


def test_measured_ratio_share_recomputes_and_clears_the_gate(dataset):
    residency = dataset["residency"]
    validity = dataset["validity"]
    decisions = residency["decisions"]
    measured = residency["measured"]
    measurable = residency["measurable"]

    assert decisions == 5_035
    assert measured == 3_422
    assert measurable == 3_425
    assert residency["unmeasurable"] == 1_610

    recomputed_measurable = measured / measurable * 100
    assert recomputed_measurable == pytest.approx(
        residency["measured_share_measurable_pct"], abs=1e-3
    )
    assert recomputed_measurable == pytest.approx(
        validity["measured_share_measurable_pct"], abs=1e-3
    )
    assert recomputed_measurable == pytest.approx(99.9124, abs=1e-4)
    assert recomputed_measurable >= validity["measured_share_gate_pct"] == GATE_PCT
    assert validity["gate_met"] is True

    recomputed_all = measured / decisions * 100
    assert recomputed_all == pytest.approx(residency["measured_share_pct"], abs=1e-3)
    assert recomputed_all == pytest.approx(validity["measured_share_all_pct"], abs=1e-3)

    # Movement against the reference values, recomputed from counts.
    ref_share = REF_MEASURED_COUNT / REF_MEASURABLE_COUNT * 100
    assert ref_share == pytest.approx(REF_MEASURED_SHARE_PCT, abs=0.01)
    movement = dataset["movement"]["measured_ratio_share_measurable"]
    assert movement["reference_pct"] == REF_MEASURED_SHARE_PCT
    assert movement["this_pct"] == pytest.approx(recomputed_measurable, abs=1e-3)
    assert movement["verdict"] == "improved"


def test_unmeasured_reason_counts_and_shares_reconcile(dataset):
    residency = dataset["residency"]
    reasons = residency["unmeasured_reasons"]
    decisions = residency["decisions"]

    assert reasons == {
        "unavailable:no_prior_measurement": 1,
        "unavailable:no_slot": 1_609,
        "unavailable:stale_view": 3,
    }
    assert sum(reasons.values()) + residency["measured"] == decisions
    assert (
        reasons["unavailable:no_slot"]
        + reasons["unavailable:no_prior_measurement"]
    ) == residency["unmeasurable"]
    assert decisions - residency["unmeasurable"] == residency["measurable"]

    shares = residency["unmeasured_reason_shares_of_decisions_pct"]
    for reason, count in reasons.items():
        assert shares[reason] == pytest.approx(count / decisions * 100, abs=1e-3)

    # Reference counts and denominators are pinned beside the fresh values.
    ref = dataset["reference_values"]
    assert ref["stale_view"]["decisions"] == REF_STALE_VIEW_COUNT
    assert ref["stale_view"]["decisions_total"] == REF_DECISIONS
    assert ref["stale_view"]["share_of_decisions_pct"] == REF_STALE_VIEW_PCT
    assert ref["no_prior_measurement"]["decisions"] == REF_NO_PRIOR_COUNT
    assert ref["no_prior_measurement"]["decisions_total"] == REF_DECISIONS
    assert ref["no_prior_measurement"]["share_of_decisions_pct"] == REF_NO_PRIOR_PCT
    assert REF_STALE_VIEW_COUNT / REF_DECISIONS * 100 == pytest.approx(
        REF_STALE_VIEW_PCT, abs=0.05
    )
    assert REF_NO_PRIOR_COUNT / REF_DECISIONS * 100 == pytest.approx(
        REF_NO_PRIOR_PCT, abs=0.05
    )


def test_residual_shares_and_dominant_cause_movement(dataset):
    residency = dataset["residency"]
    decisions = residency["decisions"]
    reasons = residency["unmeasured_reasons"]
    movement = dataset["movement"]

    stale_share = reasons["unavailable:stale_view"] / decisions * 100
    no_prior_share = reasons["unavailable:no_prior_measurement"] / decisions * 100
    assert stale_share == pytest.approx(movement["stale_view"]["this_pct"], abs=1e-3)
    assert no_prior_share == pytest.approx(
        movement["no_prior_measurement"]["this_pct"], abs=1e-3
    )
    assert stale_share < REF_STALE_VIEW_PCT
    assert no_prior_share < REF_NO_PRIOR_PCT
    assert movement["stale_view"]["verdict"] == "improved"
    assert movement["no_prior_measurement"]["verdict"] == "improved"

    # Reference dominant cause was refresh_stalled, 83.1 % of stale_view.
    assert REF_REFRESH_STALLED_DECISIONS / REF_STALE_VIEW_COUNT * 100 == pytest.approx(
        REF_REFRESH_STALLED_SHARE_PCT, abs=0.05
    )
    attribution = dataset["attribution"]["stale_view"]
    assert attribution["decisions"] == reasons["unavailable:stale_view"] == 3
    by_class = attribution["by_class"]
    assert by_class["refresh_stalled"]["decisions"] == 0
    assert by_class["ttl_ceiling"]["decisions"] == 0
    assert by_class["unclassified"]["decisions"] == 0
    assert by_class["child_port_fallback"]["decisions"] == 3
    assert sum(entry["decisions"] for entry in by_class.values()) == 3
    # A tiny remaining residual is attributed, not suppressed.
    assert attribution["by_age_band"]["5-10s"] == 3
    assert attribution["by_refresh_outcome"]["poll_timeout"] == 3
    assert attribution["child_port_fallback_warnings_in_window"] == 287

    dominant = movement["dominant_cause"]
    assert dominant["cause"] == "refresh_stalled"
    assert dominant["reference_decisions"] == REF_REFRESH_STALLED_DECISIONS
    assert dominant["reference_share_of_stale_view_pct"] == REF_REFRESH_STALLED_SHARE_PCT
    assert dominant["this_decisions"] == 0
    assert dominant["verdict"] == "improved"
    assert dominant["consistent_with_mechanism"] is True


def test_no_prior_and_no_slot_attribution_are_complete(dataset):
    attribution = dataset["attribution"]
    no_prior = attribution["no_prior_measurement"]
    assert no_prior["decisions"] == 1
    assert no_prior["sessions"] == 1
    assert sum(c["decisions"] for c in no_prior["by_class"].values()) == 1
    assert no_prior["by_class"]["unclassified"]["decisions"] == 1

    no_slot = attribution["no_slot_causes"]
    assert no_slot == {"first_dispatch": 0, "pool_exhausted": 1_609, "reassigned_in_turn": 0}
    dominant_residual = attribution["dominant_residual_cause"]
    assert dominant_residual["cause"] == "pool_exhausted"
    assert dominant_residual["residual"] == "no_slot"
    assert dominant_residual["decisions"] == 1_609
    assert dominant_residual["linked_work_item"] == "LP-0MXHML0OJ0045WL6"


def test_doc_records_the_verdict_reference_values_and_limitations(doc):
    for needle in (
        "**improved**",
        "99.9 %",
        "3,422 / 3,425",
        "8.58 %",
        "118 / 1,375",
        "0.06 %",
        "3 / 5,035",
        "19.6 %",
        "1,257 / 6,425",
        "0.02 %",
        "1 / 5,035",
        "24.1 %",
        "1,546 / 6,425",
        "83.1 %",
        "1,045 / 1,257",
        "refresh_stalled",
        "child_port_fallback",
        "287",
        "No contradiction",
        "LP-0MXHML0OJ0045WL6",
        "~/proxy-usage-reports/residency-retention-postfix-2026-12-18/report.md",
    ):
        assert needle in doc, f"record must state {needle!r}"
    assert "LP-0-MX" not in doc, "malformed work-item id"


def test_calendar_records_the_measured_window_and_refreshed_anchor():
    calendar = CALENDAR_PATH.read_text()
    assert "### 3.4 Measured windows" in calendar
    measured_section = calendar.split("### 3.4", 1)[1]
    assert WORK_ITEM in measured_section
    assert "2026-12-17T21:55:00Z → 2026-12-18T21:55:00Z" in measured_section
    assert "residency-retention-postfix-window-2026-12-17-to-12-18.md" in measured_section
    # Live anchor is refreshed to the attributed post-window restart.
    anchor_section = calendar.split("## 2. Current restart-free anchor", 1)[1].split(
        "## 3.", 1
    )[0]
    assert "1287165" in anchor_section
    assert "2026-12-18T21:59:59Z" in anchor_section
    assert "e1498d5b7" in anchor_section
