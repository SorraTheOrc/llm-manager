#!/usr/bin/env python3
"""Artefact-contract tests for the slot-attribution post-deploy 24 h window.

LP-0MX92P9SU004RBO7 measures the eviction-line slot-attribution change
(children LP-0MXAZM61U009P655 / LP-0MXAZM94X00507Z2 / LP-0MXAZMDXX000OAD7)
over a restart-free 24 h post-deploy window and commits the evidence as
``docs/dev/never-started-mechanism-postdeploy-24h.json`` plus the § 9.3
comparison table in ``docs/dev/never-started-mechanism-w4-24h.md``.

The ACs are numbers, so they are pinned here instead of trusted to prose:

1. The window is exactly 24 h, half-open, starting at the first whole minute
   after the deploy anchor.
2. The resolution split sums exactly to the never-started total.
3. The AC3 headline is materially lower than the committed W4 baseline and
   ``blind_no_reason_emitted`` is 0; the doc records before/after.
4. The measurement calendar records the window and its restart anchor.

No production log is read: the committed artefacts are the record.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs" / "dev"

DOC_PATH = DOCS_DIR / "never-started-mechanism-w4-24h.md"
DATASET_PATH = DOCS_DIR / "never-started-mechanism-postdeploy-24h.json"
BASELINE_PATH = DOCS_DIR / "never-started-mechanism-w4-24h.json"
CALENDAR_PATH = DOCS_DIR / "measurement-windows.md"

WORK_ITEM = "LP-0MX92P9SU004RBO7"

WINDOW_START = datetime(2026, 12, 31, 14, 54, 0)
WINDOW_END = datetime(2027, 1, 1, 14, 54, 0)
#: The anchor restart that loaded the change (first whole minute after it).
ANCHOR_RESTART = datetime(2026, 12, 31, 14, 53, 36)

#: Frozen committed figures: W4 before baseline and the post-deploy window.
BASELINE_NEVER_STARTED = 78
BASELINE_UNATTRIBUTABLE = 68
AFTER_NEVER_STARTED = 14
AFTER_UNATTRIBUTABLE = 1
AFTER_RESOLVED = 13
AFTER_COUNTABLY_UNAVAILABLE = 1
AFTER_BLIND = 0


@pytest.fixture(scope="module")
def dataset() -> dict:
    return json.loads(DATASET_PATH.read_text())


@pytest.fixture(scope="module")
def baseline() -> dict:
    return json.loads(BASELINE_PATH.read_text())


@pytest.fixture(scope="module")
def doc() -> str:
    return DOC_PATH.read_text()


@pytest.fixture(scope="module")
def calendar() -> str:
    return CALENDAR_PATH.read_text()


def test_dataset_and_doc_are_committed_and_linked(doc):
    assert DATASET_PATH.is_file(), "post-deploy dataset must be committed"
    assert DOC_PATH.is_file(), "measurement doc must be committed"
    assert "[`never-started-mechanism-postdeploy-24h.json`]" in doc


def test_window_is_exactly_24_hours_and_anchored_after_the_restart(dataset):
    window = dataset["window"]
    start = datetime.strptime(window["start"], "%Y-%m-%d %H:%M:%S")
    end = datetime.strptime(window["end"], "%Y-%m-%d %H:%M:%S")
    assert start == WINDOW_START
    assert end == WINDOW_END
    assert end - start == timedelta(hours=24)
    assert window["hours"] == 24.0
    # First whole minute after the anchor restart that loaded the change.
    first_whole_minute = ANCHOR_RESTART.replace(second=0) + timedelta(minutes=1)
    assert start == first_whole_minute


def test_dataset_source_is_complete(dataset):
    source = dataset["source"]
    assert source["unreadable_files"] == []
    assert source["files_read"] > 0
    assert source["lines_in_window"] > 0


def test_population_and_resolution_split(dataset):
    population = dataset["population"]
    resolution = dataset["slot_id_resolution"]
    assert population["never_started"] == AFTER_NEVER_STARTED
    assert population["unattributable_never_started"] == AFTER_UNATTRIBUTABLE
    assert resolution["never_started_total"] == AFTER_NEVER_STARTED
    assert resolution["resolved_slot_id"] == AFTER_RESOLVED
    assert resolution["countably_unattributable"] == AFTER_COUNTABLY_UNAVAILABLE
    assert resolution["blind_no_reason_emitted"] == AFTER_BLIND
    assert (
        resolution["resolved_slot_id"]
        + resolution["countably_unattributable"]
        + resolution["blind_no_reason_emitted"]
    ) == resolution["never_started_total"]
    assert resolution["countably_unattributable"] == sum(
        resolution["by_unavailable_reason"].values()
    )


def test_headline_is_materially_lower_than_the_committed_w4_baseline(
    dataset, baseline
):
    assert baseline["population"]["never_started"] == BASELINE_NEVER_STARTED
    assert (
        baseline["population"]["unattributable_never_started"]
        == BASELINE_UNATTRIBUTABLE
    )
    before_share = BASELINE_UNATTRIBUTABLE / BASELINE_NEVER_STARTED
    after_share = (
        AFTER_UNATTRIBUTABLE / AFTER_NEVER_STARTED
    )
    assert after_share < before_share / 2, (
        f"after share {after_share:.3f} is not materially lower than "
        f"before share {before_share:.3f}"
    )
    resolution = dataset["slot_id_resolution"]
    assert resolution["blind_no_reason_emitted"] == 0
    # The pre-change corpus carries no reason field, so all 68 were blind.
    assert "slot_id_resolution" not in baseline


def test_doc_table_records_before_and_after_figures(doc):
    assert (
        "| `population.unattributable_never_started` — **the AC3 headline** "
        "| 68 of 78 (87.2 %) | **1 of 14 (7.1 %)** |"
    ) in doc
    assert "| `slot_id_resolution.resolved_slot_id` | 10 (derived, § 9.2) | 13 |" in doc
    assert (
        "| `slot_id_resolution.countably_unattributable` | 0 (derived) "
        "| 1 (`ambiguous_processing_slots`) |"
    ) in doc
    assert (
        "| `slot_id_resolution.blind_no_reason_emitted` | 68 (derived) "
        "| **0** (expected 0 — achieved) |"
    ) in doc
    # The unattributed batched anchor restart is stated, not hidden.
    assert "source=manual actor=unknown reason=manual (no reason provided)" in doc


def test_measurement_calendar_records_the_window(calendar):
    assert WORK_ITEM in calendar
    assert "2026-12-31 14:54:00" in calendar
    assert "2027-01-01 14:54:00" in calendar
    assert "20102d822" in calendar
    assert "never-started-mechanism-postdeploy-24h.json" in calendar
