#!/usr/bin/env python3
"""Artefact-contract tests for the re-registered single-slot 24 h window.

LP-0MXRHGIKP00992IV re-registers the lapsed 2026-12-14 span from the latest 12
consecutive nightly reports and commits the evidence as
``docs/dev/slot-steal-preregistration-demand-2026-12-04-to-12-16.json`` and the
record as ``docs/dev/slot-steal-preregistration-window-2026-12-21.md``. The
acceptance criteria are numbers and dates, so they are pinned here instead of
trusted to prose:

1. The evidence covers the 12 consecutive nightly reports from 2026-12-04 to
   2026-12-16 and the weekday means recompute from the per-day table.
2. The quietest hour-of-day is 06:00-07:00, and both window edges use it.
3. The new span is exactly 24 h, 2026-12-21T06:00:00Z -> 2026-12-22T06:00:00Z,
   with matching epoch/local values.
4. The record supersedes the lapsed 2026-12-14 record and records the lapse as
   never opened (dispatch disabled), claiming no measurement in it.
5. No pre-registered rule changed (thresholds, queries, window length) and no
   configuration change, restart or Arm B apply is claimed.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs" / "dev"

EVIDENCE_PATH = DOCS_DIR / "slot-steal-preregistration-demand-2026-12-04-to-12-16.json"
RECORD_PATH = DOCS_DIR / "slot-steal-preregistration-window-2026-12-21.md"
LAPSED_RECORD_PATH = DOCS_DIR / "slot-steal-preregistration-window-2026-12-14.md"

EXPECTED_REPORTS = [
    ("2026-12-06", "2026-12-04 05:00:01 -> 2026-12-05 05:00:01", "Friday", 2498),
    ("2026-12-07", "2026-12-05 05:00:01 -> 2026-12-06 05:00:01", "Saturday", 3523),
    ("2026-12-07_2", "2026-12-06 05:00:01 -> 2026-12-07 05:00:01", "Sunday", 2404),
    ("2026-12-08_2", "2026-12-07 05:00:01 -> 2026-12-08 05:00:01", "Monday", 1459),
    ("2026-12-10", "2026-12-08 05:00:01 -> 2026-12-09 05:00:01", "Tuesday", 694),
    ("2026-12-10_2", "2026-12-09 05:00:01 -> 2026-12-10 05:00:01", "Wednesday", 786),
    ("2026-12-12", "2026-12-10 05:00:01 -> 2026-12-11 05:00:01", "Thursday", 5665),
    ("2026-12-13", "2026-12-11 05:00:01 -> 2026-12-12 05:00:01", "Friday", 4827),
    ("2026-12-14", "2026-12-12 05:00:01 -> 2026-12-13 05:00:01", "Saturday", 1069),
    ("2026-12-15", "2026-12-13 05:00:01 -> 2026-12-14 05:00:01", "Sunday", 1520),
    ("2026-12-16", "2026-12-14 05:00:01 -> 2026-12-15 05:00:01", "Monday", 3003),
    ("2026-12-17", "2026-12-15 05:00:01 -> 2026-12-16 05:00:01", "Tuesday", 2712),
]

NEW_START = datetime(2026, 12, 21, 6, 0, 0, tzinfo=UTC)
NEW_END = datetime(2026, 12, 22, 6, 0, 0, tzinfo=UTC)
NEW_START_EPOCH = 1797832800
NEW_END_EPOCH = 1797919200


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE_PATH.read_text())


@pytest.fixture(scope="module")
def record() -> str:
    # Collapse line wrapping so prose assertions do not depend on line breaks.
    return re.sub(r"\s+", " ", RECORD_PATH.read_text())


def test_artefacts_are_committed_beside_the_lapsed_record():
    assert EVIDENCE_PATH.is_file(), "evidence JSON must be committed under docs/dev/"
    assert RECORD_PATH.is_file(), "new pre-registration record must be committed"
    assert LAPSED_RECORD_PATH.is_file(), "the lapsed record must remain for the audit trail"


def test_per_day_table_covers_twelve_consecutive_nightly_reports(evidence):
    per_day = evidence["per_day"]
    assert len(per_day) == 12
    observed = [
        (d["report_dir"], d["window"], d["weekday"], d["local_served"]) for d in per_day
    ]
    assert observed == EXPECTED_REPORTS

    sources = evidence["sources"]["nightly_reports"]
    assert len(sources) == 12
    assert [s["dir"].rsplit("/", 1)[-1] for s in sources] == [r[0] for r in EXPECTED_REPORTS]
    assert [s["window"] for s in sources] == [r[1] for r in EXPECTED_REPORTS]


def test_weekday_means_recompute_from_per_day_totals(evidence):
    per_day = evidence["per_day"]
    expected = {}
    for weekday in (
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ):
        values = [d["local_served"] for d in per_day if d["weekday"] == weekday]
        expected[weekday] = round(sum(values) / len(values), 1)
    assert evidence["weekday_local_served_means"] == expected
    assert expected["Monday"] == 2231.0
    assert expected["Tuesday"] == 1703.0
    assert expected["Wednesday"] == 786.0


def test_quietest_hour_is_0600_and_edges_use_it(evidence):
    per_hour = evidence["per_hour_of_day"]
    assert len(per_hour) == 24
    assert all(row["days"] == 12 for row in per_hour)
    quietest = min(per_hour, key=lambda row: row["local_served_mean_per_hour"])
    assert quietest["hour_local"] == "06:00-07:00"
    assert quietest["local_served_mean_per_hour"] == 41.25
    assert quietest["local_attempts_mean_per_hour"] == 44.42
    assert quietest["requests_started_mean_per_hour"] == 44.58
    assert quietest["local_dispatch_mean_per_hour"] == 52.33
    assert evidence["conclusion"]["quietest_hour_local"] == "06:00-07:00"
    assert evidence["conclusion"]["new_span_start_utc"] == "2026-12-21T06:00:00Z"
    assert evidence["conclusion"]["new_span_end_utc"] == "2026-12-22T06:00:00Z"


def test_new_span_is_exactly_24_hours_with_matching_local_and_epoch(record):
    assert NEW_END - NEW_START == timedelta(hours=24)
    assert (NEW_END - NEW_START).total_seconds() == 86400
    assert int(NEW_START.timestamp()) == NEW_START_EPOCH
    assert int(NEW_END.timestamp()) == NEW_END_EPOCH
    for token in (
        "2026-12-21T06:00:00Z",
        "2026-12-22T06:00:00Z",
        "2026-12-21 06:00 GMT",
        "2026-12-22 06:00 GMT",
        str(NEW_START_EPOCH),
        str(NEW_END_EPOCH),
        "24 h exactly",
        "Monday 06:00 → Tuesday 06:00",
        "06:00–07:00",
    ):
        assert token in record, f"new record must name {token!r}"


def test_record_supersedes_and_records_the_lapse_as_never_opened(record):
    assert "supersedes" in record.lower()
    assert "slot-steal-preregistration-window-2026-12-14.md" in record
    for token in (
        "2026-12-14T07:00:00Z",
        "2026-12-15T07:00:00Z",
        "1797231600",
        "1797318000",
        "never opened",
        "missed",
        "LP-0MXBDSTUG0075B2Z",
        ".herdr-downtime-disabled",
        "2026-12-08 20:12Z",
        "2026-12-08 19:50Z",
    ):
        assert token in record, f"lapse record must include {token!r}"
    assert "no measurement was taken" in record.lower()


def test_no_pre_registered_rule_or_live_geometry_changed(record):
    lowered = record.lower()
    for token in (
        "`>= 5` steals per 100 local turns",
        "`<= 50 %`",
        "`[24h]`",
        "`increase()`",
        "24 h",
        "no configuration was changed",
        "no restart was performed",
        "live geometry stays 2 slots",
        "session_slot_pool_size: 2",
        "--parallel 2 --ctx-size 655360",
    ):
        assert token in lowered, f"unchanged-rule statement missing {token!r}"
