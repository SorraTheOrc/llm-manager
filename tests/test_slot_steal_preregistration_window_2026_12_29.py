#!/usr/bin/env python3
"""Artefact-contract tests for the re-registered single-slot 24 h window.

LP-0MY7JQKT8007RPYP re-registers the lapsed 2026-12-21 span from the latest 12
consecutive nightly reports and commits the evidence as
``docs/dev/slot-steal-preregistration-demand-2026-12-15-to-12-27.json`` and the
record as ``docs/dev/slot-steal-preregistration-window-2026-12-29.md``. The
acceptance criteria are numbers and dates, so they are pinned here instead of
trusted to prose:

1. The evidence covers the 12 consecutive nightly reports from 2026-12-15 to
   2026-12-27 and the weekday means recompute from the per-day table.
2. The quietest hour-of-day is 09:00-10:00, and both window edges use it.
3. The new span is exactly 24 h, 2026-12-29T09:00:00Z -> 2026-12-30T09:00:00Z,
   with matching epoch/local values.
4. The record supersedes the lapsed 2026-12-21 record, records that span as
   never opened (dispatch disabled), records the attributed 4-slot restart
   inside it, and claims no measurement was taken in it.
5. The window geometry is 1 x 655,360 (``apply --arm B`` explicitly not used),
   the close-time restore means the shipped configuration, and no
   pre-registered rule changed (thresholds, queries, window length, abort
   trigger); no configuration change, restart or arm apply is claimed.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs" / "dev"

EVIDENCE_PATH = DOCS_DIR / "slot-steal-preregistration-demand-2026-12-15-to-12-27.json"
RECORD_PATH = DOCS_DIR / "slot-steal-preregistration-window-2026-12-29.md"
LAPSED_RECORD_PATH = DOCS_DIR / "slot-steal-preregistration-window-2026-12-21.md"

EXPECTED_REPORTS = [
    ("2026-12-17", "2026-12-15 05:00:01 -> 2026-12-16 05:00:01", "Tuesday", 2712),
    ("2026-12-18", "2026-12-16 05:00:01 -> 2026-12-17 05:00:01", "Wednesday", 1613),
    ("2026-12-19", "2026-12-17 05:00:01 -> 2026-12-18 05:00:01", "Thursday", 2165),
    ("2026-12-20", "2026-12-18 05:00:01 -> 2026-12-19 05:00:01", "Friday", 2667),
    ("2026-12-20_2", "2026-12-19 05:00:01 -> 2026-12-20 05:00:01", "Saturday", 1554),
    ("2026-12-22", "2026-12-20 05:00:01 -> 2026-12-21 05:00:01", "Sunday", 2102),
    ("2026-12-23", "2026-12-21 05:00:01 -> 2026-12-22 05:00:01", "Monday", 2559),
    ("2026-12-24", "2026-12-22 05:00:01 -> 2026-12-23 05:00:01", "Tuesday", 3071),
    ("2026-12-25", "2026-12-23 05:00:02 -> 2026-12-24 05:00:02", "Wednesday", 3786),
    ("2026-12-26", "2026-12-24 05:00:01 -> 2026-12-25 05:00:01", "Thursday", 2301),
    ("2026-12-27", "2026-12-25 05:00:01 -> 2026-12-26 05:00:01", "Friday", 3730),
    ("2026-12-27_2", "2026-12-26 05:00:01 -> 2026-12-27 05:00:01", "Saturday", 3908),
]

NEW_START = datetime(2026, 12, 29, 9, 0, 0, tzinfo=UTC)
NEW_END = datetime(2026, 12, 30, 9, 0, 0, tzinfo=UTC)
NEW_START_EPOCH = 1798534800
NEW_END_EPOCH = 1798621200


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
    assert expected["Monday"] == 2559.0
    assert expected["Tuesday"] == 2891.5
    assert expected["Wednesday"] == 2699.5


def test_quietest_hour_is_0900_and_edges_use_it(evidence):
    per_hour = evidence["per_hour_of_day"]
    assert len(per_hour) == 24
    assert all(row["days"] == 12 for row in per_hour)
    quietest = min(per_hour, key=lambda row: row["local_served_mean_per_hour"])
    assert quietest["hour_local"] == "09:00-10:00"
    assert quietest["local_served_mean_per_hour"] == 50.42
    assert quietest["local_attempts_mean_per_hour"] == 51.17
    assert quietest["requests_started_mean_per_hour"] == 51.17
    assert quietest["local_dispatch_mean_per_hour"] == 63.17
    assert evidence["conclusion"]["quietest_hour_local"] == "09:00-10:00"
    assert evidence["conclusion"]["new_span_start_utc"] == "2026-12-29T09:00:00Z"
    assert evidence["conclusion"]["new_span_end_utc"] == "2026-12-30T09:00:00Z"


def test_new_span_is_exactly_24_hours_with_matching_local_and_epoch(record):
    assert NEW_END - NEW_START == timedelta(hours=24)
    assert (NEW_END - NEW_START).total_seconds() == 86400
    assert int(NEW_START.timestamp()) == NEW_START_EPOCH
    assert int(NEW_END.timestamp()) == NEW_END_EPOCH
    for token in (
        "2026-12-29T09:00:00Z",
        "2026-12-30T09:00:00Z",
        "2026-12-29 09:00 GMT",
        "2026-12-30 09:00 GMT",
        str(NEW_START_EPOCH),
        str(NEW_END_EPOCH),
        "24 h exactly",
        "Tuesday 09:00 → Wednesday 09:00",
        "09:00–10:00",
    ):
        assert token in record, f"new record must name {token!r}"


def test_record_supersedes_and_records_the_lapse_as_never_opened(record):
    assert "supersedes" in record.lower()
    assert "slot-steal-preregistration-window-2026-12-21.md" in record
    for token in (
        "2026-12-21T06:00:00Z",
        "2026-12-22T06:00:00Z",
        "1797832800",
        "1797919200",
        "never opened",
        "missed",
        "LP-0MXBDSTUG0075B2Z",
        ".herdr-downtime-disabled",
        "2026-12-08 20:12Z",
        "2026-12-08 19:50Z",
        # the attributed 4-slot restart landed inside the lapsed span
        "2026-12-22T00:52:44Z",
        "2026-12-22T00:52:50.937Z",
        "0e09f2e57",
    ):
        assert token in record, f"lapse record must include {token!r}"
    assert "no measurement was taken" in record.lower()


def test_geometry_restore_and_unchanged_rules(record):
    lowered = record.lower()
    # 1 x 655,360 window geometry; Arm B explicitly not used.
    for token in (
        "1 × 655,360",
        "session_slot_pool_size: 1",
        "local_model_ctx_size: 655360",
        "local_large_context_warm_cache_threshold: 300000",
        "local_large_context_cold_cache_threshold: 38000",
        "local_large_context_economic_ceiling_ratio: 0.4578",
        # compared case-insensitively (the record lowercases to 'apply --arm b')
        "apply --arm b",
        "not used",
        # close-time restore means the shipped configuration, not 2 x 327,680
        "shipped configuration",
        "4 slots × 163,840",
        # no pre-registered rule changed
        "`>= 5` steals per 100 local turns",
        "`<= 50 %`",
        "`[24h]`",
        "`increase()`",
        "24 h",
        "abort trigger",
        "no configuration was changed",
        "no restart was performed",
        "live geometry stays 4 slots",
        "session_slot_pool_size: 4",
        "--parallel 4 --ctx-size 655360",
    ):
        assert token in lowered, f"geometry/rule statement missing {token!r}"


def test_four_slot_caveat_is_stated(record):
    lowered = record.lower()
    # the demand sample straddles the 2 -> 4 slot change
    assert "2 → 4 slot change" in record or "2 → 4 slot" in record
    assert "4 slots" in lowered
    assert "method" in lowered and "unchanged" in lowered
