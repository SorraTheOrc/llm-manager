#!/usr/bin/env python3
"""Tests for the ladder reporter (LP-0MXGHV3DB0040X1Z).

The reporter turns the harness's one-JSON-object-per-size records into the
Markdown table a reviewer reads, following the capture→records→render pattern
of ``scripts/slot_geometry_ab_report.py``. These tests pin the table columns
and the pass/fail markup over committed fixture records, so a record-shape
change cannot silently drop a measured column.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ctx_ladder_report as report  # noqa: E402

FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "ctx_ladder"


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def test_load_records_reads_a_directory_in_ladder_order() -> None:
    records = report.load_records([FIXTURE_DIR])

    assert [r["ctx_size"] for r in records] == [262_144, 524_288]
    assert [r["role"] for r in records] == ["baseline", "candidate"]


def test_load_records_accepts_a_single_file(tmp_path: Path) -> None:
    one = tmp_path / "one.json"
    one.write_text(
        (FIXTURE_DIR / "262144.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    records = report.load_records([one])

    assert len(records) == 1
    assert records[0]["ctx_size"] == 262_144


def test_load_records_rejects_malformed_json(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")

    with pytest.raises(report.RecordError, match="not valid JSON"):
        report.load_records([bad])


def test_load_records_ignores_unrelated_files_in_a_directory(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("not a record", encoding="utf-8")
    (tmp_path / "record.json").write_text(
        (FIXTURE_DIR / "524288.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    records = report.load_records([tmp_path])

    assert [r["ctx_size"] for r in records] == [524_288]


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def test_markdown_table_contains_every_measured_column() -> None:
    markdown = report.render_markdown(report.load_records([FIXTURE_DIR]))

    # Table header: every AC-mandated figure has a column.
    assert markdown.splitlines()[0].startswith("|")
    for column in (
        "ctx",
        "per-slot",
        "role",
        "GTT used/total",
        "RSS steady/HWM",
        "MemAvailable warm",
        "Headroom vs floor",
        "prompt-eval tok/s",
        "decode tok/s",
        "cached_ratio",
        "cache states",
        "allocation",
        "verdict",
    ):
        assert column in markdown.splitlines()[0], column

    # Measured values, formatted for a reader.
    assert "| 262144 |" in markdown
    assert "| 524288 |" in markdown
    assert "45700/127428" in markdown
    assert "5200/39000" in markdown
    assert "74800.0" in markdown
    assert "100.2" in markdown
    assert "23.9" in markdown
    assert "0.980" in markdown
    assert "16" in markdown
    assert "ok" in markdown


def test_markdown_table_marks_pass_and_fail_with_the_failing_criterion() -> None:
    markdown = report.render_markdown(report.load_records([FIXTURE_DIR]))
    rows = [
        line
        for line in markdown.splitlines()
        if line.startswith("| ") and not line.startswith("| ctx ")
    ]

    assert len(rows) == 2
    baseline_row = next(row for row in rows if row.startswith("| 262144"))
    candidate_row = next(row for row in rows if row.startswith("| 524288"))
    assert "PASS" in baseline_row
    assert "FAIL (cached_ratio)" in candidate_row


def test_markdown_table_renders_an_unverdicted_record_as_not_evaluated() -> None:
    record = json.loads((FIXTURE_DIR / "524288.json").read_text(encoding="utf-8"))
    record["verdict"] = None

    markdown = report.render_markdown([record])

    assert "n/a" in markdown
    assert "PASS" not in markdown


def test_markdown_table_reports_a_missing_measurement_as_dash() -> None:
    record = json.loads((FIXTURE_DIR / "524288.json").read_text(encoding="utf-8"))
    record["memory"]["gtt_used_mib"] = None
    record["cache"]["cached_ratio"] = None

    markdown = report.render_markdown([record])

    assert "None/127428" not in markdown
    assert "n/a/127428" in markdown
    assert "nan" not in markdown.lower()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_prints_markdown_and_exits_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = report.main(["--records", str(FIXTURE_DIR)])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "| ctx |" in out
    assert "FAIL (cached_ratio)" in out


def test_cli_json_mode_emits_the_loaded_records(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = report.main(["--records", str(FIXTURE_DIR), "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert [r["ctx_size"] for r in payload["records"]] == [262_144, 524_288]


def test_cli_exits_non_zero_when_no_records_are_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = report.main(["--records", str(tmp_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "no ladder records" in captured.err.lower()


def test_load_records_unwraps_a_committed_measurement_record(tmp_path: Path) -> None:
    """A committed record holds every size in one file as a ``records`` array."""
    aggregate = tmp_path / "ctx-ladder-measurement.json"
    harness_records = [
        json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))
        for name in ("262144.json", "524288.json")
    ]
    aggregate.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "work_item": "LP-0MXGHV4620098YTL",
                "records": harness_records,
            }
        ),
        encoding="utf-8",
    )

    records = report.load_records([aggregate])

    assert [r["ctx_size"] for r in records] == [262_144, 524_288]


def test_load_records_unwraps_a_bare_array_record(tmp_path: Path) -> None:
    aggregate = tmp_path / "ctx-ladder-measurement.json"
    aggregate.write_text(
        (FIXTURE_DIR / "262144.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    payload = json.loads(aggregate.read_text(encoding="utf-8"))
    aggregate.write_text(json.dumps([payload, payload]), encoding="utf-8")

    records = report.load_records([aggregate])

    assert [r["ctx_size"] for r in records] == [262_144, 262_144]
