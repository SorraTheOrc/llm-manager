#!/usr/bin/env python3
"""Tests for the committed ladder measurement record (LP-0MXGHV4620098YTL).

The measurement record is the input F4 (apply the window) and F5 (re-derive the
window-dependent constants) read. These tests pin the decision that record
states, so a later edit cannot silently adopt a rung that fails a criterion, or
adopt a size the record's own numbers do not support:

* the record is one JSON document with the ladder rungs inside it, so it loads
  through the F2 reporter (``scripts/ctx_ladder_report.py``);
* every rung declares a verdict and the adoption names a rung that is present,
  passing, and the largest passing one;
* the adopted rung clears the floor, floor + co-tenant, and — the binding
  constraint — floor + co-tenant with a full prompt cache;
* the rejected next increment is the rung above the adopted one and its
  computed shortfall is recorded as a positive number;
* the Markdown record carries the same adopted size and rejected increment as
  the JSON, so the two artefacts cannot drift apart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ctx_ladder_report as report  # noqa: E402

WORK_ITEM = "LP-0MXGHV4620098YTL"
DOCS_DIR = REPO_ROOT / "docs" / "dev"
JSON_RECORD = DOCS_DIR / f"ctx-ladder-measurement-{WORK_ITEM}.json"
MD_RECORD = DOCS_DIR / f"ctx-ladder-measurement-{WORK_ITEM}.md"


def load_record() -> dict:
    """Load the committed measurement record."""
    return json.loads(JSON_RECORD.read_text(encoding="utf-8"))


def ladder(record: dict) -> list[dict]:
    """Return the record's ladder rungs."""
    return record["ladder"]


# ---------------------------------------------------------------------------
# shape
# ---------------------------------------------------------------------------


def test_record_is_committed_next_to_its_markdown_twin() -> None:
    """Both artefacts exist under docs/dev and name the work item."""
    assert JSON_RECORD.is_file(), "the JSON record must be committed"
    assert MD_RECORD.is_file(), "the Markdown record must be committed"
    record = load_record()
    assert record["work_item"] == WORK_ITEM
    assert record["kind"] == "measured"


def test_record_loads_through_the_reporter() -> None:
    """The aggregate record is a valid input for the F2 reporter."""
    records = report.load_records([JSON_RECORD])

    assert len(records) == len(ladder(load_record()))


def test_every_rung_carries_a_verdict() -> None:
    """A rung without a verdict cannot be adopted or rejected."""
    rungs = ladder(load_record())

    assert rungs, "the ladder must not be empty"
    for rung in rungs:
        assert isinstance(rung["verdict_passed"], bool), rung["ctx_size"]
        assert "verdict_failing" in rung, rung["ctx_size"]


def test_ladder_covers_the_baseline_and_the_adopted_size() -> None:
    """The ladder must contain both the reference and the adopted rung."""
    record = load_record()
    sizes = {rung["ctx_size"] for rung in ladder(record)}

    assert 262_144 in sizes, "the baseline rung is the cached_ratio reference"
    assert record["adoption"]["ctx_size"] in sizes


# ---------------------------------------------------------------------------
# the adoption decision
# ---------------------------------------------------------------------------


def test_adopted_size_is_the_largest_passing_rung() -> None:
    """Adopting anything else would ignore a passing, larger increment."""
    record = load_record()
    passing = [r["ctx_size"] for r in ladder(record) if r["verdict_passed"]]

    assert passing, "no rung passed — the adoption cannot be justified"
    assert record["adoption"]["ctx_size"] == max(passing)


def test_adopted_rung_clears_the_floor_and_the_cotenant_allowance() -> None:
    """Both headroom constraints the item declares must hold."""
    record = load_record()
    adopted = record["adoption"]["ctx_size"]
    rung = next(r for r in ladder(record) if r["ctx_size"] == adopted)
    inputs = record["inputs"]

    assert rung["mem_available_warm_mib"] >= inputs["floor_mib"]
    assert rung["mem_available_warm_mib"] >= inputs["required_headroom_mib"]
    assert rung["margin_vs_floor_mib"] == round(
        rung["mem_available_warm_mib"] - inputs["floor_mib"], 1
    )
    assert rung["margin_vs_floor_plus_cotenant_mib"] == round(
        rung["mem_available_warm_mib"] - inputs["required_headroom_mib"], 1
    )


def test_adopted_rung_survives_the_worst_case_prompt_cache() -> None:
    """The binding constraint: a full cache still clears floor + co-tenant."""
    record = load_record()
    adopted = record["adoption"]["ctx_size"]
    rung = next(r for r in ladder(record) if r["ctx_size"] == adopted)
    cache_ram = record["host_geometry"]["cache_ram_mib"]
    required = record["inputs"]["required_headroom_mib"]

    expected = round(rung["mem_available_warm_mib"] - cache_ram - required, 1)
    assert rung["worst_case_cache_margin_mib"] == expected
    assert expected > 0, (
        "the adopted rung must clear floor + co-tenant with a full prompt "
        "cache — otherwise the reported binding constraint is contradicted"
    )


def test_rejected_next_increment_is_the_ladder_rung_above_the_adoption() -> None:
    """The rationale must name the next ladder size, not an arbitrary one."""
    record = load_record()
    adopted = record["adoption"]["ctx_size"]
    candidates = {r["ctx_size"] for r in ladder(record)}
    candidates.update(entry["ctx_size"] for entry in record["not_measured"])
    above = sorted(size for size in candidates if size > adopted)

    assert above, "the ladder must name a rung above the adopted window"
    assert record["adoption"]["rejected_next_increment"] == above[0]


def test_rejected_next_increment_cost_is_a_shortfall() -> None:
    """The rejected increment's cost follows from the recorded prediction."""
    record = load_record()
    cost = record["adoption"]["rejected_next_cost"]
    cache_ram = record["host_geometry"]["cache_ram_mib"]
    required = record["inputs"]["required_headroom_mib"]

    expected_margin = round(cost["predicted_mem_available_mib"] - cache_ram - required, 1)
    assert cost["worst_case_cache_margin_mib"] == expected_margin
    assert cost["shortfall_vs_required_mib"] == round(-expected_margin, 1)
    assert cost["shortfall_vs_required_mib"] > 0, (
        "the rejected increment must be a shortfall, otherwise the ladder "
        "stopped one rung too early"
    )


def test_predicted_versus_measured_delta_is_recorded_per_rung() -> None:
    """F1 feedback: every measured rung carries its predicted delta."""
    for rung in ladder(load_record()):
        assert rung["predicted_mem_available_mib"] > 0, rung["ctx_size"]
        assert rung["delta_measured_minus_predicted_mib"] == round(
            rung["mem_available_warm_mib"]
            - rung["predicted_mem_available_mib"],
            1,
        ), rung["ctx_size"]


def test_unmeasured_rungs_are_declared_not_silent() -> None:
    """A rung the ladder skipped must say so, with a reason."""
    record = load_record()
    measured = {rung["ctx_size"] for rung in ladder(record)}

    for entry in record["not_measured"]:
        assert entry["ctx_size"] not in measured
        assert entry["reason"].strip()


# ---------------------------------------------------------------------------
# the two artefacts agree
# ---------------------------------------------------------------------------


def test_markdown_names_the_adopted_size_and_the_rejected_increment() -> None:
    """The prose record must state the same decision as the JSON record."""
    record = load_record()
    adopted = record["adoption"]["ctx_size"]
    rejected = record["adoption"]["rejected_next_increment"]
    text = MD_RECORD.read_text(encoding="utf-8")

    assert f"{adopted:,}" in text, f"Markdown must name the adopted {adopted:,}"
    assert f"{rejected:,}" in text, f"Markdown must name the rejected {rejected:,}"
    assert f"{adopted // 2:,}" in text, "Markdown must state the per-slot figure"
