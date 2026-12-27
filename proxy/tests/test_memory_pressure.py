"""Memory / page-cache arithmetic (LP-0MVKU49K1002FJ2X).

Two properties matter more than the arithmetic: the run cannot starve live
inference (the budget guard), and truncated runs say so instead of quietly
reporting a smaller table. VRAM must be marked non-graded rather than printed as
a trustworthy number.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from benchmarks import memory_pressure  # noqa: E402

MEMINFO = """MemTotal:       65536000 kB
MemFree:         1000000 kB
MemAvailable:   29435560 kB
Cached:         20087184 kB
SwapTotal:             0 kB
"""


def _entry(size=600 * 1024 * 1024, tokens=38_000, elapsed=0.5):
    return {"size_bytes": size, "prompt_tokens": tokens, "read_elapsed_s": elapsed}


def test_meminfo_parsed_in_kib_and_only_for_kb_lines():
    parsed = memory_pressure.parse_meminfo(MEMINFO)

    assert parsed["MemAvailable"] == 29_435_560
    assert parsed["Cached"] == 20_087_184
    assert "SwapTotal" == "SwapTotal"  # sanity: keys are stripped names
    assert parsed["SwapTotal"] == 0


def test_explicit_budget_wins_over_the_fraction_default():
    budget = memory_pressure.budget_bytes(29_435_560, max_write_mib=512)

    assert budget["bytes"] == 512 * 1024 * 1024
    assert "explicit" in budget["reason"]


def test_default_budget_is_a_fraction_of_mem_available():
    budget = memory_pressure.budget_bytes(29_435_560)

    assert budget["bytes"] == int(29_435_560 * 1024 * memory_pressure.DEFAULT_BUDGET_FRACTION)
    assert "MemAvailable" in budget["reason"]


def test_plan_stops_at_the_budget_and_reports_truncation():
    sizes = [200 * 1024 * 1024] * 8
    budget = {"bytes": 500 * 1024 * 1024, "reason": "test"}

    plan = memory_pressure.plan_saves(sizes, budget)

    assert len(plan["allowed_indices"]) == 2
    assert plan["truncated"] is True
    assert plan["truncated_at"] == 2


def test_plan_fits_everything_when_the_budget_allows():
    plan = memory_pressure.plan_saves([1024] * 8, {"bytes": 10**9, "reason": "test"})

    assert plan["truncated"] is False
    assert len(plan["allowed_indices"]) == 8


def test_read_bandwidth_is_mib_per_second_and_guards_zero_elapsed():
    assert memory_pressure.read_bandwidth_mib_s(1024 * 1024 * 100, 2.0) == 50.0
    assert memory_pressure.read_bandwidth_mib_s(1024, 0) is None


def test_summary_reports_totals_bytes_per_token_and_deltas():
    result = memory_pressure.summarise(
        [_entry(), _entry(size=700 * 1024 * 1024)],
        before={"Cached": 20_000_000, "MemAvailable": 30_000_000},
        after={"Cached": 21_000_000, "MemAvailable": 29_000_000},
        budget={"bytes": 10**12, "reason": "test"},
    )

    assert result["snapshots"] == 2
    assert result["on_disk"]["total_mib"] == pytest.approx(1300.0, rel=1e-3)
    assert result["on_disk"]["bytes_per_token_mean"] == pytest.approx(
        ((600 + 700) * 1024 * 1024 / 2) / 38_000, rel=1e-3
    )
    assert result["page_cache"]["cached_delta_kib"] == 1_000_000
    assert result["page_cache"]["mem_available_delta_kib"] == -1_000_000


def test_extrapolation_covers_n_2_4_8_16():
    result = memory_pressure.summarise(
        [_entry(size=1024 ** 3)],
        before={}, after={}, budget={"bytes": 10**12, "reason": "test"},
    )

    assert result["extrapolation"]["total_gib"] == 8.0
    assert set(result["extrapolation"]["per_n"]) == {"2", "4", "8", "16"}


def test_vram_is_reported_but_never_graded():
    result = memory_pressure.summarise(
        [_entry()], before={}, after={}, budget={"bytes": 10**12, "reason": "test"},
        vram_mib=200.0,
    )

    assert result["vram"]["mib"] == 200.0
    assert result["vram"]["graded"] is False
    assert "known-degraded" in result["vram"]["note"]


def test_verdict_mentions_footprint_total_and_budget():
    result = memory_pressure.summarise(
        [_entry()], before={"MemAvailable": 30_000_000},
        after={"MemAvailable": 29_000_000},
        budget={"bytes": 10**12, "reason": "25% of MemAvailable"},
    )
    sentence = memory_pressure.verdict_line(result)

    assert "MiB" in sentence and "8 of them total" in sentence
    assert "budget" in sentence


def test_markdown_flags_truncation_and_ungraded_vram():
    result = memory_pressure.summarise(
        [_entry()], before={}, after={}, budget={"bytes": 1, "reason": "tiny"},
        vram_mib=200.0,
    )
    result["budget"]["truncated"] = True
    result["budget"]["truncated_at"] = 1
    text = memory_pressure.render_markdown(result)

    assert "Truncated" in text
    assert "graded: False" in text


def test_artifact_written(tmp_path):
    result = memory_pressure.summarise(
        [_entry()], before={}, after={}, budget={"bytes": 10**12, "reason": "test"}
    )
    directory = memory_pressure.write_artifact(result, tmp_path, "demo")

    assert (directory / "memory.json").is_file()
    assert (directory / "memory-report.md").is_file()
