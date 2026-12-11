"""Save-cost aggregation tests (LP-0MVKU2ID0005FOJN).

The spike's save-cost table is arithmetic over rows, so it is tested as
arithmetic: percentiles, success rate, the bytes/token ratio against the KV
profile, and — most importantly — that failures are **counted in their class and
never retried away**, because the intermittent save ReadTimeout is one of the
results the measurement exists to produce.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from benchmarks import save_cost  # noqa: E402


def _save(target=38_000, outcome="ok", seconds=1.0, size=None, tokens=38_000):
    return {
        "action": "save",
        "band": "38k",
        "target_tokens": target,
        "outcome": outcome,
        "elapsed_s": seconds,
        "snapshot_bytes": size,
        "prompt_total": tokens,
    }


def test_success_rate_and_percentiles():
    rows = [
        _save(seconds=1.0),
        _save(seconds=2.0),
        _save(seconds=3.0),
        _save(seconds=10.0),
    ]
    cell = save_cost.save_cell(rows)

    assert cell["attempts"] == 4
    assert cell["success_rate"] == 1.0
    assert cell["save_s_max"] == 10.0
    assert cell["save_s_p50"] is not None
    assert cell["save_s_p90"] >= cell["save_s_p50"]


def test_failures_are_counted_by_class_and_not_dropped():
    rows = [
        _save(seconds=1.0),
        _save(outcome="timeout", seconds=None),
        _save(outcome="timeout", seconds=None),
        _save(outcome="http_error", seconds=None),
    ]
    cell = save_cost.save_cell(rows)

    assert cell["attempts"] == 4
    assert cell["ok"] == 1
    assert cell["success_rate"] == 0.25
    assert cell["failures"] == {"timeout": 2, "http_error": 1}
    # Percentiles come from successful saves only — a timeout has no duration,
    # and treating it as 0 would flatter the p50.
    assert cell["save_s_p50"] == 1.0


def test_failure_only_cell_has_no_percentiles():
    cell = save_cost.save_cell([_save(outcome="timeout", seconds=None)])

    assert cell["ok"] == 0
    assert cell["save_s_p50"] is None
    assert cell["save_s_max"] is None


def test_bytes_per_token_and_kv_cross_check():
    rows = [_save(size=38_000 * 4096, tokens=38_000)]
    result = save_cost.summarise_saves(rows, kv_bytes_per_token=4096.0)

    cell = result["by_size"]["38000"]
    assert cell["bytes_per_token"] == pytest.approx(4096.0, rel=1e-6)
    assert cell["bytes_per_token_vs_kv_table"] == pytest.approx(1.0, rel=1e-3)


def test_sizes_are_grouped_and_sorted_numerically():
    rows = [
        _save(target=124_000, tokens=124_000),
        _save(target=38_000, tokens=38_000),
        _save(target=72_000, tokens=72_000),
    ]
    result = save_cost.summarise_saves(rows)

    assert list(result["by_size"]) == ["38000", "72000", "124000"]
    assert result["attempts"] == 3


def test_missing_size_does_not_invent_a_number():
    cell = save_cost.save_cell([_save(size=None)])

    assert cell["snapshot_bytes_mean"] is None
    assert cell["bytes_per_token"] is None


def test_markdown_names_every_failure_class():
    rows = [_save(seconds=1.0), _save(outcome="timeout", seconds=None)]
    text = save_cost.render_markdown(save_cost.summarise_saves(rows))

    assert "timeout=1" in text
    assert "never retried" in text


def test_artifact_is_written(tmp_path):
    result = save_cost.summarise_saves([_save(size=1024, tokens=1024)])
    directory = save_cost.write_artifact(result, tmp_path, "demo")

    assert (directory / "save.json").is_file()
    assert (directory / "save-report.md").is_file()


def test_completion_rows_are_excluded_from_the_save_table():
    """The first real run mixed a 44.8 s prefill into the save p90.

    The driver records each completion beside its save for auditability, so the
    summariser must select save rows explicitly — otherwise the cost table's tail
    is a different operation's latency.
    """
    rows = [
        {"action": "completion", "outcome": "ok", "elapsed_s": 44.8,
         "target_tokens": 38_000, "prompt_total": 38_000},
        _save(seconds=0.424),
    ]
    cell = save_cost.save_cell(rows)

    assert cell["attempts"] == 1
    assert cell["save_s_p90"] == 0.424
    assert cell["save_s_max"] == 0.424


def test_bytes_per_token_falls_back_to_the_fixture_size():
    """A missing usage block must not erase the B/token column."""
    row = _save(size=38_000 * 4096)
    row.pop("prompt_total")
    row["target_tokens"] = 38_000

    cell = save_cost.save_cell([row])

    assert cell["bytes_per_token"] == pytest.approx(4096.0, rel=1e-6)
