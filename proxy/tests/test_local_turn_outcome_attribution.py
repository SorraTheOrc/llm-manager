"""Contract tests for per-turn outcome attribution (LP-0MXBBYCR8005SCNH).

The residual child after trimming is *per-turn outcome* accounting on the
existing ``WindowLog`` parser: for every local turn, answered vs unanswered
with the unanswered share, the lease-release join, and the remote-exit
duration per unanswered turn. The synthetic fixture covers the shapes a naive
join gets wrong:

* a normal turn's post-completion ``lease_released`` (``virtual_slot_turn_end``)
  is a release *the turn saw* but still answered;
* a pre-first-byte abort logs its ``lease_released`` **before** the
  ``Stream started`` line (the teardown logs the stream start), so the turn
  must start at the local acceptance, not at the stream line;
* a turn with no terminal ``Stream finished`` at all stays unanswered with a
  null remote-exit duration (open at window end) rather than being dropped;
* the audit-tier ``audit_lease_released`` shares the suffix but is a different
  lease and must never join to a turn;
* a remote turn's ``Stream finished`` must not enter the local-turn denominator.
"""

from __future__ import annotations

import importlib
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
FIXTURE = Path(__file__).parent / "fixtures" / "local_turn_outcomes_synthetic.log"
WINDOW_START = datetime(2026, 12, 15, 10, 0, 0)
WINDOW_END = datetime(2026, 12, 15, 11, 0, 0)


@pytest.fixture(name="script", scope="module")
def _script():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    return importlib.import_module("analyse_prefill_deadline_residual")


@pytest.fixture(name="report", scope="module")
def _report(script):
    log = script.parse_window(
        script.read_log_lines([FIXTURE]), WINDOW_START, WINDOW_END
    )
    return script.build_report(log, WINDOW_START, WINDOW_END)


def _turn(block: dict, turn_id: str) -> dict:
    return next(row for row in block["turns"] if row["turn"] == turn_id)


def test_per_turn_outcomes_counts_and_unanswered_share(report):
    block = report["local_turn_outcomes"]

    assert block["local_turns"]["total"] == 6
    # The parent AC4 share uses the local ``Stream finished`` denominator.
    finished = block["local_stream_finished_turns"]
    assert finished["total"] == 4
    assert finished["answered"] == 3
    assert finished["answered_share"] == pytest.approx(0.75)
    assert finished["unanswered"] == 1
    assert finished["unanswered_share"] == pytest.approx(0.25)
    assert block["answered"]["total"] == 3
    assert block["answered"]["share"] == pytest.approx(0.75)
    assert block["unanswered"]["total"] == 1
    assert block["unanswered"]["share"] == pytest.approx(0.25)

    # Reported separately: fallback answered elsewhere, and client-visible
    # unanswered (no terminal from any provider).
    assert block["answered_elsewhere"]["total"] == 1
    client = block["client_visible_unanswered"]
    assert client["total"] == 2
    assert client["error_terminal"] == 1
    assert client["no_terminal"] == 1
    assert client["share_of_all_local_turns"] == pytest.approx(2 / 6, abs=1e-4)

    assert _turn(block, "t-answered")["outcome"] == "answered"
    assert _turn(block, "t-error")["outcome"] == "unanswered"
    assert _turn(block, "t-error")["cause"] == "error_terminal"
    assert _turn(block, "t-error")["terminal_reason"] == "error"
    assert _turn(block, "t-no-terminal")["outcome"] == "unanswered"
    assert _turn(block, "t-no-terminal")["cause"] == "no_terminal"
    assert _turn(block, "t-elsewhere")["outcome"] == "answered_elsewhere"
    assert _turn(block, "t-elsewhere")["has_local_terminal"] is False


def test_release_before_stream_started_joins_to_the_open_turn(report):
    """The teardown logs ``Stream started`` *after* the release (incident shape)."""
    block = report["local_turn_outcomes"]
    error_turn = _turn(block, "t-error")

    assert error_turn["accepted_ts"] == "2026-12-15 10:00:15.000"
    assert [r["reason"] for r in error_turn["lease_releases"]] == [
        "prefill_eta_exceeded"
    ]
    # A normal completion's turn-end release still joins, and the turn stays
    # answered — the join reports "saw a release", not "was killed".
    answered_turn = _turn(block, "t-answered")
    assert [r["reason"] for r in answered_turn["lease_releases"]] == [
        "virtual_slot_turn_end"
    ]
    assert answered_turn["outcome"] == "answered"


def test_lease_release_join_splits_answered_and_unanswered_by_reason(report):
    join = report["local_turn_outcomes"]["lease_release_join"]

    assert join["turns"] == 5
    assert join["answered"] == 3
    assert join["answered_local"] == 2
    assert join["answered_elsewhere"] == 1
    assert join["unanswered"] == 2
    assert join["unmatched_releases"] == 0
    assert join["by_reason"]["virtual_slot_turn_end"] == {
        "turns": 2,
        "answered": 2,
        "answered_local": 2,
        "answered_elsewhere": 0,
        "unanswered": 0,
    }
    assert join["by_reason"]["prefill_eta_exceeded"] == {
        "turns": 1,
        "answered": 0,
        "answered_local": 0,
        "answered_elsewhere": 0,
        "unanswered": 1,
    }
    assert join["by_reason"]["prefill_deadline"] == {
        "turns": 1,
        "answered": 0,
        "answered_local": 0,
        "answered_elsewhere": 0,
        "unanswered": 1,
    }
    assert join["by_reason"]["measured_cache_deficit"] == {
        "turns": 1,
        "answered": 1,
        "answered_local": 0,
        "answered_elsewhere": 1,
        "unanswered": 0,
    }


def test_remote_exit_duration_is_reported_per_unanswered_turn(report):
    block = report["local_turn_outcomes"]

    error_turn = _turn(block, "t-error")
    # failure 10:00:27.408 → next local re-entry (local_accepted 10:00:40.000)
    assert error_turn["failure_ts"] == "2026-12-15 10:00:27.408"
    assert error_turn["resumed_ts"] == "2026-12-15 10:00:40.000"
    assert error_turn["remote_exit_s"] == pytest.approx(12.592)
    assert error_turn["remote_exit_open"] is False

    silent_turn = _turn(block, "t-no-terminal")
    assert silent_turn["failure_ts"] == "2026-12-15 10:01:05.000"
    assert silent_turn["remote_exit_s"] is None
    assert silent_turn["remote_exit_open"] is True

    assert block["remote_exit"]["unanswered"] == 2
    assert block["remote_exit"]["observed"] == 1
    assert block["remote_exit"]["open"] == 1
    assert block["remote_exit"]["duration_s"]["p50"] == pytest.approx(12.592)
    assert block["remote_exit"]["duration_s"]["max"] == pytest.approx(12.592)


def test_answered_turns_have_no_remote_exit_duration(report):
    block = report["local_turn_outcomes"]
    for row in block["turns"]:
        if row["outcome"] == "answered":
            assert row["remote_exit_s"] is None
            assert row["remote_exit_open"] is False


def test_audit_lease_release_is_not_a_dispatch_release(script):
    log = script.parse_window(
        script.read_log_lines([FIXTURE]), WINDOW_START, WINDOW_END
    )

    assert all(
        not release.session.startswith("audit-") for release in log.lease_releases
    )
    assert {release.reason for release in log.lease_releases} == {
        "virtual_slot_turn_end",
        "prefill_eta_exceeded",
        "prefill_deadline",
        "measured_cache_deficit",
    }


def test_remote_stream_finished_does_not_enter_the_local_denominator(report):
    block = report["local_turn_outcomes"]

    assert block["local_turns"]["total"] == 6
    assert "r-1" not in {row["turn"] for row in block["turns"]}


def test_existing_grammars_remain_parsed_unchanged(script):
    """AC3: lease_released / local_eviction* / Stream finished stay readable."""
    lines = [
        "2026-12-15 10:10:00,000 - INFO - Stream finished: reason=tool_calls "
        "tokens=100/20/120 session=s1 provider=local model=Qwen turn=t1",
        "2026-12-15 10:10:00,010 - INFO - lease_released session=s1 "
        "reason=prefill_eta_exceeded endpoint=http://localhost:8080 "
        "elapsed_s=12.4 stalled_for_s=12.4 progress_observed=no",
        "2026-12-15 10:10:00,011 - ERROR - local_eviction_after_acceptance "
        "session=s1 reason=prefill_eta_exceeded estimated_tokens=100 new_tokens=5 "
        "eta_prefill_s=4.0 elapsed_s=12.4 slot_id=1 llama_task_id=7 "
        "endpoint=http://localhost:8080 turn=t1",
    ]
    log = script.parse_window(lines, WINDOW_START, WINDOW_END)

    assert log.local_completions == [
        (datetime(2026, 12, 15, 10, 10, 0), "s1")
    ]
    release = log.lease_releases[0]
    assert release.reason == "prefill_eta_exceeded"
    assert release.elapsed_s == pytest.approx(12.4)
    assert release.stalled_for_s == pytest.approx(12.4)
    assert release.progress_observed is False
    eviction = log.evictions[0]
    assert eviction.reason == "prefill_eta_exceeded"
    assert eviction.turn == "t1"


def test_cli_markdown_emits_the_local_turn_outcome_section(
    script, tmp_path, capsys
):
    log_dir = tmp_path
    (log_dir / "proxy.log").write_text(FIXTURE.read_text(encoding="utf-8"))

    assert (
        script.main(
            [
                "--log-dir",
                str(log_dir),
                "--start",
                "2026-12-15 10:00:00",
                "--end",
                "2026-12-15 11:00:00",
                "--markdown",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "### Local turn outcomes" in printed
    assert "Unanswered: 1 (25.0%)" in printed
    assert "prefill_eta_exceeded" in printed
    assert "12.592" in printed


def test_cli_json_contains_the_block(script, tmp_path, capsys):
    log_dir = tmp_path
    (log_dir / "proxy.log").write_text(FIXTURE.read_text(encoding="utf-8"))

    assert (
        script.main(
            [
                "--log-dir",
                str(log_dir),
                "--start",
                "2026-12-15 10:00:00",
                "--end",
                "2026-12-15 11:00:00",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["local_turn_outcomes"]["unanswered"]["total"] == 1
    assert payload["local_turn_outcomes"]["remote_exit"]["observed"] == 1
