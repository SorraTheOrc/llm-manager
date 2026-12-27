#!/usr/bin/env python3
"""Hermetic tests for the never-local session analysis (LP-0MXRHC7HQ005FJGH).

Pins the parsing and derivation contract behind
``docs/dev/never-local-return-path-tradeoffs-2026-12-18.md`` so the AC1/AC2
figures stay traceable to code. Pure synthetic log lines; no real logs needed.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_never_local_sessions import (
    build_report,
    parse_window,
)

WIN_START = datetime(2026, 12, 16, 0, 32, 0)
WIN_END = datetime(2026, 12, 17, 0, 32, 0)


def _decision(ts, session, tokens):
    return (
        f"{ts},000 - INFO - routing_resident_prefix provider=local model=Qwen "
        f"decision=resident_prefix_insufficient n_past_actual=0 "
        f"estimated_tokens={tokens} residency_source=measured "
        f"session={session} threshold_applied=warm threshold_value=300000\n"
    )


def _skip(ts, session, tokens, preference="remote-ok"):
    return (
        f"{ts},000 - INFO - routing_skip_local provider=local-qwen model=Qwen "
        f"estimated_tokens={tokens} cold_threshold=38000 new_tokens={tokens} "
        f"preference={preference} reason=resident_prefix_insufficient "
        f"→ skipping local, routing to next remote provider session={session} "
        f"chain_hold_cycle=0 turn=t\n"
    )


def _stream(ts, session, provider="OpenCode Go", reason="tool_calls"):
    return (
        f"{ts},000 - INFO - Stream finished: reason={reason} tokens=100/10/110 "
        f"session={session} provider={provider} model=x entry=y turn=t\n"
    )


def _idle_refused(ts, session, tokens, reason="prefill_budget_exceeded"):
    return (
        f"{ts},000 - INFO - routing_idle_admit_refused provider=local-qwen "
        f"model=Qwen reason={reason} idle_seconds=84.3 threshold_seconds=60.0 "
        f"estimated_tokens={tokens} new_tokens={tokens} cached_ratio=0.00 "
        f"cache_state=cold session={session}\n"
    )


def _idle_admit(ts, session, tokens):
    return (
        f"{ts},000 - INFO - routing_idle_admit provider=local-qwen model=Qwen "
        f"reason=economic_bypass_idle idle_seconds=92.5 threshold_seconds=60.0 "
        f"estimated_tokens={tokens} new_tokens={tokens} cached_ratio=0.00 "
        f"cache_state=cold session={session}\n"
    )


def _write_log(tmp_path: Path, name: str, lines: list[str]):
    path = tmp_path / name
    if name.endswith(".gz"):
        with gzip.open(path, "wt") as fh:
            fh.writelines(lines)
    else:
        path.write_text("".join(lines))
    return path


def test_never_local_classification_and_eligibility(tmp_path):
    lines = [
        # Never-local session: two >38k decisions, one idle refusal, one skip.
        _decision("2026-12-16 01:00:00", "never-a", 39000),
        _decision("2026-12-16 01:01:00", "never-a", 60000),
        _skip("2026-12-16 01:01:00", "never-a", 60000),
        _idle_refused("2026-12-16 01:02:00", "never-a", 60000, "prefill_budget_exceeded"),
        _stream("2026-12-16 01:00:10", "never-a"),
        # Session with a completed local turn: NOT never-local.
        _decision("2026-12-16 02:00:00", "local-b", 50000),
        _stream("2026-12-16 02:00:05", "local-b", provider="local"),
        # Session whose only local terminal is an error: local turn excluded,
        # so it stays never-local.
        _decision("2026-12-16 03:00:00", "errored-c", 40500),
        _stream("2026-12-16 03:00:05", "errored-c", provider="local", reason="error"),
        # Audit/synthetic session: excluded from the measured population.
        _decision("2026-12-16 04:00:00", "audit-TEST", 90000),
        # Outside the half-open window: before start and at/after end.
        _decision("2026-12-16 00:31:59", "early", 50000),
        _decision("2026-12-17 00:32:00", "late", 50000),
    ]
    _write_log(tmp_path, "seg1.log", lines)
    sessions, n_lines = parse_window(
        str(tmp_path), ["seg1.log"], WIN_START, WIN_END
    )
    report = build_report(sessions, n_lines)

    assert "early" not in sessions and "late" not in sessions
    assert "audit-TEST" not in sessions
    assert report["never_local_sessions"] == 2
    assert report["never_local_decisions"] == 3
    assert report["never_local_eligible_le38_total"] == 0
    assert report["never_local_sessions_with_any_le38"] == 0

    rows = {r["session"]: r for r in report["never_local_rows"]}
    assert set(rows) == {"never-a", "errored-c"}
    assert rows["never-a"]["first_prompt_tokens"] == 39000
    assert rows["never-a"]["idle_refused"] == 1
    assert rows["never-a"]["remote_turns"] == 1
    assert rows["errored-c"]["first_prompt_tokens"] == 40500
    assert rows["errored-c"]["remote_turns"] == 0
    # No first turn is <= 38k, so the first-turn bootstrap adds zero prefill.
    assert report["candidate_a_first_turn_prefill_seconds_total"] == 0.0
    # 39,000 @ 253.8 tok/s + 40,500 @ 156.2 tok/s.
    expected = 39000 / 253.8 + 40500 / 156.2
    assert abs(
        report["candidate_b_one_turn_per_session_prefill_seconds"] - expected
    ) < 0.2
    assert report["never_local_idle_refused_by_reason"] == {
        "prefill_budget_exceeded": 1
    }


def test_eligible_sub_38k_turn_and_preference_breakdown(tmp_path):
    lines = [
        _decision("2026-12-16 05:00:00", "small-d", 30000),
        _skip("2026-12-16 05:00:00", "small-d", 30000, preference="local-preferred"),
        _skip("2026-12-16 05:01:00", "small-d", 30000, preference="remote-ok"),
        _decision("2026-12-16 05:02:00", "small-d", 38000),
    ]
    _write_log(tmp_path, "seg1.log", lines)
    sessions, n_lines = parse_window(
        str(tmp_path), ["seg1.log"], WIN_START, WIN_END
    )
    report = build_report(sessions, n_lines)

    assert report["never_local_eligible_le38_total"] == 2
    assert report["never_local_eligible_le25_total"] == 0
    assert report["never_local_sessions_with_any_le38"] == 1
    assert report["candidate_a_first_turn_prefill_seconds_total"] == round(
        30000 / 253.8, 1
    )
    assert report["never_local_skip_rpi_by_preference"] == {
        "local-preferred": 1,
        "remote-ok": 1,
    }


def test_idle_admit_is_distinct_from_refusal(tmp_path):
    lines = [
        _decision("2026-12-16 06:00:00", "sess-e", 90000),
        _idle_admit("2026-12-16 06:00:01", "sess-e", 90000),
    ]
    _write_log(tmp_path, "seg1.log", lines)
    sessions, n_lines = parse_window(
        str(tmp_path), ["seg1.log"], WIN_START, WIN_END
    )
    report = build_report(sessions, n_lines)

    row = report["never_local_rows"][0]
    assert row["idle_admits"] == 1
    assert row["idle_refused"] == 0
    assert report["never_local_idle_admits_total"] == 1
    assert report["never_local_idle_refused_total"] == 0


def test_cli_json_runs_over_gzip_and_plain_segments(tmp_path):
    _write_log(
        tmp_path,
        "seg-0.log.gz",
        [_decision("2026-12-16 07:00:00", "cli-sess", 40000)],
    )
    _write_log(
        tmp_path,
        "seg-1.log",
        [_stream("2026-12-16 07:00:10", "cli-sess")],
    )
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "analyze_never_local_sessions.py"
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--log-dir",
            str(tmp_path),
            "--segment",
            "seg-0.log.gz",
            "--segment",
            "seg-1.log",
            "--start",
            "2026-12-16 00:32:00",
            "--end",
            "2026-12-17 00:32:00",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["never_local_sessions"] == 1
    assert report["never_local_decisions"] == 1
    assert report["never_local_rows"][0]["session"] == "cli-sess"
    assert report["never_local_eligible_le38_total"] == 0
