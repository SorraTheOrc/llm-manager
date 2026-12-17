#!/usr/bin/env python3
"""Tests for ``scripts/local_retention_measurement.py`` (LP-0MXNUGCYI004WDHM).

The script is the deterministic derivation behind the before/after local
retention and session-interleaving measurement (epic LP-0MXNUFNZM003YTA9, step
5). It is a pure log analyser: these tests drive it against synthetic
proxy-log fixtures, so no production log and no running proxy is required.

Contracts asserted here:

* window bounds are half-open ``[start, end)`` and rows outside are ignored;
* completed turns (``Stream finished`` minus ``reason=error``) split local vs
  remote, local share and per-hour rates;
* per-session local↔remote transitions are ordered by time within a session;
* ``Fallback triggered … from=local-qwen`` by reason (other ``from=`` ignored);
* ``local_admission_guard`` admits/rejects, the cold-priced
  ``prefill_budget_exceeded`` subset (``capacity_basis=cold``) and cold share;
* queue-wait percentiles (linear interpolation) and the 100 ms/1 s/10 s tails;
* the dispatch ``cache_state`` mix;
* post-acceptance evictions by reason and the line counters;
* restore outcomes/hit rate through ``explain_virtual_slot_restores.collect``
  (including the synthetic-prefix filter added for this measurement);
* synthetic/test (``audit-*``) sessions are excluded from the measurement, the
  all-session ``unfiltered`` block keeps the delta, and ``--include-synthetic``
  flips the scope;
* coverage (``scripts/lib/proxy_logs``) and proxy restart markers in-window;
* gz + plain rotation files are both read;
* the before→after ``comparison`` block (rates/shares, deltas) and CLI output.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(REPO_ROOT, "scripts", "local_retention_measurement.py")


def _load_module():
    spec = importlib.util.spec_from_file_location("local_retention_measurement", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lrm = _load_module()


def _ts(base: str, seconds: int) -> str:
    moment = datetime.strptime(base, "%Y-%m-%d %H:%M:%S") + timedelta(seconds=seconds)
    return moment.strftime("%Y-%m-%d %H:%M:%S,000")


def _line(ts: str, body: str, level: str = "INFO") -> str:
    return f"{ts} - {level} - {body}\n"


# ---------------------------------------------------------------------------
# Synthetic log helpers
# ---------------------------------------------------------------------------

BEFORE = "2026-01-01 00:00:00"
AFTER = "2026-01-02 00:00:00"


def _finished(ts, session, side="local", *, error=False, turn="t1"):
    reason = "error" if error else "tool_calls"
    provider = "local" if side == "local" else "OpenCode Go"
    model = "Qwen" if side == "local" else "deepseek-v4.1-flash"
    return _line(
        ts,
        f"Stream finished: reason={reason} tokens=100/10/110 session={session} "
        f"provider={provider} model={model} turn={turn}",
    )


def _fallback(ts, session, reason, *, source="local-qwen"):
    return _line(
        ts,
        f"Fallback triggered for model=v1/chat/completions, from={source}, "
        f"to=opencode-go, reason={reason} session={session} attempt=1 turn=t1",
    )


def _guard(ts, session, *, decision="reject", reason="prefill_budget_exceeded",
           basis="cold"):
    return _line(
        ts,
        f"local_admission_guard decision={decision} reason={reason} enforced=true "
        f"new_tokens=30000 budget_tokens=25000 capacity_basis={basis} "
        f"session={session} provider=local-qwen",
    )


def _dispatch(ts, session, cache_state, queue_wait_ms, *, turn="t1"):
    return _line(
        ts,
        f"dispatch_first_byte_ms=100.0 dispatch_to_first_byte_ms=99.0 "
        f"cache_state={cache_state} cached_ratio=0.9 queue_wait_ms={queue_wait_ms} "
        f"session={session} model=Qwen priority=medium estimated_tokens=1000 turn={turn}",
    )


def _eviction(ts, session, reason):
    return _line(
        ts,
        f"local_eviction_after_acceptance session={session} reason={reason} "
        f"estimated_tokens=1000",
        level="ERROR",
    )


def _before_lines() -> list[str]:
    """3 h window: turns, one interleaving session, fallbacks, rejects, etc."""
    base = BEFORE
    return [
        # proxy restart marker in-window (baseline is not restart-free)
        _line(_ts(base, 3600), "Logging initialised at /var/log/llama-proxy/proxy.log pid=111"),
        # session s1: local → remote → local (2 transitions); error terminal ignored
        _finished(_ts(base, 600), "s1", "local", turn="t1"),
        _finished(_ts(base, 1200), "s1", "remote", turn="t2"),
        _finished(_ts(base, 1500), "s1", "local", turn="t3"),
        _finished(_ts(base, 1600), "s1", "local", error=True, turn="t3b"),
        # session s2: remote → remote (no transition)
        _finished(_ts(base, 900), "s2", "remote", turn="t4"),
        _finished(_ts(base, 2400), "s2", "remote", turn="t5"),
        # fallbacks: 3 from local-qwen, 1 other source ignored
        _fallback(_ts(base, 1000), "s1", "local_concurrency_limit"),
        _fallback(_ts(base, 1100), "s1", "local_concurrency_limit"),
        _fallback(_ts(base, 1300), "s1", "resident_prefix_insufficient"),
        _fallback(_ts(base, 1400), "s1", "HTTP", source="opencode-go"),
        # guard decisions: 1 admit; rejects 2 cold-pb, 1 warm-pb, 1 eta
        _guard(_ts(base, 1700), "s1", decision="admit", reason="within_budget", basis="warm"),
        _guard(_ts(base, 1800), "s1", reason="prefill_budget_exceeded", basis="cold"),
        _guard(_ts(base, 1900), "s1", reason="prefill_budget_exceeded", basis="cold"),
        _guard(_ts(base, 2000), "s1", reason="prefill_budget_exceeded", basis="warm"),
        _guard(_ts(base, 2100), "s1", reason="eta_exceeds_budget_direct", basis="warm"),
        # dispatches: queue waits 1, 2, 200, 1500 ms
        _dispatch(_ts(base, 2200), "s1", "warm", 1.0, turn="d1"),
        _dispatch(_ts(base, 2300), "s1", "restored", 2.0, turn="d2"),
        _dispatch(_ts(base, 2500), "s1", "cold", 200.0, turn="d3"),
        _dispatch(_ts(base, 2600), "s2", "restored", 1500.0, turn="d4"),
        # evictions and counters
        _eviction(_ts(base, 2700), "s1", "prefill_eta_exceeded"),
        _eviction(_ts(base, 2800), "s1", "measured_cache_deficit"),
        _eviction(_ts(base, 2900), "s2", "measured_cache_deficit"),
        _line(_ts(base, 3000), "local_dispatch_denied session=s1 active=1"),
        _line(_ts(base, 3100), "local_dispatch_denied session=s2 active=1"),
        _line(_ts(base, 3200), "local_dispatch_yield session=s1 reason=other_sessions_queued"),
        _line(_ts(base, 3300), "routing_skip_local session=s1 reason=abandoned_slot_drain cooldown_remaining=6s"),
        _line(_ts(base, 3400), "measured_cache_abort session=s1 model=Qwen detail=within_eta_budget", level="WARNING"),
        # restore outcomes: 2 success, 1 skipped
        _line(_ts(base, 3500), "slot_restore success session=s1 slot=0"),
        _line(_ts(base, 3601), "slot_restore success session=s1 slot=1"),
        _line(_ts(base, 3700), "slot_restore_skipped session=s2 reason=no_prediction"),
        _line(_ts(base, 3800), "lease_released session=s1 reason=virtual_slot_turn_end"),
        _line(_ts(base, 3900), "lease_released session=s1 reason=virtual_slot_turn_end"),
        # synthetic audit fixture traffic (must be excluded from measured scope)
        _finished(_ts(base, 4000), "audit-TEST-abc", "local", turn="a1"),
        _fallback(_ts(base, 4100), "audit-TEST-abc", "local_concurrency_limit"),
        _dispatch(_ts(base, 4200), "audit-TEST-abc", "warm", 999.0, turn="a2"),
        _guard(_ts(base, 4300), "audit-TEST-abc", reason="prefill_budget_exceeded", basis="cold"),
        _eviction(_ts(base, 4400), "audit-TEST-abc", "prefill_eta_exceeded"),
        _line(_ts(base, 4500), "slot_restore success session=audit-TEST-abc slot=0"),
        # out of window: before start and at/after end (end is half-open)
        _finished("2025-12-31 23:59:59,000", "s1", "local"),
        _finished("2026-01-01 03:00:00,000", "s1", "local"),
    ]


def _after_lines() -> list[str]:
    """24 h restart-free window: different mix for the comparison block."""
    base = AFTER
    return [
        _finished(_ts(base, 600), "s1", "local"),
        _finished(_ts(base, 1200), "s1", "remote"),
        _finished(_ts(base, 1800), "s1", "remote"),
        _finished(_ts(base, 2400), "s2", "remote"),
        _fallback(_ts(base, 3000), "s1", "resident_prefix_insufficient"),
        _dispatch(_ts(base, 3600), "s1", "restored", 950.0),
        _line(_ts(base, 3700), "slot_restore success session=s1 slot=0"),
        _line(_ts(base, 3800), "lease_released session=s1 reason=virtual_slot_turn_end"),
    ]


def _write(directory, lines, *, name, compress=False):
    path = directory / (name + ".gz" if compress else name)
    payload = "".join(lines)
    if compress:
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(payload)
    else:
        path.write_text(payload, encoding="utf-8")
    return path


@pytest.fixture()
def logs(tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    # the before window is plain, the after window is gzipped (rotation schemes)
    _write(log_dir, _before_lines(), name="proxy.log.2026-01-01_00")
    _write(log_dir, _after_lines(), name="proxy.log-2026-01-03_00", compress=True)
    return log_dir


@pytest.fixture()
def before(logs):
    return lrm.collect_window(
        logs,
        datetime(2026, 1, 1, 0, 0, 0),
        datetime(2026, 1, 1, 3, 0, 0),
    )


@pytest.fixture()
def after(logs):
    return lrm.collect_window(
        logs,
        datetime(2026, 1, 2, 0, 0, 0),
        datetime(2026, 1, 3, 0, 0, 0),
    )


# ---------------------------------------------------------------------------
# Window, coverage, restarts
# ---------------------------------------------------------------------------


def test_window_is_half_open_and_reports_hours(before):
    assert before["window"] == {
        "start": "2026-01-01 00:00:00",
        "end": "2026-01-01 03:00:00",
        "hours": 3.0,
    }
    # the line at exactly the end timestamp is excluded, the one before kept
    # (5 completed turns in-window; +1 for the out-of-window 23:59:59 local turn
    # would make 6)
    assert before["turns"]["local"] == 2
    assert before["turns"]["remote"] == 3


def test_coverage_is_complete_and_counts_lines(before):
    cov = before["coverage"]
    assert cov["complete"] is True
    assert cov["gaps"] == []
    assert [segment["file"] for segment in cov["segments"]] == [
        "proxy.log.2026-01-01_00"
    ]
    assert cov["lines_covered"] > 0


def test_restart_marker_detected_in_baseline_and_absent_in_clean_window(before, after):
    assert before["restarts"]["proxy_restart_free"] is False
    assert before["restarts"]["proxy_restart_markers"] == [
        {
            "at": "2026-01-01 01:00:00",
            "pid": 111,
            "file": "proxy.log.2026-01-01_00",
        }
    ]
    assert after["restarts"]["proxy_restart_free"] is True
    assert after["restarts"]["proxy_restart_markers"] == []


# ---------------------------------------------------------------------------
# Turns, share, sessions, transitions
# ---------------------------------------------------------------------------


def test_turns_split_local_remote_and_exclude_error_terminals(before):
    turns = before["turns"]
    assert turns["local"] == 2
    assert turns["remote"] == 3
    assert turns["total"] == 5
    assert turns["local_share"] == pytest.approx(0.4)
    assert turns["local_per_hour"] == pytest.approx(0.667)
    assert turns["remote_per_hour"] == pytest.approx(1.0)
    assert turns["error_streams"] == 1


def test_session_transitions_count_switches_in_time_order(before):
    sessions = before["sessions"]
    assert sessions["active_sessions"] == 2
    assert sessions["sessions_with_transitions"] == 1
    assert sessions["transitions_total"] == 2
    assert sessions["local_to_remote"] == 1
    assert sessions["remote_to_local"] == 1
    assert sessions["transitions_per_active_session"] == pytest.approx(1.0)
    assert sessions["transitions_per_100_turns"] == pytest.approx(40.0)
    assert sessions["completed_turns_in_sessions"] == 5


# ---------------------------------------------------------------------------
# Fallbacks, admission guard
# ---------------------------------------------------------------------------


def test_fallbacks_counted_from_local_qwen_only_and_by_reason(before):
    fallbacks = before["fallbacks"]
    assert fallbacks["total"] == 3
    assert fallbacks["per_hour"] == pytest.approx(1.0)
    assert fallbacks["by_reason"] == {
        "local_concurrency_limit": {"count": 2, "per_hour": pytest.approx(0.667)},
        "resident_prefix_insufficient": {"count": 1, "per_hour": pytest.approx(0.333)},
    }


def test_admission_admits_rejects_and_cold_priced_subset(before):
    admission = before["admission"]
    assert admission["admits"] == 1
    assert admission["rejects"] == 4
    assert admission["reject_reasons"] == {
        "prefill_budget_exceeded": 3,
        "eta_exceeds_budget_direct": 1,
    }
    assert admission["cold_priced_prefill_budget_rejects"] == 2
    assert admission["cold_priced_prefill_budget_per_hour"] == pytest.approx(0.667)
    assert admission["cold_share_of_rejects"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Queue waits, dispatch cache state, evictions, counters
# ---------------------------------------------------------------------------


def test_queue_wait_distribution_and_tail_counts(before):
    queue = before["queue_wait_ms"]
    assert queue["n"] == 4
    # sorted [1, 2, 200, 1500] — linear interpolation
    assert queue["p50"] == pytest.approx(101.0)
    assert queue["p90"] == pytest.approx(1110.0)
    assert queue["p99"] == pytest.approx(1461.0)
    assert queue["max"] == pytest.approx(1500.0)
    assert queue["over_100ms"] == 2
    assert queue["over_1s"] == 1
    assert queue["over_10s"] == 0


def test_dispatch_cache_state_mix_and_shares(before):
    dispatch = before["dispatch"]
    assert dispatch["total"] == 4
    assert dispatch["cache_state"] == {
        "warm": 1,
        "restored": 2,
        "cold": 1,
        "unknown": 0,
    }
    assert dispatch["cache_state_share"]["restored"] == pytest.approx(0.5)


def test_evictions_by_reason_and_counters(before):
    assert before["evictions"]["after_acceptance_total"] == 3
    assert before["evictions"]["after_acceptance_per_hour"] == pytest.approx(1.0)
    assert before["evictions"]["after_acceptance_by_reason"] == {
        "prefill_eta_exceeded": 1,
        "measured_cache_deficit": 2,
    }
    assert before["evictions"]["measured_cache_abort"] == 1
    assert before["counters"] == {
        "local_dispatch_denied": 2,
        "local_dispatch_yield_lines": 1,
        "abandoned_slot_drain": 1,
        "measured_cache_abort": 1,
    }


# ---------------------------------------------------------------------------
# Restores (explain_virtual_slot_restores integration + synthetic filter)
# ---------------------------------------------------------------------------


def test_restores_outcomes_and_synthetic_filter(before):
    restores = before["restores"]
    assert restores["outcomes"] == {"success": 2, "skipped": 1}
    assert restores["attempts"] == 3
    assert restores["hit_rate"] == pytest.approx(2 / 3)
    assert restores["skipped_reasons"] == {"no_prediction": 1}
    assert restores["virtual_slot_turn_ends"] == 2
    # the audit-TEST slot_restore line is excluded from the measured scope
    assert restores["sessions"] == 2


def test_restore_filter_is_opt_in_on_the_explainer(before, logs):
    unfiltered = lrm.collect_window(
        logs,
        datetime(2026, 1, 1, 0, 0, 0),
        datetime(2026, 1, 1, 3, 0, 0),
        exclude_synthetic=False,
    )
    assert unfiltered["restores"]["outcomes"]["success"] == 3
    assert unfiltered["restores"]["attempts"] == 4


# ---------------------------------------------------------------------------
# Synthetic exclusion and the unfiltered delta
# ---------------------------------------------------------------------------


def test_synthetic_sessions_excluded_from_measured_scope(before):
    synthetic = before["synthetic"]
    assert synthetic["excluded"] is True
    assert synthetic["prefixes"] == ["audit-"]
    assert synthetic["sessions"] == 1
    assert synthetic["metric_lines_by_kind"] == {
        "stream_finished": 1,
        "fallback": 1,
        "admission_reject": 1,
        "dispatch": 1,
        "eviction_after_acceptance": 1,
    }
    unfiltered = before["unfiltered"]
    assert unfiltered["turns_local"] == 3
    assert unfiltered["fallbacks"] == 4
    assert unfiltered["admission_rejects"] == 5
    assert unfiltered["cold_priced_prefill_budget_rejects"] == 3
    assert unfiltered["dispatches"] == 5
    assert unfiltered["evictions_after_acceptance"] == 4


def test_include_synthetic_scope_equals_unfiltered_totals(logs):
    result = lrm.collect_window(
        logs,
        datetime(2026, 1, 1, 0, 0, 0),
        datetime(2026, 1, 1, 3, 0, 0),
        exclude_synthetic=False,
    )
    assert result["turns"]["local"] == result["unfiltered"]["turns_local"] == 3
    assert result["fallbacks"]["total"] == result["unfiltered"]["fallbacks"] == 4
    assert result["dispatch"]["total"] == result["unfiltered"]["dispatches"] == 5
    assert result["evictions"]["after_acceptance_total"] == (
        result["unfiltered"]["evictions_after_acceptance"]
    ) == 4


# ---------------------------------------------------------------------------
# Comparison block and render/CLI
# ---------------------------------------------------------------------------


def test_comparison_uses_rates_and_shares(before, after):
    comparison = lrm.compare(before, after)
    assert comparison["local_turn_share"] == {
        "before": pytest.approx(0.4),
        "after": pytest.approx(0.25),
        "delta_pp": pytest.approx(-15.0),
    }
    assert comparison["fallback_per_hour"]["before"] == pytest.approx(1.0)
    assert comparison["fallback_per_hour"]["after"] == pytest.approx(0.042)
    assert comparison["fallback_per_hour"]["change_pct"] == pytest.approx(-95.8, abs=0.1)
    assert comparison["fallback_by_reason"]["resident_prefix_insufficient"][
        "change_pct"
    ] == pytest.approx(-87.4, abs=0.1)
    assert comparison["transitions_per_100_turns"]["before"] == pytest.approx(40.0)
    # after: 4 turns, 1 transition (local→remote, then remote) = 25 / 100
    assert comparison["transitions_per_100_turns"]["after"] == pytest.approx(25.0)
    assert comparison["transitions_per_100_turns"]["delta"] == pytest.approx(-15.0)
    assert comparison["restore_hit_rate"]["before"] == pytest.approx(2 / 3)
    assert comparison["restore_hit_rate"]["after"] == pytest.approx(1.0)


def test_cli_writes_json_dataset_and_supports_include_synthetic(tmp_path, logs):
    out = tmp_path / "dataset.json"
    run = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--log-dir",
            str(logs),
            "--before-start",
            "2026-01-05 00:00:00",
            "--before-end",
            "2026-01-05 03:00:00",
            "--after-start",
            "2026-01-02 00:00:00",
            "--after-end",
            "2026-01-03 00:00:00",
            "--out",
            str(out),
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(run.stdout)
    assert payload == json.loads(out.read_text())
    assert payload["meta"]["work_item"] == "LP-0MXNUGCYI004WDHM"
    assert payload["meta"]["synthetic_excluded"] is True
    assert payload["windows"]["after"]["window"]["hours"] == 24.0
    assert "comparison" in payload

    run_all = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--log-dir",
            str(logs),
            "--before-start",
            "2026-01-01 00:00:00",
            "--before-end",
            "2026-01-01 03:00:00",
            "--after-start",
            "2026-01-02 00:00:00",
            "--after-end",
            "2026-01-03 00:00:00",
            "--include-synthetic",
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert run_all.returncode == 0, run_all.stderr
    payload_all = json.loads(run_all.stdout)
    assert payload_all["meta"]["synthetic_excluded"] is False
    assert payload_all["windows"]["before"]["turns"]["local"] == 3


def test_cli_renders_table_without_json(logs):
    run = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--log-dir",
            str(logs),
            "--before-start",
            "2026-01-01 00:00:00",
            "--before-end",
            "2026-01-01 03:00:00",
            "--after-start",
            "2026-01-02 00:00:00",
            "--after-end",
            "2026-01-03 00:00:00",
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert "| Metric | Baseline | Post-change |" in run.stdout
    assert "Local turn share" in run.stdout


def test_analyzer_summary_is_merged_when_supplied(tmp_path, logs):
    analyzer = tmp_path / "analyzer.json"
    analyzer.write_text(
        json.dumps(
            {
                "window_start": "2026-01-01 00:00:00",
                "window_end": "2026-01-01 03:00:00",
                "local_requests": 10,
                "remote_requests": 20,
                "prefill_budget_refusals": 4,
                "residency_decisions": 12,
                "residency_measured_decisions": 9,
                "residency_resident_admits": 6,
                "local_busy": {"busy_pct": 50.0, "hourly_busy": [{"hour": "x"}]},
                "wasted_compute": {
                    "proxy_restarts_in_window": 0,
                    "backend_restarts_in_window": 0,
                    "restart_free": True,
                    "unused": 1,
                },
            }
        )
    )
    result = lrm.collect_window(
        logs,
        datetime(2026, 1, 1, 0, 0, 0),
        datetime(2026, 1, 1, 3, 0, 0),
        analyzer_json=analyzer,
    )
    merged = result["analyzer_all_sessions"]
    assert merged["session_scope"] == "all_sessions"
    assert merged["local_requests"] == 10
    assert merged["residency_resident_admits"] == 6
    assert merged["local_busy"] == {"busy_pct": 50.0}
    assert merged["restarts"] == {
        "proxy_restarts_in_window": 0,
        "backend_restarts_in_window": 0,
        "restart_free": True,
    }
    assert "unused" not in merged["restarts"]


def test_percentile_edge_cases():
    assert lrm.percentile([], 50) is None
    assert lrm.percentile([7.0], 99) == 7.0
    assert lrm.percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)
    assert lrm.percentile([1.0, 2.0, 3.0, 4.0], 0) == pytest.approx(1.0)
    assert lrm.percentile([1.0, 2.0, 3.0, 4.0], 100) == pytest.approx(4.0)
