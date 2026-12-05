"""Contract tests for the AC6 gate (ii) refusal-window measurement.

LP-0MVN44XB0009M33K AC6 gate (ii) is "no ``local_lease_active`` refusal window
longer than the 180 s watchdog bound". The re-arm #6 verdict measured that gate
with throwaway ``/tmp`` scripts and a 60 s episode-gap convention, which the
audit rejected as not reproducible. The script under test
(``proxy/scripts/analyse_local_lease_refusal_windows.py``) pins the definition
with tests instead:

* a **refusal** is a request the proxy did not serve locally *because a lease
  was active* — the routing outcome (``local_preference_resolved``), the hard
  refusal (``local_only_refused``) and a gate denial naming a *different* owner
  all describe it, and lines for the same session in the same second are one
  refusal;
* a **refusal window (episode)** is a session's continuous run of refusals:
  gaps no larger than the gate's own watchdog bound, broken by any local
  acceptance — there is no tuned 60 s constant;
* **productive vs stalled** mirrors the project's producer decision
  (LP-0MVLHMCN6003GAMD AC1): a window is productive when the local route it was
  denied was doing real work (a peer decoding, the owner measurably prefilling,
  or the owner already streaming), because long decodes and cold prefills are
  capacity, not watchdog failures; a window is stalled when nothing progressed
  for past the bound — exactly what the 180 s prefill deadline terminates;
* the **orphaned-marker wedge** (``records_total=0`` with
  ``prefill_in_flight>0``) is detected and attached for attribution only: a
  wedge-covered window still counts against the gate, because exempting it would
  re-introduce exactly the qualifier the audit rejected.

The fixture is a hand-built slice covering every branch; the real window's
figures live on the work item and in
``docs/dev/slot-thrashing-investigation/findings.md``.
"""

from __future__ import annotations

import gzip
import importlib
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


def _module():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    return importlib.import_module("analyse_local_lease_refusal_windows")


def _ts(stamp: str) -> str:
    return f"2026-11-28 {stamp},000"


def _resolved(ts: str, session: str, *, preference: str = "remote-ok") -> str:
    outcome = "remote" if preference == "remote-ok" else "deferred"
    return (
        f"{_ts(ts)} - INFO - local_preference_resolved preference={preference} "
        f"outcome={outcome} reason=local_lease_active session={session} model=unknown"
    )


def _hard_refusal(ts: str, session: str) -> str:
    return (
        f"{_ts(ts)} - INFO - local_only_refused reason=local_lease_active "
        f"preference=local-preferred verdict=deferrable session={session} "
        f"provider=opencode-go new_tokens=100 budget_tokens=25000 route=refused"
    )


def _denial(ts: str, session: str, owner: str, *, generating: int = 0,
            records_total: int = 1, prefill_in_flight: int = 1) -> str:
    return (
        f"{_ts(ts)} - INFO - local_dispatch_denied session={session} "
        f"owner={owner} active=1 cold_start=False turn=t1 records_total={records_total} "
        f"records_active={records_total} records_unexpired={records_total} records_stale=0 "
        f"active_counter=1 max_local=2 generating={generating} prefill_in_flight={prefill_in_flight} "
        f"prefill_cap=1 llama_available_slots=2 llama_total_slots=2"
    )


def _progress(ts: str, session: str, progress: int) -> str:
    return (
        f"{_ts(ts)} - INFO - lease_extended_on_measured_progress session={session} "
        f"progress={progress} buffer=30s"
    )


def _first_byte(ts: str, session: str) -> str:
    return (
        f"{_ts(ts)} - INFO - Stream started: provider=local model=Qwen3 session={session} "
        f"request=[{{'type': 'text'}}] turn=abc123"
    )


def _accepted(ts: str, session: str) -> str:
    return (
        f"{_ts(ts)} - INFO - local_dispatch_outcome session={session} "
        f"prompt_fp=deadbeef outcome=local_accepted endpoint=http://localhost:8080 turn=t1"
    )


def _write(tmp_path: Path, lines: list[str], name: str = "proxy.log") -> Path:
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run(paths, *, start="2026-11-28 00:00:00", end="2026-11-28 02:00:00", bound=180.0):
    mod = _module()
    return mod.analyse(
        [str(p) for p in paths],
        start=mod.parse_timestamp(start),
        end=mod.parse_timestamp(end),
        watchdog_bound_seconds=bound,
    )


def test_a_stalled_run_past_the_bound_fails_the_gate(tmp_path):
    log = _write(
        tmp_path,
        [
            _denial("00:10:00", "s1", "owner-a"),
            _denial("00:11:00", "s1", "owner-a"),
            _denial("00:13:30", "s1", "owner-a"),
        ],
    )

    result = _run([log])

    assert result["stalled_episodes"] == 1
    assert result["max_stalled_window_seconds"] == 210.0
    assert result["verdict_met"] is False
    assert [w["session"] for w in result["stalled_windows_over_bound"]] == ["s1"]


def test_a_stalled_run_inside_the_bound_meets_the_gate(tmp_path):
    log = _write(
        tmp_path,
        [
            _denial("00:10:00", "s1", "owner-a"),
            _denial("00:12:00", "s1", "owner-a"),
        ],
    )

    result = _run([log])

    assert result["max_stalled_window_seconds"] == 120.0
    assert result["verdict_met"] is True
    assert result["stalled_windows_over_bound"] == []


def test_a_gap_longer_than_the_bound_splits_the_window(tmp_path):
    """The bound is the gate's own number, not a tuned constant."""
    log = _write(
        tmp_path,
        [
            _denial("00:10:00", "s1", "owner-a"),
            _denial("00:13:01", "s1", "owner-a"),
            _denial("00:16:00", "s1", "owner-a"),
        ],
    )

    result = _run([log])

    assert [e["seconds"] for e in result["episodes"]] == [179.0, 0.0]
    assert result["verdict_met"] is True


def test_a_local_acceptance_breaks_the_window(tmp_path):
    log = _write(
        tmp_path,
        [
            _denial("00:10:00", "s1", "owner-a"),
            _accepted("00:10:30", "s1"),
            _denial("00:11:00", "s1", "owner-a"),
        ],
    )

    result = _run([log])

    assert [e["seconds"] for e in result["episodes"]] == [0.0, 0.0]
    assert result["verdict_met"] is True


def test_a_peer_decoding_makes_the_window_productive(tmp_path):
    """A long decode is capacity contention, not a watchdog breach."""
    log = _write(
        tmp_path,
        [
            _denial("00:10:00", "s1", "owner-a", generating=1),
            _denial("00:11:00", "s1", "owner-a", generating=1),
            _denial("00:13:30", "s1", "owner-a", generating=1),
        ],
    )

    result = _run([log])

    assert result["productive_episodes"] == 1
    assert result["stalled_episodes"] == 0
    assert result["max_episode_seconds"] == 210.0
    assert result["max_productive_episode_seconds"] == 210.0
    assert result["verdict_met"] is True


def test_measured_owner_prefill_progress_makes_the_window_productive(tmp_path):
    log = _write(
        tmp_path,
        [
            _denial("00:10:00", "s1", "owner-a"),
            _progress("00:11:00", "owner-a", 18816),
            _denial("00:12:00", "s1", "owner-a"),
            _denial("00:13:30", "s1", "owner-a"),
        ],
    )

    result = _run([log])

    assert result["stalled_episodes"] == 0
    assert result["verdict_met"] is True


def test_an_owner_already_streaming_makes_the_window_productive(tmp_path):
    log = _write(
        tmp_path,
        [
            _first_byte("00:10:10", "owner-a"),
            _denial("00:10:20", "s1", "owner-a"),
            _denial("00:12:00", "s1", "owner-a"),
            _denial("00:13:50", "s1", "owner-a"),
        ],
    )

    result = _run([log])

    assert result["stalled_episodes"] == 0
    assert result["verdict_met"] is True


def test_zero_progress_evidence_does_not_make_a_stall_productive(tmp_path):
    log = _write(
        tmp_path,
        [
            _denial("00:10:00", "s1", "owner-a"),
            _progress("00:11:00", "owner-a", 0),
            _denial("00:11:30", "s1", "owner-a"),
            _denial("00:13:30", "s1", "owner-a"),
        ],
    )

    result = _run([log])

    assert result["stalled_episodes"] == 1
    assert result["verdict_met"] is False


def test_one_refusal_is_counted_once_across_its_three_log_lines(tmp_path):
    log = _write(
        tmp_path,
        [
            _denial("00:10:30", "s1", "owner-a"),
            _hard_refusal("00:10:30", "s1"),
            _resolved("00:10:30", "s1", preference="local-preferred"),
            _hard_refusal("00:10:31", "s1"),
        ],
    )

    result = _run([log])

    assert result["refusals"] == 2
    assert result["refusal_sources"]["local_dispatch_denied"] == 1
    assert result["refusal_sources"]["local_only_refused"] == 1
    assert result["refusal_sources"]["local_preference_resolved"] == 0


def test_a_denial_naming_the_session_itself_is_not_a_refusal(tmp_path):
    log = _write(tmp_path, [_denial("00:10:30", "s1", "s1")])

    result = _run([log])

    assert result["refusals"] == 0
    assert result["verdict_met"] is True


def test_a_hard_refusal_without_attribution_is_counted_separately(tmp_path):
    log = _write(tmp_path, [_hard_refusal("00:10:00", "s1")])

    result = _run([log])

    assert result["unattributed_refusals"] == 1
    assert result["verdict_met"] is True


def test_wedge_covered_windows_are_flagged_but_still_count_against_the_gate(tmp_path):
    """The audit rejected exempting wedge windows; transparency only, no pass."""
    log = _write(
        tmp_path,
        [
            _denial("00:10:01", "x", "none", records_total=0, prefill_in_flight=1),
            _denial("00:10:01", "s1", "owner-a"),
            _denial("00:11:30", "s1", "owner-a"),
            _denial("00:13:30", "s1", "owner-a"),
        ],
    )

    result = _run([log])

    assert result["wedge_intervals"], "the orphaned-marker wedge must be detected"
    assert result["stalled_windows"][0]["wedge_attributed"] is True
    assert result["verdict_met"] is False


def test_lines_outside_the_window_are_ignored(tmp_path):
    log = _write(
        tmp_path,
        [
            _denial("00:10:00", "outside-before", "owner-a").replace("2026-11-28", "2026-11-27"),
            _denial("00:20:00", "inside", "owner-a"),
            _denial("03:00:00", "outside-after", "owner-a"),
        ],
    )

    result = _run([log])

    assert {e["session"] for e in result["episodes"]} == {"inside"}
    assert result["refusals"] == 1


def test_gzipped_window_files_are_read(tmp_path):
    path = tmp_path / "proxy.log-2026-11-28_00.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for line in (
            _denial("00:10:00", "s1", "owner-a"),
            _denial("00:12:00", "s1", "owner-a"),
            _denial("00:14:00", "s1", "owner-a"),
        ):
            handle.write(line + "\n")

    result = _run([path])

    assert result["verdict_met"] is False
    assert result["max_stalled_window_seconds"] == 240.0


def test_missing_window_file_is_reported_not_swallowed(tmp_path):
    mod = _module()
    with pytest.raises(mod.WindowFileError):
        mod.analyse(
            [str(tmp_path / "absent.log")],
            start=mod.parse_timestamp("2026-11-28 00:00:00"),
            end=mod.parse_timestamp("2026-11-28 02:00:00"),
            watchdog_bound_seconds=180.0,
        )


def test_json_cli_emits_the_verdict(tmp_path, capsys):
    log = _write(tmp_path, [_denial("00:10:00", "s1", "owner-a")])
    mod = _module()

    code = mod.main(
        [
            "--start", "2026-11-28 00:00:00",
            "--end", "2026-11-28 02:00:00",
            "--log", str(log),
            "--json",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert '"verdict_met": true' in out
    assert '"watchdog_bound_seconds": 180.0' in out
