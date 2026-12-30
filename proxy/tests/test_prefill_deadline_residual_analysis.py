"""Prefill-deadline residual measurement and attribution (LP-0MVRMOT0N005136O).

The script under test (``proxy/scripts/analyse_prefill_deadline_residual.py``)
produces the dataset the AC3 closure verdict on LP-0MVO8H7VQ003B12I needs. The
tests pin the *contract* the report claims, not the implementation:

- counting is eviction-scoped (the same ``reason=`` string also appears on the
  ``measured_cache_abort`` line of one event, so a naive ``grep -o`` doubles it);
- the user/audit split uses the parent-AC4 classifier (``audit-`` prefix) and
  reports an hourly rate per class;
- each ``prefill_deadline`` event is attributed to occupancy / capacity /
  predicted-warmth from recorded evidence, and the evidence columns travel with
  the verdict so a reader can re-derive it;
- a window with no ``prefill_progress_measured`` capture at all (any pre-F4
  window, e.g. the 114-event fix-item baseline) still produces a report — the
  measurement simply degrades to "backend progress unobserved" instead of
  crashing or silently claiming warmth was measured.

The fixture is a hand-built 1 h slice covering every branch; the real window's
figures are recorded on the work item and in
``docs/dev/prefill-deadline-residual.md``.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "prefill_deadline_residual_synthetic.log"
TWO_SERVER_LLAMA = Path(__file__).parent / "fixtures" / "two_server_llama.log"
#: The two-server slice after a rotation split the spawn announcement away: one
#: unannounced eval-line port, so Qwen is inferred (AC3).
TWO_SERVER_ROTATED = Path(__file__).parent / "fixtures" / "two_server_llama_rotated.log"
#: The same rotation split with both children still emitting: genuinely
#: ambiguous, so no basis may be published (AC3).
TWO_SERVER_AMBIGUOUS = Path(__file__).parent / "fixtures" / "two_server_llama_ambiguous.log"
SINGLE_SERVER_LLAMA = (
    Path(__file__).parent / "fixtures" / "abandoned_prefill_release_cancel_llama.log"
)
WINDOW_START = datetime(2026, 1, 1, 0, 0, 0)
WINDOW_END = datetime(2026, 1, 1, 1, 0, 0)

#: The two-server fixture's Qwen-only median and the naive all-lines median.
TWO_SERVER_QWEN3_TOK_S = 250.0
TWO_SERVER_NAIVE_TOK_S = 172.0


@pytest.fixture(name="script")
def _script():
    """Import the analysis script from ``proxy/scripts`` (no package there)."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("analyse_prefill_deadline_residual")


@pytest.fixture(name="report")
def _report(script):
    log = script.parse_window(script.read_log_lines([FIXTURE]), WINDOW_START, WINDOW_END)
    log.files_read = 1
    return script.build_report(log, WINDOW_START, WINDOW_END)


def _deadline_rows(report):
    return [row for row in report["events"]]


def _row_for(report, session):
    rows = [row for row in _deadline_rows(report) if row["session"] == session]
    assert len(rows) == 1, f"expected one deadline event for {session}, got {len(rows)}"
    return rows[0]


def test_window_boundaries_are_respected_and_duplicates_dropped(script, report):
    """Only [start, end) is measured, and a rotated copy is not double counted."""
    sessions = {row["session"] for row in _deadline_rows(report)}
    assert "before-window" not in sessions
    assert "after-window" not in sessions
    # The fixture repeats user-e's eviction line verbatim (rotation copies).
    assert report["source"]["duplicate_lines_dropped"] == 1
    assert report["reason_split"]["prefill_deadline"]["distinct_sessions"] == 8
    assert report["window"]["hours"] == 1.0


def test_reason_counts_are_eviction_scoped(report):
    """`reason=` on the measured_cache_abort line must not inflate the counts."""
    by_reason = report["evictions"]["by_reason"]
    assert by_reason["prefill_deadline"] == 8
    assert by_reason["measured_cache_deficit"] == 2
    assert by_reason["lease_evicted"] == 1
    assert report["evictions"]["total"] == 11


def test_user_audit_split_uses_the_parent_ac4_classifier(script, report):
    """``audit-`` prefixed sessions are audit traffic; everything else is user."""
    assert script.AUDIT_SESSION_PREFIX == "audit-"
    split = report["reason_split"]["prefill_deadline"]
    assert (split["user"], split["audit"]) == (7, 1)
    assert split["user_per_hour"] == 7.0
    assert split["audit_per_hour"] == 1.0
    assert _row_for(report, "audit-WL-0MVPRZU0A000TSWD-parent-1a2b3c4d")["session_class"] == "audit"


def test_distributions_cover_the_recorded_columns(report):
    """AC3 needs the token/ETA/elapsed shape, not just the totals."""
    dist = report["distributions"]["prefill_deadline"]
    assert dist["estimated_tokens"]["count"] == 8
    assert dist["estimated_tokens"]["max"] == 47120
    assert dist["estimated_tokens"]["min"] == 0
    assert dist["elapsed_s"]["min"] == pytest.approx(120.0)
    # eta_prefill_s=unknown on one event must not poison the distribution.
    assert dist["eta_prefill_s"]["count"] == 7
    # new_tokens sorted: 0, 173, 173, 15942, 20000, 25000, 30000, 40000 — the
    # documented linear-interpolation percentile puts p50 halfway between the
    # two middle samples (17971), not on a sample.
    assert dist["new_tokens"]["p50"] == pytest.approx(17971.0)


def test_occupancy_attribution_from_an_other_session_lease(report):
    row = _row_for(report, "user-b")
    assert row["attribution"] == "occupancy"
    assert row["evidence"]["other_session_leases"] == ["other-a"]


def test_progress_zero_signature_is_reported_for_the_victim(report):
    """AC2: the baseline's ``progress=0`` signature is portable to any window."""
    evidence = _row_for(report, "user-b")["evidence"]
    assert evidence["own_lease_extensions"] == 1
    assert evidence["own_prefill_wait_threshold_events"] == 1
    assert evidence["own_zero_progress_signatures"] == 2
    # The other session's lease must not be attributed to the victim.
    assert _row_for(report, "user-e")["evidence"]["own_lease_extensions"] == 0


def test_occupancy_attribution_from_an_other_session_local_stream(report):
    row = _row_for(report, "user-f")
    assert row["attribution"] == "occupancy"
    assert row["evidence"]["other_session_local_completions"] == ["other-b"]


def test_occupancy_attribution_from_in_flight_two(report):
    row = _row_for(report, "user-h")
    assert row["attribution"] == "occupancy"
    assert row["evidence"]["in_flight_requests_max"] == 2
    assert row["evidence"]["available_slots_min"] == 0


def test_predicted_warmth_when_the_backend_reported_no_progress(report):
    """A tiny priced share of a large prompt with zero backend progress."""
    row = _row_for(report, "user-a")
    assert row["attribution"] == "predicted-warmth"
    assert row["evidence"]["priced_ratio"] < 0.01
    assert row["evidence"]["backend_progress_observed"] is False


def test_predicted_warmth_from_a_cluster_measurement(report):
    """A retry of a measured prompt inherits that cluster's measured deficit."""
    row = _row_for(report, "user-d")
    assert row["attribution"] == "predicted-warmth"
    assert row["evidence"]["backend_progress_observed"] is True
    assert row["evidence"]["cluster_measured_new_tokens"] == 35267
    assert row["evidence"]["cluster_measured_deficit_ratio"] >= 4.0


def test_capacity_attribution_for_honestly_priced_cold_dispatch(report):
    """A fully cold price with no other tenant is a GPU-capacity miss."""
    cold = _row_for(report, "user-e")
    assert cold["attribution"] == "capacity"
    assert cold["evidence"]["priced_ratio"] == 1.0
    assert cold["evidence"]["other_session_leases"] == []
    assert _row_for(report, "user-g")["attribution"] == "capacity"


def test_abandoned_prefill_backlog_evidence_is_recorded(report):
    """A dispatch that starts inside an abandoned-prefill window says so."""
    row = _row_for(report, "user-d")
    assert row["evidence"]["abandoned_prefill_overlap"] is True
    assert row["evidence"]["abandoned_prefill_reason"] == "measured_cache_deficit"
    assert row["evidence"]["abandoned_prefill_remaining_s"] > 0


def test_attribution_totals_and_rules_are_reported(report):
    attribution = report["attribution"]
    assert attribution["totals"] == {"occupancy": 3, "capacity": 3, "predicted-warmth": 2}
    assert attribution["by_session_class"]["audit"] == {"capacity": 1}
    assert attribution["abandoned_prefill_overlap"]["total"] == 8
    assert set(attribution["rules"]) == {"occupancy", "capacity", "predicted-warmth"}
    assert attribution["capture_available"] is True
    assert attribution["capture_caveat"] is None


def test_pre_f4_window_without_progress_capture_still_reports(script, tmp_path):
    """No ``prefill_progress_measured`` lines at all (pre-F4): degrade, don't crash."""
    log_file = tmp_path / "proxy.log"
    log_file.write_text(
        "2026-01-01 00:10:00,000 - ERROR - local_eviction_after_acceptance "
        "session=user-1 reason=prefill_deadline estimated_tokens=56000 new_tokens=182 "
        "eta_prefill_s=13.8 elapsed_s=120.1 slot_id=unknown llama_task_id=unknown "
        "endpoint=default\n"
    )
    log = script.parse_window(script.read_log_lines([log_file]), WINDOW_START, WINDOW_END)
    report = script.build_report(log, WINDOW_START, WINDOW_END)

    row = report["events"][0]
    assert row["attribution"] == "predicted-warmth"
    assert row["evidence"]["backend_progress_observed"] is False
    assert row["evidence"]["cluster_measured_new_tokens"] is None
    assert report["attribution"]["totals"]["occupancy"] == 0
    # The report must say the deficit was never measured, not imply it was.
    assert report["attribution"]["capture_available"] is False
    assert "admission price alone" in report["attribution"]["capture_caveat"]


def test_cli_emits_the_json_dataset(script, tmp_path, capsys):
    out = tmp_path / "dataset.json"
    code = script.main(
        [
            "--log-dir",
            str(FIXTURE.parent),
            "--log-glob",
            FIXTURE.name,
            "--start",
            "2026-01-01 00:00:00",
            "--end",
            "2026-01-01 01:00:00",
            "--output",
            str(out),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["reason_split"]["prefill_deadline"]["total"] == 8
    assert json.loads(out.read_text())["attribution"]["totals"]["occupancy"] == 3


def test_cli_text_summary_states_the_verdict_inputs(script, tmp_path, capsys):
    code = script.main(
        [
            "--log-dir",
            str(FIXTURE.parent),
            "--log-glob",
            FIXTURE.name,
            "--start",
            "2026-01-01 00:00:00",
            "--end",
            "2026-01-01 01:00:00",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "prefill_deadline: 8 (user 7 / audit 1)" in out
    assert "occupancy=3" in out


def test_backend_accounting_flags_abandoned_prefills(script, tmp_path):
    """Optional cross-check: backend-completed prefills vs proxy-consumed streams."""
    llama_log = tmp_path / "llama-server.log"
    llama_log.write_text(
        "".join("slot print_timing: total time = 1.0 ms / 1 tokens\n" for _ in range(5))
        + "slot print_timing: prompt eval time = 10.0 ms / 100 tokens\n"
    )
    log = script.parse_window(script.read_log_lines([FIXTURE]), WINDOW_START, WINDOW_END)
    report = script.build_report(log, WINDOW_START, WINDOW_END, llama_log=str(llama_log))

    accounting = report["backend_prefill_accounting"]
    assert accounting["backend_completed_prefills"] == 1
    assert accounting["proxy_consumed_local_streams"] == 1
    assert accounting["abandoned_prefills"] == 0


# ---------------------------------------------------------------------------
# Honest seconds basis: Qwen-only prompt-eval lines (LP-0MW957SKX0079QKC)
#
# The attribution contract is implemented by LP-0MW957SKX0079QKC (test-after,
# order swapped per the producer's 2026-11-13 Q1 precedent); these rows pin it
# against committed fixtures (LP-0MW957RWM0007Z3S).
# ---------------------------------------------------------------------------


_RE_EVAL_PORT = re.compile(r"^\[(\d+)\]")
_RE_EVAL_RATE = re.compile(r"([0-9.]+) tokens per second")
_RE_SPAWN = re.compile(r"spawning server instance with name=(\S+)")


def _eval_lines(path):
    """The fixture's ``(port, tok/s)`` prompt-eval samples, parsed in the test."""
    samples = []
    for line in path.read_text().splitlines():
        rate = _RE_EVAL_RATE.search(line)
        if rate is None:
            continue
        port = _RE_EVAL_PORT.match(line)
        samples.append((int(port.group(1)) if port else None, float(rate.group(1))))
    return samples


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _basis_for(script, llama_log):
    """The ``seconds_basis`` payload for an empty window over *llama_log*."""
    log = script.WindowLog()
    report = script.build_report(log, WINDOW_START, WINDOW_END, llama_log=str(llama_log))
    return report["seconds_basis"]


def test_seconds_basis_uses_only_qwen3_prompt_eval_lines(script):
    """AC1: the embeddings child's ~100 tok/s lines must not enter the median."""
    samples = _eval_lines(TWO_SERVER_LLAMA)
    qwen3_rates = [rate for port, rate in samples if port == 32999]
    naive_rates = [rate for _, rate in samples]
    # The fixture's documented ground truth, re-derived here so a regression in
    # either median fails loudly instead of matching a stale constant.
    assert _median(qwen3_rates) == pytest.approx(TWO_SERVER_QWEN3_TOK_S, abs=0.5)
    assert _median(naive_rates) == pytest.approx(TWO_SERVER_NAIVE_TOK_S, abs=0.5)

    basis = _basis_for(script, TWO_SERVER_LLAMA)
    assert basis["model"] == "Qwen"
    assert basis["tok_s"] == pytest.approx(TWO_SERVER_QWEN3_TOK_S, abs=0.5)
    assert basis["qwen3_ports"] == [32999]
    assert basis["port_source"] == "spawn_line"
    # A regression to the all-lines median fails loudly, not by a few tok/s.
    assert abs(basis["tok_s"] - TWO_SERVER_NAIVE_TOK_S) > 50.0


def test_seconds_basis_is_mirrored_on_the_release_cancel_accounting(script):
    """AC2: the payload surface that published the basis keeps the same value."""
    log = script.WindowLog()
    report = script.build_report(
        log, WINDOW_START, WINDOW_END, llama_log=str(TWO_SERVER_LLAMA)
    )
    accounting = report["release_cancel_accounting"]
    assert accounting["seconds_basis_tok_s"] == pytest.approx(
        TWO_SERVER_QWEN3_TOK_S, abs=0.5
    )
    assert accounting["seconds_basis"] == report["seconds_basis"]
    assert report["abandoned_prefill_windows"]["seconds_basis_tok_s"] == pytest.approx(
        TWO_SERVER_QWEN3_TOK_S, abs=0.5
    )


def test_seconds_basis_reports_excluded_ports_and_line_counts(script):
    """AC2: an operator can see why the basis moved from the payload alone."""
    basis = _basis_for(script, TWO_SERVER_LLAMA)
    assert basis["excluded_ports"] == [51973]
    assert basis["contributing_eval_lines"] == 5
    assert basis["excluded_eval_lines"] == 5
    assert basis["eval_lines_total"] == 10
    assert basis["reason"] is None


def test_seconds_basis_infers_the_port_when_the_spawn_line_was_rotated_away(script):
    """AC3: a rotation-split fixture with one unannounced port is inferred."""
    assert not _RE_SPAWN.search(TWO_SERVER_ROTATED.read_text())
    assert {port for port, _ in _eval_lines(TWO_SERVER_ROTATED)} == {32999}

    basis = _basis_for(script, TWO_SERVER_ROTATED)
    assert basis["port_source"] == "inferred"
    assert basis["qwen3_ports"] == [32999]
    assert basis["excluded_ports"] == []
    assert basis["contributing_eval_lines"] == 5
    assert basis["tok_s"] == pytest.approx(TWO_SERVER_QWEN3_TOK_S, abs=0.5)
    assert basis["reason"] is None


def test_seconds_basis_is_none_when_the_qwen3_port_is_ambiguous(script):
    """AC3: never a polluted median — the basis is None and says why."""
    assert not _RE_SPAWN.search(TWO_SERVER_AMBIGUOUS.read_text())
    assert {port for port, _ in _eval_lines(TWO_SERVER_AMBIGUOUS)} == {32999, 51973}

    basis = _basis_for(script, TWO_SERVER_AMBIGUOUS)
    assert basis["tok_s"] is None
    assert basis["port_source"] == "none"
    assert basis["contributing_eval_lines"] == 0
    assert basis["excluded_eval_lines"] == 10
    assert "ambiguous" in basis["reason"]
    assert "32999, 51973" in basis["reason"]


def test_single_server_windows_keep_the_previously_published_basis(script):
    """AC4: the already-published basis for single-server windows is unchanged."""
    lifecycle = script.parse_llama_lifecycle(
        SINGLE_SERVER_LLAMA.read_text().splitlines()
    )
    assert lifecycle.observed_rate_tok_s == pytest.approx(625.0)
    assert lifecycle.qwen3_ports == [54819]
    assert lifecycle.port_source == "inferred"
    assert lifecycle.contributing_eval_lines == 1
    assert lifecycle.excluded_ports == []
    assert lifecycle.rate_unavailable_reason is None


def test_parse_llama_lifecycle_attributes_interleaved_slots_by_task_id(script):
    """AC1 (LP-0MXQ2WX2L003PVEO): llama-server interleaves parallel slots.

    A task's ``release: ... stop processing`` line can land *after* another
    slot's ``launch_slot_`` line. The lifecycle parser must attach each
    progress / cancel / stop line to the segment named by its task id, not to
    whichever task launched most recently — otherwise the stop is lost for the
    earlier task and the tail measurement reports a phantom "no explained
    backend stop".
    """
    lines = [
        "[1] slot launch_slot_: id  0 | task 10 | processing task, is_child = 0",
        "[1] slot update_slots: id  0 | task 10 | prompt processing progress, n_tokens = 1000, batch.n_tokens = 512, progress = 0.5",
        "[1] srv          stop: cancel task, id_task = 10",
        "[1] slot launch_slot_: id  1 | task 11 | processing task, is_child = 0",
        "[1] slot update_slots: id  1 | task 11 | prompt processing progress, n_tokens = 2000, batch.n_tokens = 512, progress = 0.5",
        "[1] slot      release: id  0 | task 10 | stop processing: n_tokens = 1200, truncated = 0",
        "[1] slot      release: id  1 | task 11 | stop processing: n_tokens = 2000, truncated = 0",
    ]
    lifecycle = script.parse_llama_lifecycle(lines)
    by_task = {segment.task_id: segment for segment in lifecycle.segments}

    task10 = by_task[10]
    task11 = by_task[11]
    assert task10.cancel_seen is True
    assert task10.stop_seen is True, "task 10's release line landed after task 11 launched"
    assert task10.stop_n_tokens == 1200
    assert task10.progress == [1000]
    assert task11.cancel_seen is False
    assert task11.stop_seen is True
    assert task11.stop_n_tokens == 2000
    assert task11.progress == [2000]


def test_seconds_basis_without_a_llama_log_explains_itself(script, report):
    """No backend log supplied: the payload says so instead of looking absent."""
    basis = report["seconds_basis"]
    assert basis["tok_s"] is None
    assert "--llama-log" in basis["reason"]


# ---------------------------------------------------------------------------
# Occupancy attribution basis: session-scoped local stream intervals first,
# global in-flight count only as the named legacy fallback (LP-0MX5CBOE6007SFA0)
# ---------------------------------------------------------------------------


def _log_line(ts, level, message):
    return (
        f"{ts.strftime('%Y-%m-%d %H:%M:%S')},{ts.microsecond // 1000:03d} - "
        f"{level} - {message}\n"
    )


def _local_stream_start(ts, session, turn="turn-1"):
    return _log_line(
        ts,
        "INFO",
        "Stream started: provider=local model=Qwen3 "
        f"session={session} request=[{{'type': 'text'}}] turn={turn}",
    )


def _local_stream_finish(ts, session, turn="turn-1", provider="local"):
    return _log_line(
        ts,
        "INFO",
        "Stream finished: reason=stop tokens=10/5/15 "
        f"session={session} provider={provider} model=Qwen3 "
        f"request=[{{'type': 'text'}}] turn={turn}",
    )


def _status_poll(ts, *, in_flight=2, measured=None, owner=None, available=0):
    parts = [
        "status_request",
        "active_query=true",
        f"available_slots={available}",
        "capacity_hint=saturated",
        f"local_in_flight_requests={in_flight}",
    ]
    if measured is not None:
        parts.append(f"measured_in_flight_requests={measured}")
    if owner is not None:
        parts.append(f"local_owner_session_id={owner}")
    parts.append("total_slots=2")
    return _log_line(ts, "INFO", " ".join(parts))


def _deadline_eviction(
    ts, session, *, elapsed=120.0, estimated=40000, new_tokens=40000
):
    return _log_line(
        ts,
        "ERROR",
        "local_eviction_after_acceptance "
        f"session={session} reason=prefill_deadline "
        f"estimated_tokens={estimated} new_tokens={new_tokens} "
        f"eta_prefill_s=80.0 elapsed_s={elapsed} slot_id=unknown "
        "llama_task_id=unknown endpoint=http://localhost:8080",
    )


def test_occupancy_from_other_session_local_stream_interval(script):
    """AC1(a): a different session's overlapping local stream interval"""
    lines = [
        _local_stream_start(WINDOW_START + timedelta(seconds=60), "neighbour", "t-n"),
        _local_stream_finish(
            WINDOW_START + timedelta(seconds=300), "neighbour", "t-n"
        ),
        # dispatch window 00:02:00-00:04:00 overlaps the neighbour's 00:01-00:05;
        # the neighbour's finish at 00:05 is outside the event window, so only
        # the reconstructed interval can attribute this event.
        _deadline_eviction(WINDOW_START + timedelta(seconds=240), "user-z"),
    ]
    log = script.parse_window(lines, WINDOW_START, WINDOW_END)
    row = script.attribute_events(log)[0]
    assert row["occupancy_basis"] == script.OCCUPANCY_BASIS_SESSION_INTERVALS
    assert row["attribution"] == "occupancy"
    assert row["evidence"]["other_session_local_completions"] == []
    assert row["evidence"]["other_session_stream_overlaps"] == ["neighbour"]


def test_same_session_self_drain_only_is_not_occupancy(script):
    """AC1(b): the evicted session's own draining prefill is not a neighbour.

    The window has stream-start lines (so the session basis applies) and a
    status poll reporting two in-flight requests owned by the victim itself.
    The global count is demoted to corroboration and must not attribute
    occupancy.
    """
    lines = [
        _local_stream_start(WINDOW_START + timedelta(seconds=10), "user-self", "t-self"),
        _status_poll(
            WINDOW_START + timedelta(seconds=125),
            in_flight=2,
            measured=2,
            owner="user-self",
        ),
        _deadline_eviction(WINDOW_START + timedelta(seconds=130), "user-self"),
    ]
    log = script.parse_window(lines, WINDOW_START, WINDOW_END)
    row = script.attribute_events(log)[0]
    assert row["occupancy_basis"] == script.OCCUPANCY_BASIS_SESSION_INTERVALS
    assert row["evidence"]["in_flight_requests_max"] == 2
    assert row["evidence"]["other_session_stream_overlaps"] == []
    assert row["evidence"]["other_session_owner_ids"] == []
    assert row["attribution"] == "capacity"


def test_missing_tenant_signals_fall_through_to_capacity_and_predicted_warmth(
    script,
):
    """AC1(c): with all tenant signals absent the rules fall through."""
    lines = [
        _local_stream_start(WINDOW_START + timedelta(seconds=5), "unrelated", "t-u"),
        _local_stream_finish(
            WINDOW_START + timedelta(seconds=15), "unrelated", "t-u"
        ),
        _deadline_eviction(
            WINDOW_START + timedelta(seconds=300),
            "cold-user",
            estimated=40000,
            new_tokens=40000,
        ),
        _deadline_eviction(
            WINDOW_START + timedelta(seconds=900),
            "warm-user",
            estimated=40000,
            new_tokens=173,
        ),
    ]
    log = script.parse_window(lines, WINDOW_START, WINDOW_END)
    report = script.build_report(log, WINDOW_START, WINDOW_END)
    rows = {row["session"]: row for row in report["events"]}
    assert rows["cold-user"]["attribution"] == "capacity"
    assert rows["warm-user"]["attribution"] == "predicted-warmth"
    for row in rows.values():
        assert row["occupancy_basis"] == script.OCCUPANCY_BASIS_SESSION_INTERVALS
        assert row["evidence"]["other_session_stream_overlaps"] == []
        assert row["evidence"]["other_session_leases"] == []
        assert row["evidence"]["other_session_local_completions"] == []
    assert (
        report["attribution"]["occupancy_basis"]["basis"]
        == script.OCCUPANCY_BASIS_SESSION_INTERVALS
    )


def test_legacy_window_publishes_in_flight_count_basis_and_caveat(script):
    """AC2: a pre-stream-start window renders the legacy basis with a caveat."""
    lines = [
        _status_poll(WINDOW_START + timedelta(seconds=125), in_flight=2),
        _deadline_eviction(WINDOW_START + timedelta(seconds=130), "legacy-user"),
    ]
    log = script.parse_window(lines, WINDOW_START, WINDOW_END)
    report = script.build_report(log, WINDOW_START, WINDOW_END)
    row = report["events"][0]
    assert row["occupancy_basis"] == script.OCCUPANCY_BASIS_IN_FLIGHT_COUNT
    assert row["attribution"] == "occupancy"
    basis = report["attribution"]["occupancy_basis"]
    assert basis["basis"] == script.OCCUPANCY_BASIS_IN_FLIGHT_COUNT
    assert basis["counts"] == {
        "session_intervals": 0,
        "in_flight_count": 1,
        "no_polls": 0,
    }
    assert basis["stream_start_lines"] == 0
    assert "Stream started: provider=local" in basis["caveat"]
    assert "local_in_flight_requests" in basis["caveat"]


def test_legacy_window_without_status_polls_publishes_no_polls_basis(script):
    """AC2: a legacy event with no poll in its window says ``no_polls``."""
    lines = [
        _deadline_eviction(WINDOW_START + timedelta(seconds=130), "legacy-cold")
    ]
    log = script.parse_window(lines, WINDOW_START, WINDOW_END)
    report = script.build_report(log, WINDOW_START, WINDOW_END)
    row = report["events"][0]
    assert row["occupancy_basis"] == script.OCCUPANCY_BASIS_NO_POLLS
    assert row["attribution"] == "capacity"
    basis = report["attribution"]["occupancy_basis"]
    assert basis["basis"] == script.OCCUPANCY_BASIS_NO_POLLS
    assert basis["counts"] == {
        "session_intervals": 0,
        "in_flight_count": 0,
        "no_polls": 1,
    }
    assert basis["caveat"] is not None


def test_aggregate_mixed_basis_publishes_counts(script):
    """AC2: different per-event bases aggregate to ``mixed`` plus counts."""
    lines = [
        _status_poll(WINDOW_START + timedelta(seconds=130), in_flight=2),
        _deadline_eviction(WINDOW_START + timedelta(seconds=140), "legacy-a"),
        _deadline_eviction(
            WINDOW_START + timedelta(seconds=900), "legacy-b"
        ),
    ]
    log = script.parse_window(lines, WINDOW_START, WINDOW_END)
    report = script.build_report(log, WINDOW_START, WINDOW_END)
    rows = {row["session"]: row for row in report["events"]}
    assert rows["legacy-a"]["occupancy_basis"] == script.OCCUPANCY_BASIS_IN_FLIGHT_COUNT
    assert rows["legacy-b"]["occupancy_basis"] == script.OCCUPANCY_BASIS_NO_POLLS
    basis = report["attribution"]["occupancy_basis"]
    assert basis["basis"] == script.OCCUPANCY_BASIS_MIXED
    assert basis["counts"] == {
        "session_intervals": 0,
        "in_flight_count": 1,
        "no_polls": 1,
    }


def test_local_owner_session_id_is_parsed_and_fallback_corroboration(script):
    """The status owner id is parsed and corroborates only the legacy basis."""
    lines = [
        _status_poll(
            WINDOW_START + timedelta(seconds=125), in_flight=1, owner="other-owner"
        ),
        _deadline_eviction(WINDOW_START + timedelta(seconds=130), "legacy-user"),
        _status_poll(
            WINDOW_START + timedelta(seconds=485), in_flight=1, owner="self-owner"
        ),
        _deadline_eviction(WINDOW_START + timedelta(seconds=490), "self-owner"),
    ]
    log = script.parse_window(lines, WINDOW_START, WINDOW_END)
    assert log.status_polls[0].owner_session_id == "other-owner"
    report = script.build_report(log, WINDOW_START, WINDOW_END)
    rows = {row["session"]: row for row in report["events"]}
    assert rows["legacy-user"]["occupancy_basis"] == script.OCCUPANCY_BASIS_IN_FLIGHT_COUNT
    assert rows["legacy-user"]["attribution"] == "occupancy"
    assert rows["legacy-user"]["evidence"]["status_poll_owner_sessions"] == [
        "other-owner"
    ]
    assert rows["legacy-user"]["evidence"]["other_session_owner_ids"] == [
        "other-owner"
    ]
    assert rows["self-owner"]["attribution"] == "capacity"
    assert rows["self-owner"]["evidence"]["status_poll_owner_sessions"] == [
        "self-owner"
    ]
    assert rows["self-owner"]["evidence"]["other_session_owner_ids"] == []


def test_empty_attribution_window_publishes_zero_basis_counts(script):
    """No deadline events: aggregate keeps zero counts and a null basis."""
    log = script.parse_window([], WINDOW_START, WINDOW_END)
    report = script.build_report(log, WINDOW_START, WINDOW_END)
    basis = report["attribution"]["occupancy_basis"]
    assert basis["basis"] is None
    assert basis["counts"] == {
        "session_intervals": 0,
        "in_flight_count": 0,
        "no_polls": 0,
    }
    assert basis["stream_start_lines"] == 0
    assert basis["caveat"] is None
