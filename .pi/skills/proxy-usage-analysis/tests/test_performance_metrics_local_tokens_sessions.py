"""New scorecard metrics: local tokens and session locality (LP-0MYBOODZ2001DZPK).

Adds four metrics to the performance-metric registry:

- ``local_tokens_input`` / ``local_tokens_output`` — prompt (input) and
  completion (output) tokens measured on ``local`` ``Stream finished`` lines.
- ``sessions_started_local_ended_local`` — share of sessions whose first turn
  was served locally that ended with a local turn.
- ``sessions_started_local_ended_remote`` — share of sessions whose first turn
  was served locally that ended with a remote turn.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregation  # noqa: E402
import bucketing  # noqa: E402
import log_parser  # noqa: E402
import performance_metrics as pm  # noqa: E402
import reporting  # noqa: E402

WINDOW_START = datetime(2026, 8, 2, 14, 0, 0)
WINDOW_END = datetime(2026, 8, 2, 15, 0, 0)
SCHEDULE = bucketing.schedule_from_entries([("23:59", 8), ("10:00", 6)])

NEW_METRICS = {
    "local_tokens_input": "higher",
    "local_tokens_output": "higher",
    "sessions_started_local_ended_local": "higher",
    "sessions_started_local_ended_remote": "lower",
}


def _event_line(kind: str, ts: str, session: str, provider: str, tokens=None) -> str:
    if kind == "started":
        return (
            f"2026-08-02 {ts} - INFO - Stream started: provider={provider} "
            f"model=Qwen3 session={session} request=[{{'type': 'text', 'text': 'hi'}}]"
        )
    prompt, completion = tokens or (100, 20)
    return (
        f"2026-08-02 {ts} - INFO - Stream finished: reason=stop "
        f"tokens={prompt}/{completion}/{prompt + completion} session={session} "
        f"provider={provider} model=Qwen3 request=[{{'type': 'text', 'text': 'hi'}}]"
    )


def _session_lines(session: str, turns: list[tuple[str, int, int]]) -> list[str]:
    """One started+finished pair per turn, at sequential seconds from 14:00:01."""
    lines: list[str] = []
    for index, (provider, prompt, completion) in enumerate(turns):
        start_ts = f"14:00:{1 + index * 2:02d},000"
        end_ts = f"14:00:{2 + index * 2:02d},000"
        lines.append(_event_line("started", start_ts, session, provider))
        lines.append(
            _event_line(
                "finished", end_ts, session, provider, (prompt, completion)
            )
        )
    return lines


def _summarise(lines: list[str]) -> aggregation.AnalysisResult:
    events = [
        event
        for event in (log_parser.parse_log_line(line) for line in lines)
        if event is not None
    ]
    return aggregation.aggregate(events, WINDOW_START, WINDOW_END, SCHEDULE)


def test_new_metrics_are_registered_with_expected_directions():
    for metric_id, direction in NEW_METRICS.items():
        metric = pm.metric(metric_id)
        assert metric is not None, f"{metric_id} is not registered"
        assert metric.direction == direction
        assert metric.unit


def test_local_token_totals_count_only_local_streams():
    result = _summarise(
        _session_lines("s1", [("local", 100, 20), ("opencode-go", 50, 10)])
        + _session_lines("s2", [("local", 200, 30)])
    )

    assert result.local_tokens == (300, 50)


def test_local_tokens_are_none_without_local_token_evidence():
    result = _summarise(_session_lines("s1", [("opencode-go", 50, 10)]))

    assert result.local_tokens is None


def test_session_locality_classifies_first_and_last_turn_provider():
    lines = (
        _session_lines("s-ll", [("local", 100, 10), ("local", 110, 11)])
        + _session_lines("s-lr", [("local", 100, 10), ("opencode-go", 50, 5)])
        + _session_lines("s-rr", [("opencode-go", 50, 5), ("opencode-go", 60, 6)])
        + _session_lines("s-rl", [("opencode-go", 50, 5), ("local", 100, 10)])
    )
    result = _summarise(lines)

    locality = aggregation.session_locality(result)

    # Only s-ll and s-lr started locally: one ended locally, one ended remote.
    assert locality.started_local == 2
    assert locality.ended_local == 1
    assert locality.ended_remote == 1
    assert locality.ended_local_share_pct == pytest.approx(50.0)
    assert locality.ended_remote_share_pct == pytest.approx(50.0)


def test_session_locality_is_none_when_no_session_started_locally():
    result = _summarise(_session_lines("s-rr", [("opencode-go", 50, 5)]))

    locality = aggregation.session_locality(result)

    assert locality.started_local == 0
    assert locality.ended_local_share_pct is None
    assert locality.ended_remote_share_pct is None


def test_local_tokens_exclude_unanswered_turns():
    # An errored local turn is answered with no usage, and a started-only local
    # turn never finishes: neither contributes token evidence, so a window with
    # only unanswered local turns reports None rather than a fabricated 0.
    lines = [
        _event_line("started", "14:00:01,000", "s-unanswered", "local"),
    ]
    result = _summarise(lines)
    assert result.local_tokens is None

    lines += [
        _event_line("started", "14:00:03,000", "s-errored", "local"),
        (
            "2026-08-02 14:00:04,000 - INFO - Stream finished: reason=error "
            "session=s-errored provider=local model=Qwen3 "
            "request=[{'type': 'text', 'text': 'hi'}]"
        ),
    ]
    result = _summarise(lines)
    assert result.local_tokens is None

    # One answered local turn plus an unanswered local turn counts only the
    # answered turn's tokens.
    result = _summarise(
        lines + _session_lines("s-answered", [("local", 120, 30)])
    )
    assert result.local_tokens == (120, 30)


def test_session_locality_includes_sessions_with_unanswered_turns():
    lines = (
        # Started locally, never finished: last stream event is local.
        [_event_line("started", "14:00:01,000", "s-local-only", "local")]
        # Started locally, answered locally, then a remote turn started but
        # left unanswered: the last stream event is the remote start.
        + _session_lines("s-local-remote-open", [("local", 100, 20)])
        + [
            _event_line(
                "started", "14:00:10,000", "s-local-remote-open", "opencode-go"
            )
        ]
        # Started locally, errored without a finished stream event.
        + [
            _event_line("started", "14:00:20,000", "s-local-errored", "local"),
            (
                "2026-08-02 14:00:21,000 - INFO - Stream finished: reason=error "
                "session=s-local-errored provider=local model=Qwen3 "
                "request=[{'type': 'text', 'text': 'hi'}]"
            ),
        ]
    )
    result = _summarise(lines)

    locality = aggregation.session_locality(result)

    assert locality.started_local == 3
    assert locality.ended_local == 2
    assert locality.ended_remote == 1
    assert locality.ended_local_share_pct == pytest.approx(66.7)
    assert locality.ended_remote_share_pct == pytest.approx(33.3)


def test_performance_metric_inputs_expose_the_new_metrics():
    lines = _session_lines("s-ll", [("local", 100, 10), ("local", 110, 11)]) + (
        _session_lines("s-lr", [("local", 100, 10), ("opencode-go", 50, 5)])
    )
    result = _summarise(lines)

    actuals = aggregation.performance_metric_inputs(result, None, None)

    assert actuals["local_tokens_input"] == pytest.approx(310.0)
    assert actuals["local_tokens_output"] == pytest.approx(31.0)
    assert actuals["sessions_started_local_ended_local"] == pytest.approx(50.0)
    assert actuals["sessions_started_local_ended_remote"] == pytest.approx(50.0)


def test_archived_report_local_tokens_are_parsed():
    report = """\
## Total tokens

### Tokens — by model

| Provider | Model | Input | % input | Output | % output | Total | % total |
|---|---|---|---|---|---|---|---|
| OpenCode | deepseek | 1,000 | 50.0% | 100 | 33.3% | 1,100 | 47.8% |
| local | Qwen | 900,000 | 45.0% | 200,000 | 66.7% | 1,100,000 | 47.8% |
| deepseek | flash | 100,000 | 5.0% | 0 | 0.0% | 100,000 | 4.3% |
"""
    parsed = pm.parse_archived_report(report)

    assert parsed["local_tokens_input"] == pytest.approx(900000.0)
    assert parsed["local_tokens_output"] == pytest.approx(200000.0)


def test_new_metrics_render_and_appear_in_the_json_block(tmp_path):
    lines = _session_lines("s-ll", [("local", 100, 10), ("local", 110, 11)]) + (
        _session_lines("s-lr", [("local", 100, 10), ("opencode-go", 50, 5)])
    )
    result = _summarise(lines)

    report = reporting.build_report(result, None, metrics_state=tmp_path / "state.yaml", update_metrics=True)

    assert "Local tokens input" in report
    assert "Local tokens output" in report
    assert "Sessions started and ended locally" in report
    assert "Sessions started locally, ended remote" in report

    block = reporting.performance_metrics_json(
        result, None, None, metrics_state=tmp_path / "state.yaml"
    )
    for metric_id in NEW_METRICS:
        assert metric_id in block
        assert block[metric_id]["actual"] is not None
