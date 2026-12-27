"""Before/after rollout report for ``local-preferred`` (LP-0MXNUGB970046L8P).

The report is the measurement half of the work-session rollout: it must count
what the rollout changes (queue-wait distribution and remote moves) and it must
make the bounded-deferral policy defect — sticky escalation repeats — visible
rather than folding it into a promotion total.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "local_preferred_rollout_report.py"

SINCE = dt.datetime(2026, 12, 14, 20, 0, 0)
UNTIL = dt.datetime(2026, 12, 14, 22, 0, 0)


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("rollout_report", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _stamp(minute, second=0):
    return f"2026-12-14 20:{minute:02d}:{second:02d}"


def _resolved(minute, preference, outcome, reason, session="s1", second=0):
    return (
        f"{_stamp(minute, second)},000 - INFO - local_preference_resolved "
        f"preference={preference} outcome={outcome} reason={reason} "
        f"session={session} model=Qwen\n"
    )


def _refused(minute, session="s1", reason="fallback_after_queue", second=0):
    return (
        f"{_stamp(minute, second)},000 - INFO - local_only_refused reason={reason} "
        f"preference=local-preferred verdict=deferrable session={session} "
        f"provider=local-qwen priority=medium route=refused\n"
    )


def _wait(minute, second=0):
    return (
        f"{_stamp(minute, second)},000 - INFO - contention_queue_wait "
        f"max_wait=30.0s max_depth=2 saturation=generating session=s1 "
        f"new_tokens=1000 trigger=concurrency_limit spent_wait=0.0s budget=30.0s\n"
    )


def _dispatch(minute, duration, second=0):
    return (
        f"{_stamp(minute, second)},000 - INFO - contention_queue_dispatch "
        f"provider=local-qwen session=s1 queued_duration={duration:.2f}s "
        f"policy=queue depth=0 trigger=concurrency_limit new_tokens=1000\n"
    )


def _fallback(minute, duration, second=0):
    return (
        f"{_stamp(minute, second)},000 - INFO - contention_queue_fallback_after_queue "
        f"provider=local-qwen session=s1 queued_duration={duration:.2f}s "
        f"preference=local-preferred trigger=concurrency_limit "
        f"cause=queue_wait_expired new_tokens=1000\n"
    )


def _run(tmp_path, lines):
    (tmp_path / "proxy.log").write_text("".join(lines), encoding="utf-8")
    return _module().collect(tmp_path, SINCE, UNTIL)


def test_counts_outcomes_and_remote_moves_by_preference(tmp_path):
    report = _run(tmp_path, [
        _resolved(1, "local-preferred", "local", "none", session="a"),
        _resolved(2, "local-preferred", "promoted", "too_large", session="a"),
        _resolved(3, "local-preferred", "remote", "local_admission_guard", session="b"),
        _resolved(4, "remote-ok", "remote", "local_concurrency_limit", session="c"),
        _resolved(5, "remote-ok", "local", "none", session="c"),
    ])
    preferred = report["preferences"]["local-preferred"]
    default = report["preferences"]["remote-ok"]

    assert preferred["requests"] == 3
    assert preferred["sessions"] == 2
    assert preferred["local_served"] == 1
    assert preferred["remote_moves"] == 2
    assert preferred["remote_move_reasons"] == {
        "too_large": 1,
        "local_admission_guard": 1,
    }
    assert default["remote_moves"] == 1
    assert default["remote_share"] == 0.5


def test_queue_wait_distribution_reports_dispatch_and_fallback(tmp_path):
    report = _run(tmp_path, [
        _wait(1),
        _dispatch(1, 12.5, second=30),
        _wait(2),
        _wait(3),
        _fallback(2, 30.0, second=30),
        _fallback(3, 30.0, second=30),
    ])
    queue = report["queue"]
    assert queue["waits"] == 3
    assert queue["dispatch"] == 1
    assert queue["fallback"] == 2
    assert queue["dispatch_rate"] == 0.3333
    assert queue["dispatch_durations"]["median"] == 12.5
    assert queue["fallback_durations"]["median"] == 30.0
    assert queue["fallback_durations"]["p25"] == 30.0


def test_sticky_escalation_repeats_are_separated_from_first_escalations(tmp_path):
    """A promotion with no refusal/local in between is a sticky repeat.

    This is the measured pre-review defect: once the spent budget locked the
    session, every later request promoted again. An intervening refusal (the
    restored-budget policy) makes the next promotion a fresh first escalation.
    """
    report = _run(tmp_path, [
        _refused(1),
        _refused(2),
        _refused(3),
        _resolved(4, "local-preferred", "promoted", "deferral_refusals_exhausted"),
        # sticky: promoted again with no refusal and no local serve in between
        _resolved(5, "local-preferred", "promoted", "deferral_refusals_exhausted"),
        # restored budget: a refusal intervenes, so this promotion is a first
        _refused(6),
        _resolved(7, "local-preferred", "promoted", "deferral_refusals_exhausted"),
    ])
    escalations = report["escalations"]
    assert escalations["promotions"] == 3
    assert escalations["first_escalations"] == 2
    assert escalations["sticky_repeats"] == 1


def test_a_local_serve_clears_the_sticky_state(tmp_path):
    report = _run(tmp_path, [
        _refused(1),
        _resolved(2, "local-preferred", "promoted", "deferral_refusals_exhausted"),
        _resolved(3, "local-preferred", "local", "none"),
        _refused(4),
        _resolved(5, "local-preferred", "promoted", "deferral_refusals_exhausted"),
    ])
    assert report["escalations"]["sticky_repeats"] == 0
    assert report["escalations"]["first_escalations"] == 2


def test_window_comparison_reports_deltas_and_percent_change(tmp_path):
    mod = _module()
    baseline = mod.collect(tmp_path, SINCE, UNTIL)
    (tmp_path / "proxy.log").write_text(
        "".join([
            _resolved(10, "local-preferred", "local", "none"),
            _resolved(11, "local-preferred", "local", "none"),
            _wait(12),
            _dispatch(12, 5.0, second=10),
        ]),
        encoding="utf-8",
    )
    after = mod.collect(tmp_path, SINCE, UNTIL)
    rows = {row["metric"]: row for row in mod.compare(baseline, after)}

    assert rows["local-preferred served locally"]["baseline"] == 0
    assert rows["local-preferred served locally"]["after"] == 2
    assert rows["queue dispatches"]["after"] == 1
    assert rows["queue waits"]["delta"] == 1.0
    assert rows["local-preferred requests"]["pct_change"] is None


def test_preference_comparison_places_the_cohorts_side_by_side(tmp_path):
    mod = _module()
    report = _run(tmp_path, [
        _resolved(1, "remote-ok", "remote", "local_concurrency_limit"),
        _resolved(2, "remote-ok", "local", "none"),
        _resolved(3, "local-preferred", "local", "none"),
        _resolved(4, "local-preferred", "promoted", "too_large"),
    ])
    rows = {row["metric"]: row for row in mod.preference_comparison(report)}

    assert rows["remote moves"]["remote_ok"] == 1
    assert rows["remote moves"]["local_preferred"] == 1
    assert rows["served locally"]["remote_ok"] == 1
    assert rows["served locally"]["local_preferred"] == 1
    assert rows["remote share"]["remote_ok"] == 0.5
    assert rows["remote share"]["local_preferred"] == 0.5
