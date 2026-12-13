"""Is `starved` reachable, or is its zero vacuous? (LP-0MXKO4MTJ000PXXC)

AC4 of the drain-measurement item wants an explicit zero on starved refusals. A
zero only means something if the class can fire, so the analyser has to separate
three situations: the class fired, the class is reachable but never fired, and the
class cannot fire at all for the reasons actually observed.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "explain_abandonment_classes.py"

SINCE = dt.datetime(2026, 12, 12, 17, 0, 0)
UNTIL = dt.datetime(2026, 12, 12, 20, 0, 0)


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("abandon_classes", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _recorded(minute, klass, reason, progress="no", session="s1"):
    return (
        f"2026-12-12 17:{minute:02d}:00,000 - INFO - abandoned_slot_recorded "
        f"session={session} slot=0 slot_source=assignment reason={reason} ttl_s=900 "
        f"progress_observed={progress} class={klass}\n"
    )


def _drain(minute, klass, cooldown="4s"):
    return (
        f"2026-12-12 17:{minute:02d}:30,000 - INFO - abandoned_slot_drain "
        f"class={klass} cooldown_remaining={cooldown} session=s1\n"
    )


def _run(tmp_path, lines):
    (tmp_path / "proxy.log").write_text("".join(lines), encoding="utf-8")
    return _module().collect(tmp_path, SINCE, UNTIL)


def test_class_and_reason_are_counted_together(tmp_path):
    result = _run(tmp_path, [
        _recorded(1, "genuine", "no_progress_watchdog"),
        _recorded(2, "genuine", "no_progress_watchdog"),
        _recorded(3, "starved", "prefill_eta_exceeded"),
    ])

    assert result["abandonments"] == 3
    assert result["starved"] == 1


def test_a_record_bearing_reason_is_reachable(tmp_path):
    result = _run(tmp_path, [_recorded(1, "genuine", "no_progress_watchdog")])
    row = result["rows"][0]

    assert row["starved_reachable"] is True
    assert "passes a dispatch record" in row["why"]


def test_a_record_absent_reason_is_not_reachable(tmp_path):
    """The orphan sweep passes no record, so it can never be starved."""
    result = _run(tmp_path, [_recorded(1, "genuine", "orphan_cleanup")])
    row = result["rows"][0]

    assert row["starved_reachable"] is False
    assert "always conservative" in row["why"]


def test_only_unreachable_reasons_make_the_zero_vacuous(tmp_path):
    result = _run(tmp_path, [_recorded(1, "genuine", "orphan_cleanup")])
    sentence = _module().verdict(result)

    assert "vacuous" in sentence
    assert "must not be closed" in sentence


def test_a_reachable_reason_makes_the_zero_unproven_not_vacuous(tmp_path):
    result = _run(tmp_path, [_recorded(1, "genuine", "no_progress_watchdog")])
    sentence = _module().verdict(result)

    assert "unproven but reachable" in sentence
    assert "not as verified" in sentence


def test_a_starved_firing_makes_the_zero_a_real_measurement(tmp_path):
    result = _run(tmp_path, [_recorded(1, "starved", "prefill_eta_exceeded")])
    sentence = _module().verdict(result)

    assert "reachable and fired" in sentence


def test_sessions_are_counted_per_class_reason(tmp_path):
    result = _run(tmp_path, [
        _recorded(1, "genuine", "no_progress_watchdog", session="a"),
        _recorded(2, "genuine", "no_progress_watchdog", session="a"),
        _recorded(3, "genuine", "no_progress_watchdog", session="b"),
    ])

    assert result["rows"][0]["count"] == 3
    assert result["rows"][0]["sessions"] == 2


def test_drain_refusal_classes_are_reported_separately(tmp_path):
    result = _run(tmp_path, [_drain(5, "genuine")])

    assert result["drain_refusal_classes"] == {"genuine": 1}


def test_an_empty_window_says_unmeasured(tmp_path):
    result = _run(tmp_path, [])

    assert "unmeasured" in _module().verdict(result)
