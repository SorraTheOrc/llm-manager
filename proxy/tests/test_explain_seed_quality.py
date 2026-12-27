"""Seed-quality diagnosis: writer, prefix, or arithmetic (LP-0MXKOYZ6R0064VVF).

The analyser exists because one number cannot tell three causes apart, and
because a seed event count is **not** a population statistic: one session with an
unpaired snapshot re-logs ``missing_sidecar`` on every request.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "explain_seed_quality.py"

SINCE = dt.datetime(2026, 12, 12, 12, 0, 0)
UNTIL = dt.datetime(2026, 12, 12, 13, 0, 0)


def _seed(minute, session, outcome, ratio=None):
    extra = f" cached_ratio={ratio:.2f}" if ratio is not None else ""
    return (
        f"2026-12-12 12:{minute:02d}:00,000 - INFO - slot_ratio_seed "
        f"outcome={outcome} session={session} model=Qwen{extra}\n"
    )


def _routing(minute, est):
    return (
        f"2026-12-12 12:{minute:02d}:00,000 - INFO - routing_check model=Qwen "
        f"estimated_tokens={est} session=s1 cached_ratio=0.0\n"
    )


def _writer(minute, kind):
    return f"2026-12-12 12:{minute:02d}:00,000 - INFO - {kind} session=s1\n"


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("seed_quality", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _run(tmp_path, lines):
    (tmp_path / "proxy.log").write_text("".join(lines), encoding="utf-8")
    return _module().collect(tmp_path, SINCE, UNTIL)


def test_outcomes_and_found_rate(tmp_path):
    result = _run(tmp_path, [
        _seed(1, "s1", "found", 0.9),
        _seed(2, "s2", "missing_sidecar"),
        _seed(3, "s3", "missing_snapshot"),
    ])

    assert result["seeds"] == 3
    assert result["found"] == 1
    assert result["found_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert result["outcomes"]["missing_sidecar"] == 1


def test_event_counts_are_not_session_counts(tmp_path):
    """One unpaired session re-logs on every request — the item's core lesson."""
    lines = [_seed(i, "s1", "missing_sidecar") for i in range(1, 21)]
    lines.append(_seed(25, "s2", "found", 0.8))
    result = _run(tmp_path, lines)

    assert result["seeds"] == 21
    assert result["sessions_by_outcome"]["missing_sidecar"] == 1
    assert result["sessions_by_outcome"]["found"] == 1


def test_first_and_later_dispatch_are_separated(tmp_path):
    """A session's first dispatch can never be seeded."""
    result = _run(tmp_path, [
        _seed(1, "s1", "missing_snapshot"),
        _seed(2, "s1", "found", 0.9),
    ])

    assert result["first_dispatch"]["seeds"] == 1
    assert result["first_dispatch"]["found"] == 0
    assert result["later_dispatch"]["found"] == 1


def test_writer_cause_when_snapshots_lack_sidecars(tmp_path):
    lines = [_seed(i, f"s{i}", "missing_sidecar") for i in range(1, 6)]
    lines.append(_writer(10, "slot_save success"))
    result = _run(tmp_path, lines)
    diagnosis = _module().diagnose(result)

    assert diagnosis["cause"] == "writer"
    assert "distinct session" in diagnosis["detail"]


def test_arithmetic_cause_when_the_prompt_grows(tmp_path):
    """Same credit, bigger prompt: the ratio falls with nothing wrong."""
    # The same ~18k cached prefix: 0.30 at 60k tokens, 0.90 at 20k tokens, so the
    # ratio falls 3x while the prompt grows 3x — arithmetic, by construction.
    now = _run(tmp_path, [_seed(1, "s1", "found", 0.30), _routing(2, 60_000)])
    # A prior window with the same credit ratio but half the prompt size.
    prior = {
        "ratio_p50": 0.9,
        "estimated_tokens_p50": 20_000,
        "seeds": 10,
        "outcomes": {"found": 10},
        "writer": {},
        "sessions_by_outcome": {},
    }
    diagnosis = _module().diagnose(now, prior)

    assert diagnosis["cause"] == "arithmetic"
    assert "bigger prompt" in diagnosis["detail"]


def test_prefix_cause_when_failures_are_not_sidecar_related(tmp_path):
    result = _run(tmp_path, [_seed(1, "s1", "prefix_mismatch")])
    diagnosis = _module().diagnose(result)

    assert diagnosis["cause"] == "prefix"


def test_cold_start_is_reported_but_not_used_as_the_whole_explanation(tmp_path):
    result = _run(tmp_path, [
        _seed(1, "s1", "missing_snapshot"),
        _seed(2, "s1", "found", 0.9),
        _seed(3, "s1", "found", 0.9),
    ])
    diagnosis = _module().diagnose(result)
    sentence = _module().verdict(result, diagnosis)

    assert diagnosis["cold_start_effect"] is True
    assert "does not explain" in sentence


def test_markdown_reports_both_counts(tmp_path):
    lines = [_seed(i, "s1", "missing_sidecar") for i in range(1, 4)]
    result = _run(tmp_path, lines)
    text = _module().render_markdown(result, _module().diagnose(result))

    assert "distinct sessions" in text
    assert "estimated_tokens_p50" not in text  # rendered as prose, not a key
    assert "the divisor of every credit" in text
