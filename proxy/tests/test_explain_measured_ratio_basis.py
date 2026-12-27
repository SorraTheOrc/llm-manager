"""Measured-basis explanation (LP-0MXKFVX4G007H15F).

The tool must not blame the wrong link in the chain. Its first version looked for
an event literally named `prompt_progress`, found none, and concluded llama-server
was emitting no progress — while 29 captures were sitting in the same log under
`prefill_progress_measured`. These tests pin the vocabulary and the first-vs-later
distinction that decides whether a non-measured dispatch is a defect.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "explain_measured_ratio_basis.py"

SINCE = dt.datetime(2026, 12, 12, 10, 0, 0)
UNTIL = dt.datetime(2026, 12, 12, 14, 0, 0)


def _line(minute, body):
    return f"2026-12-12 10:{minute:02d}:00,000 - INFO - {body}\n"


def _dispatch(minute, session, basis, ratio=0.0):
    return _line(
        minute,
        f"dispatch_first_byte_ms=100.0 cached_ratio={ratio} "
        f"cache_ratio_basis={basis} session={session} model=Qwen",
    )


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("explain_basis", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _run(tmp_path, lines):
    (tmp_path / "proxy.log").write_text("".join(lines), encoding="utf-8")
    return _module().collect(tmp_path, SINCE, UNTIL)


def test_basis_counts_are_reported(tmp_path):
    result = _run(tmp_path, [
        _dispatch(1, "s1", "measured", 0.9),
        _dispatch(2, "s2", "predicted"),
        _dispatch(3, "s3", "unavailable"),
    ])

    assert set(result["by_basis"]) == {"measured", "predicted", "unavailable"}
    assert sum(result["by_basis"].values()) == 3
    assert result["measured_share"] == pytest.approx(1 / 3, abs=1e-3)


def test_progress_captures_are_counted_under_their_real_event_name(tmp_path):
    """`prefill_progress_measured` is the capture note; `prompt_progress` is not."""
    result = _run(tmp_path, [
        _line(1, "prefill_progress_measured session=s1 prompt_n=10"),
        _dispatch(2, "s1", "measured", 0.8),
    ])

    assert result["prefill_progress_measured"] == 1


def test_unobservable_progress_is_counted(tmp_path):
    result = _run(tmp_path, [_line(1, "prefill_progress_unobservable session=s1")])

    assert result["prefill_progress_unobservable"] == 1


def test_first_dispatch_is_separated_from_later_ones(tmp_path):
    """A session's first dispatch cannot be measured; later ones should be."""
    result = _run(tmp_path, [
        _dispatch(1, "s1", "unavailable"),
        _dispatch(2, "s1", "predicted"),
        _dispatch(3, "s1", "predicted"),
    ])

    assert result["first_dispatch_by_session"] == {"unavailable": 1}
    assert result["later_dispatches_by_basis"] == {"predicted": 2}


def test_lost_measurement_is_named_as_the_dominant_cause(tmp_path):
    result = _run(tmp_path, [
        _dispatch(1, "s1", "unavailable"),
        _dispatch(2, "s1", "predicted"),
        _dispatch(3, "s1", "predicted"),
        _dispatch(4, "s2", "unavailable"),
        _dispatch(5, "s2", "predicted"),
    ])
    line = _module().verdict(result)

    assert "lost a measurement" in line
    assert "FIRST" not in line


def test_first_dispatch_only_is_called_legitimate(tmp_path):
    result = _run(tmp_path, [_dispatch(1, "s1", "unavailable"), _dispatch(2, "s2", "unavailable")])
    line = _module().verdict(result)

    assert "legitimate" in line


def test_a_healthy_window_says_so(tmp_path):
    result = _run(tmp_path, [
        _dispatch(1, "s1", "measured", 0.9),
        _dispatch(2, "s1", "measured", 0.9),
    ])

    assert "healthy" in _module().verdict(result)
