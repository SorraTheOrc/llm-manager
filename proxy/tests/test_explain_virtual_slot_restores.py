"""Virtual-slot restore outcomes, and the band they should move.

LP-0MXPCR9020036LPY, validating LP-0MXNUGC3H006THEC.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "explain_virtual_slot_restores.py"
SINCE = dt.datetime(2026, 12, 15, 16, 0, 0)
UNTIL = dt.datetime(2026, 12, 15, 23, 0, 0)


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("vsr", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _line(minute: int, text: str) -> str:
    return f"2026-12-15 17:{minute:02d}:00,000 - INFO - {text}\n"


def _run(tmp_path, lines):
    (tmp_path / "proxy.log").write_text("".join(lines), encoding="utf-8")
    return _module().collect(tmp_path, SINCE, UNTIL)


def test_the_outcome_split_and_hit_rate_are_over_attempts(tmp_path):
    result = _run(tmp_path, [
        _line(1, "slot_restore success session=s1 slot=0"),
        _line(2, "slot_restore success session=s1 slot=0"),
        _line(3, "slot_restore_invalidated session=s2 slot=slot_s2.bin measured_ratio=0.000"),
        _line(4, "slot_restore_skipped session=s3 slot=x reason=below_break_even predicted_ratio=0.010"),
    ])

    assert result["attempts"] == 4
    assert result["outcomes"] == {"success": 2, "invalidated": 1, "skipped": 1}
    assert result["hit_rate"] == 0.5
    assert result["skipped_reasons"] == {"below_break_even": 1}


def test_sessions_are_counted_distinctly(tmp_path):
    result = _run(tmp_path, [
        _line(1, "slot_restore success session=s1 slot=0"),
        _line(2, "slot_restore success session=s1 slot=0"),
        _line(3, "slot_restore success session=s2 slot=0"),
    ])

    assert result["sessions"] == 2
    assert result["success_sessions"] == 2


def test_zero_attempts_reads_na_not_zero_percent(tmp_path):
    result = _run(tmp_path, [_line(1, "lease_released session=s1 reason=virtual_slot_turn_end")])

    assert result["attempts"] == 0
    assert result["hit_rate"] is None
    assert "n/a" in _module().render(result)


def test_the_band_table_uses_decisions_and_the_admit_verdict(tmp_path):
    result = _run(tmp_path, [
        _line(1, "routing_resident_prefix decision=admit estimated_tokens=40000 session=s1 residency_source=measured measurement=measured"),
        _line(2, "routing_resident_prefix decision=resident_prefix_insufficient estimated_tokens=40000 session=s2 residency_source=measured measurement=measured"),
        _line(3, "routing_resident_prefix decision=admit estimated_tokens=80000 session=s3 residency_source=measured measurement=measured"),
    ])

    assert result["local_share"]["34-64k"]["share"] == 0.5
    assert result["local_share"]["64-128k"]["share"] == 1.0


def test_turn_end_releases_are_counted(tmp_path):
    result = _run(tmp_path, [
        _line(1, "lease_released session=s1 reason=virtual_slot_turn_end"),
        _line(2, "lease_released session=s2 reason=prefill_eta_exceeded"),
    ])

    assert result["virtual_slot_turn_ends"] == 1
