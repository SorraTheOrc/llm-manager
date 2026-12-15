"""Local stream ReadError attribution: the join must be reproducible.

LP-0MX5CN15F003KJUR AC1.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "explain_local_stream_readerror.py"
SINCE = dt.datetime(2026, 12, 15, 0, 0, 0)
UNTIL = dt.datetime(2026, 12, 15, 23, 59, 59)


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("lsr", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _line(minute: int, second: int, text: str) -> str:
    return f"2026-12-15 01:{minute:02d}:{second:02d},000 - INFO - {text}\n"


def _run(tmp_path, lines):
    (tmp_path / "proxy.log").write_text("".join(lines), encoding="utf-8")
    return _module().collect(tmp_path, SINCE, UNTIL)


def test_a_prefill_eta_release_is_classified_as_such(tmp_path):
    result = _run(tmp_path, [
        _line(1, 0, "lease_released session=s1 reason=prefill_eta_exceeded elapsed_s=42.8"),
        _line(1, 0, "Stream error session=s1 provider=local error=ReadError"),
    ])

    assert result["read_errors"] == 1
    assert result["classes"] == {"prefill_eta_exceeded": 1}
    assert result["median_gap_ms"] == 0.0


def test_a_tenancy_expiry_is_its_own_class(tmp_path):
    result = _run(tmp_path, [
        _line(2, 5, "lease_released session=s2 reason=tenancy_lease_expired"),
        _line(2, 5, "Stream error session=s2 provider=local error=ReadError"),
    ])

    assert result["classes"] == {"tenancy_lease_expired": 1}


def test_no_release_is_backend_only(tmp_path):
    result = _run(tmp_path, [
        _line(3, 0, "Stream error session=s3 provider=local error=ReadError"),
    ])

    assert result["classes"] == {"backend_only": 1}


def test_a_release_outside_the_window_is_not_borrowed(tmp_path):
    """A release 10 s earlier belongs to a previous turn, not this ReadError."""
    result = _run(tmp_path, [
        _line(4, 0, "lease_released session=s4 reason=prefill_eta_exceeded"),
        _line(4, 10, "Stream error session=s4 provider=local error=ReadError"),
    ])

    assert result["classes"] == {"backend_only": 1}


def test_another_sessions_release_never_matches(tmp_path):
    result = _run(tmp_path, [
        _line(5, 0, "lease_released session=other reason=prefill_eta_exceeded"),
        _line(5, 0, "Stream error session=s5 provider=local error=ReadError"),
    ])

    assert result["classes"] == {"backend_only": 1}


def test_the_share_is_over_local_turns_not_the_whole_log(tmp_path):
    result = _run(tmp_path, [
        _line(6, 0, "Stream finished session=s6 provider=local reason=stop"),
        _line(6, 1, "Stream finished session=s6 provider=local reason=stop"),
        _line(6, 2, "Stream finished session=s6 provider=local reason=stop"),
        _line(6, 3, "Stream finished session=s6 provider=local reason=stop"),
        _line(6, 4, "lease_released session=s6 reason=prefill_eta_exceeded"),
        _line(6, 4, "Stream error session=s6 provider=local error=ReadError"),
    ])

    assert result["local_turns"] == 4
    assert result["read_error_share"] == 0.25
