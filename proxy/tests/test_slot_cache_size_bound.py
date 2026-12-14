"""The snapshot cache must actually be bounded inside a day.

LP-0MXNUG9KZ004HSJ7. Measured 2026-12-14: `/home/rgardler/projects/llm/slot-cache`
held **141 GiB across 160 files, every one younger than a day** — so the 20 GB
``--max-size-gb`` cap could never bind: the size rule skipped everything younger
than ``--min-age-days 1``, and a day's writes are now 141 GiB (the completion-save
path multiplies write volume).

Under **size pressure** only a short in-flight window is protected
(``--protect-minutes``, default 10) so an in-flight save is never swept; the
day-long protection still governs the age and orphan-sidecar rules.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "cleanup-slot-cache.sh"

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="cleanup-slot-cache.sh not present"
)


def _slot(directory: Path, name: str, age_seconds: float, size_mb: int = 1) -> Path:
    path = directory / name
    path.write_bytes(b"x" * (size_mb * 1024 * 1024))
    stamp = time.time() - age_seconds
    os.utime(path, (stamp, stamp))
    return path


def _run(directory: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), "--path", str(directory), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_a_size_cap_binds_within_the_day(tmp_path):
    """Five sub-day snapshots and a cap below them: the cap must be enforced."""
    for i in range(5):
        _slot(tmp_path, f"slot_old{i}.bin", age_seconds=(i + 1) * 3600)

    result = _run(tmp_path, "--max-size-gb", "0.003", "--protect-minutes", "10")

    assert result.returncode == 0, result.stderr
    remaining = sorted(p.name for p in tmp_path.glob("slot_*.bin"))
    assert len(remaining) <= 3, f"cap not enforced: {remaining}"


def test_an_in_flight_save_is_protected(tmp_path):
    """A snapshot written moments ago must survive the size rule."""
    for i in range(4):
        _slot(tmp_path, f"slot_old{i}.bin", age_seconds=(i + 1) * 3600)
    _slot(tmp_path, "slot_fresh.bin", age_seconds=30)

    result = _run(tmp_path, "--max-size-gb", "0", "--protect-minutes", "10")

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "slot_fresh.bin").exists(), (
        "the in-flight guard must protect a snapshot written within "
        "--protect-minutes"
    )
    assert not (tmp_path / "slot_old0.bin").exists(), "older snapshots must go"


def test_the_sidecar_is_deleted_with_its_snapshot(tmp_path):
    """A deletion must take the sidecar pair — an orphan sidecar is a leak."""
    old = _slot(tmp_path, "slot_a.bin", age_seconds=7200)
    sidecar = tmp_path / ("slot_a.bin.ratio.json")
    sidecar.write_text("{}", encoding="utf-8")
    stamp = time.time() - 7200
    os.utime(sidecar, (stamp, stamp))

    result = _run(tmp_path, "--max-size-gb", "0", "--protect-minutes", "10")

    assert result.returncode == 0, result.stderr
    assert not old.exists()
    assert not sidecar.exists(), "the sidecar must be removed with its snapshot"


def test_the_default_protection_is_minutes_not_a_day():
    """The default must be the short in-flight window, not --min-age-days."""
    text = SCRIPT.read_text(encoding="utf-8")
    assert "PROTECT_MINUTES=10" in text
