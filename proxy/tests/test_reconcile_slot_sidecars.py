"""Snapshot/sidecar reconciliation (LP-0MXKS3P0G005MDYM).

The first version of the analyser read every snapshot as unpaired because it
stored *bin* names in a set and tested membership against
``name + ".ratio.json"``. That is pinned here, along with the distinction the
item exists for: a cumulative disk ratio is history, only snapshots written
inside the window speak to the current writer.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "reconcile_slot_sidecars.py"

SINCE = dt.datetime(2026, 12, 12, 18, 0, 0)
UNTIL = dt.datetime(2026, 12, 12, 19, 0, 0)


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("reconcile", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _touch(path: Path, when: dt.datetime, size: int = 8) -> None:
    path.write_bytes(b"x" * size)
    stamp = when.timestamp()
    os.utime(path, (stamp, stamp))


def _log(tmp_path: Path, lines: list[str]) -> Path:
    log = tmp_path / "proxy.log"
    log.write_text("".join(lines), encoding="utf-8")
    return log


def _save(minute: int) -> str:
    return (
        f"2026-12-12 18:{minute:02d}:00,000 - INFO - slot_save success "
        f"session=herdr-1 slot=0\n"
    )


def test_a_paired_snapshot_is_counted_as_paired(tmp_path):
    """The bug: membership must be tested against bin names, not sidecar names."""
    cache = tmp_path / "cache"
    cache.mkdir()
    _touch(cache / "slot_a.bin", dt.datetime(2026, 12, 12, 18, 30))
    _touch(cache / "slot_a.bin.ratio.json", dt.datetime(2026, 12, 12, 18, 30))
    log = _log(tmp_path, [_save(30)])

    mod = _module()
    result = mod.collect(log.parent, cache, SINCE, UNTIL)

    assert result["snapshots_in_window"] == 1
    assert result["paired_in_window"] == 1
    assert result["unpaired_in_window"] == 0


def test_history_is_separated_from_the_window(tmp_path):
    """An old unpaired snapshot must not be read as a current defect."""
    cache = tmp_path / "cache"
    cache.mkdir()
    _touch(cache / "slot_old.bin", dt.datetime(2026, 12, 11, 4, 0))
    _touch(cache / "slot_new.bin", dt.datetime(2026, 12, 12, 18, 30))
    _touch(cache / "slot_new.bin.ratio.json", dt.datetime(2026, 12, 12, 18, 30))
    log = _log(tmp_path, [_save(30)])

    result = _module().collect(log.parent, cache, SINCE, UNTIL)

    assert result["older_unpaired"] == 1
    assert result["unpaired_in_window"] == 0
    # The healthy verdict must name the older files as the reason the disk ratio
    # looks worse than the writer, so the ratio is not quoted as a defect.
    assert "older file(s)" in _module().verdict(result)


def test_an_unexplained_remainder_is_named_as_such(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _touch(cache / "slot_x.bin", dt.datetime(2026, 12, 12, 18, 30))
    log = _log(tmp_path, [_save(30)])

    result = _module().collect(log.parent, cache, SINCE, UNTIL)
    sentence = _module().verdict(result)

    assert result["unpaired_in_window"] == 1
    assert "unexplained" in sentence


def test_a_logged_skip_explains_the_unpaired_snapshot(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _touch(cache / "slot_y.bin", dt.datetime(2026, 12, 12, 18, 30))
    log = _log(tmp_path, [
        _save(30),
        "2026-12-12 18:30:01,000 - INFO - slot_sidecar_write_skipped "
        "reason=no_current_model source=router session=herdr-1 slot=0\n",
    ])

    result = _module().collect(log.parent, cache, SINCE, UNTIL)

    assert result["skips_logged"] == {"no_current_model": 1}


def test_a_healthy_window_says_healthy(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    for i in range(5):
        _touch(cache / f"slot_{i}.bin", dt.datetime(2026, 12, 12, 18, 30))
        _touch(cache / f"slot_{i}.bin.ratio.json", dt.datetime(2026, 12, 12, 18, 30))
    log = _log(tmp_path, [_save(30)])

    result = _module().collect(log.parent, cache, SINCE, UNTIL)

    assert "healthy" in _module().verdict(result)


def test_router_logs_the_block_level_skip_reason():
    """The silent branch this item found must name its reason."""
    source = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()

    assert "no_session_id" in source
    assert "no_current_model" in source
