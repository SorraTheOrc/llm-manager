"""Classifying which writer produced a snapshot (LP-0MXKZ90O3006FP1I).

The choice between "proxy becomes the only writer" and "adopt what the engine
wrote" depends on the size of each population, so the classification has to be
evidence-based and honest about what it cannot attribute.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "classify_snapshot_writers.py"

SINCE = dt.datetime(2026, 12, 12, 20, 0, 0)
UNTIL = dt.datetime(2026, 12, 12, 23, 0, 0)


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("classify_writers", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _bin(cache: Path, session: str, when: dt.datetime, sidecar: bool = False) -> Path:
    path = cache / f"slot_{session}.bin"
    path.write_bytes(b"x" * 16)
    stamp = when.timestamp()
    os.utime(path, (stamp, stamp))
    if sidecar:
        side = cache / (path.name + ".ratio.json")
        side.write_text("{}", encoding="utf-8")
    return path


def _log(tmp_path: Path, lines: list[str]) -> Path:
    log = tmp_path / "proxy.log"
    log.write_text("".join(lines), encoding="utf-8")
    return log


def _save(second: int, session: str, grammar: str = "success") -> str:
    if grammar == "success":
        body = f"slot_save success session={session} slot=0"
    else:
        body = f"slot_save session={session} slot=0 reason=tenancy_lease_expired saved=True source=eviction"
    return f"2026-12-12 21:00:{second:02d},000 - INFO - {body}\n"


def test_a_file_with_a_matching_save_line_is_proxy_saved(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _bin(cache, "sess-a", dt.datetime(2026, 12, 12, 21, 0, 5), sidecar=True)
    log = _log(tmp_path, [_save(4, "sess-a")])

    mod = _module()
    saves = mod.proxy_saves(log.parent, SINCE, UNTIL)
    result = mod.classify(cache, saves, SINCE, True)

    assert result["rows"][0]["class"] == "proxy_saved"


def test_both_save_grammars_count(tmp_path):
    """The eviction grammar must count as a proxy save too."""
    cache = tmp_path / "cache"
    cache.mkdir()
    _bin(cache, "sess-b", dt.datetime(2026, 12, 12, 21, 0, 5), sidecar=True)
    log = _log(tmp_path, [_save(4, "sess-b", grammar="eviction")])

    mod = _module()
    saves = mod.proxy_saves(log.parent, SINCE, UNTIL)
    result = mod.classify(cache, saves, SINCE, True)

    assert result["rows"][0]["class"] == "proxy_saved"


def test_a_failed_save_is_not_a_writer(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _bin(cache, "sess-c", dt.datetime(2026, 12, 12, 21, 0, 5))
    log = _log(tmp_path, [
        "2026-12-12 21:00:04,000 - INFO - slot_save failed slot=0 error=ReadTimeout session=sess-c\n"
    ])

    mod = _module()
    saves = mod.proxy_saves(log.parent, SINCE, UNTIL)
    result = mod.classify(cache, saves, SINCE, True)

    assert result["rows"][0]["class"] == "engine_checkpoint"


def test_a_file_without_a_save_and_no_engine_activity_is_unknown(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _bin(cache, "sess-d", dt.datetime(2026, 12, 12, 21, 0, 5))

    mod = _module()
    result = mod.classify(cache, [], SINCE, engine_activity=False)

    assert result["rows"][0]["class"] == "unknown"


def test_a_save_for_a_different_session_does_not_claim_the_file(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _bin(cache, "sess-e", dt.datetime(2026, 12, 12, 21, 0, 5))
    log = _log(tmp_path, [_save(4, "sess-other")])

    mod = _module()
    saves = mod.proxy_saves(log.parent, SINCE, UNTIL)
    result = mod.classify(cache, saves, SINCE, True)

    assert result["rows"][0]["class"] == "engine_checkpoint"


def test_files_older_than_the_window_are_ignored(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _bin(cache, "sess-old", dt.datetime(2026, 12, 11, 9, 0, 0))

    mod = _module()
    result = mod.classify(cache, [], SINCE, True)

    assert result["rows"] == []


def test_the_verdict_names_the_dominant_writer(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    for i in range(3):
        _bin(cache, f"s{i}", dt.datetime(2026, 12, 12, 21, 0, 5))
    mod = _module()
    summary = mod.summarise(mod.classify(cache, [], SINCE, engine_activity=True))

    assert "engine is the dominant writer" in mod.verdict(summary)


def test_the_verdict_flips_when_the_proxy_writes_most(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    for i in range(3):
        _bin(cache, f"s{i}", dt.datetime(2026, 12, 12, 21, 0, 5), sidecar=True)
    log = _log(tmp_path, [_save(4, f"s{i}") for i in range(3)])
    mod = _module()
    saves = mod.proxy_saves(log.parent, SINCE, UNTIL)
    summary = mod.summarise(mod.classify(cache, saves, SINCE, engine_activity=True))

    assert "proxy is the dominant writer" in mod.verdict(summary)


def test_pairing_is_reported_per_class(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _bin(cache, "p1", dt.datetime(2026, 12, 12, 21, 0, 5), sidecar=True)
    _bin(cache, "e1", dt.datetime(2026, 12, 12, 21, 0, 6))
    log = _log(tmp_path, [_save(4, "p1")])
    mod = _module()
    saves = mod.proxy_saves(log.parent, SINCE, UNTIL)
    summary = mod.summarise(mod.classify(cache, saves, SINCE, True))

    assert summary["paired_by_class"] == {"proxy_saved": 1}
    assert summary["snapshots"] == 2
