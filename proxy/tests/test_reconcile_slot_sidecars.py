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


def _written(minute: int) -> str:
    return (
        f"2026-12-12 18:{minute:02d}:01,000 - INFO - slot_sidecar_written "
        f"source=router session=herdr-1 slot=0 cached_tokens=900\n"
    )


def test_a_written_sidecar_reconciles_the_logged_save(tmp_path):
    """AC2: a save with a sidecar write outcome is accounted, remainder zero."""
    cache = tmp_path / "cache"
    cache.mkdir()
    _touch(cache / "slot_herdr-1.bin", dt.datetime(2026, 12, 12, 18, 30))
    _touch(cache / "slot_herdr-1.bin.ratio.json", dt.datetime(2026, 12, 12, 18, 30))
    log = _log(tmp_path, [_save(30), _written(30)])

    result = _module().collect(log.parent, cache, SINCE, UNTIL)

    assert result["sidecar_writes_logged"] == 1
    assert result["saves_accounted"] == 1
    assert result["saves_unreconciled"] == 0


def test_a_save_with_no_outcome_is_unreconciled(tmp_path):
    """AC2: a successful save with neither write nor skip/failure is a gap."""
    cache = tmp_path / "cache"
    cache.mkdir()
    _touch(cache / "slot_herdr-1.bin", dt.datetime(2026, 12, 12, 18, 30))
    log = _log(tmp_path, [_save(30)])

    result = _module().collect(log.parent, cache, SINCE, UNTIL)

    assert result["saves_accounted"] == 0
    assert result["saves_unreconciled"] == 1
    assert "unreconciled" in _module().verdict(result)


def test_a_router_skip_accounts_for_the_save(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _touch(cache / "slot_herdr-1.bin", dt.datetime(2026, 12, 12, 18, 30))
    log = _log(tmp_path, [
        _save(30),
        "2026-12-12 18:30:01,000 - INFO - slot_sidecar_write_skipped "
        "reason=no_current_model source=router session=herdr-1 slot=0\n",
    ])

    result = _module().collect(log.parent, cache, SINCE, UNTIL)

    assert result["router_skips_logged"] == 1
    assert result["saves_accounted"] == 1
    assert result["saves_unreconciled"] == 0


def test_unpaired_share_is_reported_by_session_as_well_as_event(tmp_path):
    """AC4: the same share in event and session units."""
    cache = tmp_path / "cache"
    cache.mkdir()
    _touch(cache / "slot_session-a.bin", dt.datetime(2026, 12, 12, 18, 10))
    _touch(cache / "slot_session-a.bin.ratio.json", dt.datetime(2026, 12, 12, 18, 10))
    _touch(cache / "slot_session-a.bin", dt.datetime(2026, 12, 12, 18, 20))
    _touch(cache / "slot_session-a.bin.ratio.json", dt.datetime(2026, 12, 12, 18, 20))
    _touch(cache / "slot_session-b.bin", dt.datetime(2026, 12, 12, 18, 30))
    log = _log(tmp_path, [_save(30)])

    result = _module().collect(log.parent, cache, SINCE, UNTIL)

    assert result["snapshots_in_window"] == 2
    assert result["unpaired_in_window"] == 1
    assert result["sessions_in_window"] == 2
    assert result["unpaired_sessions_in_window"] == 1
    assert result["unpaired_event_share"] == 0.5
    assert result["unpaired_session_share"] == 0.5


def _router_srv(model="Qwen3", logger=None):
    import logging
    from unittest.mock import AsyncMock, MagicMock

    srv = MagicMock()
    srv.current_model = model
    srv.logger = logger or logging.getLogger("llama-proxy.router-test")
    sm = MagicMock()
    sm.set_restore_confirmed = AsyncMock()
    sm.update_messages = AsyncMock()
    sm.get = AsyncMock(return_value=None)
    srv.session_manager = sm
    return srv


def _run_router_save(tmp_path, monkeypatch, *, session_id, model):
    import asyncio
    import json
    import logging
    from unittest.mock import MagicMock

    import proxy.router as router

    messages = [
        {"role": "system", "content": "You are a helpful agent."},
        {"role": "user", "content": "hi"},
    ]
    cache = tmp_path / "slot-cache"
    cache.mkdir(parents=True, exist_ok=True)
    filename = cache / f"slot_{session_id}.bin"
    filename.write_bytes(b"KV")

    async def _fake_save(*_args, **_kwargs):
        return True

    monkeypatch.setattr(router, "_save_slot_snapshot", _fake_save, raising=False)
    monkeypatch.setattr(
        router, "_detect_restore_signal_from_llama_log", lambda *a, **k: False
    )
    body = {
        "choices": [{"message": {"role": "assistant", "content": "hi"}}],
        "usage": {
            "prompt_tokens": 90_000,
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 30_000},
        },
    }
    response = MagicMock()
    response.content = json.dumps(body).encode("utf-8")
    response.headers = {}
    srv = _router_srv(
        model=model, logger=logging.getLogger("llama-proxy.router-test")
    )
    asyncio.run(
        router._update_session_and_slot(
            srv,
            session_id,
            {"messages": messages},
            False,
            [],
            len(messages),
            response,
            llama_port=8080,
            slot_id=0,
            slot_filename=str(filename),
            slot_timeout=3.0,
            slot_model_payload="Qwen3",
            slot_enabled=True,
            upstream_status=200,
        )
    )
    return filename


def test_router_save_with_session_and_model_writes_sidecar(tmp_path, monkeypatch, caplog):
    """AC5: a slot save with a session and a model pairs its sidecar."""
    import logging

    from proxy.slot_cache_ratio import read_slot_ratio_sidecar, sidecar_path

    caplog.set_level(logging.INFO, logger="llama-proxy.router-test")
    filename = _run_router_save(
        tmp_path, monkeypatch, session_id="router-save-session", model="Qwen3"
    )

    assert sidecar_path(filename).exists()
    assert read_slot_ratio_sidecar(filename) is not None
    assert "slot_sidecar_written source=router" in caplog.text


def test_router_save_without_current_model_logs_reason_and_no_sidecar(
    tmp_path, monkeypatch, caplog
):
    """AC5: a save with no current model logs the skip reason, not silence."""
    import logging

    from proxy.slot_cache_ratio import sidecar_path

    caplog.set_level(logging.INFO, logger="llama-proxy.router-test")
    filename = _run_router_save(
        tmp_path, monkeypatch, session_id="router-save-session", model=None
    )

    assert not sidecar_path(filename).exists()
    assert "slot_sidecar_write_skipped reason=no_current_model" in caplog.text
    assert "source=router" in caplog.text
