"""A sidecar must never outlive its snapshot (LP-0MX6995CP004YE7G).

The race: llama-server writes the `.bin`, the proxy writes the `.ratio.json` about
a second later (after the save response), and a retire landing inside that gap
deletes the snapshot and leaves the sidecar behind — an orphan that can only ever
seed as `missing_snapshot`.

The writer now refuses to create one, and removes one it created if the snapshot
disappeared during the write.
"""

from __future__ import annotations

import pytest

from proxy import slot_cache_ratio


def _snapshot(tmp_path, name="slot_race.bin"):
    path = tmp_path / name
    path.write_bytes(b"x" * 64)
    return path


def _write(path, **over):
    kwargs = dict(
        session_id="sess-1",
        model="Qwen",
        cached_tokens=1000,
        prompt_tokens=1000,
        messages=[{"role": "user", "content": "hi"}],
    )
    kwargs.update(over)
    return slot_cache_ratio.write_slot_ratio_sidecar(path, **kwargs)


def test_a_live_snapshot_gets_its_sidecar(tmp_path):
    path = _snapshot(tmp_path)

    assert _write(path) is True
    assert slot_cache_ratio.sidecar_path(path).exists()


def test_a_retired_snapshot_gets_no_sidecar(tmp_path):
    """The retire landed before the write: no orphan is created."""
    path = _snapshot(tmp_path)
    path.unlink()

    assert _write(path) is False
    assert not slot_cache_ratio.sidecar_path(path).exists()


def test_a_retire_during_the_write_leaves_no_orphan(tmp_path, monkeypatch):
    """The retire landed *inside* the atomic replace."""
    path = _snapshot(tmp_path)
    real_replace = type(slot_cache_ratio.sidecar_path(path)).replace

    def _replace_then_retire(self, target):
        real_replace(self, target)
        path.unlink(missing_ok=True)  # the snapshot disappears mid-write

    monkeypatch.setattr(type(slot_cache_ratio.sidecar_path(path)), "replace", _replace_then_retire)

    assert _write(path) is False
    assert not slot_cache_ratio.sidecar_path(path).exists()


def test_the_skip_is_logged(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    path = _snapshot(tmp_path)
    path.unlink()
    _write(path)

    assert "slot_sidecar_write_skipped" in caplog.text
    assert "reason=snapshot_absent" in caplog.text


def test_the_orphan_removal_is_logged(tmp_path, monkeypatch, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    path = _snapshot(tmp_path)
    real_replace = type(slot_cache_ratio.sidecar_path(path)).replace

    def _replace_then_retire(self, target):
        real_replace(self, target)
        path.unlink(missing_ok=True)

    monkeypatch.setattr(type(slot_cache_ratio.sidecar_path(path)), "replace", _replace_then_retire)
    _write(path)

    assert "slot_sidecar_orphaned_removed" in caplog.text


def test_the_retire_helper_still_removes_the_pair(tmp_path):
    """No regression: retiring a live pair removes both files."""
    from proxy import session as session_mod

    path = _snapshot(tmp_path)
    assert _write(path) is True
    session_mod._retire_slot_snapshot(path)

    assert not path.exists()
    assert not slot_cache_ratio.sidecar_path(path).exists()
