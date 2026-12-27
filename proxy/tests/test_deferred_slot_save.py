"""A snapshot skipped because the pool was busy is kept, not dropped.

LP-0MXMI4T8N006NR8B AC2. Measured 2026-12-14: **276** `slot persistence skipped
reason=slot_busy` events, and because snapshots are written only on eviction a
returning session's snapshot covered a median **12 %** of its prompt — which caps
every credit the residency work can grant.

A skip must therefore defer the intent: retry it on the next idle window, or drop
it with a *named* reason so an uncaptured snapshot is counted rather than silently
lost.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import session as session_mod  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    session_mod.clear_deferred_slot_saves()
    yield
    session_mod.clear_deferred_slot_saves()


def _config(tmp_path: Path) -> dict:
    return {
        "session_slot_save_path": str(tmp_path / "slots"),
        "session_slot_pool_size": 2,
        "session_slot_timeout_seconds": 3.0,
        "session_slot_deferred_save_ttl_seconds": 600,
    }


# ---------------------------------------------------------------------------
# Recording a deferral
# ---------------------------------------------------------------------------


def test_a_busy_skip_records_a_deferral(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy")
    config = _config(tmp_path)

    assert session_mod.record_deferred_slot_save(
        "sess-a", 0, estimated_tokens=30_000, server_config=config
    )

    pending = session_mod.pending_deferred_slot_saves()
    assert len(pending) == 1
    assert pending[0]["session_id"] == "sess-a"
    assert pending[0]["slot_id"] == 0
    assert "slot_persistence_deferred session=sess-a slot=0" in caplog.text
    assert "ttl_s=600" in caplog.text


def test_recording_needs_a_session_and_a_slot():
    assert session_mod.record_deferred_slot_save(None, 0) is False
    assert session_mod.record_deferred_slot_save("sess-a", None) is False


def test_a_second_skip_replaces_the_first(tmp_path):
    """One pending save per session: the latest snapshot is the useful one."""
    config = _config(tmp_path)
    session_mod.record_deferred_slot_save("sess-a", 0, estimated_tokens=1_000, server_config=config)
    session_mod.record_deferred_slot_save("sess-a", 0, estimated_tokens=2_000, server_config=config)

    pending = session_mod.pending_deferred_slot_saves()
    assert len(pending) == 1
    assert pending[0]["estimated_tokens"] == 2_000


# ---------------------------------------------------------------------------
# Completing or abandoning it
# ---------------------------------------------------------------------------


def _run(coro):
    return asyncio.run(coro)


def test_an_idle_pool_completes_the_deferred_save(tmp_path, monkeypatch, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy")
    config = _config(tmp_path)
    calls = []

    async def _fake_save(port, slot_id, filename, timeout, *, model=None, endpoint=None,
                         source=None, session_id=None):
        calls.append((slot_id, filename, source, session_id))
        return True

    monkeypatch.setattr(session_mod, "_save_slot_snapshot", _fake_save)
    monkeypatch.setattr(
        session_mod, "_slot_busy_state_snapshot", lambda slot_id, exclude_session=None: {"active_sessions": 0}
    )
    session_mod.record_deferred_slot_save("sess-a", 0, estimated_tokens=1_000, server_config=config)

    report = _run(session_mod.flush_deferred_slot_saves(config))

    assert report["completed"] == 1
    assert calls and calls[0][2] == "deferred" and calls[0][3] == "sess-a"
    assert "slot_persistence_deferred_completed session=sess-a slot=0" in caplog.text
    assert session_mod.pending_deferred_slot_saves() == []


def test_a_still_busy_pool_keeps_the_deferral(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setattr(
        session_mod, "_slot_busy_state_snapshot", lambda slot_id, exclude_session=None: {"active_sessions": 1}
    )
    session_mod.record_deferred_slot_save("sess-a", 0, server_config=config)

    report = _run(session_mod.flush_deferred_slot_saves(config))

    assert report["pending"] == 1
    assert len(session_mod.pending_deferred_slot_saves()) == 1


def test_an_expired_deferral_is_abandoned_by_name(tmp_path, monkeypatch, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy")
    config = _config(tmp_path)
    session_mod.record_deferred_slot_save("sess-a", 0, server_config=config, now=1_000.0)

    report = _run(session_mod.flush_deferred_slot_saves(config, now=10_000.0))

    assert report["abandoned"] == 1
    assert "slot_persistence_deferred_abandoned session=sess-a slot=0 reason=ttl" in caplog.text
    assert session_mod.pending_deferred_slot_saves() == []


def test_a_deferral_from_another_store_is_not_written(tmp_path, monkeypatch, caplog):
    """A pending save belongs to the directory it was skipped in — never another."""
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy")
    other = tmp_path / "other"
    session_mod.record_deferred_slot_save(
        "sess-a", 0, server_config={"session_slot_save_path": str(other)}
    )
    calls = []

    async def _fake_save(*a, session_id=None, **k):
        calls.append(session_id)
        return True

    monkeypatch.setattr(session_mod, "_save_slot_snapshot", _fake_save)
    monkeypatch.setattr(
        session_mod, "_slot_busy_state_snapshot", lambda slot_id, exclude_session=None: {"active_sessions": 0}
    )

    report = _run(session_mod.flush_deferred_slot_saves(_config(tmp_path)))

    assert calls == []
    assert report["abandoned"] == 1
    assert "reason=store_changed" in caplog.text


def test_the_ttl_falls_back_to_the_documented_default():
    assert (
        session_mod._deferred_save_ttl(None)
        == session_mod.DEFAULT_DEFERRED_SAVE_TTL_SECONDS
    )
    assert session_mod._deferred_save_ttl({"session_slot_deferred_save_ttl_seconds": "x"}) == (
        session_mod.DEFAULT_DEFERRED_SAVE_TTL_SECONDS
    )


def test_a_lend_saves_the_idle_owner_snapshot_first(monkeypatch):
    """AC1/AC4(a): the bound owner's snapshot is saved before the lend returns."""
    import asyncio

    from proxy import session as session_mod

    calls = []

    async def fake_save(session_id, server_config, *, endpoint=None, reason="eviction", plan=None):
        calls.append((session_id, reason))
        return {"saved": True, "reason": reason}

    monkeypatch.setattr(session_mod, "save_evicted_session_snapshot", fake_save)
    monkeypatch.setattr(session_mod, "_slot_owners", {("", 0): "owner-sess"}, raising=False)

    reports = asyncio.run(session_mod.save_idle_lease_owners_before_lend({}))

    assert calls == [("owner-sess", "idle_lease_lend")]
    assert reports and reports[0]["saved"] is True


@pytest.mark.asyncio
async def test_the_lend_saves_before_returning_the_admit(monkeypatch):
    """AC4(a): _maybe_admit_idle_lease_reuse invokes the owner save before returning."""
    from types import SimpleNamespace

    from proxy import provider
    from proxy import session as session_mod

    order = []

    async def fake_save(cfg, endpoint=None):
        order.append("save")
        return [{"saved": True}]

    class _Est:
        async def get(self):
            return 5000

    monkeypatch.setattr(session_mod, "save_idle_lease_owners_before_lend", fake_save)
    monkeypatch.setattr(provider, "_local_idle_lease_reuse_enabled", lambda cfg: True)
    monkeypatch.setattr(provider, "_local_concurrency_info", lambda *a, **k: (1, {}))
    monkeypatch.setattr(
        provider, "_idle_admission_budget_verdict",
        lambda *a, **k: SimpleNamespace(admit=True),
    )
    res = await provider._maybe_admit_idle_lease_reuse(
        {}, {"name": "local", "llama_model": "Qwen"}, endpoint="ep",
        session_id="newcomer", cur_local=3, max_local=2,
        routing_estimate=_Est(), body_json={}, server_config={},
    )
    assert res is not None
    assert order == ["save"]
