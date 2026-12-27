"""A served local turn refreshes the session's snapshot.

LP-0MXNI4MCY000Q1NL. Snapshots were written only on eviction, and by then the
recorded prefix was old: seed coverage (`stored_messages / incoming_messages`) had
a **p50 of 0.335** on 2026-12-14 (observed 9/66, 5/205, 20/77). Because a credit is
capped at its coverage, a third-size snapshot caps every residency credit at a
third — so the guard prices the rest of the prompt cold.

Writing after a served turn raises the coverage that everything else bounds.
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
    session_mod.clear_completion_save_state()
    session_mod.clear_deferred_slot_saves()
    yield
    session_mod.clear_completion_save_state()
    session_mod.clear_deferred_slot_saves()


def _config(tmp_path: Path, **extra) -> dict:
    cfg = {
        "session_slot_save_path": str(tmp_path / "slots"),
        "session_slot_pool_size": 2,
        "session_slot_timeout_seconds": 3.0,
        "session_slot_completion_save_min_interval_seconds": 60,
    }
    cfg.update(extra)
    return cfg


def _run(coro):
    return asyncio.run(coro)


def _stub(monkeypatch, *, saved=True, calls=None):
    async def _save(port, slot_id, filename, timeout, *, model=None, endpoint=None,
                    source=None, session_id=None):
        if calls is not None:
            calls.append((slot_id, source, session_id))
        return saved

    monkeypatch.setattr(session_mod, "_save_slot_snapshot", _save)


def _assign(monkeypatch, slot_id=0):
    monkeypatch.setattr(
        session_mod, "plan_eviction_snapshot", lambda *a, **k: (slot_id, "/tmp/x.bin", 3.0)
    )


# ---------------------------------------------------------------------------
# The happy path
# ---------------------------------------------------------------------------


def test_a_served_turn_saves_the_snapshot(tmp_path, monkeypatch, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy")
    calls = []
    _assign(monkeypatch)
    _stub(monkeypatch, calls=calls)

    report = _run(
        session_mod.save_slot_on_turn_completion("sess-a", _config(tmp_path))
    )

    assert report["saved"] is True
    assert report["reason"] == "completion"
    assert calls == [(0, "completion", "sess-a")]
    assert "slot_save session=sess-a slot=0 reason=turn_completion saved=True source=completion" in caplog.text


def test_the_save_carries_the_completion_source(tmp_path, monkeypatch):
    """The log must distinguish a completion save from an eviction save."""
    calls = []
    _assign(monkeypatch)
    _stub(monkeypatch, calls=calls)

    _run(session_mod.save_slot_on_turn_completion("sess-b", _config(tmp_path)))

    assert calls[0][1] == "completion"


# ---------------------------------------------------------------------------
# The gates that must still apply
# ---------------------------------------------------------------------------


def test_a_gated_plan_is_skipped_and_named(tmp_path, monkeypatch, caplog):
    """Busy / too large / breaker all surface as a gated plan — never a save."""
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy")
    monkeypatch.setattr(session_mod, "plan_eviction_snapshot", lambda *a, **k: None)
    calls = []
    _stub(monkeypatch, calls=calls)

    report = _run(session_mod.save_slot_on_turn_completion("sess-c", _config(tmp_path)))

    assert report["saved"] is False
    assert report["reason"] == "gated"
    assert calls == []
    assert "slot_completion_save_skipped session=sess-c reason=gated" in caplog.text


def test_the_same_gates_an_eviction_uses_are_asked(tmp_path, monkeypatch):
    """The completion save plans through the eviction planner — one gate list."""
    seen = {}

    def _plan(session_id, server_config, *, endpoint=None):
        seen["session_id"] = session_id
        seen["config"] = server_config
        seen["endpoint"] = endpoint
        return None

    monkeypatch.setattr(session_mod, "plan_eviction_snapshot", _plan)

    _run(
        session_mod.save_slot_on_turn_completion(
            "sess-d", _config(tmp_path), endpoint="http://x"
        )
    )

    assert seen == {
        "session_id": "sess-d",
        "config": _config(tmp_path),
        "endpoint": "http://x",
    }


def test_the_single_key_rollback_restores_eviction_only(tmp_path, monkeypatch):
    _assign(monkeypatch)
    calls = []
    _stub(monkeypatch, calls=calls)

    report = _run(
        session_mod.save_slot_on_turn_completion(
            "sess-e", _config(tmp_path, session_slot_completion_save_enabled=False)
        )
    )

    assert report["reason"] == "disabled"
    assert calls == []


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


def test_a_second_turn_inside_the_interval_does_not_write(tmp_path, monkeypatch):
    calls = []
    _assign(monkeypatch)
    _stub(monkeypatch, calls=calls)
    config = _config(tmp_path)

    _run(session_mod.save_slot_on_turn_completion("sess-f", config, now=1_000.0))
    report = _run(session_mod.save_slot_on_turn_completion("sess-f", config, now=1_010.0))

    assert report["reason"] == "rate_limited"
    assert len(calls) == 1


def test_the_interval_elapsing_allows_the_next_write(tmp_path, monkeypatch):
    calls = []
    _assign(monkeypatch)
    _stub(monkeypatch, calls=calls)
    config = _config(tmp_path)

    _run(session_mod.save_slot_on_turn_completion("sess-g", config, now=1_000.0))
    _run(session_mod.save_slot_on_turn_completion("sess-g", config, now=1_100.0))

    assert len(calls) == 2


def test_the_interval_is_per_session(tmp_path, monkeypatch):
    calls = []
    _assign(monkeypatch)
    _stub(monkeypatch, calls=calls)
    config = _config(tmp_path)

    _run(session_mod.save_slot_on_turn_completion("sess-h", config, now=1_000.0))
    _run(session_mod.save_slot_on_turn_completion("sess-i", config, now=1_005.0))

    assert len(calls) == 2


def test_a_zero_interval_disables_the_rate_limit(tmp_path, monkeypatch):
    calls = []
    _assign(monkeypatch)
    _stub(monkeypatch, calls=calls)
    config = _config(tmp_path, session_slot_completion_save_min_interval_seconds=0)

    _run(session_mod.save_slot_on_turn_completion("sess-j", config, now=1_000.0))
    _run(session_mod.save_slot_on_turn_completion("sess-j", config, now=1_001.0))

    assert len(calls) == 2


# ---------------------------------------------------------------------------
# Fail-soft
# ---------------------------------------------------------------------------


def test_a_failing_save_is_reported_not_raised(tmp_path, monkeypatch):

    async def _boom(*a, **k):
        raise RuntimeError("save failed")

    _assign(monkeypatch)
    monkeypatch.setattr(session_mod, "_save_slot_snapshot", _boom)

    report = _run(session_mod.save_slot_on_turn_completion("sess-k", _config(tmp_path)))

    assert report["saved"] is False
    assert report["reason"] == "error"


def test_no_session_is_a_no_op(tmp_path):
    report = _run(session_mod.save_slot_on_turn_completion(None, _config(tmp_path)))

    assert report["saved"] is False
    assert report["reason"] == "not_attempted"


# ---------------------------------------------------------------------------
# The plan must be computed while the session still owns its slot
# ---------------------------------------------------------------------------


def test_a_supplied_plan_is_used_and_the_planner_is_not_consulted(tmp_path, monkeypatch):
    """Planning inside the task gated every save: the caller plans first."""
    calls = []
    _stub(monkeypatch, calls=calls)

    def _planner(*a, **k):
        raise AssertionError("the planner must not run when a plan is supplied")

    monkeypatch.setattr(session_mod, "plan_eviction_snapshot", _planner)

    report = _run(
        session_mod.save_slot_on_turn_completion(
            "sess-l", _config(tmp_path), plan=(1, "/tmp/y.bin", 3.0)
        )
    )

    assert report["saved"] is True
    assert calls == [(1, "completion", "sess-l")]


def test_the_router_plans_before_it_releases_the_dispatch():
    """A regression guard on the ordering that made every save gated."""
    router_src = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()

    plan_at = router_src.index("_completion_plan = _session_mod.plan_eviction_snapshot(")
    release_at = router_src.index("await _release_completed_dispatch(", plan_at)
    assert plan_at < release_at, (
        "the completion plan must be built before the dispatch is released, "
        "otherwise the session owns no slot and every save is gated"
    )
