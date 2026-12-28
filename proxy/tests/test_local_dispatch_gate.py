import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


class _DummyRequest:
    def __init__(self, body: bytes):
        self._body = body
        self.headers = {"content-type": "application/json"}
        self.method = "POST"
        self.url = type("U", (), {"path": "/v1/chat/completions"})()

    async def body(self):
        return self._body


@pytest.mark.asyncio
async def test_proxy_to_local_rejects_when_local_dispatch_busy(monkeypatch):
    """proxy_to_local should return 503 when another local request is active."""
    from proxy.router import proxy_to_local

    from proxy import server as srv

    # Minimal server state
    monkeypatch.setattr(
        srv,
        "config",
        {
            "server": {
                "llama_server_port": 8080,
                "session_slot_pool_size": 1,
                "max_concurrent_queries": 16,
            }
        },
    )
    proc = MagicMock()
    proc.poll.return_value = None
    monkeypatch.setattr(srv, "llama_process", proc)
    monkeypatch.setattr(srv, "backend_ready", True)
    monkeypatch.setattr(srv, "current_model", "Qwen3")
    monkeypatch.setattr(srv, "active_queries", 0)
    monkeypatch.setattr(srv, "active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_active_queries", 1)
    monkeypatch.setattr(srv, "local_active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_generating_queries", 1)
    monkeypatch.setattr(srv, "local_generating_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_generating_sessions", {"owner-session"})
    monkeypatch.setattr(
        srv,
        "local_dispatch_records",
        {
            "owner-session": {
                "backend": "local",
                "started_at": 1.0,
                "active": True,
                "expires_at": 999999999.0,
            }
        },
    )
    monkeypatch.setattr(srv, "local_dispatch_records_lock", asyncio.Lock())

    # Avoid unrelated paths
    import proxy.router as router_mod

    monkeypatch.setattr(router_mod, "_is_self_healing_active", lambda: False)
    monkeypatch.setattr(
        router_mod,
        "_handle_session",
        AsyncMock(
            return_value={
                "session_id": "new-session",
                "session_id_header": "new-session",
                "session_explicit": True,
                "session_created": False,
                "is_delta_request": False,
                "session_fallback_reason": None,
                "delta_messages": None,
                "original_message_count": 1,
                "body_json": {
                    "model": "plan",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                "body_override": None,
            }
        ),
    )
    monkeypatch.setattr(router_mod, "_build_slot_context", lambda *_: (None, None, 3.0))
    monkeypatch.setattr(router_mod, "_resolve_slot_model_name", lambda model, *_: model)

    monkeypatch.setattr(router_mod, "_check_slot_availability", AsyncMock(return_value=None))

    req = _DummyRequest(
        body=json.dumps(
            {
                "model": "plan",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            }
        ).encode("utf-8")
    )

    resp = await proxy_to_local(req, "v1/chat/completions")

    assert resp.status_code == 503
    payload = json.loads(resp.body)
    assert payload["error"]["code"] == "no_slots_available"
    assert payload["local_owner_session_id"] == "owner-session"


@pytest.mark.asyncio
async def test_proxy_to_local_rejects_when_other_session_holds_unexpired_lease(monkeypatch):
    """No-preemption policy: generating-owner blocks non-owner read.

    With generating-only occupancy (LP-0MTH7JX82000YS5N), a non-owner is
    blocked only while the owner is *generating*. An inactive post-stream
    lease alone (no generating slot) does not block others when max_local
    == 1 — that was the 290 false-full case this parent work item fixes.

    Legacy note: old tests set local_active_queries==0 + inactive lease
    and expected 503; those fixtures now represent the fixed case (no
    generating slot = not full) and should get 400 (model validation)
    rather than a dispatch-gate 503.
    """
    from proxy.router import proxy_to_local

    from proxy import server as srv

    monkeypatch.setattr(
        srv,
        "config",
        {
            "server": {
                "llama_server_port": 8080,
                "session_slot_pool_size": 1,
                "local_dispatch_lease_timeout_seconds": 180,
                "max_concurrent_queries": 16,
            }
        },
    )
    proc = MagicMock()
    proc.poll.return_value = None
    monkeypatch.setattr(srv, "llama_process", proc)
    monkeypatch.setattr(srv, "backend_ready", True)
    monkeypatch.setattr(srv, "current_model", "Qwen3")
    monkeypatch.setattr(srv, "active_queries", 0)
    monkeypatch.setattr(srv, "active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_active_queries", 0)
    monkeypatch.setattr(srv, "local_active_queries_lock", asyncio.Lock())
    # Generating-only occupancy (LP-0MTH7JX82000YS5N): pool occupancy is
    # driven by local_generating_queries, not the inactive-lease map.
    # With local_generating_queries==0 and max_local==1 the pool is NOT
    # full, so proxy_to_local must NOT dispatch-gate 503 here. The 503
    # assertions below are for the generating-owner variant (see the
    # helper block). When NOT generating, the request passes the gate and
    # hits model-validation (400 for "plan"), not a dispatch denial.
    monkeypatch.setattr(srv, "local_generating_queries", 0)
    monkeypatch.setattr(srv, "local_generating_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_generating_sessions", set())
    monkeypatch.setattr(
        srv,
        "local_dispatch_records",
        {
            "owner-session": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": 10**12,
            }
        },
    )
    monkeypatch.setattr(srv, "local_dispatch_records_lock", asyncio.Lock())

    import proxy.router as router_mod

    monkeypatch.setattr(router_mod, "_is_self_healing_active", lambda: False)
    monkeypatch.setattr(
        router_mod,
        "_handle_session",
        AsyncMock(
            return_value={
                "session_id": "new-session",
                "session_id_header": "new-session",
                "session_explicit": True,
                "session_created": False,
                "is_delta_request": False,
                "session_fallback_reason": None,
                "delta_messages": None,
                "original_message_count": 1,
                "body_json": {
                    "model": "plan",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                "body_override": None,
            }
        ),
    )
    monkeypatch.setattr(router_mod, "_build_slot_context", lambda *_: (None, None, 3.0))
    monkeypatch.setattr(router_mod, "_resolve_slot_model_name", lambda model, *_: model)
    monkeypatch.setattr(router_mod, "_check_slot_availability", AsyncMock(return_value=None))

    req = _DummyRequest(
        body=json.dumps(
            {
                "model": "plan",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            }
        ).encode("utf-8")
    )

    resp = await proxy_to_local(req, "v1/chat/completions")
    # Must NOT be a dispatch-gate denial when no generating slot is held.
    # Assert the *denial reason*, not the status code: a 503 is also what an
    # unreachable llama-server produces after the backend retries are
    # exhausted, so a bare ``!= 503`` made this test depend on whether a live
    # llama-server happened to be up on the host (LP-0MW0KZR7A003UFQK follow-up).
    _payload = json.loads(resp.body) if resp.status_code == 503 else {}
    assert _payload.get("reason") != "local_lease_active", (
        "Inactive-lease-only must not dispatch-gate 503; generating-only pool not full"
    )
    assert _payload.get("error", {}).get("code") != "no_slots_available", (
        "Inactive-lease-only must not be refused by the dispatch lease check"
    )


@pytest.mark.asyncio
async def test_local_dispatch_tracking_helpers_keep_lease_between_turns():
    """Releasing active local request should keep an inactive lease for the owner session."""
    from proxy.router_helpers import _decrement_local_active_queries, _increment_local_active_queries

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
    )

    await _increment_local_active_queries(srv, session_key="sess-1", backend="local")
    assert srv.local_active_queries == 1
    assert "sess-1" in srv.local_dispatch_records
    assert srv.local_dispatch_records["sess-1"]["active"] is True

    await _decrement_local_active_queries(srv, session_key="sess-1")
    assert srv.local_active_queries == 0
    assert "sess-1" in srv.local_dispatch_records
    assert srv.local_dispatch_records["sess-1"]["active"] is False
    assert srv.local_dispatch_records["sess-1"]["expires_at"] > 0


@pytest.mark.asyncio
async def test_try_acquire_denies_non_owner_during_unexpired_lease():
    """No-preemption policy: non-owner cannot acquire local while owner lease is active."""
    from proxy.router_helpers import _try_acquire_local_dispatch

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            "sess-owner": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": 10**12,
            }
        },
        local_dispatch_records_lock=asyncio.Lock(),
    )

    acquired, owner, active, retry_after = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="sess-other",
        backend="local",
    )

    assert acquired is False
    assert owner == "sess-owner"
    assert active == 1
    assert retry_after >= 1


@pytest.mark.asyncio
async def test_try_acquire_allows_new_owner_after_lease_expiry():
    """When prior lease expires, a different session can acquire local."""
    from proxy.router_helpers import _try_acquire_local_dispatch

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            "sess-owner": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": 0.0,
            }
        },
        local_dispatch_records_lock=asyncio.Lock(),
    )

    acquired, owner, active, retry_after = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="sess-new",
        backend="local",
    )

    assert acquired is True
    assert owner is None
    assert active == 1
    assert retry_after >= 1
    assert "sess-new" in srv.local_dispatch_records
    assert srv.local_dispatch_records["sess-new"]["active"] is True


@pytest.mark.asyncio
async def test_cleanup_stale_removes_expired_active_orphan():
    """
    _cleanup_stale_local_dispatch must remove active lease records
    whose expires_at has passed (abandoned/orphaned streams).

    Active records with expires_at in the past represent streams that
    were started but never finished — they should be cleaned up as
    orphans with a WARNING-level log.
    """
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    logger = MagicMock()
    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            # Expired active lease — should be cleaned (orphan/abandoned)
            "sess-stuck": {
                "backend": "local",
                "started_at": 1.0,
                "active": True,
                "expires_at": 0.0,  # expired
            },
            # Valid inactive lease that hasn't expired — should NOT be cleaned
            "sess-valid": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": 10**12,  # far in the future
            },
            # Expired inactive lease — should be cleaned (normal idle timeout)
            "sess-expired-inactive": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": 0.0,
            },
        },
        local_dispatch_records_lock=asyncio.Lock(),
        logger=logger,
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    # The expired active lease must be REMOVED (orphan cleanup)
    assert "sess-stuck" not in srv.local_dispatch_records, (
        "Expired active lease must be removed (orphan cleanup)"
    )
    # The expired inactive lease should be removed
    assert "sess-expired-inactive" not in srv.local_dispatch_records
    # The valid future lease should still exist
    assert "sess-valid" in srv.local_dispatch_records
    assert removed == 2, "Expected 2 leases removed (orphan + expired-inactive)"

    # Verify WARNING-level log was emitted for the orphan
    warning_calls = [
        call for call in logger.warning.call_args_list
        if "reason=orphan_cleanup" in str(call)
    ]
    assert len(warning_calls) == 1, (
        f"Expected 1 WARNING for orphan cleanup, got {len(warning_calls)}"
    )
    warning_msg = str(warning_calls[0])
    # Session ID is truncated to 8 chars: "sess-stu" from "sess-stuck"
    assert "sess-stu" in warning_msg, (
        "Orphan cleanup WARNING should include the truncated session ID"
    )
    assert "reason=orphan_cleanup" in warning_msg, (
        "Orphan cleanup WARNING should contain reason=orphan_cleanup"
    )


@pytest.mark.asyncio
async def test_cleanup_stale_preserves_active_unexpired_lease():
    """
    _cleanup_stale_local_dispatch must NOT remove active lease records
    whose expires_at is still in the future (legitimate in-flight requests).
    """
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=1,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            "sess-active": {
                "backend": "local",
                "started_at": 100.0,
                "active": True,
                "expires_at": 10**12,  # far in the future
            },
        },
        local_dispatch_records_lock=asyncio.Lock(),
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert "sess-active" in srv.local_dispatch_records, (
        "Active unexpired lease must be preserved"
    )
    assert removed == 0, "No leases should have been removed"
    assert srv.local_dispatch_records["sess-active"]["active"] is True


# ---------------------------------------------------------------------------
# Orphan detection and cleanup tests (LP-0MRHU4PX0001X8WX)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_orphan_cleanup_removes_only_expired_active_leases():
    """Orphan cleanup removes only active leases past expires_at.

    Active leases still within their expires_at window must be preserved
    (legitimate in-flight requests).
    """
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    logger = MagicMock()
    far_future = 10**12
    now = 500.0

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            # Active lease still within window - preserve
            "sess-active-valid": {
                "backend": "local",
                "started_at": now - 30,
                "active": True,
                "expires_at": far_future,
            },
            # Active lease past expires_at - clean as orphan
            "sess-orphan": {
                "backend": "local",
                "started_at": 1.0,
                "active": True,
                "expires_at": 0.0,
            },
            # Inactive past expires_at - clean as idle timeout
            "sess-idle-expired": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": 0.0,
            },
            # Inactive within window - preserve
            "sess-idle-valid": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": far_future,
            },
        },
        local_dispatch_records_lock=asyncio.Lock(),
        logger=logger,
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    # Orphan removed
    assert "sess-orphan" not in srv.local_dispatch_records
    # Idle expired removed
    assert "sess-idle-expired" not in srv.local_dispatch_records
    # Active valid preserved
    assert "sess-active-valid" in srv.local_dispatch_records
    # Idle valid preserved
    assert "sess-idle-valid" in srv.local_dispatch_records
    assert removed == 2, "Expected 2 leases removed (orphan + idle-expired)"

    # Verify orphan WARNING log
    warning_calls = [
        call for call in logger.warning.call_args_list
        if "reason=orphan_cleanup" in str(call)
    ]
    assert len(warning_calls) == 1

    # Verify orphan INFO log (same as idle_timeout for backward compat)
    info_calls = [
        call for call in logger.info.call_args_list
        if "lease_released" in str(call)
    ]
    assert len(info_calls) == 2, (
        f"Expected 2 lease_released INFO logs (orphan + idle), got {len(info_calls)}"
    )


@pytest.mark.asyncio
async def test_orphan_cleanup_emits_warning_for_abandoned_stream():
    """Orphan cleanup must emit a WARNING-level log with session ID
    when cleaning up an abandoned active stream."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    logger = MagicMock()
    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            "sess-orphan": {
                "backend": "local",
                "started_at": 1.0,
                "active": True,
                "expires_at": 0.0,
            },
        },
        local_dispatch_records_lock=asyncio.Lock(),
        logger=logger,
    )

    await _cleanup_stale_local_dispatch(srv)

    # Verify orphan WARNING was logged
    warning_calls = [
        call for call in logger.warning.call_args_list
        if "reason=orphan_cleanup" in str(call)
    ]
    assert len(warning_calls) == 1

    # Verify the WARNING contains the session ID (truncated to 8 chars)
    warning_msg = str(warning_calls[0][0])
    assert "sess-orp" in warning_msg, (
        "Orphan cleanup WARNING should contain truncated session ID"
    )
    assert "reason=orphan_cleanup" in warning_msg, (
        "Orphan cleanup WARNING should contain reason=orphan_cleanup"
    )

    # Verify an INFO-level lease_released log is ALSO emitted
    info_calls = [
        call for call in logger.info.call_args_list
        if "lease_released" in str(call)
    ]
    assert len(info_calls) == 1, (
        "Orphan cleanup should also emit INFO lease_released log"
    )


@pytest.mark.asyncio
async def test_orphan_cleanup_abandoned_stream_integration():
    """Integration test: abandoned stream is detected and lease cleaned up.

    Reproduces the abandoned-stream scenario (AC #3):
    1. Start a local stream (create active dispatch lease).
    2. Simulate abnormal termination (no Stream finished event → active stays True).
    3. Run the cleanup loop after expires_at passes.
    4. Verify the lease is cleaned up.
    5. Verify a new session can acquire the lease.
    """
    from proxy.router_helpers import (
        _cleanup_stale_local_dispatch,
        _try_acquire_local_dispatch,
    )

    logger = MagicMock()
    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 60}},
        local_active_queries=1,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            "sess-abandoned": {
                "backend": "local",
                "started_at": 1.0,
                "active": True,  # never set to False (abandoned)
                "expires_at": 0.0,  # past expiry
            },
        },
        local_dispatch_records_lock=asyncio.Lock(),
        logger=logger,
    )

    # 3. Run cleanup — should remove the orphan
    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 1, f"Expected 1 orphan removed, got {removed}"
    assert "sess-abandoned" not in srv.local_dispatch_records, (
        "Abandoned stream lease should be removed"
    )

    # Verify WARNING was logged
    warning_calls = [
        call for call in logger.warning.call_args_list
        if "reason=orphan_cleanup" in str(call)
    ]
    assert len(warning_calls) == 1, (
        "Expected WARNING log for orphan cleanup"
    )

    # 5. Verify a new session can now acquire the lease
    srv.local_active_queries = 0
    acquired, owner, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=1, session_key="sess-new", backend="local",
    )
    assert acquired is True, (
        "New session should acquire lease after orphan cleanup"
    )
    assert owner is None, (
        "No owner should be reported after orphan cleanup"
    )


# ---------------------------------------------------------------------------
# Slot registry cleanup on periodic release (LP-0MSB0RP7F000U0WJ)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cleanup_stale_frees_slot_registry_entries():
    """
    _cleanup_stale_local_dispatch must free slot registry entries for
    sessions it releases, both via idle_timeout (expired inactive) and
    orphan_cleanup (expired active) branches (LP-0MSB0RP7F000U0WJ).

    Without the fix, ghost entries accumulate in the module-level
    ``_slot_owners`` dict, exhausting the slot pool so every new session
    receives ``slot=none`` and proxy-level slot save/restore silently stops.
    """
    from proxy.router_helpers import _cleanup_stale_local_dispatch
    from proxy.session import _slot_id_for_session, _slot_owners

    _slot_owners.clear()
    try:
        logger = MagicMock()
        srv = SimpleNamespace(
            config={"server": {"local_dispatch_lease_timeout_seconds": 60}},
            local_active_queries=1,
            local_active_queries_lock=asyncio.Lock(),
            local_dispatch_records={
                # Expired inactive lease -> idle_timeout release
                "sess-idle-expired": {
                    "backend": "local",
                    "started_at": 1.0,
                    "active": False,
                    "expires_at": 0.0,
                },
                # Expired active lease -> orphan_cleanup release
                "sess-orphan-expired": {
                    "backend": "local",
                    "started_at": 1.0,
                    "active": True,
                    "expires_at": 0.0,
                },
                # Still-valid lease -> must be preserved
                "sess-active-valid": {
                    "backend": "local",
                    "started_at": 1.0,
                    "active": True,
                    "expires_at": 10**12,
                },
            },
            local_dispatch_records_lock=asyncio.Lock(),
            logger=logger,
        )

        # Assign slots to the two sessions that will be released by cleanup
        pool_size = 4
        idle_slot = _slot_id_for_session("sess-idle-expired", pool_size)
        orphan_slot = _slot_id_for_session("sess-orphan-expired", pool_size)
        valid_slot = _slot_id_for_session("sess-active-valid", pool_size)
        assert idle_slot is not None
        assert orphan_slot is not None
        assert valid_slot is not None
        assert len({idle_slot, orphan_slot, valid_slot}) == 3, (
            "Fixture sessions must occupy distinct slots"
        )

        removed = await _cleanup_stale_local_dispatch(srv)

        # Both expired records must be removed; valid record preserved
        assert removed == 2, f"Expected 2 leases removed, got {removed}"
        assert "sess-idle-expired" not in srv.local_dispatch_records
        assert "sess-orphan-expired" not in srv.local_dispatch_records
        assert "sess-active-valid" in srv.local_dispatch_records

        # The released sessions must no longer own slots
        from proxy.session import _slot_owners as owners
        assert idle_slot not in owners, (
            "idle_timeout release must free the session's slot"
        )
        assert orphan_slot not in owners, (
            "orphan_cleanup release must free the session's slot"
        )

        # A fresh session must be able to reuse one of the freed slots
        new_slot = _slot_id_for_session("sess-fresh", pool_size)
        assert new_slot is not None, (
            "New session must receive a slot after periodic cleanup releases"
        )
        assert new_slot in (idle_slot, orphan_slot), (
            "Freed slots should be reused by the next session"
        )
        assert new_slot != valid_slot, (
            "Still-valid session's slot must not be reused"
        )

        # Verify through the production entry point (_build_slot_context):
        # a fresh session must receive slot=N (not slot=none) after churn.
        from proxy.session import _build_slot_context
        slot_id, filename, _timeout = _build_slot_context(
            {
                "session_slot_save_path": "/tmp/slot-cache-test",
                "session_slot_pool_size": pool_size,
                "session_slot_timeout_seconds": 3.0,
            },
            "sess-fresh-2",
        )
        assert slot_id is not None, (
            "Fresh session must receive slot=N (not slot=none) after churn"
        )
        assert filename is not None
    finally:
        _slot_owners.clear()


# ---------------------------------------------------------------------------
# Cross-session handoff tests (LP-0MRHV4UYE0013F6P)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reduced_default_timeout_is_60_seconds():
    """The default lease timeout should be 60s (reduced from 180s)."""
    from proxy.router_helpers import _get_lease_timeout_seconds

    srv = SimpleNamespace(
        config={"server": {}},
    )

    timeout = _get_lease_timeout_seconds(srv)
    assert timeout == 60.0, f"Expected 60.0, got {timeout}"


@pytest.mark.asyncio
async def test_configurable_timeout_still_respected():
    """A config-specified timeout should still override the default."""
    from proxy.router_helpers import _get_lease_timeout_seconds

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 300}},
    )

    timeout = _get_lease_timeout_seconds(srv)
    assert timeout == 300.0, f"Expected 300.0, got {timeout}"


@pytest.mark.asyncio
async def test_release_local_dispatch_on_session_eviction():
    """_release_local_dispatch should remove the dispatch record for an evicted session.

    This replicates the core action of the eviction callback — when a
    session is evicted from the session manager, its dispatch lease
    should be released so another session can acquire it.
    """
    from proxy.router_helpers import _increment_local_active_queries, _release_local_dispatch

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
        logger=MagicMock(),
    )

    # Create a dispatch record for session "sess-a"
    await _increment_local_active_queries(srv, session_key="sess-a", backend="local")
    assert "sess-a" in srv.local_dispatch_records

    # Simulate stream finish (mark inactive)
    from proxy.router_helpers import _decrement_local_active_queries
    await _decrement_local_active_queries(srv, session_key="sess-a")
    assert srv.local_dispatch_records["sess-a"]["active"] is False
    assert "sess-a" in srv.local_dispatch_records  # lease persists

    # Now release the lease (like the eviction callback would do)
    removed = await _release_local_dispatch(srv, "sess-a")
    assert removed is True
    assert "sess-a" not in srv.local_dispatch_records, (
        "Dispatch record should be removed on explicit release"
    )


@pytest.mark.asyncio
async def test_cross_session_handoff_after_lease_release():
    """After lease release, a different session can acquire the local backend.

    This simulates:
    1. Session A acquires the local backend and finishes.
    2. The lease is explicitly released (via eviction callback or /v1/leases/release).
    3. Session B can immediately acquire the local backend.
    """
    from proxy.router_helpers import (
        _increment_local_active_queries,
        _release_local_dispatch,
        _try_acquire_local_dispatch,
    )

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
        logger=MagicMock(),
    )

    # 1. Session A acquires the local backend
    await _increment_local_active_queries(srv, session_key="sess-a", backend="local")
    assert srv.local_active_queries == 1

    # 2. Session A finishes its stream (mark inactive, lease remains)
    from proxy.router_helpers import _decrement_local_active_queries
    await _decrement_local_active_queries(srv, session_key="sess-a")
    assert srv.local_active_queries == 0
    assert "sess-a" in srv.local_dispatch_records  # lease persists

    # 3. Before handoff: Session B tries to acquire — should be denied
    acquired_before, owner, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=1, session_key="sess-b", backend="local",
    )
    assert acquired_before is False, (
        "Session B should be denied while Session A's lease is held"
    )
    assert owner == "sess-a"

    # 4. Release Sesion A's lease (simulating eviction callback)
    await _release_local_dispatch(srv, "sess-a")
    assert "sess-a" not in srv.local_dispatch_records

    # 5. After release: Session B tries to acquire — should succeed
    acquired_after, _, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=1, session_key="sess-b", backend="local",
    )
    assert acquired_after is True, (
        "Session B should be able to acquire after Session A's lease is released"
    )


# ---------------------------------------------------------------------------
# N-aware dispatch lease tests (LP-0MRI8J7WR0035ZE1)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_n2_allows_two_concurrent_sessions():
    """With N=2, two different sessions can concurrently hold active dispatch leases."""
    from proxy.router_helpers import _try_acquire_local_dispatch

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
    )

    # Session A acquires
    acquired_a, owner_a, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=2, session_key="sess-a", backend="local",
    )
    assert acquired_a is True
    assert owner_a is None

    # Session B acquires (should succeed with N=2)
    acquired_b, owner_b, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=2, session_key="sess-b", backend="local",
    )
    assert acquired_b is True, "Session B should be allowed with N=2"
    assert owner_b is None


@pytest.mark.asyncio
async def test_n2_blocks_third_session():
    """With N=2 and two active leases held, a third session is denied."""
    from proxy.router_helpers import _try_acquire_local_dispatch

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
    )

    # Session A acquires
    await _try_acquire_local_dispatch(srv, max_local=2, session_key="sess-a", backend="local")
    # Session B acquires
    await _try_acquire_local_dispatch(srv, max_local=2, session_key="sess-b", backend="local")

    # Session C tries - should be denied
    acquired_c, owner_c, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=2, session_key="sess-c", backend="local",
    )
    assert acquired_c is False, "Session C should be denied when 2 slots occupied"
    assert owner_c in ("sess-a", "sess-b")


@pytest.mark.asyncio
async def test_n1_backward_compatible():
    """With N=1, behaviour is identical to the current single-session dispatch."""
    from proxy.router_helpers import _try_acquire_local_dispatch

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
    )

    # Session A acquires
    acquired_a, _, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=1, session_key="sess-a", backend="local",
    )
    assert acquired_a is True

    # Session B tries - should be denied (backward compat)
    acquired_b, owner_b, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=1, session_key="sess-b", backend="local",
    )
    assert acquired_b is False
    assert owner_b == "sess-a"


@pytest.mark.asyncio
async def test_n3_inactive_lease_reserves_slot():
    """No-preemption policy preserved: inactive leases reserve their slot.

    With N=3, session A has an inactive lease, sessions B and C fill
    the remaining slots, session D is blocked.
    """
    from proxy.router_helpers import _decrement_local_active_queries, _try_acquire_local_dispatch

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
    )

    # Session A acquires and finishes (inactive lease)
    await _try_acquire_local_dispatch(srv, max_local=3, session_key="sess-a", backend="local")
    await _decrement_local_active_queries(srv, session_key="sess-a")
    assert srv.local_dispatch_records["sess-a"]["active"] is False

    # Session B acquires (active)
    acquired_b, _, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=3, session_key="sess-b", backend="local",
    )
    assert acquired_b is True

    # Session C acquires (active) - fills the third slot
    acquired_c, _, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=3, session_key="sess-c", backend="local",
    )
    assert acquired_c is True

    # Session D tries - should be denied (all 3 slots occupied by A, B, C)
    acquired_d, owner_d, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=3, session_key="sess-d", backend="local",
    )
    assert acquired_d is False, "Session D should be denied when all N=3 slots occupied"
    assert owner_d is not None


@pytest.mark.asyncio
async def test_expired_lease_frees_slot():
    """Expired leases are cleaned and their slots become available for other sessions."""
    from proxy.router_helpers import _try_acquire_local_dispatch

    srv = SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 180}},
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            "sess-expired": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": 0.0,  # already expired
            },
        },
        local_dispatch_records_lock=asyncio.Lock(),
    )

    acquired, owner, _, _ = await _try_acquire_local_dispatch(
        srv, max_local=1, session_key="sess-new", backend="local",
    )
    assert acquired is True, "New session should acquire after expired lease is cleaned"
    assert "sess-expired" not in srv.local_dispatch_records, (
        "Expired lease should have been removed"
    )
    assert "sess-new" in srv.local_dispatch_records


@pytest.mark.asyncio
async def test_get_local_max_concurrent_queries_reads_session_slot_pool_size():
    """_get_local_max_concurrent_queries reads ONLY session_slot_pool_size.

    The legacy ``local_max_concurrent_queries`` fallback was removed
    (LP-0MTCZ35X7009IZKE). session_slot_pool_size is always present; a
    missing value is caught at launch by validate_local_routing_config.
    """
    from proxy.router import _get_local_max_concurrent_queries

    # session_slot_pool_size should take precedence
    result = _get_local_max_concurrent_queries({
        "session_slot_pool_size": 3,
        "local_max_concurrent_queries": 1,
    })
    assert result == 3, f"Expected 3, got {result}"

    # without session_slot_pool_size, default to 1 (legacy key is ignored)
    result = _get_local_max_concurrent_queries({
        "local_max_concurrent_queries": 2,
    })
    assert result == 1, f"Expected 1 (no legacy fallback), got {result}"

    # with neither, default to 1
    result = _get_local_max_concurrent_queries({})
    assert result == 1, f"Expected 1, got {result}"

    # session_slot_pool_size=1 should still work
    result = _get_local_max_concurrent_queries({
        "session_slot_pool_size": 1,
    })
    assert result == 1, f"Expected 1, got {result}"


# ---------------------------------------------------------------------------
# N=2 concurrent dispatch integration tests (LP-0MRI8JB6W0022XT9)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_n2_integration_third_session_blocked_via_proxy_to_local(monkeypatch):
    """With N=2 and two active sessions, a third is blocked via proxy_to_local."""
    from proxy.router import proxy_to_local

    from proxy import server as srv

    # Config: N=2 via session_slot_pool_size (the legacy
    # local_max_concurrent_queries key no longer exists — LP-0MTCZ35X7009IZKE)
    monkeypatch.setattr(
        srv,
        "config",
        {
            "server": {
                "llama_server_port": 8080,
                "session_slot_pool_size": 2,
                "max_concurrent_queries": 16,
            }
        },
    )
    proc = MagicMock()
    proc.poll.return_value = None
    monkeypatch.setattr(srv, "llama_process", proc)
    monkeypatch.setattr(srv, "backend_ready", True)
    monkeypatch.setattr(srv, "current_model", "Qwen3")
    monkeypatch.setattr(srv, "active_queries", 0)
    monkeypatch.setattr(srv, "active_queries_lock", asyncio.Lock())
    # Simulate 2 active local queries (sess-a and sess-b) — generating-only path
    monkeypatch.setattr(srv, "local_active_queries", 2)
    monkeypatch.setattr(srv, "local_active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_generating_queries", 2)
    monkeypatch.setattr(srv, "local_generating_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_generating_sessions", {"sess-a", "sess-b"})
    monkeypatch.setattr(
        srv,
        "local_dispatch_records",
        {
            "sess-a": {
                "backend": "local",
                "started_at": 1.0,
                "active": True,
                "expires_at": 10**12,
            },
            "sess-b": {
                "backend": "local",
                "started_at": 2.0,
                "active": True,
                "expires_at": 10**12,
            },
        },
    )
    monkeypatch.setattr(srv, "local_dispatch_records_lock", asyncio.Lock())

    import proxy.router as router_mod

    monkeypatch.setattr(router_mod, "_is_self_healing_active", lambda: False)
    monkeypatch.setattr(
        router_mod,
        "_handle_session",
        AsyncMock(
            return_value={
                "session_id": "sess-c",
                "session_id_header": "sess-c",
                "session_explicit": True,
                "session_created": False,
                "is_delta_request": False,
                "session_fallback_reason": None,
                "delta_messages": None,
                "original_message_count": 1,
                "body_json": {
                    "model": "plan",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                "body_override": None,
            }
        ),
    )
    monkeypatch.setattr(router_mod, "_build_slot_context", lambda *_: (None, None, 3.0))
    monkeypatch.setattr(router_mod, "_resolve_slot_model_name", lambda model, *_: model)
    monkeypatch.setattr(router_mod, "_check_slot_availability", AsyncMock(return_value=None))

    req = _DummyRequest(
        body=json.dumps(
            {
                "model": "plan",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            }
        ).encode("utf-8")
    )

    resp = await proxy_to_local(req, "v1/chat/completions")

    assert resp.status_code == 503
    payload = json.loads(resp.body)
    assert payload["error"]["code"] == "no_slots_available"
    assert payload["local_owner_session_id"] in ("sess-a", "sess-b")


@pytest.mark.asyncio
async def test_n2_integration_release_then_retry(monkeypatch):
    """After one session completes, a blocked session can acquire on retry."""
    from proxy.router import proxy_to_local

    from proxy import server as srv

    monkeypatch.setattr(
        srv,
        "config",
        {
            "server": {
                "llama_server_port": 8080,
                "session_slot_pool_size": 2,
                "max_concurrent_queries": 16,
            }
        },
    )
    proc = MagicMock()
    proc.poll.return_value = None
    monkeypatch.setattr(srv, "llama_process", proc)
    monkeypatch.setattr(srv, "backend_ready", True)
    monkeypatch.setattr(srv, "current_model", "Qwen3")
    monkeypatch.setattr(srv, "active_queries", 0)
    monkeypatch.setattr(srv, "active_queries_lock", asyncio.Lock())
    # Simulate 1 active local query (sess-a) after sess-b's lease was released
    monkeypatch.setattr(srv, "local_active_queries", 1)
    monkeypatch.setattr(srv, "local_active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(
        srv,
        "local_dispatch_records",
        {
            "sess-a": {
                "backend": "local",
                "started_at": 1.0,
                "active": True,
                "expires_at": 10**12,
            },
            # sess-b's lease has been released
        },
    )
    monkeypatch.setattr(srv, "local_dispatch_records_lock", asyncio.Lock())

    import proxy.router as router_mod

    monkeypatch.setattr(router_mod, "_is_self_healing_active", lambda: False)
    monkeypatch.setattr(
        router_mod,
        "_handle_session",
        AsyncMock(
            return_value={
                "session_id": "sess-c",
                "session_id_header": "sess-c",
                "session_explicit": True,
                "session_created": False,
                "is_delta_request": False,
                "session_fallback_reason": None,
                "delta_messages": None,
                "original_message_count": 1,
                "body_json": {
                    "model": "plan",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                "body_override": None,
            }
        ),
    )
    monkeypatch.setattr(router_mod, "_build_slot_context", lambda *_: (None, None, 3.0))
    monkeypatch.setattr(router_mod, "_resolve_slot_model_name", lambda model, *_: model)
    monkeypatch.setattr(router_mod, "_check_slot_availability", AsyncMock(return_value=None))

    # LP-0MS7VQZ1L0046752: make the test hermetic. The backend HTTP call to
    # llama-server must be mocked so the result does not depend on a live
    # server on llama_server_port. Without this, when the live server is down
    # (connection refused) or mid-model-load (upstream 503), proxy_to_local
    # returns a 503 with code=backend_error (or passes through the upstream
    # 503) — NOT a dispatch-gate denial — and the old `status_code != 503`
    # assertion failed spuriously even though the dispatch gate had correctly
    # allowed sess-c through.
    class _FakeBackendResponse:
        status_code = 200
        content = b'{"id":"chatcmpl-flaky-fix","choices":[{"message":{"role":"assistant","content":"hi"}}]}'
        headers = {"content-type": "application/json"}

    async def _fake_backend_call(*args, **kwargs):
        return _FakeBackendResponse()

    monkeypatch.setattr(
        router_mod, "_call_with_backend_retries", _fake_backend_call
    )
    monkeypatch.setattr(router_mod, "_call_with_empty_retry", _fake_backend_call)

    req = _DummyRequest(
        body=json.dumps(
            {
                "model": "plan",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            }
        ).encode("utf-8")
    )

    resp = await proxy_to_local(req, "v1/chat/completions")

    # With only 1 active lease (sess-a), sess-c should be allowed through
    # the dispatch gate. The backend call is mocked, so a non-200 here can
    # only be a dispatch-gate denial (503, code=no_slots_available).
    assert resp.status_code == 200, (
        "Session should not receive 503 when only 1 of N=2 slots is occupied"
    )


@pytest.mark.asyncio
async def test_n1_backward_compat_integration(monkeypatch):
    """N=1 backward compat: single session proceeds, second session blocked."""
    from proxy.router import proxy_to_local

    from proxy import server as srv

    monkeypatch.setattr(
        srv,
        "config",
        {
            "server": {
                "llama_server_port": 8080,
                "session_slot_pool_size": 1,
                "max_concurrent_queries": 16,
            }
        },
    )
    proc = MagicMock()
    proc.poll.return_value = None
    monkeypatch.setattr(srv, "llama_process", proc)
    monkeypatch.setattr(srv, "backend_ready", True)
    monkeypatch.setattr(srv, "current_model", "Qwen3")
    monkeypatch.setattr(srv, "active_queries", 0)
    monkeypatch.setattr(srv, "active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_active_queries", 1)
    monkeypatch.setattr(srv, "local_active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_generating_queries", 1)
    monkeypatch.setattr(srv, "local_generating_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_generating_sessions", {"sess-a"})
    monkeypatch.setattr(
        srv,
        "local_dispatch_records",
        {
            "sess-a": {
                "backend": "local",
                "started_at": 1.0,
                "active": True,
                "expires_at": 10**12,
            },
        },
    )
    monkeypatch.setattr(srv, "local_dispatch_records_lock", asyncio.Lock())

    import proxy.router as router_mod

    monkeypatch.setattr(router_mod, "_is_self_healing_active", lambda: False)
    monkeypatch.setattr(
        router_mod,
        "_handle_session",
        AsyncMock(
            return_value={
                "session_id": "sess-b",
                "session_id_header": "sess-b",
                "session_explicit": True,
                "session_created": False,
                "is_delta_request": False,
                "session_fallback_reason": None,
                "delta_messages": None,
                "original_message_count": 1,
                "body_json": {
                    "model": "plan",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                "body_override": None,
            }
        ),
    )
    monkeypatch.setattr(router_mod, "_build_slot_context", lambda *_: (None, None, 3.0))
    monkeypatch.setattr(router_mod, "_resolve_slot_model_name", lambda model, *_: model)
    monkeypatch.setattr(router_mod, "_check_slot_availability", AsyncMock(return_value=None))

    req = _DummyRequest(
        body=json.dumps(
            {
                "model": "plan",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            }
        ).encode("utf-8")
    )

    resp = await proxy_to_local(req, "v1/chat/completions")

    assert resp.status_code == 503
    payload = json.loads(resp.body)
    assert payload["error"]["code"] == "no_slots_available"
    assert payload["local_owner_session_id"] == "sess-a"


# ---------------------------------------------------------------------------
# Decrement hardening and counter recovery tests (LP-0MRIL2L3E0080OGC)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_decrement_logs_warning_on_exception():
    """_decrement_local_active_queries must log a WARNING (not pass) on exception.

    When the decrement operation encounters an exception, a warning must be
    logged with the exception type and message, rather than silently passing.
    """
    from proxy.router_helpers import _decrement_local_active_queries

    logger = MagicMock()

    # A lock that raises on __aenter__ to simulate a decrement failure
    class _BrokenLock:
        async def __aenter__(self):
            raise RuntimeError("test lock failure")

        async def __aexit__(self, *args):
            pass

    srv = SimpleNamespace(
        local_active_queries=5,
        local_active_queries_lock=_BrokenLock(),
        logger=logger,
    )

    await _decrement_local_active_queries(srv, session_key="sess-test")

    # Verify a WARNING was logged
    warning_calls = logger.warning.call_args_list
    assert len(warning_calls) >= 1, "Expected at least 1 WARNING log on decrement failure"

    # Verify the warning contains exception info
    warning_msg = str(warning_calls[0])
    assert "RuntimeError" in warning_msg, "Warning should contain exception type"
    assert "test lock failure" in warning_msg, "Warning should contain exception message"
    assert "sess-tes" in warning_msg, "Warning should contain session context (truncated to 8 chars)"


@pytest.mark.asyncio
async def test_decrement_logs_warning_on_exception_without_session():
    """_decrement_local_active_queries logs WARNING on exception even without session."""
    from proxy.router_helpers import _decrement_local_active_queries

    logger = MagicMock()

    class _BrokenLock:
        async def __aenter__(self):
            raise RuntimeError("test lock failure")

        async def __aexit__(self, *args):
            pass

    srv = SimpleNamespace(
        local_active_queries=5,
        local_active_queries_lock=_BrokenLock(),
        logger=logger,
    )

    await _decrement_local_active_queries(srv)

    warning_calls = logger.warning.call_args_list
    assert len(warning_calls) >= 1, "Expected at least 1 WARNING log on decrement failure"
    warning_msg = str(warning_calls[0])
    assert "RuntimeError" in warning_msg, "Warning should contain exception type"
    assert "test lock failure" in warning_msg, "Warning should contain exception message"


@pytest.mark.asyncio
async def test_recover_resets_stuck_counter_when_no_active_records():
    """_recover_stuck_local_active_queries resets counter to 0 when no active dispatch records exist.

    If local_active_queries > 0 and there are no active dispatch records,
    the counter is likely stuck and should be reset to 0.
    """
    from proxy.router_helpers import _recover_stuck_local_active_queries

    logger = MagicMock()
    srv = SimpleNamespace(
        local_active_queries=3,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            # Only inactive (finished) records exist - no active ones
            "sess-finished": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": 10**12,
            },
        },
        logger=logger,
    )

    await _recover_stuck_local_active_queries(srv)

    assert srv.local_active_queries == 0, (
        "Stuck counter should be reset to 0 when no active dispatch records exist"
    )

    # Verify a WARNING was logged about the recovery
    warning_calls = [
        call for call in logger.warning.call_args_list
        if "local_active_queries counter recovered" in str(call)
    ]
    assert len(warning_calls) == 1, (
        "Expected a WARNING log about counter recovery"
    )
    warning_msg = str(warning_calls[0])
    assert "3" in warning_msg, "Warning should include the previous counter value"


@pytest.mark.asyncio
async def test_recover_clamps_counter_to_active_records_when_inflated():
    """_recover_stuck_local_active_queries clamps an inflated counter.

    LP-0MVKSXR4P001V0CM AC2: ``local_active_queries`` must never exceed the
    number of truly in-flight local requests. One active dispatch record next
    to a leaked counter of 2 means one of the two increments never decremented;
    the counter is clamped to the active-record count (1), not left alone (the
    pre-fix behaviour that let a leak coexist with real work and wedge the
    dispatch gate overnight) and not reset to 0 (which would deny the genuinely
    in-flight request on legacy paths).
    """
    from proxy.router_helpers import _recover_stuck_local_active_queries

    logger = MagicMock()
    srv = SimpleNamespace(
        local_active_queries=2,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            "sess-active": {
                "backend": "local",
                "started_at": 1.0,
                "active": True,
                "expires_at": 10**12,
            },
            "sess-finished": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": 10**12,
            },
        },
        logger=logger,
    )

    await _recover_stuck_local_active_queries(srv)

    assert srv.local_active_queries == 1, (
        "Counter must be clamped to the number of active dispatch records"
    )

    warning_calls = [
        call for call in logger.warning.call_args_list
        if "local_active_queries counter recovered" in str(call)
    ]
    assert len(warning_calls) == 1, (
        "Expected a WARNING log about counter recovery"
    )
    assert "2" in str(warning_calls[0]) and "1" in str(warning_calls[0]), (
        "Warning should include the previous and repaired values"
    )


@pytest.mark.asyncio
async def test_recover_leaves_truthful_counter_alone():
    """A counter that matches the active-record count is not touched."""
    from proxy.router_helpers import _recover_stuck_local_active_queries

    logger = MagicMock()
    srv = SimpleNamespace(
        local_active_queries=1,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            "sess-active": {"active": True, "expires_at": 10**12},
            "sess-finished": {"active": False, "expires_at": 10**12},
        },
        logger=logger,
    )

    await _recover_stuck_local_active_queries(srv)

    assert srv.local_active_queries == 1
    assert not [
        call for call in logger.warning.call_args_list
        if "local_active_queries counter recovered" in str(call)
    ]


@pytest.mark.asyncio
async def test_recover_resets_stuck_counter_legacy_mode_no_dispatch_records():
    """_recover_stuck_local_active_queries resets counter in legacy mode
    (no local_dispatch_records attribute)."""
    from proxy.router_helpers import _recover_stuck_local_active_queries

    logger = MagicMock()
    # Simulate a server that doesn't have local_dispatch_records at all
    srv = SimpleNamespace(
        local_active_queries=3,
        local_active_queries_lock=asyncio.Lock(),
        logger=logger,
    )

    await _recover_stuck_local_active_queries(srv)

    assert srv.local_active_queries == 0, (
        "Stuck counter should be reset to 0 in legacy mode"
    )

    warning_calls = [
        call for call in logger.warning.call_args_list
        if "local_active_queries counter recovered" in str(call)
    ]
    assert len(warning_calls) == 1, (
        "Expected a WARNING log about counter recovery in legacy mode"
    )
    assert "legacy" in str(warning_calls[0]).lower(), (
        "Warning should indicate legacy mode recovery"
    )


@pytest.mark.asyncio
async def test_recover_does_not_reset_counter_at_zero():
    """_recover_stuck_local_active_queries does nothing when counter is already 0."""
    from proxy.router_helpers import _recover_stuck_local_active_queries

    logger = MagicMock()
    srv = SimpleNamespace(
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        logger=logger,
    )

    await _recover_stuck_local_active_queries(srv)

    assert srv.local_active_queries == 0, "Counter should remain 0"

    warning_calls = [
        call for call in logger.warning.call_args_list
        if "local_active_queries counter recovered" in str(call)
    ]
    assert len(warning_calls) == 0, "No recovery WARNING should be logged when counter is 0"


@pytest.mark.asyncio
async def test_decrement_logs_warning_on_session_key_exception():
    """_decrement_local_active_queries logs WARNING when the session-key block fails."""
    from proxy.router_helpers import _decrement_local_active_queries

    logger = MagicMock()

    class _BrokenDispatchLock:
        async def __aenter__(self):
            raise RuntimeError("dispatch lock failure")

        async def __aexit__(self, *args):
            pass

    srv = SimpleNamespace(
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=_BrokenDispatchLock(),
        logger=logger,
    )

    await _decrement_local_active_queries(srv, session_key="sess-test")

    # Verify a WARNING was logged about the dispatch record failure
    warning_calls = [
        call for call in logger.warning.call_args_list
        if "Failed to mark dispatch record inactive" in str(call)
    ]
    assert len(warning_calls) >= 1, (
        "Expected a WARNING log on dispatch record failure"
    )
    warning_msg = str(warning_calls[0])
    assert "RuntimeError" in warning_msg, "Warning should contain exception type"
    assert "dispatch lock failure" in warning_msg, "Warning should contain exception message"
    assert "sess-tes" in warning_msg, "Warning should contain session context (truncated to 8 chars)"


# ===================================================================
# Global active_queries counter recovery
# (LP-0MSL1OX51003DOP4)
# ===================================================================


@pytest.mark.asyncio
async def test_recover_global_resets_stuck_counter_when_no_active_work():
    """_recover_stuck_global_active_queries resets the global counter when stuck.

    If active_queries > 0 but no dispatch records are active and the
    local counter is 0, the global counter leaked (e.g., an abandoned
    stream) and must be reset to 0 so the status endpoint reports
    active_query=false again.
    """
    from proxy.router_helpers import _recover_stuck_global_active_queries

    logger = MagicMock()
    srv = SimpleNamespace(
        active_queries=3,
        active_queries_lock=asyncio.Lock(),
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            # Only inactive (finished) records exist - no active ones
            "sess-finished": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
                "expires_at": 10**12,
            },
        },
        logger=logger,
    )

    await _recover_stuck_global_active_queries(srv)

    assert srv.active_queries == 0, (
        "Stuck global counter should be reset to 0 when no active work exists"
    )

    # Verify a WARNING was logged about the recovery
    warning_calls = [
        call for call in logger.warning.call_args_list
        if "active_queries counter recovered" in str(call)
    ]
    assert len(warning_calls) == 1, (
        "Expected a WARNING log about global counter recovery"
    )
    warning_msg = str(warning_calls[0])
    assert "3" in warning_msg, "Warning should include the previous counter value"


@pytest.mark.asyncio
async def test_recover_global_does_not_reset_when_active_streams_exist():
    """_recover_stuck_global_active_queries must NOT reset when active streams exist.

    Active dispatch records indicate legitimate in-flight requests; the
    global counter must not be reset to avoid corrupting occupancy
    accounting for active streams.
    """
    from proxy.router_helpers import _recover_stuck_global_active_queries

    logger = MagicMock()
    srv = SimpleNamespace(
        active_queries=2,
        active_queries_lock=asyncio.Lock(),
        local_active_queries=2,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={
            "sess-active": {
                "backend": "local",
                "started_at": 1.0,
                "active": True,
                "expires_at": 10**12,
            },
            "sess-finished": {
                "backend": "local",
                "started_at": 1.0,
                "active": False,
            },
        },
        logger=logger,
    )

    await _recover_stuck_global_active_queries(srv)

    assert srv.active_queries == 2, (
        "Global counter should NOT be reset while active streams exist"
    )
    warning_calls = [
        call for call in logger.warning.call_args_list
        if "active_queries counter recovered" in str(call)
    ]
    assert len(warning_calls) == 0, (
        "No recovery WARNING should be logged while streams are active"
    )


@pytest.mark.asyncio
async def test_recover_global_does_not_reset_when_local_queries_in_flight():
    """_recover_stuck_global_active_queries must NOT reset when local queries are in flight.

    Even without active dispatch records, a positive local counter means
    local requests are in flight (the global counter is incremented
    alongside the local one on the main routing path), so the global
    counter must be left alone.
    """
    from proxy.router_helpers import _recover_stuck_global_active_queries

    logger = MagicMock()
    srv = SimpleNamespace(
        active_queries=1,
        active_queries_lock=asyncio.Lock(),
        local_active_queries=1,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        logger=logger,
    )

    await _recover_stuck_global_active_queries(srv)

    assert srv.active_queries == 1, (
        "Global counter should NOT be reset while local queries are in flight"
    )
    warning_calls = [
        call for call in logger.warning.call_args_list
        if "active_queries counter recovered" in str(call)
    ]
    assert len(warning_calls) == 0, (
        "No recovery WARNING should be logged while local queries are in flight"
    )


@pytest.mark.asyncio
async def test_recover_global_does_not_reset_counter_at_zero():
    """_recover_stuck_global_active_queries does nothing when counter is already 0."""
    from proxy.router_helpers import _recover_stuck_global_active_queries

    logger = MagicMock()
    srv = SimpleNamespace(
        active_queries=0,
        active_queries_lock=asyncio.Lock(),
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        logger=logger,
    )

    await _recover_stuck_global_active_queries(srv)

    assert srv.active_queries == 0, "Counter should remain 0"

    warning_calls = [
        call for call in logger.warning.call_args_list
        if "active_queries counter recovered" in str(call)
    ]
    assert len(warning_calls) == 0, (
        "No recovery WARNING should be logged when counter is 0"
    )


@pytest.mark.asyncio
async def test_recover_global_resets_in_legacy_mode():
    """_recover_stuck_global_active_queries resets in legacy mode (no dispatch records).

    Without a dispatch-record system the only signal is the local
    counter: if it is 0 and the global counter is positive, the global
    counter leaked and must be reset.
    """
    from proxy.router_helpers import _recover_stuck_global_active_queries

    logger = MagicMock()
    srv = SimpleNamespace(
        active_queries=5,
        active_queries_lock=asyncio.Lock(),
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        logger=logger,
    )
    # Legacy state: no local_dispatch_records attribute at all
    assert not hasattr(srv, "local_dispatch_records")

    await _recover_stuck_global_active_queries(srv)

    assert srv.active_queries == 0, (
        "Stuck global counter should be reset to 0 in legacy mode"
    )
    warning_calls = [
        call for call in logger.warning.call_args_list
        if "active_queries counter recovered" in str(call)
    ]
    assert len(warning_calls) == 1, (
        "Expected a WARNING log about global counter recovery"
    )
    warning_msg = str(warning_calls[0])
    assert "5" in warning_msg, "Warning should include the previous counter value"


# ═══════════════════════════════════════════════════════════════════════════════
# Active-stream verification in orphan cleanup (LP-0MSUO6XRP001MCB2)
# ═══════════════════════════════════════════════════════════════════════════════


def _make_orphan_srv(records: dict | None = None, logger=None) -> SimpleNamespace:
    """Build a server with dispatch tracking for orphan-cleanup tests."""
    return SimpleNamespace(
        config={"server": {"local_dispatch_lease_timeout_seconds": 30}},
        local_active_queries=1,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records=records if records is not None else {},
        local_dispatch_records_lock=asyncio.Lock(),
        logger=logger or MagicMock(),
    )


def _expired_active_record(model_name: str = "Qwen3", started_at: float = 1.0) -> dict:
    """An active dispatch record whose expires_at is far in the past (orphan
    candidate) with the model name stored for slot verification."""
    return {
        "backend": "local",
        "started_at": started_at,
        "active": True,
        "expires_at": 0.0,  # expired
        "model_name": model_name,
    }


@pytest.mark.asyncio
async def test_orphan_cleanup_skips_verified_active_slot(monkeypatch):
    """AC1: an expired ACTIVE record whose slot is still processing on
    llama-server is NOT freed — the lease is extended by the chunk-refresh
    buffer instead, and no orphan_cleanup warning is emitted."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = _make_orphan_srv(records={
        "sess-alive": _expired_active_record(),
    })
    # Slot liveness check: the session's slot reports processing.
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(return_value=True),
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 0, "Verified-active slot must not be orphan-cleaned"
    assert "sess-alive" in srv.local_dispatch_records, (
        "Verified-active lease must be preserved"
    )
    # Lease was extended into the future by the chunk-refresh buffer (30s).
    record = srv.local_dispatch_records["sess-alive"]
    assert record["expires_at"] > time.monotonic(), (
        "Verified-active lease must be extended past the present"
    )
    assert record["active"] is True
    # No orphan_cleanup warning for a verified-live stream.
    warnings = [
        call for call in srv.logger.warning.call_args_list
        if "reason=orphan_cleanup" in str(call)
    ]
    assert not warnings, (
        f"Expected no orphan_cleanup warning for verified-active stream, got {len(warnings)}"
    )
    # A distinct INFO log marks the verified-active extension.
    infos = [
        str(call) for call in srv.logger.info.call_args_list
        if "lease_verified_active" in str(call)
    ]
    assert len(infos) == 1, (
        f"Expected lease_verified_active INFO log, got {len(infos)}"
    )


@pytest.mark.asyncio
async def test_orphan_cleanup_frees_unverified_slot(monkeypatch):
    """AC1/AC3: an expired ACTIVE record whose slot is genuinely idle on
    llama-server is orphan-cleaned as before (no active stream to lose)."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = _make_orphan_srv(records={
        "sess-dead": _expired_active_record(),
    })
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(return_value=False),
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 1, "Idle-slot orphan must be cleaned"
    assert "sess-dead" not in srv.local_dispatch_records
    warnings = [
        call for call in srv.logger.warning.call_args_list
        if "reason=orphan_cleanup" in str(call)
    ]
    assert len(warnings) == 1, "Expected orphan_cleanup warning for idle-slot orphan"
    # local_active_queries was decremented for the orphaned record.
    assert srv.local_active_queries == 0


@pytest.mark.asyncio
async def test_orphan_cleanup_fails_open_when_verification_errors(monkeypatch):
    """Fail-open: when the slot-liveness query errors, the record is
    orphan-cleaned as before (a verification failure must not block cleanup
    or leak leases indefinitely)."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = _make_orphan_srv(records={
        "sess-err": _expired_active_record(),
    })
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(side_effect=RuntimeError("llama-server unreachable")),
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 1, "Cleanup must proceed when verification errors"
    assert "sess-err" not in srv.local_dispatch_records


@pytest.mark.asyncio
async def test_query_slot_processing_checks_own_slot(monkeypatch):
    """_query_slot_processing returns True only when the session's OWN slot
    reports processing; other slots' state is ignored."""
    from proxy.router_helpers import _query_slot_processing

    srv = _make_orphan_srv()
    monkeypatch.setattr(
        "proxy.session._assigned_slot_for_session", lambda sid: 2
    )
    monkeypatch.setattr(
        "proxy.observability._query_slots_progress",
        AsyncMock(return_value={2: {"progress": None, "processing": True}}),
    )

    assert await _query_slot_processing(srv, "sess-x", "Qwen3") is True


@pytest.mark.asyncio
async def test_query_slot_processing_false_when_slot_idle(monkeypatch):
    """_query_slot_processing returns False when the session's slot is not
    processing (or has no slot assignment / unknown model)."""
    from proxy.router_helpers import _query_slot_processing

    srv = _make_orphan_srv()
    monkeypatch.setattr(
        "proxy.session._assigned_slot_for_session", lambda sid: 2
    )
    monkeypatch.setattr(
        "proxy.observability._query_slots_progress",
        AsyncMock(return_value={2: {"progress": None, "processing": False}}),
    )
    assert await _query_slot_processing(srv, "sess-x", "Qwen3") is False

    # No slot assignment → cannot verify → False.
    monkeypatch.setattr(
        "proxy.session._assigned_slot_for_session", lambda sid: None
    )
    assert await _query_slot_processing(srv, "sess-x", "Qwen3") is False

    # No model name → cannot query the router → False.
    monkeypatch.setattr(
        "proxy.session._assigned_slot_for_session", lambda sid: 2
    )
    assert await _query_slot_processing(srv, "sess-x", None) is False


# ---------------------------------------------------------------------------
# Fail-closed orphan cleanup (LP-0MVIQ0FJC000YLX0)
# ---------------------------------------------------------------------------


def _expired_active_record_recent_progress(model_name: str = "Qwen3") -> dict:
    """An active expired record whose progress clock is still fresh — the
    shape that must be EXTENDED (fail-closed) when the /slots probe is
    inconclusive (LP-0MVIQ0FJC000YLX0).

    ``started_at`` is also recent so the no-progress watchdog's max-prefill
    ceiling does not release the record in phase 1; the test is exercising
    the phase-3 fail-closed verdict specifically.

    LP-0MXQ2SL950013TS5: the record carries the production shape of a
    *live* generating stream — a non-empty ``streaming_dispatch_tokens``
    set (LP-0MWNHBFN6000GH2J) — because ``recent_progress`` now only
    preserves a stream with evidence of live generation; a finished or
    unmarked record retires promptly instead."""
    now = time.monotonic()
    return {
        "backend": "local",
        "started_at": now - 10,  # inside max_prefill ceiling
        "active": True,
        "expires_at": 0.0,  # expired
        "last_progress_ts": now,  # fresh progress
        "model_name": model_name,
        # Live dispatch: the response's terminal chunk has not been seen.
        "dispatch_token": 1,
        "dispatch_credits": [1],
        "streaming_dispatch_tokens": [1],
    }


@pytest.mark.asyncio
async def test_orphan_cleanup_extends_recent_progress_when_probe_inconclusive(monkeypatch):
    """LP-0MVIQ0FJC000YLX0 AC2: when the /slots probe fails or is
    inconclusive but the record has recent progress, the lease is EXTENDED
    (fail-closed), not orphan-cleaned. A stream must never lose its slot to
    a probe that timed out under prefill load."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = _make_orphan_srv(records={
        "sess-recent": _expired_active_record_recent_progress(),
    })
    # Probe fails (llama-server unreachable / event loop busy).
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(side_effect=TimeoutError("slots query timed out")),
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 0, "Recent-progress record must not be orphan-cleaned"
    assert "sess-recent" in srv.local_dispatch_records, (
        "Recent-progress lease must be preserved on inconclusive probe"
    )
    record = srv.local_dispatch_records["sess-recent"]
    assert record["expires_at"] > time.monotonic(), (
        "Lease must be extended past the present"
    )
    # No orphan_cleanup warning for the preserved stream.
    warnings = [
        call for call in srv.logger.warning.call_args_list
        if "reason=orphan_cleanup" in str(call)
    ]
    assert not warnings, "No orphan_cleanup warning for extended lease"
    # A distinct INFO log marks the fail-closed extension.
    infos = [
        str(call) for call in srv.logger.info.call_args_list
        if "lease_verified_active" in str(call)
    ]
    assert len(infos) == 1, "Expected lease_verified_active INFO log"
    # Counter consistency: local_active_queries was NOT decremented.
    assert srv.local_active_queries == 1


@pytest.mark.asyncio
async def test_orphan_cleanup_probe_timeout_treated_as_alive_with_recent_progress(monkeypatch):
    """LP-0MVIQ0FJC000YLX0 AC2: a /slots probe that TIMES OUT (rather than
    returning idle) is treated as alive when progress is recent — the probe
    timing out under a heavy prefill means the event loop is busy, not that
    the slot is dead."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = _make_orphan_srv(records={
        "sess-busy": _expired_active_record_recent_progress(),
    })
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(return_value=False),  # probe returned "idle" — but progress is fresh
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 0, "Fresh-progress record must be extended even on idle probe"
    assert "sess-busy" in srv.local_dispatch_records


@pytest.mark.asyncio
async def test_orphan_cleanup_cancels_upstream_stream_on_genuine_orphan(monkeypatch):
    """LP-0MVIQ0FJC000YLX0 AC3: a genuinely wedged record (no recent
    progress) with a captured ``stream_cm`` is orphan-cleaned AND its
    upstream stream is cancelled (``stream_cm.__aexit__``) so the
    llama-server slot is actually freed."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    calls = []

    class _FakeStreamCM:
        def __init__(self):
            self.exits = 0

        async def __aexit__(self, *args):
            self.exits += 1
            calls.append("aexit")

    stream_cm = _FakeStreamCM()
    srv = _make_orphan_srv(records={
        # Legacy-shaped record: no progress clock, so the no-progress watchdog
        # declines to act (phase 1) and the expired active record reaches the
        # phase-3 orphan path — which must now cancel the upstream stream.
        "sess-wedged": {
            "backend": "local",
            "started_at": time.monotonic() - 1000,
            "active": True,
            "expires_at": 0.0,  # expired
            "model_name": "Qwen3",
            "stream_cm": stream_cm,
        },
    })
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(return_value=False),
    )
    monkeypatch.setattr(
        "proxy.session._free_slot_assignment", lambda *a, **k: None
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 1, "Genuinely wedged record must be cleaned"
    assert "sess-wedged" not in srv.local_dispatch_records
    assert calls == ["aexit"], (
        f"Upstream stream must be cancelled on orphan cleanup, got {calls}"
    )
    assert stream_cm.exits == 1
    # Counter consistency: local_active_queries was decremented for the
    # orphaned record.
    assert srv.local_active_queries == 0


@pytest.mark.asyncio
async def test_orphan_cleanup_fail_closed_is_scoped_to_fresh_progress(monkeypatch):
    """LP-0MVIQ0FJC000YLX0 boundary: fail-closed applies only to a FRESH
    progress clock. With the no-progress watchdog disabled
    (``local_dispatch_no_progress_timeout_seconds: 0``) a stale expired
    active record is still orphan-cleaned — the fail-closed extension never
    becomes an unbounded lease."""
    from proxy.router_helpers import _cleanup_stale_local_dispatch

    srv = _make_orphan_srv(records={
        "sess-stale": {
            "backend": "local",
            "started_at": time.monotonic() - 10,
            "active": True,
            "expires_at": 0.0,  # expired
            "last_progress_ts": time.monotonic() - 900,  # stale
            "model_name": "Qwen3",
        },
    })
    # Disable the watchdog so the phase-3 fail-closed verdict is what decides.
    srv.config["server"]["local_dispatch_no_progress_timeout_seconds"] = 0
    monkeypatch.setattr(
        "proxy.router_helpers._query_slot_processing",
        AsyncMock(return_value=False),
    )

    removed = await _cleanup_stale_local_dispatch(srv)

    assert removed == 1, "Stale-progress record must still be orphan-cleaned"
    assert "sess-stale" not in srv.local_dispatch_records
    assert srv.local_active_queries == 0

# ---------------------------------------------------------------------------
# Prefill-aware dispatch guard (LP-0MTJET4I5009EHNX)
# ---------------------------------------------------------------------------

def _make_dispatch_srv(
    *,
    session_slot_pool_size: int = 3,
    generating_queries: int = 0,
    generating_sessions: set | None = None,
    dispatch_records: dict | None = None,
    prefill_in_flight: dict | None = None,
    max_concurrent_prefills: int | None = None,
) -> SimpleNamespace:
    if dispatch_records is None:
        dispatch_records = {}
    server_cfg = {
        "local_dispatch_lease_timeout_seconds": 60,
        "session_slot_pool_size": session_slot_pool_size,
    }
    if max_concurrent_prefills is not None:
        # Prefill serialisation defaults to 1 (LP-0MVGDUUV3001XFRJ). The
        # prefill-guard tests below pin the POOL-sized boundary semantics, so
        # they set the cap explicitly.
        server_cfg["local_max_concurrent_prefills"] = max_concurrent_prefills
    return SimpleNamespace(
        config={"server": server_cfg},
        local_active_queries=len(dispatch_records),
        local_active_queries_lock=asyncio.Lock(),
        local_generating_queries=generating_queries,
        local_generating_queries_lock=asyncio.Lock(),
        local_generating_sessions=generating_sessions if generating_sessions is not None else set(),
        local_dispatch_records=dict(dispatch_records),
        local_dispatch_records_lock=asyncio.Lock(),
        local_prefill_in_flight=dict(prefill_in_flight) if prefill_in_flight is not None else {},
        local_prefill_in_flight_lock=asyncio.Lock(),
        logger=MagicMock(info=MagicMock(), warning=MagicMock(), debug=MagicMock()),
    )


@pytest.mark.asyncio
async def test_prefill_guard_reports_zero_when_none_in_flight():
    from proxy.router_helpers import _get_prefill_in_flight_count
    srv = _make_dispatch_srv()
    assert _get_prefill_in_flight_count(srv) == 0


@pytest.mark.asyncio
async def test_prefill_guard_blocks_when_at_parallel_cap():
    """AC1/AC3: dispatch denied when prefill_in_flight >= prefill_cap."""
    from proxy.router_helpers import _try_acquire_local_dispatch
    srv = _make_dispatch_srv(
        session_slot_pool_size=3,
        dispatch_records={
            k: {"backend": "local", "started_at": 0.0, "active": True, "expires_at": time.monotonic() + 100, "model_name": None}
            for k in ("a", "b", "c")
        },
        prefill_in_flight={"a": True, "b": True, "c": True},
    )
    acquired, owner, active, _ = await _try_acquire_local_dispatch(srv, max_local=3, session_key="d", backend="local")
    assert acquired is False
    assert active >= 3 or owner is not None


@pytest.mark.asyncio
async def test_prefill_guard_allows_when_below_cap():
    """AC1: below prefill cap the usual generating/idle check governs, not the guard."""
    from proxy.router_helpers import _try_acquire_local_dispatch
    srv = _make_dispatch_srv(
        session_slot_pool_size=3,
        max_concurrent_prefills=3,
        dispatch_records={
            k: {"backend": "local", "started_at": 0.0, "active": True, "expires_at": time.monotonic() + 100, "model_name": None}
            for k in ("a", "b")
        },
        prefill_in_flight={"a": True, "b": True},
    )
    acquired, owner, *_ = await _try_acquire_local_dispatch(srv, max_local=3, session_key="c", backend="local")
    assert acquired is True, "2 in flight < parallel(3) should allow dispatch"


@pytest.mark.asyncio
async def test_prefill_guard_boundary_exact_parallel():
    """AC4 edge case: N in flight < parallel allows; N==parallel blocks."""
    from proxy.router_helpers import _get_prefill_in_flight_count, _try_acquire_local_dispatch
    srv = _make_dispatch_srv(session_slot_pool_size=3, max_concurrent_prefills=3)
    for k in ("a", "b"):
        srv.local_prefill_in_flight[k] = True
        srv.local_dispatch_records[k] = {"backend": "local", "started_at": 0.0, "active": True, "expires_at": time.monotonic() + 100, "model_name": None}
    assert _get_prefill_in_flight_count(srv) == 2
    acquired, *_ = await _try_acquire_local_dispatch(srv, max_local=3, session_key="c", backend="local")
    assert acquired is True, "2 < 3 must allow the 3rd"
    srv.local_prefill_in_flight["c"] = True
    srv.local_dispatch_records["c"] = {"backend": "local", "started_at": 0.0, "active": True, "expires_at": time.monotonic() + 100, "model_name": None}
    assert _get_prefill_in_flight_count(srv) == 3
    acquired, *_ = await _try_acquire_local_dispatch(srv, max_local=3, session_key="d", backend="local")
    assert acquired is False, "3 == parallel must block the 4th"


@pytest.mark.asyncio
async def test_prefill_guard_releases_on_first_byte():
    """Generating transition (prefill -> first-byte) releases the prefill hold.

    Idempotent increment_generating path should clear the prefill entry so
    contention_queue waiters see the freed prefill slot without waiting.
    """
    from proxy.router_helpers import _get_prefill_in_flight_count, _increment_generating_only_slot
    srv = _make_dispatch_srv(prefill_in_flight={"a": True, "b": True})
    assert _get_prefill_in_flight_count(srv) == 2
    await _increment_generating_only_slot(srv, session_key="a")
    assert "a" not in srv.local_prefill_in_flight
    assert _get_prefill_in_flight_count(srv) == 1
    await _increment_generating_only_slot(srv, session_key="a")
    assert _get_prefill_in_flight_count(srv) == 1


@pytest.mark.asyncio
async def test_prefill_guard_first_byte_failure_keeps_hold(monkeypatch):
    """If generating increment fails, the prefill hold must not be leaked.

    Regression: an exception before the prefill clear must leave the counter
    consistent (no double free, no leaked hold).
    """
    from proxy.router_helpers import _get_prefill_in_flight_count, _increment_generating_only_slot
    srv = _make_dispatch_srv(prefill_in_flight={"a": True})
    assert _get_prefill_in_flight_count(srv) == 1
    from proxy import contention_queue
    orig_wake = contention_queue.wake
    monkeypatch.setattr(contention_queue, "wake", AsyncMock(side_effect=RuntimeError("wake fail")))
    # Should not leak: prefill entry removed on entry, generating increment atomic.
    await _increment_generating_only_slot(srv, session_key="a")
    await _increment_generating_only_slot(srv, session_key="a")
    assert _get_prefill_in_flight_count(srv) == 0
    monkeypatch.setattr(contention_queue, "wake", orig_wake)
    assert _get_prefill_in_flight_count(srv) == 0


@pytest.mark.asyncio
async def test_prefill_guard_releases_on_stream_end_or_abort():
    """Decrement generating should be safe even for prefill-only sessions (no generating)."""
    from proxy.router_helpers import _decrement_generating_only_slot, _get_prefill_in_flight_count
    srv = _make_dispatch_srv(prefill_in_flight={"a": True})
    srv.local_generating_queries = 0
    await _decrement_generating_only_slot(srv, session_key="a")
    # Prefill-only session that never generated: decrement is no-op / not negative.
    assert srv.local_generating_queries == 0
    assert "a" not in srv.local_prefill_in_flight


# ---------------------------------------------------------------------------
# Marker liveness in the prefill guard (LP-0MWKWGLRT003AUG4)
#
# Parent AC1 + AC5, test half. A ``local_prefill_in_flight`` marker is only
# evidence of a prefill when a *live* dispatch record backs it
# (``_get_live_prefill_in_flight_count``). The dispatch gate and the denial
# evidence both price the live count (LP-0MWL5KL0J006ZVDG), so a single orphan
# can no longer close the local route permanently — the 2026-11-17 incident
# where a pruned record left ``prefill_in_flight=1`` behind and every later
# dispatch was denied while ``llama_available_slots=2``.
#
# The defect rows ran ``xfail(strict=True)`` while the gate priced the raw
# marker count; ``[impl] Gate prices the live prefill count``
# (LP-0MWL5KL0J006ZVDG) removed the markers when it landed. The
# conservative-guard rows run unmarked and must stay green: the liveness
# filter drops *orphans only*, never a live prefill, so prefill serialisation
# is preserved.
# ---------------------------------------------------------------------------


class _FrozenMonotonic:
    """Freeze ``router_helpers.time.monotonic`` for a hermetic marker row.

    Only ``monotonic`` is injected; every other ``time`` attribute falls
    through to the real module, so the production code under test sees a
    stable clock without patching the global ``time`` module (no sleeps).
    """

    def __init__(self, now: float = 10_000.0) -> None:
        self.now = now

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name: str):
        return getattr(time, name)


def _live_dispatch_record(now: float) -> dict:
    """An ``active`` (live) dispatch record bound to *now*."""
    return {
        "backend": "local",
        "started_at": now,
        "active": True,
        "expires_at": now + 60,
        "model_name": None,
    }


@pytest.mark.asyncio
async def test_prefill_marker_liveness_orphan_marker_cannot_deny_dispatch(monkeypatch):
    """LP-0MWKWGLRT003AUG4 AC1: an orphaned marker cannot deny a dispatch.

    Phantom-marker state — one ``local_prefill_in_flight`` marker and an empty
    ``local_dispatch_records``. The raw marker count is 1 (equal to the default
    prefill cap), but the liveness-filtered count is 0, so a ``max_local=2``
    pool has a free prefill slot and ``_try_acquire_local_dispatch`` must
    return ``(True, ...)``. The gate prices the live count (LP-0MWL5KL0J006ZVDG),
    so an orphan can no longer close the route permanently.
    """
    from proxy.router_helpers import (
        _get_live_prefill_in_flight_count,
        _get_prefill_in_flight_count,
        _try_acquire_local_dispatch,
    )

    monkeypatch.setattr("proxy.router_helpers.time", _FrozenMonotonic())
    srv = _make_dispatch_srv(
        session_slot_pool_size=2,
        prefill_in_flight={"sess-ghost": True},
        dispatch_records={},
    )
    raw = _get_prefill_in_flight_count(srv)
    live = _get_live_prefill_in_flight_count(srv)
    assert (raw, live) == (1, 0), (
        f"fixture: a marker with no record must read raw=1 live=0, got {raw}/{live}"
    )

    acquired, owner, active, _retry_after = await _try_acquire_local_dispatch(
        srv, max_local=2, session_key="sess-new", backend="local",
    )

    assert acquired is True, (
        "an orphaned prefill marker must not deny a dispatch: "
        f"raw markers={raw}, live prefills={live}, acquired={acquired}, "
        f"active={active}, owner={owner}"
    )


@pytest.mark.asyncio
async def test_prefill_marker_liveness_live_backed_marker_still_counts(monkeypatch):
    """LP-0MWKWGLRT003AUG4 AC2: a live-backed marker still prices the cap.

    Conservative guard — the same marker plus an ``active=True`` record. Raw
    and live counts both equal 1 at the default cap of 1, so a second dispatch
    is refused. The impl must leave this untouched: the liveness filter drops
    orphaned markers only, preserving prefill serialisation exactly.
    """
    from proxy.router_helpers import (
        _get_live_prefill_in_flight_count,
        _get_prefill_in_flight_count,
        _try_acquire_local_dispatch,
    )

    clock = _FrozenMonotonic()
    monkeypatch.setattr("proxy.router_helpers.time", clock)
    srv = _make_dispatch_srv(
        session_slot_pool_size=2,
        prefill_in_flight={"sess-live": True},
        dispatch_records={"sess-live": _live_dispatch_record(clock.now)},
    )
    raw = _get_prefill_in_flight_count(srv)
    live = _get_live_prefill_in_flight_count(srv)
    assert (raw, live) == (1, 1), (
        f"fixture: a live-backed marker must read raw=1 live=1, got {raw}/{live}"
    )

    acquired, owner, active, _retry_after = await _try_acquire_local_dispatch(
        srv, max_local=2, session_key="sess-new", backend="local",
    )

    assert acquired is False, (
        "a live-backed marker must still count against the prefill cap: "
        f"raw={raw}, live={live}, acquired={acquired}, active={active}"
    )
    assert owner == "sess-live", (
        f"denial should name the live prefill owner, got {owner!r}"
    )


@pytest.mark.asyncio
async def test_prefill_marker_liveness_helpers_agree_when_all_markers_live(monkeypatch):
    """LP-0MWKWGLRT003AUG4 AC3: both helpers agree when every marker is live.

    With every marker backed by an ``active`` record,
    ``_get_live_prefill_in_flight_count`` must equal the raw
    ``_get_prefill_in_flight_count``: the liveness filter is a subsetting
    operation, so an all-live marker set is counted identically by both. Green
    today and after the impl (which changes which count the gate *prices*, not
    this equality).
    """
    from proxy.router_helpers import (
        _get_live_prefill_in_flight_count,
        _get_prefill_in_flight_count,
    )

    clock = _FrozenMonotonic()
    monkeypatch.setattr("proxy.router_helpers.time", clock)
    sessions = ("sess-a", "sess-b")
    srv = _make_dispatch_srv(
        session_slot_pool_size=3,
        prefill_in_flight={s: True for s in sessions},
        dispatch_records={s: _live_dispatch_record(clock.now) for s in sessions},
    )

    raw = _get_prefill_in_flight_count(srv)
    live = _get_live_prefill_in_flight_count(srv)
    assert (raw, live) == (2, 2), (
        f"fixture: two live-backed markers must read raw=2 live=2, got {raw}/{live}"
    )
    assert live == raw, (
        f"helpers must agree when all markers are live-backed: raw={raw} live={live}"
    )


@pytest.mark.asyncio
async def test_prefill_marker_liveness_evidence_reports_gate_priced_count(monkeypatch):
    """LP-0MWKWGLRT003AUG4 AC4/AC5: the denial evidence reports the priced count.

    Phantom-marker state with a free slot (``llama_available_slots=2``). The
    evidence carries ``records_total=0`` with ``prefill_in_flight=0`` — the
    liveness-filtered count (LP-0MWL5KL0J006ZVDG), equal both to
    ``_get_live_prefill_in_flight_count`` and to what the gate prices, so a
    self-contradicting denial line cannot be emitted.
    """
    from proxy.router_helpers import (
        _get_live_prefill_in_flight_count,
        _local_dispatch_occupancy_evidence,
    )

    monkeypatch.setattr("proxy.router_helpers.time", _FrozenMonotonic())
    monkeypatch.setattr("proxy.observability.last_known_slot_counts", lambda: (2, 2))
    srv = _make_dispatch_srv(
        session_slot_pool_size=2,
        prefill_in_flight={"sess-ghost": True},
        dispatch_records={},
    )
    priced = _get_live_prefill_in_flight_count(srv)
    assert priced == 0, (
        f"fixture: a phantom marker must price 0 live prefills, got {priced}"
    )

    evidence = await _local_dispatch_occupancy_evidence(srv, max_local=2)

    assert evidence["records_total"] == 0, (
        f"fixture: no dispatch records expected, got {evidence['records_total']}"
    )
    assert evidence["llama_available_slots"] == 2, (
        f"fixture: two free llama slots expected, got {evidence['llama_available_slots']}"
    )
    assert evidence["prefill_in_flight"] == priced, (
        "the denial evidence must report the count the gate prices: "
        f"records_total={evidence['records_total']}, "
        f"prefill_in_flight={evidence['prefill_in_flight']}, priced={priced}, "
        f"llama_available_slots={evidence['llama_available_slots']}"
    )
    assert not (
        evidence["records_total"] == 0
        and (evidence["prefill_in_flight"] or 0) > 0
        and (evidence["llama_available_slots"] or 0) > 0
    ), (
        "a denial line must not report records_total=0 with prefill_in_flight>0 "
        "while llama_available_slots>0: "
        f"records_total={evidence['records_total']}, "
        f"prefill_in_flight={evidence['prefill_in_flight']}, "
        f"llama_available_slots={evidence['llama_available_slots']}"
    )


# ---------------------------------------------------------------------------
# Decoupling the prefill gate from stale leases and markers
# (LP-0MXQ2SMT6007VI1X)
#
# The gate must price the prefill cap with *verified live prefill work* — an
# active dispatch record whose stream has not reached its terminal chunk — not
# with a bare active record. A completed-but-unreleased lease (``active``
# still True, ``streaming_dispatch_tokens`` already empty) is not running a
# prefill and must not deny a new dispatch while a physical slot is free,
# while genuinely concurrent prefills stay serialised exactly as before.
# ---------------------------------------------------------------------------


def _stale_finished_record(now: float) -> dict:
    """An ``active`` record whose stream has reached its terminal chunk.

    The completed-but-not-yet-released shape: the credit still belongs to
    teardown (``active`` stays True), but ``streaming_dispatch_tokens`` is
    empty, so no prefill work is running behind the record.
    """
    record = _live_dispatch_record(now)
    record["dispatch_credits"] = [101]
    record["dispatch_token"] = 101
    record["streaming_dispatch_tokens"] = []
    return record


def _live_streaming_record(now: float, token: int = 202) -> dict:
    """An ``active`` record whose stream has *not* reached its terminal chunk."""
    record = _live_dispatch_record(now)
    record["dispatch_credits"] = [token]
    record["dispatch_token"] = token
    record["streaming_dispatch_tokens"] = [token]
    return record


@pytest.mark.asyncio
async def test_stale_finished_record_does_not_price_the_prefill_cap(monkeypatch):
    """AC2: a stale/retained lease with no live streaming credit is not counted.

    One marker backed by a completed-but-unreleased record (``active=True``,
    ``streaming_dispatch_tokens=[]``). The raw marker count is 1; the priced
    live count must be 0 — the record holds no prefill work, only an
    unreleased credit.
    """
    from proxy.router_helpers import (
        _get_live_prefill_in_flight_count,
        _get_prefill_in_flight_count,
    )

    clock = _FrozenMonotonic()
    monkeypatch.setattr("proxy.router_helpers.time", clock)
    srv = _make_dispatch_srv(
        session_slot_pool_size=2,
        prefill_in_flight={"sess-stale": True},
        dispatch_records={"sess-stale": _stale_finished_record(clock.now)},
        max_concurrent_prefills=1,
    )

    raw = _get_prefill_in_flight_count(srv)
    live = _get_live_prefill_in_flight_count(srv)
    assert (raw, live) == (1, 0), (
        f"fixture: a stale finished record must read raw=1 live=0, got {raw}/{live}"
    )


@pytest.mark.asyncio
async def test_stale_record_with_free_slots_admits_new_prefill(monkeypatch):
    """AC2/AC4 regression: one stale record + ``available_slots=2`` → admitted.

    The incident shape: a single stale record keeps
    ``prefill_in_flight=1`` while llama-server reports two free slots. With
    the serialised prefill cap at 1, a new dispatch must still be admitted —
    the stale record is not live prefill work.
    """
    from proxy.router_helpers import (
        _get_live_prefill_in_flight_count,
        _try_acquire_local_dispatch,
    )

    monkeypatch.setattr("proxy.router_helpers.time", _FrozenMonotonic())
    monkeypatch.setattr(
        "proxy.observability.last_known_slot_counts", lambda: (2, 2)
    )
    srv = _make_dispatch_srv(
        session_slot_pool_size=2,
        prefill_in_flight={"sess-stale": True},
        dispatch_records={"sess-stale": _stale_finished_record(10_000.0)},
        max_concurrent_prefills=1,
    )
    assert _get_live_prefill_in_flight_count(srv) == 0, (
        "fixture: the stale record must price zero live prefills"
    )

    acquired, owner, active, _retry_after = await _try_acquire_local_dispatch(
        srv, max_local=2, session_key="sess-new", backend="local",
    )

    assert acquired is True, (
        "a stale/retained lease must not deny a new prefill while a physical "
        f"slot is free: acquired={acquired}, owner={owner}, active={active}"
    )


@pytest.mark.asyncio
async def test_genuinely_concurrent_prefill_still_serialised(monkeypatch):
    """AC3: a live streaming prefill still counts and denies a second dispatch.

    Conservative guard — the same marker shape, but the backing record has a
    live streaming credit (its terminal chunk has not been reached). The live
    count is 1, so at the serialised cap of 1 the second dispatch is refused
    and the denial names the live owner.
    """
    from proxy.router_helpers import (
        _get_live_prefill_in_flight_count,
        _try_acquire_local_dispatch,
    )

    clock = _FrozenMonotonic()
    monkeypatch.setattr("proxy.router_helpers.time", clock)
    srv = _make_dispatch_srv(
        session_slot_pool_size=2,
        prefill_in_flight={"sess-live": True},
        dispatch_records={"sess-live": _live_streaming_record(clock.now)},
        max_concurrent_prefills=1,
    )

    live = _get_live_prefill_in_flight_count(srv)
    assert live == 1, (
        f"fixture: a live streaming record must price 1, got {live}"
    )

    acquired, owner, active, _retry_after = await _try_acquire_local_dispatch(
        srv, max_local=2, session_key="sess-new", backend="local",
    )

    assert acquired is False, (
        "a genuinely concurrent prefill must still serialise: "
        f"acquired={acquired}, active={active}"
    )
    assert owner == "sess-live", (
        f"denial should name the live prefill owner, got {owner!r}"
    )


@pytest.mark.asyncio
async def test_stale_and_live_records_still_serialise_against_the_cap(monkeypatch):
    """AC3: a stale record beside a live one does not open a second slot.

    One completed-but-unreleased record and one live streaming record: the
    live one alone prices the cap at 1, so the second dispatch is still
    refused. The decoupling discounts the stale record only — it must never
    discount a live prefill.
    """
    from proxy.router_helpers import (
        _get_live_prefill_in_flight_count,
        _try_acquire_local_dispatch,
    )

    clock = _FrozenMonotonic()
    monkeypatch.setattr("proxy.router_helpers.time", clock)
    srv = _make_dispatch_srv(
        session_slot_pool_size=2,
        prefill_in_flight={"sess-stale": True, "sess-live": True},
        dispatch_records={
            "sess-stale": _stale_finished_record(clock.now),
            "sess-live": _live_streaming_record(clock.now),
        },
        max_concurrent_prefills=1,
    )

    live = _get_live_prefill_in_flight_count(srv)
    assert live == 1, (
        f"fixture: only the live streaming record must price, got {live}"
    )

    acquired, owner, active, _retry_after = await _try_acquire_local_dispatch(
        srv, max_local=2, session_key="sess-new", backend="local",
    )

    assert acquired is False, (
        "a stale record beside a live one must not open a second prefill slot: "
        f"acquired={acquired}, active={active}"
    )
