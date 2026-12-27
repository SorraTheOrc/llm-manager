"""Hermetic tests for prefill-lease fairness (LP-0MVOJ6KAW004EBV0).

Covers:

- AC1 — a bounded no-first-byte hold: total pre-first-byte lease extension is
  capped at ``local_dispatch_no_first_byte_hold_seconds`` (default
  ``local_prefill_deadline_seconds + local_dispatch_lease_prefill_buffer_seconds``)
  regardless of the extension signal (progress, liveness, in-flight); the
  bound refuses extension and releases the dispatch record + in-flight marker
  so a queued session is admitted. ``0`` disables the cap (rollback).
- AC2 — request-boundary fairness yield: a session that already delivered a
  first byte and re-acquires between turns yields the local gate when another
  session is waiting in the contention queue (release + wake, no mid-stream
  kill); a hold-off keeps it from barging back ahead of the woken waiter.
  ``0`` disables the yield (rollback).
- AC3 — warm-slot affinity: a successful turn's lease re-acquisition is
  unchanged with no queued waiters, and a yielding session keeps its retention
  state (recent owner / first byte) so it re-queues ahead of newcomers.
"""

import asyncio
import copy
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from proxy import contention_queue

BASE_SERVER_CONFIG = {
    "server": {
        "llama_router_mode": False,
        "llama_server_port": 8080,
        "max_concurrent_queries": 4,
        "session_slot_pool_size": 1,
        "llama_request_timeout": 30,
        "local_dispatch_lease_timeout_seconds": 30,
        "local_dispatch_lease_per_token_seconds": 0.0,
        "local_dispatch_lease_max_seconds": 1500,
        "local_dispatch_lease_prefill_poll_seconds": 0.05,
        "local_dispatch_lease_prefill_buffer_seconds": 0.5,
        "local_dispatch_no_progress_timeout_seconds": 180,
        "local_dispatch_max_prefill_seconds": 900,
        "session_single_flight_mode": "bypass",
        "contention_queue_lease_grace_seconds": 300,
    }
}


@pytest.fixture(autouse=True)
def _reset_contention_queue():
    contention_queue.reset()
    yield
    contention_queue.reset()


def _make_srv(records=None, config=None):
    return SimpleNamespace(
        config=(
            config
            if config is not None
            else copy.deepcopy(BASE_SERVER_CONFIG)
        ),
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records=records if records is not None else {},
        local_dispatch_records_lock=asyncio.Lock(),
        local_generating_queries=0,
        local_generating_sessions=set(),
        local_generating_queries_lock=asyncio.Lock(),
        local_prefill_in_flight={},
        local_prefill_in_flight_lock=asyncio.Lock(),
        logger=MagicMock(),
    )


def _log_text(logger) -> str:
    return "\n".join(str(call.args) for call in logger.method_calls)


# ---------------------------------------------------------------------------
# AC1 — no-first-byte hold cap
# ---------------------------------------------------------------------------


def test_no_first_byte_hold_default_derives_from_deadline_plus_buffer():
    from proxy.router_helpers import _get_no_first_byte_hold_seconds

    config = copy.deepcopy(BASE_SERVER_CONFIG)
    config["server"]["local_prefill_deadline_seconds"] = 180
    config["server"]["local_dispatch_lease_prefill_buffer_seconds"] = 30
    srv = _make_srv(config=config)
    assert _get_no_first_byte_hold_seconds(srv) == 210.0

    config["server"]["local_dispatch_no_first_byte_hold_seconds"] = 45
    assert _get_no_first_byte_hold_seconds(srv) == 45.0

    config["server"]["local_dispatch_no_first_byte_hold_seconds"] = 0
    assert _get_no_first_byte_hold_seconds(srv) == 0.0

    # A disabled prefill deadline disables the derived bound too.
    config = copy.deepcopy(BASE_SERVER_CONFIG)
    config["server"]["local_prefill_deadline_seconds"] = 0
    assert _get_no_first_byte_hold_seconds(_make_srv(config=config)) == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "progress_result",
    [
        (5000, False),   # numeric progress advancing
        (None, True),    # slot liveness only
        (None, False),   # in-flight marker only (slots unobservable)
    ],
    ids=["numeric_progress", "liveness", "in_flight"],
)
async def test_no_first_byte_hold_cap_refuses_all_signals_and_releases_gate(
    monkeypatch, progress_result
):
    from proxy.router_helpers import (
        _extend_lease_during_prefill,
        _try_acquire_local_dispatch,
    )

    config = copy.deepcopy(BASE_SERVER_CONFIG)
    config["server"]["local_dispatch_no_first_byte_hold_seconds"] = 50
    now = time.monotonic()
    srv = _make_srv(
        records={
            "holder": {
                "backend": "local",
                "started_at": now - 100.0,
                "no_first_byte_hold_started_at": now - 100.0,
                "active": True,
                "expires_at": now + 0.3,
                "last_progress": 0,
                "last_progress_ts": now - 100.0,
            },
        },
        config=config,
    )
    srv.local_prefill_in_flight = {"holder": True}
    srv.local_active_queries = 1
    monkeypatch.setattr(
        "proxy.router_helpers._query_prefill_progress",
        AsyncMock(return_value=progress_result),
    )

    last_progress, extended = await _extend_lease_during_prefill(
        srv,
        "holder",
        llama_port=8080,
        slot_id=0,
        last_progress=0,
        prefill_in_flight=True,
    )

    assert extended is False
    assert last_progress == (5000 if progress_result[0] is not None else 0)
    assert "holder" not in srv.local_dispatch_records, (
        "the record must be released at the hold bound"
    )
    assert "holder" not in srv.local_prefill_in_flight
    assert "lease_hold_cap_exceeded" in _log_text(srv.logger)
    assert "no_first_byte_hold_cap" in _log_text(srv.logger)

    # The gate is free, so a queued other session is admitted.
    acquired, _owner, _count, _retry = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="waiter",
        backend="local",
        model_name="test-model",
    )
    assert acquired is True


@pytest.mark.asyncio
async def test_no_first_byte_hold_cap_zero_restores_unbounded_extension(monkeypatch):
    from proxy.router_helpers import _extend_lease_during_prefill

    config = copy.deepcopy(BASE_SERVER_CONFIG)
    config["server"]["local_dispatch_no_first_byte_hold_seconds"] = 0
    now = time.monotonic()
    srv = _make_srv(
        records={
            "holder": {
                "backend": "local",
                "started_at": now - 1000.0,
                "active": True,
                "expires_at": now + 0.3,
                "last_progress": 0,
                "last_progress_ts": now - 500.0,
            },
        },
        config=config,
    )
    srv.local_prefill_in_flight = {"holder": True}
    monkeypatch.setattr(
        "proxy.router_helpers._query_prefill_progress",
        AsyncMock(return_value=(None, False)),
    )

    _, extended = await _extend_lease_during_prefill(
        srv,
        "holder",
        llama_port=8080,
        slot_id=0,
        last_progress=0,
        prefill_in_flight=True,
    )
    assert extended is True
    assert "holder" in srv.local_dispatch_records


@pytest.mark.asyncio
async def test_no_first_byte_hold_cap_does_not_apply_after_first_byte(monkeypatch):
    from proxy.router_helpers import _extend_lease_during_prefill

    config = copy.deepcopy(BASE_SERVER_CONFIG)
    config["server"]["local_dispatch_no_first_byte_hold_seconds"] = 50
    now = time.monotonic()
    srv = _make_srv(
        records={
            "served": {
                "backend": "local",
                "started_at": now - 500.0,
                "active": True,
                "expires_at": now + 0.3,
                "first_byte_seen": True,
                "last_progress": 0,
                "last_progress_ts": now,
            },
        },
        config=config,
    )
    monkeypatch.setattr(
        "proxy.router_helpers._query_prefill_progress",
        AsyncMock(return_value=(None, True)),
    )
    _, extended = await _extend_lease_during_prefill(
        srv,
        "served",
        llama_port=8080,
        slot_id=0,
        last_progress=0,
    )
    assert extended is True
    assert "served" in srv.local_dispatch_records


# ---------------------------------------------------------------------------
# AC2 — request-boundary fairness yield for first-byte sessions
# ---------------------------------------------------------------------------


async def _start_queued_waiter(session_id="B"):
    state = {"slot_free": False}
    task = asyncio.create_task(
        contention_queue.wait_for_local_slot(
            max_wait_seconds=5.0,
            max_depth=4,
            slot_free_check=lambda: state["slot_free"],
            session_id=session_id,
        )
    )
    for _ in range(20):
        if contention_queue.other_session_waiter_count("A") > 0:
            break
        await asyncio.sleep(0.001)
    assert contention_queue.other_session_waiter_count("A") == 1
    return task, state


@pytest.mark.asyncio
async def test_returning_first_byte_session_yields_to_queued_other_session():
    from proxy.router_helpers import _try_acquire_local_dispatch

    config = copy.deepcopy(BASE_SERVER_CONFIG)
    now = time.monotonic()
    srv = _make_srv(
        records={
            # Holder A finished its turn: an idle retained lease from a
            # successful turn that already delivered a first byte.
            "A": {
                "backend": "local",
                "started_at": now - 5.0,
                "active": False,
                "expires_at": now + 25.0,
                "first_byte_seen": True,
                "dispatch_credits": [],
            },
        },
        config=config,
    )
    contention_queue.note_local_grant("A", now=now)
    contention_queue.note_local_first_byte("A", now=now)
    waiter_task, state = await _start_queued_waiter("B")

    request = SimpleNamespace()
    acquired, _owner, _count, _retry = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="A",
        backend="local",
        model_name="test-model",
        request=request,
    )

    assert acquired is False, "the returning session must yield to the waiter"
    assert getattr(request, "_local_fairness_yield", False) is True
    assert "A" not in srv.local_dispatch_records, (
        "the yielded idle lease must be released so the slot is free"
    )
    assert contention_queue.in_fairness_yield_holdoff("A")
    assert "local_dispatch_yield" in _log_text(srv.logger)

    # The queued other session now observes a free slot and is admitted.
    state["slot_free"] = True
    elapsed = await asyncio.wait_for(waiter_task, timeout=2.0)
    assert elapsed is not None
    acquired_b, _owner_b, _count_b, _retry_b = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="B",
        backend="local",
        model_name="test-model",
    )
    assert acquired_b is True
    assert "B" in srv.local_dispatch_records


@pytest.mark.asyncio
async def test_fairness_yield_holdoff_prevents_immediate_reacquire():
    from proxy.router_helpers import _try_acquire_local_dispatch

    config = copy.deepcopy(BASE_SERVER_CONFIG)
    config["server"]["local_dispatch_fairness_yield_holdoff_seconds"] = 30
    now = time.monotonic()
    srv = _make_srv(config=config)
    contention_queue.note_local_grant("A", now=now)
    contention_queue.note_local_first_byte("A", now=now)
    contention_queue.note_fairness_yield("A", 30.0, now=now)

    # No other waiter now, but the hold-off still blocks the immediate retry.
    acquired, *_ = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="A",
        backend="local",
        model_name="test-model",
        request=SimpleNamespace(),
    )
    assert acquired is False

    # Once the hold-off elapses the session re-acquires normally.
    contention_queue.note_fairness_yield("A", -1.0, now=now)
    contention_queue._fairness_yield_until["A"] = time.monotonic() - 1.0
    acquired, *_ = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="A",
        backend="local",
        model_name="test-model",
        request=SimpleNamespace(),
    )
    assert acquired is True


@pytest.mark.asyncio
async def test_fairness_yield_disabled_by_zero_knob():
    from proxy.router_helpers import _try_acquire_local_dispatch

    config = copy.deepcopy(BASE_SERVER_CONFIG)
    config["server"]["local_dispatch_fairness_yield_holdoff_seconds"] = 0
    now = time.monotonic()
    srv = _make_srv(
        records={
            "A": {
                "backend": "local",
                "started_at": now - 5.0,
                "active": False,
                "expires_at": now + 25.0,
                "first_byte_seen": True,
                "dispatch_credits": [],
            },
        },
        config=config,
    )
    contention_queue.note_local_grant("A", now=now)
    contention_queue.note_local_first_byte("A", now=now)
    waiter_task, state = await _start_queued_waiter("B")

    acquired, *_ = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="A",
        backend="local",
        model_name="test-model",
        request=SimpleNamespace(),
    )
    assert acquired is True, "knob 0 restores unconditional same-session re-acquire"
    assert contention_queue.other_session_waiter_count("A") == 1
    state["slot_free"] = True
    contention_queue._waiters.clear()
    waiter_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter_task


@pytest.mark.asyncio
async def test_streaming_holder_is_not_yielded_mid_stream():
    from proxy.router_helpers import _try_acquire_local_dispatch

    config = copy.deepcopy(BASE_SERVER_CONFIG)
    config["server"]["session_slot_pool_size"] = 2
    now = time.monotonic()
    srv = _make_srv(
        records={
            "A": {
                "backend": "local",
                "started_at": now - 1.0,
                "active": True,
                "expires_at": now + 30.0,
                "first_byte_seen": True,
                "dispatch_credits": [11],
                "streaming_dispatch_tokens": [11],
            },
        },
        config=config,
    )
    contention_queue.note_local_grant("A", now=now)
    contention_queue.note_local_first_byte("A", now=now)
    waiter_task, state = await _start_queued_waiter("B")

    # A same-session re-acquisition while its own response is still streaming
    # is genuine in-flight work and is not a between-turn yield.
    acquired, *_ = await _try_acquire_local_dispatch(
        srv,
        max_local=2,
        session_key="A",
        backend="local",
        model_name="test-model",
        request=SimpleNamespace(),
    )
    assert acquired is True
    # The producing stream's lease/record is untouched: no mid-stream release.
    record = srv.local_dispatch_records["A"]
    assert record["active"] is True
    assert 11 in record["streaming_dispatch_tokens"]
    state["slot_free"] = True
    contention_queue._waiters.clear()
    waiter_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter_task


@pytest.mark.asyncio
async def test_within_request_redispatch_is_not_yielded():
    from proxy.router_helpers import _try_acquire_local_dispatch

    config = copy.deepcopy(BASE_SERVER_CONFIG)
    now = time.monotonic()
    srv = _make_srv(
        records={
            "A": {
                "backend": "local",
                "started_at": now - 1.0,
                "active": False,
                "expires_at": now + 25.0,
                "first_byte_seen": True,
                "dispatch_credits": [],
            },
        },
        config=config,
    )
    contention_queue.note_local_grant("A", now=now)
    contention_queue.note_local_first_byte("A", now=now)
    waiter_task, state = await _start_queued_waiter("B")

    request = SimpleNamespace(_local_dispatch_token=123)
    acquired, *_ = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="A",
        backend="local",
        model_name="test-model",
        request=request,
    )
    assert acquired is True
    assert not getattr(request, "_local_fairness_yield", False)
    state["slot_free"] = True
    contention_queue._waiters.clear()
    waiter_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter_task


# ---------------------------------------------------------------------------
# AC3 — warm-slot affinity preserved
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_successful_turn_reacquires_without_waiters_unchanged():
    from proxy.router_helpers import _try_acquire_local_dispatch

    now = time.monotonic()
    srv = _make_srv(
        records={
            "A": {
                "backend": "local",
                "started_at": now - 5.0,
                "active": False,
                "expires_at": now + 25.0,
                "first_byte_seen": True,
                "dispatch_credits": [],
                "model_name": "test-model",
            },
        }
    )
    contention_queue.note_local_grant("A", now=now)
    contention_queue.note_local_first_byte("A", now=now)

    acquired, *_ = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="A",
        backend="local",
        model_name="test-model",
        request=SimpleNamespace(),
    )
    assert acquired is True, (
        "a successful turn still re-acquires its retained slot when nobody queues"
    )
    assert contention_queue.is_recent_local_owner("A", 300, now=now + 1.0)
    assert srv.local_dispatch_records["A"]["active"] is True


@pytest.mark.asyncio
async def test_yield_preserves_retention_state_for_warm_slot_affinity():
    from proxy.router_helpers import _try_acquire_local_dispatch

    now = time.monotonic()
    srv = _make_srv(
        records={
            "A": {
                "backend": "local",
                "started_at": now - 5.0,
                "active": False,
                "expires_at": now + 25.0,
                "first_byte_seen": True,
                "dispatch_credits": [],
            },
        }
    )
    contention_queue.note_local_grant("A", now=now)
    contention_queue.note_local_first_byte("A", now=now)
    waiter_task, state = await _start_queued_waiter("B")

    acquired, *_ = await _try_acquire_local_dispatch(
        srv,
        max_local=1,
        session_key="A",
        backend="local",
        model_name="test-model",
        request=SimpleNamespace(),
    )
    assert acquired is False
    assert contention_queue.is_recent_local_owner("A", 300, now=now + 1.0), (
        "the yielding session keeps its recent-owner retention priority"
    )
    assert contention_queue.has_recent_local_first_byte(
        "A", 300, now=now + 1.0
    )
    state["slot_free"] = True
    await asyncio.wait_for(waiter_task, timeout=2.0)
