"""Release the local dispatch lease at the terminal chunk, before slow cleanup.

Parent LP-0MXQ2S74L0063ED9 (AC1, AC6); implementation item
LP-0MXQ2SJNQ004OGE4.

Why this test exists
--------------------

A completed local streaming turn kept its dispatch credit, lease record, slot
assignment and ``local_prefill_in_flight`` marker until
``router._cleanup_after_request`` ran in the stream generator's ``finally`` —
after ``_update_session_and_slot`` (the slot snapshot save, observed
10-25 s), ``cm.__aexit__`` and ``client.aclose()``. A cancellation during that
window could therefore leak the whole lease, and even without one the pool was
held for the slow tail.

The turn is logically over at its **terminal chunk** (``finish_reason`` /
``[DONE]``). The router now performs the synchronous logical release there —
claim/release the dispatch credit (token-scoped, exactly-once), retire the
record when that was its last credit (``lease_released
reason=virtual_slot_turn_end``), hand back the session's slot assignment, pop
the prefill marker and wake the contention queue — and leaves the history
update, slot save, upstream close and client close after it.

Acceptance-criterion map
------------------------

- **AC1** — ``test_terminal_chunk_releases_before_slow_slot_save`` observes
  ``lease_released session=... reason=virtual_slot_turn_end`` at the terminal
  chunk, before the slow slot save runs and before the upstream/client close.
- **AC2** — the same row asserts the ``local_prefill_in_flight`` marker is
  cleared at that point and the contention queue was woken.
- **AC3** — the slow slot save is blocked on an event; the release is already
  complete when the save is entered, so neither the save nor the connection
  teardown can delay it.
- **AC4** — that is the deliberately slow slot-save regression row.
- **AC5** — ``test_terminal_release_cannot_double_claim_a_sibling_credit``
  pins that the terminal release is token-scoped and the later
  ``_cleanup_after_request`` pass cannot consume a sibling dispatch's credit on
  a shared record (the exactly-once invariant).

The harness idioms are reused from ``test_local_active_queries_invariant`` /
``test_local_dispatch_stream_finished_marking`` (the real ``proxy_to_local``
streaming path over a paced fake upstream, with no wall-clock sleeps).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import proxy.contention_queue as contention_queue
import proxy.router as router
import proxy.router_helpers as helpers
import proxy.server as server
import pytest
from fastapi.responses import StreamingResponse
from test_local_active_queries_invariant import (
    _CONTENT_CHUNK,
    _DONE,
    _FINISH_CHUNK,
    _drive,
    _install_server,
    _PacedUpstream,
    _patch_router,
    _wait,
)
from test_local_active_queries_invariant import (
    _Request as _StreamRequest,
)

from proxy import session as session_mod

ENDPOINT = "http://localhost:8080"
POOL = 2
MODEL = "Qwen3"
SESSION = "sess-terminal-release"
SIBLING_SESSION = "sess-terminal-release-sibling"


def _info_lines(logger: MagicMock) -> list[str]:
    """Render ``logger.info`` calls back into their formatted lines."""
    lines: list[str] = []
    for call in getattr(logger, "info").call_args_list:
        template = str(call.args[0]) if call.args else ""
        args = call.args[1:]
        if args and "%" in template:
            try:
                lines.append(template % args)
                continue
            except (TypeError, ValueError):
                pass
        lines.append(template + (" " + " ".join(str(a) for a in args) if args else ""))
    return lines


def _install_vslot_server(monkeypatch) -> None:
    helpers._reset_prefill_thrash_cooldowns()
    _install_server(monkeypatch)
    # The shipped default: the virtual-slot scheduler is enabled, so an
    # explicit session's record retires with reason=virtual_slot_turn_end.
    server.config["server"]["session_virtual_slot_enabled"] = True
    server.config["server"]["session_slot_pool_size"] = POOL
    server.config["server"]["local_max_concurrent_prefills"] = POOL


def _count_wakes(monkeypatch) -> list[int]:
    """Spy on ``contention_queue.wake`` while still running the real wake."""
    calls: list[int] = []
    real_wake = contention_queue.wake

    async def _counting_wake(count: int = 1) -> None:
        calls.append(count)
        await real_wake(count)

    monkeypatch.setattr(contention_queue, "wake", _counting_wake)
    return calls


@pytest.mark.asyncio
async def test_terminal_chunk_releases_before_slow_slot_save(monkeypatch):
    """AC1-AC4: the logical release lands at the terminal chunk, before the save.

    The slot save (``_update_session_and_slot``) is deliberately slow — it
    blocks on an event — and the test asserts that when it is entered the
    lease record, credit, slot assignment and ``local_prefill_in_flight``
    marker are already released. The ``lease_released reason=
    virtual_slot_turn_end`` line is emitted at the terminal chunk, before the
    save and the upstream/client close.
    """
    _install_vslot_server(monkeypatch)
    wakes = _count_wakes(monkeypatch)

    saved_slot_owners = dict(session_mod._slot_owners)
    saved_bound_at = dict(session_mod._slot_bound_at)
    try:
        # Give the session a real slot assignment and a prefill marker so the
        # terminal release has both to hand back.
        slot_id = session_mod._slot_id_for_session(SESSION, POOL)
        assert slot_id is not None
        assert session_mod._assigned_slot_for_session(SESSION) == slot_id
        server.local_prefill_in_flight[SESSION] = True

        upstream = _PacedUpstream()
        sent: list[tuple[str, dict]] = []
        _patch_router(monkeypatch, {SESSION: upstream}, sent)

        save_entered = asyncio.Event()
        save_finished = asyncio.Event()
        observed_at_save: dict = {}

        async def _slow_update_session_and_slot(*_args, **_kwargs):
            # Snapshot the world while the slow save is deliberately still
            # incomplete: the release must already have happened.
            observed_at_save["records"] = dict(server.local_dispatch_records)
            observed_at_save["local_active_queries"] = server.local_active_queries
            observed_at_save["marker_present"] = (
                SESSION in server.local_prefill_in_flight
            )
            observed_at_save["slot_assigned"] = (
                session_mod._assigned_slot_for_session(SESSION)
            )
            observed_at_save["lease_released"] = [
                line
                for line in _info_lines(server.logger)
                if "lease_released" in line
                and SESSION in line
                and "reason=virtual_slot_turn_end" in line
            ]
            save_entered.set()
            await save_finished.wait()

        monkeypatch.setattr(
            router, "_update_session_and_slot", _slow_update_session_and_slot
        )

        request = _StreamRequest(SESSION, SESSION)
        task = asyncio.create_task(_drive(request))

        await _wait(upstream.parked, "first-byte park")
        key = next(iter(server.local_dispatch_records))
        record = server.local_dispatch_records[key]
        token = record["dispatch_token"]
        assert record["dispatch_credits"] == [token]
        assert server.local_active_queries == 1

        upstream.push(_CONTENT_CHUNK)
        upstream.parked.clear()
        await _wait(upstream.parked, "content chunk consumed")

        # The terminal chunk: the logical release happens NOW, while the
        # generator is still streaming and no post-stream work has begun.
        upstream.push(_FINISH_CHUNK)
        upstream.parked.clear()
        await _wait(upstream.parked, "finish chunk consumed")

        assert server.local_dispatch_records == {}, (
            "the terminal chunk must retire the dispatch record: "
            f"{server.local_dispatch_records}"
        )
        assert server.local_active_queries == 0, (
            "the terminal chunk must release the dispatch credit: "
            f"local_active_queries={server.local_active_queries}"
        )
        assert SESSION not in server.local_prefill_in_flight, (
            "the terminal chunk must pop the local_prefill_in_flight marker: "
            f"{server.local_prefill_in_flight}"
        )
        assert session_mod._assigned_slot_for_session(SESSION) is None, (
            "the terminal chunk must free the session's slot assignment: "
            f"{session_mod._slot_owners}"
        )
        lease_lines = [
            line
            for line in _info_lines(server.logger)
            if "lease_released" in line
            and SESSION in line
            and "reason=virtual_slot_turn_end" in line
        ]
        assert len(lease_lines) == 1, (
            "the terminal chunk must log lease_released "
            f"reason=virtual_slot_turn_end exactly once, got {lease_lines}"
        )
        assert wakes, (
            "the terminal-chunk release must wake the contention queue"
        )
        assert not save_entered.is_set(), (
            "the slow slot save must not have started before the terminal "
            "release was complete"
        )

        # End the upstream stream: the generator enters its ``finally`` and
        # runs the deliberately slow slot save.
        upstream.push(_DONE)
        upstream.end()
        await _wait(save_entered, "slow slot save entered")

        assert observed_at_save["records"] == {}, (
            "the lease record must be released before the slot save runs: "
            f"{observed_at_save}"
        )
        assert observed_at_save["local_active_queries"] == 0, (
            "the dispatch credit must be released before the slot save runs: "
            f"{observed_at_save}"
        )
        assert observed_at_save["marker_present"] is False, (
            "the prefill marker must be cleared before the slot save runs: "
            f"{observed_at_save}"
        )
        assert observed_at_save["slot_assigned"] is None, (
            "the slot assignment must be freed before the slot save runs: "
            f"{observed_at_save}"
        )
        assert len(observed_at_save["lease_released"]) == 1, (
            "lease_released reason=virtual_slot_turn_end must be logged before "
            f"the slot save runs: {observed_at_save}"
        )

        # Unblock the slow save and let the stream finish; the teardown must
        # not release or log a second time.
        save_finished.set()
        result, received = await asyncio.wait_for(task, timeout=10)
        assert isinstance(result, StreamingResponse)
        assert result.status_code == 200
        assert _CONTENT_CHUNK in received
        assert server.local_active_queries == 0
        lease_lines = [
            line
            for line in _info_lines(server.logger)
            if "lease_released" in line
            and SESSION in line
            and "reason=virtual_slot_turn_end" in line
        ]
        assert len(lease_lines) == 1, (
            "the later end-of-request cleanup must not log a second release: "
            f"{lease_lines}"
        )
    finally:
        session_mod._slot_owners.clear()
        session_mod._slot_owners.update(saved_slot_owners)
        session_mod._slot_bound_at.clear()
        session_mod._slot_bound_at.update(saved_bound_at)


@pytest.mark.asyncio
async def test_terminal_release_cannot_double_claim_a_sibling_credit(monkeypatch):
    """AC5: the terminal release is token-scoped and the cleanup is idempotent.

    Two overlapping dispatches of one session share one record with two
    credits. The first dispatch's terminal release claims only its own credit
    and leaves the sibling's credit/record intact; the later
    ``_cleanup_after_request`` pass for the same request must not claim a
    *second* credit (the untracked `pop(0)` fallback in
    ``_claim_local_dispatch_credit`` would otherwise consume the sibling's).
    The sibling's own cleanup then retires the record and logs the release once.
    """
    _install_vslot_server(monkeypatch)

    request_a = SimpleNamespace()
    await helpers._increment_active_queries(server)
    await helpers._increment_local_active_queries(
        server,
        session_key=SESSION,
        backend=ENDPOINT,
        model_name=MODEL,
        request=request_a,
    )
    request_b = SimpleNamespace()
    await helpers._increment_active_queries(server)
    await helpers._increment_local_active_queries(
        server,
        session_key=SESSION,
        backend=ENDPOINT,
        model_name=MODEL,
        request=request_b,
    )

    record_key = (ENDPOINT, SESSION)
    record = server.local_dispatch_records[record_key]
    token_a = request_a._local_dispatch_token
    token_b = request_b._local_dispatch_token
    assert token_a != token_b
    assert record["dispatch_credits"] == [token_a, token_b]
    assert server.local_active_queries == 2

    # AC1/AC2: the terminal-chunk logical release of dispatch A.
    performed = await helpers._release_local_dispatch_lease(
        server,
        SESSION,
        endpoint=ENDPOINT,
        request=request_a,
        session_explicit=True,
    )
    assert performed is True
    assert server.local_active_queries == 1, (
        "only this dispatch's credit may be released: "
        f"local_active_queries={server.local_active_queries}"
    )
    assert server.local_dispatch_records[record_key] is record
    assert record["dispatch_credits"] == [token_b], (
        "the sibling dispatch's credit must survive the terminal release: "
        f"{record['dispatch_credits']}"
    )
    assert record["active"] is True
    assert not [
        line
        for line in _info_lines(server.logger)
        if "lease_released" in line and SESSION in line
    ], "a record still holding a sibling credit must not be retired yet"

    # The later end-of-request cleanup for the same request is a no-op for the
    # lease: no second claim, no second log.
    await router._cleanup_after_request(
        server,
        SESSION,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        request=request_a,
        backend=ENDPOINT,
    )
    assert server.local_active_queries == 1, (
        "the end-of-request cleanup must not claim a second credit: "
        f"local_active_queries={server.local_active_queries}"
    )
    assert record["dispatch_credits"] == [token_b]
    assert not [
        line
        for line in _info_lines(server.logger)
        if "lease_released" in line and SESSION in line
    ]

    # The sibling's own end-of-request cleanup releases its credit and retires
    # the record.
    await router._cleanup_after_request(
        server,
        SESSION,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        request=request_b,
        backend=ENDPOINT,
    )
    assert server.local_active_queries == 0
    assert server.local_dispatch_records == {}
    lease_lines = [
        line
        for line in _info_lines(server.logger)
        if "lease_released" in line and SESSION in line
    ]
    assert len(lease_lines) == 1, (
        f"the record retires exactly once, got {lease_lines}"
    )
    assert "reason=virtual_slot_turn_end" in lease_lines[0]
