"""Post-stream cleanup is cancellation-proof (LP-0MXQ2SKGF006ASEQ).

Parent LP-0MXQ2S74L0063ED9 (AC2, AC6); implementation item
LP-0MXQ2SKGF006ASEQ.

Why this test exists
--------------------

The streaming generator's ``finally`` cleanup awaits the slot save
(``_update_session_and_slot``), the upstream ``cm.__aexit__`` and
``client.aclose()`` before it runs ``_cleanup_after_request``. Those awaits
were only wrapped in ``except (TimeoutError, Exception)`` — which does NOT
catch ``asyncio.CancelledError``. A client that closes its connection
immediately after the final chunk (the disconnect reaper cancelling the
request task) therefore interrupted the cleanup, propagated the cancellation
and skipped ``_cleanup_after_request`` — leaking the dispatch credit, the
lease record, the slot assignment, the ``local_prefill_in_flight`` marker and
the per-request counters until the 180 s ``decode_stalled`` sweep reclaimed
the record as an already-completed turn.

The fix follows the existing pre-first-byte disconnect-release pattern
(``_release_client_disconnect_dispatch`` synchronous + detached
``_cleanup_after_request``): cancellation anywhere in the post-stream cleanup
still releases the dispatch synchronously and schedules the remaining
accounting as a detached task, then lets the cancellation propagate.

Acceptance-criterion map
------------------------

- **AC1** — ``test_cancel_during_slot_save_releases_the_dispatch`` cancels the
  request task while it is blocked inside the slow slot save on an aborted
  turn (the release has NOT run yet) and asserts the dispatch credit, lease
  record, slot assignment, prefill marker and counters are all released.
- **AC2** — ``test_client_close_just_after_the_final_chunk_leaves_no_lease``
  closes the stream immediately after the terminal chunk, cancels during the
  cleanup and asserts no active lease lingers and no ``decode_stalled`` line
  is emitted for the turn.
- **AC3** — the three cancellation windows: slot save
  (``test_cancel_during_slot_save_releases_the_dispatch``), upstream
  ``__aexit__`` (``test_cancel_during_upstream_aexit_still_cleans_up``) and
  immediately after the terminal chunk
  (``test_client_close_just_after_the_final_chunk_leaves_no_lease``).

The harness idioms (real ``proxy_to_local`` streaming path over a paced fake
upstream, no wall-clock sleeps) are reused from
``test_local_active_queries_invariant`` / ``test_local_dispatch_terminal_release``.
"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import proxy.router as router
import proxy.router_helpers as helpers
import proxy.server as server
import pytest
from fastapi.responses import StreamingResponse
from test_local_active_queries_invariant import (
    _CM,
    _CONTENT_CHUNK,
    _DONE,
    _FINISH_CHUNK,
    _install_server,
    _PacedUpstream,
    _patch_router,
    _Request,
    _wait,
)

from proxy import session as session_mod

POOL = 2
SESSION = "sess-post-stream-cancel"


# ---------------------------------------------------------------------------
# Harness helpers
# ---------------------------------------------------------------------------


def _install_vslot_server(monkeypatch) -> None:
    helpers._reset_prefill_thrash_cooldowns()
    _install_server(monkeypatch)
    # The shipped default: the virtual-slot scheduler is enabled, so an
    # explicit session's record retires with reason=virtual_slot_turn_end.
    server.config["server"]["session_virtual_slot_enabled"] = True
    server.config["server"]["session_slot_pool_size"] = POOL
    server.config["server"]["local_max_concurrent_prefills"] = POOL


@pytest.fixture
def assigned_slot():
    """Give SESSION a real slot assignment and a prefill marker.

    Restores the session module's slot registries afterwards so the rows are
    hermetic.
    """
    saved_owners = dict(session_mod._slot_owners)
    saved_bound_at = dict(session_mod._slot_bound_at)
    try:
        session_mod._slot_owners.clear()
        session_mod._slot_bound_at.clear()
        assert session_mod._slot_id_for_session(SESSION, POOL) is not None
        assert session_mod._assigned_slot_for_session(SESSION) is not None
        yield
    finally:
        session_mod._slot_owners.clear()
        session_mod._slot_owners.update(saved_owners)
        session_mod._slot_bound_at.clear()
        session_mod._slot_bound_at.update(saved_bound_at)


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


async def _drain_detached() -> None:
    """Wait for every detached release task (and the tasks they spawn)."""
    for _ in range(20):
        pending = [t for t in list(helpers._detached_release_tasks) if not t.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            continue
        await asyncio.sleep(0)
        pending = [t for t in list(helpers._detached_release_tasks) if not t.done()]
        if not pending:
            return
    raise AssertionError("detached release tasks did not settle")


def _assert_dispatch_released() -> None:
    """The full AC1 release set: credit, record, slot, marker and counters."""
    assert server.local_dispatch_records == {}, (
        "no dispatch lease record may linger after the cancelled cleanup: "
        f"{server.local_dispatch_records}"
    )
    assert server.local_active_queries == 0, (
        "the dispatch credit must be released: "
        f"local_active_queries={server.local_active_queries}"
    )
    assert server.active_queries == 0, (
        "the per-request active_queries counter must be decremented: "
        f"active_queries={server.active_queries}"
    )
    assert sum(server.per_model_queries.values()) == 0, (
        "the per-model counter must be decremented: "
        f"{server.per_model_queries}"
    )
    assert SESSION not in server.local_prefill_in_flight, (
        "the local_prefill_in_flight marker must be popped: "
        f"{server.local_prefill_in_flight}"
    )
    assert session_mod._assigned_slot_for_session(SESSION) is None, (
        "the session's slot assignment must be freed: "
        f"{session_mod._slot_owners}"
    )


def _assert_single_lease_release(*, reason: str | None = None) -> list[str]:
    lines = [
        line
        for line in _info_lines(server.logger)
        if "lease_released" in line and SESSION in line
    ]
    assert len(lines) == 1, (
        f"the lease must be released exactly once, got {lines}"
    )
    if reason is not None:
        assert f"reason={reason}" in lines[0], (
            f"expected lease_released reason={reason}, got {lines[0]}"
        )
    return lines


# ---------------------------------------------------------------------------
# AC1 + AC3 (slot save): cancellation during a slow slot save
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_during_slot_save_releases_the_dispatch(
    monkeypatch, assigned_slot
):
    """AC1/AC3: cancelling while the slot save is blocked still releases.

    The stream is aborted mid-turn (the client closes after the first content
    chunk — no terminal chunk, so the logical release has NOT happened yet).
    The generator enters its ``finally`` and blocks inside the slow slot save.
    Cancelling the request task there used to propagate the ``CancelledError``
    out of the ``finally`` and skip ``_cleanup_after_request`` entirely.
    """
    _install_vslot_server(monkeypatch)

    upstream = _PacedUpstream()
    sent: list[tuple[str, dict]] = []
    _patch_router(monkeypatch, {SESSION: upstream}, sent)

    save_entered = asyncio.Event()

    async def _blocked_save(*_args, **_kwargs):
        save_entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(router, "_update_session_and_slot", _blocked_save)

    async def _abort_after_first_chunk():
        result = await router.proxy_to_local(request, "v1/chat/completions")
        iterator = result.body_iterator
        first = await iterator.__anext__()
        assert _CONTENT_CHUNK in first
        # Client closes mid-turn: GeneratorExit at the primed chunk's yield.
        await iterator.aclose()
        return result

    request = _Request(SESSION, SESSION)
    task = asyncio.create_task(_abort_after_first_chunk())

    await _wait(upstream.parked, "first-byte park")
    upstream.push(_CONTENT_CHUNK)
    await _wait(save_entered, "slow slot save entered")

    # Premise: this abort did NOT reach a terminal chunk, so the dispatch is
    # still held when the cancellation lands.
    assert server.local_dispatch_records, (
        "the dispatch record must still be held when the save is entered"
    )
    assert server.local_active_queries == 1
    assert session_mod._assigned_slot_for_session(SESSION) is not None

    # A prefill marker still held when the cancellation lands (a sibling
    # dispatch of the shared session record may still be prefilling) must be
    # popped by the cancellation release.
    server.local_prefill_in_flight[SESSION] = True

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await _drain_detached()
    _assert_dispatch_released()
    _assert_single_lease_release()


# ---------------------------------------------------------------------------
# AC3 (upstream __aexit__): cancellation while closing the upstream stream
# ---------------------------------------------------------------------------


class _BlockingExitCM(_CM):
    """Upstream stream CM whose ``__aexit__`` never returns on its own."""

    def __init__(self, response, entered: asyncio.Event):
        super().__init__(response)
        self._entered = entered

    async def __aexit__(self, *_exc):
        self._entered.set()
        await asyncio.Event().wait()


class _SlowExitUpstream(_PacedUpstream):
    """A paced upstream whose close blocks (the stalled llama-server close)."""

    def __init__(self, chunks: tuple[bytes, ...] = ()):
        super().__init__(chunks)
        self.exit_entered = asyncio.Event()

    def cm(self):
        return _BlockingExitCM(self, self.exit_entered)


@pytest.mark.asyncio
async def test_cancel_during_upstream_aexit_still_cleans_up(
    monkeypatch, assigned_slot
):
    """AC3: cancelling during ``cm.__aexit__`` still runs the cleanup.

    The turn completes cleanly (the terminal chunk released the lease), then
    the generator's ``finally`` blocks closing the upstream stream. The
    pre-fix ``except (TimeoutError, Exception)`` clause does not catch
    ``CancelledError``, so cancellation propagated past the remaining cleanup
    and ``_cleanup_after_request`` never decremented the request counters.
    """
    _install_vslot_server(monkeypatch)
    server.local_prefill_in_flight[SESSION] = True

    upstream = _SlowExitUpstream()
    sent: list[tuple[str, dict]] = []
    _patch_router(monkeypatch, {SESSION: upstream}, sent)

    request = _Request(SESSION, SESSION)
    task = asyncio.create_task(_drive_all(request))

    await _wait(upstream.parked, "first-byte park")
    upstream.push(_CONTENT_CHUNK)
    upstream.parked.clear()
    await _wait(upstream.parked, "content chunk consumed")
    upstream.push(_FINISH_CHUNK)
    upstream.parked.clear()
    await _wait(upstream.parked, "finish chunk consumed")
    upstream.push(_DONE)
    upstream.end()

    await _wait(upstream.exit_entered, "upstream __aexit__ entered")

    # Premise: the terminal-chunk release already ran, so the lease is gone;
    # what the cancellation can still leak is the request-level accounting.
    assert server.local_dispatch_records == {}
    assert server.local_active_queries == 0
    assert server.active_queries == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await _drain_detached()
    _assert_dispatch_released()
    _assert_single_lease_release(reason="virtual_slot_turn_end")


# ---------------------------------------------------------------------------
# AC2 + AC3 (immediately after the terminal chunk)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_client_close_just_after_the_final_chunk_leaves_no_lease(
    monkeypatch, assigned_slot
):
    """AC2: a client closing right after the final chunk leaks nothing.

    Reproduces the no-remote window evidence: the stream delivers the terminal
    chunk, the client closes immediately, the disconnect cancellation lands in
    the post-stream cleanup. No active lease may linger (which is what the
    180 s ``decode_stalled`` sweep would otherwise reclaim) and no
    ``decode_stalled`` release may be logged for the turn.
    """
    _install_vslot_server(monkeypatch)
    server.local_prefill_in_flight[SESSION] = True

    upstream = _PacedUpstream()
    sent: list[tuple[str, dict]] = []
    _patch_router(monkeypatch, {SESSION: upstream}, sent)

    save_entered = asyncio.Event()

    async def _blocked_save(*_args, **_kwargs):
        save_entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(router, "_update_session_and_slot", _blocked_save)

    received: list[bytes] = []

    async def _close_after_terminal_chunk():
        result = await router.proxy_to_local(request, "v1/chat/completions")
        iterator = result.body_iterator
        async for chunk in iterator:
            received.append(chunk)
            if b'"finish_reason":"stop"' in chunk:
                break
        # The client got its terminal chunk and closed immediately.
        await iterator.aclose()

    request = _Request(SESSION, SESSION)
    task = asyncio.create_task(_close_after_terminal_chunk())

    await _wait(upstream.parked, "first-byte park")
    upstream.push(_CONTENT_CHUNK)
    upstream.parked.clear()
    await _wait(upstream.parked, "content chunk consumed")
    upstream.push(_FINISH_CHUNK)

    await _wait(save_entered, "slow slot save entered")
    assert any(b'"finish_reason":"stop"' in c for c in received), (
        "the client must have received the terminal chunk before closing"
    )

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await _drain_detached()
    _assert_dispatch_released()
    _assert_single_lease_release(reason="virtual_slot_turn_end")

    # The completed turn was never reclaimed by the decode-stalled sweep: its
    # record is gone, so no ``decode_stalled`` line exists for the session.
    stalled = [
        line
        for line in _info_lines(server.logger)
        if "decode_stalled" in line and SESSION in line
    ]
    assert stalled == [], (
        f"a completed turn must not end as decode_stalled, got {stalled}"
    )


async def _drive_all(request):
    """Iterate the whole response body (drains the stream to completion)."""
    result = await router.proxy_to_local(request, "v1/chat/completions")
    received = b""
    if isinstance(result, StreamingResponse):
        async for chunk in result.body_iterator:
            received += chunk
    return result, received
