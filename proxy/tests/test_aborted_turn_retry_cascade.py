
# <!-- REFACTOR-LP-0MXQ8DX3K001PNHX
# smell: formatting
# severity: high
# description: Ambiguous variable name: `l`
# -->
"""An aborted local turn must not poison the session history for its retry.

LP-0MXKM6FHG003LJK1. Measured 2026-12-12 (10:36 → 16:06, 6.5 h): 37 of 55
``session_evicted`` lease releases were same-turn cascades — a release on the
same session within ≤ 60 s (p50 2.1 s), every one preceded by an abort release.
The cascade's mechanism: the aborted turn's stream error unwinds through the
streaming generator's ``finally`` block, which called
``_update_session_and_slot`` with the partial ``collected_content``. That
merged the incomplete assistant message into the stored session history
(``merge_session_history_for_update``). The client then retried the *identical*
turn — its message list no longer prefix-matched the stored history (incoming
shorter than the stored history), so ``_handle_session`` raised
``history_mismatch``, invalidated the session, and the eviction callback
released the lease as ``session_evicted``. The prefix was discarded and the
next request went remote.

The fix: an aborted/incomplete local stream does not persist session history.
The retry then prefix-matches the last *completed* turn and is admitted
locally; a genuinely changed history still invalidates exactly as before.

Acceptance-criterion map
------------------------

- **AC1 / AC2(a)** — ``test_aborted_turn_retry_is_not_evicted`` drives a real
  streaming local dispatch, aborts it (watchdog release of the served dispatch
  → ``ReadError``), then drives the client's identical retry through the same
  real session manager / ``_handle_session`` / ``_update_session_and_slot``.
  It asserts the aborted turn is not persisted, no ``history_mismatch`` /
  ``session_evicted`` is emitted, and the retry is dispatched locally. This
  row fails against the pre-fix code (the aborted partial assistant is stored
  and the retry is evicted).
- **AC2(b)** — ``test_genuinely_changed_history_still_invalidates`` pins the
  control: an edited/truncated history still invalidates the session.
- **AC3** — the release lines name the mismatch class and the turn id as
  additive fields (``test_invalidation_release_line_names_turn_and_class``,
  ``test_eviction_callback_forwards_invalidation_reason``), and the legacy
  grammars stay byte-compatible when no turn is bound.
- **AC4** — ``test_aborted_turn_session_still_expires_and_releases`` pins that
  skipping persistence keeps no session/slot resident: the existing expiry
  sweep still evicts it and releases its lease.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import proxy.provider as provider
import proxy.router as router
import proxy.router_helpers as helpers
import proxy.server as server
import pytest
from fastapi.responses import StreamingResponse
from proxy.session_manager import SessionManager
from test_local_active_queries_invariant import (
    _CM,
    _CONTENT_CHUNK,
    _DONE,
    _FINISH_CHUNK,
    _PacedUpstream,
    _wait,
)
from test_local_active_queries_invariant import (
    _install_server as _install_base_server,
)

from proxy import turn_id as turn_id_mod

MODEL = "Qwen3"
SESSION = "sess-aborted-retry"
MARKER = "retry-turn-marker"

PREV = [
    {"role": "system", "content": "you are a test"},
    {"role": "user", "content": "turn one"},
    {"role": "assistant", "content": "answer one"},
]
NEW_TURN = [{"role": "user", "content": f"{MARKER}: next question"}]
INCOMING = PREV + NEW_TURN


class _Upstream(_PacedUpstream):
    """A paced SSE upstream that raises ``exc`` once ended/closed."""

    def __init__(self, exc: Exception | None = None) -> None:
        super().__init__()
        self.exc = exc

    async def aiter_bytes(self):
        self.entered.set()
        while True:
            self.parked.set()
            item = await self._queue.get()
            self.parked.clear()
            if item is None:
                if self.exc is not None:
                    raise self.exc
                return
            yield item

    def cm(self):
        upstream = self

        class _ClosingCM(_CM):
            async def __aexit__(self, *_exc):
                # The watchdog closes the pinned stream_cm to cancel the
                # upstream; the parked read then raises (same causal order as
                # the incident, 1 ms release → ReadError).
                upstream.end()
                return False

        return _ClosingCM(self)


class _Request:
    method = "POST"
    url = type("U", (), {"path": "/v1/chat/completions"})()

    def __init__(self, session_id: str, messages: list[dict]) -> None:
        self.headers = {"host": "localhost", "x-session-id": session_id}
        self.scope = {"type": "http"}
        self._body = json.dumps(
            {
                "model": MODEL,
                "messages": list(messages),
                "stream": True,
            }
        ).encode()
        self._local_admission_evidence = None

    async def body(self):
        return self._body

    async def is_disconnected(self):
        return False


class _RoutingClient:
    """Routes each upstream request to the plan whose marker is in the body."""

    def __init__(self, plans: dict, sent: list) -> None:
        self._plans = plans
        self._sent = sent

    def stream(self, _method, _url, headers=None, content=None):
        try:
            body = json.loads(content or b"{}")
        except Exception:  # pragma: no cover - defensive
            body = {}
        rendered = json.dumps(body)
        for marker, plan in self._plans.items():
            if marker in rendered:
                self._sent.append((marker, body))
                return plan.cm()
        raise AssertionError("unmatched upstream request: " + rendered[:300])

    async def aclose(self):
        return None


@pytest.fixture(autouse=True)
def _reset_state():
    turn_id_mod.reset_turn_id()
    helpers._reset_prefill_thrash_cooldowns()
    yield
    turn_id_mod.reset_turn_id()
    helpers._reset_prefill_thrash_cooldowns()


def _install(monkeypatch) -> SessionManager:
    _install_base_server(monkeypatch)
    mgr = SessionManager(ttl_seconds=3600)
    mgr.set_eviction_callback(server._release_lease_on_session_eviction)
    monkeypatch.setattr(server, "session_manager", mgr)
    monkeypatch.setattr(server, "logger", logging.getLogger("llama-proxy"))
    monkeypatch.setattr(
        server, helpers.LOCAL_DISPATCH_RELEASE_HISTORY_ATTR, [], raising=False
    )
    # Small messages: no compaction evaluation needed on this path.
    monkeypatch.setattr(
        helpers, "evaluate_and_apply_compaction", AsyncMock(return_value={})
    )
    monkeypatch.setattr(router, "_save_slot_snapshot", AsyncMock(return_value=False))
    return mgr


def _patch_router(monkeypatch, plans: dict, sent: list) -> None:
    async def _retry(factory, **_kwargs):
        return await factory()

    monkeypatch.setattr(router, "_is_self_healing_active", lambda: False)
    monkeypatch.setattr(router, "_check_slot_availability", AsyncMock(return_value=None))
    monkeypatch.setattr(
        router, "_build_slot_context", MagicMock(return_value=(None, None, 3.0))
    )
    monkeypatch.setattr(
        router.httpx, "AsyncClient", lambda *_a, **_k: _RoutingClient(plans, sent)
    )
    monkeypatch.setattr(router, "_schedule_token_increment", AsyncMock())
    monkeypatch.setattr(router, "_schedule_recv_token_increment", AsyncMock())
    monkeypatch.setattr(router, "_schedule_traffic_recording", MagicMock())
    monkeypatch.setattr(router, "count_text_tokens", MagicMock(return_value=5))
    monkeypatch.setattr(
        router, "_extract_delta_text_from_sse_chunk", MagicMock(return_value="")
    )
    monkeypatch.setattr(
        router, "evaluate_stream_guardrail", MagicMock(return_value=None)
    )
    monkeypatch.setattr(router, "log_request", MagicMock())
    monkeypatch.setattr(router, "log_response_chunk", MagicMock())
    monkeypatch.setattr(router, "_call_with_backend_retries", _retry)
    monkeypatch.setattr(router, "_restore_slot_snapshot", AsyncMock(return_value=False))
    monkeypatch.setattr(
        router, "_detect_restore_signal_from_llama_log", MagicMock(return_value=False)
    )
    monkeypatch.setattr(
        "proxy.session._resolve_log_path", MagicMock(return_value=Path("/nonexistent"))
    )
    monkeypatch.setattr(
        helpers, "_query_prefill_progress", AsyncMock(return_value=(None, False))
    )
    monkeypatch.setattr(
        "proxy.provider._estimate_effective_prompt_tokens_for_routing",
        AsyncMock(return_value=56_000),
    )


async def _drive(request: _Request) -> tuple[object, bytes]:
    result = await router.proxy_to_local(request, "v1/chat/completions")
    received = b""
    if isinstance(result, StreamingResponse):
        async for chunk in result.body_iterator:
            received += chunk
    return result, received


def _info_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records]


@pytest.mark.asyncio
async def test_aborted_turn_retry_is_not_evicted(monkeypatch, caplog):
    """AC1 / AC2(a): an aborted turn's identical retry stays local, no eviction.

    Pre-fix: the aborted stream's partial assistant message is merged into the
    session history, the retry's incoming list is shorter than the stored one,
    and ``history_mismatch`` evicts the session (``session_evicted``).
    """
    mgr = _install(monkeypatch)
    await mgr.get_or_create(SESSION)
    await mgr.update_messages(SESSION, PREV)

    aborting = _Upstream(httpx.ReadError("llama-server dropped the aborted dispatch"))
    retry_upstream = _Upstream(None)
    sent: list[tuple[str, dict]] = []
    plans = {MARKER: aborting}
    _patch_router(monkeypatch, plans, sent)

    # --- turn 1: aborted mid-stream (served dispatch released by the watchdog)
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        task = asyncio.create_task(_drive(_Request(SESSION, INCOMING)))
        await _wait(aborting.parked, "pre-content park")
        aborting.push(_CONTENT_CHUNK)
        aborting.parked.clear()
        await _wait(aborting.parked, "content chunk consumed")

        # The served dispatch is released through the production watchdog
        # sweep (age its progress clock past the no-progress timeout, which
        # resolves ``decode_stalled`` for a first-byte-seen record).
        record = next(
            rec
            for key, rec in server.local_dispatch_records.items()
            if (key[1] if isinstance(key, tuple) else key) == SESSION
        )
        record["last_progress_ts"] = time.monotonic() - 1_000.0
        await helpers._cleanup_stale_local_dispatch(server)

        _result, received = await asyncio.wait_for(task, timeout=10)

    assert b"stream_exception" in received, "the abort ends the committed stream"
    assert "lease_released" in "\n".join(_info_lines(caplog))

    # The aborted turn must NOT be persisted as a completed turn.
    stored = await mgr.get(SESSION)
    assert stored is not None and stored.invalidated is False, (
        "the aborted turn must not invalidate the session"
    )
    assert stored.messages == PREV, (
        "the aborted turn's delta/partial assistant must not enter session "
        f"history; got {stored.messages!r}"
    )

    # --- turn 2: the client retries the identical turn
    plans[MARKER] = retry_upstream
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        retry_task = asyncio.create_task(_drive(_Request(SESSION, INCOMING)))
        await _wait(retry_upstream.parked, "retry park")
        retry_upstream.push(_CONTENT_CHUNK)
        retry_upstream.parked.clear()
        await _wait(retry_upstream.parked, "retry content consumed")
        retry_upstream.push(_FINISH_CHUNK)
        retry_upstream.push(_DONE)
        retry_upstream.end()
        result, retry_received = await asyncio.wait_for(retry_task, timeout=10)

    assert isinstance(result, StreamingResponse), (
        "the identical retry must be served locally, not detoured: "
        f"got {type(result).__name__}"
    )
    assert b"stream_exception" not in retry_received
    lines = "\n".join(_info_lines(caplog))
    assert "history_mismatch" not in lines, (
        f"the retry must not invalidate on history_mismatch: {lines}"
    )
    assert "reason=session_evicted" not in lines, (
        f"the retry must not evict the session: {lines}"
    )
    after = await mgr.get(SESSION)
    assert after is not None and after.invalidated is False, (
        "the retry must keep the session and its prefix"
    )


@pytest.mark.asyncio
async def test_genuinely_changed_history_still_invalidates(monkeypatch, caplog):
    """AC2(b) + AC3: an edited history is still invalidated, and the release
    lines name the mismatch class and the turn id (additive fields)."""
    mgr = _install(monkeypatch)
    await mgr.get_or_create(SESSION)
    await mgr.update_messages(SESSION, PREV)
    turn = turn_id_mod.bind_turn_id()

    # The client edited an earlier message: incoming is no longer a prefix
    # extension of the stored history.
    edited = [PREV[0], {"role": "user", "content": "edited!"}] + PREV[2:] + NEW_TURN
    server_cfg = server.config["server"]

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        result = await helpers._handle_session(
            server,
            {"model": MODEL, "messages": edited, "stream": True},
            server_cfg,
            {"x-session-id": SESSION},
        )

    assert result["session_fallback_reason"] == "history_mismatch"
    assert result["session_created"] is True, "the invalidated session is replaced"
    lines = _info_lines(caplog)
    joined = "\n".join(lines)
    assert "cache_invalidation: full re-process required - history_mismatch" in joined

    # AC3: the eviction release line names the mismatch class + turn id.
    eviction_lines = [
        line
        for line in lines
        if "lease_released" in line and "reason=session_evicted" in line
    ]
    assert eviction_lines, f"an eviction release must be emitted: {lines}"
    assert "mismatch_class=history_mismatch" in eviction_lines[0], eviction_lines[0]
    assert f"turn={turn}" in eviction_lines[0], eviction_lines[0]

    # The prefix is genuinely discarded: the new session starts empty.
    fresh = await mgr.get(SESSION)
    assert fresh is not None and fresh.messages == []


@pytest.mark.asyncio
async def test_invalidation_release_line_names_turn_and_class(monkeypatch, caplog):
    """AC3: the invalidation release line carries the class (its reason) and the
    turn id as an additive field, while staying byte-compatible without a turn."""
    from proxy import session as session_mod

    mgr = _install(monkeypatch)
    await mgr.get_or_create(SESSION)
    record = {"endpoint": "http://localhost:8080", "active": True}
    server.local_dispatch_records[("http://localhost:8080", SESSION)] = record

    turn_id_mod.reset_turn_id()
    turn = turn_id_mod.bind_turn_id()
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        await session_mod._invalidate_session_and_slot(SESSION, "history_mismatch", None)

    lines = [r.getMessage() for r in caplog.records]
    released = [l for l in lines if "lease_released" in l]
    assert released, lines
    assert (
        f"lease_released session={SESSION} reason=history_mismatch turn={turn}"
        == released[0]
    )

    # Without a bound turn the existing grammar is unchanged (byte-compatible).
    caplog.clear()
    server.local_dispatch_records[("http://localhost:8080", SESSION)] = {
        "endpoint": "http://localhost:8080",
        "active": True,
    }
    turn_id_mod.reset_turn_id()
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        await session_mod._invalidate_session_and_slot(SESSION, "history_mismatch", None)
    plain = [r.getMessage() for r in caplog.records if "lease_released" in r.getMessage()]
    assert plain and plain[0] == (
        f"lease_released session={SESSION} reason=history_mismatch"
    ), plain


@pytest.mark.asyncio
async def test_eviction_callback_forwards_invalidation_reason():
    """AC3: ``SessionManager`` forwards the invalidation reason to a callback
    that accepts it, and stays compatible with one-argument callbacks."""
    mgr = SessionManager(ttl_seconds=3600)

    seen: list[tuple] = []

    async def _cb(session_id: str, reason: str | None = None):
        seen.append((session_id, reason))

    mgr.set_eviction_callback(_cb)
    await mgr.get_or_create("s1")
    await mgr.invalidate("s1", reason="history_mismatch")
    await mgr.get_or_create("s1")
    assert seen == [("s1", "history_mismatch")], seen

    # Legacy 1-arg callback keeps working (and sees no second argument).
    legacy_seen: list[str] = []

    async def _legacy_cb(session_id: str):
        legacy_seen.append(session_id)

    mgr.set_eviction_callback(_legacy_cb)
    await mgr.get_or_create("s2")
    await mgr.invalidate("s2", reason="history_mismatch")
    await mgr.get_or_create("s2")
    assert legacy_seen == ["s2"]


@pytest.mark.asyncio
async def test_eviction_release_grammar_is_byte_compatible(monkeypatch, caplog):
    """AC3: no turn bound and no invalidation reason → the old line verbatim."""
    _install(monkeypatch)
    turn_id_mod.reset_turn_id()
    monkeypatch.setattr(server, "local_dispatch_records", {})
    monkeypatch.setattr(server, "local_dispatch_records_lock", asyncio.Lock())
    monkeypatch.setattr(server, "local_prefill_in_flight", {})

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        await server._release_lease_on_session_eviction("sess-plain")

    lines = [r.getMessage() for r in caplog.records if "lease_released" in r.getMessage()]
    assert lines == ["lease_released session=sess-plain reason=session_evicted"], lines


@pytest.mark.asyncio
async def test_aborted_turn_session_still_expires_and_releases(monkeypatch):
    """AC4: not persisting an aborted turn keeps nothing resident — the
    existing expiry sweep still evicts the session and releases its lease."""
    mgr = SessionManager(ttl_seconds=0.01)
    evicted: list[tuple] = []

    async def _cb(session_id, reason=None):
        evicted.append((session_id, reason))

    mgr.set_eviction_callback(_cb)
    await mgr.get_or_create("sess-expire")
    await mgr.update_messages("sess-expire", PREV)
    await asyncio.sleep(0.05)

    removed = await mgr.cleanup_expired()
    assert removed == 1
    assert evicted == [("sess-expire", None)]
    assert await mgr.get("sess-expire") is None
