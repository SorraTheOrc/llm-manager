"""
Post-queue lease re-dispatch must treat a local ``StreamingResponse`` as a
streaming success, never as an empty response (LP-0MXWBZU5A009KYLD).

Incident: session herdr-1797799452-310619 (turn 42f61cda) waited out the
``local_lease_active`` contention queue; the re-dispatch branch of
``_proxy_with_fallback_cycle`` returned a successful local
``StreamingResponse`` that the loop's primary ``_handle_streaming_success``
call never saw. The response fell through to the non-streaming
empty-response check (``_response_body_text`` reads a stream as ``""``),
which misclassified it as ``empty_response``: three local dispatches for one
client request, a false ``client_disconnect`` from the abandoned generators,
a ``local-qwen`` cooldown and an avoidable remote fallback for the next five
turns.

Covered acceptance criteria:

- AC1: the lease-queue → re-dispatch → StreamingResponse flow routes the
  fresh response through the streaming-success handling and returns it to
  the caller — no empty-response classification, no local retries, no
  ``client_disconnect``, no ``local_provider_cooldown``, no remote fallback.
- AC2: a genuinely empty non-streaming local response still follows the
  existing empty-response retry / cooldown / fallback behaviour, and a
  ``StreamingResponse`` is never passed to ``_is_empty_response``.
- AC3: an internally discarded local ``StreamingResponse`` is marked with
  the internal-discard verdict and its iterator closed, so the router never
  attributes the discard to a downstream client (the log-attribution
  contracts themselves are pinned in ``test_disconnect_detection.py``).
- AC4: subsequent turns after a successful local re-dispatch attempt local
  normally with no residual cooldown.

Harness: ``test_contention_queue.py`` lease-denial patterns (faked queue
decision, ``proxy_to_local`` call log) — never a real wait or sleep.
"""

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import proxy.provider as provider
import pytest
from fastapi import Response
from fastapi.responses import StreamingResponse
from proxy.disconnect_reaper import (
    STREAM_INTERNAL_DISCARD_SCOPE_KEY,
    mark_stream_internally_discarded,
)

from proxy import contention_queue

PIN_LOCAL_HEADERS = {"X-Local-Preference": "local-preferred"}


class _DummyRequest:
    """Minimal request stub (carries a real ASGI scope dict)."""

    def __init__(self, body: bytes = b'{"model":"test","stream":true}', headers=None):
        self._body = body
        self.headers = headers if headers is not None else {}
        self.method = "POST"
        self.url = type("U", (), {"path": "/v1/chat/completions"})()
        self.scope: dict = {}

    async def body(self):
        return self._body


def _ok_response() -> Response:
    return Response(
        content=json.dumps({"choices": [{"message": {"content": "ok"}}]}),
        status_code=200,
        media_type="application/json",
    )


def _empty_ok_response() -> Response:
    """A 200 whose assistant content is empty — a genuinely empty response."""
    return Response(
        content=json.dumps({"choices": [{"message": {"content": ""}}]}),
        status_code=200,
        media_type="application/json",
    )


def _lease_active_response() -> Response:
    """The synthetic 503 returned when the local dispatch lease is held by
    another session (router: reason=local_lease_active)."""
    return Response(
        content=json.dumps({
            "error": {
                "code": "no_slots_available",
                "type": "server_busy",
                "message": "Local dispatch lease is held by another session",
            },
            "total_slots": 1,
            "available_slots": 0,
            "reason": "local_lease_active",
        }).encode("utf-8"),
        status_code=503,
        media_type="application/json",
    )



def _slot_exhaustion_response() -> Response:
    """A non-lease slot-exhaustion 503 (the slot-retry loop is entered)."""
    return Response(
        content=json.dumps({
            "error": {
                "code": "no_slots_available",
                "type": "server_busy",
                "message": "No local slots available",
            },
            "total_slots": 1,
            "available_slots": 0,
        }).encode("utf-8"),
        status_code=503,
        media_type="application/json",
    )


def _local_stream_response(text: str = "Hello from local", status_code: int = 200):
    """A successful local SSE stream (the shape ``_dispatch_local`` returns
    for a streaming chat completion)."""

    async def _gen():
        payload = json.dumps(
            {"choices": [{"delta": {"content": text}, "index": 0}]}
        )
        yield f"data: {payload}\n\n".encode()
        yield b"data: [DONE]\n\n"

    return StreamingResponse(
        _gen(), media_type="text/event-stream", status_code=status_code
    )


def _free_concurrency():
    """Concurrency stub reporting a free slot so the pre-dispatch queue path
    is not taken (the denial is a post-dispatch lease race)."""

    def _stub(config):
        return (0, 1)

    return _stub


def _queue_cfg(**overrides) -> dict:
    cfg = {
        "provider_cooldown_seconds": 60,
        "server": {
            "session_slot_pool_size": 1,
            "contention_queue_policy": "queue",
            "contention_queue_max_wait_seconds": 60,
            "contention_queue_max_depth": 4,
        },
    }
    cfg["server"].update(overrides)
    return cfg


def _hybrid_config(**extra) -> dict:
    cfg = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {"name": "remote-ok", "type": "remote",
             "endpoint": "https://api.example.com/v1"},
        ]
    }
    cfg.update(extra)
    return cfg


@pytest.fixture(autouse=True)
def reset_queue():
    """Reset the cross-session queue between tests."""
    contention_queue.reset()
    yield
    contention_queue.reset()


@pytest.fixture(autouse=True)
def isolate_provider_state():
    """Isolate cooldown / failure-count / 400-streak state between tests."""
    provider._provider_unavailable_until.clear()
    provider._provider_failure_count.clear()
    provider._usage_reset_at.clear()
    provider._local_http_400_streaks.clear()
    yield
    provider._provider_unavailable_until.clear()
    provider._provider_failure_count.clear()
    provider._usage_reset_at.clear()
    provider._local_http_400_streaks.clear()


async def _collect(response) -> bytes:
    collected = b""
    async for chunk in response.body_iterator:
        collected += chunk
    return collected


# ===================================================================
# AC1: lease-queue → re-dispatch → StreamingResponse success
# ===================================================================


@pytest.mark.asyncio
async def test_lease_redispatch_streaming_response_returned_as_success():
    """AC1: after the queue wait resolves with ``local_lease_active``, the
    re-dispatched ``StreamingResponse`` is returned to the caller as a
    streaming success — exactly two local dispatches (denial + re-dispatch),
    no remote fallback."""
    local_calls = []
    remote_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        if len(local_calls) == 1:
            return _lease_active_response()
        return _local_stream_response()

    async def _mock_proxy_to_remote(_req, _path, _pc):
        remote_calls.append(1)
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.server.proxy_to_remote", _mock_proxy_to_remote),
        patch("proxy.provider._get_local_concurrency_info", _free_concurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
        patch(
            "proxy.provider._maybe_queue_for_local_slot",
            new=AsyncMock(return_value=("dispatch", None, 0.5)),
        ),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(),
        )

    assert isinstance(result, StreamingResponse), (
        "the re-dispatched stream must be returned to the caller, not "
        "classified as an empty response"
    )
    body = await _collect(result)
    assert b"Hello from local" in body
    assert len(local_calls) == 2, (
        "exactly the denial plus one re-dispatch — no empty-response retries"
    )
    assert remote_calls == [], "a successful local stream must not fall back remote"
    assert result.headers.get("X-Provider") == "local-llama"


@pytest.mark.asyncio
async def test_lease_redispatch_streaming_emits_no_empty_retry_cooldown_or_disconnect(
    caplog,
):
    """AC1: the streaming re-dispatch flow must not emit the empty-response
    retry, a false ``client_disconnect``, an ``empty_response`` fallback or a
    local-provider cooldown."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    local_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        if len(local_calls) == 1:
            return _lease_active_response()
        return _local_stream_response()

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.provider._get_local_concurrency_info", _free_concurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
        patch(
            "proxy.provider._maybe_queue_for_local_slot",
            new=AsyncMock(return_value=("dispatch", None, 0.5)),
        ),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(),
        )

    assert isinstance(result, StreamingResponse)
    await _collect(result)

    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "reason=empty_response" not in messages
    assert "client_disconnect" not in messages
    assert "local_provider_cooldown" not in messages
    assert "contention_queue_dispatch" in messages, (
        "the queue dispatch line must still be emitted"
    )
    assert not provider._provider_unavailable_until, (
        "a successful local re-dispatch must not mark any provider unavailable"
    )


@pytest.mark.asyncio
async def test_next_turn_after_stream_redispatch_has_no_residual_cooldown():
    """AC4: the turn after a successful local re-dispatch attempts local
    normally — no residual ``local_provider_cooldown`` skip."""
    local_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        if len(local_calls) == 1:
            return _lease_active_response()
        if len(local_calls) == 2:
            return _local_stream_response()
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.provider._get_local_concurrency_info", _free_concurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
        patch(
            "proxy.provider._maybe_queue_for_local_slot",
            new=AsyncMock(return_value=("dispatch", None, 0.5)),
        ),
    ):
        first = await provider.proxy_with_fallback(
            _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(),
        )
        assert isinstance(first, StreamingResponse)
        await _collect(first)

        second = await provider.proxy_with_fallback(
            _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(),
        )

    assert second.status_code == 200
    assert len(local_calls) == 3, (
        "the next turn must dispatch local normally (no cooldown skip)"
    )


# ===================================================================
# AC2: StreamingResponse is never classified as empty
# ===================================================================


@pytest.mark.asyncio
async def test_streaming_response_never_passed_to_is_empty_response():
    """AC2: in the lease-queue → re-dispatch → streaming-success flow,
    ``_is_empty_response`` is never consulted."""
    calls = []
    real = provider._is_empty_response

    def _spy(text, resp_json=None):
        calls.append(text)
        return real(text, resp_json)

    local_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        if len(local_calls) == 1:
            return _lease_active_response()
        return _local_stream_response()

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.provider._is_empty_response", _spy),
        patch("proxy.provider._get_local_concurrency_info", _free_concurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
        patch(
            "proxy.provider._maybe_queue_for_local_slot",
            new=AsyncMock(return_value=("dispatch", None, 0.5)),
        ),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(),
        )

    assert isinstance(result, StreamingResponse)
    await _collect(result)
    assert calls == [], (
        "a StreamingResponse must never reach _is_empty_response "
        f"(called with {calls!r})"
    )


@pytest.mark.asyncio
async def test_genuine_empty_local_response_still_retries_and_falls_back_remote():
    """AC2: a genuinely empty non-streaming local response keeps the existing
    behaviour — local empty retries, then cooldown/fallback to remote — and
    ``_is_empty_response`` IS consulted."""
    calls = []
    real = provider._is_empty_response

    def _spy(text, resp_json=None):
        calls.append(text)
        return real(text, resp_json)

    local_calls = []
    remote_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        return _empty_ok_response()

    async def _mock_proxy_to_remote(_req, _path, _pc):
        remote_calls.append(1)
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.server.proxy_to_remote", _mock_proxy_to_remote),
        patch("proxy.provider._is_empty_response", _spy),
        patch("proxy.provider._get_local_concurrency_info", _free_concurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(),
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(local_slot_exhaustion_retry_attempts=2),
        )

    assert result.status_code == 200
    assert remote_calls == [1], "the genuinely empty local response falls back remote"
    assert len(local_calls) == 3, "1 initial dispatch + 2 empty retries"
    assert calls, "the genuinely empty response must be classified by _is_empty_response"
    assert "local-llama" in provider._provider_unavailable_until, (
        "the empty local response keeps its cooldown"
    )


@pytest.mark.asyncio
async def test_empty_retry_loop_routes_streaming_retry_response_to_success():
    """AC2: inside the local empty-response retry loop, a streaming retry
    response is routed to the streaming-success path — it is never passed to
    ``_is_empty_response`` (whose body text would read empty) and never
    discarded."""
    calls = []
    real = provider._is_empty_response

    def _spy(text, resp_json=None):
        calls.append(text)
        return real(text, resp_json)

    local_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        if len(local_calls) == 1:
            return _empty_ok_response()
        return _local_stream_response("retry stream")

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.provider._is_empty_response", _spy),
        patch("proxy.provider._get_local_concurrency_info", _free_concurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(),
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(local_slot_exhaustion_retry_attempts=2),
        )

    assert isinstance(result, StreamingResponse), (
        "the streaming retry response is a streaming success, not an empty "
        "response to retry over"
    )
    body = await _collect(result)
    assert b"retry stream" in body
    assert len(local_calls) == 2, "initial empty dispatch + one streaming retry"
    assert len(calls) == 1, (
        "_is_empty_response may classify the initial non-streaming response, "
        f"never the streaming retry ({calls!r})"
    )


# ===================================================================
# AC3: internal discard is marked, never a client disconnect
# ===================================================================


@pytest.mark.asyncio
async def test_non_2xx_stream_retry_response_is_abandoned_with_scope_verdict():
    """AC3 wiring: a non-2xx streaming retry response in the empty-retry loop
    cannot be returned as a success; the proxy explicitly abandons it with
    the internal-discard verdict on the request scope, so the router's
    generator-close attribution never blames the downstream client."""
    local_calls = []
    remote_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        if len(local_calls) == 1:
            return _empty_ok_response()
        return _local_stream_response(status_code=500)

    async def _mock_proxy_to_remote(_req, _path, _pc):
        remote_calls.append(1)
        return _ok_response()

    request = _DummyRequest()
    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.server.proxy_to_remote", _mock_proxy_to_remote),
        patch("proxy.provider._get_local_concurrency_info", _free_concurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
    ):
        result = await provider.proxy_with_fallback(
            request,
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(local_slot_exhaustion_retry_attempts=1),
        )

    assert result.status_code == 200
    assert remote_calls == [1], (
        "the retries ended empty — the remote chain serves the request"
    )
    assert request.scope.get(STREAM_INTERNAL_DISCARD_SCOPE_KEY) is True, (
        "the abandoned non-2xx stream must carry the internal-discard verdict"
    )


@pytest.mark.asyncio
async def test_abandon_local_stream_response_marks_scope_and_closes_iterator():
    """AC3 unit: ``_abandon_local_stream_response`` marks the request scope
    and closes a started stream generator (deterministic, GC-independent)."""
    closed = False

    async def _gen():
        nonlocal closed
        try:
            yield b"data: partial\n\n"
        finally:
            closed = True

    response = StreamingResponse(_gen(), media_type="text/event-stream")
    iterator = response.body_iterator.__aiter__()
    assert await iterator.__anext__() is not None  # start the generator

    request = SimpleNamespace(scope={})
    await provider._abandon_local_stream_response(response, request)

    assert request.scope.get(STREAM_INTERNAL_DISCARD_SCOPE_KEY) is True
    assert closed, "closing the body iterator must run the generator's finally"


@pytest.mark.asyncio
async def test_mark_stream_internally_discarded_helper_sets_scope_key():
    """The verdict helper writes the documented scope key (fail-closed
    observers read it back)."""
    from proxy.disconnect_reaper import stream_internal_discard_observed

    request = SimpleNamespace(scope={})
    assert stream_internal_discard_observed(request) is False
    mark_stream_internally_discarded(request)
    assert stream_internal_discard_observed(request) is True


@pytest.mark.asyncio
async def test_slot_retry_streaming_response_is_streaming_success():
    """AC2: the slot-retry loop's streaming response is routed to the
    streaming-success path — never passed to ``_is_empty_response`` and never
    discarded."""
    calls = []
    real = provider._is_empty_response

    def _spy(text, resp_json=None):
        calls.append(text)
        return real(text, resp_json)

    local_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        if len(local_calls) == 1:
            return _slot_exhaustion_response()
        return _local_stream_response("slot retry stream")

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.provider._is_empty_response", _spy),
        patch("proxy.provider._get_local_concurrency_info", _free_concurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(),
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(local_slot_exhaustion_retry_attempts=1),
        )

    assert isinstance(result, StreamingResponse)
    body = await _collect(result)
    assert b"slot retry stream" in body
    assert len(local_calls) == 2, "initial slot-exhaustion dispatch + one retry"
    assert calls == [], (
        f"the streaming retry must never reach _is_empty_response ({calls!r})"
    )


@pytest.mark.asyncio
async def test_local_5xx_retry_streaming_response_is_streaming_success():
    """AC2: a 5xx local response retried into a streaming success is routed to
    the streaming-success path — never passed to ``_is_empty_response``."""
    calls = []
    real = provider._is_empty_response

    def _spy(text, resp_json=None):
        calls.append(text)
        return real(text, resp_json)

    local_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        if len(local_calls) == 1:
            return Response(
                content=json.dumps({"error": {"message": "boom"}}),
                status_code=500,
                media_type="application/json",
            )
        return _local_stream_response("5xx retry stream")

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.provider._is_empty_response", _spy),
        patch("proxy.provider._get_local_concurrency_info", _free_concurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(),
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(local_slot_exhaustion_retry_attempts=1),
        )

    assert isinstance(result, StreamingResponse)
    body = await _collect(result)
    assert b"5xx retry stream" in body
    assert len(local_calls) == 2, "initial 5xx dispatch + one retry"
    assert calls == [], (
        f"the streaming retry must never reach _is_empty_response ({calls!r})"
    )


@pytest.mark.asyncio
async def test_http_exception_retry_streaming_response_is_streaming_success():
    """AC1/AC2: an HTTPException-5xx retry that returns a streaming success
    takes the streaming-success path (resolved-model header, ``streaming_success``
    attempt) — never the non-streaming success wrapper."""
    from fastapi import HTTPException

    local_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        if len(local_calls) == 1:
            raise HTTPException(status_code=500, detail="backend busy")
        return _local_stream_response("exception retry stream")

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.provider._get_local_concurrency_info", _free_concurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(),
            "v1/chat/completions",
            _hybrid_config(),
            _queue_cfg(local_slot_exhaustion_retry_attempts=1),
        )

    assert isinstance(result, StreamingResponse)
    body = await _collect(result)
    assert b"exception retry stream" in body
    assert len(local_calls) == 2, "initial HTTPException dispatch + one retry"
    assert result.headers.get("X-Provider") == "local-llama"
