"""
Tests for client disconnect detection and cleanup.

Verifies that:
1. request.is_disconnected() is called periodically during streaming (AC5)
2. On disconnect, cleanup functions execute correctly (AC5)
3. Active queries counter does not leak (AC5)
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx
import pytest
from fastapi.responses import StreamingResponse


class AsyncIterator:
    """Helper to turn a list into an async iterator."""

    def __init__(self, items):
        self.items = items

    def __aiter__(self):
        return self._iterator()

    async def _iterator(self):
        for item in self.items:
            yield item


# ===================================================================
# Proxy remote streaming disconnect tests
# ===================================================================


def _make_mock_remote_stream_response(chunks, status=200):
    """Create a mock httpx response with streaming bytes."""
    mock_resp = MagicMock()
    mock_resp.status_code = status
    mock_resp.headers = {"content-type": "text/event-stream"}
    mock_resp.aiter_bytes = lambda: AsyncIterator(chunks)
    return mock_resp


@pytest.mark.asyncio
async def test_remote_stream_disconnect_detected():
    """Verify disconnect detection in proxy_remote streaming (AC5)."""
    from proxy.proxy_remote import _handle_remote_streaming

    mock_request = MagicMock(spec=["method", "url", "headers", "is_disconnected"])
    mock_request.method = "POST"
    type(mock_request.url).path = PropertyMock(return_value="/v1/chat/completions")
    mock_request.headers = {}
    mock_request.is_disconnected = AsyncMock(return_value=False)

    # Need 11+ chunks to trigger the disconnect check counter (check every 10)
    chunks = [
        b'data: {"choices": [{"delta": {"content": "A"}, "index": 0}]}\n\n',
    ] * 12

    with patch("proxy.proxy_remote.httpx.AsyncClient") as mock_client_cls:
        mock_cm = AsyncMock()
        mock_resp = _make_mock_remote_stream_response(chunks)
        mock_cm.__aenter__.return_value = mock_resp

        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_cm)
        mock_client.aclose = AsyncMock()
        mock_client_cls.return_value = mock_client

        with patch("proxy.proxy_remote.log_response_chunk"):
            result = await _handle_remote_streaming(
                mock_request,
                "http://fake.api/v1/chat/completions",
                {"Authorization": "Bearer test-key"},
                json.dumps({"model": "test-model", "stream": True}).encode(),
                {"model": "test-model", "stream": True},
                "test-model",
                httpx.Timeout(300),
            )

            assert isinstance(result, StreamingResponse)

            collected = b""
            async for chunk in result.body_iterator:
                collected += chunk

            assert mock_request.is_disconnected.called, (
                "request.is_disconnected() should be checked during remote streaming"
            )


@pytest.mark.asyncio
async def test_remote_stream_disconnect_cleanup():
    """Verify cleanup runs when disconnect detected in remote streaming."""
    from proxy.proxy_remote import _handle_remote_streaming

    mock_request = MagicMock(spec=["method", "url", "headers", "is_disconnected"])
    mock_request.method = "POST"
    type(mock_request.url).path = PropertyMock(return_value="/v1/chat/completions")
    mock_request.headers = {}
    mock_request.is_disconnected = AsyncMock(return_value=True)

    chunks = [
        b'data: {"choices": [{"delta": {"content": "Hi"}, "index": 0}]}\n\n',
    ]

    with patch("proxy.proxy_remote.httpx.AsyncClient") as mock_client_cls:
        mock_cm = AsyncMock()
        mock_resp = _make_mock_remote_stream_response(chunks)
        mock_cm.__aenter__.return_value = mock_resp

        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_cm)
        mock_client.aclose = AsyncMock()
        mock_client_cls.return_value = mock_client

        with patch("proxy.proxy_remote.log_response_chunk"):
            result = await _handle_remote_streaming(
                mock_request,
                "http://fake.api/v1/chat/completions",
                {"Authorization": "Bearer test-key"},
                json.dumps({"model": "test-model", "stream": True}).encode(),
                {"model": "test-model", "stream": True},
                "test-model",
                httpx.Timeout(300),
            )

            async for chunk in result.body_iterator:
                pass

            assert mock_cm.__aexit__.called, (
                "Context manager __aexit__ should be called on disconnect"
            )
            assert mock_client.aclose.called, (
                "httpx client aclose should be called on disconnect"
            )


# ===================================================================
# Router streaming disconnect detection
# ===================================================================

def _make_mock_request(is_disconnected=False):
    """Create a mock Starlette Request."""
    mock_req = MagicMock(spec=["is_disconnected", "headers", "method", "url"])
    mock_req.is_disconnected = AsyncMock(return_value=is_disconnected)
    mock_req.method = "POST"
    type(mock_req.url).path = PropertyMock(return_value="/v1/chat/completions")
    mock_req.headers = {}
    return mock_req


def _make_mock_stream_response(chunks, status=200):
    """Create a mock httpx response with streaming bytes."""
    mock_resp = MagicMock()
    mock_resp.status_code = status
    mock_resp.headers = {"content-type": "text/event-stream"}
    mock_resp.aiter_bytes = lambda: AsyncIterator(chunks)
    return mock_resp


def _make_mock_stream_response_from_aiter(aiter_func, status=200):
    """Create a mock httpx response whose aiter_bytes is a custom async generator."""
    mock_resp = MagicMock()
    mock_resp.status_code = status
    mock_resp.headers = {"content-type": "text/event-stream"}
    mock_resp.aiter_bytes = aiter_func
    return mock_resp


@pytest.fixture
def mock_server():
    """Create a minimal mock server object."""
    srv = MagicMock()
    srv.active_queries = 0
    srv.active_queries_lock = asyncio.Lock()
    srv.backend_ready = True
    srv.llama_process = MagicMock()
    srv.current_model = "test-model"
    srv.logger = MagicMock()
    srv.session_manager = AsyncMock()
    srv.config = {
        "server": {
            "max_concurrent_queries": 4,
            "session_single_flight_mode": "queue",
            "session_single_flight_max_queue_depth": 1,
        }
    }
    return srv


@pytest.mark.asyncio
async def test_router_stream_disconnect_calls_is_disconnected(mock_server):
    """Verify request.is_disconnected() is called during streaming (AC5)."""
    from proxy.router import proxy_to_local

    mock_req = _make_mock_request(is_disconnected=False)

    chunks = [b'data: test\n\n'] * 15  # 15 chunks to ensure counter reaches 10

    mock_resp = _make_mock_stream_response(chunks)

    with (
        patch("proxy.router._srv", return_value=mock_server),
        patch("proxy.router._is_self_healing_active", return_value=False),
        patch("proxy.router._check_slot_availability", return_value=None),
        patch("proxy.router._increment_active_queries"),
        patch("proxy.router._decrement_active_queries"),
        patch("proxy.router._handle_session") as mock_session,
        patch("proxy.router._build_slot_context", return_value=(None, None, 3.0)),
        patch("proxy.router._call_with_backend_retries", new_callable=AsyncMock) as mock_retry,
        patch("proxy.router.httpx.AsyncClient") as mock_client_cls,
        patch("proxy.router._schedule_token_increment"),
        patch("proxy.router._schedule_recv_token_increment"),
        patch("proxy.router.count_text_tokens", return_value=5),
        patch("proxy.router._extract_delta_text_from_sse_chunk", return_value=""),
        patch("proxy.router.evaluate_stream_guardrail", return_value=None),
        patch("proxy.router.log_request"),
        patch("proxy.router.log_response_chunk"),
    ):
        mock_session.return_value = {
            "session_id": "test-session-123",
            "session_created": True,
            "is_delta_request": False,
            "session_fallback_reason": None,
            "delta_messages": None,
            "body_override": None,
            "body_json": {"messages": [], "model": "test-model", "stream": True},
            "original_message_count": 0,
        }

        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_cm)
        mock_client.aclose = AsyncMock()
        mock_client_cls.return_value = mock_client
        mock_retry.return_value = (mock_cm, mock_resp)

        mock_req.body = AsyncMock(return_value=json.dumps(
            {"messages": [], "model": "test-model", "stream": True}
        ).encode())

        result = await proxy_to_local(mock_req, "v1/chat/completions")
        assert isinstance(result, StreamingResponse), (
            f"Expected StreamingResponse, got {type(result).__name__}"
        )

        collected = b""
        async for chunk in result.body_iterator:
            collected += chunk

        assert mock_req.is_disconnected.called, (
            "request.is_disconnected() should have been called during streaming"
        )


@pytest.mark.asyncio
async def test_router_stream_disconnect_triggers_cleanup(mock_server):
    """On disconnect, cleanup functions execute correctly (AC5)."""
    from proxy.router import proxy_to_local

    mock_req = _make_mock_request(is_disconnected=True)

    chunks = [b'data: test\n\n']

    mock_resp = _make_mock_stream_response(chunks)

    with (
        patch("proxy.router._srv", return_value=mock_server),
        patch("proxy.router._is_self_healing_active", return_value=False),
        patch("proxy.router._check_slot_availability", return_value=None),
        patch("proxy.router._increment_active_queries"),
        patch("proxy.router._decrement_active_queries") as mock_decrement,
        patch("proxy.router._handle_session") as mock_session,
        patch("proxy.router._build_slot_context", return_value=(None, None, 3.0)),
        patch("proxy.router._call_with_backend_retries", new_callable=AsyncMock) as mock_retry,
        patch("proxy.router.httpx.AsyncClient") as mock_client_cls,
        patch("proxy.router._schedule_token_increment"),
        patch("proxy.router._schedule_recv_token_increment"),
        patch("proxy.router.count_text_tokens", return_value=5),
        patch("proxy.router._extract_delta_text_from_sse_chunk", return_value=""),
        patch("proxy.router.evaluate_stream_guardrail", return_value=None),
        patch("proxy.router.log_request"),
        patch("proxy.router.log_response_chunk"),
    ):
        mock_session.return_value = {
            "session_id": "test-session-123",
            "session_created": True,
            "is_delta_request": False,
            "session_fallback_reason": None,
            "delta_messages": None,
            "body_override": None,
            "body_json": {"messages": [], "model": "test-model", "stream": True},
            "original_message_count": 0,
        }

        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_cm)
        mock_client.aclose = AsyncMock()
        mock_client_cls.return_value = mock_client
        mock_retry.return_value = (mock_cm, mock_resp)

        mock_req.body = AsyncMock(return_value=json.dumps(
            {"messages": [], "model": "test-model", "stream": True}
        ).encode())

        result = await proxy_to_local(mock_req, "v1/chat/completions")
        assert isinstance(result, StreamingResponse), (
            f"Expected StreamingResponse, got {type(result).__name__}"
        )

        collected = b""
        async for chunk in result.body_iterator:
            collected += chunk

        assert mock_decrement.called, (
            "_decrement_active_queries should have been called on cleanup"
        )
        assert mock_client.aclose.called, (
            "httpx client aclose should be called on cleanup"
        )
        assert mock_cm.__aexit__.called, (
            "stream context manager __aexit__ should be called on cleanup"
        )


@pytest.mark.asyncio
async def test_router_stream_disconnect_active_queries_not_leaked(mock_server):
    """Active queries counter does not leak on disconnect (AC5)."""
    from proxy.router import proxy_to_local

    mock_req = _make_mock_request(is_disconnected=True)
    session_id = "test-session-456"

    chunks = [b'data: test\n\n']

    mock_resp = _make_mock_stream_response(chunks)

    with (
        patch("proxy.router._srv", return_value=mock_server),
        patch("proxy.router._is_self_healing_active", return_value=False),
        patch("proxy.router._check_slot_availability", return_value=None),
        patch("proxy.router._increment_active_queries"),
        patch("proxy.router._handle_session") as mock_session,
        patch("proxy.router._build_slot_context", return_value=(None, None, 3.0)),
        patch("proxy.router._call_with_backend_retries", new_callable=AsyncMock) as mock_retry,
        patch("proxy.router.httpx.AsyncClient") as mock_client_cls,
        patch("proxy.router._schedule_token_increment"),
        patch("proxy.router._schedule_recv_token_increment"),
        patch("proxy.router.count_text_tokens", return_value=5),
        patch("proxy.router._extract_delta_text_from_sse_chunk", return_value=""),
        patch("proxy.router.evaluate_stream_guardrail", return_value=None),
        patch("proxy.router.log_request"),
        patch("proxy.router.log_response_chunk"),
        patch("proxy.router._decrement_active_queries") as mock_decrement,
    ):
        mock_session.return_value = {
            "session_id": session_id,
            "session_created": True,
            "is_delta_request": False,
            "session_fallback_reason": None,
            "delta_messages": None,
            "body_override": None,
            "body_json": {"messages": [], "model": "test-model", "stream": True},
            "original_message_count": 0,
        }

        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_cm)
        mock_client.aclose = AsyncMock()
        mock_client_cls.return_value = mock_client
        mock_retry.return_value = (mock_cm, mock_resp)

        mock_req.body = AsyncMock(return_value=json.dumps(
            {"messages": [], "model": "test-model", "stream": True}
        ).encode())

        result = await proxy_to_local(mock_req, "v1/chat/completions")
        assert isinstance(result, StreamingResponse), (
            f"Expected StreamingResponse, got {type(result).__name__}"
        )
        async for chunk in result.body_iterator:
            pass

        assert mock_decrement.called, (
            "active_queries must be decremented on disconnect"
        )


@pytest.mark.asyncio
async def test_router_stream_in_loop_disconnect_logs_terminal_finish(mock_server):
    """In-loop is_disconnected() detection logs a terminal
    'Stream finished: reason=client_disconnect' line (LP-0MSVRRTAB0078TMK)."""
    from proxy.router import proxy_to_local

    mock_req = _make_mock_request(is_disconnected=True)

    # >= 10 chunks so the disconnect check counter reaches 10 mid-stream.
    chunks = [b'data: {"choices": [{"delta": {"content": "A"}, "index": 0}]}\n\n'] * 15

    mock_resp = _make_mock_stream_response(chunks)

    with (
        patch("proxy.router._srv", return_value=mock_server),
        patch("proxy.router._is_self_healing_active", return_value=False),
        patch("proxy.router._check_slot_availability", return_value=None),
        patch("proxy.router._increment_active_queries"),
        patch("proxy.router._decrement_active_queries"),
        patch("proxy.router._handle_session") as mock_session,
        patch("proxy.router._build_slot_context", return_value=(None, None, 3.0)),
        patch("proxy.router._call_with_backend_retries", new_callable=AsyncMock) as mock_retry,
        patch("proxy.router.httpx.AsyncClient") as mock_client_cls,
        patch("proxy.router._schedule_token_increment"),
        patch("proxy.router._schedule_recv_token_increment"),
        patch("proxy.router.count_text_tokens", return_value=5),
        patch("proxy.router._extract_delta_text_from_sse_chunk", return_value=""),
        patch("proxy.router.evaluate_stream_guardrail", return_value=None),
        patch("proxy.router.log_request"),
        patch("proxy.router.log_response_chunk"),
    ):
        mock_session.return_value = {
            "session_id": "test-session-123",
            "session_created": True,
            "is_delta_request": False,
            "session_fallback_reason": None,
            "delta_messages": None,
            "body_override": None,
            "body_json": {"messages": [], "model": "test-model", "stream": True},
            "original_message_count": 0,
        }

        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_cm)
        mock_client.aclose = AsyncMock()
        mock_client_cls.return_value = mock_client
        mock_retry.return_value = (mock_cm, mock_resp)

        mock_req.body = AsyncMock(return_value=json.dumps(
            {"messages": [], "model": "test-model", "stream": True}
        ).encode())

        result = await proxy_to_local(mock_req, "v1/chat/completions")
        assert isinstance(result, StreamingResponse)
        async for chunk in result.body_iterator:
            pass

        terminal_calls = [
            c for c in mock_server.logger.info.call_args_list
            if "Stream finished: reason=client_disconnect" in str(c)
        ]
        assert terminal_calls, (
            "expected a terminal client_disconnect finish line on in-loop disconnect"
        )
        # logger.info is a MagicMock, so the format string + args are captured
        # separately (the proxy logs ``session=%s provider=local model=%s``).
        args = terminal_calls[0].args
        assert "session=%s provider=local model=%s" in args[0]
        assert "test-session-123" in args
        assert "test-model" in args


@pytest.mark.asyncio
async def test_router_stream_generator_exit_logs_terminal_finish(mock_server):
    """GeneratorExit (client disconnect / generator close) logs a terminal
    'Stream finished: reason=client_disconnect' line (LP-0MSVRRTAB0078TMK)."""
    from proxy.router import proxy_to_local

    mock_req = _make_mock_request(is_disconnected=False)
    chunks = [b'data: {"choices": [{"delta": {"content": "A"}, "index": 0}]}\n\n'] * 3

    mock_resp = _make_mock_stream_response(chunks)

    with (
        patch("proxy.router._srv", return_value=mock_server),
        patch("proxy.router._is_self_healing_active", return_value=False),
        patch("proxy.router._check_slot_availability", return_value=None),
        patch("proxy.router._increment_active_queries"),
        patch("proxy.router._decrement_active_queries"),
        patch("proxy.router._handle_session") as mock_session,
        patch("proxy.router._build_slot_context", return_value=(None, None, 3.0)),
        patch("proxy.router._call_with_backend_retries", new_callable=AsyncMock) as mock_retry,
        patch("proxy.router.httpx.AsyncClient") as mock_client_cls,
        patch("proxy.router._schedule_token_increment"),
        patch("proxy.router._schedule_recv_token_increment"),
        patch("proxy.router.count_text_tokens", return_value=5),
        patch("proxy.router._extract_delta_text_from_sse_chunk", return_value=""),
        patch("proxy.router.evaluate_stream_guardrail", return_value=None),
        patch("proxy.router.log_request"),
        patch("proxy.router.log_response_chunk"),
    ):
        mock_session.return_value = {
            "session_id": "test-session-123",
            "session_created": True,
            "is_delta_request": False,
            "session_fallback_reason": None,
            "delta_messages": None,
            "body_override": None,
            "body_json": {"messages": [], "model": "test-model", "stream": True},
            "original_message_count": 0,
        }

        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_cm)
        mock_client.aclose = AsyncMock()
        mock_client_cls.return_value = mock_client
        mock_retry.return_value = (mock_cm, mock_resp)

        mock_req.body = AsyncMock(return_value=json.dumps(
            {"messages": [], "model": "test-model", "stream": True}
        ).encode())

        result = await proxy_to_local(mock_req, "v1/chat/completions")
        assert isinstance(result, StreamingResponse)

        # Consume one chunk, then close the generator (simulates client
        # disconnect / framework generator close).
        gen = result.body_iterator.__aiter__()
        chunk = await gen.__anext__()
        assert chunk is not None
        await gen.aclose()

        terminal_calls = [
            c for c in mock_server.logger.info.call_args_list
            if "Stream finished: reason=client_disconnect" in str(c)
        ]
        assert terminal_calls, (
            "expected a terminal client_disconnect finish line on GeneratorExit"
        )
        args = terminal_calls[0].args
        assert "session=%s provider=local model=%s" in args[0]
        assert "test-session-123" in args
        assert "test-model" in args


def _make_scope_mock_request(is_disconnected=False):
    """Like ``_make_mock_request`` but carries a real ASGI scope dict, so the
    disconnect-verdict flags can be read/written (LP-0MXWBZU5A009KYLD)."""
    mock_req = MagicMock(
        spec=["is_disconnected", "headers", "method", "url", "scope"]
    )
    mock_req.is_disconnected = AsyncMock(return_value=is_disconnected)
    mock_req.method = "POST"
    type(mock_req.url).path = PropertyMock(return_value="/v1/chat/completions")
    mock_req.headers = {}
    mock_req.scope = {}
    return mock_req


@pytest.mark.asyncio
async def test_router_stream_internal_discard_close_logs_internally_discarded(
    mock_server,
):
    """LP-0MXWBZU5A009KYLD AC3: a generator close whose request scope carries
    the internal-discard verdict (the proxy abandoned the stream) is logged
    as ``reason=internally_discarded`` — never as a downstream
    ``client_disconnect`` — and the history-skip line names
    ``internal_discard``, not ``aborted_turn``."""
    from proxy.disconnect_reaper import mark_stream_internally_discarded
    from proxy.router import proxy_to_local

    mock_req = _make_scope_mock_request(is_disconnected=False)
    chunks = [b'data: {"choices": [{"delta": {"content": "A"}, "index": 0}]}\n\n'] * 3

    mock_resp = _make_mock_stream_response(chunks)

    with (
        patch("proxy.router._srv", return_value=mock_server),
        patch("proxy.router._is_self_healing_active", return_value=False),
        patch("proxy.router._check_slot_availability", return_value=None),
        patch("proxy.router._increment_active_queries"),
        patch("proxy.router._decrement_active_queries"),
        patch("proxy.router._handle_session") as mock_session,
        patch("proxy.router._build_slot_context", return_value=(None, None, 3.0)),
        patch("proxy.router._call_with_backend_retries", new_callable=AsyncMock) as mock_retry,
        patch("proxy.router.httpx.AsyncClient") as mock_client_cls,
        patch("proxy.router._schedule_token_increment"),
        patch("proxy.router._schedule_recv_token_increment"),
        patch("proxy.router.count_text_tokens", return_value=5),
        patch("proxy.router._extract_delta_text_from_sse_chunk", return_value=""),
        patch("proxy.router.evaluate_stream_guardrail", return_value=None),
        patch("proxy.router.log_request"),
        patch("proxy.router.log_response_chunk"),
    ):
        mock_session.return_value = {
            "session_id": "test-session-123",
            "session_created": True,
            "is_delta_request": False,
            "session_fallback_reason": None,
            "delta_messages": None,
            "body_override": None,
            "body_json": {"messages": [], "model": "test-model", "stream": True},
            "original_message_count": 0,
        }

        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_cm)
        mock_client.aclose = AsyncMock()
        mock_client_cls.return_value = mock_client
        mock_retry.return_value = (mock_cm, mock_resp)

        mock_req.body = AsyncMock(return_value=json.dumps(
            {"messages": [], "model": "test-model", "stream": True}
        ).encode())

        result = await proxy_to_local(mock_req, "v1/chat/completions")
        assert isinstance(result, StreamingResponse)

        # Consume one chunk, then mark the internal-discard verdict (the
        # proxy abandoned the stream) and close the generator.
        gen = result.body_iterator.__aiter__()
        chunk = await gen.__anext__()
        assert chunk is not None
        mark_stream_internally_discarded(mock_req)
        await gen.aclose()

        info_calls = [str(c) for c in mock_server.logger.info.call_args_list]
        discard_calls = [
            c for c in info_calls
            if "Stream finished: reason=internally_discarded" in c
        ]
        assert discard_calls, (
            "expected a terminal internally_discarded finish line on an "
            "internally discarded generator close"
        )
        assert not [
            c for c in info_calls
            if "Stream finished: reason=client_disconnect" in c
        ], "an internal discard must never be logged as client_disconnect"
        skipped = [
            c for c in mock_server.logger.info.call_args_list
            if "session_history_skipped" in str(c)
        ]
        assert skipped, "the aborted stream still skips history persistence"
        assert "internal_discard" in str(skipped[0]), (
            f"the history-skip line must name internal_discard: {skipped[0]!r}"
        )
        assert "aborted_turn" not in str(skipped[0])


def test_attribute_local_stream_close_internal_discard_verdict():
    """LP-0MXWBZU5A009KYLD AC3: the close-attribution helper logs
    ``internally_discarded`` (and reports not-a-disconnect) when the scope
    carries the internal-discard verdict."""
    from proxy.disconnect_reaper import mark_stream_internally_discarded
    from proxy.router import _attribute_local_stream_close

    srv = MagicMock()
    request = SimpleNamespace(scope={})
    mark_stream_internally_discarded(request)

    was_disconnect = _attribute_local_stream_close(
        srv, "sess-1", "test-model", request
    )

    assert was_disconnect is False
    messages = [str(c) for c in srv.logger.info.call_args_list]
    assert any("reason=internally_discarded" in m for m in messages)
    assert not any("reason=client_disconnect" in m for m in messages)


def test_attribute_local_stream_close_unmarked_keeps_client_disconnect():
    """LP-0MXWBZU5A009KYLD AC3: an unmarked close (a real downstream
    disconnect the in-loop poll and reaper did not confirm) keeps the
    ``client_disconnect`` attribution."""
    from proxy.router import _attribute_local_stream_close

    srv = MagicMock()
    request = SimpleNamespace(scope={})

    was_disconnect = _attribute_local_stream_close(
        srv, "sess-1", "test-model", request
    )

    assert was_disconnect is True
    messages = [str(c) for c in srv.logger.info.call_args_list]
    assert any("reason=client_disconnect" in m for m in messages)
    assert not any("reason=internally_discarded" in m for m in messages)


def test_attribute_local_stream_close_reaper_verdict_keeps_client_disconnect():
    """LP-0MXWBZU5A009KYLD AC3: a reaper-confirmed disconnect keeps the
    ``client_disconnect`` attribution even on a generator close."""
    from proxy.disconnect_reaper import mark_client_disconnected
    from proxy.router import _attribute_local_stream_close

    srv = MagicMock()
    request = SimpleNamespace(scope={})
    mark_client_disconnected(request)

    was_disconnect = _attribute_local_stream_close(
        srv, "sess-1", "test-model", request
    )

    assert was_disconnect is True
    messages = [str(c) for c in srv.logger.info.call_args_list]
    assert any("reason=client_disconnect" in m for m in messages)
    assert not any("reason=internally_discarded" in m for m in messages)


@pytest.mark.asyncio
async def test_router_stream_reaper_cancel_logs_terminal_finish(mock_server):
    """Disconnect-reaper task cancellation (CancelledError) logs a terminal
    'Stream finished: reason=client_disconnect' line (LP-0MSVRRTAB0078TMK)."""
    from proxy.router import proxy_to_local

    mock_req = _make_mock_request(is_disconnected=False)

    _hang = asyncio.Event()

    async def _hanging_aiter():
        yield b'data: {"choices": [{"delta": {"content": "A"}, "index": 0}]}\n\n'
        await _hang.wait()  # upstream stalls after the first chunk

    mock_resp = _make_mock_stream_response_from_aiter(_hanging_aiter)

    with (
        patch("proxy.router._srv", return_value=mock_server),
        patch("proxy.router._is_self_healing_active", return_value=False),
        patch("proxy.router._check_slot_availability", return_value=None),
        patch("proxy.router._increment_active_queries"),
        patch("proxy.router._decrement_active_queries"),
        patch("proxy.router._handle_session") as mock_session,
        patch("proxy.router._build_slot_context", return_value=(None, None, 3.0)),
        patch("proxy.router._call_with_backend_retries", new_callable=AsyncMock) as mock_retry,
        patch("proxy.router.httpx.AsyncClient") as mock_client_cls,
        patch("proxy.router._schedule_token_increment"),
        patch("proxy.router._schedule_recv_token_increment"),
        patch("proxy.router.count_text_tokens", return_value=5),
        patch("proxy.router._extract_delta_text_from_sse_chunk", return_value=""),
        patch("proxy.router.evaluate_stream_guardrail", return_value=None),
        patch("proxy.router.log_request"),
        patch("proxy.router.log_response_chunk"),
    ):
        mock_session.return_value = {
            "session_id": "test-session-123",
            "session_created": True,
            "is_delta_request": False,
            "session_fallback_reason": None,
            "delta_messages": None,
            "body_override": None,
            "body_json": {"messages": [], "model": "test-model", "stream": True},
            "original_message_count": 0,
        }

        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_cm)
        mock_client.aclose = AsyncMock()
        mock_client_cls.return_value = mock_client
        mock_retry.return_value = (mock_cm, mock_resp)

        mock_req.body = AsyncMock(return_value=json.dumps(
            {"messages": [], "model": "test-model", "stream": True}
        ).encode())

        result = await proxy_to_local(mock_req, "v1/chat/completions")
        assert isinstance(result, StreamingResponse)

        # Consume the stream in a background task, then cancel it the way the
        # disconnect reaper cancels the in-flight request task.
        async def _consume():
            async for _chunk in result.body_iterator:
                pass

        consume_task = asyncio.ensure_future(_consume())
        await asyncio.sleep(0.05)  # generator is now streaming the first chunk
        consume_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consume_task

        terminal_calls = [
            c for c in mock_server.logger.info.call_args_list
            if "Stream finished: reason=client_disconnect" in str(c)
        ]
        assert terminal_calls, (
            "expected a terminal client_disconnect finish line on reaper cancel"
        )
        args = terminal_calls[0].args
        assert "session=%s provider=local model=%s" in args[0]
        assert "test-session-123" in args
        assert "test-model" in args

        _hang.set()  # release the stalled upstream read
        await asyncio.sleep(0.05)


# ===================================================================
# Non-streaming disconnect tests
# ===================================================================

@pytest.mark.asyncio
async def test_non_streaming_disconnect_before_request(mock_server):
    """Non-streaming path detects disconnect before sending to backend."""
    from proxy.router import proxy_to_local

    mock_req = _make_mock_request(is_disconnected=True)
    mock_req.body = AsyncMock(return_value=json.dumps(
        {"messages": [{"role": "user", "content": "Hello"}], "model": "test-model"}
    ).encode())

    with (
        patch("proxy.router._srv", return_value=mock_server),
        patch("proxy.router._is_self_healing_active", return_value=False),
        patch("proxy.router._check_slot_availability", return_value=None),
        patch("proxy.router._increment_active_queries"),
        patch("proxy.router._decrement_active_queries"),
        patch("proxy.router._handle_session") as mock_session,
        patch("proxy.router._build_slot_context", return_value=(None, None, 3.0)),
        patch("proxy.router._call_with_backend_retries", new_callable=AsyncMock),
        patch("proxy.router._call_with_empty_retry", new_callable=AsyncMock) as mock_empty_retry,
        patch("proxy.router._estimate_tokens_sent", return_value=10),
        patch("proxy.router._schedule_token_increment"),
        patch("proxy.router._schedule_recv_token_increment"),
        patch("proxy.router.log_request"),
        patch("proxy.router.log_response"),
    ):
        mock_resp_for_nonstream = MagicMock()
        mock_resp_for_nonstream.status_code = 200
        mock_resp_for_nonstream.headers = {"content-type": "application/json"}
        mock_resp_for_nonstream.content = b'{"choices": [{"message": {"content": "Hi"}}]}'
        mock_empty_retry.return_value = mock_resp_for_nonstream

        mock_session.return_value = {
            "session_id": "test-session-ns",
            "session_created": False,
            "is_delta_request": False,
            "session_fallback_reason": None,
            "delta_messages": None,
            "body_override": None,
            "body_json": {"messages": [{"role": "user", "content": "Hello"}], "model": "test-model"},
            "original_message_count": 1,
        }

        result = await proxy_to_local(mock_req, "v1/chat/completions")

        assert result is not None


# ===================================================================
# Pre-first-byte (prefill) disconnect detection (LP-0MVLFVY6K003VYEL)
# ===================================================================


@pytest.mark.asyncio
async def test_reaper_records_confirmed_disconnect_verdict():
    """The reaper records its confirmed verdict on the request's ASGI scope
    before cancelling, so the prefill release path can act on it
    synchronously (a cancelled task cannot re-probe the connection)."""
    from proxy.disconnect_reaper import (
        DisconnectReaper,
        client_disconnect_observed,
        reaper_registry,
    )

    reaper_registry.clear()

    gone = MagicMock()
    gone.scope = {"type": "http"}
    gone.is_disconnected = AsyncMock(return_value=True)
    alive = MagicMock()
    alive.scope = {"type": "http"}
    alive.is_disconnected = AsyncMock(return_value=False)

    async def _long_running():
        await asyncio.sleep(60)

    gone_task = asyncio.create_task(_long_running())
    alive_task = asyncio.create_task(_long_running())
    reaper_registry[gone_task] = gone
    reaper_registry[alive_task] = alive

    try:
        await DisconnectReaper().reap_once()

        assert client_disconnect_observed(gone) is True, (
            "a reaped request must carry the confirmed disconnect verdict"
        )
        assert client_disconnect_observed(alive) is False, (
            "a connected request must never be marked disconnected"
        )
        with pytest.raises(asyncio.CancelledError):
            await gone_task
        assert not alive_task.cancelled()
    finally:
        for task in (gone_task, alive_task):
            if not task.done():
                task.cancel()
        reaper_registry.clear()


def test_client_disconnect_observed_is_fail_closed():
    """A missing/inconclusive verdict must read as 'connected' — a live but
    slow prefill must never be released on an inference."""
    from proxy.disconnect_reaper import (
        CLIENT_DISCONNECTED_SCOPE_KEY,
        client_disconnect_observed,
        mark_client_disconnected,
    )

    assert client_disconnect_observed(None) is False
    assert client_disconnect_observed(object()) is False

    no_scope = MagicMock(spec=["headers"])
    assert client_disconnect_observed(no_scope) is False

    inconclusive = MagicMock()
    inconclusive.scope = {CLIENT_DISCONNECTED_SCOPE_KEY: "yes"}
    assert client_disconnect_observed(inconclusive) is False, (
        "only an explicit True is a confirmed disconnect"
    )

    confirmed = MagicMock()
    confirmed.scope = {}
    mark_client_disconnected(confirmed)
    assert client_disconnect_observed(confirmed) is True


@pytest.mark.asyncio
async def test_router_prefill_disconnect_returns_499_without_backend_error(
    mock_server,
):
    """A client that disappears while the dispatch awaits its first byte must
    not be treated as a backend fault: the request ends with a 499 (no client
    left), the local backend stays ready, and no 5xx metric is recorded."""
    from proxy.router import proxy_to_local

    mock_server.config["server"]["local_dispatch_lease_prefill_poll_seconds"] = 0.05
    mock_server.config["server"]["local_prefill_deadline_seconds"] = 0
    mock_server.config["server"]["local_dispatch_first_byte_timeout_seconds"] = 30

    mock_req = _make_mock_request(is_disconnected=True)

    async def _never_returns(*_args, **_kwargs):
        await asyncio.sleep(30)

    with (
        patch("proxy.router._srv", return_value=mock_server),
        patch("proxy.router._is_self_healing_active", return_value=False),
        patch("proxy.router._check_slot_availability", return_value=None),
        patch("proxy.router._increment_active_queries"),
        patch("proxy.router._decrement_active_queries"),
        patch("proxy.router._handle_session") as mock_session,
        patch("proxy.router._build_slot_context", return_value=(None, None, 3.0)),
        patch("proxy.router._call_with_backend_retries", _never_returns),
        patch("proxy.router.httpx.AsyncClient") as mock_client_cls,
        patch("proxy.router._schedule_token_increment"),
        patch("proxy.router._schedule_recv_token_increment"),
        patch("proxy.router.count_text_tokens", return_value=5),
        patch("proxy.router._extract_delta_text_from_sse_chunk", return_value=""),
        patch("proxy.router.log_request"),
        patch("proxy.router.log_response_chunk"),
        patch("proxy.router.record_http_error") as mock_record_http_error,
    ):
        mock_session.return_value = {
            "session_id": "prefill-dead-session",
            "session_created": False,
            "is_delta_request": False,
            "session_fallback_reason": None,
            "delta_messages": None,
            "body_override": None,
            "body_json": {"messages": [], "model": "test-model", "stream": True},
            "original_message_count": 0,
        }

        mock_client = MagicMock()
        mock_client.aclose = AsyncMock()
        mock_client_cls.return_value = mock_client

        mock_req.body = AsyncMock(
            return_value=json.dumps(
                {"messages": [], "model": "test-model", "stream": True}
            ).encode()
        )

        result = await proxy_to_local(mock_req, "v1/chat/completions")

        assert getattr(result, "status_code", None) == 499, (
            f"expected a 499 for a client that vanished during prefill, "
            f"got {getattr(result, 'status_code', result)!r}"
        )
        assert mock_req.is_disconnected.called, (
            "the prefill wait must probe the client connection"
        )
        assert mock_server.backend_ready is True, (
            "a client disconnect is not a backend fault — the local backend "
            "must not be cooled down"
        )
        assert not mock_record_http_error.called, (
            "a client disconnect must not be recorded as a 5xx backend error"
        )
