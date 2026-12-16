"""Pre-content local stream ReadErrors detour instead of ending the turn.

LP-0MXP2NSSP004ELU0. Measured 2026-12-15 (18:51:54 and 19:37:59): a local
``ReadError`` on the stream loop's first iteration — before any chunk reached
the client — synthesised ``finish_reason=error tokens=missing`` on a path the
peek-only detour could not reach (the peek had buffered a ``prompt_progress``
chunk, or the death came on the live read after the peek exited).

Nothing has been yielded at that point, so the request must be served by the
configured remote chain instead: ``proxy_to_local`` returns the retryable 503
detour, marks local terminal for the request, and the provider chain moves to
the next provider. Once a chunk has been yielded the stream is committed and
the behaviour is unchanged (the error names the proxy-side abort).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import proxy.provider as provider
import proxy.router as router
import proxy.router_helpers as helpers
import proxy.server as server
import pytest
from fastapi.responses import JSONResponse, StreamingResponse

from proxy import local_abort_reason, prefill_eta

MODEL = "Qwen3"
SESSION = "sess-pre-content-detour"
REMOTE_PROVIDER = "remote-fallback"
PROMPT_TOKENS = 56_000
PRICED_NEW_TOKENS = 150

_CONTENT_CHUNK = (
    b'data: {"choices":[{"delta":{"content":"hi"},"index":0}],'
    b'"created":0,"id":"chatcmpl-1","model":"Qwen3",'
    b'"object":"chat.completion.chunk"}\n\n'
)
_FINISH_CHUNK = (
    b'data: {"choices":[{"finish_reason":"stop","index":0,"delta":{}}],'
    b'"created":0,"id":"chatcmpl-finish","model":"Qwen3",'
    b'"object":"chat.completion.chunk"}\n\n'
)
_DONE = b"data: [DONE]\n\n"
_REMOTE_ANSWER = (
    b'data: {"choices":[{"delta":{"content":"Remote answer"},"index":0}]}\n\n'
)


def _warm_progress() -> bytes:
    """A genuinely warm ``prompt_progress`` event (no abort: deficit ~0)."""
    payload = {
        "choices": [
            {
                "finish_reason": None,
                "index": 0,
                "delta": {"role": "assistant", "content": None},
            }
        ],
        "created": 0,
        "id": "chatcmpl-progress",
        "model": MODEL,
        "system_fingerprint": "b8782-e97492369",
        "object": "chat.completion.chunk",
        "prompt_progress": {
            "total": PROMPT_TOKENS,
            "cache": PROMPT_TOKENS - 30,
            "processed": 0,
            "time_ms": 15,
        },
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


SERVER_CONFIG = {
    "server": {
        "llama_router_mode": False,
        "llama_server_port": 8080,
        "max_concurrent_queries": 8,
        "session_slot_pool_size": 4,
        "local_max_concurrent_prefills": 4,
        "local_dispatch_lease_timeout_seconds": 30,
        "local_dispatch_lease_per_token_seconds": 0.0,
        "local_dispatch_lease_max_seconds": 1500,
        "local_dispatch_lease_prefill_poll_seconds": 0.05,
        "local_dispatch_lease_prefill_buffer_seconds": 0.5,
        "local_dispatch_no_progress_timeout_seconds": 180,
        "local_dispatch_max_prefill_seconds": 900,
        "local_prefill_deadline_seconds": 120,
        "local_admission_guard_budget_safety_fraction": 0.95,
        "local_dispatch_first_byte_timeout_seconds": 840,
        "local_dispatch_prefill_observability_warn_seconds": 0,
        "session_single_flight_mode": "bypass",
        "disconnect_cleanup_timeout": 1,
        "stream_heartbeat_interval_seconds": 0.05,
        "stream_idle_timeout_seconds": 60,
        "session_guardrail_max_runtime_seconds": 3600,
        "session_guardrail_max_completion_tokens": 4096,
        "session_guardrail_repetition_min_pattern_chars": 100,
        "session_guardrail_repetition_min_repeats": 3,
        "session_guardrail_invalidate_on_cutoff": False,
        "session_guardrail_invalidate_on_repetition": False,
        "session_guardrail_max_token_rate": 0,
        "session_guardrail_token_rate_window_seconds": 60,
    }
}


class _Upstream:
    """Fake SSE upstream: yields its chunks, then raises *exc* (if any)."""

    status_code = 200
    headers = {"content-type": "text/event-stream"}

    def __init__(self, chunks=(), exc=None):
        self._chunks = list(chunks)
        self._exc = exc
        self.entry_count = 0

    async def aiter_bytes(self):
        self.entry_count += 1
        for chunk in self._chunks:
            yield chunk
        if self._exc is not None:
            raise self._exc

    async def aread(self):
        return b""


class _CM:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *exc):
        return False


class _Request:
    """Minimal FastAPI ``Request`` stand-in for a streaming local dispatch."""

    method = "POST"
    url = type("U", (), {"path": "/v1/chat/completions"})()

    def __init__(self, session: str = SESSION):
        self.headers = {"host": "localhost", "x-session-id": session}
        self._body = json.dumps(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            }
        ).encode()
        self._local_admission_evidence = {
            "estimated_tokens": PROMPT_TOKENS,
            "cached_ratio": 0.0,
            "new_tokens": PRICED_NEW_TOKENS,
        }

    async def body(self):
        return self._body

    async def is_disconnected(self):
        return False


@pytest.fixture(autouse=True)
def _reset_state():
    prefill_eta.reset()
    local_abort_reason.clear_local_aborts()
    provider._provider_unavailable_until.clear()
    provider._provider_failure_count.clear()
    provider._usage_reset_at.clear()
    helpers._reset_prefill_thrash_cooldowns()
    yield
    prefill_eta.reset()
    local_abort_reason.clear_local_aborts()
    provider._provider_unavailable_until.clear()
    provider._provider_failure_count.clear()
    provider._usage_reset_at.clear()
    helpers._reset_prefill_thrash_cooldowns()


def _install_server(monkeypatch, server_config_extra: dict | None = None) -> None:
    config = json.loads(json.dumps(SERVER_CONFIG))
    config["server"].update(server_config_extra or {})
    monkeypatch.setattr(server, "config", config)
    monkeypatch.setattr(server, "active_queries", 0)
    monkeypatch.setattr(server, "active_queries_lock", __import__("asyncio").Lock())
    monkeypatch.setattr(server, "local_active_queries", 0)
    monkeypatch.setattr(
        server, "local_active_queries_lock", __import__("asyncio").Lock()
    )
    monkeypatch.setattr(server, "local_generating_queries", 0)
    monkeypatch.setattr(
        server, "local_generating_queries_lock", __import__("asyncio").Lock()
    )
    monkeypatch.setattr(server, "local_generating_sessions", set())
    monkeypatch.setattr(server, "local_prefill_in_flight", {})
    monkeypatch.setattr(
        server, "local_prefill_in_flight_lock", __import__("asyncio").Lock()
    )
    monkeypatch.setattr(server, "local_dispatch_records", {})
    monkeypatch.setattr(
        server, "local_dispatch_records_lock", __import__("asyncio").Lock()
    )
    monkeypatch.setattr(server, "per_model_queries", {})
    monkeypatch.setattr(
        server, "per_model_queries_lock", __import__("asyncio").Lock()
    )
    monkeypatch.setattr(server, "backend_ready", True)
    monkeypatch.setattr(server, "llama_process", MagicMock(poll=lambda: None, pid=1))
    monkeypatch.setattr(server, "current_model", MODEL)
    monkeypatch.setattr(server, "session_manager", MagicMock())
    monkeypatch.setattr(server, "logger", MagicMock())


def _patch_router(monkeypatch, upstream: _Upstream):
    """Patch everything around the dispatch so the real router code runs."""
    client = MagicMock()
    client.stream = MagicMock(return_value=_CM(upstream))
    client.aclose = AsyncMock()

    async def _session(*args, **_kwargs):
        body_json = args[1] if len(args) > 1 else {}
        return {
            "session_id": SESSION,
            "session_id_header": SESSION,
            "session_created": False,
            "is_delta_request": False,
            "session_fallback_reason": None,
            "delta_messages": [],
            "body_override": None,
            "body_json": body_json,
            "original_message_count": 1,
            "session_explicit": True,
        }

    async def _retry(factory, **_kwargs):
        return await factory()

    update_session_and_slot = AsyncMock()
    monkeypatch.setattr(router, "_is_self_healing_active", lambda: False)
    monkeypatch.setattr(router, "_check_slot_availability", AsyncMock(return_value=None))
    monkeypatch.setattr(router, "_handle_session", _session)
    monkeypatch.setattr(
        router, "_build_slot_context", MagicMock(return_value=(None, None, 3.0))
    )
    monkeypatch.setattr(router.httpx, "AsyncClient", MagicMock(return_value=client))
    monkeypatch.setattr(router, "_schedule_token_increment", AsyncMock())
    monkeypatch.setattr(router, "_schedule_recv_token_increment", AsyncMock())
    monkeypatch.setattr(router, "_schedule_traffic_recording", MagicMock())
    monkeypatch.setattr(router, "count_text_tokens", MagicMock(return_value=5))
    monkeypatch.setattr(
        router, "_extract_delta_text_from_sse_chunk", MagicMock(return_value="")
    )
    monkeypatch.setattr(router, "evaluate_stream_guardrail", MagicMock(return_value=None))
    monkeypatch.setattr(router, "log_request", MagicMock())
    monkeypatch.setattr(router, "_call_with_backend_retries", _retry)
    monkeypatch.setattr(router, "_update_session_and_slot", update_session_and_slot)
    monkeypatch.setattr(router, "_restore_slot_snapshot", AsyncMock(return_value=False))
    monkeypatch.setattr(
        router, "_detect_restore_signal_from_llama_log", MagicMock(return_value=False)
    )
    monkeypatch.setattr(
        "proxy.session._resolve_log_path", MagicMock(return_value=Path("/nonexistent"))
    )
    monkeypatch.setattr(
        "proxy.provider._estimate_effective_prompt_tokens_for_routing",
        AsyncMock(return_value=PROMPT_TOKENS),
    )
    return {"client": client, "update_session_and_slot": update_session_and_slot}


def _log_lines(level: str) -> list[str]:
    lines: list[str] = []
    for call in getattr(server.logger, level).call_args_list:
        template = str(call.args[0]) if call.args else ""
        args = call.args[1:]
        if args and "%" in template:
            try:
                lines.append(template % args)
                continue
            except (TypeError, ValueError):
                pass
        lines.append(
            template + (" " + " ".join(str(a) for a in args) if args else "")
        )
    return lines


def _terminal_error_choices(received: bytes) -> list[dict]:
    choices: list[dict] = []
    for line in received.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("data:") or '"finish_reason"' not in line:
            continue
        try:
            payload = json.loads(line[5:].strip())
        except Exception:
            continue
        for choice in payload.get("choices") or []:
            if isinstance(choice, dict) and choice.get("finish_reason") == "error":
                choices.append(choice)
    return choices


def _mixed_chain_config() -> dict:
    return {
        "name": MODEL,
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": MODEL},
            {
                "name": REMOTE_PROVIDER,
                "type": "remote",
                "endpoint": "https://api.openai.com/v1",
                "api_key_env": "OPENAI_API_KEY",
            },
        ],
    }


class _ChainCalls:
    """Records both dispatches of one chain turn (local first, then remote)."""

    def __init__(self):
        self.local: list[str] = []
        self.remote: list[str] = []

    def install(self, monkeypatch) -> None:
        async def _local(request, path):
            self.local.append(path)
            return await router.proxy_to_local(request, path)

        async def _remote(request, path, provider_cfg):
            self.remote.append(provider_cfg.get("name"))

            async def _body():
                for chunk in (_REMOTE_ANSWER, _FINISH_CHUNK, _DONE):
                    yield chunk

            return StreamingResponse(
                _body(), status_code=200, media_type="text/event-stream"
            )

        monkeypatch.setattr(provider, "_get_proxy_to_local", lambda: _local)
        monkeypatch.setattr(provider, "_get_proxy_to_remote", lambda: _remote)


async def _drive_chain(request) -> tuple[object, bytes]:
    result = await provider.proxy_with_fallback(
        request, "v1/chat/completions", _mixed_chain_config(), server.config
    )
    received = b""
    if isinstance(result, StreamingResponse):
        async for chunk in result.body_iterator:
            received += chunk
    return result, received


# ---------------------------------------------------------------------------
# Predicate unit rows
# ---------------------------------------------------------------------------


def test_predicate_fires_only_before_the_first_yield_for_connection_errors():
    assert router._is_pre_content_stream_detour(httpx.ReadError("dead"), False) is True
    assert (
        router._is_pre_content_stream_detour(httpx.ConnectError("dead"), False) is True
    )
    assert (
        router._is_pre_content_stream_detour(
            httpx.RemoteProtocolError("dead"), False
        )
        is True
    )
    # Already yielded: the stream is committed, no detour (no duplicated output).
    assert router._is_pre_content_stream_detour(httpx.ReadError("dead"), True) is False
    # Non-connection failures keep the existing behaviour.
    assert router._is_pre_content_stream_detour(ValueError("bug"), False) is False
    assert router._is_pre_content_stream_detour(None, False) is False


# ---------------------------------------------------------------------------
# AC1 / AC3 — first stream-loop iteration ReadError with no content detours
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_first_iteration_read_error_without_content_returns_503_detour(
    monkeypatch,
):
    """A pre-content first-iteration ReadError returns the retryable 503."""
    _install_server(monkeypatch, {"local_measured_cache_abort_enabled": 0})
    upstream = _Upstream([], httpx.ReadError("local socket died"))
    mocks = _patch_router(monkeypatch, upstream)
    request = _Request()

    result = await router.proxy_to_local(request, "v1/chat/completions")

    assert not isinstance(result, StreamingResponse), (
        "nothing was yielded, so the dispatch must stay uncommitted for the "
        f"provider chain to detour (got {type(result).__name__})"
    )
    assert isinstance(result, JSONResponse)
    assert result.status_code == 503
    # Existing request-scoped terminal marking: a re-entry cannot re-dispatch
    # the same request to local.
    assert helpers._local_dispatch_terminal_at(request) is not None
    second = await router.proxy_to_local(request, "v1/chat/completions")
    assert second.status_code == 503
    from proxy.admission_reserve import local_dispatch_reason

    assert local_dispatch_reason(second) == "post_deadline_terminal"
    assert upstream.entry_count == 1, "the terminal mark must stop a re-dispatch"
    assert mocks["update_session_and_slot"].await_count == 0, (
        "a detoured turn must not persist session/slot state"
    )
    # No answered-turn error markers for a turn that will be served elsewhere.
    assert not any("tokens=missing" in line for line in _log_lines("info"))
    assert not any("Stream error:" in line for line in _log_lines("warning"))
    assert any(
        "local_stream_pre_content_detour" in line
        and "ReadError" in line
        for line in _log_lines("warning")
    ), _log_lines("warning")
    # Exactly-once credit release: no dispatch record or counter leak.
    assert server.local_active_queries == 0


@pytest.mark.asyncio
async def test_peek_captured_read_error_with_buffered_progress_still_detours(
    monkeypatch,
):
    """The 19:37:59 shape: peek buffered a ``prompt_progress`` chunk, then died.

    The captured error carries a non-empty raw buffer, so the peek-time guard
    does not fire; the stream loop replays the (suppressed) progress chunk and
    then raises the ReadError on its first iteration. Nothing was yielded, so
    the request still detours instead of synthesising ``stream_exception``.
    """
    _install_server(monkeypatch)
    upstream = _Upstream([_warm_progress()], httpx.ReadError("dead after progress"))
    _patch_router(monkeypatch, upstream)
    request = _Request()

    result = await router.proxy_to_local(request, "v1/chat/completions")

    assert not isinstance(result, StreamingResponse), (
        "the buffered progress chunk is proxy-internal and never client-visible; "
        "the first iteration error must still detour"
    )
    assert result.status_code == 503
    assert not any("tokens=missing" in line for line in _log_lines("info"))
    assert any(
        "local_stream_pre_content_detour" in line for line in _log_lines("warning")
    ), _log_lines("warning")


@pytest.mark.asyncio
async def test_first_iteration_read_error_is_served_by_the_remote_chain(monkeypatch):
    """AC1/AC3: the chain serves the request from the next (remote) provider."""
    _install_server(monkeypatch, {"local_measured_cache_abort_enabled": 0})
    upstream = _Upstream([], httpx.ReadError("local socket died"))
    _patch_router(monkeypatch, upstream)
    calls = _ChainCalls()
    calls.install(monkeypatch)
    monkeypatch.setattr(provider, "_get_local_concurrency_info", lambda *a, **k: (0, 1))
    request = _Request()

    result, received = await _drive_chain(request)

    assert calls.local == ["v1/chat/completions"], "local is attempted first"
    assert calls.remote == [REMOTE_PROVIDER], (
        "the pre-content local failure must fall through to the remote chain: "
        f"local={calls.local} remote={calls.remote}"
    )
    assert isinstance(result, StreamingResponse)
    assert b"stream_exception" not in received, received[:400]
    assert _REMOTE_ANSWER in received, received[:400]
    assert not any(
        "tokens=missing" in line for line in _log_lines("info")
    ), "the detoured local turn must not report an unanswered-turn finish line"
    assert upstream.entry_count == 1, "local must not be re-dispatched in-request"
    assert helpers._local_dispatch_terminal_at(request) is not None
    assert server.local_active_queries == 0


# ---------------------------------------------------------------------------
# AC2 / AC3 — after content the behaviour is unchanged (no re-dispatch)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_content_read_error_still_errors_without_redispatch(monkeypatch):
    """AC2/AC3: content was yielded ⇒ terminate with the error, never re-route."""
    _install_server(monkeypatch)
    upstream = _Upstream([_CONTENT_CHUNK], httpx.ReadError("died mid-stream"))
    _patch_router(monkeypatch, upstream)
    calls = _ChainCalls()
    calls.install(monkeypatch)
    monkeypatch.setattr(provider, "_get_local_concurrency_info", lambda *a, **k: (0, 1))
    request = _Request()

    result, received = await _drive_chain(request)

    assert isinstance(result, StreamingResponse)
    assert calls.local == ["v1/chat/completions"]
    assert calls.remote == [], (
        "a committed stream must never be re-dispatched: duplicate output"
    )
    assert received.count(b'"hi"') == 1, received[:400]
    assert _terminal_error_choices(received), received[-400:]
    assert b"stream_exception" in received
    assert _DONE in received


@pytest.mark.asyncio
async def test_post_content_read_error_names_the_proxy_side_abort(monkeypatch):
    """AC2: an after-content failure still names the proxy-side abort."""
    _install_server(monkeypatch)
    local_abort_reason.note_local_abort(SESSION, "tenancy_lease_expired")
    upstream = _Upstream([_CONTENT_CHUNK], httpx.ReadError("died mid-stream"))
    _patch_router(monkeypatch, upstream)
    request = _Request()

    response = await router.proxy_to_local(request, "v1/chat/completions")
    assert isinstance(response, StreamingResponse)
    received = b""
    async for chunk in response.body_iterator:
        received += chunk

    errors = _terminal_error_choices(received)
    assert len(errors) == 1, received[-400:]
    message = str((errors[0].get("error") or {}).get("message") or "")
    assert "proxy-side" in message and "tenancy_lease_expired" in message, message
    assert "unhealthy" not in message.lower(), message
    assert _DONE in received
