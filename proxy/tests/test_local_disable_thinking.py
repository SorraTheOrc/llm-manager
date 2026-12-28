"""Per-model ``disable_thinking`` for local (llama-server) dispatches.

LP-0MY76K79Q004LRDW: the shared ship-skill release-focus generator sends a
small ``max_tokens`` (200) request to the local ``author`` model. Qwen4 spends
that entire budget on ``reasoning_content`` and returns a ``length``-truncated
completion with empty ``content``, so the generator yields ``null``. The
summariser already suppresses this with the llama-server
``chat_template_kwargs.enable_thinking`` request flag
(``summarizer_disable_thinking``, LP-0MU58PBRD004OV1I); these tests cover the
mirrored, *per-model* opt-in that injects the same flag for a local route.

The integration tests drive the real ``proxy_to_local`` with a mocked upstream
and assert the outbound body, so they fail before the fix (no injection) and
pass after it.
"""

import asyncio
import json
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Minimal config with the author model opted in to disable_thinking.
# ---------------------------------------------------------------------------


def _config(*, disable_thinking: bool | None) -> dict:
    author = {
        "providers": [
            {"name": "local-qwen", "type": "local", "llama_model": "Qwen"},
        ],
        "aliases": ["author"],
        "force_full_prompt": True,
    }
    if disable_thinking is not None:
        author["disable_thinking"] = disable_thinking
    return {
        "models": {
            "author": author,
            "code": {
                "providers": [
                    {"name": "local-qwen", "type": "local", "llama_model": "Qwen"},
                ],
                "aliases": ["code"],
            },
        },
        "server": {
            "llama_router_mode": False,
            "llama_server_port": 8080,
        },
    }


class _MockStreamResponse:
    def __init__(self, chunks: list[str]):
        self.chunks = chunks
        self.status_code = 200
        self.headers = {"content-type": "text/event-stream"}

    async def aiter_bytes(self) -> AsyncGenerator[bytes, None]:
        for chunk in self.chunks:
            yield chunk.encode("utf-8")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None


class _MockStreamContext:
    def __init__(self, response: _MockStreamResponse):
        self._response = response

    async def __aenter__(self) -> _MockStreamResponse:
        return self._response

    async def __aexit__(self, *exc):
        return None


class _CapturingStreamClient:
    """Mock httpx.AsyncClient that records every outbound ``content`` body."""

    def __init__(self, chunks: list[str]):
        self._chunks = chunks
        self.sent_bodies: list[dict] = []

    def stream(self, method, url, **kwargs):
        raw = kwargs.get("content")
        try:
            self.sent_bodies.append(json.loads(raw.decode("utf-8") if raw else "{}"))
        except Exception:
            self.sent_bodies.append({"_raw": raw})
        return _MockStreamContext(_MockStreamResponse(self._chunks))

    async def aclose(self):
        pass


def _sse_chunks() -> list[str]:
    payload = json.dumps({"choices": [{"index": 0, "delta": {"content": "hello"}}]})
    final = json.dumps(
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    )
    return [f"data: {payload}\n\n", f"data: {final}\n\n", "data: [DONE]\n\n"]


@pytest.fixture
def _server_state(monkeypatch):
    """Minimal local-dispatch server state (mirrors test_dispatch_log_*)."""
    from proxy import server as srv_module

    monkeypatch.setattr(srv_module, "config", _config(disable_thinking=True))
    monkeypatch.setattr(srv_module, "llama_process", MagicMock())
    srv_module.llama_process.poll.return_value = None
    monkeypatch.setattr(srv_module, "backend_ready", True)
    monkeypatch.setattr(srv_module, "current_model", "Qwen")
    monkeypatch.setattr(srv_module, "active_queries", 0)
    monkeypatch.setattr(srv_module, "local_active_queries", 0)
    monkeypatch.setattr(srv_module, "local_generating_queries", 0)
    monkeypatch.setattr(srv_module, "local_prefill_in_flight", {})
    monkeypatch.setattr(srv_module, "local_dispatch_records", {})
    monkeypatch.setattr(srv_module, "active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv_module, "local_active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv_module, "local_generating_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv_module, "local_prefill_in_flight_lock", asyncio.Lock())
    monkeypatch.setattr(srv_module, "local_dispatch_records_lock", asyncio.Lock())
    monkeypatch.setattr(srv_module, "local_generating_sessions", set())

    mock_sm = MagicMock()
    from proxy.session_manager import Session

    mock_session = MagicMock(spec=Session)
    mock_session.session_id = "disable-thinking-session"
    mock_session.message_count = 0
    mock_session.restore_confirmed = False
    mock_session.messages = []
    mock_session.invalidated = False
    mock_sm.get_or_create = AsyncMock(return_value=(mock_session, True))
    mock_sm.get = AsyncMock(return_value=mock_session)
    monkeypatch.setattr(srv_module, "session_manager", mock_sm)
    yield srv_module


async def _drive_local(model: str) -> dict:
    """Drive one real ``proxy_to_local`` dispatch; return the sent body."""
    from fastapi import Request as FastAPIRequest
    from proxy.router import proxy_to_local

    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Write a release focus"}],
            "max_tokens": 200,
            "stream": True,
        }
    ).encode("utf-8")

    request = MagicMock(spec=FastAPIRequest)
    request.method = "POST"
    request.url = type("U", (), {"path": "/v1/chat/completions"})()
    request.headers = {"content-type": "application/json"}
    request._body = body

    async def _body():
        return body

    request.body = _body
    request.state = MagicMock()

    client = _CapturingStreamClient(_sse_chunks())
    with patch("proxy.router.httpx.AsyncClient", return_value=client):
        response = await proxy_to_local(request, "v1/chat/completions")
        async for _ in response.body_iterator:
            pass
    assert client.sent_bodies, "no upstream body was captured"
    return client.sent_bodies[-1]


# ---------------------------------------------------------------------------
# Unit tests for the pure injection helper
# ---------------------------------------------------------------------------


def test_helper_injects_enable_thinking_false():
    from proxy.router import apply_local_disable_thinking

    body = {"model": "author", "messages": []}
    changed = apply_local_disable_thinking(body, {"disable_thinking": True})
    assert changed is True
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_helper_noop_when_flag_absent():
    from proxy.router import apply_local_disable_thinking

    body = {"model": "author", "messages": []}
    assert apply_local_disable_thinking(body, {}) is False
    assert "chat_template_kwargs" not in body


def test_helper_noop_when_flag_false():
    from proxy.router import apply_local_disable_thinking

    body = {"model": "author", "messages": []}
    assert apply_local_disable_thinking(body, {"disable_thinking": False}) is False
    assert "chat_template_kwargs" not in body


def test_helper_noop_when_config_is_none():
    from proxy.router import apply_local_disable_thinking

    body = {"model": "author", "messages": []}
    assert apply_local_disable_thinking(body, None) is False
    assert "chat_template_kwargs" not in body


def test_helper_noop_when_body_not_dict():
    from proxy.router import apply_local_disable_thinking

    assert apply_local_disable_thinking(None, {"disable_thinking": True}) is False
    assert apply_local_disable_thinking([], {"disable_thinking": True}) is False


def test_helper_respects_client_enable_thinking_true():
    from proxy.router import apply_local_disable_thinking

    body = {"chat_template_kwargs": {"enable_thinking": True}}
    assert apply_local_disable_thinking(body, {"disable_thinking": True}) is False
    assert body["chat_template_kwargs"] == {"enable_thinking": True}


def test_helper_noop_when_client_already_disabled():
    from proxy.router import apply_local_disable_thinking

    body = {"chat_template_kwargs": {"enable_thinking": False}}
    assert apply_local_disable_thinking(body, {"disable_thinking": True}) is False
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_helper_merges_other_chat_template_kwargs():
    from proxy.router import apply_local_disable_thinking

    body = {"chat_template_kwargs": {"some_other_flag": True}}
    assert apply_local_disable_thinking(body, {"disable_thinking": True}) is True
    assert body["chat_template_kwargs"] == {
        "some_other_flag": True,
        "enable_thinking": False,
    }


def test_helper_replaces_malformed_chat_template_kwargs():
    from proxy.router import apply_local_disable_thinking

    body = {"chat_template_kwargs": "not-a-dict"}
    assert apply_local_disable_thinking(body, {"disable_thinking": True}) is True
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


# ---------------------------------------------------------------------------
# Integration tests through the real proxy_to_local
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proxy_to_local_injects_disable_thinking_for_author(_server_state):
    sent = await _drive_local("author")
    assert sent.get("chat_template_kwargs") == {"enable_thinking": False}, (
        f"author local dispatch did not disable thinking: {sent!r}"
    )


@pytest.mark.asyncio
async def test_proxy_to_local_omits_flag_when_not_configured(_server_state):
    sent = await _drive_local("code")
    assert "chat_template_kwargs" not in sent, (
        f"model without disable_thinking got the flag: {sent!r}"
    )


@pytest.mark.asyncio
async def test_proxy_to_local_omits_flag_when_config_disables_off(
    _server_state, monkeypatch
):
    monkeypatch.setattr(_server_state, "config", _config(disable_thinking=False))
    sent = await _drive_local("author")
    assert "chat_template_kwargs" not in sent


@pytest.mark.asyncio
async def test_proxy_to_local_keeps_client_enable_thinking_true(
    _server_state, monkeypatch
):
    from fastapi import Request as FastAPIRequest
    from proxy.router import proxy_to_local

    body = json.dumps(
        {
            "model": "author",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 200,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": True},
        }
    ).encode("utf-8")

    request = MagicMock(spec=FastAPIRequest)
    request.method = "POST"
    request.url = type("U", (), {"path": "/v1/chat/completions"})()
    request.headers = {"content-type": "application/json"}
    request._body = body

    async def _body():
        return body

    request.body = _body
    request.state = MagicMock()

    client = _CapturingStreamClient(_sse_chunks())
    with patch("proxy.router.httpx.AsyncClient", return_value=client):
        response = await proxy_to_local(request, "v1/chat/completions")
        async for _ in response.body_iterator:
            pass
    assert client.sent_bodies[-1]["chat_template_kwargs"] == {"enable_thinking": True}


# ---------------------------------------------------------------------------
# Shipped config guard
# ---------------------------------------------------------------------------


def test_shipped_author_config_disables_thinking():
    from tests.config_test_utils import get_merged_config

    cfg = get_merged_config("fast")
    author = cfg["models"]["author"]
    assert author.get("disable_thinking") is True, (
        "shipped author model must set disable_thinking: true so the local "
        "release-focus route returns content within its token budget"
    )
