"""Node native fetch (undici) framing regression for the local non-streaming path.

LP-0MY6UEPEH00095S7: llama-server answers a non-streaming
``/v1/chat/completions`` request with ``Transfer-Encoding: chunked`` and no
``Content-Length``. The proxy's non-streaming local path returned the buffered
body through a Starlette ``Response`` while still forwarding the upstream
``Transfer-Encoding`` header, so Starlette added its own ``Content-Length``.
The response then carried BOTH framing headers — invalid HTTP/1.1 that Node's
native ``fetch`` (undici) rejects:

    Response does not match the HTTP/1.1 protocol
    (Content-Length can't be present with Transfer-Encoding)

curl/httpx tolerate the malformed response, which is why the defect was
invisible to most probes.

These tests drive the real ``proxy_to_local`` handler through a small
HTTP/1.1 server that forwards ASGI response headers verbatim — mirroring
production uvicorn's httptools backend (the test environment's uvicorn
falls back to h11, which silently drops ``Content-Length`` when
``Transfer-Encoding`` is present and would mask the defect) — with a mocked
llama-server upstream, and perform the client call with Node's built-in
``fetch``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI, Request

_CHAT_BODY = {
    "model": "author",
    "messages": [{"role": "user", "content": "say ok"}],
    "max_tokens": 5,
}

_JSON_BODY = json.dumps(
    {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"},
            }
        ],
    }
).encode("utf-8")

# Minimal Node script using the built-in (undici-backed) fetch. It prints a
# JSON summary so the Python side can assert on status/headers/body.
_NODE_FETCH_SCRIPT = r"""
const url = process.env.PROXY_TEST_URL;
const res = await fetch(url, {
  method: 'POST',
  headers: { 'content-type': 'application/json' },
  body: JSON.stringify({
    model: 'author',
    messages: [{ role: 'user', content: 'say ok' }],
    max_tokens: 5,
  }),
});
const text = await res.text();
let data = null;
try { data = JSON.parse(text); } catch (e) { data = null; }
console.log(JSON.stringify({
  status: res.status,
  headers: Object.fromEntries(res.headers.entries()),
  hasChoices: !!(data && Array.isArray(data.choices) && data.choices.length > 0),
}));
"""


def _llama_non_streaming_upstream():
    """A mock httpx response shaped like llama-server's non-streaming reply.

    This is the measured header set from the live server: ``Transfer-Encoding:
    chunked`` with no Content-Length.
    """
    return type(
        "MockLlamaResponse",
        (),
        {
            "status_code": 200,
            "content": _JSON_BODY,
            "headers": httpx.Headers({
                "Server": "llama.cpp",
                "Connection": "close",
                "X-Accel-Buffering": "no",
                "Content-Type": "application/json; charset=utf-8",
                "Keep-Alive": "timeout=5, max=100",
                "Transfer-Encoding": "chunked",
            }),
        },
    )()


def _mock_streaming_upstream():
    """Streaming llama-server response (SSE, TE chunked, no CL)."""

    async def _aiter():
        yield (
            b'data: {"choices":[{"delta":{"content":"ok"},"index":0}]}\n\n'
        )
        yield (
            b'data: {"choices":[{"delta":{},'
            b'"finish_reason":"stop","index":0}]}\n\n'
        )
        yield b"data: [DONE]\n\n"

    mock_resp = type(
        "MockStreamResponse",
        (),
        {
            "status_code": 200,
            "headers": httpx.Headers({
                "Content-Type": "text/event-stream",
                "Transfer-Encoding": "chunked",
            }),
            "aiter_bytes": staticmethod(_aiter),
            "aread": AsyncMock(return_value=b""),
        },
    )()

    class _MockCM:
        async def __aenter__(self):
            return mock_resp

        async def __aexit__(self, *args):
            pass

    return _MockCM(), mock_resp


@pytest.fixture
def _local_router_state(monkeypatch):
    """Minimal server state for the non-streaming/streaming local path."""
    import proxy.server as server

    monkeypatch.setattr(
        server,
        "config",
        {
            "server": {
                "llama_router_mode": False,
                "llama_server_port": 8080,
                "max_concurrent_queries": 4,
                "session_slot_pool_size": 1,
                "llama_request_timeout": 30,
                "session_single_flight_mode": "bypass",
                "disconnect_cleanup_timeout": 1,
            }
        },
    )
    monkeypatch.setattr(server, "active_queries", 0)
    monkeypatch.setattr(server, "local_active_queries", 0)
    monkeypatch.setattr(server, "backend_ready", True)
    monkeypatch.setattr(
        server, "llama_process", MagicMock(poll=lambda: None, pid=1)
    )
    monkeypatch.setattr(server, "current_model", "Qwen")
    monkeypatch.setattr(server, "session_manager", MagicMock())
    monkeypatch.setattr(server, "logger", MagicMock())

    monkeypatch.setattr("proxy.router._is_self_healing_active", lambda: False)
    monkeypatch.setattr(
        "proxy.router._restore_slot_snapshot", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(
        "proxy.router._save_slot_snapshot", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(
        "proxy.router._build_slot_context",
        MagicMock(return_value=(None, None, 3.0)),
    )
    monkeypatch.setattr(
        "proxy.router._handle_session",
        AsyncMock(
            return_value={
                "session_id": "test-session-id",
                "session_created": True,
                "is_delta_request": False,
                "session_fallback_reason": None,
                "delta_messages": [],
                "original_message_count": 1,
                "body_override": None,
                "body_json": None,
                "session_explicit": False,
            }
        ),
    )
    monkeypatch.setattr(
        "proxy.session._resolve_log_path",
        MagicMock(
            return_value=MagicMock(
                exists=lambda: False,
                stat=lambda: MagicMock(st_size=0),
            )
        ),
    )
    monkeypatch.setattr(
        "proxy.router._check_slot_availability", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        "proxy.router._schedule_recv_token_increment", AsyncMock()
    )
    monkeypatch.setattr("proxy.router._schedule_traffic_recording", MagicMock())
    monkeypatch.setattr("proxy.router.log_non_stream_usage", MagicMock())
    monkeypatch.setattr(
        "proxy.router._update_session_and_slot", AsyncMock()
    )
    monkeypatch.setattr("proxy.router._cleanup_after_request", AsyncMock())


@pytest.fixture
def _node_fetch_app():
    """A minimal FastAPI app routing to the real ``proxy_to_local`` handler."""
    from proxy.router import proxy_to_local

    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def _chat(request: Request):
        return await proxy_to_local(request, "v1/chat/completions")

    return app


@contextlib.asynccontextmanager
async def _serve(app):
    """Serve *app* over HTTP/1.1, forwarding response headers verbatim.

    Production uvicorn (``httptools``) writes the application's response
    headers as-is, appending ``transfer-encoding: chunked`` only when the app
    supplied neither framing header. h11 (used here only because httptools is
    absent) silently drops ``Content-Length`` whenever ``Transfer-Encoding``
    is present, hiding the very defect under test. This mini server keeps the
    production wire shape.
    """
    port_holder: list[int] = []

    async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            method, target, _ = lines[0].split(" ", 2)
            path = target.split("?", 1)[0]
            headers: list[tuple[bytes, bytes]] = []
            body_len = 0
            for line in lines[1:]:
                if not line:
                    continue
                name, _, value = line.partition(":")
                key = name.strip().lower().encode("latin-1")
                val = value.strip().encode("latin-1")
                headers.append((key, val))
                if key == b"content-length":
                    body_len = int(val)
            body = await reader.readexactly(body_len) if body_len else b""

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method.upper(),
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("latin-1"),
                "query_string": b"",
                "headers": headers,
                "client": writer.get_extra_info("peername") or ("127.0.0.1", 0),
                "server": ("127.0.0.1", port_holder[0]),
                "state": {},
            }

            body_sent = False

            async def receive():
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {
                        "type": "http.request",
                        "body": body,
                        "more_body": False,
                    }
                return {"type": "http.disconnect"}

            chunked = False
            started = False

            async def send(message):
                nonlocal chunked, started
                if message["type"] == "http.response.start":
                    started = True
                    status = message["status"]
                    response_headers = [
                        (bytes(n).lower(), bytes(v))
                        for n, v in message.get("headers", [])
                    ]
                    has_cl = any(n == b"content-length" for n, _ in response_headers)
                    has_te = any(n == b"transfer-encoding" for n, _ in response_headers)
                    if (
                        not has_cl
                        and not has_te
                        and method.upper() != "HEAD"
                        and status not in (204, 304)
                    ):
                        response_headers.append((b"transfer-encoding", b"chunked"))
                        chunked = True
                    elif has_te:
                        chunked = True
                    out = [f"HTTP/1.1 {status} X\r\n".encode("latin-1")]
                    for name, value in response_headers:
                        out.append(name + b": " + value + b"\r\n")
                    out.append(b"connection: close\r\n\r\n")
                    writer.write(b"".join(out))
                    await writer.drain()
                elif message["type"] == "http.response.body":
                    data = message.get("body", b"") or b""
                    more = bool(message.get("more_body", False))
                    if chunked:
                        if data:
                            writer.write(
                                f"{len(data):x}\r\n".encode("ascii")
                                + data
                                + b"\r\n"
                            )
                        if not more:
                            writer.write(b"0\r\n\r\n")
                    else:
                        if data:
                            writer.write(data)
                    await writer.drain()
                    if not more:
                        await writer.drain()
                        writer.close()
                elif message["type"] == "http.response.trailers":
                    pass

            try:
                await app(scope, receive, send)
            except Exception:
                if not started:
                    writer.write(
                        b"HTTP/1.1 500 Internal Server Error\r\n"
                        b"content-length: 0\r\nconnection: close\r\n\r\n"
                    )
                    await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    server = await asyncio.start_server(_handle, "127.0.0.1", 0)
    port_holder.append(server.sockets[0].getsockname()[1])
    try:
        yield port_holder[0]
    finally:
        server.close()
        await server.wait_closed()


async def _raw_response_headers(port: int, body: dict) -> dict[str, list[str]]:
    """Read the raw HTTP response headers off the socket (no client parsing)."""
    body_bytes = json.dumps(body).encode("utf-8")
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(
            (
                "POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body_bytes)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            + body_bytes
        )
        await writer.drain()
        head = await asyncio.wait_for(
            reader.readuntil(b"\r\n\r\n"), timeout=10
        )
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()

    headers: dict[str, list[str]] = {}
    for line in head.decode("latin-1").split("\r\n")[1:]:
        if not line:
            continue
        name, _, value = line.partition(":")
        headers.setdefault(name.strip().lower(), []).append(value.strip())
    return headers


def _start_non_streaming_upstream(monkeypatch):
    upstream = _llama_non_streaming_upstream()
    monkeypatch.setattr(
        "proxy.router._call_with_backend_retries",
        AsyncMock(return_value=upstream),
    )
    monkeypatch.setattr(
        "proxy.router._call_with_empty_retry",
        AsyncMock(return_value=upstream),
    )


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
async def test_node_native_fetch_parses_non_streaming_local_response(
    monkeypatch, _local_router_state, _node_fetch_app
):
    """AC1/AC3: Node native fetch completes and parses the buffered JSON body."""
    _start_non_streaming_upstream(monkeypatch)

    async with _serve(_node_fetch_app) as port:
        proc = await asyncio.create_subprocess_exec(
            "node",
            "--input-type=module",
            "-e",
            _NODE_FETCH_SCRIPT,
            env={
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": "/tmp",
                "PROXY_TEST_URL": f"http://127.0.0.1:{port}/v1/chat/completions",
            },
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(proc.communicate(), timeout=30)

    assert proc.returncode == 0, (
        "Node native fetch (undici) rejected the proxy response framing: "
        f"rc={proc.returncode} stderr={err.decode(errors='replace')}"
    )
    result = json.loads(out.decode())
    assert result["status"] == 200
    assert result["hasChoices"] is True


@pytest.mark.asyncio
async def test_non_streaming_local_response_has_no_conflicting_framing_headers(
    monkeypatch, _local_router_state, _node_fetch_app
):
    """AC2: raw headers never include both transfer-encoding and content-length."""
    _start_non_streaming_upstream(monkeypatch)

    async with _serve(_node_fetch_app) as port:
        headers = await _raw_response_headers(port, _CHAT_BODY)

    has_te = "transfer-encoding" in headers
    has_cl = "content-length" in headers
    assert not (has_te and has_cl), (
        "conflicting framing headers on the non-streaming local path: "
        f"transfer-encoding={headers.get('transfer-encoding')} "
        f"content-length={headers.get('content-length')}"
    )
    assert has_cl, f"expected a buffered Content-Length, got {headers}"


@pytest.mark.asyncio
async def test_streaming_local_response_has_no_conflicting_framing_headers(
    monkeypatch, _local_router_state, _node_fetch_app
):
    """AC2: the streaming local path also emits at most one framing header."""
    cm, upstream_resp = _mock_streaming_upstream()
    monkeypatch.setattr(
        "proxy.router._call_with_backend_retries",
        AsyncMock(return_value=(cm, upstream_resp)),
    )
    monkeypatch.setattr("proxy.router._call_with_empty_retry", AsyncMock())

    async with _serve(_node_fetch_app) as port:
        headers = await _raw_response_headers(
            port, {**_CHAT_BODY, "stream": True}
        )

    has_te = "transfer-encoding" in headers
    has_cl = "content-length" in headers
    assert not (has_te and has_cl), (
        "conflicting framing headers on the streaming local path: "
        f"transfer-encoding={headers.get('transfer-encoding')} "
        f"content-length={headers.get('content-length')}"
    )
    assert has_te, f"expected chunked streaming, got {headers}"
