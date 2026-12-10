"""Dispatch-event measurement fields for the idle-admission impact tool.

LP-0MVGHXD59008UOUD (measuring the idle-aware local admission override from
LP-0MVGD9Z8Z0055Y5J) needs two facts attached to every local dispatch:

  * ``priority=`` — so the interactive tier's first-byte latency can be
    compared before/after (AC4);
  * ``estimated_tokens=`` — so an idle-admitted dispatch can be compared with
    non-idle dispatches **in the same context bucket** (AC2).

Both values are already computed inside ``proxy_to_local``; this change emits
them on the existing ``dispatch_first_byte_ms`` line. The line must stay
backwards compatible: every pre-existing field keeps its position and format
so existing log consumers (``scripts/dispatch_latency_verification.py``,
``proxy-usage-analysis``) parse unchanged lines.

These tests drive a real local stream through ``proxy_to_local`` with a mocked
upstream and assert the *observable* log line, not the source text.
"""

import asyncio
import json
import re
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class _MockStreamResponse:
    """Simulates an httpx streaming response that yields SSE bytes."""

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


class _MockStreamingClient:
    """Minimal ``httpx.AsyncClient`` stand-in that streams fixed SSE chunks."""

    def __init__(self, chunks: list[str], **kwargs):
        self._chunks = chunks

    def stream(self, method: str, url: str, **kwargs) -> _MockStreamContext:
        return _MockStreamContext(_MockStreamResponse(self._chunks))

    async def aclose(self):
        pass


@pytest.fixture(autouse=True)
def _server_state(monkeypatch):
    """Minimal local-dispatch server state (mirrors the token-rate tests)."""
    from proxy import server as srv_module

    config = {
        "server": {
            "llama_router_mode": False,
            "llama_server_port": 8080,
        }
    }
    monkeypatch.setattr(srv_module, "config", config)
    monkeypatch.setattr(srv_module, "llama_process", MagicMock())
    srv_module.llama_process.poll.return_value = None
    monkeypatch.setattr(srv_module, "backend_ready", True)
    monkeypatch.setattr(srv_module, "current_model", "test-model")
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
    mock_session.session_id = "measure-session"
    mock_session.message_count = 0
    mock_session.restore_confirmed = False
    mock_session.messages = []
    mock_session.invalidated = False
    mock_sm.get_or_create = AsyncMock(return_value=(mock_session, True))
    mock_sm.get = AsyncMock(return_value=mock_session)
    monkeypatch.setattr(srv_module, "session_manager", mock_sm)


def _sse_chunks() -> list[str]:
    payload = json.dumps({"choices": [{"index": 0, "delta": {"content": "hello"}}]})
    final = json.dumps(
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    )
    return [f"data: {payload}\n\n", f"data: {final}\n\n", "data: [DONE]\n\n"]


async def _drive_local_stream(headers: dict | None = None, *, iterate: bool = True):
    """Run one streaming local dispatch and return the captured log records.

    *iterate* is disabled for callers that expect the request to be refused
    before any stream is produced (e.g. the ``local_dispatch_denied`` path),
    where the response has no body iterator to drain.
    """
    from fastapi import Request as FastAPIRequest
    from proxy.router import proxy_to_local

    body = json.dumps(
        {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        }
    ).encode("utf-8")

    request = MagicMock(spec=FastAPIRequest)
    request.method = "POST"
    request.url = type("U", (), {"path": "/v1/chat/completions"})()
    request.headers = headers or {"content-type": "application/json"}
    request._body = body

    async def _body():
        return body

    request.body = _body
    request.state = MagicMock()

    client = _MockStreamingClient(_sse_chunks())
    with patch("proxy.router.httpx.AsyncClient", return_value=client):
        response = await proxy_to_local(request, "v1/chat/completions")
        if iterate:
            async for _ in response.body_iterator:
                pass
    return response


@pytest.mark.asyncio
async def test_dispatch_line_carries_priority_and_prompt_size(caplog):
    """The dispatch event carries the AC4 priority and AC2 prompt size."""
    import logging

    caplog.set_level(logging.INFO)
    response = await _drive_local_stream()
    assert response.status_code == 200

    lines = [
        record.getMessage()
        for record in caplog.records
        if "dispatch_first_byte_ms=" in record.getMessage()
    ]
    assert len(lines) == 1, lines
    line = lines[0]
    assert "priority=" in line
    assert "estimated_tokens=" in line
    # The pre-existing contract is untouched and still positioned first.
    assert line.startswith("dispatch_first_byte_ms=")
    assert " dispatch_to_first_byte_ms=" in line
    assert " cache_state=" in line
    assert " cached_ratio=" in line
    assert " queue_wait_ms=" in line
    assert " session=" in line
    assert " model=" in line


@pytest.mark.asyncio
async def test_dispatch_line_carries_the_cache_ratio_provenance(caplog):
    """An unseeded, unmeasured dispatch is stamped ``unknown``/``unavailable``.

    LP-0MXHNAWEG000Y9OE (parent AC1): the cache fields now say whether they are
    evidence. A dispatch whose routing ratio was never seeded carries no
    measurement, so its line must read ``cache_state=unknown`` — never
    ``cold`` — with ``cache_ratio_basis=unavailable``, while every pre-existing
    field keeps its name and position (byte-compatible for existing regexes).
    """
    import logging

    import proxy.provider as provider_mod

    from proxy import prefill_eta

    provider_mod._last_cached_ratio.clear()
    provider_mod._cached_ratio_source.clear()
    prefill_eta.reset()

    caplog.set_level(logging.INFO)
    await _drive_local_stream()
    line = next(
        record.getMessage()
        for record in caplog.records
        if "dispatch_first_byte_ms=" in record.getMessage()
    )
    assert re.search(
        r" cache_state=unknown cached_ratio=0\.000 queue_wait_ms=", line
    ), line
    assert re.search(
        r"window_cached_ratio=0\.0000 window_ratio_basis=predicted "
        r"cache_ratio_basis=unavailable",
        line,
    ), line
    # The priced ratio is untouched (parent AC4): only a marker was added.
    assert " cached_ratio=0.000 " in line


#: Per-turn correlation id contract (LP-0MVMBM467005BT4A): 8 lowercase hex.
_TURN_RE = re.compile(r"\bturn=([0-9a-f]{8})\b")


def _turn_of(line: str) -> str | None:
    m = _TURN_RE.search(line)
    return m.group(1) if m else None


@pytest.mark.asyncio
async def test_local_dispatch_lines_share_one_turn_id(caplog):
    """One local request stamps the same turn id on all of its lines (AC1/AC2).

    The local path is the cross-cutting one: ``[local] POST`` (request
    logging), ``Stream started``, ``dispatch_first_byte_ms`` (TTFT) and
    ``Stream finished`` are emitted from three different modules and must all
    carry the *same* id, otherwise the turn cannot be reconstructed.
    """
    import logging

    caplog.set_level(logging.INFO)
    response = await _drive_local_stream()
    assert response.status_code == 200

    messages = [record.getMessage() for record in caplog.records]
    expected_prefixes = (
        "[local] POST",
        "Stream started:",
        "dispatch_first_byte_ms=",
        "Stream finished:",
    )
    found: dict[str, str] = {}
    for prefix in expected_prefixes:
        line = next((m for m in messages if m.startswith(prefix)), None)
        assert line is not None, f"no {prefix!r} line in {messages}"
        turn = _turn_of(line)
        assert turn is not None, f"{prefix!r} line carries no turn id: {line!r}"
        found[prefix] = turn

    assert len(set(found.values())) == 1, found


@pytest.mark.asyncio
async def test_local_dispatch_denied_line_carries_turn(caplog, monkeypatch):
    """The refusal line carries the refused request's turn id (AC1)."""
    import logging

    from proxy import server as srv_module

    caplog.set_level(logging.INFO)
    # A generating dispatch already holds the single slot, so this explicit
    # session's dispatch is refused before any upstream call.
    monkeypatch.setattr(
        srv_module,
        "config",
        {"server": {"llama_router_mode": False, "llama_server_port": 8080,
                    "session_slot_pool_size": 1, "max_concurrent_queries": 1}},
    )
    monkeypatch.setattr(srv_module, "local_generating_queries", 1)

    response = await _drive_local_stream(
        headers={"content-type": "application/json", "x-session-id": "turn-denied-session"},
        iterate=False,
    )

    assert response.status_code >= 400, response.status_code
    line = next(
        (
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith("local_dispatch_denied")
        ),
        None,
    )
    assert line is not None, [r.getMessage() for r in caplog.records]
    assert _turn_of(line) is not None, line
    assert "session=" in line, line


@pytest.mark.asyncio
async def test_dispatch_line_reports_the_requested_priority_tier(caplog, monkeypatch):
    """A high-priority request is logged at the high tier, not the default.

    The effective tier is capped to ``low`` while the configured cheap window
    (``proxy/config.yaml``, 01:00-10:00 local) is active, so an unpinned clock
    made this assertion depend on the wall-clock time the suite happened to run
    at: green by day, red between 01:00 and 10:00 (LP-0MVK7WR8X006TUX9). Pin the
    clock outside the window so the requested tier is what is observed.
    """
    import logging

    from proxy import priority as priority_mod

    class _MiddayDatetime(priority_mod.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, 12, 0)

    monkeypatch.setattr(priority_mod, "datetime", _MiddayDatetime)

    caplog.set_level(logging.INFO)
    await _drive_local_stream(
        headers={"content-type": "application/json", "X-Priority": "high"}
    )
    line = next(
        record.getMessage()
        for record in caplog.records
        if "dispatch_first_byte_ms=" in record.getMessage()
    )
    assert "priority=high" in line


@pytest.mark.asyncio
async def test_dispatch_line_prompt_size_is_a_non_negative_integer(caplog):
    """``estimated_tokens=`` is always an integer (the estimator may fail open)."""
    import logging

    caplog.set_level(logging.INFO)
    await _drive_local_stream()
    line = next(
        record.getMessage()
        for record in caplog.records
        if "dispatch_first_byte_ms=" in record.getMessage()
    )
    tokens = line.split("estimated_tokens=")[1].split()[0]
    assert tokens.isdigit()
    assert int(tokens) >= 0


@pytest.mark.asyncio
async def test_dispatch_record_carries_slot_and_llama_task_id(caplog, monkeypatch, tmp_path):
    """A dispatched local request persists its slot and llama task id (AC10a/b).

    LP-0MW959RRO008AAH9: the association is read from the **cached** ``/slots``
    snapshot (the deployed build publishes ``id_task``), so the dispatch record
    for a real dispatched request names the slot it was assigned and the
    backend task running on it — the identity an eviction event later reports
    instead of the old ``slot_id=unknown llama_task_id=unknown``.
    """
    import logging

    from proxy import observability as obs
    from proxy import server as srv_module
    from proxy import session as session_registry

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(
        srv_module,
        "config",
        {
            "server": {
                "llama_router_mode": False,
                "llama_server_port": 8080,
                "session_slot_pool_size": 2,
                "session_slot_save_path": str(tmp_path),
            }
        },
    )
    # The deployed build's shape: the slot is processing and publishes id_task.
    previous = list(obs._last_slot_details_cache)
    obs._last_slot_details_cache[:] = [
        {
            "slot_id": 0,
            "is_processing": True,
            "n_decoded": None,
            "context_tokens": None,
            "id_task": 42_424,
        }
    ]
    try:
        response = await _drive_local_stream(iterate=False)
        # The dispatch key is the resolved session id (``measure-session``).
        record = srv_module.local_dispatch_records.get("measure-session")
    finally:
        obs._last_slot_details_cache[:] = previous
        # The slot registry is process-global: never leak ownership into the
        # next test in the session.
        for key, owner in list(session_registry._slot_owners.items()):
            if owner == "measure-session":
                session_registry._slot_owners.pop(key, None)
        session_registry._slot_last_tenant.clear()

    assert response.status_code == 200, response.status_code
    assert record is not None, srv_module.local_dispatch_records
    assert record["slot_id"] == 0
    assert record["llama_task_id"] == 42_424
