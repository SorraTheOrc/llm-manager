"""Watchdog-released dispatch is terminal for the owning request.

LP-0MXQ2WV9U0064JR1 (covers parent AC1, 4, 5).

The defect
----------
``_cleanup_stale_local_dispatch`` releases an active dispatch for
``prefill_eta_exceeded`` (the prefill-ETA runaway watchdog) without marking
the owning request terminal and without arming the post-deadline thrash
cooldown. The resulting local 503 enters the provider's local retry loops
(``local_slot_retry_attempts`` / ``backend_retry_attempts``), which re-POST the
same turn and start a fresh long prefill. Measured: 30 of 84
``prefill_eta_exceeded`` releases in the current log were followed by a
same-session local POST within 10 s.

What these tests pin
--------------------
* **AC1** — after the watchdog release, the same request (matched by the
  per-turn id / dispatch token the record carries) cannot acquire a local
  lease: the gate refuses it with the terminal ``watchdog_terminal`` reason.
* **AC2** — the provider's local retry loop does not re-POST the same turn
  after the terminal 503/abort; the chain falls through to the next provider.
* **AC3** — a *new* request from the same session (a new turn id, no dispatch
  token) is not permanently locked out: it is governed only by the existing
  (prompt-fingerprint-scoped) prefill thrash cooldown.
* **AC4** — the regression reproduces watchdog release → provider retry and
  asserts no second local dispatch within 10 s (no local lease / no local
  POST).
* **AC5** — the mechanism that yields zero same-session local POSTs within
  10 s of a ``prefill_eta_exceeded`` release: the terminal marker plus the
  armed cooldown are recorded with an attributable log line.

Harness: a minimal server stub, an injected monotonic clock (so the watchdog
maths is deterministic with no real sleeps), and the real
``_cleanup_stale_local_dispatch`` / ``_local_dispatch_gate`` /
``_try_acquire_local_dispatch`` / ``proxy_to_local`` / ``proxy_with_fallback``.
No network, no GPU.
"""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import proxy.provider as provider
import proxy.router as router
import proxy.router_helpers as helpers
import proxy.server as server
import pytest
from fastapi.responses import JSONResponse, StreamingResponse

from proxy import admission_reserve, local_route_starvation

MODEL = "Qwen3"
SESSION = "sess-watchdog-terminal"
TURN = "abcd1234"
TOKEN = 4242
PROMPT = "the doomed prefill prompt"
REMOTE = "remote-fallback"


# ---------------------------------------------------------------------------
# Injected clock + isolation
# ---------------------------------------------------------------------------


class _InjectedClock:
    def __init__(self) -> None:
        self._now = 0.0

    @property
    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class _TimeShim:
    """Replace ``router_helpers.time`` so only ``monotonic`` is injected."""

    def __init__(self, clock: _InjectedClock) -> None:
        self._clock = clock

    def monotonic(self) -> float:
        return self._clock.now

    def __getattr__(self, name: str):
        return getattr(time, name)


@pytest.fixture
def clock() -> _InjectedClock:
    return _InjectedClock()


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch, clock):
    monkeypatch.setattr(helpers, "time", _TimeShim(clock))
    helpers._reset_prefill_thrash_cooldowns()
    helpers._reset_watchdog_terminal_marks()
    local_route_starvation.reset_local_route_starvation_tracker()
    provider._provider_unavailable_until.clear()
    provider._provider_failure_count.clear()
    provider._usage_reset_at.clear()
    provider._usage_reset_window.clear()
    provider._sibling_failure_count.clear()
    provider._sibling_failure_streak_start.clear()
    yield
    helpers._reset_prefill_thrash_cooldowns()
    helpers._reset_watchdog_terminal_marks()
    local_route_starvation.reset_local_route_starvation_tracker()
    provider._provider_unavailable_until.clear()
    provider._provider_failure_count.clear()


# ---------------------------------------------------------------------------
# Fixtures / stubs
# ---------------------------------------------------------------------------


def _server_config(**overrides) -> dict:
    cfg = {
        "server": {
            "local_dispatch_lease_timeout_seconds": 60,
            "local_dispatch_no_progress_timeout_seconds": 180,
            "local_dispatch_max_prefill_seconds": 900,
            "local_prefill_eta_factor": 2.0,
            "local_dispatch_queue_wait_budget_seconds": 0,
            "local_prefill_thrash_cooldown_seconds": 120,
            "session_slot_pool_size": 4,
            "max_concurrent_queries": 16,
            "local_max_concurrent_prefills": 0,
            "local_slot_exhaustion_retry_attempts": 2,
            "local_slot_exhaustion_retry_delay_seconds": 0,
            "local_cold_start_grace_seconds": 0,
            "provider_cooldown_seconds": 60,
            "llama_server_port": 8080,
        }
    }
    cfg["server"].update(overrides)
    return cfg


def _prompt_body(prompt: str = PROMPT) -> dict:
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }


def _prompt_fp(prompt: str = PROMPT) -> str:
    return helpers._prefill_thrash_fingerprint(
        {"messages": [{"role": "user", "content": prompt}]}
    )


def _server_stub(clock, config=None) -> SimpleNamespace:
    return SimpleNamespace(
        config=config or _server_config(),
        local_active_queries=1,
        local_active_queries_lock=asyncio.Lock(),
        local_generating_queries=0,
        local_generating_queries_lock=asyncio.Lock(),
        local_generating_sessions=set(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
        local_prefill_in_flight={SESSION: True},
        local_prefill_in_flight_lock=asyncio.Lock(),
        logger=MagicMock(),
    )


def _active_eta_record(now: float) -> dict:
    """An accepted dispatch the prefill-ETA watchdog releases.

    ``last_progress_ts`` is recent enough to prove the backend task started
    (so the queue-wait gate does not apply), while ``started_at`` is far past
    ``eta_prefill_s * local_prefill_eta_factor`` (2 s) — the exact shape the
    sweep releases as ``prefill_eta_exceeded``.
    """
    return {
        "backend": "local",
        "active": True,
        "started_at": now - 300.0,
        "expires_at": now + 600.0,
        "last_progress": 0,
        "last_progress_ts": now - 1.0,
        "eta_prefill_s": 10.0,
        "first_byte_seen": False,
        "turn": TURN,
        "dispatch_token": TOKEN,
        "dispatch_credits": [TOKEN],
        "streaming_dispatch_tokens": [TOKEN],
        "prefill_thrash_fp": _prompt_fp(),
        "estimated_tokens": 40_000,
        "session": SESSION,
    }


def _request(*, turn: str | None = TURN, token: int | None = TOKEN) -> SimpleNamespace:
    request = SimpleNamespace(
        headers={"x-session-id": SESSION},
        method="POST",
        url=SimpleNamespace(path="/v1/chat/completions"),
        state=SimpleNamespace(turn_id=turn),
    )
    if token is not None:
        request._local_dispatch_token = token
    return request


async def _release_by_watchdog(srv) -> int:
    return await helpers._cleanup_stale_local_dispatch(srv)


# ---------------------------------------------------------------------------
# AC1 / AC3 / AC5 — sweep marks the owning request terminal + arms cooldown
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_watchdog_eta_release_marks_request_terminal_and_arms_cooldown(clock):
    """AC1/AC5: the sweep records a token/turn terminal marker and the cooldown.

    ``_cleanup_stale_local_dispatch`` has no ``Request`` in scope, so the
    marker is keyed by the dispatch identity the record and the request share;
    the post-deadline thrash cooldown is armed exactly as the deadline and
    measured-abort detours arm it.
    """
    srv = _server_stub(clock)
    srv.local_dispatch_records[SESSION] = _active_eta_record(clock.now)

    removed = await _release_by_watchdog(srv)

    assert removed == 1
    assert SESSION not in srv.local_dispatch_records

    # The same request: the gate refuses it with the terminal reason.
    request = _request()
    refused, reason, remaining = helpers._local_dispatch_gate(
        srv,
        SESSION,
        request=request,
        config=srv.config,
        fingerprint=_prompt_fp(),
    )
    assert refused is True
    assert reason == helpers.LOCAL_GATE_REASON_WATCHDOG_TERMINAL
    assert remaining == 0.0

    # AC5: the post-deadline thrash cooldown is armed for the failed prompt.
    assert (
        helpers._prefill_thrash_cooldown_remaining(
            SESSION, srv.config, fingerprint=_prompt_fp(), now=clock.now
        )
        == 120.0
    )
    assert _prompt_fp() == _active_eta_record(clock.now)["prefill_thrash_fp"]


@pytest.mark.asyncio
async def test_same_request_cannot_acquire_a_local_lease_after_release(clock):
    """AC1: the lease choke point refuses the watchdog-released request."""
    srv = _server_stub(clock)
    srv.local_dispatch_records[SESSION] = _active_eta_record(clock.now)
    await _release_by_watchdog(srv)

    request = _request()
    acquired, owner, active_count, retry_after = (
        await helpers._try_acquire_local_dispatch(
            srv,
            max_local=4,
            session_key=SESSION,
            backend=None,
            body_json=_prompt_body(),
            request=request,
        )
    )

    assert acquired is False, "the terminal request must not re-arm a lease"
    assert SESSION not in srv.local_dispatch_records
    assert retry_after >= 1.0


@pytest.mark.asyncio
async def test_new_request_from_same_session_is_governed_by_cooldown_only(clock):
    """AC3: a new request (new turn, no token) is not permanently locked out.

    It meets the existing prompt-scoped prefill thrash cooldown, then is
    admitted again once the window expires; a different prompt is admitted
    immediately.
    """
    srv = _server_stub(clock)
    srv.local_dispatch_records[SESSION] = _active_eta_record(clock.now)
    await _release_by_watchdog(srv)

    new_request = _request(turn="9999beef", token=None)

    refused, reason, remaining = helpers._local_dispatch_gate(
        srv,
        SESSION,
        request=new_request,
        config=srv.config,
        fingerprint=_prompt_fp(),
    )
    assert refused is True
    assert reason == helpers.LOCAL_GATE_REASON_PREFILL_THRASH_COOLDOWN
    assert remaining > 0

    # Another prompt from the same session is admitted despite the cooldown.
    other_fp = _prompt_fp("an unrelated smaller prompt")
    assert helpers._local_dispatch_gate(
        srv,
        SESSION,
        request=new_request,
        config=srv.config,
        fingerprint=other_fp,
    ) == (False, "", 0.0)

    # After the cooldown expires the same prompt is admitted: no session lock.
    clock.advance(121.0)
    assert helpers._local_dispatch_gate(
        srv,
        SESSION,
        request=new_request,
        config=srv.config,
        fingerprint=_prompt_fp(),
    ) == (False, "", 0.0)


@pytest.mark.asyncio
async def test_watchdog_terminal_marker_expires_with_its_ttl(clock):
    """The marker is bounded: an ancient release cannot refuse a later turn."""
    srv = _server_stub(clock)
    srv.local_dispatch_records[SESSION] = _active_eta_record(clock.now)
    await _release_by_watchdog(srv)

    clock.advance(helpers._WATCHDOG_TERMINAL_TTL_SECONDS + 1.0)
    refused, reason, remaining = helpers._local_dispatch_gate(
        srv,
        SESSION,
        request=_request(),
        config=srv.config,
        fingerprint=_prompt_fp(),
    )
    assert (refused, reason, remaining) == (False, "", 0.0)


# ---------------------------------------------------------------------------
# AC1 — the gate reason is a canonical, non-quarantining deferral marker
# ---------------------------------------------------------------------------


def test_watchdog_terminal_is_a_canonical_deferrable_local_marker():
    """The marker is canonical vocabulary and classifies as its own deferral."""
    token = helpers.LOCAL_GATE_REASON_WATCHDOG_TERMINAL
    assert token in admission_reserve.LOCAL_FALLBACK_REASON_TOKENS
    assert provider.DEFERRABLE_LOCAL_DISPATCH_REASONS.get(token) == token
    response = JSONResponse(
        status_code=503,
        content={"error": "watchdog-terminal"},
        headers={admission_reserve.HEADER_LOCAL_DISPATCH_REASON: token},
    )
    assert provider._local_dispatch_deferral_reason(response, "local") == token


# ---------------------------------------------------------------------------
# AC2 / AC4 — provider local retry does not re-POST the same turn
# ---------------------------------------------------------------------------


class _RouterHarness:
    """Minimal ``proxy_to_local`` harness (the gate refuses before resources)."""

    def __init__(self, monkeypatch, server_cfg: dict):
        monkeypatch.setattr(server, "config", server_cfg)
        proc = MagicMock()
        proc.poll.return_value = None
        monkeypatch.setattr(server, "llama_process", proc)
        monkeypatch.setattr(server, "backend_ready", True)
        monkeypatch.setattr(server, "current_model", MODEL)
        monkeypatch.setattr(server, "active_queries", 0)
        monkeypatch.setattr(server, "active_queries_lock", asyncio.Lock())
        monkeypatch.setattr(server, "local_active_queries", 0)
        monkeypatch.setattr(server, "local_active_queries_lock", asyncio.Lock())
        monkeypatch.setattr(server, "local_generating_queries", 0)
        monkeypatch.setattr(
            server, "local_generating_queries_lock", asyncio.Lock()
        )
        monkeypatch.setattr(server, "local_generating_sessions", set())
        monkeypatch.setattr(server, "local_dispatch_records", {})
        monkeypatch.setattr(server, "local_dispatch_records_lock", asyncio.Lock())
        monkeypatch.setattr(server, "local_prefill_in_flight", {})
        monkeypatch.setattr(
            server, "local_prefill_in_flight_lock", asyncio.Lock()
        )
        monkeypatch.setattr(server, "logger", MagicMock())
        monkeypatch.setattr(router, "_is_self_healing_active", lambda: False)
        monkeypatch.setattr(
            router,
            "_handle_session",
            AsyncMock(
                return_value={
                    "session_id": SESSION,
                    "session_id_header": SESSION,
                    "session_explicit": True,
                    "session_created": False,
                    "is_delta_request": False,
                    "session_fallback_reason": None,
                    "delta_messages": None,
                    "original_message_count": 1,
                    "body_json": _prompt_body(),
                    "body_override": None,
                }
            ),
        )
        monkeypatch.setattr(
            router, "_build_slot_context", lambda *_: (None, None, 3.0)
        )
        monkeypatch.setattr(
            router, "_resolve_slot_model_name", lambda model, *_: model
        )
        monkeypatch.setattr(
            router, "_check_slot_availability", AsyncMock(return_value=None)
        )
        monkeypatch.setattr(
            router, "_update_session_and_slot", AsyncMock(return_value=None)
        )


class _ChainRequest:
    """Request stand-in carrying a JSON body and the turn/lease identity."""

    method = "POST"
    url = SimpleNamespace(path="/v1/chat/completions")

    def __init__(self, body: dict, *, turn: str = TURN, token: int | None = TOKEN):
        self._body = json.dumps(body).encode("utf-8")
        self.headers = {"x-session-id": SESSION}
        self.state = SimpleNamespace(turn_id=turn)
        if token is not None:
            self._local_dispatch_token = token

    async def body(self):
        return self._body


@pytest.mark.asyncio
async def test_provider_local_retry_does_not_repost_after_watchdog_release(
    monkeypatch, clock
):
    """AC2/AC4: watchdog release → provider retry → no second local dispatch.

    The sweep releases the dispatch for ``prefill_eta_exceeded``. The same
    request's later attempt through the provider chain's local retry loop hits
    the dispatch gate, which refuses with the terminal ``watchdog_terminal``
    marker; the retry loop must stop there and serve the chain from the next
    provider, with no second local dispatch.
    """
    server_cfg = _server_config()
    _RouterHarness(monkeypatch, server_cfg)
    # Attach the sweep's state to the real server module so proxy_to_local sees
    # the same in-memory state as the cleanup sweep.
    server.local_dispatch_records[SESSION] = _active_eta_record(clock.now)
    server.local_prefill_in_flight[SESSION] = True

    await _release_by_watchdog(server)
    assert SESSION not in server.local_dispatch_records

    request = _ChainRequest(_prompt_body())
    local_calls: list[str] = []

    async def _local(req, path):
        local_calls.append(path)
        return await router.proxy_to_local(req, path)

    remote_calls: list[str] = []

    async def _remote(req, path, provider_cfg):
        remote_calls.append(str(provider_cfg.get("name")))

        async def _body():
            yield b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"
            yield b"data: [DONE]\n\n"

        return StreamingResponse(
            _body(), status_code=200, media_type="text/event-stream"
        )

    monkeypatch.setattr(provider, "_get_proxy_to_local", lambda: _local)
    monkeypatch.setattr(provider, "_get_proxy_to_remote", lambda: _remote)
    monkeypatch.setattr(
        provider, "_get_local_concurrency_info", lambda *a, **k: (1, 4)
    )
    # The in-request retry happens inside a chain cycle that already passed the
    # chain-entry cooldown gate, so isolate the retry loop here (the cooldown
    # arming itself is asserted by the earlier gate tests).
    monkeypatch.setattr(
        helpers, "_prefill_thrash_cooldown_remaining", lambda *a, **k: 0.0
    )

    model_cfg = {
        "name": MODEL,
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": MODEL},
            {
                "name": REMOTE,
                "type": "remote",
                "endpoint": "https://api.openai.com/v1",
                "api_key_env": "OPENAI_API_KEY",
            },
        ],
    }

    result = await provider.proxy_with_fallback(
        request, "v1/chat/completions", model_cfg, server_cfg
    )

    assert isinstance(result, StreamingResponse)
    assert remote_calls == [REMOTE], "the chain must fall through to remote"
    assert local_calls == ["v1/chat/completions"], (
        "the local retry loop must not re-POST the watchdog-terminal turn; "
        f"local was called {len(local_calls)} times"
    )
    assert (
        result.headers.get(admission_reserve.HEADER_FALLBACK_REASON)
        == helpers.LOCAL_GATE_REASON_WATCHDOG_TERMINAL
    )


@pytest.mark.asyncio
async def test_provider_local_http_retry_loop_stops_on_terminal_marker(monkeypatch):
    """AC2: the 5xx retry loop breaks when a retry returns the terminal 503."""
    calls = 0

    async def _local(req, path):
        nonlocal calls
        calls += 1
        response = JSONResponse(
            status_code=503,
            content={"error": {"type": "backend_error", "code": "backend_error"}},
            headers={
                admission_reserve.HEADER_LOCAL_DISPATCH_REASON:
                    helpers.LOCAL_GATE_REASON_WATCHDOG_TERMINAL
            },
        )
        return response

    remote_calls: list[str] = []

    async def _remote(req, path, provider_cfg):
        remote_calls.append(str(provider_cfg.get("name")))
        return StreamingResponse(
            iter([b"data: [DONE]\n\n"]),
            status_code=200,
            media_type="text/event-stream",
        )

    monkeypatch.setattr(provider, "_get_proxy_to_local", lambda: _local)
    monkeypatch.setattr(provider, "_get_proxy_to_remote", lambda: _remote)
    monkeypatch.setattr(
        provider, "_get_local_concurrency_info", lambda *a, **k: (1, 4)
    )

    server_cfg = _server_config()
    request = _ChainRequest(_prompt_body())
    model_cfg = {
        "name": MODEL,
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": MODEL},
            {
                "name": REMOTE,
                "type": "remote",
                "endpoint": "https://api.openai.com/v1",
                "api_key_env": "OPENAI_API_KEY",
            },
        ],
    }

    await provider.proxy_with_fallback(
        request, "v1/chat/completions", model_cfg, server_cfg
    )

    assert calls == 1, "the retry loop must not re-POST a terminal local 503"
    assert remote_calls == [REMOTE]


# ---------------------------------------------------------------------------
# AC2 — the router's watchdog detour 503 carries the distinct marker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_router_watchdog_detour_response_carries_the_marker(monkeypatch):
    """The pre-content watchdog detour names ``watchdog_terminal`` on the 503.

    The response marker is what lets the provider classify the detour as a
    non-quarantining deferral for *this* turn instead of a local fault.
    """
    import test_local_stream_pre_content_detour as detour_harness

    detour_harness._install_server(monkeypatch, {"local_measured_cache_abort_enabled": 0})
    monkeypatch.setattr(server, "local_dispatch_release_history", [], raising=False)
    upstream = detour_harness._Upstream([], __import__("httpx").ReadError("local died"))
    detour_harness._patch_router(monkeypatch, upstream)

    # Attribute the stream death to a recent watchdog prefill abort (the
    # release history the sweep writes when it releases the dispatch).
    session = detour_harness.SESSION
    helpers._note_local_dispatch_release(
        server, session, reason="prefill_eta_exceeded", record={"session": session}
    )
    request = detour_harness._Request()

    result = await router.proxy_to_local(request, "v1/chat/completions")

    assert upstream.entry_count == 1, "the in-flight dispatch did run once"
    assert result.status_code == 503
    assert (
        admission_reserve.local_dispatch_reason(result)
        == helpers.LOCAL_GATE_REASON_WATCHDOG_TERMINAL
    )
    assert helpers._local_dispatch_terminal_at(request) is not None


# ---------------------------------------------------------------------------
# AC5 — the terminal release, cooldown arm and refusal are attributable in logs
# ---------------------------------------------------------------------------


def _rendered_lines(logger_mock) -> list[str]:
    lines: list[str] = []
    for call in getattr(logger_mock, "info", MagicMock()).call_args_list:
        args = getattr(call, "args", ())
        if not args:
            continue
        template = str(args[0])
        try:
            lines.append(template % tuple(args[1:]))
        except (TypeError, ValueError):
            lines.append(template)
    return lines


@pytest.mark.asyncio
async def test_watchdog_terminal_release_is_attributable_in_the_log(clock):
    """AC5: the release, cooldown arm and gate refusal each name their cause.

    The log tokens are what a post-change window measurement joins on:
    ``local_dispatch_watchdog_terminal`` for the release, the existing
    ``prefill_thrash_cooldown_started`` for the arming, and the gate's
    ``routing_skip_local ... reason=watchdog_terminal watchdog_reason=...``.
    """
    srv = _server_stub(clock)
    srv.local_dispatch_records[SESSION] = _active_eta_record(clock.now)

    await _release_by_watchdog(srv)
    info_lines = _rendered_lines(srv.logger)

    assert any(
        "local_dispatch_watchdog_terminal" in line
        and "reason=prefill_eta_exceeded" in line
        and f"turn={TURN}" in line
        for line in info_lines
    ), info_lines
    assert any(
        "prefill_thrash_cooldown_started" in line
        and "watchdog_reason=prefill_eta_exceeded" in line
        and f"turn={TURN}" in line
        for line in info_lines
    ), info_lines

    helpers._local_dispatch_gate(
        srv,
        SESSION,
        request=_request(),
        config=srv.config,
        fingerprint=_prompt_fp(),
    )
    info_lines = _rendered_lines(srv.logger)
    assert any(
        "routing_skip_local" in line
        and "reason=watchdog_terminal" in line
        and "watchdog_reason=prefill_eta_exceeded" in line
        for line in info_lines
    ), info_lines
