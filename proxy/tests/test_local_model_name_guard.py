"""Guard against autoloading an unsanctioned local model (LP-0MXF2VNIM008ACMI).

A stray loopback request naming ``Qwen3-Coder-Next`` was forwarded to the
``--models-autoload`` router, which loaded a second 35B model and exhausted RAM
(OOM-killing the backend and agents). These tests pin both halves of the fix:

- the pure allow-list helpers (``sanctioned_local_model_ids`` /
  ``is_sanctioned_local_model``) accept configured local models and reject
  unused ones, failing open when the config declares no ``models:`` at all;
- ``proxy_to_local`` refuses (HTTP 400) a resolved local model that is not in
  the allow-list, and logs the offending session + model so the caller is
  identifiable on its next run.
"""

import asyncio
import json
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from proxy.lifecycle import is_sanctioned_local_model, sanctioned_local_model_ids

REAL_LOCAL = {
    "models": {
        "code": {
            "providers": [
                {"name": "local-qwen3", "type": "local", "llama_model": "Qwen3"},
                {"name": "remote", "type": "remote"},
            ]
        },
        "embed": {
            "providers": [
                {"name": "local-embed", "type": "local", "llama_model": "mxbai-embed"}
            ]
        },
    },
    "server": {"summarizer_model": {"llama_model": "Qwen2.5-7B"}},
}


# ---------------------------------------------------------------------------
# Pure allow-list helpers
# ---------------------------------------------------------------------------


def test_sanctioned_ids_collected_from_config():
    ids = sanctioned_local_model_ids(REAL_LOCAL)
    assert ids == {"Qwen3", "mxbai-embed", "Qwen2.5-7B"}


def test_sanctioned_ids_ignore_remote_providers():
    # A remote provider's llama_model (if present) must not be treated as local.
    cfg = {
        "models": {
            "code": {
                "providers": [
                    {"type": "local", "llama_model": "Qwen3"},
                    {"type": "remote", "llama_model": "should-not-count"},
                ]
            }
        }
    }
    assert sanctioned_local_model_ids(cfg) == {"Qwen3"}


def test_sanctioned_ids_empty_without_models():
    assert sanctioned_local_model_ids({"server": {}}) == set()
    assert sanctioned_local_model_ids(None) == set()


@pytest.mark.parametrize("name", ["Qwen3", "mxbai-embed", "Qwen2.5-7B"])
def test_sanctioned_local_model_allows_configured(name):
    assert is_sanctioned_local_model(REAL_LOCAL, name)


def test_sanctioned_local_model_rejects_unused():
    assert not is_sanctioned_local_model(REAL_LOCAL, "Qwen3-Coder-Next")


def test_sanctioned_local_model_allows_current_model():
    # The loaded model is allowed even if it is not an alias in config.
    assert is_sanctioned_local_model(
        REAL_LOCAL, "Qwen3-Coder-Next", current_model="Qwen3-Coder-Next"
    )


def test_sanctioned_local_model_fails_open_without_models():
    # Minimal/test configs have no ``models:`` -> allow-list unknown -> allow.
    assert is_sanctioned_local_model({"server": {}}, "Anything")


# ---------------------------------------------------------------------------
# Router wiring: proxy_to_local refuses an unsanctioned local model
# ---------------------------------------------------------------------------


class _DummyRequest:
    def __init__(self, body: bytes, session_id: str = "test-session"):
        self._body = body
        self.headers = {
            "content-type": "application/json",
            "x-session-id": session_id or "",
        }
        self.method = "POST"
        self.url = type("U", (), {"path": "/v1/chat/completions"})()

    async def body(self):
        return self._body


def _session_result(model, session_id="test-session"):
    return {
        "session_id": session_id,
        "session_id_header": session_id,
        "session_explicit": True,
        "session_created": False,
        "is_delta_request": False,
        "session_fallback_reason": None,
        "delta_messages": None,
        "original_message_count": 1,
        "body_json": {"model": model},
        "body_override": None,
    }


def _patch(monkeypatch, model):
    import proxy.router as router_mod
    from proxy.router import proxy_to_local

    from proxy import server as srv

    server_cfg = {
        "llama_server_port": 8080,
        "llama_router_mode": True,
        "session_slot_pool_size": 2,
        "max_concurrent_queries": 16,
    }
    merged = {**REAL_LOCAL, "server": {**REAL_LOCAL["server"], **server_cfg}}
    monkeypatch.setattr(srv, "config", merged)
    proc = MagicMock()
    proc.poll.return_value = None
    monkeypatch.setattr(srv, "llama_process", proc)
    monkeypatch.setattr(srv, "backend_ready", True)
    monkeypatch.setattr(srv, "current_model", "Qwen3")
    monkeypatch.setattr(srv, "active_queries", 0)
    monkeypatch.setattr(srv, "active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_active_queries", 0)
    monkeypatch.setattr(srv, "local_active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "local_dispatch_records", {})
    monkeypatch.setattr(srv, "local_dispatch_records_lock", asyncio.Lock())
    monkeypatch.setattr(srv, "backend_signal_counts", {})
    monkeypatch.setattr(router_mod, "_is_self_healing_active", lambda: False)
    monkeypatch.setattr(
        router_mod, "_handle_session", AsyncMock(return_value=_session_result(model))
    )
    monkeypatch.setattr(router_mod, "_build_slot_context", lambda *_: (None, None, 3.0))
    # Simulate the router-mode literal fallback the real resolver produces for
    # an unknown name (get_local_model_name -> None -> candidate literal).
    monkeypatch.setattr(router_mod, "_resolve_slot_model_name", lambda m, *_: m)
    monkeypatch.setattr(
        router_mod, "_check_slot_availability", AsyncMock(return_value=None)
    )
    return proxy_to_local


@pytest.mark.asyncio
async def test_unknown_local_model_refused_400(monkeypatch, caplog):
    proxy_to_local = _patch(monkeypatch, "Qwen3-Coder-Next")
    req = _DummyRequest(
        json.dumps(
            {"model": "Qwen3-Coder-Next", "messages": [{"role": "user", "content": "hi"}]}
        ).encode()
    )
    with caplog.at_level(logging.ERROR):
        with pytest.raises(HTTPException) as exc:
            await proxy_to_local(req, "v1/chat/completions")

    assert exc.value.status_code == 400
    assert "Qwen3-Coder-Next" in str(exc.value.detail)

    # The refusal must name the caller so a bad test/client identifies itself.
    text = caplog.text
    assert "Qwen3-Coder-Next" in text
    assert "session=test-session" in text
