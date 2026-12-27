"""Prompt-head byte stability for local chat-completions requests.

LP-0MXI5Z16M00335GU. llama-server matches its prompt cache from the *start* of
the prompt, so a single volatile byte near the head (timestamp, request id,
reshuffled tool list, per-turn metadata) turns every turn into a full
re-prefill. This build re-prefills expensively at the 2 × 327,680-token
geometry, so the cost is minutes of first-byte latency on a turn the client has
already sent.

Nothing in the repository asserts head stability today: no test would fail if a
future contributor injected ``datetime.now()`` into a system message. This
module is that assertion.

## What is pinned, and against what evidence

The property is exercised through the *real* body-preparation entry point used
by the local dispatch path (``router_helpers._handle_session``), not a
reimplementation of it:

* ``test_head_is_byte_identical_across_clocks`` — the same conversation, the
  same fixed session id, replayed twice with the wall clock moved by an hour,
  must serialise to byte-identical head bytes (messages + tools). A pipeline
  that reads the clock, the request id or process state fails here.
* ``test_head_is_byte_identical_on_the_delta_path`` — the same property once
  the session carries matching history (the delta path, the production shape:
  ``delta_messages=1`` is typical).
* ``test_head_detects_an_injected_volatile_token`` — the negative control.
  The comparison has teeth only if a deliberately volatile head token is
  *detected*, so this test injects one and asserts the serialised head
  differs.

The measured motivation, from the deployed fix's verification window
(2026-12-10 20:59:41 → 23:04): dispatch-level ``cached_ratio`` p50 0.0000,
p90 0.0000, mean 0.054 across 2,012 dispatches, with a reproducible
"predicted 0.90, delivered 0.000" pair for an unchanged 7-message prefix
(``slot_ratio_seed outcome=found stored_messages=7 incoming_messages=7``
predicting 0.90 while the dispatch reported 0.000).
"""

from __future__ import annotations

import asyncio
import json

import pytest
from proxy.session_manager import SessionManager

from proxy import router_helpers

#: The fixed session id the replay uses, so nothing depends on generated uuids.
FIXED_SESSION_ID = "01a26213-4bd3-701c-a70d-ae7f1240e094"

#: A representative local conversation. The head is the system message, so any
#: volatility injected "at the head" lands here.
CONVERSATION = [
    {
        "role": "system",
        "content": "You are a careful assistant. Answer in UK English.",
    },
    {"role": "user", "content": "List the files in the repository root."},
    {
        "role": "assistant",
        "content": "README.md, docs/, proxy/, scripts/, tests/.",
    },
    {"role": "user", "content": "Summarise the docs directory."},
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List a directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]


class _NullLogger:
    """Minimal logger: the preparation path logs, it must not print."""

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def exception(self, *args, **kwargs):
        pass


class _FakeSrv:
    """The two attributes ``_handle_session`` reads (``logger``,
    ``session_manager``), plus ``current_model`` for the compaction helper."""

    def __init__(self) -> None:
        self.logger = _NullLogger()
        self.session_manager = SessionManager()
        self.current_model = "Qwen"
        # The compaction helper reads ``srv.config`` when it evaluates; an
        # empty mapping leaves compaction inert, so the head is exactly the
        # client's conversation, which is what this audit measures.
        self.config: dict = {}


def _request_headers() -> dict:
    return {"x-session-id": FIXED_SESSION_ID}


def _body(messages=None) -> dict:
    """A fresh body per run; ``_handle_session`` mutates it in place."""
    return {
        "model": "Qwen",
        "messages": [dict(m) for m in (messages or CONVERSATION)],
        "tools": json.loads(json.dumps(TOOLS)),
    }


def _head_bytes(body: dict) -> bytes:
    """The token-determining head of an upstream local request.

    llama-server tokenises ``messages`` (with the system message first) and the
    ``tools`` block; the remaining body fields (``cache_prompt``,
    ``session_id``, ``id_slot``) are server controls that never reach the
    tokeniser. Serialising exactly the head keeps the assertion about the
    prompt, not about unrelated JSON keys.
    """
    return json.dumps(
        {"messages": body["messages"], "tools": body.get("tools")},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


async def _run_preparation(
    body: dict, srv: _FakeSrv | None = None
) -> tuple[dict, dict]:
    srv = srv or _FakeSrv()
    result = await router_helpers._handle_session(
        srv, body, {}, _request_headers()
    )
    return body, result


def _prepare(
    body: dict, srv: _FakeSrv | None = None
) -> tuple[dict, dict]:
    return asyncio.run(_run_preparation(body, srv))


def test_head_is_byte_identical_across_clocks(monkeypatch):
    """AC2: an identical conversation serialises to an identical head.

    The two runs happen an hour apart on the wall clock. Nothing in the
    preparation path may read the clock, the process state or a request id and
    let it reach the prompt.
    """
    heads = []
    for epoch in (1_700_000_000.0, 1_700_003_600.0):
        monkeypatch.setattr("time.time", lambda: epoch)
        body, _result = _prepare(_body())
        heads.append(_head_bytes(body))

    assert heads[0] == heads[1]


def test_head_is_byte_identical_on_the_delta_path():
    """The same property on the production shape: a session with history.

    A returning session forwards only its delta, so the *head* of what is sent
    is the first delta message; it must be identical for an identical replay.
    """
    heads = []
    for _ in range(2):
        srv = _FakeSrv()
        # Seed the session's stored history, as a real multi-turn client would
        # have done, so the preparation path takes the delta branch (its
        # ``message_count`` gate is what makes the branch reachable at all).
        asyncio.run(
            srv.session_manager.get_or_create(FIXED_SESSION_ID)
        )
        asyncio.run(
            srv.session_manager.update_messages(
                FIXED_SESSION_ID, [dict(m) for m in CONVERSATION[:3]]
            )
        )

        body, result = _prepare(_body(), srv)
        # The assertion is only meaningful on the delta path: assert the run
        # actually took it, rather than silently re-testing the full prompt.
        assert result["is_delta_request"] is True
        assert body["messages"] == CONVERSATION[3:]
        heads.append(_head_bytes(body))

    assert heads[0] == heads[1]


def test_head_detects_an_injected_volatile_token():
    """The negative control: the comparison must fail on a volatile head byte.

    This is the test-of-the-test. A future contributor that injects a timestamp
    or request id at the head makes the two runs differ, and this assertion —
    mirroring the one above — is exactly what would catch it.
    """
    stable_body, _result = _prepare(_body())
    stable = _head_bytes(stable_body)

    volatile_conversation = [dict(m) for m in CONVERSATION]
    volatile_conversation[0] = {
        **volatile_conversation[0],
        "content": (
            "[current time: 2026-12-10T23:40:00Z] "
            + volatile_conversation[0]["content"]
        ),
    }
    volatile_body, _result = _prepare(_body(volatile_conversation))
    volatile = _head_bytes(volatile_body)

    assert volatile != stable
