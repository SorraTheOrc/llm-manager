
# <!-- REFACTOR-LP-0MTRWI65I005VXOC
# smell: formatting
# severity: high
# description: Do not assign a `lambda` expression, use a `def`
# -->
"""
Router Helpers Module

Shared helper functions used by router.py (local routing) and
proxy_remote.py (remote proxying). Extracted to keep individual routing
modules focused and under the ~1000-line guideline.

Includes:
- Request/response logging helpers
- Error response builders (503 with session headers, slot exhaustion)
- Session handling helper
- Concurrency/slot helpers
- Backend retry wrappers
- Local→remote boundary compaction (``evaluate_boundary_compaction``,
  ``summarise_on_session_slot``): the single hook that compacts a
  locally-served session's oldest turns on its own local slot before a
  ``type: remote`` dispatch. Its trigger, fail-open WARNING reason tokens
  and the slot-reuse KV caveat are documented in
  ``docs/llama-router.md`` → "Boundary compaction (local → remote)".
"""

import asyncio
import gzip
import hashlib
import itertools
import json
import logging
import math
import os
import re
import socket
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

# Bounded per-host local lease accounting (LP-0MX3VLSBB004VPNR), moved by this
# module's dispatch-lease lifecycle (LP-0MX3VMF7Z0024SOK): acquisition opens a
# host's live lease, every release/reap/teardown accumulates its slot-seconds.
from proxy import lease_hosts

# Per-turn correlation id stamped on every structured line these helpers emit
# (LP-0MVMBM467005BT4A). Read from the request's bound context so the shared
# helpers keep their existing signatures.
from proxy.turn_id import bind_turn_id, get_turn_id, turn_field

logger = logging.getLogger("llama-proxy.router_helpers")


# ---------------------------------------------------------------------------
# Lazy server import — avoids circular imports when server.py imports us
# ---------------------------------------------------------------------------
def _srv():
    import proxy.server as _m
    return _m


# ===================================================================
# Per-endpoint dispatch-lease key helpers (LP-0MRPILSMW004T4H8)
# ===================================================================

#: Monotonic identity for each acquired dispatch (LP-0MVYZEYZY003IQAH).
#:
#: A dispatch record is keyed ``(endpoint, session_id)``, so a back-to-back next
#: turn of the same session re-acquires the *same* record key. The teardown of
#: the previous turn can therefore land after the newer turn's admission (measured
#: 0.3-0.6 s later in production) and, without an identity to compare, clear the
#: newer dispatch's live-work attribution for its whole prefill. Each acquire
#: stamps a token on the record and on the owning request; a teardown/release
#: carrying a token only acts on the record whose token still matches.
_dispatch_token_counter = itertools.count(1)


def _new_dispatch_token() -> int:
    """Return a fresh, monotonically increasing dispatch identity token."""
    return next(_dispatch_token_counter)


def _dispatch_token_from_request(request) -> int | None:
    """Return the dispatch token stamped on *request* (or ``None``).

    ``None`` means the caller did not acquire through a tracked dispatch (e.g.
    the explicit ``/v1/leases/release`` endpoint or a session eviction), so the
    legacy unconditional behaviour applies.
    """
    if request is None:
        return None
    try:
        token = getattr(request, "_local_dispatch_token", None)
    except Exception:
        return None
    return token if isinstance(token, int) else None


def _record_owned_by_token(record: dict | None, token: int | None) -> bool:
    """Whether *record* belongs to the dispatch identified by *token*.

    ``token is None`` (an untracked caller) or a record with no token (a legacy
    record / a record created by a path that does not stamp one) is treated as
    owned, preserving the pre-change unconditional behaviour. Only a record that
    carries a *different* token belongs to a newer dispatch.
    """
    if not isinstance(record, dict):
        return True
    if token is None:
        return True
    record_token = record.get("dispatch_token")
    if record_token is None:
        return True
    return record_token == token


def _dispatch_lease_key(endpoint: str | None, session_id: str) -> str | tuple:
    """Build the dispatch-lease record key.

    Records are keyed by ``(endpoint, session_id)`` so each local
    llama-server instance (identified by its endpoint URL) tracks its
    concurrency independently (LP-0MRPILSMW004T4H8). When *endpoint* is
    None or empty (legacy single-server mode / tests), the bare
    *session_id* string is used for backward compatibility. The literal
    legacy label ``"local"`` is also treated as no-endpoint so existing
    callers that pass ``backend="local"`` keep using plain session-id keys.
    """
    if not endpoint or endpoint == "local":
        return session_id
    return (endpoint, session_id)


def _dispatch_key_session_id(key) -> str:
    """Return the session-id component of a dispatch-lease key.

    Accepts both legacy string keys (returned unchanged) and per-endpoint
    ``(endpoint, session_id)`` tuple keys.
    """
    if isinstance(key, tuple) and len(key) == 2:
        return key[1]
    return key


def _parse_endpoint_url(url: str) -> tuple[str, int]:
    """Parse an endpoint URL into ``(host, port)``.

    Returns ``(host, port)`` for use in slot-path derivation.
    """
    m = re.match(r'https?://([^/:]+):?(\d*)', url)
    if m:
        host = m.group(1)
        port = int(m.group(2) or 8080)
        return host, port
    return "localhost", 8080


def _endpoint_from_record(record: dict) -> str | None:
    """Extract the endpoint URL from a dispatch record's 'backend' field.

    The backend field stores the endpoint URL (or "local" for legacy
    single-server mode). Returns None when no endpoint URL is found.
    """
    backend = record.get("backend")
    if backend and backend.startswith("http"):
        return backend
    return None


def _request_dedup_hash(body_json: dict | None) -> str | None:
    """Return a stable hash of a request's message list for retry dedup.

    Used by the session single-flight coordinator to detect a client retry
    of the *same* prompt while the original is still in flight
    (LP-0MUCEFCV5006UKSZ). Only the ``messages`` list is hashed so retries
    that differ only in sampling parameters (which clients may vary) still
    collapse onto the original prefill. Returns None when there is no
    usable message list (caller then skips duplicate detection).
    """
    try:
        if not isinstance(body_json, dict):
            return None
        messages = body_json.get("messages")
        if not isinstance(messages, list):
            return None
        canonical = json.dumps(
            messages, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        import hashlib

        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    except Exception:
        return None


# ===================================================================
# Request/response logging helpers
# ===================================================================

def _first_message_content(body_json: dict | bytes | None) -> str:
    """Return the full content of the first non-system message.

    This is the shared first-message extraction shared by the log body
    preview (:func:`_get_request_preview`) and the structured prompt log
    (:mod:`proxy.prompt_log`), so both apply the same redaction policy: the
    first message whose ``role`` is not ``"system"``, never system-prompt
    content.

    Parameters
    ----------
    body_json : dict or bytes or None
        The request body as a parsed dict, raw bytes, or None.

    Returns
    -------
    str
        The message content (uncapped), or ``""`` when the body cannot be
        parsed, contains no messages, or contains only system messages.
    """
    try:
        if isinstance(body_json, bytes):
            body_json = json.loads(body_json.decode("utf-8", errors="replace"))
        if not isinstance(body_json, dict):
            return ""
        messages = body_json.get("messages")
        if not isinstance(messages, list):
            return ""
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if msg.get("role") == "system":
                continue
            content = msg.get("content", "")
            if not content:
                continue
            return str(content)
    except Exception:
        pass
    return ""


def _get_request_preview(body_json: dict | bytes | None) -> str:
    """Extract the first 80 characters of the first non-system user message.

    Parses the JSON body to find the first message whose ``role`` is not
    ``"system"`` and returns the first 80 characters of its ``content``
    field, appending ``...`` if the content is longer than 80 characters.

    Returns an empty string if the body cannot be parsed, contains no
    messages, or contains only system messages.

    Parameters
    ----------
    body_json : dict or bytes or None
        The request body as a parsed dict, raw bytes, or None.

    Returns
    -------
    str
        The request preview (max 83 characters including ``...``).
    """
    content_str = _first_message_content(body_json)
    if len(content_str) > 80:
        return content_str[:80] + "..."
    return content_str


def _strip_system_messages_from_preview(body: bytes) -> str:
    """Produce a body preview that excludes system message content.

    Parses the JSON body and filters out any ``{"role": "system"...}``
    messages before serialising back to a preview string.  Returns the
    raw body decoded (capped at 500 chars) when JSON parsing fails or the
    body does not contain a ``"messages"`` list.

    This prevents sensitive system-prompt content from appearing in proxy
    logs while still exposing user-facing message content for debugging.
    """
    preview = body.decode("utf-8", errors="replace")[:500]

    try:
        body_json = json.loads(body) if isinstance(body, bytes) else body
        if isinstance(body_json, dict) and "messages" in body_json:
            filtered_messages = [
                msg
                for msg in body_json["messages"]
                if isinstance(msg, dict) and msg.get("role") != "system"
            ]
            if filtered_messages != body_json["messages"]:
                # System messages were present and removed — rebuild JSON.
                body_json = dict(body_json)
                body_json["messages"] = filtered_messages
                preview = json.dumps(body_json, ensure_ascii=False)[:500]
    except Exception:
        # If JSON parsing fails, return the raw preview (existing behaviour).
        pass

    return preview


def log_request(
    request: Request,
    body: bytes,
    source: str,
    endpoint: str = "",
    *,
    session_id: str | None = None,
    slot_id: str | None = "none",
) -> None:
    """Log incoming request details.

    Parameters
    ----------
    request : Request
        The incoming FastAPI request.
    body : bytes
        The raw request body.
    source : str
        Routing source label (``"local"`` or ``"remote"``).
    endpoint : str, optional
        Remote endpoint URL (used only for ``source == "remote"``).
    session_id : str, optional
        Resolved session ID (the internal session identifier). When
        provided it is included in the log line as
        ``session_id=<value>``.
    slot_id : str, optional
        Assigned slot identifier. Defaults to ``"none"``. When a slot
        is assigned the actual ID is logged; otherwise the placeholder
        ``"none"`` or ``"queued"`` is used.

    Notes
    -----
    - System message content is stripped from the body preview to avoid
      leaking sensitive system-prompt data in proxy logs.
    - This function is the single source of truth for request logging and
      is called by both ``proxy_to_local`` and ``proxy_to_remote``.
    - The per-turn correlation id (``turn=``) is appended last when a turn is
      bound; a caller that has not bound one gets one generated here so the
      dispatch line is never unattributed (LP-0MVMBM467005BT4A AC1).
    """
    srv = _srv()
    try:
        method = request.method
        url = str(request.url)
        body_preview = _strip_system_messages_from_preview(body)
        # Bind (or keep) the request's per-turn id: the line below always
        # carries ``turn=``, even when the caller dispatched straight into
        # this helper (LP-0MVMBM467005BT4A AC1).
        bind_turn_id(request)
        session_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower()
            in (
                "x-session-id",
                "x-client-request-id",
                "x-session-affinity",
            )
        }

        # Build session info portion
        session_parts = [f"session={session_headers}"]
        if session_id is not None:
            session_parts.insert(0, f"session_id={session_id}")
        if slot_id is not None:
            session_parts.append(f"slot={slot_id}")

        session_info = " ".join(session_parts)

        if source == "remote" and endpoint:
            srv.logger.info(
                f"[{source}] {method} {url} -> {endpoint} "
                f"body={body_preview} {session_info}{turn_field(request)}"
            )
        else:
            srv.logger.info(
                f"[{source}] {method} {url} "
                f"body={body_preview} {session_info}{turn_field(request)}"
            )
    except Exception:
        srv.logger.debug("Failed to log request", exc_info=True)


def log_response(status_code: int, content: bytes) -> None:
    """Log response status and size."""
    srv = _srv()
    try:
        srv.logger.info(
            f"Response: {status_code} ({len(content)} bytes)"
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Deferred ``Stream finished`` emission (LP-0MVMHNVKT003PRIK)
# ---------------------------------------------------------------------------
#
# llama.cpp (and any OpenAI-compatible upstream honouring
# ``stream_options.include_usage``) reports the usage block in a *separate*
# final chunk that arrives AFTER the ``finish_reason`` chunk:
#
#   data: {"choices":[{"finish_reason":"stop", ...}]}
#   data: {"choices":[], "usage":{"prompt_tokens":N, ...}}
#   data: [DONE]
#
# The ``Stream finished`` line is emitted from the finish_reason chunk, so the
# measured token counts were never on it — local streams never carried
# ``tokens=`` and the usage-driven cache-credit path was dead for local.  When
# the caller knows a usage chunk is expected (``expect_usage=True``), the
# finish parts are deferred and emitted — with ``tokens=p/c/t`` — as soon as
# the usage chunk arrives.  A stream that ends without a usage chunk (aborted,
# old upstream) is flushed at ``[DONE]`` or by
# :func:`flush_pending_stream_finish`, marked ``tokens=missing`` so "no data"
# is distinguishable from "zero tokens" (LP-0MVMBM6N400541EH).

#: Marker appended to a terminal ``Stream finished`` line whose upstream
#: reported no usage (LP-0MVMBM6N400541EH AC1). It sits exactly where
#: ``tokens=p/c/t`` sits, so every consumer that matches
#: ``tokens=(\d+)/(\d+)/(\d+)`` simply does not match it — the "no data"
#: case is explicitly visible in the line and never mistaken for a count.
TOKENS_MISSING = "tokens=missing"

#: Upper bound on deferred per-stream finish parts (aborted streams are
#: flushed explicitly; the cap only guards against a leak if a caller never
#: flushes).
_PENDING_STREAM_FINISH_LIMIT = 64

#: Deferred ``Stream finished`` parts keyed by stream identity.
_pending_stream_finish: dict[tuple[str, str, str, str, str], list[str]] = {}


def _stream_finish_key(
    session_id: str | None,
    provider: str | None,
    model: str | None,
    entry: str | None,
) -> tuple[str, str, str, str, str]:
    """Identity of one stream for the deferred-finish buffer.

    The per-turn correlation id (LP-0MVMBM467005BT4A) is part of the identity:
    two interleaved turns of one session that share provider/model/entry must
    not be able to complete each other's deferred ``Stream finished`` line
    (an empty component when no turn is bound keeps the pre-change behaviour
    for direct helper calls and legacy logs).
    """
    return (
        session_id or "",
        provider or "",
        model or "",
        entry or "",
        get_turn_id() or "",
    )


def _usage_token_field(usage: Any) -> str | None:
    """Render a ``usage`` dict as ``tokens=prompt/completion/total``.

    Returns ``None`` when *usage* is absent or carries no token counts; the
    caller then emits :data:`TOKENS_MISSING` instead, so a line that genuinely
    has no usage says so rather than omitting the field
    (LP-0MVMBM6N400541EH AC1).
    """
    if not isinstance(usage, dict):
        return None
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    tt = usage.get("total_tokens")
    if pt is None and ct is None and tt is None:
        return None
    return f"tokens={pt or 0}/{ct or 0}/{tt or 0}"


def _defer_stream_finish(
    key: tuple[str, str, str, str, str], parts: list[str]
) -> None:
    """Buffer *parts* until the stream's usage chunk arrives."""
    if len(_pending_stream_finish) >= _PENDING_STREAM_FINISH_LIMIT:
        try:
            _pending_stream_finish.pop(next(iter(_pending_stream_finish)))
        except (StopIteration, KeyError):
            pass
    _pending_stream_finish[key] = parts


def _flush_deferred_stream_finish(
    key: tuple[str, str, str, str, str], token_field: str | None
) -> bool:
    """Emit a buffered ``Stream finished`` line, optionally with usage.

    The token field (or :data:`TOKENS_MISSING` when the stream never delivered
    usage) is inserted directly after the ``reason=`` field so the line keeps
    the historical ``Stream finished: reason=<r> tokens=p/c/t`` shape.
    Returns True when a deferred line was emitted.
    """
    parts = _pending_stream_finish.pop(key, None)
    if parts is None:
        return False
    parts.insert(1, token_field or TOKENS_MISSING)
    try:
        _srv().logger.info(" ".join(parts))
    except Exception:
        pass
    return True


def flush_pending_stream_finish(
    session_id: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    entry: str | None = None,
) -> bool:
    """Flush a deferred ``Stream finished`` line that never saw usage.

    Called at end-of-stream by the local streaming loop so an aborted or
    usage-less stream still logs its terminal line, marked ``tokens=missing``.
    """
    return _flush_deferred_stream_finish(
        _stream_finish_key(session_id, provider, model, entry), None
    )


def is_usage_only_chunk(chunk: bytes) -> bool:
    """Whether *chunk* carries only an OpenAI ``usage`` block (no choices).

    Used by the local streaming loop to keep the client-visible SSE stream
    byte-compatible when the proxy requested ``include_usage`` on the client's
    behalf: the measurement chunk is logged but not forwarded.
    """
    if not chunk:
        return False
    saw_usage = False
    try:
        text = chunk.decode("utf-8", errors="replace")
    except Exception:
        return False
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except Exception:
            return False
        if not isinstance(obj, dict):
            return False
        if obj.get("choices"):
            return False
        if isinstance(obj.get("usage"), dict):
            saw_usage = True
    return saw_usage


def log_non_stream_usage(
    content: bytes | str | None,
    session_id: str | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> None:
    """Emit the terminal ``Stream finished`` line for a non-streamed reply.

    Non-streaming local responses carry llama-server's ``usage`` block in the
    JSON body, so the measured token counts are logged here (AC1's
    non-streaming path) with ``stream=false`` marking it as a single buffered
    response rather than a chunked stream. A completion-shaped body that
    carries no reportable usage is marked ``tokens=missing`` rather than being
    dropped silently (LP-0MVMBM6N400541EH AC1); a body that is not a
    completion at all logs nothing.
    """
    if not content:
        return
    try:
        text = (
            content.decode("utf-8", errors="replace")
            if isinstance(content, (bytes, bytearray))
            else str(content)
        )
        body = json.loads(text) if text else None
    except Exception:
        return
    if not isinstance(body, dict):
        return
    choices = body.get("choices")
    token_field = _usage_token_field(body.get("usage"))
    if token_field is None and not (isinstance(choices, list) and choices):
        # Not a completion reply (e.g. an error body): there is no terminal
        # stream line to annotate.
        return
    finish_reason = "stop"
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        finish_reason = choices[0].get("finish_reason") or finish_reason
    parts = [
        f"Stream finished: reason={finish_reason}",
        token_field or TOKENS_MISSING,
        "stream=false",
    ]
    if session_id:
        parts.append(f"session={session_id}")
    if provider:
        parts.append(f"provider={provider}")
    if model:
        parts.append(f"model={model}")
    # Per-turn correlation id (LP-0MVMBM467005BT4A AC1): the buffered reply's
    # terminal line joins the same turn as its dispatch lines.
    turn = turn_field()
    if turn:
        parts.append(turn.strip())
    try:
        _srv().logger.info(" ".join(parts))
    except Exception:
        pass


def log_response_chunk(
    chunk: bytes,
    session_id: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    body_json: dict | bytes | None = None,
    entry: str | None = None,
    expect_usage: bool = False,
) -> None:
    """Log streaming response chunk.

    The ContentOnlyConsoleHandler no longer displays streaming content to the
    console (LP-0MR90HJED005WI1Z). Raw JSON is written to the log file only.

    Per-chunk ``STREAM CHUNK | ...`` lines are logged at DEBUG level by
    default so normal (INFO-level) operation does not write millions of
    chunk lines per day (LP-0MS9GAN2P002NR4M). When verbose chunk logging is
    enabled (config ``logging.verbose_chunks`` or ``LLAMA_PROXY_VERBOSE=1``),
    they are emitted at INFO level for debugging stream issues.

    If the chunk contains a ``finish_reason`` in any ``choices[]`` entry,
    an enhanced ``Stream finished: reason=<reason>`` log line is emitted
    so the stop reason (and optional token usage) appears in both console
    and file logs. When *session_id*, *model*, *provider*, and *entry* are
    provided, they are appended to the log line. *entry* carries the config
    entry name (e.g. ``opencode-go-2-deepseek``) so per-account traffic is
    attributable (LP-0MSC7F7BG0043TE1); it is omitted when absent.

    For ``finish_reason: error`` events carrying an enriched ``error``
    object (LP-0MSETOTWY000SU0Z), the line additionally carries
    ``error_type``, ``error_message``, and ``suggested_action`` so the
    proxy-usage analysis tool can classify the informative-error fallback
    (LP-0MT60S55M000TK1H).

    When *body_json* is provided, a request preview (first 80 characters of
    the first non-system user message) is included in the finished line.

    *expect_usage* declares that the upstream was asked for an
    OpenAI ``usage`` block (``stream_options.include_usage``), which arrives
    in a chunk of its own after the ``finish_reason`` chunk
    (LP-0MVMHNVKT003PRIK). The ``Stream finished`` line is then deferred by
    one chunk so it can carry the measured ``tokens=prompt/completion/total``;
    a stream that never delivers usage is flushed unchanged on ``[DONE]`` or
    by :func:`flush_pending_stream_finish`.
    """
    srv = _srv()
    stream_key = _stream_finish_key(session_id, provider, model, entry)
    try:
        chunk_str = chunk.decode("utf-8")[:500] if chunk else ""
        if getattr(srv, "verbose_chunks", False):
            srv.logger.info(f"STREAM CHUNK | {chunk_str}")
        else:
            srv.logger.debug(f"STREAM CHUNK | {chunk_str}")
    except Exception:
        pass

    # Detect finish_reason and log stop-reason line (LP-0MQZXHHHO0063YCI)
    try:
        if not chunk:
            return
        chunk_full = chunk.decode("utf-8", errors="replace")
        for line in chunk_full.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                if expect_usage:
                    # No usage chunk arrived (aborted / usage-less upstream):
                    # emit the deferred terminal line without token counts.
                    _flush_deferred_stream_finish(stream_key, None)
                continue
            try:
                j = json.loads(payload)
            except Exception:
                continue
            if not isinstance(j, dict):
                continue
            # Look for finish_reason in any choices[] entry
            finish_reason = None
            for choice in j.get("choices", []):
                if isinstance(choice, dict):
                    fr = choice.get("finish_reason")
                    if fr is not None:
                        finish_reason = fr
                        break
            usage = j.get("usage")
            token_field = _usage_token_field(usage)
            if finish_reason is None:
                # A usage-only chunk following the finish chunk completes the
                # deferred ``Stream finished`` line with measured tokens
                # (LP-0MVMHNVKT003PRIK AC1).
                if token_field is not None and expect_usage:
                    _flush_deferred_stream_finish(stream_key, token_field)
                continue
            parts = [f"Stream finished: reason={finish_reason}"]
            if token_field is not None:
                parts.append(token_field)
            elif not expect_usage:
                # No usage reported and none was requested: say so explicitly
                # rather than omitting the field (LP-0MVMBM6N400541EH AC1).
                # With ``expect_usage`` the line is deferred instead and gets
                # the marker only if the usage chunk never arrives.
                parts.append(TOKENS_MISSING)
            # LP-0MT60S55M000TK1H: when the error is a synthetic stream-error
            # event (LP-0MSETOTWY000SU0Z) carry the enriched error payload so
            # the proxy-usage analysis tool can classify it (previously the
            # log line reported "no error payload").
            if finish_reason == "error":
                for choice in j.get("choices", []):
                    if isinstance(choice, dict):
                        err = choice.get("error")
                        if isinstance(err, dict):
                            err_type = err.get("type")
                            err_msg = err.get("message")
                            err_action = err.get("suggested_action")
                            if err_type:
                                parts.append(f"error_type={err_type}")
                            if err_msg:
                                parts.append(f"error_message={err_msg}")
                            if err_action:
                                parts.append(f"suggested_action={err_action}")
                            break  # only use the first choice's error
            # Add session, provider, model and request preview (LP-0MR90HJED005WI1Z)
            if session_id:
                parts.append(f"session={session_id}")
            if provider:
                parts.append(f"provider={provider}")
            if model:
                parts.append(f"model={model}")
            if entry:
                parts.append(f"entry={entry}")
            if body_json is not None:
                preview = _get_request_preview(body_json)
                if preview:
                    parts.append(f"request={preview}")
            # Per-turn correlation id (LP-0MVMBM467005BT4A AC1): appended last
            # so every existing field (and every end-anchored consumer regex)
            # is unchanged. Absent when no turn is bound (legacy shape).
            turn = turn_field()
            if turn:
                parts.append(turn.strip())
            if expect_usage and token_field is None:
                # The usage block arrives in the NEXT chunk: defer so the
                # line can carry the measured counts (LP-0MVMHNVKT003PRIK).
                _defer_stream_finish(stream_key, parts)
            else:
                srv.logger.info(" ".join(parts))

            # Log a WARNING when the upstream provider truncated the response
            # due to reaching its max_tokens (LP-0MS4C6E2L004HLLZ).
            if finish_reason == "length":
                _parts = ["Response truncated: finish_reason=length"]
                if session_id:
                    _parts.append(f"session={session_id}")
                if model:
                    _parts.append(f"model={model}")
                if entry:
                    _parts.append(f"entry={entry}")
                if isinstance(usage, dict):
                    ct = usage.get("completion_tokens")
                    if ct is not None:
                        _parts.append(f"completion_tokens={ct}")
                srv.logger.warning(" ".join(_parts))
    except Exception:
        pass


# ===================================================================
# Upstream request header normalization
# ===================================================================

_HOP_BY_HOP_REQUEST_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "expect",
    "proxy-connection",
}


def normalize_upstream_request_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Normalize inbound headers before proxying to upstream/local backends.

    Removes hop-by-hop transport headers that can produce malformed upstream
    requests (especially when forwarding from one HTTP connection to another).
    Also strips headers referenced by the Connection header token list.
    """
    if not headers:
        return {}

    connection_tokens: set[str] = set()
    for k, v in headers.items():
        if str(k).lower() == "connection":
            try:
                connection_tokens.update(
                    token.strip().lower()
                    for token in str(v).split(",")
                    if token and token.strip()
                )
            except Exception:
                pass

    out: dict[str, str] = {}
    for k, v in headers.items():
        lk = str(k).lower()
        if lk in ("host", "content-length"):
            continue
        if lk in _HOP_BY_HOP_REQUEST_HEADERS:
            continue
        if lk in connection_tokens:
            continue
        out[str(k)] = str(v)

    return out


# ===================================================================
# Backend retry wrappers
# ===================================================================

def _call_with_backend_retries(*args, **kwargs):
    """Wrapper around _call_with_backend_retries to support monkey-patching.

    Accesses via _srv() so that tests can monkeypatch server-level
    references (back-compat with test patterns).
    """
    return _srv()._call_with_backend_retries(*args, **kwargs)


def _call_with_empty_retry(*args, **kwargs):
    """Wrapper around _call_with_empty_retry to support monkey-patching.

    Accesses via _srv() so that tests can monkeypatch server-level
    references (back-compat with test patterns).
    """
    return _srv()._call_with_empty_retry(*args, **kwargs)


# ===================================================================
# Error response builders
# ===================================================================

def _build_backend_error_response(
    srv,
    path: str,
    session_id: str | None,
    session_created: bool,
    is_delta_request: bool,
    session_fallback_reason: str | None,
    retry_after: int | None = None,
    local_dispatch_reason: str | None = None,
) -> JSONResponse:
    """Build a 503 error response with session information headers.

    Used by both streaming and non-streaming paths in proxy_to_local
    when the backend is unavailable or returns an error.

    *local_dispatch_reason* names why local released the dispatch when that
    reason says nothing about local's health (LP-0MVWFKESK0005G61). It is
    stamped twice — as ``X-Local-Dispatch-Reason`` on the wire and as an
    in-process attribute on the response object — so the fallback loop can
    defer this one request instead of quarantining the whole local entry, and
    a header lost in transit cannot silently re-enable that quarantine. The
    default (``None``) emits nothing, leaving every other backend error
    byte-identical.
    """
    if retry_after is None:
        from proxy.backend_health import _self_heal_retry_after_seconds
        retry_after = _self_heal_retry_after_seconds()

    if local_dispatch_reason:
        from proxy.admission_reserve import (
            HEADER_LOCAL_DISPATCH_REASON,
            LOCAL_DISPATCH_REASON_ATTR,
        )

    headers = {
        "Retry-After": str(retry_after),
        "Cache-Control": "no-store",
    }
    if local_dispatch_reason:
        headers[HEADER_LOCAL_DISPATCH_REASON] = local_dispatch_reason
    if session_id:
        headers["X-Session-Id"] = session_id
        headers["X-Session-Created"] = "true" if session_created else "false"
        headers["X-Session-Delta"] = "true" if is_delta_request else "false"
        if session_fallback_reason:
            headers["X-Session-Fallback-Reason"] = session_fallback_reason

    payload = {
        "error": {
            "type": "backend_error",
            "code": "backend_error",
            "message": "Backend unavailable, please retry later",
        },
        "status": 503,
        "path": f"/{path}",
        "retry_after": retry_after,
    }
    response = JSONResponse(status_code=503, content=payload, headers=headers)
    if local_dispatch_reason:
        try:
            setattr(response, LOCAL_DISPATCH_REASON_ATTR, local_dispatch_reason)
        except Exception:  # pragma: no cover - response stand-ins
            pass
    return response


def _build_backend_unavailable_response(
    srv, path: str
) -> JSONResponse:
    """Build a 503 response for backend_unavailable state.

    Called before any session processing has happened, so no session
    headers are included.
    """
    from proxy.backend_health import _self_heal_retry_after_seconds
    from proxy.metrics import record_http_error

    retry_after = _self_heal_retry_after_seconds()
    # Backend not ready or process missing — record 5xx with reason "backend_unavailable"
    record_http_error("v1/chat/completions", "5xx", "backend_unavailable")

    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "type": "backend_unavailable",
                "code": "backend_unavailable",
                "message": "Backend is not available, please retry later",
            },
            "status": 503,
            "path": f"/{path.lstrip('/')}",
            "retry_after": retry_after,
        },
        headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
    )


def _build_slot_exhaustion_response(
    server_config: dict, srv, total_slots: int
) -> JSONResponse:
    """Build a 503 response when all llama-server slots are busy."""
    from proxy.metrics import record_http_error

    retry_after = int(
        server_config.get("slot_unavailable_retry_after", 5) or 5
    )
    # All llama-server slots busy — record 5xx with reason "slot_exhaustion"
    record_http_error("v1/chat/completions", "5xx", "slot_exhaustion")
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "type": "server_busy",
                "code": "no_slots_available",
                "message": f"Model server busy: 0/{total_slots} slots available. Please retry later.",
            },
            "status": 503,
            "retry_after": retry_after,
            "total_slots": total_slots,
            "available_slots": 0,
        },
        headers={
            "Retry-After": str(retry_after),
            "Cache-Control": "no-store",
        },
    )


# ===================================================================
# Concurrency helpers
# ===================================================================

async def _decrement_active_queries(srv) -> None:
    """Safely decrement the active queries counter."""
    try:
        async with srv.active_queries_lock:
            srv.active_queries = max(0, srv.active_queries - 1)
    except Exception:
        pass


async def _increment_active_queries(srv) -> None:
    """Safely increment the active queries counter."""
    try:
        async with srv.active_queries_lock:
            srv.active_queries += 1
    except Exception:
        pass


async def _increment_per_model_query(srv, model_name: str | None) -> None:
    """Increment per-model active query counter.

    When *model_name* is ``None`` or empty, this is a no-op.
    """
    if not model_name:
        return
    try:
        async with srv.per_model_queries_lock:
            srv.per_model_queries[model_name] = srv.per_model_queries.get(model_name, 0) + 1
    except AttributeError as exc:
        # Gracefully handle missing server attributes (e.g., in tests)
        import proxy.server as _s
        _s.logger.debug("per_model_query_lock not available: %s", exc)
    except Exception:
        pass


async def _decrement_per_model_query(srv, model_name: str | None) -> None:
    """Decrement per-model active query counter.

    When *model_name* is ``None`` or empty, this is a no-op.
    The counter is clamped to a minimum of 0.
    """
    if not model_name:
        return
    try:
        async with srv.per_model_queries_lock:
            current = srv.per_model_queries.get(model_name, 0)
            if current > 0:
                srv.per_model_queries[model_name] = current - 1
            else:
                srv.per_model_queries[model_name] = 0
    except Exception:
        pass


async def _get_per_model_queries(srv) -> dict[str, int]:
    """Return a snapshot of per-model query counts."""
    try:
        async with srv.per_model_queries_lock:
            return dict(srv.per_model_queries)
    except Exception:
        return {}


def _apply_queue_wait_to_timeout(
    request_timeout: httpx.Timeout,
    queue_wait_seconds: float,
) -> httpx.Timeout:
    """Reduce the adaptive timeout by the elapsed contention-queue wait.

    Q2=a (LP-0MSORQVK50012Q4D): the queued wait subtracts from the
    client-visible adaptive timeout budget, so total (wait + serve) stays
    within ``llama_adaptive_timeout_*``. Floors at 1s so a near-cap wait still
    leaves a minimal serve window.
    """
    try:
        base = float(request_timeout.connect)
    except Exception:
        return request_timeout
    reduced = max(1.0, base - max(0.0, float(queue_wait_seconds)))
    return httpx.Timeout(reduced)


def _get_lease_timeout_seconds(srv) -> float:
    """Return the configured lease timeout in seconds (default 180)."""
    try:
        server_cfg = srv.config.get("server", {})
        return float(
            server_cfg.get("local_dispatch_lease_timeout_seconds", 60) or 60
        )
    except Exception:
        return 60.0


def _get_chunk_refresh_buffer_seconds(srv) -> float:
    """Return the chunk-refresh safety buffer in seconds (default 30).

    Applied to non-explicit (anonymous) sessions: each data-chunk arrival
    on an active stream pushes ``expires_at`` out to ``now + buffer`` so a
    15s base lease cannot orphan-clean a stream mid-generation when gaps
    between chunks exceed the base (LP-0MSUO6HLX0089MNQ). Explicit sessions
    already refresh on chunks with the full lease timeout; anonymous
    sessions get this dedicated buffer so the refresh is generous without
    depending on the (short) base lease.
    """
    try:
        server_cfg = srv.config.get("server", {})
        return float(
            server_cfg.get(
                "local_dispatch_lease_chunk_refresh_buffer_seconds", 30
            )
            or 30
        )
    except Exception:
        return 30.0


def _get_adaptive_lease_timeout_seconds(
    srv,
    body_json: dict | None = None,
) -> float:
    """Return an adaptive lease timeout based on estimated prompt tokens.

    For large-context requests, the base lease timeout (default 180s) may
    be insufficient to cover the cache prefill phase where no data chunks
    arrive to refresh the lease. This function extends the lease timeout
    based on estimated prompt tokens using the same per-token multiplier
    as the request timeout computation.

    Formula:
        adaptive_timeout = min(base_timeout + tokens * per_token_secs, max_lease)

    When *body_json* is not provided or the adaptive timeout is not enabled,
    the base lease timeout is returned unchanged (LP-0MRDUQ9QC003LDDP).
    """
    base_timeout = _get_lease_timeout_seconds(srv)

    if body_json is None:
        return base_timeout

    try:
        from proxy.lifecycle import _estimate_prompt_tokens

        server_cfg = srv.config.get("server", {})
        per_token_seconds = float(
            server_cfg.get(
                "local_dispatch_lease_per_token_seconds",
                server_cfg.get("llama_adaptive_timeout_per_token_seconds", 0.015),
            )
        )
        max_lease = float(
            server_cfg.get("local_dispatch_lease_max_seconds", 1500)
        )
        estimated_tokens = _estimate_prompt_tokens(body_json)
        adaptive = base_timeout + (estimated_tokens * per_token_seconds)
        return min(adaptive, max_lease)
    except Exception:
        return base_timeout


def _get_prefill_lease_config(srv) -> tuple[float, float]:
    """Return the prefill-progress lease config ``(poll_seconds, buffer_seconds)``.

    - *poll_seconds* — cadence (seconds) at which the proxy polls llama-server
      for observed prefill progress during the prefill phase of an explicit-
      session request. ``0`` disables progress-based extension entirely.
    - *buffer_seconds* — safety buffer added to ``expires_at`` after each
      observed progress advance. Must comfortably exceed the dispatch
      cleanup-loop cadence (~10s) so a refresh cannot lose to cleanup.

    Defaults: (10, 30). (LP-0MSE05J53004C6EL)
    """
    try:
        server_cfg = srv.config.get("server", {})
        raw_poll = server_cfg.get("local_dispatch_lease_prefill_poll_seconds", 10)
        poll_seconds = float(raw_poll) if raw_poll is not None else 10.0
        raw_buffer = server_cfg.get("local_dispatch_lease_prefill_buffer_seconds", 30)
        buffer_seconds = float(raw_buffer) if raw_buffer is not None else 30.0
        return poll_seconds, buffer_seconds
    except Exception:
        return 10.0, 30.0


def _get_dispatch_cleanup_interval_seconds(srv) -> float:
    """Return the local-dispatch cleanup sweep interval in seconds (default 10).

    LP-0MXQ2SNLK007S65X AC1: ``_dispatch_cleanup_loop`` sleeps for this
    interval between sweeps. A positive floor keeps a misconfigured ``0`` from
    turning the sweep into a busy loop. Never raises.
    """
    try:
        server_cfg = srv.config.get("server", {})
        raw = server_cfg.get("local_dispatch_cleanup_interval_seconds", 10)
        value = float(raw) if raw is not None else 10.0
    except Exception:
        return 10.0
    if not math.isfinite(value) or value <= 0:
        return 10.0
    return max(0.1, value)


def _get_streaming_reconcile_seconds(srv) -> float:
    """Return the no-live-token reconciliation threshold (<= 30 s, AC1).

    LP-0MXQ2SNLK007S65X: one configured sweep interval, capped at 30 s so a
    longer sweep interval cannot delay the reconciliation past the bounded
    ``<= 30 s`` window the item requires.
    """
    return min(_get_dispatch_cleanup_interval_seconds(srv), 30.0)


def _get_no_progress_timeout_seconds(srv) -> float:
    """Return the no-progress watchdog timeout in seconds (default 180).

    When a dispatch record has ``active=True`` but has had no observed
    progress advance or first-byte arrival for this duration, the watchdog
    treats it as a no-progress wedge and releases the lease (LP-0MUCEFB8E003YVFF).
    Returns 0 to disable the watchdog entirely.
    """
    try:
        server_cfg = srv.config.get("server", {})
        raw = server_cfg.get("local_dispatch_no_progress_timeout_seconds", 180)
        return float(raw) if raw is not None else 180.0
    except Exception:
        return 180.0


def _get_max_prefill_seconds(srv) -> float:
    """Return the max prefill lifetime in seconds (default 900).

    A hard ceiling on how long any single dispatch record may remain active
    from its ``started_at`` timestamp. Exceeding this ceiling always releases
    the lease regardless of observed progress (LP-0MUCEFB8E003YVFF).
    Returns 0 to disable the ceiling entirely.
    """
    try:
        server_cfg = srv.config.get("server", {})
        raw = server_cfg.get("local_dispatch_max_prefill_seconds", 900)
        return float(raw) if raw is not None else 900.0
    except Exception:
        return 900.0


def _get_prefill_eta_factor(srv) -> float:
    """Return the runaway-prefill ETA factor (default 2.0).

    A prefill whose elapsed time exceeds ``eta_prefill_s * factor`` is a
    runaway: the prompt is taking more than the priced prefill duration by a
    wide margin. Such a record is released early with the distinct reason
    ``prefill_eta_exceeded`` instead of waiting out the full hard deadline
    (LP-0MW8VOKB9002W2C1 AC4, parent AC14).

    ``eta_prefill_s`` is the contended prefill estimate captured at admission
    by ``_dispatch_evidence``. A value <= 0 or a missing estimate disables the
    ETA bound for that record — the ceiling and no-progress watchdog still
    bound it. Returns 0 to disable the ETA bound entirely.
    """
    try:
        server_cfg = srv.config.get("server", {})
        raw = server_cfg.get("local_prefill_eta_factor", 2.0)
        return float(raw) if raw is not None else 2.0
    except Exception:
        return 2.0


def _get_queue_wait_budget_seconds(srv) -> float:
    """Return the not-started queue-wait budget in seconds (default 45).

    Being queued behind another session's prefill is a wait, not a failure
    (LP-0MX91FB4U003EV5J). While a dispatch's backend task has not started, the
    prefill attrition cuts are suppressed and the dispatch is held for at most
    this budget; expiry releases it with the distinct reason
    ``prefill_queue_wait_exceeded``. ``0`` (or any malformed/non-positive
    value) **disables the gate** and restores the pre-change decision exactly —
    the kill switch AC4 requires.

    The shipped value (45 s) sits above ``contention_queue_max_wait_seconds``
    (30 s) and below ``local_prefill_deadline_seconds`` (180 s shipped / 90 s
    documented) so it is the bound that fires for a queued dispatch, never a
    prefill cut (LP-0MX91ERJL0002ER9 § 6).
    """
    try:
        server_cfg = srv.config.get("server", {})
        raw = server_cfg.get("local_dispatch_queue_wait_budget_seconds", 45)
        value = float(raw)
    except (AttributeError, TypeError, ValueError):
        return 0.0
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    return value


def _get_first_byte_timeout_seconds(srv, request=None) -> float:
    """Return the initial first-byte wait ceiling in seconds (default 840).

    Bounds how long a local dispatch may wait for its first data chunk before
    the proxy aborts server-side with a retryable 503 (LP-0MUCEFB8E003YVFF).
    The default is deliberately STRICTLY BELOW the client's 900-second
    queue-timeout deadline, so the proxy always responds before the client
    gives up — the legacy default of ``local_dispatch_max_prefill_seconds``
    (900) raced the client exactly (``dispatch_first_byte_timeout ...
    ceiling=900s``, LP-0MU1S617L002Q9PR AC1). The lifetime wedge bound
    (``local_dispatch_max_prefill_seconds``) is unchanged. Returns 0 to
    disable the first-byte ceiling entirely.

    The effective ceiling is the tighter of this value and
    :func:`_get_prefill_deadline_seconds` — the prefill deadline
    (LP-0MVIQ0G2M0006QF6) is a *safety detour* deliberately set well below
    the wedge bound so a stalled local prefill becomes a fast remote answer
    instead of a multi-minute hang.

    *request* is optional and only matters for a last-resort dispatch
    (LP-0MVWAMY8M001KE4W): such a dispatch was admitted past the normal
    deadline on purpose, so its size-scaled deadline is used instead.
    """
    try:
        server_cfg = srv.config.get("server", {})
        raw = server_cfg.get("local_dispatch_first_byte_timeout_seconds", 840)
        ceiling = float(raw) if raw is not None else 840.0
    except Exception:
        ceiling = 840.0
    deadline = _get_prefill_deadline_seconds(srv, request)
    if deadline > 0:
        # Tighten toward the deadline; a zero wedge bound means "no ceiling".
        return deadline if ceiling <= 0 else min(ceiling, deadline)
    return ceiling


#: Request attribute carrying an accepted last-resort local admission
#: (LP-0MVWAMY8M001KE4W), stamped by :func:`proxy.provider._evaluate_last_resort_admission`.
#: Mirrors ``proxy.provider.LOCAL_LAST_RESORT_ATTR`` (kept as a literal in
#: both modules: neither may take a module-level import of the other).
LOCAL_LAST_RESORT_ATTR = "_local_last_resort_admission"


def _last_resort_deadline_seconds(request) -> float:
    """Return the size-scaled deadline of an accepted last-resort dispatch.

    ``0.0`` for every ordinary dispatch (the request carries no last-resort
    admission), so the documented ``local_prefill_deadline_seconds`` behaviour
    is unchanged byte-for-byte. Never raises.
    """
    try:
        decision = getattr(request, LOCAL_LAST_RESORT_ATTR, None)
        if not isinstance(decision, dict):
            return 0.0
        value = float(decision.get("deadline_s") or 0.0)
    except Exception:
        return 0.0
    return value if value > 0 else 0.0


def _get_prefill_deadline_seconds(srv, request=None) -> float:
    """Return the prefill deadline in seconds; 0 disables.

    The fallback used when the key is absent is
    :data:`proxy.prefill_eta.DEFAULT_PREFILL_DEADLINE_SECONDS` — one module-level
    constant shared with the documented default, so the two cannot disagree
    (LP-0MW1V0LPM000QLUC).

    A hard backstop *independent of ETA-estimator quality*
    (LP-0MVIQ0G2M0006QF6 AC3): if a local dispatch has produced no first byte
    by this deadline, the pending upstream request is cancelled and the local
    dispatch aborts with the existing retryable 503, so the chain falls
    through to the next provider instead of leaving the client on a silent
    socket for minutes (baseline: 48 local dispatches >120 s, max 592 s).

    It is deliberately set well ABOVE the admission budget
    (``contention_queue_max_wait_seconds``, 60 s) so a request legitimately
    admitted inside its budget is never cut off, and strictly BELOW
    ``local_dispatch_first_byte_timeout_seconds`` (840 s) so it is the bound
    that actually fires. Precedence: the prefill deadline wins over the wedge
    bound; both are bounded by ``local_dispatch_max_prefill_seconds``.

    *request* is optional and only matters for a last-resort dispatch
    (LP-0MVWAMY8M001KE4W): such a dispatch was admitted past this deadline on
    purpose, so its own size-scaled ``local_last_resort_deadline_seconds`` is
    used instead — never a smaller value — and a disabled (0) normal deadline
    no longer means "unbounded" for it.
    """
    from proxy.prefill_eta import DEFAULT_PREFILL_DEADLINE_SECONDS

    fallback = float(DEFAULT_PREFILL_DEADLINE_SECONDS)
    try:
        server_cfg = srv.config.get("server", {})
        raw = server_cfg.get("local_prefill_deadline_seconds", fallback)
        base = float(raw) if raw is not None else fallback
    except Exception:
        base = fallback
    override = _last_resort_deadline_seconds(request)
    if override <= 0:
        return base
    return override if base <= 0 else max(base, override)


#: Release/eviction reason for the no-first-byte hold cap
#: (LP-0MVOJ6KAW004EBV0 AC1). Mirrors
#: ``proxy.admission_events.EVICTION_NO_FIRST_BYTE_HOLD_CAP``.
NO_FIRST_BYTE_HOLD_CAP_REASON = "no_first_byte_hold_cap"


def _get_no_first_byte_hold_seconds(srv) -> float:
    """Return the no-first-byte prefill hold cap in seconds (0 disables).

    LP-0MVOJ6KAW004EBV0 AC1: bounds the *total* time a dispatch record may
    hold the local gate before its first byte, regardless of which extension
    signal (numeric progress, slot liveness, in-flight) would otherwise renew
    it. The bound sits at or above ``local_prefill_deadline_seconds`` so it
    cannot fire before the deadline's own cancellation.

    Default (knob absent): ``local_prefill_deadline_seconds`` +
    ``local_dispatch_lease_prefill_buffer_seconds`` (180 + 30 = 210 s at the
    shipped config). A disabled prefill deadline (<= 0) disables the derived
    bound too. An explicit positive value overrides the derivation; ``0``
    (or any non-positive/non-finite value) disables the cap, restoring the
    pre-change unbounded extension (rollback).
    """
    server_cfg = _server_config_of(srv)
    raw = server_cfg.get("local_dispatch_no_first_byte_hold_seconds")
    if raw is not None:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = None
        if value is not None:
            if not math.isfinite(value) or value <= 0:
                return 0.0
            return value
    try:
        _, buffer_seconds = _get_prefill_lease_config(srv)
        deadline = _get_prefill_deadline_seconds(srv)
    except Exception:
        return 0.0
    if deadline <= 0:
        return 0.0
    return deadline + max(0.0, buffer_seconds)


def _get_fairness_yield_holdoff_seconds(srv) -> float:
    """Return the same-session fairness-yield hold-off in seconds (0 disables).

    LP-0MVOJ6KAW004EBV0 AC2: when a session that already delivered a first
    byte is re-acquiring the local gate between turns while other sessions
    are queued in the contention queue, it yields the slot and may not
    re-acquire for this hold-off window (so the waiter it woke wins the slot
    first). ``0`` disables the fairness yield entirely, restoring the
    pre-change unconditional same-session re-acquisition (rollback).
    """
    raw = _server_config_of(srv).get(
        "local_dispatch_fairness_yield_holdoff_seconds", 2.0
    )
    try:
        value = float(raw) if raw is not None else 2.0
    except (TypeError, ValueError):
        return 2.0
    if not math.isfinite(value) or value <= 0:
        return 0.0
    return value


def _get_contention_queue_lease_grace_seconds(srv) -> float:
    """Return ``server.contention_queue_lease_grace_seconds`` (default 300)."""
    raw = _server_config_of(srv).get(
        "contention_queue_lease_grace_seconds", 300
    )
    try:
        value = float(raw) if raw is not None else 300.0
    except (TypeError, ValueError):
        return 300.0
    if not math.isfinite(value) or value <= 0:
        return 0.0
    return value


# ===================================================================
# Post-deadline prefill-thrash cooldown (LP-0MVKUKFHH005UDWL)
# ===================================================================
#
# Root cause 3 of 3 of the 2026-10-23 wedged prefill incident
# (LP-0MVKN9IRP003XJH6): after ``prefill_deadline_exceeded`` cancels a local
# dispatch, the client re-dispatched the *identical* prompt and burned the
# whole prefill again — 41 local POSTs in the incident hour (35 inside
# 02:00-03:00) re-prefilling near-duplicates of the same 28k-124k-token
# prompts (93,038 x2, 93,006 x3, …) with zero tokens delivered.
#
# The cooldown is a per-session, in-process window armed by router.py when
# the prefill deadline fires. While it is armed, local dispatch is refused for
# that session before any local resource is acquired — provider.py's chain gate
# skips local and the acquisition choke points refuse it — so the request
# reaches the next provider immediately instead of re-prefilling. Both sites
# log ``routing_skip_local reason=prefill_thrash_cooldown`` (the choke points
# add ``entry=router_dispatch`` / ``entry=lease_acquire``; the choke-point
# half of the gate is LP-0MVSAMN14001DMTY AC2).
# Other sessions are untouched. The window is cleared on expiry (lazy prune)
# and on a successful local first byte, and ``0`` disables it (documented
# rollback).

DEFAULT_PREFILL_THRASH_COOLDOWN_SECONDS = 120.0
"""Default post-deadline cooldown for a thrashing session (2 minutes).

Was 600 s. Reduced to 120 s on 2026-10-31 (LP-0MVWC8JCG007GAPW, operator
option B) because the measured-cache early abort (LP-0MVR7IN0O000DPXN) fires
~0.1 s into a dispatch and then armed this *client-visible* quarantine: a
6000x asymmetry that became a ten-minute outage for every pin-local
(``local-preferred``) session, which by contract receives
``429 Local admission refused`` instead of a remote fallback. Two minutes
still spans two client retry intervals, so the retry storm this window exists
to suppress stays suppressed while a pinned session recovers without operator
help. This is an interim value: the benefit gate in LP-0MVWBD91Z004U135 stops
the abort firing for prompts that fit the budget, after which this should be
re-tuned upward rather than left at 120 by default.

A missing or malformed config value falls back to this constant, so it must
agree with ``server.local_prefill_thrash_cooldown_seconds`` in
``proxy/config.yaml`` (pinned by
``proxy/tests/test_prefill_thrash_cooldown_default.py``).
"""

DEFAULT_PREFILL_THRASH_RECOVERY_FRACTION = 0.9
"""Share of the cancelled prompt a success must reach to clear the window.

A successful local dispatch clears a session's post-deadline cooldown only
when it prefilled at least this fraction of the prompt that armed the window
(LP-0MVQITN6P008DPLB). The window is cleared to restore local service once the
failing case demonstrably works again — not because some *unrelated*, much
smaller dispatch happened to succeed. Measured 2026-10-26 09:06→2026-10-27
09:06: 89 of 114 ``prefill_deadline`` evictions were repeats inside 33
``(session, prompt)`` clusters, re-admitted because a ~1.5 s warm dispatch had
cleared the window the large doomed prompt had just armed (e.g. session
``01a178bd…`` cancelled at 15:25:57, 15:28:05 and 15:30:20 on the same
46,134-token prompt, against a 600 s cooldown).

``0`` restores the pre-fix clear-on-any-success rule (documented rollback).
"""

#: ``(session id, prompt fingerprint)`` → monotonic deadline.
#:
#: The window is keyed by **(session, prompt fingerprint)**, not by session
#: alone (LP-0MVT2KSXY002O75C, parent LP-0MVRMI5HK00558TB AC2). A session-wide
#: veto armed by one doomed 60 k prompt also refused the next, unrelated (and
#: usually much smaller) prompt for a full 600 s: measured 2026-10-24 20:00 →
#: 2026-10-25 07:00, 916 ``routing_skip_local reason=prefill_thrash_cooldown``
#: skips across 46 sessions, 241 of them for 21 ``herdr-*`` sessions and 336
#: where the proxy's own nearest status poll reported the GPU free.
#:
#: The fingerprint is the empty string for a *session-wide* window — what a
#: caller with no usable fingerprint arms, and what every gate consults as a
#: fallback, so a site that cannot fingerprint a request fails open to the
#: pre-fix behaviour instead of silently losing the gate (see
#: :func:`_prefill_thrash_fingerprint`).
#:
#: In-process by design: a proxy restart resets the routing state, exactly
#: like the dispatch leases it guards.
_prefill_thrash_cooldowns: dict[tuple[str, str], float] = {}

#: ``(session id, prompt fingerprint)`` → prompt size (tokens) that armed the
#: window. Recorded so the clear path can compare a success against the case
#: that failed; an absent entry (unknown size) keeps the fail-open
#: clear-on-any-success path.
_prefill_thrash_cancel_tokens: dict[tuple[str, str], int] = {}

#: Length of the prompt fingerprint prefix (hex chars). Bounded so the key
#: cannot grow with the prompt: a 32-char SHA-256 prefix keeps collision risk
#: negligible while staying readable in a log line.
_PREFILL_THRASH_FINGERPRINT_HEX_CHARS = 32


def _prefill_thrash_turn_messages(messages: list) -> list:
    """Return the messages of the *current turn* (the ones being prefilled).

    The arming site and the gate site hold different bodies for the same
    request (LP-0MVSAMN14001DMTY AC2): when session delta routing is active,
    ``_handle_session`` rewrites ``body_json["messages"]`` to the delta it is
    about to prefill, so ``router.py`` arms the window from the *delta* while
    ``provider.py``'s chain gate fingerprints the *original* client body it
    parsed. Fingerprinting the whole list therefore produced two different
    digests for one request and the window never matched — the same
    non-engagement, one level down (the 2026-10-26 incident logged **zero**
    ``routing_skip_local reason=prefill_thrash_cooldown`` lines for the
    affected session across four successive local dispatches).

    The delta is always a *trailing suffix* of the original list (the client
    appends the new turn), so fingerprinting everything after the last
    assistant message yields the same digest for both bodies while staying a
    prompt-scoped identity: a different turn (different content, order or
    tools) still yields a different digest. A body with no assistant message
    (a first turn, or the delta itself) keeps the whole list, which is also
    what makes the two bodies agree.
    """
    if not isinstance(messages, list):
        return []
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, Mapping) and message.get("role") == "assistant":
            turn = messages[index + 1:]
            # A trailing assistant message (no new turn) keeps the whole list
            # rather than fingerprinting "nothing".
            return turn or messages
    return messages


def _prefill_thrash_fingerprint(body_json) -> str | None:
    """Return a stable, bounded fingerprint of the request's prompt.

    Used to scope the post-deadline prefill-thrash cooldown to the prompt that
    actually failed (LP-0MVT2KSXY002O75C). Derived only from ``messages`` —
    the part that determines what gets prefilled — with sorted keys and
    compact separators so the same payload always yields the same digest and
    message order is significant.

    The digest covers the **current turn** (:func:`_prefill_thrash_turn_messages`)
    rather than the whole message list, so the router's post-session delta
    body and ``provider.py``'s original client body fingerprint identically
    for the same request (LP-0MVSAMN14001DMTY AC2).

    Fail-open: returns ``None`` when the payload carries no usable messages
    (streaming bookkeeping-only bodies, malformed JSON, a non-list
    ``messages``). Callers then fall back to the session-wide window, so a
    site that cannot fingerprint never stops engaging the gate.

    Cost: one ``json.dumps`` + one ``sha256`` over the current turn, at the
    arming site (once per abandoned dispatch) and the gate site (once per
    local candidate). No body re-read: the router and
    ``proxy_with_fallback`` already hold the parsed payload.
    """
    if not isinstance(body_json, Mapping):
        return None
    messages = body_json.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    turn = _prefill_thrash_turn_messages(messages)
    if not turn:
        return None
    try:
        canonical = json.dumps(
            turn,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
    except Exception:
        return None
    try:
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    except Exception:
        return None
    return digest[:_PREFILL_THRASH_FINGERPRINT_HEX_CHARS]


def _prefill_thrash_key(session_id, fingerprint) -> tuple[str, str] | None:
    """Build the cooldown store key (``None`` when there is no session)."""
    if not session_id:
        return None
    return (str(session_id), str(fingerprint or ""))


def _prefill_thrash_keys_for(session_id, fingerprint) -> list[tuple[str, str]]:
    """Keys a gate at ``(session, fingerprint)`` must consult, in order.

    - With a fingerprint: the exact ``(session, fingerprint)`` window, then the
      session-wide (empty-fingerprint) window — the latter is what a caller
      that could not fingerprint *armed*, so it must still be consulted.
    - Without one: every window of the session. A gate that cannot fingerprint
      the request has to assume it might be the failing prompt, which is the
      documented fail-open direction (the gate keeps engaging; it can never
      silently stop refusing).
    """
    if not session_id:
        return []
    sid = str(session_id)
    if not fingerprint:
        return [key for key in _prefill_thrash_cooldowns if key[0] == sid] or [
            (sid, "")
        ]
    return [(sid, str(fingerprint)), (sid, "")]


def _drop_prefill_thrash_session(session_id) -> None:
    """Forget every window (all fingerprints) belonging to *session_id*."""
    if not session_id:
        return
    sid = str(session_id)
    for store in (_prefill_thrash_cooldowns, _prefill_thrash_cancel_tokens):
        for key in [k for k in store if k[0] == sid]:
            store.pop(key, None)


def _prefill_thrash_config_section(config) -> Mapping:
    """Return the ``server`` config section of *config* (flat configs too)."""
    if not isinstance(config, Mapping):
        return {}
    server = config.get("server")
    if isinstance(server, Mapping):
        return server
    return config


def _get_prefill_thrash_cooldown_seconds(config) -> float:
    """Return the post-deadline cooldown in seconds (default 120; 0 disables).

    ``server.local_prefill_thrash_cooldown_seconds`` is the rollback knob: 0
    disables the cooldown entirely (both the arming on a deadline event and
    the routing skip). A missing or malformed value falls back to
    :data:`DEFAULT_PREFILL_THRASH_COOLDOWN_SECONDS` so a config typo cannot
    silently switch the protection off (and cannot silently restore the
    600 s value this default replaced either — see that constant).
    """
    section = _prefill_thrash_config_section(config)
    raw = section.get(
        "local_prefill_thrash_cooldown_seconds",
        DEFAULT_PREFILL_THRASH_COOLDOWN_SECONDS,
    )
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_PREFILL_THRASH_COOLDOWN_SECONDS
    return max(0.0, seconds)


def _get_prefill_thrash_recovery_fraction(config) -> float:
    """Resolve ``server.local_prefill_thrash_recovery_fraction`` (default 0.9).

    Returns the share of the cancelled prompt size a successful local dispatch
    must reach before it may clear the cooldown window. ``0`` (or a
    non-positive / malformed-but-non-zero value) disables the gate, restoring
    the pre-fix clear-on-any-success behaviour; a malformed *string* falls back
    to the default so a config typo cannot silently switch the protection off.
    A value above 1.0 is clamped to 1.0 — anything higher would make recovery
    impossible and strand the session off local forever.
    """
    section = _prefill_thrash_config_section(config)
    raw = section.get(
        "local_prefill_thrash_recovery_fraction",
        DEFAULT_PREFILL_THRASH_RECOVERY_FRACTION,
    )
    try:
        fraction = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_PREFILL_THRASH_RECOVERY_FRACTION
    if fraction <= 0.0:
        return 0.0
    return min(1.0, fraction)


def _record_prefill_thrash_cooldown(
    session_id, config, now=None, tokens=None, fingerprint=None, reason=None
) -> float:
    """Arm (or re-arm) a cooldown window; return its monotonic deadline.

    Called by router.py when ``prefill_deadline_exceeded`` (or the measured
    cache-deficit early abort) cancels a local dispatch. Returns the monotonic
    deadline, or 0 when the cooldown is disabled or no session id is known (a
    cooldown needs a session to scope to — an anonymous one-shot request has
    nothing to suppress).

    *fingerprint* scopes the window to the prompt that failed
    (:func:`_prefill_thrash_fingerprint`, LP-0MVT2KSXY002O75C). Only that
    prompt is then refused; an unrelated prompt from the same session is
    admitted. ``None`` keeps the pre-fix **session-wide** window, which is the
    documented fail-open behaviour when the arming site cannot fingerprint
    the payload.

    *tokens* is the prompt size that failed. It is recorded so a later success
    can be compared against it (see
    :func:`_clear_prefill_thrash_cooldown`); when it is absent or not a
    positive integer the window is still armed, but the clear path falls back
    to the fail-open clear-on-any-success behaviour.

    *reason* names the arming cause with a canonical routing token
    (``prefill_thrash_cooldown`` for the deadline, ``measured_cache_deficit``
    for the early abort). It is passed to the local-route starvation detector
    (LP-0MVWFKIVO007EGDU AC11) so a sustained armed window is attributable from
    one log line; it never changes the window the caller gets back.
    """
    if not session_id:
        return 0.0
    seconds = _get_prefill_thrash_cooldown_seconds(config)
    if seconds <= 0:
        _drop_prefill_thrash_session(session_id)
        return 0.0
    key = _prefill_thrash_key(session_id, fingerprint)
    if key is None:  # pragma: no cover - guarded by the session check above
        return 0.0
    _now = time.monotonic() if now is None else now
    deadline = _now + seconds
    _prefill_thrash_cooldowns[key] = deadline
    try:
        size = int(tokens or 0)
    except (TypeError, ValueError):
        size = 0
    if size > 0:
        _prefill_thrash_cancel_tokens[key] = size
    else:
        _prefill_thrash_cancel_tokens.pop(key, None)
    if reason:
        try:
            from proxy.local_route_starvation import record_local_route_arm

            # ``_now`` is the same monotonic clock the detector measures its
            # window on, so the arm lands at the instant the window was armed.
            record_local_route_arm(reason, seconds, now=_now, config=config)
        except Exception:  # pragma: no cover - observability only
            pass
    return deadline


def _prefill_thrash_cooldown_remaining(
    session_id, config=None, now=None, fingerprint=None
) -> float:
    """Return the seconds left in a cooldown window (0 when clear).

    Consults the ``(session, fingerprint)`` window when *fingerprint* is
    known, and always the session-wide window as the fail-open fallback, so a
    gate site that cannot fingerprint a request still refuses what might be
    the failing prompt (LP-0MVT2KSXY002O75C).

    Expired windows are pruned here, so expiry needs no timer. A live config
    flip to 0 also clears the session's windows (documented rollback).
    """
    keys = _prefill_thrash_keys_for(session_id, fingerprint)
    if not keys:
        return 0.0
    if config is not None and _get_prefill_thrash_cooldown_seconds(config) <= 0:
        _drop_prefill_thrash_session(session_id)
        return 0.0
    _now = time.monotonic() if now is None else now
    remaining = 0.0
    for key in keys:
        deadline = _prefill_thrash_cooldowns.get(key)
        if deadline is None:
            continue
        left = deadline - _now
        if left <= 0:
            # Expired: prune the window (and its armed size) lazily.
            _prefill_thrash_cooldowns.pop(key, None)
            _prefill_thrash_cancel_tokens.pop(key, None)
            continue
        if left > remaining:
            remaining = left
    return remaining


def _clear_prefill_thrash_cooldown(
    session_id, tokens=None, config=None, fingerprint=None
) -> bool:
    """Clear a cooldown window; return True when one was armed.

    Called by router.py on a successful local first byte. A healthy dispatch
    proves prefill works for this session again — but only for *that* size.
    When the window was armed by a large prompt that the deadline cancelled, a
    much smaller success is no evidence that the large prompt works now, and
    clearing on it re-admits the doomed dispatch (LP-0MVQITN6P008DPLB).

    The window is therefore cleared only when the successful dispatch prefilled
    at least ``local_prefill_thrash_recovery_fraction`` (default 0.9) of the
    size that armed it. Fail-open: when the armed size or the succeeding size
    is unknown, or the fraction is 0, the pre-fix clear-on-any-success
    behaviour is preserved rather than guessed at.

    *fingerprint* scopes the clear to the prompt that just succeeded
    (LP-0MVT2KSXY002O75C): a comparable success on prompt P must not release
    the window armed by prompt Q. When *fingerprint* is ``None`` the call is
    treated as "the caller cannot tell which prompt succeeded" and every
    window of the session is evaluated (pre-fix behaviour, fail-open).
    """
    if not session_id:
        return False
    if fingerprint:
        keys = _prefill_thrash_keys_for(session_id, fingerprint)
    else:
        sid = str(session_id)
        keys = [key for key in _prefill_thrash_cooldowns if key[0] == sid]
    if not keys:
        return False
    fraction = _get_prefill_thrash_recovery_fraction(config)
    cleared = False
    try:
        succeeded = int(tokens) if tokens is not None else 0
    except (TypeError, ValueError):
        succeeded = 0
    for key in keys:
        armed = _prefill_thrash_cancel_tokens.get(key)
        if fraction > 0.0 and armed:
            if succeeded > 0 and succeeded < armed * fraction:
                # Below the fraction: keep this window armed.
                continue
        _prefill_thrash_cancel_tokens.pop(key, None)
        if _prefill_thrash_cooldowns.pop(key, None) is not None:
            cleared = True
    return cleared


def _gpu_demonstrably_free(now=None, endpoint: str | None = None) -> bool:
    """Return True only when the proxy's own fresh evidence proves the GPU free.

    Evidence used — the same the admission path already reads, no extra poll
    (LP-0MVT2KSXY002O75C AC2):

    1. **No live local dispatch**: no dispatch record is ``active``. A record
       is proxy-owned in-flight work, so its existence blocks the release.
    2. **A fresh ``/slots`` snapshot**: :func:`proxy.residency.get_residency_view`
       reports ``known`` (snapshot present and younger than
       ``RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS``). A stale or missing snapshot
       proves nothing and never releases.
    3. **No processing slot at all** — including a slot the proxy has
       abandoned. While llama-server is still processing anything the GPU is
       genuinely busy, so the window stays armed; that is precisely why AC2
       had to be sequenced after AC1 (LP-0MVRMI5HK00558TB AC1 cancels the
       abandoned upstream stream so the ghost window is short instead of
       lasting the whole prefill).

    Fail-closed by construction: every unknown (no snapshot, no dispatch
    registry, unreadable entry) answers "not free", so the cooldown keeps
    engaging rather than being released on a guess.
    """
    _now = time.monotonic() if now is None else now
    # 1. Live local dispatch records.
    try:
        srv = _srv()
        records = getattr(srv, "local_dispatch_records", None)
        if records is not None:
            for record in records.values():
                if isinstance(record, dict) and record.get("active"):
                    return False
    except Exception:
        return False
    # 2 + 3. Fresh snapshot and nothing processing.
    try:
        from proxy.residency import get_residency_view

        view = get_residency_view(now=_now, endpoint=endpoint)
    except Exception:
        return False
    if not view.known:
        return False
    for slot in view.slots:
        if slot.is_processing:
            return False
    return True


def _release_prefill_thrash_cooldown_on_free_gpu(
    session_id, config=None, now=None, endpoint: str | None = None, fingerprint=None
) -> bool:
    """Release a cooldown window when a fresh snapshot proves the GPU free.

    The second half of AC2 (LP-0MVT2KSXY002O75C): a window armed by one
    abandonment must not veto local routing while the GPU is demonstrably
    free. Measured baseline — 336 of 916 skips happened with the proxy's own
    nearest status poll reporting no live dispatch — is what this removes.

    The release is deliberately **not** a blanket disable: it requires the
    freshness, liveness and ghost evidence of :func:`_gpu_demonstrably_free`,
    so a stale snapshot, a live dispatch or a ghost still processing keeps the
    window armed and the failing prompt refused.

    When the evidence holds, every window of the session (all fingerprints) is
    released: the justification for *all* of them ("the GPU could still be
    finishing the abandoned prefill") is gone. Logged once, with an
    attributable reason, so the release is measurable from logs alone.

    Returns True when at least one window was released.
    """
    keys = _prefill_thrash_keys_for(session_id, fingerprint)
    if not keys:
        return False
    remaining = _prefill_thrash_cooldown_remaining(
        session_id, config, now=now, fingerprint=fingerprint
    )
    if remaining <= 0:
        return False
    if not _gpu_demonstrably_free(now=now, endpoint=endpoint):
        return False
    _drop_prefill_thrash_session(session_id)
    try:
        srv = _srv()
        srv.logger.info(
            "prefill_thrash_cooldown_released session=%s reason=free_gpu "
            "cooldown_remaining=%.0fs endpoint=%s",
            session_id if session_id else "unknown",
            remaining,
            endpoint or "default",
        )
    except Exception:
        pass
    return True


def _reset_prefill_thrash_cooldowns() -> None:
    """Clear every cooldown window (test isolation / explicit reset)."""
    _prefill_thrash_cooldowns.clear()
    _prefill_thrash_cancel_tokens.clear()


# ===================================================================
# Post-deadline local dispatch gate (LP-0MVSAMN14001DMTY AC1/AC2)
#
# Measured defect (2026-10-26 10:39-10:47, ``proxy.log.2026-10-26_131429``):
# a local dispatch cancelled by ``prefill_deadline_exceeded`` released its
# lease truthfully, and ~150 ms later the *same request* re-dispatched local
# and acquired a **fresh** lease, which no watchdog progress could ever
# release until the 180 s no-progress watchdog (≈308 s of unproductive hold,
# other sessions denied 311-322 s each). The armed 600 s thrash cooldown never
# engaged: zero ``routing_skip_local reason=prefill_thrash_cooldown`` lines
# for the affected session across four successive dispatches, because the
# in-request retry loops re-enter ``proxy_to_local`` *after* provider.py's
# chain gate has already been passed.
#
# Two gates therefore sit at the acquisition choke points themselves, where no
# dispatch path can skip them:
#
# 1. **Session cooldown** (AC1) — the same
#    ``_prefill_thrash_cooldown_remaining`` provider.py consults, checked in
#    ``_try_acquire_local_dispatch`` (the lease choke point) and in
#    ``proxy_to_local`` before *any* local resource is acquired (the gate for
#    the anonymous ``_increment_local_active_queries`` path and other direct
#    callers).
# 2. **Request-scoped terminal marker** (AC2) — ``prefill_deadline_exceeded``
#    marks the request object, so local is terminal for that request even when
#    the session cooldown cannot be resolved (a header-less request arms the
#    window under the session id the router generated, which no gate site can
#    re-derive from the headers). The marker lives on the ``Request`` object,
#    so a concurrent unrelated request from the same session is unaffected.
# ===================================================================

#: ``Request`` attribute holding the monotonic time at which this request had a
#: local dispatch cancelled by ``prefill_deadline_exceeded`` (or the measured
#: cache-deficit early abort). Request-scoped by construction: it dies with the
#: ``Request`` object, so it can never leak across requests or sessions.
_LOCAL_DISPATCH_TERMINAL_ATTR = "_local_dispatch_post_deadline_ts"

#: The gate's two refusal reasons (LP-0MVXSSYTN001TBW5). Both are canonical
#: local-route exit tokens (``admission_reserve.LOCAL_FALLBACK_REASON_TOKENS``)
#: and both are **deferrals**: they say something about *this* request/prompt,
#: never about local's health. The router stamps them as the 503's
#: ``X-Local-Dispatch-Reason`` marker so the fallback loop detours the one
#: request instead of quarantining the whole ``local`` entry for every session.
LOCAL_GATE_REASON_POST_DEADLINE_TERMINAL = "post_deadline_terminal"
LOCAL_GATE_REASON_PREFILL_THRASH_COOLDOWN = "prefill_thrash_cooldown"
#: Watchdog-terminal refusal (LP-0MXQ2WV9U0064JR1): the sweep released this
#: request's dispatch for a prefill abort (``prefill_eta_exceeded`` /
#: ``prefill_stalled`` / ``prefill_max_exceeded``) before any client-visible
#: byte. The sweep has no ``Request`` object, so the terminal state is recorded
#: against the per-dispatch token the record and the request share (the
#: per-turn id is recorded for logs only). Canonical token and **deferral** like
#: the other gate reasons: a verdict on this request/prompt, never on local's
#: health.
LOCAL_GATE_REASON_WATCHDOG_TERMINAL = "watchdog_terminal"
#: The session's own abandonment is still draining on its pinned slot
#: (LP-0MVVEQW5Y00962T2 AC3, mechanism (c) from
#: ``docs/dev/abandoned-prefill-release-cancel.md``): a retry must not be
#: admitted into a slot that still runs work the proxy itself abandoned, or it
#: would burn its lease with zero ``prefill_progress_measured``. The refusal
#: carries the remaining recorded drain window as its retry-after so the wait
#: is bounded by the observed drain, never a fixed sleep.
#: Distinct release reason for a **served** dispatch that stopped producing
#: (LP-0MXKAD9MS0001MOM AC4). Deliberately outside the ``prefill_*`` family:
#: the prefill cuts describe a dispatch that never produced a first byte, so
#: reusing their token for a decode wedge would relabel the class the parent
#: epic (LP-0MWM0B7IQ008W2FP) is closing. Defined with the other release/policy
#: reason tokens so every consumer (the served-release bookkeeping below
#: included) can reference it at import time.
DECODE_STALLED_REASON = "decode_stalled"

#: Distinct release reason for an ``active`` dispatch record that holds **no
#: live streaming token** (``streaming_dispatch_tokens`` present and empty) for
#: more than one sweep interval (LP-0MXQ2SNLK007S65X). A record in that shape
#: is a finished-but-unreleased lease — every dispatch that took a credit has
#: already emitted its terminal chunk — so the sweep reconciles it instead of
#: leaving it (and its credit and slot assignment) pinning the gate until the
#: ~180 s no-progress/decode watchdog fires. Deliberately outside the
#: ``prefill_*`` and ``decode_stalled`` vocabulary so the class is attributable.
ACTIVE_NO_STREAMING_TOKEN_REASON = "active_no_streaming_token"

#: Distinct release reason for an ``active`` dispatch record that a **fresh**
#: ``/slots`` snapshot positively proves physically free (LP-0MXQ2WXYP0005OA1).
#: The ``local_occupancy_divergence reason=llama_reports_free_slots`` signal
#: names this shape: llama-server reports free slots while the lease gate still
#: refuses because a stale active record keeps pinning it. When the snapshot is
#: fresh, the record's assigned slot is not processing and the record shows no
#: live streaming credit or progress, the sweep reconciles the record under
#: this reason instead of leaving it to expire. Never fires on inconclusive or
#: stale evidence, and never on a record with a live streaming token.
SLOTS_PROVE_FREE_RECONCILE_REASON = "slots_prove_free"

LOCAL_GATE_REASON_ABANDONED_DRAIN = "abandoned_slot_drain"

#: The measured bound on the ``abandoned_slot_drain`` session deferral
#: (LP-0MXAZW7JM009NOX2, parent AC3). The bound is the recorded
#: ``cancel → stop processing`` latency: p90 **6.585 s**, one ``ubatch`` at
#: the measured 155.51 tok/s prefill rate
#: (``docs/dev/abandoned-prefill-release-cancel.md`` §3). It caps the
#: *deferral* only; :data:`DEFAULT_ABANDONED_SLOT_TTL_SECONDS` still governs
#: the annotation lifetime. Overridable through
#: ``server.local_abandoned_drain_bound_seconds`` (``0`` disables the
#: deferral).
DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS = 6.6


def _get_abandoned_drain_bound_seconds(config) -> float:
    """Return the ``abandoned_slot_drain`` deferral bound in seconds.

    ``server.local_abandoned_drain_bound_seconds`` is the rollback knob:
    ``0`` disables the session deferral entirely (the abandonment annotation is
    unchanged). A missing or malformed value falls back to
    :data:`DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS` so a config typo cannot
    silently switch the protection off (mirrors
    :func:`_get_prefill_thrash_cooldown_seconds`).
    """
    section = _prefill_thrash_config_section(config)
    raw = section.get(
        "local_abandoned_drain_bound_seconds",
        DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS,
    )
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS
    return max(0.0, seconds)


def _abandoned_drain_remaining_for_session(
    session_key: str | None,
    config=None,
) -> float:
    """Seconds until the session's own abandoned drain window is expected to clear.

    Consumes the published abandoned-slot registry (LP-0MVRMI5HK00558TB / the
    identity annotation LP-0MVUVHAQP001IRKK): when *session_key* has a live
    abandoned entry — recorded when the proxy gave up on a dispatch for this
    session — the proxy itself abandoned work there, and this session's
    immediate retry could land behind that drain. Returns 0 when no own
    abandoned entry is live (warm path — the gate then behaves exactly as
    before, LP-0MVD8S8DH008E4W4 AC4).

    Only a **genuine** abandonment defers (LP-0MXAZW7JM009NOX2, parent AC1/AC2):
    an entry classified :data:`ABANDONMENT_CLASS_STARVED` — zero measured
    prefill progress and no resolved llama-server task id at eviction, so the
    victim's work never started upstream and nothing can be draining — is
    skipped. A missing/unknown class keeps the conservative ``genuine``
    behaviour. The status-annotation readers are untouched: a starved entry is
    still live for them.

    The returned value is a **measured, bounded** wait (mechanism (c)), never a
    fixed sleep: ``min(remaining registry lifetime, remaining measured drain
    bound)``, where the bound is
    :data:`DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS` (the measured
    ``cancel → stop processing`` p90 6.585 s, one ``ubatch`` at 155.51 tok/s)
    measured from ``abandoned_at`` — never the 900 s registry TTL, which keeps
    governing only the annotation lifetime. The knob is
    ``server.local_abandoned_drain_bound_seconds`` (``0`` disables the
    deferral). Expired entries are pruned lazily exactly as by every other
    registry reader, so a drain that has already cleared (or a fresh
    ``/slots`` poll that cleared it earlier than the bound — observability
    clears with :func:`_clear_abandoned_slot`) unblocks the next gate call.
    Read-only with respect to capacity; never assigns a slot.
    """
    return _abandoned_drain_state_for_session(session_key, config)[0]


def _abandoned_drain_state_for_session(
    session_key: str | None,
    config=None,
) -> tuple[float, str | None]:
    """Return ``(remaining_seconds, skipped_class)`` for the session's own drain.

    ``remaining_seconds`` is exactly what
    :func:`_abandoned_drain_remaining_for_session` returns — the bounded wait
    for a **genuine** abandonment. ``skipped_class`` names the class of an own,
    otherwise-deferrable entry the read *skipped* instead of deferring
    (:data:`ABANDONMENT_CLASS_STARVED`), or ``None`` when the read only saw
    deferrable entries or none at all. It exists solely so the gate can log a
    starved skip distinctly from the no-entry warm path, which logs nothing
    and must stay byte-identical (LP-0MXAZWA50007O7SI AC2).

    Read-only with respect to capacity; never assigns a slot.
    """
    if not session_key:
        return (0.0, None)
    bound = _get_abandoned_drain_bound_seconds(config)
    if bound <= 0.0:
        # ``0`` disables the deferral entirely: nothing is deferred and no
        # entry is skipped *for its class*, so there is no skip to report.
        return (0.0, None)
    now = time.monotonic()
    _prune_abandoned_slots(now=now)
    best = 0.0
    starved_skipped = False
    own_slot = None
    try:
        from proxy.session import _assigned_slot_for_session

        own_slot = _assigned_slot_for_session(session_key)
    except Exception:
        own_slot = None
    for entry in _abandoned_slots.values():
        # Only the session's own abandonment counts as its drain: another
        # session's ghost on the same slot is that session's drain, not this
        # retry's (capacity, not starvation — the AC1 record's H5 verdict).
        if entry.get("session_id") != session_key:
            continue
        # Only a **real-slot** entry can defer: an endpoint-wide ghost (no
        # resolvable slot identity) cannot name the slot this retry would land
        # on, and refusing a dispatch on an unidentifiable ghost would be a
        # worse over-refusal than the starvation it protects (LP-0MVW8S8DH008E4W4
        # — the wedge/deadline paths legitimately record endpoint-wide entries
        # for sessions whose identity was never pinned, and those sessions must
        # stay admissible). The parent AC3's drain is a slot, not an endpoint.
        if not _abandoned_slot_is_real_id(entry.get("slot_id")):
            continue
        # A starved eviction (no measured progress, no resolved task id) never
        # defers: nothing is draining, so the victim must be retried straight
        # away (LP-0MXAZW7JM009NOX2 AC1). A missing/unknown class is the
        # conservative ``genuine`` — it keeps deferring exactly as before.
        # Checked after the identity guard so a skip is only reported for an
        # entry that would otherwise have deferred.
        if entry.get("class") == ABANDONMENT_CLASS_STARVED:
            starved_skipped = True
            continue
        # Prefer the entry on the session's own pinned slot when one exists.
        entry_slot = entry.get("slot_id")
        if own_slot is not None and entry_slot is not None and entry_slot != own_slot:
            continue
        try:
            ttl = float(entry.get("ttl_seconds", 0.0))
        except (TypeError, ValueError):
            ttl = 0.0
        try:
            started = float(entry.get("abandoned_at", 0.0))
        except (TypeError, ValueError):
            started = 0.0
        registry_remaining = max(0.0, (started + ttl) - now)
        # The deferral is the *measured* drain, bounded from ``abandoned_at``:
        # min(remaining registry lifetime, remaining measured bound). Measuring
        # the bound from abandonment (not ``min(ttl_remaining, bound)`` at read
        # time) is what lets the deferral END at the bound instead of lingering
        # until the 900 s annotation TTL (parent AC3).
        drain_remaining = max(0.0, (started + bound) - now)
        remainder = min(registry_remaining, drain_remaining)
        best = max(best, remainder)
    skipped = (
        ABANDONMENT_CLASS_STARVED
        if starved_skipped and best <= 0.0
        else None
    )
    return (best, skipped)


def _mark_local_dispatch_terminal(request, now=None) -> float | None:
    """Mark *request* as terminal for local dispatch for the rest of its life.

    Called by ``router.py`` when a local dispatch is cancelled before its first
    byte — ``prefill_deadline_exceeded`` (and the measured cache-deficit early
    abort). The deadline detour is then terminal for local **within that
    request**: the same request can never acquire a fresh dispatch lease after
    the release, so the 2026-10-26 in-request re-dispatch (a fresh ``[local]
    POST`` 147-150 ms after ``lease_released reason=prefill_deadline``) cannot
    happen. Mechanism, scope and the evidence line
    (``routing_skip_local reason=post_deadline_terminal``):
    LP-0MVSAMN14001DMTY AC2, verified by LP-0MVSAMS5O006OAIS.

    Scope is deliberately the request, not the session: the session-wide
    cooldown is what suppresses *later* requests, while a concurrent request
    from the same session (a different ``Request`` object) keeps its own
    admission decision.

    Returns the recorded monotonic timestamp, or ``None`` when the request
    object cannot carry attributes (``None``, a slotted test double).
    """
    if request is None:
        return None
    _now = time.monotonic() if now is None else now
    try:
        setattr(request, _LOCAL_DISPATCH_TERMINAL_ATTR, _now)
    except Exception:
        return None
    return _now


def _local_dispatch_terminal_at(request) -> float | None:
    """Return when *request* became terminal for local dispatch, else ``None``."""
    if request is None:
        return None
    try:
        value = getattr(request, _LOCAL_DISPATCH_TERMINAL_ATTR, None)
    except Exception:
        return None
    return value if isinstance(value, (int, float)) else None


#: Bounded lifetime for a watchdog-terminal marker
#: (LP-0MXQ2WV9U0064JR1). Long enough to outlive any in-request retry loop and
#: the 120 s thrash cooldown, short enough that a recycled id cannot be
#: refused indefinitely. The request-scoped attribute above is still the
#: primary marker for paths that hold the ``Request``; this registry covers the
#: watchdog sweep, which runs with only the dispatch record.
_WATCHDOG_TERMINAL_TTL_SECONDS = 600.0

#: Hard cap on retained marks so an arm storm cannot grow memory without
#: bound. Pruning normally keeps the table far smaller.
_WATCHDOG_TERMINAL_MAX_ENTRIES = 1024

#: ``{("token", value): entry}`` — keyed by the per-dispatch token stamped on
#: the owning request at acquisition (``request._local_dispatch_token``). The
#: per-turn id is recorded in the entry for logs, but deliberately NOT used as
#: a key: it is a per-request correlation id whose context can outlive the
#: request, whereas the dispatch token is monotonic and never reused. Never
#: keyed by session either: a new request from the same session has no token,
#: so it is governed only by the existing prompt-scoped thrash cooldown (AC3).
_watchdog_terminal_marks: dict[tuple[str, str], dict] = {}


def _reset_watchdog_terminal_marks() -> None:
    """Forget every watchdog-terminal marker (tests and process reset)."""
    _watchdog_terminal_marks.clear()


def _prune_watchdog_terminal_marks(now=None) -> None:
    """Drop expired / overflow markers (bounded, fail-open)."""
    try:
        _now = time.monotonic() if now is None else float(now)
        expired = [
            key
            for key, entry in _watchdog_terminal_marks.items()
            if _now - float(entry.get("at", 0.0))
            > _WATCHDOG_TERMINAL_TTL_SECONDS
        ]
        for key in expired:
            _watchdog_terminal_marks.pop(key, None)
        while len(_watchdog_terminal_marks) > _WATCHDOG_TERMINAL_MAX_ENTRIES:
            _watchdog_terminal_marks.pop(
                next(iter(_watchdog_terminal_marks)), None
            )
    except Exception:
        pass


def _mark_watchdog_dispatch_terminal(
    record, *, session_key=None, reason=None, now=None
) -> list[tuple[str, str]]:
    """Record that *record*'s owning request is terminal for local dispatch.

    Called by :func:`_cleanup_stale_local_dispatch` when the watchdog releases
    an accepted dispatch for a prefill abort. Mirrors
    :func:`_mark_local_dispatch_terminal` for the sweep, which has no
    ``Request`` object in scope: the marker is keyed by the dispatch token
    the record and its owning request share (``record["dispatch_token"]`` /
    ``request._local_dispatch_token``). Only the record's own latest token is
    keyed — never its sibling credits, which belong to other in-flight
    requests on the shared session record. Session is deliberately not a key,
    so a new request from the same session is never refused by this marker
    (AC3). Bounded by TTL and size; never raises.
    """
    if not isinstance(record, dict):
        return []
    _now = time.monotonic() if now is None else float(now)
    token = record.get("dispatch_token")
    if token is None or not str(token).strip():
        return []
    keys: list[tuple[str, str]] = [("token", str(token).strip())]
    entry = {
        "at": _now,
        "reason": reason,
        "session": session_key or record.get("session"),
        "turn": record.get("turn"),
        "dispatch_token": token,
    }
    for key in keys:
        _watchdog_terminal_marks[key] = entry
    _prune_watchdog_terminal_marks(now=_now)
    return keys


def _watchdog_terminal_mark_for(request=None, *, now=None) -> dict | None:
    """Return the live watchdog-terminal marker matching *request*, or ``None``.

    Consults the marker keyed by the request's dispatch token (stamped at
    acquisition). A request with no token (a new request from the same session,
    or one that never acquired a dispatch) never matches. Expired entries are
    pruned on read.
    """
    if request is None:
        return None
    try:
        _now = time.monotonic() if now is None else float(now)
    except Exception:
        return None
    try:
        token = getattr(request, "_local_dispatch_token", None)
    except Exception:
        token = None
    if token is None or not str(token).strip():
        return None
    key = ("token", str(token).strip())
    entry = _watchdog_terminal_marks.get(key)
    if not isinstance(entry, dict):
        return None
    try:
        age = _now - float(entry.get("at", 0.0))
    except (TypeError, ValueError):
        return None
    if age > _WATCHDOG_TERMINAL_TTL_SECONDS:
        _watchdog_terminal_marks.pop(key, None)
        return None
    return entry


def _local_dispatch_gate(
    srv,
    session_key,
    *,
    request=None,
    config=None,
    fingerprint=None,
    entry="router",
) -> tuple[bool, str, float]:
    """Consult the post-deadline local gates at a dispatch acquisition point.

    Returns ``(refused, reason, remaining_seconds)``:

    - ``(True, "post_deadline_terminal", 0.0)`` — this request already had a
      local dispatch cancelled post-deadline: local is terminal for it
      (LP-0MVSAMN14001DMTY AC2).
    - ``(True, "prefill_thrash_cooldown", remaining)`` — the session's
      post-deadline window is armed for this prompt (AC1). ``remaining`` is the
      seconds left, so a caller can surface ``Retry-After``.
    - ``(False, "", 0.0)`` — admitted; nothing armed.

    Both refusals log ``routing_skip_local … reason=<reason>`` so the gate is
    attributable in ``proxy.log`` from the dispatch side (provider.py logs the
    same event from the chain side; ``entry=`` names the site). The existing
    log vocabulary is kept — ``routing_skip_local``,
    ``prefill_thrash_cooldown_started``, ``lease_released``. The
    ``abandoned_slot_drain`` decision is appended after the existing keys
    (``class=genuine bound_s=<s>`` when deferred, ``class=starved deferral=no``
    when a starved entry is skipped instead), so one line answers "deferred or
    skipped, and by what bound" without a join
    (LP-0MXAZWA50007O7SI AC2).

    The free-GPU release (:func:`_release_prefill_thrash_cooldown_on_free_gpu`)
    is deliberately **not** attempted here. It belongs to provider.py's chain
    entry, which runs before this point for every new request: by the time this
    choke point is reached the window has already been released when the
    proxy's own evidence proved the GPU free. Keeping the choke point purely
    deterministic is what makes it a reliable safety net for the paths that
    bypass the chain (in-request retries, ``ui.py``'s direct dispatch) instead
    of a second, racy release site.

    Fail-open by construction: an unknown session, a disabled rollback knob
    (``local_prefill_thrash_cooldown_seconds: 0``) or an expired window all
    return ``(False, …, 0.0)``.
    """
    terminal_at = _local_dispatch_terminal_at(request)
    if terminal_at is not None:
        _log_local_dispatch_gate_skip(
            srv,
            session_key,
            LOCAL_GATE_REASON_POST_DEADLINE_TERMINAL,
            0.0,
            entry,
        )
        return (True, LOCAL_GATE_REASON_POST_DEADLINE_TERMINAL, 0.0)
    # LP-0MXQ2WV9U0064JR1: the watchdog sweep released this request's dispatch
    # for a prefill abort. It has no Request object in scope, so it records the
    # terminal state keyed by the dispatch token the request carries. Refuse it
    # here too, with a terminal reason of its own, so the same request cannot
    # re-dispatch locally from either the router choke point or the lease
    # acquisition choke point.
    watchdog_terminal = _watchdog_terminal_mark_for(request)
    if watchdog_terminal is not None:
        _log_local_dispatch_gate_skip(
            srv,
            session_key,
            LOCAL_GATE_REASON_WATCHDOG_TERMINAL,
            0.0,
            entry,
            decision=(
                " watchdog_reason="
                f"{watchdog_terminal.get('reason') or 'unknown'}"
            ),
        )
        return (True, LOCAL_GATE_REASON_WATCHDOG_TERMINAL, 0.0)
    resolved_config = config if config is not None else _server_config_of(srv)
    remaining = _prefill_thrash_cooldown_remaining(
        session_key,
        resolved_config,
        fingerprint=fingerprint,
    )
    if remaining > 0:
        _log_local_dispatch_gate_skip(
            srv,
            session_key,
            LOCAL_GATE_REASON_PREFILL_THRASH_COOLDOWN,
            remaining,
            entry,
        )
        return (True, LOCAL_GATE_REASON_PREFILL_THRASH_COOLDOWN, remaining)
    # Own-drain deferral (LP-0MVW8S8DH008E4W4 / parent AC3, mechanism (c) from
    # the AC1 record): a retry must never be admitted into a slot that is still
    # draining work the proxy abandoned for this session. The refusal is a
    # bounded wait — capped at DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS (one
    # measured batch tail, p90 6.6 s; see
    # docs/dev/abandoned-prefill-release-cancel.md §3) — it expends no lease
    # and never expires a dispatch with zero measured progress. Only a genuine
    # abandonment defers: a starved one (no progress, no resolved task id) is
    # annotated but never defers the victim (LP-0MXAZW7JM009NOX2). Warm path
    # untouched: no own abandoned entry (or a starved one) ⇒ 0 ⇒ admitted
    # exactly as before.
    drain_remaining, drain_skipped_class = _abandoned_drain_state_for_session(
        session_key, resolved_config
    )
    if drain_remaining > 0:
        # The applied decision is appended after ``entry=``: the class and the
        # bound that capped the wait, so a capped genuine deferral is readable
        # from the line alone (LP-0MXAZWA50007O7SI AC2).
        bound = _get_abandoned_drain_bound_seconds(resolved_config)
        _log_local_dispatch_gate_skip(
            srv,
            session_key,
            LOCAL_GATE_REASON_ABANDONED_DRAIN,
            drain_remaining,
            entry,
            decision=(
                f" class={ABANDONMENT_CLASS_GENUINE} bound_s={bound:.1f}"
            ),
        )
        return (True, LOCAL_GATE_REASON_ABANDONED_DRAIN, drain_remaining)
    if drain_skipped_class == ABANDONMENT_CLASS_STARVED:
        # A starved entry is skipped, not deferred: the retry is admitted. The
        # skip is still logged — distinctly from the no-entry warm path, which
        # logs nothing — so "how often was a deferral skipped by class" is
        # countable from the log (LP-0MXAZWA50007O7SI AC2).
        _log_local_dispatch_gate_skip(
            srv,
            session_key,
            LOCAL_GATE_REASON_ABANDONED_DRAIN,
            0.0,
            entry,
            decision=f" class={ABANDONMENT_CLASS_STARVED} deferral=no",
            tail="→ not deferring local dispatch, admitting the retry",
        )
    return (False, "", 0.0)


def _log_local_dispatch_gate_skip(
    srv,
    session_key,
    reason: str,
    remaining: float,
    entry: str,
    *,
    decision: str = "",
    tail: str = "→ refusing local dispatch, chain falls to next provider",
) -> None:
    """Log a dispatch-side gate refusal (never raises; logging is optional).

    *decision* is appended **after** every pre-existing key
    (``entry=`` last of them) and before the prose tail, so the line stays
    append-only: a deployed positional parser sees the same fields in the same
    order. It carries ``class=genuine bound_s=<s>`` on a capped abandoned-drain
    deferral and ``class=starved deferral=no`` when a starved entry is skipped
    (LP-0MXAZWA50007O7SI AC2). Empty by default, so every non-drain reason
    renders byte-identically to before.

    *tail* is the prose suffix; a starved skip is **not** a refusal, so it uses
    a tail that says the retry was admitted.
    """
    try:
        srv.logger.info(
            "routing_skip_local session=%s reason=%s cooldown_remaining=%.0fs "
            "entry=%s%s %s",
            session_key if session_key else "unknown",
            reason,
            remaining,
            entry,
            decision,
            tail,
        )
    except Exception:
        pass


# ===================================================================
# Abandoned local dispatch registry (LP-0MVRMI5HK00558TB AC1)
#
# Measured defect (LP-0MVOG7IP80003MLV, 2026-10-24 20:00 -> 2026-10-25
# 07:00): 332 local dispatches were abandoned by the proxy while
# llama-server kept computing them, so 247 fresh ``/slots`` polls reported
# ``capacity_hint=saturated`` with ``local_in_flight_requests=0`` — work
# nobody was waiting for, truthfully reported from a snapshot that cannot
# tell who abandoned the slot.
#
# Two mechanisms carry AC1, and this registry is the second one:
#
# 1. **Cancel the upstream stream** on every path that holds a handle
#    (deadline, session eviction — the watchdog and client-disconnect paths
#    already did; LP-0MVIQ0FJC000YLX0 / LP-0MVLFVY6K003VYEL). llama-server
#    aborts at its next write to the socket, which ``return_progress``
#    guarantees happens during prefill, so the ghost window is short.
# 2. **Record the abandoned slot identity** here, so the status payload can
#    annotate a slot that is still processing as *busy, not ours* even when
#    the backend has not noticed the cancel yet. The annotation is what makes
#    the AC1 measurement (``saturated`` without live work ~ 0) hold
#    regardless of how promptly the backend reacts.
#
# The registry is in-process by design: it resets with the routing state it
# describes (a proxy restart ends every ghost it could have recorded).
# ===================================================================

#: Abandonment reasons the parent AC names (LP-0MVRMI5HK00558TB AC1).
#: Every one of them must be recorded so the annotation is per-reason
#: attributable. The set is documentation plus the assertion the regression
#: harness makes — recording itself accepts any reason (the measured
#: cache-deficit early abort is an abandonment too, and its own reason string
#: is already attributable), it is never silently rewritten.
ABANDONED_SLOT_REASONS = frozenset(
    {
        "prefill_deadline",
        "session_evicted",
        "no_progress_watchdog",
        "client_disconnect",
    }
)

#: How long an abandonment stays attributable. Bounded so a recycled slot id
#: cannot inherit a ghost's annotation forever, and comfortably longer than
#: the 180 s no-progress watchdog plus the 600 s prefill-thrash cooldown, so
#: the annotation outlives the window in which the ghost can still be seen
#: processing (the deadline is 90 s; a stuck prefill is capped far below this).
DEFAULT_ABANDONED_SLOT_TTL_SECONDS = 900.0

#: Why an abandonment is deferrable (LP-0MXAZW503008YHN2). ``starved``: the
#: dispatch never produced a byte of measured prefill progress **and** never
#: resolved a backend task id, so its work never started upstream — nothing is
#: draining and a session retry must not be deferred for it. ``genuine``: some
#: evidence of started work (measured progress or a resolved task id), so work
#: may still be draining upstream; this is also the conservative default for
#: evidence-absent paths, which keep deferring exactly as before.
ABANDONMENT_CLASS_STARVED = "starved"
ABANDONMENT_CLASS_GENUINE = "genuine"
ABANDONMENT_CLASSES = (ABANDONMENT_CLASS_STARVED, ABANDONMENT_CLASS_GENUINE)

ABANDONED_SLOT_ENDPOINT_WIDE: int = -1
"""Registry key for an abandonment whose **slot identity is unknown**.

A documented sentinel, deliberately an ``int`` because the registry is keyed
the same way and deliberately negative because llama-server slot ids are always
non-negative — so the endpoint-wide entry can never collide with a real slot
(LP-0MVUVHAQP001IRKK AC1).

Readers must go through :func:`_abandoned_slot_endpoint_wide`, **never**
:func:`_abandoned_slot_for`: an endpoint-wide entry names no slot, so applying
it to a live slot is only safe behind the "no live dispatch record / lease
owner" guard of the status builder (LP-0MVUVHB1V006HA5I). It is dropped by
:func:`_clear_abandoned_slot` (``scope="endpoint"``) once a **fresh**
``/slots`` snapshot reports nothing processing on the endpoint.
"""

_abandoned_slots: dict[tuple[str, int], dict] = {}
"""``{(endpoint_or_empty, key): entry}`` for abandoned local dispatches.

``key`` is the slot id when it is known, otherwise
:data:`ABANDONED_SLOT_ENDPOINT_WIDE`.

``entry`` carries ``slot_id`` (``None`` for an endpoint-wide entry),
``endpoint``, ``session_id``, ``reason``, ``abandoned_at``, ``ttl_seconds``
and ``scope`` (``"slot"`` | ``"endpoint"``) — always attributable, never a
bare boolean (LP-0MVRMI5HK00558TB AC1). An abandonment is never silently
dropped: an unresolvable identity records the endpoint-wide entry so nothing
the proxy gave up on is unattributable (LP-0MVUVHAQP001IRKK AC1).

Memory bound: the key is the slot identity, so the registry can never hold
more entries than there are ``(endpoint, slot)`` pairs plus **one**
endpoint-wide entry per endpoint — re-abandoning the same slot (or the same
endpoint without an identity) overwrites/refreshes its entry. Expiry is lazy
(evaluated on every read), so no timer task is needed.
"""


def _abandoned_slot_key(endpoint: str | None, slot_id: int) -> tuple[str, int]:
    """Build the per-endpoint registry key (mirrors session._slot_registry_key)."""
    return (endpoint or "", slot_id)


def _prune_abandoned_slots(now: float | None = None) -> int:
    """Drop expired entries; return how many were removed.

    Expiry is lazy (evaluated on every registry read) so the registry needs no
    timer of its own.
    """
    _now = time.monotonic() if now is None else now
    expired = [
        key
        for key, entry in _abandoned_slots.items()
        if _now >= float(entry.get("abandoned_at", 0.0))
        + float(entry.get("ttl_seconds", 0.0))
    ]
    for key in expired:
        _abandoned_slots.pop(key, None)
    return len(expired)


def _abandoned_slot_is_real_id(slot_id: Any) -> bool:
    """Return True when *slot_id* can name a real llama-server slot.

    llama-server slot ids are non-negative integers; everything else (``None``,
    a string, a bool, the endpoint-wide sentinel) is an **unresolved** identity.
    """
    return (
        isinstance(slot_id, int)
        and not isinstance(slot_id, bool)
        and slot_id >= 0
    )


def _abandonment_progress_observed(record: Mapping[str, Any] | None) -> bool:
    """Return True when *record* carries measured numeric prefill progress.

    The same evidence the eviction line publishes as ``progress_observed=``
    (``last_progress > 0``): a liveness-only lease extension is deliberately
    not counted as progress, and an absent/unparseable value is not progress.
    """
    try:
        return float((record or {}).get("last_progress") or 0.0) > 0.0
    except (TypeError, ValueError, AttributeError):
        return False


def _abandonment_is_starved(
    record: Mapping[str, Any] | None,
    llama_task_id: int | None = None,
) -> bool:
    """Return True when *record* proves the dispatch never started upstream.

    ``starved`` = no measured numeric progress (``last_progress <= 0``) **and**
    no resolved llama-server task id. Any single piece of evidence (progress or
    a task id) means work started upstream and may still be draining, so the
    abandonment is ``genuine``.

    Evidence-absent paths stay ``genuine`` — the conservative side that keeps
    the session deferral exactly as before: no record at hand (the orphan
    sweep, a legacy caller) is never starved, and neither is a record that does
    not carry the guarded path's ``llama_task_id`` marker (a record created
    outside the guarded routing path, which never claims an association).
    """
    if not isinstance(record, Mapping):
        return False
    if llama_task_id is None:
        llama_task_id = record.get("llama_task_id")
    if llama_task_id is not None:
        return False
    if "llama_task_id" not in record:
        # The guarded routing path always stamps this key (``None`` when the
        # task id is unavailable); its absence is an unguarded/legacy record,
        # which must keep deferring exactly as today.
        return False
    return not _abandonment_progress_observed(record)


def _record_abandoned_slot(
    slot_id: int | None,
    *,
    session_id: str | None = None,
    endpoint: str | None = None,
    reason: str,
    now: float | None = None,
    ttl: float | None = None,
    progress_observed: bool = False,
    abandonment_class: str = ABANDONMENT_CLASS_GENUINE,
) -> dict:
    """Record that the proxy gave up on *slot_id* for *reason*.

    Called from every abandonment path (deadline, session eviction, watchdog,
    client disconnect, orphan sweep, measured cache-deficit abort) AFTER the
    upstream cancel has been attempted, so the status payload can annotate a
    slot that is still processing as "abandoned" rather than as live
    proxy-owned work (LP-0MVRMI5HK00558TB AC1). Re-recording the same slot
    refreshes the window (a slot abandoned twice must not expire from the
    first event).

    *abandonment_class* / *progress_observed* carry the eviction's progress
    evidence onto the entry (LP-0MXAZW503008YHN2): callers own the decision
    (derived once, from the dispatch record, by
    :func:`_abandonment_is_starved`) so this function never guesses. The
    defaults are the conservative ``genuine`` / no-measured-progress pair, so
    a caller that does not own the decision keeps today's deferral. The class
    is **sticky-max**: re-recording a slot never downgrades a ``genuine``
    entry to ``starved`` (a slot abandoned twice, once with observed progress,
    stays ``genuine``), while the window, ``abandoned_at`` and attribution
    refresh exactly as before.

    *ttl* bounds the **annotation** lifetime only
    (:data:`DEFAULT_ABANDONED_SLOT_TTL_SECONDS`, 900 s). It never bounds the
    session's ``abandoned_slot_drain`` deferral: that wait is capped by the
    measured drain bound (:data:`DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS`, p90
    6.6 s), and a ``starved`` entry creates no session deferral at all
    (LP-0MXAZW7JM009NOX2 / parent AC1-AC3).

    **Never drops an abandonment** (LP-0MVUVHAQP001IRKK AC1): when *slot_id* is
    not a usable slot identity the entry is stored endpoint-wide under the
    :data:`ABANDONED_SLOT_ENDPOINT_WIDE` sentinel with ``slot_id=None`` and
    ``scope="endpoint"``, so a release that could not resolve a slot is still
    attributable to the endpoint it gave work up on.

    Returns the stored entry.
    """
    _now = time.monotonic() if now is None else now
    try:
        _ttl = float(ttl) if ttl is not None else DEFAULT_ABANDONED_SLOT_TTL_SECONDS
    except (TypeError, ValueError):
        _ttl = DEFAULT_ABANDONED_SLOT_TTL_SECONDS
    if _ttl <= 0:
        _ttl = DEFAULT_ABANDONED_SLOT_TTL_SECONDS
    if abandonment_class not in ABANDONMENT_CLASSES:
        # Never guess: an unknown class is the conservative ``genuine``.
        abandonment_class = ABANDONMENT_CLASS_GENUINE
    resolved_slot_id = int(slot_id) if _abandoned_slot_is_real_id(slot_id) else None
    scope = "slot" if resolved_slot_id is not None else "endpoint"
    key_id = (
        resolved_slot_id
        if resolved_slot_id is not None
        else ABANDONED_SLOT_ENDPOINT_WIDE
    )
    key = _abandoned_slot_key(endpoint, key_id)
    existing = _abandoned_slots.get(key)
    if existing is not None:
        # Strongest class seen wins; a later starved-shaped event must not
        # disarm a live genuine deferral for the same slot.
        if bool(existing.get("progress_observed")):
            progress_observed = True
        if existing.get("class") == ABANDONMENT_CLASS_GENUINE:
            abandonment_class = ABANDONMENT_CLASS_GENUINE
    entry = {
        "slot_id": resolved_slot_id,
        "endpoint": endpoint or "",
        "session_id": session_id,
        "reason": str(reason),
        "abandoned_at": _now,
        "ttl_seconds": _ttl,
        "scope": scope,
        "progress_observed": bool(progress_observed),
        "class": abandonment_class,
    }
    _abandoned_slots[key] = entry
    return entry


def _abandoned_slot_for(
    slot_id: int | None,
    *,
    endpoint: str | None = None,
    now: float | None = None,
) -> dict | None:
    """Return the live abandonment entry for *slot_id* (``None`` when none).

    Matches the exact endpoint first, then the legacy/default endpoint entry,
    then any endpoint carrying that slot id — so an entry written by a path
    that could not resolve the endpoint still annotates the slot the status
    payload reads (the annotation must never silently vanish because two call
    sites disagree about the endpoint spelling).

    Only a **real** slot id can match: an endpoint-wide entry (recorded with no
    identity, keyed by :data:`ABANDONED_SLOT_ENDPOINT_WIDE`) is never returned
    here, so this lookup can never mis-attribute a ghost to a live slot. Use
    :func:`_abandoned_slot_endpoint_wide` for that entry behind its guard.
    """
    if not _abandoned_slot_is_real_id(slot_id):
        return None
    _now = time.monotonic() if now is None else now
    _prune_abandoned_slots(now=_now)
    keys = [_abandoned_slot_key(endpoint, slot_id)]
    fallback = _abandoned_slot_key(None, slot_id)
    if fallback not in keys:
        keys.append(fallback)
    for key in keys:
        entry = _abandoned_slots.get(key)
        if entry is not None:
            return entry
    # Last resort: the same slot id recorded under a different endpoint label
    # (multi-backend deployments; the local status payload describes the
    # current local child, which may or may not carry an explicit label).
    for (ep, sid), entry in _abandoned_slots.items():
        if entry.get("slot_id") is not None and sid == slot_id:
            return entry
    return None


def _abandoned_slot_endpoint_wide(
    *, endpoint: str | None = None, now: float | None = None
) -> dict | None:
    """Return the live **endpoint-wide** abandonment entry (``None`` when none).

    The only sanctioned reader of an entry recorded without a slot identity.
    Resolved the same way as :func:`_abandoned_slot_for` — exact endpoint first,
    then the legacy/default label, then any endpoint — so an entry written by a
    path that carried a different endpoint spelling is still readable.

    A caller **must** apply the "no live dispatch record / no lease owner"
    guard before annotating a slot from this entry: it names no slot, so it can
    only ever describe a draining ghost (LP-0MVUVHB1V006HA5I).
    """
    _now = time.monotonic() if now is None else now
    _prune_abandoned_slots(now=_now)
    keys = [_abandoned_slot_key(endpoint, ABANDONED_SLOT_ENDPOINT_WIDE)]
    fallback = _abandoned_slot_key(None, ABANDONED_SLOT_ENDPOINT_WIDE)
    if fallback not in keys:
        keys.append(fallback)
    for key in keys:
        entry = _abandoned_slots.get(key)
        if entry is not None:
            return entry
    for (ep, sid), entry in _abandoned_slots.items():
        if sid == ABANDONED_SLOT_ENDPOINT_WIDE:
            return entry
    return None


def _clear_abandoned_slot(
    slot_id: int | None = None,
    *,
    scope: str = "slot",
) -> int:
    """Drop live abandonment entries for one slot or for the whole endpoint.

    The *only* sanctioned clear path, and the exact mirror of the lookups:

    - ``scope="slot"`` drops every entry naming *slot_id* — the shape a
      **fresh** ``/slots`` reading reporting that slot not processing proves
      is no longer draining (LP-0MVUVHB1V006HA5I AC2).
    - ``scope="endpoint"`` drops the endpoint-wide entries
      (:data:`ABANDONED_SLOT_ENDPOINT_WIDE`), used only when a fresh snapshot
      reports **nothing** processing on the endpoint.

    Both clear across endpoint labels, symmetrically with
    :func:`_abandoned_slot_for` / :func:`_abandoned_slot_endpoint_wide`: when
    the write and read sides disagree about the label, a stale annotation must
    still be removable once the backend reports the slot free.

    Callers **must** gate this on fresh evidence. A cached snapshot is a
    fossil of a past request and is never proof that the slot was released, so
    the status builder only clears when ``not stale``.

    Read-only with respect to capacity: clearing touches only this in-process
    registry — no lease is released, no counter is decremented, nothing is
    re-recorded. Returns how many entries were removed (0 is normal).
    """
    if scope == "endpoint":
        doomed = [
            key
            for key in _abandoned_slots
            if key[1] == ABANDONED_SLOT_ENDPOINT_WIDE
        ]
    elif _abandoned_slot_is_real_id(slot_id):
        doomed = [
            key
            for key, entry in _abandoned_slots.items()
            if entry.get("slot_id") == slot_id
        ]
    else:
        # Nothing to clear: an unresolvable identity names no slot, and the
        # endpoint-wide entry is only reachable through ``scope="endpoint"``.
        return 0
    for key in doomed:
        _abandoned_slots.pop(key, None)
    return len(doomed)


def _abandoned_slot_count(
    *, endpoint: str | None = None, now: float | None = None
) -> int:
    """Count live abandonment entries (top-level status payload field)."""
    _now = time.monotonic() if now is None else now
    _prune_abandoned_slots(now=_now)
    if endpoint is None:
        return len(_abandoned_slots)
    want = endpoint or ""
    return sum(1 for key in _abandoned_slots if key[0] == want)


def _reset_abandoned_slots() -> None:
    """Clear the registry (test isolation / explicit reset)."""
    _abandoned_slots.clear()


def _abandoned_slot_lookup(
    session_id: str | None, endpoint: str | None = None
) -> int | None:
    """Return the llama-server slot *session_id* is assigned, if any.

    Read-only (never assigns): the abandonment paths call this *before* the
    slot assignment is freed, so the registry entry can name the slot the
    ghost actually occupies. Best-effort — an unknown slot is recorded
    endpoint-wide by :func:`_record_abandoned_slot` rather than dropped.
    """
    if not session_id:
        return None
    try:
        from proxy.session import _assigned_slot_for_session

        # The dispatch-lease key treats the legacy literal ``"local"`` as "no
        # endpoint" (``_dispatch_lease_key``) while the slot registry stores
        # the empty label, so normalise before looking up — otherwise an
        # identity that exists silently fails to resolve and the abandonment
        # is recorded endpoint-wide for no reason (LP-0MVUVHAQP001IRKK).
        lookup_endpoint = "" if endpoint == "local" else endpoint
        return _assigned_slot_for_session(session_id, endpoint=lookup_endpoint)
    except Exception:
        return None


def _observed_abandoned_slot(
    session_id: str | None, endpoint: str | None = None
) -> int | None:
    """Return the slot llama-server **currently reports** for *session_id*.

    Reads the in-process ``/slots``-derived pairing
    (``observability._processing_slot_assignments``, slot id → session id). This
    is the backend's own view, independent of the proxy's slot assignment, so
    comparing it with the recorded id is what makes an identity mismatch
    diagnosable (LP-0MVUVHAQP001IRKK). Read-only and synchronous; ``None`` when
    the pairing has no entry for the session (no status poll yet, or already
    cleaned up).
    """
    if not session_id:
        return None
    try:
        from proxy import observability as _observability

        assignments = getattr(_observability, "_processing_slot_assignments", None)
        if not isinstance(assignments, dict):
            return None
        for slot_id, owner in list(assignments.items()):
            if owner == session_id and _abandoned_slot_is_real_id(slot_id):
                return int(slot_id)
    except Exception:
        return None
    return None


@dataclass(frozen=True)
class AbandonedSlotIdentity:
    """Slot identity resolved for an abandonment release.

    ``slot_id`` is the slot the proxy recorded (or ``None`` when it could not
    resolve one), ``source`` is the provenance published as ``slot_source=``
    (``"explicit"`` | ``"assignment"`` | ``"endpoint_wide"``) and
    ``observed_slot_id`` is the slot llama-server reported for the session when
    the release was taken. ``slot_id != observed_slot_id`` (both known) is the
    shape-1 mismatch that used to be silent.
    """

    slot_id: int | None
    source: str
    observed_slot_id: int | None


SLOT_SOURCE_EXPLICIT = "explicit"
SLOT_SOURCE_ASSIGNMENT = "assignment"
SLOT_SOURCE_ENDPOINT_WIDE = "endpoint_wide"


def _resolve_abandoned_slot_identity(
    session_id: str | None,
    *,
    endpoint: str | None = None,
    explicit: int | None = None,
    record: Mapping[str, Any] | None = None,
) -> AbandonedSlotIdentity:
    """Resolve the slot identity to record for an abandonment release.

    Precedence: the caller's *explicit* slot id, then the dispatch *record*'s
    pinned ``slot_id`` (captured at admission, so it survives a later assignment
    free), then the live session assignment. All three are read **before** the
    caller frees the assignment; an unresolvable identity yields ``source ==
    "endpoint_wide"`` and the caller records the endpoint-wide entry instead of
    dropping the abandonment.
    """
    if _abandoned_slot_is_real_id(explicit):
        slot_id: int | None = int(explicit)  # type: ignore[arg-type]
        source = SLOT_SOURCE_EXPLICIT
    else:
        pinned = record.get("slot_id") if isinstance(record, Mapping) else None
        if _abandoned_slot_is_real_id(pinned):
            slot_id = int(pinned)  # type: ignore[arg-type]
            source = SLOT_SOURCE_ASSIGNMENT
        else:
            assigned = _abandoned_slot_lookup(session_id, endpoint)
            if _abandoned_slot_is_real_id(assigned):
                slot_id = int(assigned)  # type: ignore[arg-type]
                source = SLOT_SOURCE_ASSIGNMENT
            else:
                slot_id = None
                source = SLOT_SOURCE_ENDPOINT_WIDE
    return AbandonedSlotIdentity(
        slot_id=slot_id,
        source=source,
        observed_slot_id=_observed_abandoned_slot(session_id, endpoint),
    )


def _record_abandoned_identity(
    srv,
    identity: AbandonedSlotIdentity,
    *,
    session_id: str | None,
    endpoint: str | None = None,
    reason: str,
    record: Mapping[str, Any] | None = None,
    llama_task_id: int | None = None,
) -> dict:
    """Record *identity* and publish the ``slot_source`` provenance on the log.

    Re-verifies the resolved id against the slot llama-server actually reports
    (captured in *identity* before the assignment was freed). On mismatch the
    release logs ``abandoned_slot_mismatch`` with ``recorded_slot=`` /
    ``observed_slot=`` and records the endpoint-wide entry **as well as** the
    recorded exact entry, so shape 1 (attributable but unmatched) becomes
    diagnosable from production logs instead of silent (LP-0MVUVHAQP001IRKK).

    Every recording logs ``abandoned_slot_recorded ... slot_source=`` so the
    intake OPEN QUESTION (why attributable polls showed
    ``local_abandoned_slots=0``) is answerable from the logs alone. Never
    raises: an abandonment log line must never break the release path.

    *record* is the released dispatch record when the caller still has it, and
    *llama_task_id* is the backend task id resolved for it (the record's own
    field normally carries it; the emitter re-resolves it from the cached
    ``/slots`` snapshot first). Both feed :func:`_abandonment_is_starved` here,
    at the recording site, so the class comes from the eviction's progress
    evidence rather than from the ``reason`` string (LP-0MXAZW503008YHN2).
    Evidence-absent callers (the orphan sweep, endpoint-wide records, records
    created outside the guarded routing path) pass no record and record the
    conservative ``genuine`` class, deferring exactly as before.

    Returns the entry that represents the abandonment (endpoint-wide when the
    identity was unresolvable or mismatched, else the exact entry).
    """
    starved = _abandonment_is_starved(record, llama_task_id)
    abandonment_class = (
        ABANDONMENT_CLASS_STARVED if starved else ABANDONMENT_CLASS_GENUINE
    )
    progress_observed = _abandonment_progress_observed(record)
    logger = getattr(srv, "logger", None)
    recorded = identity.slot_id
    observed = identity.observed_slot_id
    mismatch = (
        recorded is not None and observed is not None and observed != recorded
    )
    if mismatch:
        try:
            if logger is not None:
                logger.warning(
                    "abandoned_slot_mismatch session=%s endpoint=%s "
                    "recorded_slot=%s observed_slot=%s reason=%s",
                    session_id if session_id else "unknown",
                    endpoint or "default",
                    recorded,
                    observed,
                    reason,
                )
        except Exception:
            pass
    exact_entry = None
    if recorded is not None:
        exact_entry = _record_abandoned_slot(
            recorded,
            session_id=session_id,
            endpoint=endpoint,
            reason=reason,
            progress_observed=progress_observed,
            abandonment_class=abandonment_class,
        )
        _log_abandoned_slot_recorded(
            logger, exact_entry, identity.source, session_id, endpoint
        )
    wide_entry = None
    if recorded is None or mismatch:
        wide_entry = _record_abandoned_slot(
            None,
            session_id=session_id,
            endpoint=endpoint,
            reason=reason,
            progress_observed=progress_observed,
            abandonment_class=abandonment_class,
        )
        _log_abandoned_slot_recorded(
            logger, wide_entry, SLOT_SOURCE_ENDPOINT_WIDE, session_id, endpoint
        )
    return wide_entry if wide_entry is not None else exact_entry


def _pin_dispatch_slot(
    srv, record_key, session_key: str | None, endpoint: str | None = None
) -> None:
    """Pin the dispatch record's slot identity at admission (best effort).

    Captured while the session's slot assignment exists, so the abandonment
    paths can name the slot the proxy gave up on even after the assignment has
    been freed, and the recorded id can later be re-verified against the slot
    llama-server reports (LP-0MVUVHAQP001IRKK). ``_dispatch_evidence`` fills
    the same ``slot_id`` key with ``None``, hence the explicit overwrite once
    the record exists. A missing record / unresolvable assignment is a no-op.

    LP-0MW959RRO008AAH9 AC10b: once the slot is known the record's llama task
    id is resolved from the already-cached ``/slots`` snapshot (never a new
    upstream call) through the same helper the admission evidence uses. A slot
    that is still idle resolves to *unavailable* with an explicit reason; the
    release path re-resolves it when the slot is actually running this
    request, so the eviction event can name the backend task.
    """
    try:
        records = getattr(srv, "local_dispatch_records", None)
        if not isinstance(records, dict):
            return
        record = records.get(record_key)
        if not isinstance(record, dict):
            return
        slot_id = _abandoned_slot_lookup(session_key, endpoint)
        if _abandoned_slot_is_real_id(slot_id):
            record["slot_id"] = int(slot_id)  # type: ignore[arg-type]
        if _abandoned_slot_is_real_id(record.get("slot_id")):
            _stamp_llama_task_identity(record)
    except Exception:
        pass


def _stamp_llama_task_identity(record: dict | None) -> None:
    """Store the record's llama task id (and its reason when unavailable).

    The task id is looked up for the record's **own** pinned ``slot_id``, so a
    record whose slot was never resolved keeps the explicit ``None`` markers of
    a record created outside the guarded routing path (AC10 fallback), instead
    of claiming an association it does not have.

    Both fields are overwritten: a resolved id clears a previously recorded
    reason, and an unresolved one keeps the reason for the eviction line
    (AC10c — a known slot never reports a bare ``unknown``). Never raises.
    """
    if not isinstance(record, dict):
        return
    slot_id = record.get("slot_id")
    if not _abandoned_slot_is_real_id(slot_id):
        return
    try:
        # Lazy import (as everywhere else in this module) to keep the module
        # import graph free of the server package; the resolver itself reads the
        # already-cached ``/slots`` snapshot and never issues an upstream query
        # (AC10b — llama-server holds ``/slots`` >15 s during a prefill,
        # LP-0MUXTW4MD003TVIC).
        from proxy import observability as _observability

        task_id, reason = _observability.slot_task_id_from_cache(int(slot_id))
        if task_id is not None:
            record["llama_task_id"] = task_id
            record["llama_task_id_reason"] = None
        else:
            record["llama_task_id"] = None
            record["llama_task_id_reason"] = reason
    except Exception:
        pass


def _log_abandoned_slot_recorded(
    logger,
    entry: Mapping[str, Any] | None,
    slot_source: str,
    session_id: str | None,
    endpoint: str | None,
) -> None:
    """Emit one ``abandoned_slot_recorded`` line carrying the provenance.

    ``progress_observed=`` and ``class=`` are appended **after** every
    pre-existing key (``ttl_s=`` last of them), matching the append-only
    evidence convention the accepted-eviction line established
    (LP-0MWKQJHSM000CI6W), so a deployed positional parser is unaffected and a
    reader can tell a starved abandonment from a genuine one without joining
    the eviction line (LP-0MXAZWA50007O7SI AC1). An entry that carries no
    evidence renders the conservative ``progress_observed=no class=genuine``.
    """
    if entry is None:
        return
    try:
        if logger is None:
            return
        logger.info(
            "abandoned_slot_recorded session=%s endpoint=%s slot=%s "
            "slot_source=%s reason=%s ttl_s=%.0f "
            "progress_observed=%s class=%s",
            session_id if session_id else "unknown",
            endpoint or "default",
            entry.get("slot_id"),
            slot_source,
            entry.get("reason"),
            entry.get("ttl_seconds", 0.0),
            "yes" if entry.get("progress_observed") else "no",
            entry.get("class") or ABANDONMENT_CLASS_GENUINE,
        )
    except Exception:
        pass


#: Cached-token ratio at or above which a local dispatch counts as a
#: warm-cache request for the re-scoped AC2 first-byte metric
#: (LP-0MV6CFMU9005WU2E). Matching the routing intent: a request whose prompt
#: is largely served from the prompt cache is warm.
_WARM_CACHE_RATIO_THRESHOLD = 0.5


def _classify_cache_state(cached_ratio: float, source: str | None = None) -> str:
    """Return the cache-state label for a local dispatch's routing ratio.

    Labels:

    - ``"restored"`` — the ratio was seeded from a persisted slot snapshot and
      reaches the warm threshold, i.e. a restored-prefix win
      (LP-0MVGD9YXH008O304 AC4);
    - ``"warm"`` — *cached_ratio* >= _WARM_CACHE_RATIO_THRESHOLD;
    - ``"cold"`` — a numeric ratio below the threshold;
    - ``"unknown"`` — no usable ratio (missing / non-numeric / NaN): an
      absence of evidence, which must never be readable as a measured cold
      cache (LP-0MXHNAWEG000Y9OE, parent LP-0MXHMKB22000800T).

    Keeping ``restored`` distinct from ``warm`` lets reporting separate
    restored-prefix wins from genuine prompt-cache hits. A restored ratio
    below the warm threshold classifies cold so a weak credit never inflates
    the restored/warm statistics.

    Fail-open: non-numeric / NaN / missing values classify UNKNOWN so a
    predicted ``0.0`` placeholder is not mistaken for a measurement. Note that
    this helper only sees a value, so a caller that can distinguish "never
    recorded" from "recorded as 0.0" must do so itself
    (``_lookup_dispatch_cache_state`` does, via
    ``provider._has_cached_ratio``).
    """
    try:
        warm = float(cached_ratio) >= _WARM_CACHE_RATIO_THRESHOLD
    except (TypeError, ValueError):
        return "unknown"
    if math.isnan(float(cached_ratio)):
        return "unknown"
    if warm and source == "restored":
        return "restored"
    return "warm" if warm else "cold"


def _dispatch_cache_ratio_basis(
    cache_state: str | None, window_ratio_basis: str | None
) -> str:
    """Return the provenance marker for a dispatch line's cache fields.

    ``cache_ratio_basis`` says whether the ratio the line reports is
    **evidence** or a **prediction**, so a predicted ``cached_ratio=0.000`` can
    never again be read as "the cache stopped working"
    (LP-0MXHNAWEG000Y9OE, parent AC1):

    - ``"measured"`` — the same resolution that priced the line
      (``prefill_eta.resolve_window_ratio``) produced a measurement; the
      measurement always outranks the prediction;
    - ``"unavailable"`` — there is no ratio at all (``cache_state=unknown``
      with no measurement): nothing was measured and nothing was predicted;
    - ``"predicted"`` — a routing ratio exists but no measurement does.

    Pure and side-effect free: it never prices anything (parent AC4).
    """
    if window_ratio_basis == "measured":
        return "measured"
    if cache_state == "unknown":
        return "unavailable"
    return "predicted"


def _lookup_dispatch_cache_state(model_name: str, session_id: str | None):
    """Return ``(cache_state, cached_ratio)`` for a local dispatch.

    Reads the routing cached-token ratio for ``(model_name, session_id)``
    (``provider._get_cached_ratio`` — 0.0 when absent/unknown) together with
    its provenance label, so a ratio seeded from a persisted slot snapshot is
    reported as ``restored`` rather than ``warm`` (LP-0MVGD9YXH008O304 AC4).
    Feeds the ``dispatch_first_byte_ms`` log line so warm-cache dispatches are
    identifiable and the warm-cache p99 can be measured
    (LP-0MV6CFMU9005WU2E).

    An **unrecorded** ratio is ``unknown``, never ``cold``
    (LP-0MXHNAWEG000Y9OE): no evidence is not a measurement. A recorded
    ``0.0`` still classifies ``cold``. The returned ratio keeps its priced
    meaning — the ``0.0`` conservative fallback — so pricing is unchanged.
    Never raises: the metric path must not break the streaming loop (provider
    failures resolve to unknown/0.0).
    """
    try:
        from proxy.provider import (
            _get_cached_ratio,
            _get_cached_ratio_source,
            _has_cached_ratio,
        )

        ratio = float(_get_cached_ratio(model_name, session_id) or 0.0)
        source = _get_cached_ratio_source(model_name, session_id)
        recorded = _has_cached_ratio(model_name, session_id)
    except Exception:
        return "unknown", 0.0
    if not recorded:
        return "unknown", ratio
    # A recorded placeholder 0.0 is a prediction, not a measurement: a seeded
    # predicted cold value must never be stamped ``cold`` (LP-0MXHMKB22000800T
    # AC1). A measured 0.0 (source ``usage``) is evidence and still classifies
    # ``cold``; any recorded positive ratio keeps today's warm/restored/cold
    # classification (labelled ``cache_ratio_basis=predicted``).
    if ratio == 0.0 and source != "usage":
        return "unknown", ratio
    return _classify_cache_state(ratio, source), ratio


async def _query_prefill_progress(
    srv,
    llama_port: int,
    model_name: str | None = None,
    slot_id: int | None = None,
    endpoint: str | None = None,
) -> tuple[int | None, bool]:
    """Observe llama-server prefill state: ``(progress, alive)``.

    Non-blocking: every query is wrapped in ``asyncio.wait_for`` using the
    same ``STATUS_QUERY_TIMEOUT`` (default 1.0s) pattern as the
    ``/llama/local/status`` endpoint, so the stream loop is never blocked
    waiting on llama-server.

    When *endpoint* is provided, the queries target that specific
    llama-server instance (LP-0MRPILSMW004T4H8). Otherwise the legacy
    ``localhost:{llama_port}`` URL is used.

    Progress sources, in preference order:

    1. Per-slot: ``/slots`` -> per-slot state from ``_query_slots_progress``
       (``n_past`` / ``n_prompt_tokens_processed`` when the build reports
       them, plus the ``is_processing`` liveness flag).
    2. Per-slot log tail: ``get_slot_prefill_progress()`` -> the
       ``n_tokens`` parsed from llama-server's ``slot update_slots … prompt
       processing progress, n_tokens = N`` stderr lines. This is the
       measured source on llama.cpp b8782, which removed the numeric
       ``/slots`` fields but still emits the progress line
       (LP-0MW8VO2HT007Y1VQ, LP-0MW8VPXNZ007T0J2).
    3. Aggregate: ``query_llama_status()`` -> ``kv_cache_tokens`` (or
       ``n_past`` if present).

    Returns ``(progress, alive)``:

    - *progress* is the latest observed prefill progress (``None`` when no
      numeric progress can be observed).
    - *alive* is True when the slot is observed actively processing
      (``is_processing`` or a fresh log progress line), even when the
      llama.cpp build exposes no numeric progress fields (b8782 removed
      ``n_past``/``n_prompt_tokens_processed`` from ``/slots``;
      LP-0MSUO5Z0K007HBSS). This lets the caller extend the lease on
      liveness rather than progress advance alone.

    When progress is unobservable AND the slot is not observed processing,
    a throttled warning is logged so silent query failures are visible in
    production (LP-0MSUO5Z0K007HBSS AC2).
    """
    timeout = float(os.environ.get("STATUS_QUERY_TIMEOUT", "1.0"))
    alive = False

    if slot_id is not None:
        try:
            from proxy.observability import _query_slots_progress

            # LP-0MVP7525P008RXMF AC2: this probe runs *during* the prefill it
            # observes, so it must never traverse the router (the router
            # serializes /slots behind the busy child and 500s on cancel).
            # LP-0MVWBXEAI008YZ7B: a definitively unloaded model has nothing
            # to probe — the resolver's (None, None) skip sentinel means no
            # /slots request and no router traversal; fall through to the
            # log-derived and /status sources below.
            _slots_endpoint, _slots_port = _resolve_local_slots_target(
                srv, model=model_name, endpoint=endpoint, router_port=llama_port
            )
            if _slots_port is not None:
                states = await asyncio.wait_for(
                    _query_slots_progress(
                        _slots_port, timeout=timeout, model=model_name,
                        endpoint=_slots_endpoint,
                    ),
                    timeout=timeout + 0.5,
                )
                state = states.get(slot_id)
                if isinstance(state, dict):
                    alive = bool(state.get("processing", False))
                    value = state.get("progress")
                    if isinstance(value, (int, float)) and value >= 0:
                        return int(value), alive
        except Exception:
            pass

        # LP-0MW8VO2HT007Y1VQ / LP-0MW8VPXNZ007T0J2: log-derived per-slot
        # progress. On llama.cpp b8782 ``/slots`` omits n_past/context_tokens,
        # so the measured signal is the ``slot update_slots … n_tokens = N``
        # stderr line. The proxy tails it into ``_slot_progress_cache``;
        # reading it here is what turns the lease extension from an estimate
        # into a measurement. Run the (small, 64 KiB) tail read off the event
        # loop so a slow disk cannot stall the stream loop (AC4).
        try:
            from proxy.observability import get_slot_prefill_progress

            entry = await asyncio.to_thread(get_slot_prefill_progress, slot_id)
            if isinstance(entry, dict):
                n_tokens = entry.get("n_tokens")
                if isinstance(n_tokens, (int, float)) and n_tokens >= 0:
                    return int(n_tokens), True
        except Exception:
            pass

    try:
        from proxy.observability import query_llama_status

        status = await asyncio.wait_for(query_llama_status(), timeout=timeout)
        for key in ("kv_cache_tokens", "n_past"):
            value = status.get(key)
            if isinstance(value, (int, float)) and value > 0:
                return int(value), True
    except Exception:
        pass

    if not alive:
        # LP-0MW8VPH2Q007XPHQ AC2/AC3: count every unobservable poll (a
        # countable rate, not only the throttled log line) and then emit the
        # throttled WARNING so both logging and observability capture it.
        _count_prefill_progress_unobservable()
        _warn_prefill_progress_unobservable(srv)
    return None, alive


_last_prefill_progress_warn_ts = 0.0
"""Monotonic timestamp of the last 'prefill progress unobservable' warning.

Used to throttle the warning to one per ``_PREFILL_WARN_INTERVAL`` seconds so
a permanently-broken progress source cannot spam the log at the 10s poll
cadence (LP-0MSUO5Z0K007HBSS AC2).
"""

_PREFILL_WARN_INTERVAL = 60.0
"""Seconds between repeated 'prefill progress unobservable' warnings."""


def _count_prefill_progress_unobservable() -> None:
    """Increment ``proxy_prefill_progress_unobservable_total`` (fail-soft).

    LP-0MW8VPH2Q007XPHQ AC2: the metric counts every unobservable lease poll;
    the WARNING stays throttled. Imported lazily so ``router_helpers`` stays
    free of a module-level ``proxy.metrics`` dependency and a missing
    prometheus_client can never break the lease path.
    """
    try:
        from proxy.metrics import record_prefill_progress_unobservable

        record_prefill_progress_unobservable()
    except Exception:
        pass


def _warn_prefill_progress_unobservable(srv) -> None:
    """Throttled warning when neither progress source can observe prefill
    progress (per-slot query failed / returned nothing usable, and the
    aggregate status query yielded no token counts).

    The prefill poll runs every ``local_dispatch_lease_prefill_poll_seconds``
    (default 10s) per stream, so without throttling a persistent failure
    would emit a warning every poll. Warn at most once per
    ``_PREFILL_WARN_INTERVAL`` seconds (LP-0MSUO5Z0K007HBSS AC2).
    """
    global _last_prefill_progress_warn_ts
    now = time.monotonic()
    if now - _last_prefill_progress_warn_ts < _PREFILL_WARN_INTERVAL:
        return
    _last_prefill_progress_warn_ts = now
    try:
        srv.logger.warning(
            "prefill_progress_unobservable: no per-slot or aggregate prefill "
            "progress; lease extension relies on the adaptive acquisition "
            "estimate and liveness signal"
        )
    except Exception:
        pass


async def _extend_lease_during_prefill(
    srv,
    session_key: str,
    *,
    endpoint: str | None = None,
    llama_port: int,
    model_name: str | None = None,
    slot_id: int | None = None,
    last_progress: int = 0,
    prefill_in_flight: bool = False,
) -> tuple[int, bool]:
    """Observe prefill state and extend the dispatch lease while advancing.

    During the prefill phase of an explicit-session request (dispatched, no
    stream data chunks yet), llama-server reports per-slot state that
    advances as the cache prefill progresses. While the slot is observed
    alive (``is_processing``) or the reported progress advances, the
    session's dispatch lease ``expires_at`` is pushed out to
    ``now + safety buffer`` so a very large prefill — beyond the adaptive
    token-estimate cap of 1500s — cannot lose its lease mid-prefill
    (LP-0MSE05J53004C6EL).

    When *endpoint* is provided, the dispatch record lookup uses a
    per-endpoint key so the correct server's lease is extended
    (LP-0MRPILSMW004T4H8).

    Extension triggers:

    - **Progress advance** — observed numeric progress (per-slot
      ``n_past``/``n_prompt_tokens_processed`` or aggregate
      ``kv_cache_tokens``) is greater than *last_progress*.
    - **Liveness** — the slot is observed processing (``is_processing``)
      while no numeric progress is reported (LP-0MUXQ5QL40027VZ4). This is
      the only usable *lease* signal on the deployed llama.cpp b8782 build,
      which removed the numeric per-slot fields. Liveness extends
      ``expires_at`` only — it is a bounded signal, **not progress**
      (LP-0MXQ2WW6F002HIPI): it never refreshes ``last_progress_ts``, so a
      record whose only signal is liveness is released by the no-progress
      watchdog after ``local_dispatch_no_progress_timeout_seconds`` and
      bounded by the no-first-byte hold cap.
    - **In-flight request** — *prefill_in_flight* is True, i.e. the caller
      still holds an open, error-free upstream request that is awaiting its
      first byte (LP-0MUXTW4MD003TVIC). This is the *only* reliable
      prefill-phase liveness signal under load: llama-server holds ``/slots``
      for the duration of a prompt-processing batch (measured 8.7s, then
      >15s), so the per-slot query times out at ``STATUS_QUERY_TIMEOUT`` and
      ``is_processing`` is unobservable; a queued request's slot additionally
      reports ``is_processing=False``. Relying on ``/slots`` alone left the
      extension a no-op in exactly the heavy-load case it targets. The hard
      ``local_dispatch_max_prefill_seconds`` ceiling remains the wedge bound.
      The in-flight trigger is accepted **only for the caller's own
      session** — ``local_prefill_in_flight`` is process-wide, so session A's
      open request must never refresh session B's lease
      (LP-0MVKUKFSO008GI6O AC2).

    Extension is scoped to the caller's own record: the record is addressed by
    ``_dispatch_lease_key(endpoint, session_key)``, which embeds the session,
    and only that record is mutated.

    An open request is **not** progress. The in-flight trigger pushes
    ``expires_at`` out but does **not** refresh ``last_progress_ts``, so a
    genuinely progress-less in-flight record is still released by the
    ``local_dispatch_no_progress_timeout_seconds`` (180s) watchdog
    (LP-0MVKUKFSO008GI6O AC4). Refreshing the no-progress clock on the
    in-flight signal alone is what sustained the 2026-10-23 ~4 h wedge:
    ``lease_extended_during_prefill progress=None alive=False in_flight=True``
    repeated every 10s defeated the watchdog while no byte was ever produced.
    Only observed numeric progress or delivered client bytes count as
    progress. Liveness extends the lease but does not count as progress
    (LP-0MXQ2WW6F002HIPI): ``/slots`` can report a pinned/queued task as
    processing or be stale, so a liveness-only record is released by the
    no-progress watchdog instead of surviving until the ETA or max-prefill
    bound.

    Liveness cannot hold a lease indefinitely: the extension is bounded by
    the no-first-byte hold cap (LP-0MVOJ6KAW004EBV0), and because liveness
    does not refresh ``last_progress_ts`` the no-progress watchdog releases
    a liveness-only record after the configured timeout; the
    ``local_dispatch_max_prefill_seconds`` ceiling in
    ``_watchdog_no_progress`` remains the hard backstop once total active
    time exceeds it (LP-0MUCEFB8E003YVFF wedge protection,
    LP-0MXQ2WW6F002HIPI).

    Returns ``(last_progress, extended)``:

    - *last_progress* is the latest numeric progress the caller should pass
      back on the next poll so numeric extension stops when progress stalls.
      When only liveness is observable the caller's previous baseline is
      returned unchanged (never ``None``).
    - *extended* is True when ``expires_at`` was pushed out.

    When progress is unobservable AND the slot is not alive, the lease is
    left untouched — it keeps the adaptive token-estimate value applied at
    acquisition rather than being dropped (fallback). When disabled
    (``local_dispatch_lease_prefill_poll_seconds: 0``) this is a no-op.

    LP-0MVOJ6KAW004EBV0 AC1 (fairness hold cap): regardless of which signal
    would have extended the lease, once the record's total first-byte-less
    hold reaches ``local_dispatch_no_first_byte_hold_seconds`` (default
    ``local_prefill_deadline_seconds + buffer``) the extension is refused and
    the dispatch record + ``local_prefill_in_flight`` marker are released so
    a queued session is admitted. A record that already delivered a first
    byte is not capped here (AC2 handles between-turn fairness).
    """
    poll_seconds, buffer_seconds = _get_prefill_lease_config(srv)
    if poll_seconds <= 0 or buffer_seconds <= 0:
        return last_progress, False

    progress, alive = await _query_prefill_progress(
        srv, llama_port, model_name=model_name, slot_id=slot_id,
        endpoint=endpoint,
    )
    advancing = progress is not None and progress > last_progress
    # LP-0MUXQ5QL40027VZ4: extend on a numeric progress advance OR on
    # observed liveness during the prefill phase. On the deployed b8782
    # build numeric progress is unobservable, so liveness is the only usable
    # *lease* signal; the max-prefill ceiling in `_watchdog_no_progress` still
    # bounds a wedged slot. Liveness-only extension was removed in
    # LP-0MUCEFB8E003YVFF on the assumption that numeric progress would be
    # available — it is not, so the removal turned every long prefill into a
    # watchdog kill. LP-0MXQ2WW6F002HIPI: liveness extends the lease ONLY —
    # it is not progress and never refreshes the no-progress clock below.
    # LP-0MUXTW4MD003TVIC: extend while the upstream request is demonstrably
    # still in flight (``prefill_in_flight``), even when /slots is unobservable.
    # `/slots` blocks for the whole prompt-processing batch, so without this
    # the extension never fired under load and the watchdog killed every
    # prefill/queue wait at 180s. The max-prefill ceiling still bounds a wedge.
    # LP-0MVKUKFSO008GI6O AC2: the in-flight signal is only usable when the
    # marker belongs to *this* session — ``local_prefill_in_flight`` is a
    # process-wide map, so another session's open request must never keep this
    # record's lease alive ("truthful lease and in-flight accounting").
    in_flight_own = False
    if prefill_in_flight:
        try:
            _markers = getattr(srv, "local_prefill_in_flight", None)
            in_flight_own = bool(_markers) and session_key in _markers
        except Exception:
            in_flight_own = False

    # Preserve the caller's numeric baseline when only liveness is observed.
    observed_progress = progress if progress is not None else last_progress
    hold_cap_seconds = _get_no_first_byte_hold_seconds(srv)
    extended = False
    hold_capped = False
    try:
        lock = getattr(srv, "local_dispatch_records_lock", None)
        if lock is not None:
            async with lock:
                # LP-0MVKUKFSO008GI6O AC2: the extension is scoped to the
                # caller's own session record (``_dispatch_lease_key`` embeds
                # the session), so session A's dispatch can never refresh
                # session B's lease — the two-session isolation is guaranteed
                # by key construction, not by incidental absence of markers.
                record_key = _dispatch_lease_key(endpoint, session_key)
                record = srv.local_dispatch_records.get(record_key)
                if record is not None and record.get("active"):
                    now = time.monotonic()
                    # LP-0MVOJ6KAW004EBV0 AC1: cap the total no-first-byte
                    # hold regardless of the extension signal (progress,
                    # liveness or in-flight). A record that already delivered
                    # its first byte is not capped here.
                    if hold_cap_seconds > 0 and not record.get("first_byte_seen"):
                        _hold_started = record.get(
                            "no_first_byte_hold_started_at"
                        )
                        if _hold_started is None:
                            _hold_started = record.get("started_at")
                        try:
                            _hold_started = float(_hold_started)
                        except (TypeError, ValueError):
                            _hold_started = None
                        if (
                            _hold_started is not None
                            and now - _hold_started >= hold_cap_seconds
                        ):
                            hold_capped = True
                    if hold_capped:
                        try:
                            srv.logger.info(
                                "lease_hold_cap_exceeded session=%s held_s=%.1f "
                                "bound_s=%.0fs progress=%s alive=%s in_flight=%s",
                                session_key if session_key else "unknown",
                                max(0.0, now - (_hold_started or now)),
                                hold_cap_seconds,
                                progress,
                                alive,
                                in_flight_own,
                            )
                        except Exception:
                            pass
                    elif advancing or alive or in_flight_own:
                        record["expires_at"] = now + buffer_seconds
                        if progress is not None:
                            record["last_progress"] = progress
                        # LP-0MVKUKFSO008GI6O AC4: an open request is not
                        # progress. The in-flight signal (``prefill_in_flight``)
                        # extends the lease but must NOT refresh the no-progress
                        # clock, otherwise a wedged in-flight prefill defeats the
                        # 180s watchdog and holds the pool for hours (2026-10-23
                        # incident; ``last_progress_ts`` was refreshed every 10s
                        # with ``progress=None alive=False in_flight=True``).
                        # LP-0MXQ2WW6F002HIPI: liveness is likewise NOT
                        # progress — ``/slots`` can report a pinned/queued task
                        # as processing or go stale, so a liveness-only
                        # observation extends ``expires_at`` only (bounded by
                        # the no-first-byte hold cap and the max-prefill
                        # ceiling). The clock advances only on an observed
                        # numeric progress advance (delivered client bytes
                        # refresh it in the stream loop); a liveness-only
                        # record is released by ``_watchdog_no_progress`` at
                        # the no-progress timeout.
                        if advancing:
                            record["last_progress_ts"] = now
                        extended = True
                        # LP-0MW8VOKB9002W2C1 AC1: distinguish a measured-
                        # progress extension from a liveness-only or in-flight-only
                        # one so the window can be analysed by reason.
                        _extend_reason = (
                            "measured_progress" if advancing
                            else ("liveness" if alive else "in_flight")
                        )
                        try:
                            srv.logger.info(
                                "lease_extended_during_prefill session=%s progress=%s "
                                "alive=%s in_flight=%s reason=%s buffer=%.0fs",
                                session_key if session_key else "unknown",
                                progress,
                                alive,
                                in_flight_own,
                                _extend_reason,
                                buffer_seconds,
                            )
                            if advancing:
                                # Parent AC2: a bounded extension based on measured
                                # tokens, logged under its own name so the rate is
                                # directly countable.
                                srv.logger.info(
                                    "lease_extended_on_measured_progress session=%s "
                                    "progress=%s buffer=%.0fs",
                                    session_key if session_key else "unknown",
                                    progress,
                                    buffer_seconds,
                                )
                        except Exception:
                            pass
    except Exception:
        pass
    if hold_capped:
        # AC1: release the gate at the bound so a queued session is admitted.
        try:
            await _release_unserved_dispatch(
                srv,
                session_key,
                endpoint=endpoint,
                release_reason=NO_FIRST_BYTE_HOLD_CAP_REASON,
                eviction_reason=NO_FIRST_BYTE_HOLD_CAP_REASON,
            )
        except Exception:
            pass
        return observed_progress, False
    return observed_progress, extended


async def _await_first_byte_with_prefill_monitor(
    srv,
    open_coro,
    *,
    timeout: float = 0.0,
    poll_seconds: float = 0.0,
    warn_seconds: float = 30.0,
    session_id: str | None = None,
    endpoint: str | None = None,
    llama_port: int = 8080,
    model_name: str | None = None,
    slot_id: int | None = None,
    request: Request | None = None,
    dispatch_session_id: str | None = None,
) -> tuple:
    """Await the initial upstream response while monitoring prefill progress.

    ``stream_cm.__aenter__()`` blocks until llama-server returns the SSE
    response headers, which for this build arrive with the first token.
    The post-headers prefill-progress poll in the streaming loop therefore
    never runs during a real prefill (LP-0MUCEFC0T009V7ZY).

    This helper races *open_coro* (the first-byte wait) against a periodic
    prefill-progress poll, so that:

    - Progress observed before the first byte extends the dispatch lease via
      ``_extend_lease_during_prefill`` (numeric progress advance OR observed
      slot liveness — LP-0MUXQ5QL40027VZ4; liveness was briefly removed in
      LP-0MUCEFB8E003YVFF and restored because b8782 exposes no numeric
      prefill progress). Crucially, because the poll below only runs while
      *open_task* is still pending, it also passes ``prefill_in_flight=True``
      — the in-flight request itself is the authoritative prefill-phase
      liveness signal when ``/slots`` is unobservable under load
      (LP-0MUXTW4MD003TVIC).
    - A distinct ``prefill_wait_exceeds_threshold`` warning is emitted once
      the initial wait exceeds *warn_seconds*, making a long pre-header wait
      visible in production (previously this path was silent).
    - *timeout* bounds the total wait (``local_dispatch_max_prefill_seconds``);
      exceeding it raises ``asyncio.TimeoutError`` so the caller can abort the
      request with a retryable status.

    *open_coro* is awaited directly (no polling, no timeout) when both
    *poll_seconds* and *timeout* are non-positive, preserving the previous
    behaviour for disabled configurations.

    LP-0MVLFVY6K003VYEL: when *request* is given, each poll tick also checks
    ``request.is_disconnected()``. A prefill emits no chunks, so the
    post-first-byte disconnect checks never run while the dispatch awaits its
    first byte — a client that died mid-prefill previously left its dispatch
    record and ``local_prefill_in_flight`` marker behind until the
    ``idle_timeout`` sweep (~5.5-6 min), refusing other sessions with
    ``reason=local_lease_active``. On a *confirmed* disconnect
    (``is_disconnected()`` returning True — never inferred from elapsed time)
    the dispatch is released via ``_release_client_disconnect_dispatch``
    (reason ``client_disconnect``) and ``ClientDisconnectedDuringPrefillError`` is
    raised. The check rides the existing poll cadence, so no extra task is
    created; with polling disabled (``poll_seconds <= 0``) the disconnect
    reaper's cancellation + verdict covers the same case.

    *dispatch_session_id* is the session key used for the release above and
    defaults to *session_id*; the router passes the real session id there even
    for non-explicit sessions, whose dispatch records are keyed by it.

    The pending *open_coro* task is cancelled if this helper is cancelled or
    raises, so a timed-out first-byte wait never leaks an upstream stream.
    """
    _release_key = dispatch_session_id or session_id
    open_task = asyncio.ensure_future(open_coro)
    waited = 0.0
    warned = False
    last_progress = 0
    try:
        while True:
            if timeout > 0:
                remaining = timeout - waited
                if remaining <= 0:
                    raise TimeoutError()
                step = min(poll_seconds, remaining) if poll_seconds > 0 else remaining
            else:
                step = poll_seconds if poll_seconds > 0 else None

            if step is None:
                # No polling and no timeout: await directly.
                return await open_task

            done, _pending = await asyncio.wait({open_task}, timeout=step)
            if open_task in done:
                return open_task.result()

            waited += step

            # Client-dead prefill release (LP-0MVLFVY6K003VYEL). A local
            # prefill emits no chunks, so the in-loop disconnect check in
            # ``stream_generator`` cannot see a client that disappeared while
            # the dispatch awaited its first byte. Poll on the same cadence as
            # the lease extension (no new background task) and release the
            # dispatch on a *confirmed* disconnect. Only an explicit
            # ``is_disconnected()`` True releases — never elapsed time — so a
            # live but slow prefill (>180 s) is never cut short here.
            if request is not None and poll_seconds > 0:
                _client_gone = False
                try:
                    _client_gone = await request.is_disconnected()
                except Exception:
                    _client_gone = False
                if isinstance(_client_gone, bool) and _client_gone:
                    try:
                        srv.logger.info(
                            "client_disconnect_during_prefill session=%s "
                            "waited=%.0fs slot=%s",
                            _release_key or "unknown",
                            waited,
                            slot_id,
                        )
                    except Exception:
                        pass
                    _release_client_disconnect_dispatch(
                        srv, _release_key, endpoint=endpoint, request=request
                    )
                    raise ClientDisconnectedDuringPrefillError(_release_key)

            # Poll prefill progress and extend the lease. The request is
            # still awaiting its first byte (open_task is pending), so it is
            # in flight: that alone is a valid liveness signal even when
            # /slots times out (LP-0MUXTW4MD003TVIC).
            if session_id:
                try:
                    last_progress, _extended = await _extend_lease_during_prefill(
                        srv,
                        session_id,
                        endpoint=endpoint,
                        llama_port=llama_port,
                        model_name=model_name,
                        slot_id=slot_id,
                        last_progress=last_progress,
                        prefill_in_flight=True,
                    )
                except Exception:
                    pass

            # Observable event once the initial wait exceeds the threshold.
            if warn_seconds > 0 and not warned and waited >= warn_seconds:
                warned = True
                try:
                    srv.logger.warning(
                        "prefill_wait_exceeds_threshold session=%s waited=%.0fs "
                        "progress=%s",
                        session_id or "unknown",
                        waited,
                        last_progress,
                    )
                except Exception:
                    pass
    except BaseException:
        if not open_task.done():
            open_task.cancel()
        raise


def _dispatch_credit_tokens(record) -> list | None:
    """Return the outstanding credit tokens of a dispatch record (or ``None``).

    Parent LP-0MVWF78QK0060TZH **AC1/AC2** (implementation child
    LP-0MVYWLBV70018ZZB) combines with the per-dispatch identity of
    LP-0MVYZEYZY003IQAH: a dispatch record is keyed ``(endpoint, session)``, so
    a session's overlapping dispatches (a single-flight duplicate, a queued
    sibling, a back-to-back next turn) all share one record. Each dispatch takes
    one ``local_active_queries`` credit and one token, and the record keeps the
    outstanding ones in ``dispatch_credits`` (oldest first) so that *every*
    credit can be released exactly once even though there is only one record.

    ``None`` means the record predates the credit list (a legacy record, or a
    hand-built record in a test): callers fall back to the pre-change
    one-credit-per-record behaviour.
    """
    if not isinstance(record, dict):
        return None
    credits = record.get("dispatch_credits")
    if not isinstance(credits, list):
        return None
    return list(credits)


def _dispatch_streaming_tokens(record) -> list | None:
    """Return the record's tokens whose stream has not finished (or ``None``).

    Parent LP-0MWMSQR3O002YNPW **AC1/AC2**, implementation child
    LP-0MWNHBFN6000GH2J. ``streaming_dispatch_tokens`` is the subset of
    ``dispatch_credits`` whose dispatch has *not* yet emitted its response's
    terminal chunk. A token is added when the dispatch takes its credit
    (:func:`_try_acquire_local_dispatch` /
    :func:`_increment_local_active_queries`) and removed when the response's
    terminal chunk is seen, so a reader can tell a finished-but-not-yet-
    released turn from genuinely in-flight work without a timestamp heuristic.

    The marker deliberately leaves ``active`` and ``dispatch_credits``
    untouched: clearing ``active`` at the terminal chunk would flip the branch
    key in :func:`_try_acquire_local_dispatch` (an ``active: true`` record
    appends a credit, an inactive one is overwritten) and could lose an
    outstanding credit while it is still held, breaking exactly-once release.

    ``None`` means the record predates the marker (a legacy record, or a
    hand-built record in a test): callers must keep the pre-change behaviour,
    which is keyed on ``active`` alone.
    """
    if not isinstance(record, dict):
        return None
    streaming = record.get("streaming_dispatch_tokens")
    if not isinstance(streaming, list):
        return None
    return list(streaming)


def _prune_streaming_dispatch_tokens(record) -> None:
    """Drop streaming tokens whose credit the record no longer holds.

    AC2 invariant (LP-0MWNHBFN6000GH2J): ``streaming_dispatch_tokens`` is
    always a subset of ``dispatch_credits``. Every credit claim prunes the
    streaming set inside the *same* critical section, so a released credit can
    never leave a streaming token behind — the teardown half of the lifecycle.
    """
    if not isinstance(record, dict):
        return
    streaming = record.get("streaming_dispatch_tokens")
    if not isinstance(streaming, list):
        return
    credits = _dispatch_credit_tokens(record)
    if credits is None:
        # No credit list to be a subset of (legacy/hand-built record): leave
        # the marker untouched rather than inventing a subset relation.
        return
    held = set(credits)
    record["streaming_dispatch_tokens"] = [
        token for token in streaming if token in held
    ]
    # LP-0MXQ2SNLK007S65X AC1: stamp the moment the streaming set became
    # empty so the sweep can reconcile a finished-but-unreleased record after
    # one sweep interval. Every mutation of the streaming set routes through
    # here (or calls :func:`_sync_streaming_idle_stamp` directly).
    _sync_streaming_idle_stamp(record)


def _sync_streaming_idle_stamp(record) -> None:
    """Maintain ``streaming_idle_since`` from the streaming-token set.

    LP-0MXQ2SNLK007S65X AC1/AC3: ``streaming_idle_since`` is the monotonic time
    a record last held **no** live streaming token (marker present and empty),
    the clock the sweep's bounded reconciliation reads. Cleared the moment any
    token is live again, so a record with a real streaming credit can never be
    reconciled. A record without a ``streaming_dispatch_tokens`` marker (legacy
    or hand-built) keeps no stamp — there is no evidence either way.
    """
    if not isinstance(record, dict):
        return
    streaming = record.get("streaming_dispatch_tokens")
    if not isinstance(streaming, list):
        return
    if streaming:
        record.pop("streaming_idle_since", None)
    else:
        record.setdefault("streaming_idle_since", time.monotonic())


def _prune_finished_dispatch_credits(
    srv,
    record_key,
    record,
    *,
    exclude_token: int | None = None,
) -> int:
    """Drop the credits of finished turns from an active record's credit list.

    LP-0MXQ2SM1E000LW1Z **AC1/AC2/AC3** (parent LP-0MXQ2S74L0063ED9). A
    completed turn whose teardown was skipped (a client close during
    post-stream cleanup, the ``CancelledError`` class of leak) leaves its
    credit behind: the record stays ``active`` forever while every later turn
    of the session appends and releases only its own credit, so one leaked
    credit pins the record and poisons every subsequent turn.

    When a later turn of the same session *joins* an already-active record,
    every credit whose token is out of ``streaming_dispatch_tokens`` has
    reached its response's terminal chunk without its release ever being
    claimed — the credit is finished, so it is dropped here. Its counter
    share (the ``local_active_queries`` increment it took and never
    released) is reclaimed in the *same* critical section, so the counter
    keeps matching the record set and the recovery loop has nothing to clamp
    (the LP-0MW0TLPOR002TAFO invariant).

    A live sibling's credit is never pruned: a token still in the streaming
    set is in-flight work (prefill or generation) and stays untouched, as do
    *exclude_token* — the joining request's own prior token (an in-request
    re-acquisition) — and marker-less legacy records, where finished-versus-
    live is not decidable and the pre-change behaviour is kept.

    The dropped tokens move to ``pruned_dispatch_tokens`` (a tombstone), so
    the original dispatch's late exactly-once release
    (:func:`_claim_local_dispatch_credit`) becomes a no-op instead of
    falling into the ``pop(0)`` fallback and consuming a live sibling's
    credit.

    The caller must hold ``local_active_queries_lock`` *and*
    ``local_dispatch_records_lock`` (the order
    :func:`_try_acquire_local_dispatch` uses). Returns the number of credits
    pruned (the count still on the record is logged alongside, per AC3).
    """
    if not isinstance(record, dict):
        return 0
    streaming = _dispatch_streaming_tokens(record)
    if streaming is None:
        # Legacy/hand-built record with no marker: finished-versus-live is
        # not decidable, so nothing is pruned (conservative).
        return 0
    credits = _dispatch_credit_tokens(record)
    if credits is None:
        return 0
    streaming_set = set(streaming)
    pruned = [
        token
        for token in credits
        if token not in streaming_set and token != exclude_token
    ]
    if not pruned:
        return 0
    remaining = [token for token in credits if token not in set(pruned)]
    record["dispatch_credits"] = remaining
    tombstone = record.get("pruned_dispatch_tokens")
    if not isinstance(tombstone, list):
        tombstone = []
    for token in pruned:
        if token not in tombstone:
            tombstone.append(token)
    record["pruned_dispatch_tokens"] = tombstone
    # Invariant LP-0MWNHBFN6000GH2J AC2: the streaming set stays a subset of
    # the held credits (pruned tokens are out of the streaming set by
    # construction, but re-assert it defensively).
    _prune_streaming_dispatch_tokens(record)
    # The pruned credits' counter increments were never released; reclaim
    # them here so ``local_active_queries`` keeps matching the record set.
    srv.local_active_queries = max(0, srv.local_active_queries - len(pruned))
    try:
        srv.logger.info(
            "dispatch_credits_pruned session=%s record=%s pruned=%d remaining=%d",
            _dispatch_key_session_id(record_key) or "unknown",
            record_key,
            len(pruned),
            len(remaining),
        )
    except Exception:
        pass
    return len(pruned)


def _add_streaming_dispatch_token(record, token) -> None:
    """Mark *token*'s dispatch as streaming (it just took its credit)."""
    if not isinstance(record, dict) or not isinstance(token, int):
        return
    streaming = record.get("streaming_dispatch_tokens")
    if not isinstance(streaming, list):
        streaming = []
    if token not in streaming:
        streaming = [*streaming, token]
    record["streaming_dispatch_tokens"] = streaming
    _prune_streaming_dispatch_tokens(record)


def _mark_request_stream_finished(request) -> None:
    """Set the per-request guard that prevents a double terminal-chunk mark."""
    if request is None:
        return
    try:
        request._local_dispatch_stream_finished = True
    except Exception:
        pass


def _reset_request_stream_finished(request) -> None:
    """Clear the per-request guard when this request takes a new dispatch."""
    if request is None:
        return
    try:
        request._local_dispatch_stream_finished = False
    except Exception:
        pass
    try:
        # LP-0MXQ2SJNQ004OGE4: a new dispatch has its own lease, so the
        # terminal-chunk logical-release guard and any completion snapshot
        # plan stashed for the previous dispatch no longer apply.
        request._local_dispatch_released = False
        request._local_completion_plan = None
    except Exception:
        pass


async def _mark_local_dispatch_stream_finished(
    srv,
    session_key: str | None,
    endpoint: str | None = None,
    request=None,
) -> bool:
    """Mark this dispatch's response stream finished (terminal chunk reached).

    LP-0MWNHBFN6000GH2J **AC1**: the dispatch's existing credit token leaves the
    record's ``streaming_dispatch_tokens`` set the moment its response reaches
    the terminal chunk. The credit itself is untouched — ``active`` stays
    ``True`` and the token stays in ``dispatch_credits`` until teardown claims
    it — so exactly-once release is unchanged (AC3): this function never
    releases a ``local_active_queries`` credit and never clears ``active``.

    *request* carries the per-dispatch credit token
    (LP-0MVYZEYZY003IQAH) and the per-request guard: once a request has marked
    its stream finished, a repeated terminal-chunk detection (a second
    ``finish_reason`` chunk, a synthetic ``[DONE]``) is a no-op, so the token
    cannot be removed twice. When the same request later takes a *new* dispatch
    the acquisition paths clear the guard again.

    LP-0MXQ2SMT6007VI1X **AC1**: when this call removes the record's *last*
    streaming token, the session's ``local_prefill_in_flight`` marker is
    popped in the same critical section — the terminal chunk releases the
    prefill hold immediately instead of waiting for the record's eventual
    deletion, so a completed-but-unreleased lease cannot hold the prefill
    gate. While a sibling dispatch of the same session is still streaming,
    its token keeps the marker (AC3 — serialisation preserved). The pop is
    followed by a contention-queue wake, like every other marker release.

    Best-effort (AC6): a missing registry, a legacy record without the marker,
    an unidentifiable dispatch or any unexpected error is logged and leaves the
    record counting — the conservative outcome, because a record that still
    counts only costs the requester a slot for the remaining teardown window,
    while a wrongly-marked record would let a concurrent dispatch past the gate.

    Returns ``True`` only when this call actually removed a streaming token.
    """
    try:
        if request is not None and getattr(
            request, "_local_dispatch_stream_finished", False
        ):
            # The per-request guard: the terminal chunk was already marked.
            return False
        records = getattr(srv, "local_dispatch_records", None)
        lock = getattr(srv, "local_dispatch_records_lock", None)
        if records is None or lock is None:
            return False
        token = _dispatch_token_from_request(request)
        key = _dispatch_lease_key(endpoint, session_key) if session_key else None
        marked = False
        popped_marker = False
        async with lock:
            record = records.get(key) if key is not None else None
            if not isinstance(record, dict) and session_key is not None:
                # Legacy string-key form (pre per-endpoint keys).
                fallback = records.get(session_key)
                if isinstance(fallback, dict):
                    record = fallback
            if not isinstance(record, dict):
                return False
            streaming = _dispatch_streaming_tokens(record)
            if streaming is None:
                # Legacy record with no marker: keep the ``active``-only shape.
                return False
            if token is None:
                # Untracked caller (no dispatch identity): never guess which
                # dispatch finished, so the record keeps counting.
                return False
            if token in streaming:
                streaming.remove(token)
                record["streaming_dispatch_tokens"] = streaming
                _prune_streaming_dispatch_tokens(record)
                marked = True
                # LP-0MXQ2SMT6007VI1X AC1: the last streaming credit of this
                # record has reached its terminal chunk, so the session has no
                # live prefill work left. Release the prefill hold now rather
                # than waiting for the record's deletion; a sibling dispatch's
                # token keeps the marker (AC3). Inside the records lock so a
                # concurrent acquisition (which re-adds its token and marker
                # in the same critical section) cannot be misreleased.
                if not record.get("streaming_dispatch_tokens"):
                    popped_marker = _pop_prefill_marker(srv, session_key)
        # Idempotent either way: a token that is already absent (a repeated
        # detection, or a credit already released) also satisfies the request.
        _mark_request_stream_finished(request)
        if popped_marker:
            # LP-0MXQ2SMT6007VI1X AC1: releasing the marker can free a
            # prefill slot for queued waiters (LP-0MWM8BQ5H008N3WF), so wake
            # the contention queue like every other marker release path.
            try:
                from proxy.contention_queue import wake

                await wake(1)
            except Exception:
                pass
        return marked
    except Exception as exc:
        try:
            srv.logger.warning(
                "Failed to mark dispatch stream finished for session=%s: %s: %s",
                session_key if session_key else "unknown",
                type(exc).__name__,
                exc,
            )
        except Exception:
            pass
        return False


def _outstanding_dispatch_credits(srv) -> int:
    """Count the counter credits currently held by dispatch records.

    A record without a credit list (legacy/hand-built) counts as one credit
    while it is ``active``, so the count is identical to
    ``_count_active_local_dispatch_records`` for every shape that predates
    multi-dispatch records.
    """
    records = getattr(srv, "local_dispatch_records", None)
    if not isinstance(records, dict):
        return 0
    total = 0
    for record in records.values():
        if not isinstance(record, dict):
            continue
        credits = _dispatch_credit_tokens(record)
        if credits is None:
            if record.get("active"):
                total += 1
        else:
            total += len(credits)
    return total


async def _claim_local_dispatch_credit(
    srv,
    record_key,
    *,
    dispatch_token: int | None = None,
    pop_record: bool = False,
) -> dict | None:
    """Atomically release one counter credit held by a dispatch record.

    Parent LP-0MVWF78QK0060TZH **AC1/AC2** (implementation child
    LP-0MVYWLBV70018ZZB). The counter and the record set are mutated inside a
    *single* critical section — ``local_active_queries_lock`` first, then
    ``local_dispatch_records_lock`` (the order
    :func:`_try_acquire_local_dispatch` uses, so the two can never interleave).
    That pairing is what makes a release exactly-once when two mechanisms race
    for one request: the disconnect release plus ``router._cleanup_after_request``,
    a completed-record sweep plus the completion cleanup, a session eviction
    plus the in-flight request's cleanup. Whichever runs first claims the
    credit; the other finds it gone. The counter therefore never drops below
    the number of credits actually outstanding (AC2).

    One credit is released when either

    * the record still holds an outstanding credit — *dispatch_token* selects
      its own credit (LP-0MVYZEYZY003IQAH), an untracked caller (``None``) or a
      token this record no longer holds releases the oldest outstanding one.
      When credits remain the record stays ``active`` with its attribution
      moved to the oldest live dispatch, so a stale teardown can never clear a
      newer dispatch's live-work attribution; only the last credit transitions
      the record (``pop_record`` deletes it, otherwise it is marked inactive
      with the tenant lease window), or
    * the record is gone but ``local_active_queries`` still exceeds the credits
      outstanding across all records. That is the shape the release cores
      (:func:`_release_unserved_dispatch`,
      :func:`_release_client_disconnect_dispatch`) deliberately leave behind:
      they pop the record and leave the decrement to the owning request's single
      end-of-request cleanup.

    With neither, the call is a no-op — never a second decrement for a credit
    another path already released.

    LP-0MX6OTV8W002LW1D **AC1/AC2/AC4**: the record's *retirement* (the last
    credit claimed, or the legacy single-credit transition) also closes the
    host lease its acquisition opened, through the idempotent
    :func:`_close_record_lease`. Retirement is the only point that can close
    it — never an individual credit claim while another dispatch still holds
    the record — so ``live_local_leases`` measures in-flight records rather
    than accumulating one live lease per completed turn.

    Returns the record when this call released a credit, otherwise ``None``.
    Legacy state without a dispatch-record registry falls back to the pre-fix
    unconditional decrement (there is no record to pair it with).
    """
    try:
        async with srv.local_active_queries_lock:
            records = getattr(srv, "local_dispatch_records", None)
            records_lock = getattr(srv, "local_dispatch_records_lock", None)
            if records is None or records_lock is None or record_key is None:
                srv.local_active_queries = max(0, srv.local_active_queries - 1)
                return {}
            async with records_lock:
                record = records.get(record_key)
                if dispatch_token is not None and isinstance(record, dict):
                    # LP-0MXQ2SM1E000LW1Z: a token pruned at join time had
                    # its counter share reclaimed in the pruning critical
                    # section, so this late teardown is a no-op — never a
                    # second decrement and never the ``pop(0)`` fallback
                    # consuming a live sibling's credit.
                    _tombstoned = record.get("pruned_dispatch_tokens")
                    if (
                        isinstance(_tombstoned, list)
                        and dispatch_token in _tombstoned
                    ):
                        _tombstoned.remove(dispatch_token)
                        record["pruned_dispatch_tokens"] = _tombstoned
                        return None
                credits = _dispatch_credit_tokens(record)
                if isinstance(record, dict) and credits:
                    if dispatch_token is not None and dispatch_token in credits:
                        credits.remove(dispatch_token)
                    else:
                        credits.pop(0)
                    srv.local_active_queries = max(0, srv.local_active_queries - 1)
                    record["dispatch_credits"] = credits
                    # LP-0MWNHBFN6000GH2J AC2: the streaming marker is a subset
                    # of the held credits, so the claimed credit's token leaves
                    # the streaming set in this same critical section. A record
                    # can never show a streaming token it no longer holds, and
                    # a teardown of an already-finished dispatch is a no-op for
                    # the marker.
                    _prune_streaming_dispatch_tokens(record)
                    if credits:
                        # Another dispatch of the session is still in flight:
                        # keep the record active and hand the attribution to the
                        # oldest live dispatch (LP-0MVYZEYZY003IQAH).
                        record["dispatch_token"] = credits[0]
                        return record
                    record["active"] = False
                    record["dispatch_token"] = None
                    if pop_record:
                        records.pop(record_key, None)
                    else:
                        record["expires_at"] = (
                            time.monotonic() + _get_lease_timeout_seconds(srv)
                        )
                    # LP-0MX6OTV8W002LW1D AC1/AC2/AC4: the record has just
                    # **retired** — ``credits`` is empty above, so no sibling
                    # dispatch still holds it — and the host lease opened by
                    # its acquisition is closed here, in the same critical
                    # section that retires the record. The lease unit is the
                    # record, not the credit: an overlapping sibling that
                    # joined the live record released its credit above without
                    # closing the lease, so only the last credit retires (and
                    # closes) it. The shared close helper marks the record, so
                    # a later eviction / reaper / teardown that reaches
                    # :func:`_note_local_dispatch_release` cannot double-close
                    # or inflate ``leases_closed``.
                    _close_record_lease(record)
                    return record
                if (
                    isinstance(record, dict)
                    and record.get("active")
                    and credits is None
                ):
                    # Legacy record with no credit list: one credit per record.
                    srv.local_active_queries = max(0, srv.local_active_queries - 1)
                    record["active"] = False
                    if pop_record:
                        records.pop(record_key, None)
                    else:
                        record["expires_at"] = (
                            time.monotonic() + _get_lease_timeout_seconds(srv)
                        )
                    # LP-0MX6OTV8W002LW1D AC1/AC2: the legacy record retires
                    # with its single credit, so its host lease closes here
                    # exactly once (idempotent on the record's marker).
                    _close_record_lease(record)
                    return record
                if int(getattr(srv, "local_active_queries", 0)) > (
                    _outstanding_dispatch_credits(srv)
                ):
                    srv.local_active_queries = max(0, srv.local_active_queries - 1)
                    return {}
                return None
    except Exception as exc:
        # Established log wording (pinned by
        # ``proxy/tests/test_local_dispatch_gate.py``): the record could not be
        # transitioned, so its credit was not released either — both belong to
        # the same critical section, which is the point.
        record_session = (
            _dispatch_key_session_id(record_key)
            if record_key is not None
            else None
        )
        try:
            srv.logger.warning(
                "Failed to mark dispatch record inactive for session=%s: %s: %s",
                record_session if record_session else "unknown",
                type(exc).__name__,
                exc,
            )
        except Exception:
            pass
        return None


async def _decrement_local_active_queries(
    srv,
    session_key: str | None = None,
    backend: str | None = None,
    dispatch_token: int | None = None,
) -> bool:
    """Release exactly one ``local_active_queries`` credit.

    When *session_key* is provided, the corresponding dispatch record's credit
    is consumed: the record (if any) is marked as inactive with a future
    *expires_at* timestamp, keeping the lease alive for the owner session until
    the timeout.

    The *backend* parameter specifies the endpoint URL of the llama-server
    instance; it is used to build a per-endpoint dispatch-lease key so the
    correct server's record is updated (LP-0MRPILSMW004T4H8).

    *dispatch_token* scopes the release to the credit this dispatch took
    (LP-0MVYZEYZY003IQAH): when the shared per-session record has already been
    re-acquired by a newer turn of the same session, the late teardown of the
    previous turn releases *its own* credit without clearing the newer
    dispatch's live-work attribution. ``None`` (an untracked caller) keeps the
    pre-change unconditional behaviour.

    Exactly-once is enforced by :func:`_claim_local_dispatch_credit`: a call
    that cannot claim a credit is a no-op returning ``False``. Returns ``True``
    when this call released a credit.
    """
    record_key = (
        _dispatch_lease_key(backend, session_key)
        if session_key is not None
        else None
    )
    released_record = await _claim_local_dispatch_credit(
        srv, record_key, dispatch_token=dispatch_token
    )
    if released_record:
        record_session = _dispatch_key_session_id(record_key) or "unknown"
        if (
            dispatch_token is not None
            and released_record.get("dispatch_token") not in (None, dispatch_token)
        ):
            # The record now belongs to a newer dispatch of the same session:
            # this turn's attribution teardown was skipped, its credit was not.
            try:
                srv.logger.debug(
                    "lease_teardown_skipped session=%s "
                    "reason=newer_dispatch_active",
                    record_session,
                )
            except Exception:
                pass
        try:
            srv.logger.info(
                "lease_renewed session=%s timeout=%.0fs",
                record_session,
                _get_lease_timeout_seconds(srv),
            )
        except Exception as exc:
            try:
                srv.logger.warning(
                    "Failed to log lease_renewed for session=%s: %s: %s",
                    record_session,
                    type(exc).__name__,
                    exc,
                )
            except Exception:
                pass

    # A local slot freed (stream end / request completion) — wake the
    # cross-session contention queue (LP-0MSORQVK50012Q4D AC2). Best-effort:
    # an idle queue is a no-op.
    try:
        from proxy.contention_queue import wake

        await wake(1)
    except Exception:
        pass

    return released_record is not None


async def _release_local_dispatch_lease(
    srv,
    session_key: str | None,
    *,
    endpoint: str | None = None,
    request=None,
    session_explicit: bool = False,
) -> bool:
    """Logically release this dispatch's local lease at its turn end.

    Parent LP-0MXQ2S74L0063ED9 **AC1** (child LP-0MXQ2SJNQ004OGE4): a
    completed streaming turn releases its dispatch credit, lease record, slot
    assignment and ``local_prefill_in_flight`` marker at the **terminal
    chunk** (``finish_reason`` / ``[DONE]``) — before the slow post-stream
    work (slot snapshot save, upstream close, client close).
    ``router._cleanup_after_request`` calls this for every other exit path
    (buffered completion, client disconnect, cancellation) and as the
    idempotent second pass for a streamed turn.

    Releases, in order:

    - this dispatch's ``local_active_queries`` credit — token-scoped
      (LP-0MVYZEYZY003IQAH) and claimed exactly once
      (LP-0MVWF78QK0060TZH) by :func:`_claim_local_dispatch_credit`;
    - the dispatch record when that was its **last** credit — retired with
      ``lease_released reason=virtual_slot_turn_end`` (explicit session with
      the virtual-slot scheduler enabled) or ``reason=non_explicit``; a record
      a sibling dispatch still holds a credit on is kept;
    - the session's virtual-slot turn end (the physical slot is handed back);
    - the completion snapshot **plan**, resolved while the session still owns
      its slot assignment (the plan needs the assignment it is about to save)
      and stashed on *request* for ``_cleanup_after_request`` to schedule —
      with LP-0MXQ2SJNQ004OGE4 the assignment can already be gone by the time
      the request's post-stream work runs;
    - the session's slot assignment, when no live credit remains on its record
      (a sibling dispatch still holding a credit owns the slot);
    - the session's ``local_prefill_in_flight`` marker (idempotent, per the
      LP-0MWL5KLN1003E990 invariant), then wakes the cross-session contention
      queue.

    **Exactly-once guard**: once this request's lease has been released the
    request is stamped ``_local_dispatch_released``, so the later
    ``_cleanup_after_request`` pass cannot release a second credit. Without the
    guard, a shared record still holding a *sibling* dispatch's credit would
    fall into :func:`_claim_local_dispatch_credit`'s untracked ``pop(0)``
    fallback and consume the sibling's credit. The guard (and any stashed
    completion plan) is cleared when the request takes a new dispatch
    (:func:`_reset_request_stream_finished`).

    Fail-soft: every step is best-effort and never raises. Returns ``True``
    when this call performed the release, ``False`` when the request had
    already released its lease.
    """
    if request is not None and getattr(request, "_local_dispatch_released", False):
        return False
    if request is not None:
        try:
            request._local_dispatch_released = True
        except Exception:
            pass

    dispatch_token = (
        getattr(request, "_local_dispatch_token", None)
        if request is not None
        else None
    )
    try:
        await _decrement_local_active_queries(
            srv,
            session_key=session_key,
            backend=endpoint,
            dispatch_token=dispatch_token,
        )
    except Exception:
        pass

    # Resolve the virtual-slot scheduler config once: it decides both the
    # retirement reason (``virtual_slot_turn_end`` vs ``non_explicit``) and
    # whether the session's physical slot is handed back.
    try:
        from proxy.virtual_slot_scheduler import (
            note_turn_end as _vslot_note_turn_end,
        )
        from proxy.virtual_slot_scheduler import (
            virtual_slot_enabled as _vslot_enabled_fn,
        )

        _vslot_cfg = _server_config_of(srv)
        _vslot_on = bool(_vslot_enabled_fn(_vslot_cfg))
    except Exception:
        _vslot_cfg = {}
        _vslot_on = False

    if (_vslot_on or not session_explicit) and session_key:
        try:
            lock = getattr(srv, "local_dispatch_records_lock", None)
            if lock is not None:
                async with lock:
                    records = getattr(srv, "local_dispatch_records", {})
                    record_key = _dispatch_lease_key(endpoint, session_key)
                    if record_key in records and not _dispatch_credit_tokens(
                        records.get(record_key)
                    ):
                        removed_record = records.pop(record_key, None)
                        _release_reason = (
                            "virtual_slot_turn_end"
                            if session_explicit and _vslot_on
                            else "non_explicit"
                        )
                        try:
                            srv.logger.info(
                                "lease_released session=%s reason=%s",
                                session_key if session_key else "unknown",
                                _release_reason,
                                extra=_client_identity_extra(request),
                            )
                        except Exception:
                            pass
                        # LP-0MVYWLHNI000AQ7X AC1: release attribution for
                        # the self-healing clamp.
                        _note_local_dispatch_release(
                            srv,
                            session_key,
                            reason=_release_reason,
                            record=removed_record,
                            record_key=record_key,
                            endpoint=endpoint,
                        )
        except Exception:
            pass

    if _vslot_on and session_key:
        try:
            _vslot_note_turn_end(session_key, _vslot_cfg)
        except Exception:
            pass

    # Completion snapshot: plan while the session still owns its slot
    # assignment (``plan_eviction_snapshot`` returns ``None`` once it is
    # freed), and stash the plan on the request for the post-stream owner.
    if session_key:
        try:
            from proxy import session as _session_mod

            _completion_cfg = (
                srv.config.get("server", srv.config)
                if isinstance(getattr(srv, "config", None), dict)
                else {}
            )
            _plan = _session_mod.plan_eviction_snapshot(
                session_key, _completion_cfg, endpoint=endpoint
            )
            if _plan is not None and request is not None:
                try:
                    request._local_completion_plan = _plan
                except Exception:
                    pass
        except Exception:
            pass
        # Hand back the slot assignment only when no live credit remains for
        # this session on the served endpoint; a sibling dispatch that still
        # holds a credit owns the slot.
        live_credit = False
        try:
            records = getattr(srv, "local_dispatch_records", None)
            if isinstance(records, dict):
                served_record = records.get(
                    _dispatch_lease_key(endpoint, session_key)
                )
                live_credit = isinstance(served_record, dict) and (
                    bool(served_record.get("active"))
                    or bool(_dispatch_credit_tokens(served_record))
                )
        except Exception:
            live_credit = False
        if not live_credit:
            try:
                from proxy.session import _free_slot_assignment

                _free_slot_assignment(session_key, endpoint=endpoint)
            except Exception:
                pass

    # LP-0MWL5KLN1003E990: every lease release pops the session's prefill
    # marker (idempotent) and wakes the contention queue so a queued session
    # is admitted promptly.
    _pop_prefill_marker(srv, session_key)
    try:
        from proxy.contention_queue import wake

        await wake(1)
    except Exception:
        pass
    return True


async def _increment_local_active_queries(
    srv,
    session_key: str | None = None,
    backend: str | None = None,
    body_json: dict | None = None,
    model_name: str | None = None,
    admission_evidence: dict | None = None,
    request: Request | None = None,
) -> None:
    """Safely increment the local-only active queries counter.

    When *session_key* and *backend* are provided, a corresponding
    dispatch record is created in *local_dispatch_records* to track
    lease ownership. The record is keyed by ``(endpoint, session_key)``
    so each llama-server instance tracks its concurrency independently
    (LP-0MRPILSMW004T4H8). *model_name* is stored on the record so orphan
    cleanup can verify the session's slot against llama-server's
    ``/slots`` before freeing the lease (LP-0MSUO6XRP001MCB2).

    When *body_json* is provided, the lease timeout is extended
    adaptively based on the estimated prompt token count, so that
    large-prompt prefills (which produce no stream chunks to refresh
    the lease) hold their lease for the full prefill duration. This
    applies the adaptive lease to anonymous/non-explicit sessions, not
    just explicit ones (LP-0MSEHMMBK0062ZPI).

    LP-0MW0TLPOR002TAFO: when a live record already exists for the same
    ``(endpoint, session_key)`` — an overlapping dispatch of the same
    non-explicit session — this **appends** a credit to it instead of
    overwriting it. Overwriting dropped the in-flight sibling's credit from the
    record set, so the counter (2) no longer matched the record's credits (1)
    and the next recovery tick treated the still-running dispatch as stale: the
    measured ``local_active_queries 2→1`` / ``1→0`` and ``active_queries 1→0``
    / ``local_generating_queries reclaimed 1`` recoveries. The explicit-session
    path (``_try_acquire_local_dispatch``) already preserved the record and
    appended its credit; this anonymous path was the missing counterpart.

    LP-0MX6OTVYO0004U15 AC1/AC2/AC3: a **new** record also opens its host lease
    (:func:`lease_hosts.observe_start`) and logs the paired ``lease_acquired``
    line, mirroring the explicit acquisition path. The lease unit is the record,
    so a sibling that only appends a credit opens nothing. The record stamps no
    ``client_ip`` (nothing here resolves an identity), so the lease lands in
    :data:`lease_hosts.UNKNOWN_HOST` — the bucket that makes unattributable
    work visible instead of releasing a lease that was never opened.
    """
    try:
        async with srv.local_active_queries_lock:
            srv.local_active_queries += 1
    except Exception:
        pass

    if session_key is not None and backend is not None:
        try:
            lock = getattr(srv, "local_dispatch_records_lock", None)
            if lock is not None:
                lease_timeout = _get_adaptive_lease_timeout_seconds(srv, body_json)
                record_key = _dispatch_lease_key(backend, session_key)
                async with lock:
                    record_key = _dispatch_lease_key(backend, session_key)
                    dispatch_token = _new_dispatch_token()
                    now = time.monotonic()

                    existing = srv.local_dispatch_records.get(record_key)
                    existing_credits = (
                        _dispatch_credit_tokens(existing)
                        if isinstance(existing, dict)
                        and existing.get("active")
                        else None
                    )
                    if existing_credits is not None:
                        # A sibling dispatch of this session is still in
                        # flight: keep the record (it is the live-work
                        # evidence the recovery loops read) and append this
                        # dispatch's credit. Its attribution moves to this
                        # dispatch; the live fields (started_at, stream_cm,
                        # progress baseline, evidence) are preserved.
                        existing["dispatch_credits"] = [
                            *existing_credits,
                            dispatch_token,
                        ]
                        existing["dispatch_token"] = dispatch_token
                        # LP-0MWNHBFN6000GH2J AC1: this sibling's stream has not
                        # reached its terminal chunk, so its token joins the
                        # streaming set (and its own credit was appended above).
                        _add_streaming_dispatch_token(existing, dispatch_token)
                        existing["expires_at"] = now + lease_timeout
                        existing["turn"] = get_turn_id() or ""
                    else:
                        # No live sibling, or a legacy record that cannot
                        # express a second credit: create a fresh record (the
                        # pre-change behaviour).
                        new_record = {
                            "backend": backend,
                            "started_at": now,
                            # LP-0MVOJ6KAW004EBV0 AC1: first acquisition of this
                            # no-first-byte hold chain.
                            "no_first_byte_hold_started_at": now,
                            "active": True,
                            "expires_at": now + lease_timeout,
                            "model_name": model_name,
                            "endpoint": backend,
                            # LP-0MVYWLHNI000AQ7X AC1: the dispatch identity the
                            # self-healing clamp reports (it runs outside any
                            # request context, so the turn cannot be read there).
                            "session": session_key,
                            "turn": get_turn_id() or "",
                            # LP-0MVYZEYZY003IQAH: per-dispatch identity so a
                            # late teardown/release can be scoped to its own
                            # dispatch instead of the shared session record.
                            "dispatch_token": dispatch_token,
                            # LP-0MVWF78QK0060TZH AC1/AC2: the outstanding counter
                            # credits this record holds (this anonymous dispatch is
                            # one), so an overwritten record's leftover credit is
                            # still releasable by the counter-vs-outstanding rule.
                            "dispatch_credits": [dispatch_token],
                            # LP-0MWNHBFN6000GH2J AC1: the dispatch is streaming
                            # until its response's terminal chunk is seen.
                            "streaming_dispatch_tokens": [dispatch_token],
                            # A record that never makes progress is bounded by
                            # ``local_dispatch_no_progress_timeout_seconds`` from
                            # creation (no waiting on an unobservable signal).
                            "last_progress": 0,
                            "last_progress_ts": now,
                            # LP-0MVN4LCED00661MX AC2: the admission evidence the
                            # post-acceptance eviction ERROR reports.
                            # LP-0MVODJ3P6000AIUM AC1/AC4: verbatim admission-time
                            # snapshot when one was threaded; explicit ``None``
                            # markers (never a recompute) otherwise.
                            **_dispatch_evidence(
                                body_json,
                                model_name,
                                session_key,
                                admission_evidence=admission_evidence,
                                # LP-0MWM0CPQN009SHJR: the retry-join key from
                                # the client's original body.
                                prompt_fp=_dispatch_prompt_fp(request, body_json),
                            ),
                            # LP-0MWKQJHSM000CI6W: the measured contention-queue
                            # wait is release-context evidence for the V1 window.
                            "queue_wait_s": _queue_wait_seconds_from_request(request),
                        }
                        srv.local_dispatch_records[record_key] = new_record
                        # LP-0MX6OTVYO0004U15 AC1/AC2: a *new* record opens its
                        # host lease, paired with the single
                        # ``observe_release`` its retirement records (the
                        # sibling fix LP-0MX6OTV8W002LW1D closes it in
                        # ``_claim_local_dispatch_credit``). The lease unit is
                        # the record, so a sibling that joined an existing
                        # record above opens nothing. The host is the record's
                        # ``client_ip`` when one was threaded and the explicit
                        # ``unknown`` bucket otherwise — this path stamps no
                        # identity, so unattributable work stays visible in
                        # ``unknown`` instead of releasing a lease that was
                        # never opened (the phantom ``opened=0, closed>0``
                        # bucket).
                        _anonymous_lease_host = (
                            new_record.get("client_ip")
                            or lease_hosts.UNKNOWN_HOST
                        )
                        lease_hosts.observe_start(_anonymous_lease_host)
                        # LP-0MX6OTVYO0004U15 AC3: the acquisition side of the
                        # lease pair, emitted once per opened lease at the same
                        # site as the ``observe_start`` above and mirroring the
                        # explicit path's line, so a log-only consumer can pair
                        # ``lease_acquired`` with the ``lease_released`` line its
                        # release logs and derive slot-seconds per host.
                        try:
                            srv.logger.info(
                                "lease_acquired session=%s endpoint=%s",
                                session_key if session_key else "unknown",
                                backend or "default",
                                extra=_client_identity_extra(request),
                            )
                        except Exception:
                            pass
                    _pin_dispatch_slot(
                        srv, record_key, session_key, backend
                    )
                    # LP-0MW0TLPOR002TAFO: stamp the owning request with this
                    # dispatch's credit token on the anonymous path too. The
                    # explicit path already did, so a teardown/cancellation
                    # release was token-scoped only for explicit sessions; an
                    # anonymous request released with ``dispatch_token=None``
                    # could consume a *sibling's* credit and make the recovery
                    # loop fire. Stamping makes the credit model complete.
                    if request is not None:
                        try:
                            request._local_dispatch_token = dispatch_token
                            # LP-0MWNHBFN6000GH2J: a newly acquired dispatch has
                            # its own stream, so the terminal-chunk guard resets.
                            _reset_request_stream_finished(request)
                        except Exception:
                            pass
        except Exception:
            pass


def _get_generating_only_count(srv) -> int:
    """Return the current generating-only pool occupancy."""
    try:
        return max(0, int(getattr(srv, "local_generating_queries", 0) or 0))
    except Exception:
        return 0


DEFAULT_MAX_CONCURRENT_PREFILLS = 1
"""Default cap on concurrent local prefills (serialised prefills, LP-0MVGDUUV3001XFRJ)."""


def _max_concurrent_prefills(server_config: dict | None) -> int:
    """Return ``server.local_max_concurrent_prefills`` (0 = cap disabled).

    Measured 2026-10-19 → 10-20: 47.8 % of local prefills shared the GPU with at
    least one other prefill, halving per-request prefill throughput (p50 85 s
    overlapped vs 23.4 s solitary) while aggregate throughput stayed flat at
    ~254 tok/s — concurrency adds latency, not capacity. Prefills are therefore
    serialised by default.

    Validation (AC1): a missing value defaults to 1, ``0`` disables the cap
    (restoring the previous slot-pool-sized behaviour), and a malformed or
    negative value falls back to the default rather than silently disabling a
    latency protection.
    """
    if not isinstance(server_config, dict):
        return DEFAULT_MAX_CONCURRENT_PREFILLS
    raw = server_config.get(
        "local_max_concurrent_prefills", DEFAULT_MAX_CONCURRENT_PREFILLS
    )
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_MAX_CONCURRENT_PREFILLS
    if value < 0:
        return DEFAULT_MAX_CONCURRENT_PREFILLS
    return value


def _effective_prefill_cap(server_config: dict | None, max_local: int) -> int:
    """Return the effective prefill concurrency cap for a slot pool of *max_local*.

    The configured cap can never exceed the slot pool (a larger value is
    equivalent to no cap), and ``0`` means "disabled" — the pool size is then
    the cap, which is the behaviour before LP-0MVGDUUV3001XFRJ.
    """
    try:
        pool = max(1, int(max_local or 1))
    except (TypeError, ValueError):
        pool = 1
    configured = _max_concurrent_prefills(server_config)
    if configured <= 0:
        return pool
    return min(configured, pool)


def _server_config_of(srv) -> dict:
    """Return the ``server`` config block from *srv* (fail-open to ``{}``)."""
    try:
        cfg = srv.config
        return cfg.get("server", cfg) if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def _get_prefill_in_flight_count(srv) -> int:
    """Return the raw number of ``local_prefill_in_flight`` markers.

    This is the *unfiltered* marker count, including orphans left behind by a
    deletion path that pruned the dispatch record without popping the marker
    (LP-0MWKWGLRT003AUG4). It is kept exported for observability/back-compat
    and for tests that pin the marker bookkeeping itself, and it is **not** a
    pricing quantity anywhere: the dispatch gate (``_try_acquire_local_dispatch``,
    the denial evidence — LP-0MWL5KL0J006ZVDG) and the contention-queue wake
    predicate (``provider._local_slot_saturation`` — LP-0MWM8BQ5H008N3WF) both
    use :func:`_get_live_prefill_in_flight_count`, so a marker with no live
    dispatch record cannot deny a dispatch or hold back a queued waiter.

    Prefill-aware guard (LP-0MTJET4I5009EHNX): the live count caps concurrent
    prefills to ``parallel`` (``session_slot_pool_size`` / ``max_local``) so the
    llama-server internal queue does not saturate under generating-only
    occupancy.
    """
    try:
        d = getattr(srv, "local_prefill_in_flight", None)
        if d is None:
            return 0
        return max(0, int(len(d)))
    except Exception:
        return 0


def _get_live_prefill_in_flight_count(srv) -> int:
    """Return the number of in-flight prefills backed by a live dispatch record.

    LP-0MVKUKFSO008GI6O AC3: a prefill-in-flight marker alone is not
    evidence that a prefill is genuinely in progress — it must be backed by a
    *live* dispatch record in ``local_dispatch_records``, i.e. an ``active``
    record (a dispatch that is still running: prefill or generation).

    An orphaned marker (record deleted by the prefill-deadline release, a
    non-explicit cleanup, an orphan sweep or a session eviction) and a marker
    whose record was retained only as an inactive lease (the pre-fix
    ``lease_renewed`` retention) must not inflate ``busy_slots`` /
    ``in_flight_prefills`` for the rest of the pool: the 2026-10-23 incident
    shows a single stuck marker raising ``available_slots=0`` for every other
    session while the dispatch it represented was long gone.

    LP-0MXQ2SMT6007VI1X AC2 — **verified live prefill work**, not a bare
    active record: an ``active`` record whose stream has reached its terminal
    chunk (``streaming_dispatch_tokens`` present and empty — the
    completed-but-not-yet-released shape, LP-0MWNHBFN6000GH2J) holds no
    prefill work, only an unreleased credit, so it must not deny a new
    prefill while a physical slot is free. A legacy record with no
    ``streaming_dispatch_tokens`` marker (``None``) keeps the ``active``-only
    shape, and a record with any live streaming token still counts, so
    genuinely concurrent prefills stay serialised exactly as before (AC3).

    Never raises: a routing decision must not break on an observability gap.
    """
    try:
        markers = getattr(srv, "local_prefill_in_flight", None)
        if not markers:
            return 0
        records = getattr(srv, "local_dispatch_records", None) or {}
        live_sessions: set[str] = set()
        for key, record in list(records.items()):
            if not isinstance(record, dict) or not record.get("active"):
                continue
            # LP-0MXQ2SMT6007VI1X AC2: discount a completed-but-unreleased
            # record — its terminal chunk has been reached, so no prefill is
            # running behind it. ``None`` (no marker key) keeps the legacy
            # ``active``-only shape; a non-empty set is live work.
            streaming = _dispatch_streaming_tokens(record)
            if streaming is not None and not streaming:
                continue
            session_id = _dispatch_key_session_id(key)
            if session_id is not None:
                live_sessions.add(session_id)
        return max(0, sum(1 for s in markers if s in live_sessions))
    except Exception:
        return 0


def _pop_prefill_marker(srv, session_id: str | None) -> bool:
    """Pop *session_id*'s ``local_prefill_in_flight`` marker.

    Invariant (LP-0MWKWGLRT003AUG4, LP-0MWL5KLN1003E990): **every dispatch-
    record deletion pops the marker.** The marker set is process-wide and the
    admission gate prices the prefill cap with it, so a marker that outlives
    its dispatch record denies every local dispatch while the GPU sits idle —
    the 2026-11-17 incident shape ``records_total=0 ... prefill_in_flight=1
    ... llama_available_slots=2``. Every deletion path (stale-record prune,
    explicit release, client disconnect, request completion, no-progress
    watchdog, orphan sweep, session invalidation) routes its pop through this
    one helper so the invariant has a single home.

    Idempotent, session-keyed, fail-soft and synchronous: a single-key
    ``dict.pop`` on the event loop is atomic, so no lock is taken and the
    admission-gate prune path stays ``await``-free (AC5). Returns ``True``
    when a marker was removed, ``False`` when there was nothing to remove —
    a falsy/missing session, a missing registry attribute, or an unexpected
    error, none of which may escape into a dispatch or invalidation path
    (AC4).
    """
    if not session_id:
        return False
    try:
        markers = getattr(srv, "local_prefill_in_flight", None)
        if markers is None:
            return False
        return markers.pop(session_id, None) is not None
    except Exception:
        return False


def _reclaim_orphaned_prefill_markers(srv) -> list[str]:
    """Drop every ``local_prefill_in_flight`` marker with no dispatch record.

    LP-0MWKWGLRT003AUG4 AC6, LP-0MWL5KM8X00193B3: the bounded recovery for an
    **already-orphaned** marker. Before this pass the only ways out of the
    2026-11-17 wedge were a proxy restart or a hand-issued
    ``POST /v1/leases/release``; a marker left by an older build (or by any
    future leak that misses the per-deletion-path pop of
    :func:`_pop_prefill_marker`) is now reclaimed by the regularly scheduled
    cleanup tick, in process, with no operator action.

    One synchronous pass over both registries: build the set of session ids
    that still have a dispatch record, then drop every marker whose session is
    absent from it. Cost is ``O(records + markers)`` — no new thread, timeout,
    lock or configuration knob, and no blocking I/O, so it is safe inside the
    async cleanup loop.

    Conservative by construction: a marker backed by *any* record (``active``
    or a retained inactive lease) is left alone. Deleting a record is the
    per-path pops' job (:func:`_pop_prefill_marker`), so the sweep can only
    discount phantom markers and can never race a live prefill — the marker is
    written **after** its record is inserted
    (``_try_acquire_local_dispatch``), and this pass holds no ``await``, so no
    concurrent admission can be misclassified as orphaned.

    Returns the reclaimed session ids, in registry order, for the cleanup
    loop's ``prefill_marker_reclaimed`` log line and for tests. An empty list
    means a healthy tick, which must log nothing at all. Never raises: the
    cleanup loop must keep ticking on an observability gap.

    The sweep is ``await``-free by construction, so the wake it implies
    (LP-0MWM8BQ5H008N3WF AC2: reclaiming a phantom marker frees a prefill slot
    in ``_local_slot_saturation``, so queued waiters must re-evaluate the gate
    rather than lose the rest of their budget) is issued by the async caller —
    ``server._dispatch_cleanup_loop`` awaits ``contention_queue.wake(len(
    reclaimed))`` on a non-empty result.
    """
    reclaimed: list[str] = []
    try:
        markers = getattr(srv, "local_prefill_in_flight", None)
        if not markers:
            return reclaimed
        records = getattr(srv, "local_dispatch_records", None) or {}
        backed_sessions: set[str] = set()
        for key in list(records.keys()):
            session_id = _dispatch_key_session_id(key)
            if session_id is not None:
                backed_sessions.add(session_id)
        for session_id in list(markers.keys()):
            if session_id in backed_sessions:
                continue
            if _pop_prefill_marker(srv, session_id):
                reclaimed.append(session_id)
    except Exception:
        return reclaimed
    return reclaimed


#: Multiple of an occupant's *measured* remaining prefill service by which its
#: dispatch-lease hold may exceed it before the measured evidence takes over
#: (LP-0MWL0LX3B004U3OR). The measured service is itself an optimistic,
#: uncontended estimate (measured 2-4x optimistic), so the adaptive lease
#: ceiling — a *retention* bound, not a wait — is allowed to dominate only up
#: to this multiple; beyond it the measured remaining work is the honest wait.
#: Non-configurable, like the lease-hold cure it bounds
#: (``LP-0MVV29YDQ00437N6``).
OCCUPANT_LEASE_HOLD_SERVICE_MULTIPLIER = 3.0

#: Floor (seconds) under which the lease-hold cap never falls for an occupant
#: whose measured service is observable but small (LP-0MWL0LX3B004U3OR). It
#: absorbs estimator noise for a nearly-done occupant without ever pricing it
#: at its minutes-long adaptive lease ceiling. Non-configurable.
OCCUPANT_LEASE_HOLD_FLOOR_SECONDS = 15.0


@dataclass(frozen=True)
class OccupantOccupancy:
    """Measured occupancy owed by the live in-flight prefills, by component.

    ``measured_service_seconds`` is the summed remaining *prefill service* of
    the live occupants (the progress-based estimate);
    ``lease_hold_seconds`` is the summed remaining dispatch-lease hold (the
    adaptive retention ceiling); ``total_seconds`` is the summed per-record
    priced term. The split is carried so the guard log can attribute a refusal
    to the component that priced it (LP-0MWL0LX3B004U3OR AC4).
    """

    measured_service_seconds: float = 0.0
    lease_hold_seconds: float = 0.0
    total_seconds: float = 0.0
    #: Number of foreign dispatch leases skipped as verified idle
    #: (LP-0MXMI4TYQ002JJSC): a lease with no in-flight streaming token is
    #: non-occupancy by the same predicate the concurrency-gate reuse uses.
    #: Reported so a reduced occupancy is attributable from the guard log.
    verified_idle_excluded: int = 0


def _live_prefill_remaining_seconds(
    srv,
    *,
    exclude_session: str | None = None,
    endpoint: str | None = None,
    now: float | None = None,
) -> float:
    """Total remaining *hold* owed by the live in-flight prefills.

    Thin compatibility wrapper over :func:`_live_prefill_occupancy`, which
    carries the priced components. See that function for the pricing contract.
    """
    return _live_prefill_occupancy(
        srv,
        exclude_session=exclude_session,
        endpoint=endpoint,
        now=now,
    ).total_seconds


def _live_prefill_occupancy(
    srv,
    *,
    exclude_session: str | None = None,
    endpoint: str | None = None,
    now: float | None = None,
) -> OccupantOccupancy:
    """Measured occupancy owed by the live in-flight prefills, by component.

    The per-record priced term is the quantity the admission guard's occupancy
    term takes as a measured lower bound on how long the occupied gate stays
    busy (see the helpers below for each component's fail-open rules); the
    measured-service and lease-hold sums travel alongside it for the log.

    LP-0MVOFVCA2008DQVE: the admission guard's occupancy term must not price an
    occupant at the *newcomer's* own prefill. Each dispatch record carries the
    calibrated prefill ETA captured when it was admitted
    (``_dispatch_evidence``: ``eta_prefill_s``) plus its ``started_at``
    (``time.monotonic()``).

    LP-0MVS9YK9P006M1NQ: the remaining service is priced from the occupant's
    remaining *uncached new tokens* at the contended co-residency rate instead
    of ``max(0, eta_prefill_s - (now - started_at))``. The recorded
    ``eta_prefill_s`` is the optimistic, uncontended admission ETA (measured
    2-4x optimistic when the other slot is generating), so decaying it
    under-priced the occupant and converged to ~0 the moment the occupant
    passed its optimistic ETA -- exactly when it was most expensive
    (2026-10-28 00:28:55: a cold 65-89k-token audit prompt priced
    ``eta_occupancy_s=16.0`` and the queue never freed). Each record also
    carries ``new_tokens`` / ``cached_ratio``/ ``model_name`` verbatim
    (LP-0MVODJ3P6000AIUM), so the remaining work can be re-priced:

    ``progress = min(1, elapsed / contended_full_service)`` -- progress is
    measured against the *contended* full duration of the occupant's whole new
    token load (``estimate_prefill_seconds(..., contended=True)``), never the
    optimistic ``eta_prefill_s``; ``remaining_new = new_tokens * (1 - progress)``;
    ``remaining_s = estimate_prefill_seconds(remaining_new, cached_ratio=0,
    contended=True)``.

    Only records that are *genuinely prefilling* are priced: ``active`` (a
    released/inactive lease is not consuming the gate) and no first byte yet
    (``first_byte_seen`` false -- once a byte is served the prefill is done).

    The requesting session's own record is excluded via *exclude_session*: a
    same-session re-entry never waits behind itself. When *endpoint* is given,
    records belonging to another endpoint are ignored (endpoint-aware pools).

    LP-0MVV29YDQ00437N6 (blocker-hold pricing): the per-wait diagnosis
    (``docs/dev/queue-wait-abandonment-diagnosis.md``,
    ``LP-0MVV29XPT003OXI5``) measured this term at exactly the symmetric
    ``eta_prefill_s x busy_slots`` floor in **163 of 169** abandoned waits that
    had an admission decision — the holder kept the slot for the whole queue
    budget while the guard priced it as if it owed nothing. The dominant
    blocker class was ``prefill_in_flight`` (65.3 %), so each live prefilling
    occupant also prices its remaining **dispatch-lease hold** (``expires_at``,
    the record's own monotonic bound on how long the slot stays leased to it).
    That is measured evidence only: it can raise the symmetric floor and never
    lower it, it is not configurable, and a record without either signal
    contributes ``0.0`` exactly as before.

    LP-0MWL0LX3B004U3OR (lease *ceiling* must not price measured evidence):
    the lease hold is an adaptive *retention* bound (base 180 s + estimated
    prompt tokens x 0.015 s, capped at 1500 s) — ~4x the measured prefill rate
    — so taking ``max(service, lease)`` priced a nearly-done occupant at its
    minutes-long ceiling. Measured 2026-11-17: a 49-new-token follow-up was
    refused at ``occupant_hold_s=316.9`` against an occupant that served its
    first byte 3.7 s after dispatch. The per-record term is now bounded by the
    measured service (see :func:`_occupant_hold_breakdown`)::

        priced = max(service, min(lease, max(service * K, FLOOR)))

    so a record with measured remaining prefill ``R`` adds at most
    ``max(R * K, FLOOR)`` while the measured service is always honoured as a
    lower bound. A record with *no* measured progress signal keeps the raw
    lease ceiling — the under-pricing cure above must never be relaxed.

    LP-0MXMI4TYQ002JJSC (verified-idle occupancy): a foreign lease with no
    in-flight streaming dispatch token is verified idle by the same predicate
    the routing concurrency gate uses (:func:`proxy.provider._is_foreign_
    verified_idle_non_occupancy`), so it contributes **0** occupancy instead of
    being priced from its lease age. Honours the same
    ``local_idle_lease_reuse_enabled`` rollback key; the count of skipped
    leases travels on :attr:`OccupantOccupancy.verified_idle_excluded`.

    Fail-open by construction (LP-0MVS9YK9P006M1NQ AC3): a missing/invalid
    ``new_tokens``, ``eta_prefill_s``, ``started_at`` or ``expires_at``,
    malformed timestamps, a missing record set, or an uncalibrated contended
    window (where the estimator would have to *guess* the slowdown) all
    contribute nothing beyond whatever the *other* signal measures, leaving the
    symmetric ``eta * busy_slots`` floor in charge when neither is observable.
    Never raises -- a routing decision must not break on an observability gap.
    """
    try:
        records = getattr(srv, "local_dispatch_records", None) or {}
        if not isinstance(records, dict) or not records:
            return OccupantOccupancy()
        _now = time.monotonic() if now is None else float(now)
        config = getattr(srv, "config", None)
        # Verified-idle predicate (LP-0MXMI4TYQ002JJSC): reuse the gate's own
        # predicate and rollback key rather than re-implementing liveness.
        exclude_verified_idle = False
        is_verified_idle = None
        if exclude_session:
            try:
                from proxy.provider import (
                    _is_foreign_verified_idle_non_occupancy,
                    _local_idle_lease_reuse_enabled,
                )

                if _local_idle_lease_reuse_enabled(config):
                    is_verified_idle = _is_foreign_verified_idle_non_occupancy
                    exclude_verified_idle = True
            except Exception:
                exclude_verified_idle = False
                is_verified_idle = None
        service_total = 0.0
        lease_total = 0.0
        total = 0.0
        verified_idle_excluded = 0
        for key, record in list(records.items()):
            if not isinstance(record, dict):
                continue
            session_id = _dispatch_key_session_id(key)
            if exclude_session is not None and session_id == exclude_session:
                continue
            record_endpoint = record.get("endpoint")
            if (
                endpoint is not None
                and record_endpoint is not None
                and record_endpoint != endpoint
            ):
                continue
            if (
                exclude_verified_idle
                and is_verified_idle is not None
                and is_verified_idle(key, record, exclude_session)
            ):
                # Counted before the ``active`` skip: an inactive retention
                # lease is non-occupancy too, and the guard log must show the
                # predicate was applied whenever it removed a lease.
                verified_idle_excluded += 1
                continue
            if not record.get("active"):
                continue
            if record.get("first_byte_seen"):
                continue
            service, lease, priced = _occupant_hold_breakdown(record, config, _now)
            service_total += service
            lease_total += lease
            total += priced
        return OccupantOccupancy(
            measured_service_seconds=max(0.0, service_total),
            lease_hold_seconds=max(0.0, lease_total),
            total_seconds=max(0.0, total),
            verified_idle_excluded=verified_idle_excluded,
        )
    except Exception:
        return OccupantOccupancy()


def _occupant_prefill_remaining_seconds(
    record: dict, config: dict | None, now: float
) -> float | None:
    """Remaining *prefill service* owed by one live occupant record, in s.

    LP-0MVS9YK9P006M1NQ's contract, unchanged: the remaining work is priced
    from the occupant's remaining uncached new tokens at the contended
    co-residency rate. Returns ``None`` for every **unobservable** input (a
    missing or invalid ``new_tokens`` / ``eta_prefill_s`` / ``started_at``, an
    uncalibrated contended window) -- never a guessed multiplier -- so the
    caller can tell "measured nearly done" from "cannot measure". A genuinely
    observable zero (``new_tokens == 0`` or progress complete) returns ``0.0``.

    LP-0MWL0LX3B004U3OR: the ``None`` sentinel is what lets
    :func:`_occupant_hold_breakdown` keep the raw lease ceiling for a no-signal
    occupant (the ``LP-0MVV29YDQ00437N6`` under-pricing cure) while bounding it
    by the measured service when a signal exists.
    """
    try:
        eta = float(record.get("eta_prefill_s"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(eta) or eta <= 0.0:
        return None
    try:
        started_at = float(record.get("started_at"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(started_at):
        return None
    try:
        new_tokens = int(record.get("new_tokens"))
    except (TypeError, ValueError):
        return None
    if new_tokens < 0:
        return None
    # Lazy import: keeps router_helpers free of proxy.* module-level
    # dependencies (mirrors provider.py's lazy ``prefill_eta`` use).
    from proxy.prefill_eta import estimate_prefill_seconds

    elapsed = max(0.0, now - started_at)
    full_contended_s, coeffs = estimate_prefill_seconds(
        record.get("model_name"),
        new_tokens,
        0.0,
        config,
        contended=True,
    )
    if not coeffs.calibrated:
        # Never price from a guess: an uncalibrated contended window (with no
        # calibrated solitary fallback either) leaves the symmetric floor in
        # charge, byte-for-byte the old fail-open.
        return None
    if full_contended_s <= 0.0:
        return None
    # Progress is measured against the contended full service of the occupant's
    # whole token load -- never the optimistic recorded ETA, which would cap
    # progress at 1.0 the moment the occupant passed it and re-introduce the
    # convergence-to-zero defect. The ``max(full, eta)`` guard also keeps a
    # conservative occupant ETA from accelerating the decay.
    reference = max(full_contended_s, eta)
    progress = min(1.0, elapsed / reference) if reference > 0.0 else 1.0
    remaining_new = new_tokens * (1.0 - progress)
    remaining_s, _ = estimate_prefill_seconds(
        record.get("model_name"),
        int(round(remaining_new)),
        0.0,
        config,
        contended=True,
    )
    return max(0.0, remaining_s)


def _occupant_hold_breakdown(
    record: dict, config: dict | None, now: float
) -> tuple[float, float, float]:
    """Return ``(measured_service_s, lease_hold_s, priced_s)`` for one record.

    LP-0MWL0LX3B004U3OR: the priced term is the measured remaining prefill
    service as a floor, with the dispatch-lease hold capped by a bounded
    multiple of it and a small floor::

        priced = max(service, min(lease, max(service * K, FLOOR)))

    so for a record whose measured remaining prefill is ``R`` seconds the term
    is ``<= max(R * K, FLOOR)`` -- never the raw ``expires_at`` -- while the
    measured service is always honoured as a lower bound. A record with **no**
    measured progress signal (``service is None``) keeps the raw lease ceiling:
    the ``LP-0MVV29YDQ00437N6`` under-pricing cure says an occupant we cannot
    measure must never be priced as if it owed nothing.
    """
    lease = _occupant_lease_hold_seconds(record, now)
    service = _occupant_prefill_remaining_seconds(record, config, now)
    if service is None:
        # No measured progress: the lease ceiling is the only honest bound.
        return 0.0, lease, lease
    cap = max(
        service * OCCUPANT_LEASE_HOLD_SERVICE_MULTIPLIER,
        OCCUPANT_LEASE_HOLD_FLOOR_SECONDS,
    )
    return service, lease, max(service, min(lease, cap))


def _occupant_lease_hold_seconds(record: dict, now: float) -> float:
    """Remaining dispatch-lease hold of one live occupant record, in seconds.

    LP-0MVV29YDQ00437N6: a dispatch record's ``expires_at`` (``time.monotonic()``
    based, set at creation and extended while the dispatch is alive) is the
    record's own bound on how long the local slot stays leased to that holder.
    The diagnosis showed the gap this fills: a slot whose holder was still
    prefilling (``prefill_in_flight``, 65.3 % of abandonments) was priced at the
    newcomer's own prefill, so the wait was admitted and then expired at the
    full budget.

    Returns ``0.0`` when the record carries no usable ``expires_at`` (a legacy
    or malformed record) or the lease has already expired -- never a guessed
    hold, and never a value that could *lower* the symmetric floor (the caller
    takes a maximum).

    LP-0MWL0LX3B004U3OR: this is the adaptive *retention ceiling*, not the
    occupant's expected wait. :func:`_occupant_hold_breakdown` is what prices
    it, capping it by a bounded multiple of the measured remaining prefill
    service for a record that has a progress signal.
    """
    try:
        expires_at = float(record.get("expires_at"))
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(expires_at) or expires_at <= 0.0:
        return 0.0
    return max(0.0, expires_at - now)


async def _increment_generating_only_slot(srv, session_key: str | None = None) -> None:
    """Increment generating-only slot once per session (idempotent).

    Prefill-aware guard: the session's prefill hold is released on first-byte
    so the prefill cap slot is freed for waiters.

    Adds *session_key* to ``local_generating_sessions`` (a set tracking which
    sessions are generating) and increments ``local_generating_queries``.
    This counter gates dispatch to the local model via ``_try_acquire_local_dispatch``
    — when it reaches ``max_local``, new dispatches are denied.

    Self-healing: if the corresponding decrement (``_decrement_generating_only_slot``)
    is skipped due to an exception in the streaming generator's finally block,
    the ``_dispatch_cleanup_loop`` periodically reclaims stale entries via
    ``_recover_stuck_generating_queries`` (LP-0MTYAWDCQ006RGYU).
    """
    # Prefill-aware guard: clear the prefill hold on first-byte.
    try:
        _p = getattr(srv, "local_prefill_in_flight", None)
        if _p is not None and session_key and session_key in _p:
            _plock = getattr(srv, "local_prefill_in_flight_lock", None)
            if _plock is not None:
                async with _plock:
                    _p.pop(session_key, None)
            else:
                _p.pop(session_key, None)
            try:
                from proxy.contention_queue import wake
                await wake(1)
            except Exception:
                pass
    except Exception:
        pass
    if not hasattr(srv, "local_generating_queries"):
        return
    # Ensure the per-session set exists so duplicate increments are idempotent
    # even for test SimpleNamespace fixtures that lack the attribute.
    if not hasattr(srv, "local_generating_sessions") or getattr(srv, "local_generating_sessions", None) is None:
        try:
            srv.local_generating_sessions = set()  # type: ignore[attr-defined]
        except Exception:
            pass
    try:
        lock = getattr(srv, "local_generating_queries_lock", None)
        sessions: set | None = getattr(srv, "local_generating_sessions", None)
        if lock is not None:
            async with lock:
                if session_key and sessions is not None and session_key in sessions:
                    return
                srv.local_generating_queries = int(getattr(srv, "local_generating_queries", 0) or 0) + 1
                if session_key and sessions is not None:
                    sessions.add(session_key)
        else:
            if session_key and sessions is not None and session_key in sessions:
                return
            srv.local_generating_queries = int(getattr(srv, "local_generating_queries", 0) or 0) + 1
            if session_key and sessions is not None:
                sessions.add(session_key)
    except Exception:
        pass


async def _decrement_generating_only_slot(srv, session_key: str | None = None) -> None:
    """Decrement generating-only slot for *session_key* (safe / not negative).

    Also clears any remaining prefill hold (prefill-only aborts).

    Called from the streaming generator's ``finally`` block (``router.py:1790``)
    after stream termination. If this call is skipped — e.g., due to an
    exception in the preceding slot-save path (``router.py:1700-1722``)
    — the session key leaks into ``local_generating_queries`` /
    ``local_generating_sessions`` and wedges the dispatch pool at capacity.

    Self-healing: the dispatch cleanup loop periodically reclaims such stale
    entries via ``_recover_stuck_generating_queries`` (LP-0MTYAWDCQ006RGYU).
    """
    # Clear prefill hold for prefill-only sessions (no generating).
    try:
        _p = getattr(srv, "local_prefill_in_flight", None)
        if _p is not None and session_key and session_key in _p:
            _plock = getattr(srv, "local_prefill_in_flight_lock", None)
            if _plock is not None:
                async with _plock:
                    _p.pop(session_key, None)
            else:
                _p.pop(session_key, None)
            try:
                from proxy.contention_queue import wake
                await wake(1)
            except Exception:
                pass
    except Exception:
        pass
    if not hasattr(srv, "local_generating_queries"):
        return
    if not hasattr(srv, "local_generating_sessions") or getattr(srv, "local_generating_sessions", None) is None:
        try:
            srv.local_generating_sessions = set()  # type: ignore[attr-defined]
        except Exception:
            pass
    try:
        lock = getattr(srv, "local_generating_queries_lock", None)
        sessions: set | None = getattr(srv, "local_generating_sessions", None)
        if lock is not None and sessions is not None:
            async with lock:
                if session_key and session_key not in sessions:
                    return
                srv.local_generating_queries = max(0, int(getattr(srv, "local_generating_queries", 0) or 0) - 1)
                if session_key:
                    sessions.discard(session_key)
        elif lock is not None:
            async with lock:
                srv.local_generating_queries = max(0, int(getattr(srv, "local_generating_queries", 0) or 0) - 1)
        else:
            if sessions is not None and session_key and session_key not in sessions:
                return
            srv.local_generating_queries = max(0, int(getattr(srv, "local_generating_queries", 0) or 0) - 1)
            if session_key and sessions is not None:
                sessions.discard(session_key)
    except Exception:
        pass
    try:
        from proxy.contention_queue import wake

        await wake(1)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Session tenancy bound (LP-0MVN1IQTF0037WTG AC2)
#
# Per-request dispatch leases bound *in-flight* requests but not *which*
# sessions occupy the pool over time: 27 distinct sessions cycled through 2
# slots in 5.4 h on 2026-10-24, each newcomer evicting the resident session's
# KV prefix. Tenancy bounds the number of distinct sessions that may hold a
# local reservation at once, so a further session's large prompt follows the
# normal chain instead of evicting a resident.
#
# A tenancy is a *lease*, not a lock: it is derived from the existing dispatch
# records (no new lifecycle), it is always re-acquirable by the session that
# already holds it (a session's own next turn is never blocked), and it
# idle-lapses so a genuinely idle resident cannot gate the pool forever.
# ---------------------------------------------------------------------------

#: Skip reason emitted when the tenancy bound refuses a new session.
TENANCY_SKIP_REASON: str = "tenant_limit"

#: Default idle-lapse for a tenancy (seconds). **180 s** — the
#: producer-confirmed think-gap hold (LP-0MVZ9TQX4000DPTS AC1): long enough to
#: cover a typical agent think-gap (the old 30 s lost the resident prefix on
#: every pause), yet never longer than the 180 s no-progress watchdog that
#: reclaims a wedged lease and far inside the 900 s lifetime ceiling (AC6).
#: Deliberately *not* derived from the 30 s adaptive dispatch lease
#: (``local_dispatch_lease_timeout_seconds``): a missing or renamed config key
#: must not silently restore the old hold.
DEFAULT_TENANCY_IDLE_SECONDS: float = 180.0


@dataclass(frozen=True)
class TenancyDecision:
    """Outcome of the tenancy check for one session's large prompt."""

    admitted: bool
    reason: str | None
    occupants: tuple[str, ...] = ()
    tenant_limit: int = 0


def resolve_session_tenants(config: dict | None, max_local: int | None = None) -> int:
    """Resolve ``server.local_session_tenants`` (default: the slot count).

    The shipped config omits the key, so the bound *is* the resolved slot
    count ("N tenants, N slots") and cannot drift from it
    (LP-0MW3GKX7F006VSJ0); an explicit value still overrides the derivation.
    ``0`` disables the bound (unlimited tenants), matching the
    "0 disables" convention of the other admission knobs. Malformed values
    fall back to the slot count so a typo can never widen the bound silently.
    """
    server_cfg = (config or {}).get("server") or {}
    raw = server_cfg.get("local_session_tenants")
    if raw is None:
        return _default_tenants(server_cfg, max_local)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        # Malformed: fall back to the slot count, never to "unlimited".
        return _default_tenants(server_cfg, max_local)
    return max(0, value)


def _default_tenants(server_cfg: dict, max_local: int | None) -> int:
    """Slot count used as the tenancy default ("N tenants, N slots").

    This is the shipped path: ``proxy/config.yaml`` deliberately omits
    ``local_session_tenants`` so the bound follows ``session_slot_pool_size``
    (LP-0MW3GKX7F006VSJ0).
    """
    slots = max_local
    if slots is None:
        try:
            slots = int(server_cfg.get("session_slot_pool_size", 1) or 1)
        except (TypeError, ValueError):
            slots = 1
    return max(1, int(slots))


def resolve_tenancy_idle_seconds(config: dict | None) -> float:
    """Resolve ``server.local_session_tenancy_idle_seconds``.

    A missing, non-positive or malformed value falls back to
    :data:`DEFAULT_TENANCY_IDLE_SECONDS` — the shipped 180 s think-gap hold.
    It deliberately does **not** chain to
    ``server.local_dispatch_lease_timeout_seconds`` (30 s): that derivation
    silently restored the old 30 s hold whenever the tenancy key was missing
    or renamed, which is exactly the regression the 180 s hold replaced. A
    zero would otherwise make tenancy lapse instantly and silently disable
    the bound, so it falls back too.
    """
    server_cfg = (config or {}).get("server") or {}
    raw = server_cfg.get("local_session_tenancy_idle_seconds")
    if raw is None:
        return DEFAULT_TENANCY_IDLE_SECONDS
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_TENANCY_IDLE_SECONDS
    if value <= 0.0:
        return DEFAULT_TENANCY_IDLE_SECONDS
    return value


def evaluate_session_tenancy(
    srv,
    session_key: str | None,
    *,
    endpoint: str | None = None,
    tenants: int | None = None,
    idle_seconds: float | None = None,
    now: float | None = None,
    view=None,
) -> TenancyDecision:
    """Decide whether *session_key* may hold a local tenancy right now.

    Occupants are the distinct sessions that provably hold the pool:

    - sessions with a **live dispatch record** in the same endpoint scope
      (``active`` or an unexpired no-preemption lease), and
    - sessions whose slot is ``is_processing`` in the residency view (they are
      actively prefill/decode-ing, so their prefix is resident).

    A session already among the occupants is always admitted (same-session
    re-entry: a session's own next turn is never blocked behind itself). An
    occupant is dropped once its tenancy idle-lapses (``now - last activity >=``
    *idle_seconds*), so an abandoned resident cannot gate the pool.

    Fail-open: any unexpected error admits (admission must never break because
    a registry read went wrong), and ``tenants <= 0`` disables the bound.

    Returns:
        A :class:`TenancyDecision`. ``admitted`` False only when a *new*
        session would exceed the bound; ``reason`` is then
        :data:`TENANCY_SKIP_REASON`.
    """
    if tenants is None:
        tenants = resolve_session_tenants(None)
    if idle_seconds is None:
        idle_seconds = DEFAULT_TENANCY_IDLE_SECONDS
    if tenants <= 0 or not session_key:
        return TenancyDecision(True, None, (), tenants)

    current = time.monotonic() if now is None else float(now)
    ep_scope = endpoint or ""
    occupants: list[str] = []

    try:
        records = dict(getattr(srv, "local_dispatch_records", None) or {})
    except Exception:
        return TenancyDecision(True, None, (), tenants)

    # Snapshot the record dicts so a concurrent lease refresh cannot mutate a
    # record mid-decision.
    for key, record in records.items():
        if not isinstance(record, dict):
            continue
        key_endpoint = key[0] if isinstance(key, tuple) and key else ""
        if key_endpoint != ep_scope:
            continue
        owner = _dispatch_key_session_id(key)
        if not owner or owner in occupants:
            continue
        live = bool(record.get("active")) or float(
            record.get("expires_at") or 0.0
        ) > current
        if not live:
            continue
        last_activity = record.get("last_progress_ts") or record.get("started_at")
        try:
            lapsed = (
                last_activity is not None
                and (current - float(last_activity)) >= float(idle_seconds)
            )
        except (TypeError, ValueError):
            lapsed = False
        if lapsed:
            # LP-0MXMI4T8N006NR8B AC3: a tenancy lapse is never silent — the
            # 180 s idle lapse logs a named, countable reason.
            try:
                logger.info(
                    "tenancy_idle_lapse session=%s idle_seconds=%.1f "
                    "reason=tenancy_idle_lapsed",
                    owner,
                    float(idle_seconds),
                )
            except Exception:
                pass
            continue
        occupants.append(owner)

    if view is not None and getattr(view, "known", False):
        try:
            processing = view.processing_sessions(endpoint=endpoint)
        except Exception:
            processing = ()
        for owner in processing:
            if owner and owner not in occupants:
                occupants.append(owner)

    if session_key in occupants:
        return TenancyDecision(True, None, tuple(occupants), tenants)
    if len(occupants) >= tenants:
        return TenancyDecision(False, TENANCY_SKIP_REASON, tuple(occupants), tenants)
    return TenancyDecision(True, None, tuple(occupants), tenants)


async def _save_evicted_snapshot(
    srv,
    session_key: str | None,
    *,
    endpoint: str | None,
    plan,
    reason: str,
) -> None:
    """Detached: persist an evicted session's KV snapshot (AC6).

    Runs as a detached task so a reclaim path never blocks the cleanup cycle
    on a multi-second KV save (and never holds the dispatch-records lock while
    doing it). Fail-soft: a gated or failed save is reported by
    :func:`proxy.session.save_evicted_session_snapshot`, never raised.
    """
    try:
        from proxy import session as session_mod

        await session_mod.save_evicted_session_snapshot(
            session_key,
            _server_config_of(srv),
            endpoint=endpoint,
            reason=reason,
            plan=plan,
        )
    except Exception:
        pass


def _record_local_eviction(
    srv,
    session_key: str | None,
    *,
    endpoint: str | None = None,
    reason: str,
    abort_reason: str | None = None,
    slot_id: int | None = None,
    slot_owner_session: str | None = None,
) -> bool:
    """Emit the shared eviction event and schedule the snapshot save (AC6).

    One chokepoint for every tenancy/lease reclaim, so the ERROR-level
    ``local_eviction`` record (the convention owned by
    ``LP-0MVN3KMGI009BZ0D`` AC7, see :mod:`proxy.admission_events`) and the
    "save the evicted prefix so the client restores warm" step can never
    drift apart.

    LP-0MVWPK2VH008YWBD AC1: this is also where ``llama_slot_steal_total{reason}``
    is incremented. A reclaim discards the resident KV prefix, so the counter
    and this event describe the same handover, and the label reuses the
    ``reason`` the save/restore path already receives.

    *abort_reason* names the distinct cause for the per-session abort registry
    when it differs from the eviction event's ``reason`` (LP-0MXBBYHQJ004P07H):
    the watchdog reports the umbrella ``tenancy_lease_expired`` on the
    ``local_eviction`` line (grammar unchanged — AC4) while the stream-error
    message must name the distinct verdict (``prefill_eta_exceeded``).

    Returns whether a snapshot save was planned (i.e. not gated off).
    """
    plan = None
    try:
        from proxy import session as session_mod

        plan = session_mod.plan_eviction_snapshot(
            session_key, _server_config_of(srv), endpoint=endpoint
        )
    except Exception:
        plan = None

    # LP-0MVWPK2VH008YWBD AC1: count the slot steal/eviction under the same
    # reason label the save/restore path uses. Best-effort: a metrics failure
    # must never change a reclaim decision.
    try:
        from proxy.metrics import record_slot_steal

        record_slot_steal(reason)
    except Exception:
        pass

    # Name the abort for the stream-error message (LP-0MX5CN15F003KJUR AC2): a
    # ReadError that follows a proxy-side release must not be reported as a
    # llama-server fault.
    try:
        from proxy.local_abort_reason import note_local_abort

        note_local_abort(session_key, abort_reason or reason)
    except Exception:
        pass

    slot_owner = slot_owner_session or session_key
    try:
        from proxy.admission_events import log_local_eviction

        log_local_eviction(
            srv,
            session_key,
            reason,
            endpoint=endpoint,
            slot_id=slot_id if slot_id is not None else (plan[0] if plan else None),
            slot_owner_session=slot_owner,
            snapshot_planned=plan is not None,
        )
    except Exception:
        pass

    # LP-0MVT2QFAP0082BKR (AC eviction): the reclaimed slot no longer holds this
    # session's prefix, so its captured measurement is stale. Every reclaim
    # reason funnels through this chokepoint, so clearing here covers them all:
    # the next admission for the session must report
    # ``unavailable:no_prior_measurement`` instead of reusing a ratio measured
    # against a prefix the pool has dropped. The routed model is deliberately
    # not known here, so every model's measurement for the session goes.
    # Fail-open: clearing never raises and never changes a decision.
    try:
        from proxy.measured_prefill import clear_measured_prefill

        clear_measured_prefill(None, session_key)
    except Exception:
        pass

    if plan is not None:
        _spawn_detached_release(
            _save_evicted_snapshot(
                srv, session_key, endpoint=endpoint, plan=plan, reason=reason
            )
        )
    return plan is not None


def _record_served_dispatch_release(
    srv,
    session_key: str | None,
    *,
    endpoint: str | None = None,
    reason: str = DECODE_STALLED_REASON,
) -> bool:
    """Release a **served** dispatch as normal churn (LP-0MXKAD9MS0001MOM AC3).

    ``mark_local_first_byte`` states the contract: once a client-visible chunk
    has been forwarded the dispatch is no longer "accepted and unserved", so a
    later release is normal churn and must not be reported as an eviction
    error (LP-0MVN4LCED00661MX AC3). Until this change the sweep still called
    :func:`_record_local_eviction` and :func:`_record_abandoned_identity` for
    such records, which is what converted a 14 s mid-decode cut into a 900 s
    ``abandoned_slot_drain`` deferral for the whole session (2026-12-12,
    ``herdr-1797070043-479323-23850``).

    Kept from the eviction chokepoint because they are still correct for a
    served release: the ``llama_slot_steal_total{reason}`` counter, the stale
    measured-prefill clearing, and the KV snapshot save (so the next turn
    restores warm). Deliberately dropped: the ERROR ``local_eviction`` event
    and the abandoned-slot registry entry. Returns whether a snapshot save was
    planned. Never raises.
    """
    plan = None
    try:
        from proxy import session as session_mod

        plan = session_mod.plan_eviction_snapshot(
            session_key, _server_config_of(srv), endpoint=endpoint
        )
    except Exception:
        plan = None

    try:
        from proxy.metrics import record_slot_steal

        record_slot_steal(reason)
    except Exception:
        pass

    try:
        from proxy.measured_prefill import clear_measured_prefill

        clear_measured_prefill(None, session_key)
    except Exception:
        pass

    try:
        srv.logger.info(
            "served_dispatch_released session=%s reason=%s endpoint=%s "
            "snapshot_planned=%s → served dispatch released as normal churn "
            "(no eviction event, no abandoned-slot drain)",
            session_key if session_key else "unknown",
            reason,
            endpoint or "default",
            plan is not None,
        )
    except Exception:
        pass

    if plan is not None:
        _spawn_detached_release(
            _save_evicted_snapshot(
                srv, session_key, endpoint=endpoint, plan=plan, reason=reason
            )
        )
    return plan is not None


def _queue_wait_seconds_from_request(request) -> float | None:
    """Return the contention-queue wait stamped on *request*, if any.

    LP-0MWKQJHSM000CI6W: the eviction line reports how much queue wait
    preceded the dispatch (the V1 window buckets it), so the record stores the
    measured value at admission. A request that never queued (or a call site
    without a request object) carries ``None`` — rendered as ``unknown``, never
    guessed as ``0``.
    """
    if request is None:
        return None
    try:
        value = getattr(request, "_contention_queue_wait_seconds", None)
        if value is None:
            return None
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def _dispatch_prompt_fp(request, body_json: dict | None) -> str | None:
    """The stable prompt identity for a dispatch record (LP-0MWM0CPQN009SHJR).

    Prefers the fingerprint stamped on the request at the earliest body parse
    (before session-delta rewriting mutates ``messages``), so the record, the
    eviction line and the ``local_dispatch_outcome`` lines all agree on one
    join key; falls back to recomputing from *body_json* for a caller that
    never stamped it. Never raises.
    """
    try:
        stamped = getattr(request, "_prompt_fp", None) if request is not None else None
    except Exception:
        stamped = None
    if stamped:
        return stamped
    try:
        from proxy.retry_outcome import prompt_fingerprint

        return prompt_fingerprint(body_json)
    except Exception:
        return None


def _dispatch_evidence(
    body_json: dict | None,
    model_name: str | None,
    session_key: str | None,
    *,
    admission_evidence: dict | None = None,
    prompt_fp: str | None = None,
) -> dict:
    """Accepted-dispatch evidence for the post-acceptance eviction event.

    LP-0MVN4LCED00661MX AC2: the eviction ERROR must carry the numbers the
    admission model used, so a defect is diagnosable without log archaeology.
    Captured ONCE at record creation (cheap, best-effort) and never recomputed
    on release — the values must describe the decision that admitted the
    dispatch, not the state at eviction.

    LP-0MVODJ3P6000AIUM (AC1/AC4): the authoritative source is the admission-
    time snapshot threaded from the routing/admission decision
    (``admission_evidence``, stamped once on the request before the first
    local dispatch — see ``provider._stamp_local_admission_evidence``). The
    numbers are stored verbatim, never recomputed from the request body or a
    drifted cached-ratio sample at record creation.

    LP-0MW959RRO008AAH9 (AC10a/AC10b): the same snapshot carries the **slot
    id** assigned by candidate-first admission, so the record persists the slot
    the verdict was measured against, and the record's llama task id is
    resolved from the already-cached ``/slots`` snapshot (never a new upstream
    call). A slot that is not yet processing resolves to *unavailable* with an
    explicit reason; the release path re-resolves it (see
    ``admission_events.record_eviction_after_acceptance``).

    Fallback (AC4): when no admission decision is available (a record created
    outside the guarded routing path, e.g. legacy callers), the pricing fields
    are emitted as explicit ``None`` markers — the eviction event renders them
    as ``0``/``unknown`` — rather than silently recomputed from drifted inputs,
    so a ``new_tokens > budget`` field is unambiguous evidence of an
    over-budget admission and never a re-pricing artefact. The slot/task
    identity keeps the same ``None`` fallback: only the guarded path claims an
    association.

    ``body_json`` / ``model_name`` / ``session_key`` are retained for call-site
    compatibility only: the prompt is deliberately NOT re-estimated and the
    cached ratio is deliberately NOT re-sampled here (that recompute was the
    defect this fixes).
    """
    evidence: dict = {
        "estimated_tokens": None,
        "cached_ratio": None,
        "new_tokens": None,
        "eta_prefill_s": None,
        "slot_id": None,
        "llama_task_id": None,
        "first_byte_seen": False,
        # LP-0MWM0CPQN009SHJR: the stable prompt identity, computed from the
        # client's ORIGINAL body (before session-delta rewriting) and threaded
        # here by the caller. It is recorded even when no admission snapshot
        # exists, so the abort line always carries a join key (rendered
        # ``unknown`` when absent) and a pre-change record stays parseable.
        "prompt_fp": prompt_fp,
    }
    if not isinstance(admission_evidence, dict):
        return evidence
    try:
        estimated = admission_evidence.get("estimated_tokens")
        if estimated is not None:
            evidence["estimated_tokens"] = max(0, int(estimated))
        ratio = admission_evidence.get("cached_ratio")
        if ratio is not None:
            try:
                evidence["cached_ratio"] = min(1.0, max(0.0, float(ratio)))
            except (TypeError, ValueError):
                evidence["cached_ratio"] = None
        new_tokens = admission_evidence.get("new_tokens")
        if new_tokens is not None:
            evidence["new_tokens"] = max(0, int(new_tokens))
        eta = admission_evidence.get("eta_prefill_s")
        if eta is not None:
            try:
                value = float(eta)
                evidence["eta_prefill_s"] = value if value == value else None
            except (TypeError, ValueError):
                evidence["eta_prefill_s"] = None
        # The candidate slot assigned at admission (AC10a): the association key
        # the residency verdict was measured against. The registry pin in
        # ``_pin_dispatch_slot`` is the fallback for a snapshot without one.
        slot_id = admission_evidence.get("slot_id")
        if _abandoned_slot_is_real_id(slot_id):
            evidence["slot_id"] = int(slot_id)  # type: ignore[arg-type]
    except Exception:
        pass
    _stamp_llama_task_identity(evidence)
    return evidence


def mark_local_first_byte(srv, session_key: str | None, endpoint: str | None = None) -> None:
    """Flag the session's dispatch record as having served a first byte (AC3).

    After this the dispatch is no longer "accepted and unserved", so a later
    release is normal churn and must NOT be reported as an eviction error.
    Best-effort: a missing record or lock is a no-op.

    LP-0MVOJ6KAW004EBV0 AC2: also records the per-session first-byte timestamp
    in the contention queue so the fairness yield recognises a returning
    session after its dispatch record is released/popped at turn end.
    """
    try:
        key = _dispatch_lease_key(endpoint, session_key)
        records = getattr(srv, "local_dispatch_records", None)
        if records is not None:
            record = records.get(key)
            if record is None:
                # Legacy string-key form (pre per-endpoint keys).
                record = records.get(session_key) if session_key else None
            if record is not None:
                record["first_byte_seen"] = True
    except Exception:
        pass
    try:
        from proxy import contention_queue

        contention_queue.note_local_first_byte(session_key)
    except Exception:
        pass


def _emit_eviction_after_acceptance(
    srv,
    session_key: str | None,
    reason: str,
    record: dict | None,
    *,
    endpoint: str | None = None,
    extra_fields: Mapping[str, Any] | None = None,
) -> bool:
    """Report an accepted-and-unserved dispatch release (AC1/AC7).

    Thin wrapper over :func:`proxy.admission_events.record_eviction_after_acceptance`
    so the release paths share one call shape; *extra_fields* carries the
    caller-specific measured evidence (LP-0MVR7IN0O000DPXN AC6). Never raises:
    an eviction path is already an exceptional path.
    """
    try:
        from proxy.admission_events import record_eviction_after_acceptance

        return record_eviction_after_acceptance(
            srv,
            session_key,
            reason,
            record,
            endpoint=endpoint,
            extra_fields=extra_fields,
        )
    except Exception:
        return False


def _should_yield_local_dispatch_for_fairness(
    srv,
    session_key: str | None,
    own_record: dict | None,
    request=None,
    *,
    now: float | None = None,
) -> bool:
    """Whether a returning session must yield the gate to queued sessions.

    LP-0MVOJ6KAW004EBV0 AC2 (request-boundary yield): a session that already
    delivered a local first byte and is re-acquiring between turns gives way
    when another session is waiting in the contention queue (or while its own
    yield hold-off is still in effect, so the woken waiter wins the slot).
    In-request re-acquisitions (the request already carries a dispatch token)
    and active streaming records are never yielded: this is a turn-boundary
    decision, never a mid-stream kill (Appendix Q2).
    """
    if not session_key:
        return False
    if _get_fairness_yield_holdoff_seconds(srv) <= 0:
        return False
    if request is not None and _dispatch_token_from_request(request) is not None:
        # Within-request re-acquisition (provider retry loop): not a boundary.
        return False
    try:
        from proxy import contention_queue
    except Exception:
        return False
    current = time.monotonic() if now is None else now
    grace = _get_contention_queue_lease_grace_seconds(srv)
    if not contention_queue.has_recent_local_first_byte(
        session_key, grace, now=current
    ):
        return False
    if isinstance(own_record, dict) and own_record.get("active"):
        streaming = _dispatch_streaming_tokens(own_record)
        # A legacy active record (no marker) or one still streaming a response
        # is genuine in-flight work: never yield it mid-stream.
        if streaming is None or streaming:
            return False
    if contention_queue.in_fairness_yield_holdoff(
        session_key, now=current
    ):
        return True
    return contention_queue.other_session_waiter_count(session_key) > 0


async def _apply_fairness_yield(
    srv, session_key: str, *, endpoint: str | None = None
) -> bool:
    """Release a yielding session's idle lease and start its hold-off.

    Returns whether a dispatch record was released. The queued waiter is woken
    (by the release, or explicitly when there was no idle record) so it can
    claim the freed slot. Retention state is deliberately preserved: the
    yielding session stays a recent local owner (warm-slot affinity, AC3).
    """
    holdoff = _get_fairness_yield_holdoff_seconds(srv)
    released = False
    try:
        released = await _release_local_dispatch(
            srv, session_key, endpoint=endpoint, reason="fairness_yield"
        )
    except Exception:
        released = False
    try:
        from proxy import contention_queue

        contention_queue.note_fairness_yield(
            session_key, holdoff if holdoff > 0 else 0.0
        )
        if not released:
            await contention_queue.wake(1)
    except Exception:
        pass
    try:
        srv.logger.info(
            "local_dispatch_yield session=%s reason=other_sessions_queued "
            "released_idle_lease=%s holdoff=%.0fs",
            session_key or "unknown",
            released,
            holdoff,
        )
    except Exception:
        pass
    return released


async def _try_acquire_local_dispatch(
    srv,
    max_local: int,
    session_key: str,
    backend: str,
    body_json: dict | None = None,
    model_name: str | None = None,
    admission_evidence: dict | None = None,
    request=None,
) -> tuple:
    """Try to acquire the local dispatch for *session_key*.

    Returns ``(acquired, owner, active_count, retry_after)`` where:

    - *acquired* is True if the local backend was acquired for the caller.
    - *owner* is the session ID that currently holds the lease (or None).
    - *active_count* is the current number of active local queries after
      acquisition (or 0 if denied).
    - *retry_after* is a suggested retry delay in seconds (minimum 1).

    N-aware dispatch: allows up to *max_local* concurrent sessions to hold
    dispatch leases. When fewer than *max_local* leases are held by *other*
    sessions, a new session can acquire. Same-session re-acquisition is
    always permitted.

    The no-preemption policy means that an inactive lease (post-request
    cooldown) reserves its slot for the owning session. Other sessions are
    blocked only when the total number of occupied slots (active + inactive
    unexpired leases from other sessions) reaches *max_local*.

    Expired lease records (inactive and past their *expires_at* threshold)
    are cleaned before the occupancy check, freeing their slots.

    Lock ordering: ``local_active_queries_lock`` is acquired before
    ``local_dispatch_records_lock`` so the records-based occupancy count
    and the ``local_active_queries`` counter check are atomic with respect
    to all counter mutators. This matches the lock order used by
    ``_increment_local_active_queries``/``_decrement_local_active_queries``
    and prevents a TOCTOU false 503 under concurrent anonymous-session
    increments (LP-0MS8ZM98R000M8AN).

    When *body_json* is provided, the lease timeout is extended adaptively
    based on the estimated prompt token count. This prevents mid-stream
    lease expiry during the cache prefill phase for large-context requests
    (LP-0MRDUQ9QC003LDDP).

    If the server does not have *local_dispatch_records* or
    *local_dispatch_records_lock* attributes (legacy state), the function
    silently returns ``(True, None, 0, 1.0)`` to allow the request.

    Post-deadline thrash gate (LP-0MVSAMN14001DMTY AC1/AC2): this is the
    **lease acquisition choke point**, so every path that can obtain a local
    dispatch lease — the provider chain, the provider's in-request local retry
    loops (``local_slot_exhaustion_retry`` / ``local_http_retry``), ``ui.py``'s
    direct dispatch, the contention-queue re-dispatch — passes through
    :func:`_local_dispatch_gate` *before* the record is created. A request
    whose local dispatch was cancelled by the prefill deadline is refused
    (``reason=post_deadline_terminal``) and a session whose post-deadline
    cooldown is armed for this prompt is refused
    (``reason=prefill_thrash_cooldown``), so the ~150 ms post-release
    re-acquisition observed on 2026-10-26 is impossible even on the paths that
    never consult provider.py's chain gate.
    """
    # Guard: skip if dispatch tracking is not initialised
    if not hasattr(srv, "local_dispatch_records") or not hasattr(srv, "local_dispatch_records_lock"):
        # Legacy state has no record to pair a credit with: the anonymous
        # increment path keeps its unconditional accounting and this request
        # must not decrement a credit it never took (it carries no dispatch
        # token, which is what the release paths key on).
        return (True, None, 0, 1.0)

    _thrash_fp = (
        _prefill_thrash_fingerprint(body_json)
        if isinstance(body_json, dict)
        else None
    )
    _gate_refused, _gate_reason, _gate_remaining = _local_dispatch_gate(
        srv,
        session_key,
        request=request,
        fingerprint=_thrash_fp,
        entry="lease_acquire",
    )
    if _gate_refused:
        return (False, None, 0, max(1.0, _gate_remaining))

    lease_timeout = _get_adaptive_lease_timeout_seconds(srv, body_json)
    now = time.monotonic()

    # LP-0MVOJ6KAW004EBV0 AC2 (request-boundary fairness yield): a returning
    # session that already delivered a first byte yields the local gate to a
    # queued other-session waiter instead of re-acquiring indefinitely. Own
    # active streaming work and in-request re-acquisitions are exempt.
    _fairness_preview = srv.local_dispatch_records.get(
        _dispatch_lease_key(backend, session_key)
    )
    if not isinstance(_fairness_preview, dict) and session_key:
        _fallback_preview = srv.local_dispatch_records.get(session_key)
        if isinstance(_fallback_preview, dict):
            _fairness_preview = _fallback_preview
    if _should_yield_local_dispatch_for_fairness(
        srv,
        session_key,
        _fairness_preview if isinstance(_fairness_preview, dict) else None,
        request,
        now=now,
    ):
        await _apply_fairness_yield(srv, session_key, endpoint=backend)
        if request is not None:
            try:
                request._local_fairness_yield = True
            except Exception:
                pass
        _holdoff = _get_fairness_yield_holdoff_seconds(srv)
        return (False, None, 0, max(1.0, _holdoff))

    # Lock ordering: acquire local_active_queries_lock BEFORE
    # local_dispatch_records_lock so the occupancy count (records) and the
    # active-counter check are atomic w.r.t. all counter mutators
    # (_increment_local_active_queries / _decrement_local_active_queries,
    # which themselves take the active lock first). This closes the TOCTOU
    # window in which an anonymous-session increment could land between the
    # records count and the counter check and falsely deny an explicit
    # session that had a free slot (LP-0MS8ZM98R000M8AN).
    record_key = _dispatch_lease_key(backend, session_key)
    # The record dict's key type tells us whether the deployment is endpoint-
    # aware (multi-backend, LP-0MRPILSMW004T4H8): once any per-endpoint tuple
    # key exists, per-endpoint records are the authoritative occupancy source
    # and the global counter is no longer consulted. In legacy single-server
    # mode (no tuple keys), the global ``local_active_queries`` counter keeps
    # its original deny semantics.
    has_endpoint_records = any(
        isinstance(k, tuple) for k in srv.local_dispatch_records
    )
    endpoint_scope = (
        backend if (isinstance(record_key, tuple) and backend and backend != "local")
        else ""
    )
    try:
        async with srv.local_active_queries_lock:
            async with srv.local_dispatch_records_lock:
                # Multi-backend per-endpoint scoping (LP-0MRPILSMW004T4H8):
                # record keys are ``(endpoint, session_key)``. Derive the
                # record key + endpoint scope so only records in the same
                # endpoint scope count toward occupancy.
                record_key = _dispatch_lease_key(backend, session_key)
                has_endpoint_records = any(
                    isinstance(k, tuple) for k in srv.local_dispatch_records
                )
                endpoint_scope = (
                    backend if (isinstance(record_key, tuple) and backend and backend != "local")
                    else ""
                )
                # AC1 (LP-0MW0KZTWC004HXQ5): clean expired/inactive records
                # *before* counting, so a stale record can never block a live
                # dispatch. Named so the invariant has a unit-test seam.
                _prune_stale_dispatch_records(srv, now)

                own_record = srv.local_dispatch_records.get(record_key)
                own_has_lease = (
                    own_record is not None
                    and (
                        own_record.get("active")
                        or own_record.get("expires_at", 0) > now
                    )
                )

                occupied_by_others = 0
                first_occupied_owner = None
                for existing_key, record in srv.local_dispatch_records.items():
                    if existing_key == record_key:
                        continue
                    if has_endpoint_records:
                        # Endpoint-aware mode: only records in the same
                        # endpoint scope count toward this server's pool.
                        ek_endpoint = existing_key[0] if isinstance(existing_key, tuple) else ""
                        if ek_endpoint != endpoint_scope:
                            continue
                    if record.get("active") or record.get("expires_at", 0) > now:
                        occupied_by_others += 1
                        if first_occupied_owner is None:
                            first_occupied_owner = _dispatch_key_session_id(existing_key)
                _generating_count = _get_generating_only_count(srv)
                # LP-0MWL5KL0J006ZVDG: price the cap with the *live* prefill
                # count. A ``local_prefill_in_flight`` marker with no backing
                # dispatch record (an orphan left by a deletion path that did
                # not pop it) is not a running prefill and must not deny a
                # dispatch. A marker backed by an ``active`` record is still
                # counted, so ``local_max_concurrent_prefills`` serialisation
                # is preserved exactly. The raw count is kept exported for
                # observability/back-compat (``_get_prefill_in_flight_count``),
                # but it is not the priced quantity.
                _prefill_count = _get_live_prefill_in_flight_count(srv)
                has_generating_state = (
                    hasattr(srv, "local_generating_queries")
                    or hasattr(srv, "local_generating_sessions")
                    or hasattr(srv, "local_generating_queries_lock")
                )
                if not own_has_lease:
                    if has_generating_state:
                        # Generating-only pool (LP-0MTH7JX82000YS5N): prefill
                        # dispatches do not count against the cap — only
                        # generating sessions do. Inactive leases (cooldown)
                        # are not counted here; they are covered by the
                        # streaming-phase counter.
                        if _generating_count >= max_local:
                            active_owner = None
                            for ek, er in srv.local_dispatch_records.items():
                                if ek != record_key and er.get("active"):
                                    active_owner = _dispatch_key_session_id(ek)
                                    break
                            if active_owner is None:
                                active_owner = first_occupied_owner
                            return (False, active_owner, _generating_count, max(1.0, lease_timeout))
                        # Prefill-aware guard (LP-0MTJET4I5009EHNX): cap
                        # concurrent prefills to ``parallel`` (max_local) so
                        # the llama-server internal queue does not saturate.
                        # Serialised by default since LP-0MVGDUUV3001XFRJ: at
                        # most ``local_max_concurrent_prefills`` (default 1)
                        # prefills share the GPU, because prefills do not scale
                        # (47.8 % shared the GPU, halving per-request prefill
                        # throughput at flat aggregate tok/s).
                        if _prefill_count >= _effective_prefill_cap(
                            _server_config_of(srv), max_local
                        ):
                            active_owner = None
                            for ek, er in srv.local_dispatch_records.items():
                                if ek != record_key and er.get("active"):
                                    active_owner = _dispatch_key_session_id(ek)
                                    break
                            if active_owner is None:
                                active_owner = first_occupied_owner
                            return (False, active_owner, _prefill_count, max(1.0, lease_timeout))
                        # Also enforce the traditional slot-cap when no
                        # generating backing state is present (legacy).
                    else:
                        if occupied_by_others >= max_local:
                            return (False, first_occupied_owner, occupied_by_others, max(1.0, lease_timeout))
                else:
                    # Lease-holding session re-acquisition (LP-0MU09CAL3001MP0Z).
                    # No-preemption: allow this session to re-acquire, but
                    # still respect the generating-only cap so that
                    # ``active`` never exceeds ``max_local``.
                    if has_generating_state and _generating_count >= max_local:
                        active_owner = None
                        for ek, er in srv.local_dispatch_records.items():
                            if ek != record_key and er.get("active"):
                                active_owner = _dispatch_key_session_id(ek)
                                break
                        if active_owner is None:
                            active_owner = first_occupied_owner
                        return (False, active_owner, _generating_count, max(1.0, lease_timeout))


                # Exactly-once credit (LP-0MVWF78QK0060TZH AC1/AC2, merged with
                # the per-dispatch identity of LP-0MVYZEYZY003IQAH): one credit
                # and one token per *dispatch*. A re-acquisition by the very
                # same dispatch — ``_try_acquire_local_dispatch`` called again
                # inside one request (a provider retry loop) — must not take a
                # second credit: that dispatch has a single end-of-request
                # cleanup, so the extra increment could never be released (AC2
                # audit row 20). Any other acquisition (a new turn, a queued
                # sibling, a single-flight duplicate) is a distinct in-flight
                # request: it takes its own credit and its own token, and the
                # record keeps both in ``dispatch_credits`` so each can be
                # released exactly once. A record that is already active is
                # *preserved* (``started_at``, ``stream_cm`` pin, evidence,
                # progress baseline) instead of overwritten, so an overlapping
                # dispatch can never erase the live one's identity.
                _prior_token = _dispatch_token_from_request(request)
                _resume_token = (
                    _prior_token is not None
                    and isinstance(own_record, dict)
                    and _prior_token in (_dispatch_credit_tokens(own_record) or ())
                )
                if isinstance(own_record, dict) and own_record.get("active"):
                    # LP-0MXQ2SM1E000LW1Z AC1/AC2: a later turn joining this
                    # active record first drops the credits of turns whose
                    # dispatch already terminated (terminal chunk seen, credit
                    # never released), so one leaked credit cannot pin the
                    # record active forever. Live siblings (tokens still in
                    # the streaming set) and this request's own prior token
                    # are never pruned.
                    _prune_finished_dispatch_credits(
                        srv, record_key, own_record, exclude_token=_prior_token
                    )
                    _existing_credits = _dispatch_credit_tokens(own_record)
                    if _resume_token:
                        dispatch_token = _prior_token
                        _credit_taken = False
                        if _existing_credits is None:
                            own_record["dispatch_credits"] = [dispatch_token]
                            own_record["streaming_dispatch_tokens"] = [
                                dispatch_token
                            ]
                            # LP-0MXQ2SNLK007S65X AC3: a resumed turn's token is
                            # live again, so any idle stamp on the record is
                            # cleared (the record must not reconcile).
                            _sync_streaming_idle_stamp(own_record)
                    else:
                        dispatch_token = _new_dispatch_token()
                        _credit_taken = True
                        own_record["dispatch_credits"] = [
                            *(_existing_credits or []),
                            dispatch_token,
                        ]
                        own_record["dispatch_token"] = dispatch_token
                        # LP-0MWNHBFN6000GH2J AC1: an overlapping dispatch of
                        # this session is streaming until its own terminal
                        # chunk, so its token joins the record's streaming set.
                        _add_streaming_dispatch_token(own_record, dispatch_token)
                    own_record["expires_at"] = now + lease_timeout
                    # LP-0MVYWLHNI000AQ7X AC1: a re-acquired record belongs to
                    # this turn now, so the clamp names the live turn.
                    _own_turn = get_turn_id(request)
                    if _own_turn:
                        own_record["turn"] = _own_turn
                    # LP-0MXQ2WV9U0064JR1: keep the prompt-scoped thrash key on
                    # the record so a watchdog release arms the same cooldown
                    # window the deadline/measured-abort detours arm.
                    if _thrash_fp:
                        own_record["prefill_thrash_fp"] = _thrash_fp
                else:
                    dispatch_token = _new_dispatch_token()
                    _credit_taken = True
                    # LP-0MX3VMF7Z0024SOK: stamp the *resolved* client identity
                    # on the lease record (the existing ``_resolve_client_ip``
                    # seam, via ``_client_identity_extra``) and open the host's
                    # live count, so per-host attribution exists in-process
                    # without a second scheduler or an extra upstream read. A
                    # background acquisition has no Request in scope and so
                    # fabricates nothing; its release accounts to
                    # ``lease_hosts.UNKNOWN_HOST``.
                    _lease_identity = _client_identity_extra(request)
                    _lease_host = (
                        _lease_identity.get("client_ip")
                        or lease_hosts.UNKNOWN_HOST
                    )
                    srv.local_dispatch_records[record_key] = {
                        "backend": backend,
                        "started_at": now,
                        # LP-0MVOJ6KAW004EBV0 AC1: first acquisition of this
                        # no-first-byte hold chain. Preserved when a same-
                        # session re-acquisition reuses the active record.
                        "no_first_byte_hold_started_at": now,
                        "active": True,
                        "expires_at": now + lease_timeout,
                        "model_name": model_name,
                        "endpoint": backend,
                        # LP-0MVYWLHNI000AQ7X AC1: the dispatch identity the
                        # self-healing clamp reports (it runs outside any
                        # request context, so the turn cannot be read there).
                        "session": session_key,
                        "turn": get_turn_id(request) or "",
                        # LP-0MXQ2WV9U0064JR1: the prompt-scoped thrash key
                        # the watchdog sweep uses to arm the post-deadline
                        # cooldown (the same digest the gate consults).
                        "prefill_thrash_fp": _thrash_fp,
                        # LP-0MVYZEYZY003IQAH: per-dispatch identity so a late
                        # teardown/release can be scoped to its own dispatch
                        # instead of the shared session record.
                        "dispatch_token": dispatch_token,
                        # LP-0MVWF78QK0060TZH AC1/AC2: the outstanding counter
                        # credits this record holds, oldest first, so every
                        # dispatch's increment can be released exactly once.
                        "dispatch_credits": [dispatch_token],
                        # LP-0MWNHBFN6000GH2J AC1: the dispatch is streaming
                        # until its response's terminal chunk is seen.
                        "streaming_dispatch_tokens": [dispatch_token],
                        # LP-0MUCEFB8E003YVFF: no-progress watchdog baseline.
                        "last_progress": 0,
                        "last_progress_ts": now,
                        # LP-0MVN4LCED00661MX AC2: admitted-dispatch evidence.
                        # LP-0MVODJ3P6000AIUM AC1/AC4: verbatim admission-time
                        # snapshot when one was threaded; explicit ``None``
                        # markers (never a recompute) otherwise.
                        **_dispatch_evidence(
                            body_json,
                            model_name,
                            session_key,
                            admission_evidence=admission_evidence,
                            # LP-0MWM0CPQN009SHJR: the retry-join key from the
                            # client's original body.
                            prompt_fp=_dispatch_prompt_fp(request, body_json),
                        ),
                        # LP-0MWKQJHSM000CI6W: the measured contention-queue
                        # wait is release-context evidence for the V1 window.
                        "queue_wait_s": _queue_wait_seconds_from_request(request),
                        # LP-0MX3VMF7Z0024SOK AC1: the host this lease belongs
                        # to, so every release path can attribute its
                        # slot-seconds without a Request in scope. ``None``
                        # when the acquisition had none (never fabricated).
                        "client_ip": _lease_identity.get("client_ip"),
                        "client_ip_source": _lease_identity.get("client_ip_source"),
                    }
                    # One ``observe_start`` per acquired lease, paired with the
                    # single ``observe_release`` its release path records
                    # (LP-0MX3VMF7Z0024SOK AC1).
                    lease_hosts.observe_start(_lease_host)
                    # LP-0MX3VMQHB000DQJ4 AC3: the acquisition side of the lease
                    # pair. Emitted once per opened lease (next to the single
                    # ``observe_start``) with the same request-scoped identity
                    # the ``lease_released`` lines carry, so per-host
                    # slot-seconds are derivable from the ``lease_acquired`` /
                    # ``lease_released`` timestamp pair alone. A background
                    # acquisition has no Request in scope, so identity is
                    # simply omitted and the line is still emitted.
                    try:
                        srv.logger.info(
                            "lease_acquired session=%s endpoint=%s",
                            session_key if session_key else "unknown",
                            backend or "default",
                            extra=_client_identity_extra(request),
                        )
                    except Exception:
                        pass
                if _credit_taken:
                    srv.local_active_queries += 1
                # LP-0MVYZEYZY003IQAH: stamp the owning request so its
                # end-of-request teardown/release can be scoped to this
                # dispatch (a same-session re-dispatch replaces the token).
                if request is not None:
                    try:
                        request._local_dispatch_token = dispatch_token
                        # LP-0MWNHBFN6000GH2J: a re-acquired/new dispatch has
                        # its own stream, so the terminal-chunk guard resets.
                        _reset_request_stream_finished(request)
                    except Exception:
                        pass
                # LP-0MVUVHAQP001IRKK: pin the slot identity on the record at
                # admission (before any release can free the assignment) so
                # every abandonment path can name the slot it gave up on.
                _pin_dispatch_slot(srv, record_key, session_key, backend)
                # Register prefill hold for the prefill-aware guard.
                try:
                    _p = getattr(srv, "local_prefill_in_flight", None)
                    if _p is not None:
                        _p[session_key] = True
                except Exception:
                    pass
                # Lease-owner retention priority (LP-0MVI2VRT2000V1AP): note
                # the grant so this session keeps contention-queue priority
                # for ``contention_queue_lease_grace_seconds`` after it
                # releases, instead of re-queueing behind a newcomer.
                try:
                    from proxy import contention_queue

                    contention_queue.note_local_grant(session_key)
                except Exception:
                    pass

            return (True, None, getattr(srv, "local_active_queries", 0), max(1.0, lease_timeout))
    except Exception:
        return (True, None, 0, 1.0)


def _client_identity_extra(request: Request | None) -> dict:
    """Build the client-identity ``extra`` dict for structured log events.

    Returns the resolved ``client_ip`` / ``client_ip_source`` / ``client_port``
    when a Request is in scope, or an empty dict when it is not (background
    cleanup paths degrade gracefully — identity omitted, event still logged)
    (LP-0MSKV3IEQ004ZV88).
    """
    if request is None:
        return {}
    try:
        from proxy.handlers import _resolve_client_ip, _resolve_client_port
        client_ip, client_ip_source = _resolve_client_ip(request)
        return {
            "client_ip": client_ip,
            "client_ip_source": client_ip_source,
            "client_port": _resolve_client_port(request),
        }
    except Exception:
        return {}


async def _release_local_dispatch(srv, session_id: str, request: Request | None = None, endpoint: str | None = None, *, reason: str = "explicit_release") -> bool:
    """Explicitly release the dispatch lease for *session_id*.

    Removes the dispatch record from ``local_dispatch_records`` under
    the existing lock. Returns ``True`` if a record was removed, or
    ``False`` if no matching record existed (idempotent no-op).

    Invariant (LP-0MWL5KLN1003E990): **every dispatch-record deletion pops
    the session's ``local_prefill_in_flight`` marker** via
    :func:`_pop_prefill_marker`, so a release can never leave an orphan marker
    that denies every later local dispatch.

    When *endpoint* is provided, only the per-endpoint record for that
    llama-server instance is released (LP-0MRPILSMW004T4H8); otherwise
    the legacy single-server record keyed by *session_id* is removed.

    This is the programmatic equivalent of what the
    ``POST /v1/leases/release`` endpoint provides, allowing callers
    (e.g. other internal components) to proactively release a lease
    without going through the HTTP layer.

    When *request* carries a dispatch token (LP-0MVYZEYZY003IQAH), the release
    is scoped to that dispatch: a late abandonment release for an older turn
    must not delete a newer dispatch's record on the same session key. A caller
    with no token (the explicit release endpoint, a session eviction) keeps the
    unconditional behaviour.
    """
    removed = False
    record_key = _dispatch_lease_key(endpoint, session_id)
    dispatch_token = _dispatch_token_from_request(request)
    try:
        async with srv.local_dispatch_records_lock:
            if record_key in srv.local_dispatch_records:
                if not _record_owned_by_token(
                    srv.local_dispatch_records[record_key], dispatch_token
                ):
                    try:
                        srv.logger.debug(
                            "lease_release_skipped session=%s "
                            "reason=newer_dispatch_active",
                            session_id if session_id else "unknown",
                        )
                    except Exception:
                        pass
                else:
                    released_record = srv.local_dispatch_records.pop(record_key, None)
                    removed = True
                    try:
                        srv.logger.info(
                            "lease_released session=%s reason=%s",
                            session_id if session_id else "unknown",
                            reason,

                            extra=_client_identity_extra(request),
                        )
                    except Exception:
                        pass
                    # LP-0MVYWLHNI000AQ7X AC1: release attribution for the clamp.
                    _note_local_dispatch_release(
                        srv,
                        session_id,
                        reason=reason,
                        record=released_record,
                        record_key=record_key,
                        endpoint=endpoint,
                    )
            elif endpoint and (endpoint, session_id) in srv.local_dispatch_records:
                # Belt-and-braces: tuple-key form for any caller that passes
                # the endpoint directly.
                if not _record_owned_by_token(
                    srv.local_dispatch_records[(endpoint, session_id)],
                    dispatch_token,
                ):
                    try:
                        srv.logger.debug(
                            "lease_release_skipped session=%s "
                            "reason=newer_dispatch_active",
                            session_id[:8] if session_id else "unknown",
                        )
                    except Exception:
                        pass
                else:
                    released_record = srv.local_dispatch_records.pop(
                        (endpoint, session_id), None
                    )
                    removed = True
                    try:
                        srv.logger.info(
                            "lease_released session=%s reason=%s",
                            session_id[:8] if session_id else "unknown",
                            reason,
                            extra=_client_identity_extra(request),
                        )
                    except Exception:
                        pass
                    # LP-0MVYWLHNI000AQ7X AC1: release attribution for the clamp.
                    _note_local_dispatch_release(
                        srv,
                        session_id,
                        reason=reason,
                        record=released_record,
                        record_key=(endpoint, session_id),
                        endpoint=endpoint,
                    )
    except Exception:
        raise
    # Free the slot registry entry
    # AC (LP-0MWL5KLN1003E990): every record deletion pops the marker — use the
    # shared helper so this path cannot drift from the invariant.
    _pop_prefill_marker(srv, session_id)
    if session_id:
        try:
            from proxy.session import _free_slot_assignment
            _free_slot_assignment(session_id, endpoint=endpoint)
        except Exception:
            pass
    # A slot-persistence / lease release frees the backend — wake the
    # cross-session contention queue (LP-0MSORQVK50012Q4D AC2).
    try:
        from proxy.contention_queue import wake

        await wake(1)
    except Exception:
        pass
    return removed


#: Machine-readable reasons reported by :func:`summarise_on_session_slot` and
#: logged by the local→remote boundary hook (parent LP-0MVRBQBDF0037OZ5 AC4).
BOUNDARY_REASON_COMPACT = "boundary_compact"
BOUNDARY_REASON_NO_SLOT = "boundary_no_slot"
BOUNDARY_REASON_SLOT_UNAVAILABLE = "boundary_slot_unavailable"
BOUNDARY_REASON_SUMMARIZER_FAILED = "boundary_summarizer_failed"
#: Decision outcomes (``decide_boundary_compaction``) — normal skips, logged
#: at INFO because they are the shipped-steady-state (knob off) behaviour.
BOUNDARY_REASON_DISABLED = "boundary_disabled"
BOUNDARY_REASON_NOT_REMOTE = "boundary_not_remote"
BOUNDARY_REASON_NO_LOCAL_PROVENANCE = "boundary_no_local_provenance"
#: Skip reasons that are worth a WARNING: a session that *should* have been
#: compacted was not.
BOUNDARY_REASON_BELOW_GUARD = "boundary_below_guard"
#: Idempotence guard — the boundary was already evaluated for this request.
BOUNDARY_REASON_ALREADY_EVALUATED = "already_evaluated"
#: The hook itself failed; the request proceeds remote untouched.
BOUNDARY_REASON_EVALUATION_FAILED = "boundary_evaluation_failed"

#: Reasons ``summarise_on_session_slot`` already emits a WARNING for — the
#: hook must not warn twice for the same skip (AC3: *one* WARNING with the
#: token per skip).
_BOUNDARY_HELPER_WARNING_REASONS = frozenset(
    {
        BOUNDARY_REASON_NO_SLOT,
        BOUNDARY_REASON_SLOT_UNAVAILABLE,
        BOUNDARY_REASON_SUMMARIZER_FAILED,
    }
)
#: Skip reasons the hook itself logs at WARNING.
_BOUNDARY_WARNING_REASONS = frozenset(
    {
        BOUNDARY_REASON_BELOW_GUARD,
        BOUNDARY_REASON_EVALUATION_FAILED,
    }
    | _BOUNDARY_HELPER_WARNING_REASONS
)


def _log_boundary_event(srv, level: str, message: str, **fields) -> None:
    """Emit a boundary-compaction line through ``srv.logger`` when present.

    Logging must never break dispatch, so a missing logger or a failing
    handler is swallowed (the request still proceeds remote untouched).
    """
    payload = " ".join(f"{key}={value}" for key, value in fields.items())
    try:
        logger = getattr(srv, "logger", None)
        if logger is None:
            return
        getattr(logger, level)(f"{message} {payload}".strip())
    except Exception:
        pass


async def summarise_on_session_slot(
    srv,
    session_id: str,
    messages: list[dict],
    *,
    config: dict | None = None,
    summarizer_builder=None,
    endpoint: str | None = None,
) -> dict:
    """Summarise *messages* on the local slot already assigned to *session_id*.

    Local→remote boundary helper (LP-0MVTDU91C003Q9YZ, parent AC2/AC3): the
    session is leaving the local model, so its own slot is disposable — the
    summary is produced there instead of on another session's warm slot or on
    a dedicated summariser backend.

    Ordering contract: the session's local dispatch lease is released the
    instant the summariser returns (success, failure **or** timeout) and
    therefore **before** the caller's remote stream starts — no local slot
    stays pinned to a session now served remotely.

    The slot is looked up with the **read-only**
    ``proxy.session._assigned_slot_for_session``; this helper never assigns a
    slot (a session without one is skipped, never given another session's).

    Args:
        srv: Proxy server object (provides ``local_dispatch_records`` and the
            optional ``logger``).
        session_id: Session whose slot is reused.
        messages: Messages to summarise (the turns being compacted away).
        config: Proxy config dict; defaults to ``srv.config``. Supplies the
            llama-server port and the summariser knobs — no new timeout knob
            is introduced (``compaction_summarizer_timeout`` bounds the call).
        summarizer_builder: Optional ``Callable[[int], Summarizer]`` called
            exactly once with the resolved slot id. Production defaults to
            ``build_slot_pinned_summarizer(config, slot_id, llama_port=…)``;
            tests inject fakes here.
        endpoint: Optional per-endpoint local llama-server URL, used for both
            the slot lookup and the lease release.

    Returns:
        ``{"slot_id", "summary", "reason", "released"}``. ``summary`` is the
        summary text on success and ``None`` otherwise; ``reason`` is one of
        ``boundary_compact``, ``boundary_no_slot``,
        ``boundary_slot_unavailable`` or ``boundary_summarizer_failed``.
    """
    cfg = config if isinstance(config, dict) else None
    if cfg is None:
        srv_config = getattr(srv, "config", None)
        cfg = srv_config if isinstance(srv_config, dict) else {}
    server_cfg = cfg.get("server") if isinstance(cfg.get("server"), dict) else {}
    try:
        llama_port = int(server_cfg.get("llama_server_port", 8080))
    except (TypeError, ValueError):
        llama_port = 8080
    if endpoint:
        try:
            _, endpoint_port = _parse_endpoint_url(endpoint)
            llama_port = endpoint_port
        except Exception:
            pass

    # Read-only slot lookup — never ``_slot_id_for_session`` (which assigns).
    slot_id = None
    try:
        from proxy.session import _assigned_slot_for_session

        if endpoint:
            slot_id = _assigned_slot_for_session(session_id, endpoint=endpoint)
        else:
            slot_id = _assigned_slot_for_session(session_id)
    except Exception:
        slot_id = None

    reason = BOUNDARY_REASON_NO_SLOT
    summary: str | None = None
    released = False
    try:
        if slot_id is None:
            # No slot of its own: never borrow another session's.
            _log_boundary_event(
                srv,
                "warning",
                "boundary_compaction_skipped",
                session=session_id,
                reason=BOUNDARY_REASON_NO_SLOT,
            )
        else:
            if summarizer_builder is not None:
                summarizer = summarizer_builder(slot_id)
            else:
                from proxy.compaction_summarizer import (
                    build_slot_pinned_summarizer,
                )

                summarizer = build_slot_pinned_summarizer(
                    cfg, slot_id, llama_port=llama_port
                )
            try:
                # Run in a worker thread: the pinned local call blocks until
                # the slot is free (bounded by ``compaction_summarizer_timeout``)
                # and this runs *before* the remote dispatch, so an inline
                # call would freeze the event loop — including the very
                # stream whose slot we may be waiting on
                # (LP-0MU1RXEY10075TUU, the same reason
                # ``evaluate_and_apply_compaction`` uses ``asyncio.to_thread``).
                text = await asyncio.to_thread(summarizer, messages)
            except httpx.TransportError:
                # Connection-level failure: the pinned slot could not be
                # reached at all.
                reason = BOUNDARY_REASON_SLOT_UNAVAILABLE
                _log_boundary_event(
                    srv,
                    "warning",
                    "boundary_compaction_skipped",
                    session=session_id,
                    slot=slot_id,
                    reason=reason,
                )
            except Exception as exc:
                reason = BOUNDARY_REASON_SUMMARIZER_FAILED
                _log_boundary_event(
                    srv,
                    "warning",
                    "boundary_compaction_skipped",
                    session=session_id,
                    slot=slot_id,
                    reason=reason,
                    error=type(exc).__name__,
                )
            else:
                text = text if isinstance(text, str) else None
                if text and text.strip():
                    summary = text
                    reason = BOUNDARY_REASON_COMPACT
                    _log_boundary_event(
                        srv,
                        "info",
                        "boundary_compaction_summarised",
                        session=session_id,
                        slot=slot_id,
                        reason=reason,
                    )
                else:
                    # Blank text and the fail-open ``EmptySummary`` sentinel
                    # both mean "no usable summary" — never injected.
                    reason = BOUNDARY_REASON_SUMMARIZER_FAILED
                    _log_boundary_event(
                        srv,
                        "warning",
                        "boundary_compaction_skipped",
                        session=session_id,
                        slot=slot_id,
                        reason=reason,
                    )
    finally:
        # Immediate release: this runs before the helper returns, so the
        # caller cannot start the remote stream while the slot is still held —
        # even when the summariser raised or timed out. It also runs on the
        # no-slot path so no stale lease survives.
        try:
            released = await _release_local_dispatch(
                srv, session_id, endpoint=endpoint
            )
        except Exception:
            released = False

    return {
        "slot_id": slot_id,
        "summary": summary,
        "reason": reason,
        "released": released,
    }


def _boundary_request_evaluated(request) -> bool:
    """True when the boundary was already evaluated for *request*.

    The per-request idempotence gate (matching the assembly path's
    ``result["compaction_evaluated"]``): a boundary compaction summarises
    once per request cycle, never once per provider attempt. Stored on the
    request object, which both remote dispatch cycles share across their
    provider/chain-hold retries.
    """
    return bool(getattr(request, "_boundary_compaction_evaluated", False))


def _mark_boundary_request_evaluated(request) -> None:
    """Record that the boundary decision for *request* has been taken."""
    try:
        request._boundary_compaction_evaluated = True
    except Exception:
        pass


async def evaluate_boundary_compaction(
    srv,
    config: dict | None,
    body_json: dict,
    session_id: str | None,
    provider_cfg: Mapping[str, Any] | None,
    *,
    request: Request | None = None,
    estimated_tokens: int | None = None,
    session_manager: Any | None = None,
    summarizer_builder: Any | None = None,
    estimate_tokens: Any | None = None,
    endpoint: str | None = None,
    mode: str = "fast",
) -> dict:
    """Compact a locally-served session's history before a remote dispatch.

    The single local→remote boundary hook (LP-0MVTDUBR00038ZRL) called by
    both remote dispatch points in ``proxy.provider`` and by ``proxy.ui``'s
    direct remote dispatches, immediately before the remote POST. It consumes
    the pieces the earlier children provide:

    1. :func:`proxy.compaction.decide_boundary_compaction` — the gates
       (knob, ``type: remote``, recorded local provenance, size guard).
    2. :func:`proxy.compaction.plan_boundary_compaction_span` — what to fold
       and what to keep verbatim.
    3. :func:`summarise_on_session_slot` — the slot-pinned summariser plus
       the immediate lease release.
    4. :func:`proxy.compaction.apply_boundary_compaction_summary` — the
       compacted message list, injected into the outgoing body.

    **Why not ``evaluate_and_apply_compaction``?** That helper is gated by
    ``compaction_trigger_ratio``, which ships at ``0`` (assembly-time
    compaction deliberately disabled, LP-0MU61IRVC003RRN6), so it can never
    fire for a boundary session. Reusing it would require re-enabling the
    operator's kill-switch. The boundary path therefore calls
    ``decide_boundary_compaction`` directly and owns its own trigger, while
    reusing the same planning primitives (retention set, recent window,
    summary marker), the same per-request idempotence discipline and the same
    session-history writes.

    Success rewrites ``body_json["messages"]`` in place, sets
    ``cache_prompt`` (the compacted prefix no longer matches the client's
    history — a full prompt must be sent) and refreshes the cached
    ``request._body`` so the remote dispatcher forwards the compacted list.
    The compacted history is also stored on the session
    (``update_messages`` + ``mark_compacted``), inheriting the
    post-compaction delta heal (LP-0MTXEED8E003EDM8). ``outcome`` is
    mirrored onto ``request._boundary_compaction_result`` so response header
    bridges can surface it.

    Fail-open, never lossy: every skip and failure — knob off, non-remote
    provider, no provenance, below the guard, no assigned slot, unreachable
    slot, blank / ``EmptySummary`` / raising summariser, or an exception in
    this helper — leaves the outgoing body byte-identical and lets the
    remote dispatch proceed. There is no remote summariser fallback
    (parent Appendix Q3).

    Idempotent per request cycle: the request-level
    ``_boundary_compaction_evaluated`` flag makes a second call a no-op, so
    a provider retry never re-summarises (exactly one summarisation per
    request).

    Costs are only paid when the gates pass: the knob and provider-type
    checks run before the provenance read and the token estimate, so the
    shipped default (knob off) adds no measurable work per request.

    Args:
        srv: Server object (``config`` fallback, ``logger``, and — unless
            ``session_manager`` is passed — ``session_manager``).
        config: Proxy config (flat or nested ``server``); defaults to
            ``srv.config``.
        body_json: Parsed outgoing request body (mutated on success).
        session_id: Session whose history is compacted.
        provider_cfg: Provider entry about to be dispatched (``type``).
        request: The incoming request; carries the idempotence flag and the
            cached body that the dispatcher reads.
        estimated_tokens: Pre-computed estimate of the outgoing history;
            computed here when omitted.
        session_manager: Session store; defaults to ``srv.session_manager``.
        summarizer_builder: Optional ``Callable[[int], Summarizer]`` forwarded
            to :func:`summarise_on_session_slot` (tests inject fakes).
        estimate_tokens: Optional estimator over a full message list;
            defaults to the routing estimator (production) — tests inject a
            deterministic one.
        endpoint: Optional per-endpoint local llama-server URL.
        mode: Compaction budget (default ``fast``).

    Returns:
        The outcome dict: ``evaluated``, ``applied``, ``reason``, ``slot_id``,
        ``estimated_before``, ``estimated_after``, ``turns_summarized``,
        ``recent_turns_kept``, ``summary_text``, ``messages`` and
        ``duration_ms``. Never raises.
    """
    started = time.monotonic()
    outcome: dict[str, Any] = {
        "evaluated": False,
        "applied": False,
        "reason": None,
        "slot_id": None,
        "estimated_before": 0,
        "estimated_after": 0,
        "turns_summarized": 0,
        "recent_turns_kept": 0,
        "summary_text": None,
        "messages": None,
        "duration_ms": 0.0,
    }

    def _emit(level: str, **fields: Any) -> None:
        """Emit the ONE structured boundary line for this evaluation (AC4)."""
        outcome["duration_ms"] = round((time.monotonic() - started) * 1000.0, 1)
        _log_boundary_event(
            srv,
            level,
            "boundary_compaction",
            session=session_id or "unknown",
            provider=_provider_name(provider_cfg),
            slot=outcome["slot_id"],
            est_before=outcome["estimated_before"],
            est_after=outcome["estimated_after"],
            turns_summarized=outcome["turns_summarized"],
            recent_turns_kept=outcome["recent_turns_kept"],
            duration_ms=outcome["duration_ms"],
            outcome=outcome["reason"],
            **fields,
        )

    def _finish(reason: str, *, record: bool = True) -> dict:
        outcome["reason"] = reason
        if record:
            outcome["evaluated"] = True
            level = (
                "warning"
                if reason in _BOUNDARY_WARNING_REASONS
                and reason not in _BOUNDARY_HELPER_WARNING_REASONS
                else "info"
            )
            _emit(level)
            if request is not None:
                try:
                    request._boundary_compaction_result = {
                        k: v for k, v in outcome.items() if k != "messages"
                    }
                except Exception:
                    pass
        return outcome

    try:
        cfg = config if isinstance(config, dict) else None
        if cfg is None:
            srv_config = getattr(srv, "config", None)
            cfg = srv_config if isinstance(srv_config, dict) else {}
        server_cfg = cfg.get("server") if isinstance(cfg.get("server"), dict) else {}

        # --- Cheap gates first: no provenance read, no estimate, no
        # summariser unless boundary compaction could possibly apply.
        from proxy.provider import compaction_config

        if not bool(compaction_config(cfg)["remote_boundary_compaction"]):
            return _finish(BOUNDARY_REASON_DISABLED, record=False)
        provider_type = str(
            (provider_cfg or {}).get("type") if isinstance(provider_cfg, Mapping) else ""
        ).strip().lower()
        if provider_type != "remote":
            return _finish(BOUNDARY_REASON_NOT_REMOTE, record=False)
        if not session_id:
            return _finish("boundary_no_session", record=False)
        if _boundary_request_evaluated(request):
            return _finish(BOUNDARY_REASON_ALREADY_EVALUATED, record=False)

        # From here on the decision is taken: never re-evaluate this cycle.
        _mark_boundary_request_evaluated(request)

        messages = (
            body_json.get("messages") if isinstance(body_json, dict) else None
        )
        if not isinstance(messages, list) or not messages:
            # Non-chat routes (``v1/embeddings``, completions without a message
            # list) carry no history to compact: skip silently rather than log
            # a below-guard WARNING for traffic the feature never applies to.
            return _finish("boundary_no_history", record=False)

        manager = (
            session_manager
            if session_manager is not None
            else getattr(srv, "session_manager", None)
        )
        has_provenance = False
        if manager is not None:
            try:
                has_provenance = bool(
                    await manager.has_local_provenance(session_id)
                )
            except Exception:
                has_provenance = False

        from proxy.compaction import decide_boundary_compaction

        estimate = (
            estimate_tokens
            if callable(estimate_tokens)
            else _boundary_estimator(body_json, server_cfg)
        )
        if estimated_tokens is None:
            try:
                estimated_tokens = int(estimate(list(messages or [])) or 0)
            except Exception:
                estimated_tokens = 0
        outcome["estimated_before"] = int(estimated_tokens or 0)

        decision = decide_boundary_compaction(
            provider_type=provider_type,
            has_local_provenance=has_provenance,
            estimated_tokens=outcome["estimated_before"],
            config=cfg,
        )
        if not decision["should_compact"]:
            return _finish(decision["reason"] or "boundary_not_compacted")

        from proxy.compaction import plan_boundary_compaction_span

        span = plan_boundary_compaction_span(
            list(messages or []), mode=mode, estimate_tokens=estimate
        )
        outcome["estimated_before"] = int(span.get("estimated_before", 0) or 0)
        if span.get("action") != "plan":
            return _finish(span.get("reason") or "boundary_not_compacted")

        summarised = await summarise_on_session_slot(
            srv,
            session_id,
            span["middle_messages"],
            config=cfg,
            summarizer_builder=summarizer_builder,
            endpoint=endpoint,
        )
        outcome["slot_id"] = summarised.get("slot_id")
        if not summarised.get("summary"):
            # The helper already warned with the machine-readable token
            # (boundary_no_slot / boundary_slot_unavailable /
            # boundary_summarizer_failed); this line is the AC4 record.
            return _finish(
                summarised.get("reason") or BOUNDARY_REASON_SUMMARIZER_FAILED,
                record=True,
            )

        from proxy.compaction import apply_boundary_compaction_summary

        plan = apply_boundary_compaction_summary(
            span, summarised["summary"], estimate_tokens=estimate
        )
        if plan["action"] != "compact":
            return _finish(plan.get("reason") or BOUNDARY_REASON_SUMMARIZER_FAILED)

        # --- Apply: the compacted list is what the remote dispatcher sends.
        body_json["messages"] = list(plan["messages"])
        body_json["cache_prompt"] = True
        body_json["session_id"] = session_id
        if request is not None:
            try:
                request._body = json.dumps(body_json).encode("utf-8")
            except Exception:
                # The body refresh is best-effort: a synthetic request
                # without a writable body still gets the parsed rewrite, and
                # the dispatch itself reads through ``request.body()``.
                pass

        outcome.update(
            applied=True,
            estimated_after=int(plan.get("estimated_after", 0) or 0),
            turns_summarized=int(plan.get("turns_summarized", 0) or 0),
            recent_turns_kept=int(plan.get("recent_turns_kept", 0) or 0),
            summary_text=plan.get("summary_text"),
            messages=list(plan["messages"]),
        )

        # Persist the compacted history so the next request's routing estimate
        # and the delta heal see the same history the remote provider saw.
        if manager is not None:
            try:
                await manager.update_messages(session_id, list(plan["messages"]))
                await manager.mark_compacted(
                    session_id,
                    len(messages or []),
                    len(plan["messages"]),
                )
            except Exception:
                pass  # non-fatal: dispatch still sends the compacted body

        return _finish(BOUNDARY_REASON_COMPACT)
    except Exception as exc:  # never raise into the dispatch loop
        outcome["applied"] = False
        outcome["reason"] = BOUNDARY_REASON_EVALUATION_FAILED
        try:
            _emit("warning", error=type(exc).__name__)
        except Exception:
            pass
        return outcome


def _provider_name(provider_cfg: Mapping[str, Any] | None) -> str:
    """Best-effort provider label for boundary log lines."""
    if not isinstance(provider_cfg, Mapping):
        return "unknown"
    return str(
        provider_cfg.get("name")
        or provider_cfg.get("provider")
        or provider_cfg.get("model")
        or "unknown"
    )


def _boundary_estimator(body_json: dict, server_cfg: dict):
    """Return a token estimator over a full message list (routing parity).

    Resolved once per evaluation so the decision, the span selection and the
    post-compaction estimate all price the history with the same tokenizer
    (the same parity contract ``evaluate_and_apply_compaction`` keeps with
    routing, LP-0MU5A84YU003YOTY). Falls back to tiktoken via
    ``_estimate_prompt_tokens_for_routing``.
    """
    from proxy.provider import (
        _estimate_prompt_tokens_for_routing,
        _get_tokenizer_for_model,
    )

    model_cfg: dict = {}
    try:
        model_name = body_json.get("model") if isinstance(body_json, dict) else None
        if model_name:
            from proxy.lifecycle import get_model_config

            model_cfg = get_model_config(model_name) or {}
    except Exception:
        model_cfg = {}
    tokenizer, _multiplier = _get_tokenizer_for_model(model_cfg, server_cfg)

    def estimate(msgs) -> int:
        return int(
            _estimate_prompt_tokens_for_routing(
                {"messages": msgs}, tokenizer=tokenizer
            )
            or 0
        )

    return estimate


async def _release_unserved_dispatch(
    srv,
    session_key: str | None,
    endpoint: str | None = None,
    request: Request | None = None,
    *,
    release_reason: str,
    eviction_reason: str,
    extra_eviction_fields: Mapping[str, Any] | None = None,
    abandoned_slot_id: int | None = None,
    upstream_stream_cm: Any | None = None,
) -> tuple[bool, dict | None]:
    """Release an ACCEPTED-but-unserved dispatch lease and in-flight marker.

    Shared core of every "cancel the local dispatch before its first byte"
    path — the prefill deadline (LP-0MVKUKFSO008GI6O) and the measured
    cache-deficit early abort (LP-0MVR7IN0O000DPXN) — so the lease, marker,
    eviction snapshot, counters and contention-queue wake stay identical
    instead of drifting apart in two copies.

    Deletes the dispatch record (any key form — legacy string or per-endpoint
    tuple) and pops the marker for *session_key* (and only that session),
    emitting ``lease_released session=... reason=<release_reason>``. Emits the
    post-acceptance eviction snapshot with *eviction_reason* (and any extra
    measured evidence) before the slot assignment is freed, so a returning
    session restores its resident prefix warm.

    AC1 (LP-0MVRMI5HK00558TB): an abandoned dispatch must stop consuming the
    GPU and stop being reported as live work.

    - **Cancel the upstream stream** (*upstream_stream_cm*, or the released
      record's own pinned ``stream_cm``) exactly as the watchdog and
      client-disconnect releases do (LP-0MVIQ0FJC000YLX0). This build aborts
      at llama-server's next socket write — ``return_progress`` guarantees one
      during prefill — so the abort is prompt (evidence: 42 of 82
      ``Connection handling canceled`` events on 2026-10-28 cancelled a task
      that never reached ``prompt processing done``).
    - **Record the abandoned slot identity** (*abandoned_slot_id*, then the
      released record's pinned ``slot_id``, then the session's slot
      assignment — all captured before the assignment is freed) so a slot the
      backend has not released yet is annotated "busy, not ours" in the status
      payload and its ``capacity_hint`` is never ``saturated`` (never
      ``idle`` either). An identity that cannot be resolved records the
      endpoint-wide entry; a recorded-vs-observed mismatch logs
      ``abandoned_slot_mismatch`` **and** records the endpoint-wide entry
      (LP-0MVUVHAQP001IRKK).

    Returns ``(removed, released_record)``. Fail-soft: these are exceptional
    paths and must never raise. Wakes the cross-session contention queue when
    state was released.

    Ordering (LP-0MVSAMN14001DMTY AC3): the dispatch record and this session's
    ``local_prefill_in_flight`` marker are removed **first**, then the upstream
    stream is closed and *awaited* (bounded by
    ``server.disconnect_cleanup_timeout``) before returning. Both halves matter
    for a retry that lands immediately afterwards (the incident's 147-150 ms):
    ``_extend_lease_during_prefill`` needs an active record **and** the
    session's own marker, so nothing can re-extend a cancelled dispatch, and a
    marker can never outlive the dispatch it marks.
    """""
    if not session_key:
        return (False, None)
    removed = False
    released_record = None
    record_key = _dispatch_lease_key(endpoint, session_key)
    # LP-0MVYZEYZY003IQAH: scope the release to the dispatch that owns it. A
    # late abandonment of turn N must not delete turn N+1's record when the
    # same session has already re-acquired the shared key. ``None`` (an
    # untracked caller) keeps the unconditional behaviour.
    dispatch_token = _dispatch_token_from_request(request)
    try:
        async with srv.local_dispatch_records_lock:
            if record_key in srv.local_dispatch_records:
                if _record_owned_by_token(
                    srv.local_dispatch_records[record_key], dispatch_token
                ):
                    released_record = srv.local_dispatch_records.pop(record_key)
                    removed = True
                else:
                    try:
                        srv.logger.debug(
                            "lease_release_skipped session=%s "
                            "reason=newer_dispatch_active",
                            session_key if session_key else "unknown",
                        )
                    except Exception:
                        pass
            elif endpoint and (endpoint, session_key) in srv.local_dispatch_records:
                # Belt-and-braces: tuple-key form for callers that pass the
                # endpoint directly (mirrors ``_release_local_dispatch``).
                if _record_owned_by_token(
                    srv.local_dispatch_records[(endpoint, session_key)],
                    dispatch_token,
                ):
                    released_record = srv.local_dispatch_records.pop(
                        (endpoint, session_key)
                    )
                    removed = True
                else:
                    try:
                        srv.logger.debug(
                            "lease_release_skipped session=%s "
                            "reason=newer_dispatch_active",
                            session_key if session_key else "unknown",
                        )
                    except Exception:
                        pass
            if removed:
                try:
                    srv.logger.info(
                        "lease_released session=%s reason=%s "
                        "endpoint=%s",
                        session_key if session_key else "unknown",
                        release_reason,
                        endpoint or "default",
                        extra=_client_identity_extra(request),
                    )
                except Exception:
                    pass
                # LP-0MVYWLHNI000AQ7X AC1: remember what was released (and
                # why) so the self-healing clamp can name it when its
                # increment never came back.
                _note_local_dispatch_release(
                    srv,
                    session_key,
                    reason=release_reason,
                    record=released_record,
                    record_key=record_key,
                    endpoint=endpoint,
                )
    except Exception:
        pass
    # Pop the per-session prefill marker (own session only). A cancelled
    # prefill is no longer in flight and must not count toward the prefill
    # cap / gate occupancy (LP-0MVKUKFSO008GI6O AC1 + AC3).
    marker_popped = False
    try:
        _p = getattr(srv, "local_prefill_in_flight", None)
        if _p is not None and session_key in _p:
            _plock = getattr(srv, "local_prefill_in_flight_lock", None)
            if _plock is not None:
                async with _plock:
                    _p.pop(session_key, None)
            else:
                _p.pop(session_key, None)
            marker_popped = True
    except Exception:
        pass
    if removed or marker_popped:
        # LP-0MVN1IQTF0037WTG AC6: a cancelled dispatch evicts the session's
        # lease. Record it through the shared eviction event and plan the KV
        # snapshot *before* the slot assignment is freed below, so the
        # session that retries restores its resident prefix warm.
        _record_local_eviction(
            srv,
            session_key,
            endpoint=endpoint,
            reason="lease_evicted",
        )
        # LP-0MVN4LCED00661MX AC1: an ACCEPTED dispatch cancelled before its
        # first byte is the defect signal the whole budget/pricing model
        # exists to prevent — reported at ERROR.
        _emit_eviction_after_acceptance(
            srv,
            session_key,
            eviction_reason,
            released_record,
            endpoint=endpoint,
            extra_fields=extra_eviction_fields,
        )
        try:
            from proxy.contention_queue import wake

            await wake(1)
        except Exception:
            pass
    # ── AC1 (LP-0MVRMI5HK00558TB): end the ghost, then make it attributable ──
    # 1. Cancel the upstream stream so llama-server stops computing work nobody
    #    is waiting for. The watchdog and client-disconnect paths already do
    #    this (LP-0MVIQ0FJC000YLX0); the deadline and measured-cache-deficit
    #    paths reach it through this shared core. The record's pinned
    #    ``stream_cm`` (set after the SSE headers arrive, LP-0MUGQHPJ50046LV8)
    #    is the fallback handle when the caller did not pass one.
    stream_cm = upstream_stream_cm
    if stream_cm is None and isinstance(released_record, dict):
        stream_cm = released_record.get("stream_cm")
    if stream_cm is not None:
        try:
            await asyncio.wait_for(
                _close_stream_cm(stream_cm),
                timeout=_abandoned_stream_close_timeout(srv),
            )
        except BaseException:
            pass
    # 2. Record the abandoned slot identity (bounded TTL) so the status payload
    #    can annotate a slot the backend has not released yet as "busy, not
    #    ours". The reason recorded is the eviction/release reason the caller
    #    already publishes, keeping logs and payload attributable to one word.
    #    An unresolvable identity records the endpoint-wide entry instead of
    #    dropping the abandonment, and a recorded-vs-observed mismatch is
    #    logged rather than matched silently (LP-0MVUVHAQP001IRKK).
    if removed or marker_popped:
        try:
            _record_abandoned_identity(
                srv,
                _resolve_abandoned_slot_identity(
                    session_key,
                    endpoint=endpoint,
                    explicit=abandoned_slot_id,
                    record=released_record,
                ),
                session_id=session_key,
                endpoint=endpoint,
                reason=release_reason,
                record=released_record,
            )
        except Exception:
            pass
        # Free the slot registry entry **last** (LP-0MXHNBSR0001E88G AC1): this
        # path ends the dispatch, so the binding must not outlive it. It runs
        # after the eviction snapshot, the abandoned-identity resolution and
        # the record deletion — every one of which needs the assignment to
        # still exist (the slot identity is read from it) — and before the
        # caller returns. Without it the prefill-deadline and measured-cache
        # early-abort paths deleted the record while leaving the session
        # registered as the slot's holder, a leak that denied the pool to
        # every other session until the idle-holder reap.
        try:
            from proxy.session import _free_slot_assignment

            _free_slot_assignment(session_key, endpoint=endpoint)
        except Exception:
            pass
    return (removed, released_record)


def _abandoned_stream_close_timeout(srv=None) -> float:
    """Bound on closing an abandoned upstream stream (never wedge a request).

    Best effort by construction: a stream that will not close must not delay
    the release path, so the ghost is annotated instead of awaited forever.

    The bound is the request's own ``disconnect_cleanup_timeout`` (default
    5 s, the value the deadline / measured-abort twins use for the same
    cleanup steps) so the release path honours one configured budget instead of
    a hard-coded copy of it (LP-0MVSAMN14001DMTY AC3). A missing, malformed or
    non-positive value keeps the 5 s default — a config typo must not make the
    close unbounded.
    """
    default = 5.0
    if srv is None:
        try:
            srv = _srv()
        except Exception:
            return default
    try:
        raw = _server_config_of(srv).get("disconnect_cleanup_timeout", default)
        timeout = float(raw)
    except Exception:
        return default
    return timeout if timeout > 0 else default


async def _release_prefill_deadline_dispatch(
    srv,
    session_key: str | None,
    endpoint: str | None = None,
    request: Request | None = None,
    *,
    abandoned_slot_id: int | None = None,
    upstream_stream_cm: Any | None = None,
) -> bool:
    """Release the dispatch lease + in-flight marker of a deadline-cancelled dispatch.

    LP-0MVKUKFSO008GI6O AC1: when ``prefill_deadline_exceeded`` cancels a
    local dispatch that never produced a first byte, the session's lease must
    be released on the spot — the pre-fix cleanup only marked the record
    inactive with a *future* ``expires_at`` (``lease_renewed``) and left the
    ``local_prefill_in_flight`` marker in place, so a wedged session re-
    acquired the lease for hours (2026-10-23 incident: ~4 h hold, 2,056
    other-session denials, ``available_slots=0``).

    Delegates to :func:`_release_unserved_dispatch` (shared with the measured
    cache-deficit early abort), emitting ``lease_released session=...
    reason=prefill_deadline`` and the ``local_eviction_after_acceptance
    reason=prefill_deadline`` snapshot. Returns True when a record was
    removed.

    AC1 (LP-0MVRMI5HK00558TB): the deadline used to only ``client.aclose()``
    the downstream connection, which llama-server does not act on until it
    next writes — so the prefill ran to completion as a ghost. The caller
    passes the captured upstream stream (*upstream_stream_cm*) and the slot id
    it dispatched to (*abandoned_slot_id*), so the shared core cancels the
    real task and records the abandoned slot for the status annotation.

    LP-0MX91FB4U003EV5J AC1: a dispatch the backend has **not started** is not
    cut at the deadline while its queue-wait budget is unexpired — it is
    *held* (returns ``False``, record untouched) because a wait behind another
    session's prefill is not a failure. Once that budget is spent the release
    proceeds under the distinct ``prefill_queue_wait_exceeded`` reason rather
    than ``prefill_deadline``, so the abort is attributable to the queue.
    """
    release_reason = "prefill_deadline"
    eviction_reason = "prefill_deadline"
    try:
        record = _lookup_dispatch_record(srv, session_key, endpoint)
        if isinstance(record, dict):
            gate = _queue_wait_gate(srv, record)
            if gate == "hold":
                try:
                    srv.logger.info(
                        "prefill_deadline_hold session=%s "
                        "reason=backend_not_started queue_wait_budget_s=%.0f",
                        session_key if session_key else "unknown",
                        _get_queue_wait_budget_seconds(srv),
                    )
                except Exception:
                    pass
                return False
            if gate == "expired":
                # Not started and its budget is spent: the queue is the cause.
                release_reason = QUEUE_WAIT_EXCEEDED_REASON
                eviction_reason = QUEUE_WAIT_EXCEEDED_REASON
    except Exception:
        pass
    removed, _record = await _release_unserved_dispatch(
        srv,
        session_key,
        endpoint=endpoint,
        request=request,
        release_reason=release_reason,
        eviction_reason=eviction_reason,
        abandoned_slot_id=abandoned_slot_id,
        upstream_stream_cm=upstream_stream_cm,
    )
    return removed


def _lookup_dispatch_record(srv, session_key: str | None, endpoint: str | None) -> dict | None:
    """Return the dispatch record for *session_key* (any key form), or ``None``.

    Best-effort, lock-free read used by the pre-start gate to decide before a
    release: the release itself re-checks under the records lock, so a racing
    mutation only changes which path wins, never correctness. Never raises.
    """
    if not session_key:
        return None
    try:
        records = getattr(srv, "local_dispatch_records", None)
        if not isinstance(records, dict):
            return None
        record = records.get(_dispatch_lease_key(endpoint, session_key))
        if isinstance(record, dict):
            return record
        if endpoint:
            record = records.get((endpoint, session_key))
            if isinstance(record, dict):
                return record
        record = records.get(session_key)
        return record if isinstance(record, dict) else None
    except Exception:
        return None


async def _release_measured_cache_abort_dispatch(
    srv,
    session_key: str | None,
    endpoint: str | None = None,
    request: Request | None = None,
    *,
    measured: Any | None = None,
    priced_new_tokens: float | None = None,
    abandoned_slot_id: int | None = None,
    upstream_stream_cm: Any | None = None,
) -> bool:
    """Release the lease of a dispatch aborted on a measured cache deficit.

    The early-abort twin of :func:`_release_prefill_deadline_dispatch`
    (LP-0MVR7IN0O000DPXN AC1/AC6/AC7): identical lease + marker + counter
    release, but logged as ``reason=measured_cache_deficit`` so the early
    detour is attributable and never counted as a 120 s deadline eviction. The
    eviction snapshot additionally carries the *measured* evidence
    (``measured_cache`` / ``total`` / ``priced_new_tokens``) the decision used.

    ``abandoned_slot_id`` / ``upstream_stream_cm`` are forwarded exactly like
    the deadline twin (LP-0MVUVHAQP001IRKK): the caller passes the dispatch
    record's pinned slot identity and the live upstream stream, so the upstream
    cancel and the abandonment annotation both fire on the **earliest** abort
    path — the one that used to pass neither and therefore relied on a
    post-free session lookup.

    Returns True when a record was removed.
    """
    from proxy.measured_cache_abort import MEASURED_CACHE_DEFICIT_REASON

    extra_fields: dict[str, Any] = {}
    try:
        total = getattr(measured, "total", None)
        cache = getattr(measured, "cache", None)
        if total is not None:
            extra_fields["total"] = total
        if cache is not None:
            extra_fields["measured_cache"] = cache
        if priced_new_tokens is not None:
            extra_fields["priced_new_tokens"] = priced_new_tokens
    except Exception:
        extra_fields = {}

    removed, _record = await _release_unserved_dispatch(
        srv,
        session_key,
        endpoint=endpoint,
        request=request,
        release_reason=MEASURED_CACHE_DEFICIT_REASON,
        eviction_reason=MEASURED_CACHE_DEFICIT_REASON,
        extra_eviction_fields=extra_fields or None,
        abandoned_slot_id=abandoned_slot_id,
        upstream_stream_cm=upstream_stream_cm,
    )
    return removed


def _record_abandoned_prefill_cold_sample(
    srv,
    model_name: str | None,
    latest: list[Any] | None,
    config: Any | None,
    *,
    session_id: str | None = None,
) -> bool:
    """Record one cold sample from a prefill abandoned at the deadline/ceiling.

    LP-0MWGAEBWJ00334W2 (option 1 of the work item). A dispatch the prefill
    deadline (or the max-prefill ceiling) cancels never emits a first byte, so
    the first-byte cold-sample call site in ``router.proxy_to_local`` can never
    see it — which is why the cold window never calibrates for the buckets that
    carry large cold prompts. *latest* is the :func:`_prefetch_measured_cache_abort`
    ``latest_sink``: the last ``prompt_progress`` observation of this dispatch,
    filled on every event so a peek cancelled at the deadline still carries it.

    The sample is priced by :func:`proxy.prefill_eta.record_abandoned_prefill_sample`
    (prompt bucket from ``total``, positions actually prefilled, the dispatch's
    own measured elapsed) and nothing else changes: no admission decision, no
    release ordering, no client-visible behaviour.

    Fail-open by contract: any problem (no observation, rollback key off,
    unusable fields, an internal error) simply records nothing and returns
    ``False``. Returns ``True`` when the sample entered the cold window, and
    logs one ``cold_sample_abandoned`` line so an operator can watch the new
    source fill (the evidence AC1 asks for is that count reaching
    ``local_admission_guard_min_samples``).
    """
    try:
        from proxy.prefill_eta import (
            eviction_cold_sample_enabled,
            record_abandoned_prefill_sample,
        )

        if not latest:
            return False
        measured = latest[-1]
        if measured is None:
            return False
        if not eviction_cold_sample_enabled(config):
            return False
        recorded = record_abandoned_prefill_sample(
            model_name,
            getattr(measured, "total", None),
            getattr(measured, "cache", None),
            getattr(measured, "processed", None),
            getattr(measured, "time_ms", None),
        )
        if not recorded:
            return False
        try:
            srv.logger.info(
                "cold_sample_abandoned session=%s model=%s total=%s cache=%s "
                "processed=%s time_ms=%s → recorded into the cold calibration "
                "window from the abandoned prefill",
                session_id or "unknown",
                model_name or "unknown",
                getattr(measured, "total", None),
                getattr(measured, "cache", None),
                getattr(measured, "processed", None),
                getattr(measured, "time_ms", None),
            )
        except Exception:
            pass
        return True
    except Exception:  # fail-open: a metric path must not break a dispatch
        return False


@dataclass
class MeasuredAbortPrefetch:
    """Outcome of :func:`_prefetch_measured_cache_abort` (LP-0MVR7IN0O000DPXN).

    The router replays ``chunks`` (the raw upstream reads already consumed,
    in order) through its normal stream loop before reading anything new, so
    the peek never loses bytes and never changes the client-visible stream.

    A non-abort ``decision`` is the benefit-gate verdict that *declined* the
    abort (LP-0MVWDZ22I005A26B): the router reports it on the
    ``measured_cache_abort`` line (``detail``/``measured_eta_s``/``budget_s``)
    so a tolerated deficit is explainable. ``None`` when no decision was taken
    (no measurement, or the peek ended before one).

    ``latest_measured`` is the **last** ``prompt_progress`` observation the peek
    saw, which is what the abandonment cold sample prices
    (LP-0MWGAEBWJ00334W2): ``measured`` stays the *deciding* (first) event
    because its ``cache`` is the final reused prefix, while ``latest_measured``
    carries the progress reached at abandonment. It is also delivered through
    the caller's ``latest_sink`` so a peek cancelled at the deadline — the case
    this exists for — still leaves the latest observation with the caller.
    """

    chunks: list[bytes]
    abort: bool = False
    decision: Any | None = None
    measured: Any | None = None
    latest_measured: Any | None = None
    complete: bool = False
    error: BaseException | None = None


async def _prefetch_measured_cache_abort(
    aiter: Any,
    reframer: Any,
    *,
    settings: Any | None = None,
    priced_new_tokens: float | None = None,
    timeout: float = 5.0,
    max_chunks: int = 1024,
    chunks_sink: list[bytes] | None = None,
    latest_sink: list[Any] | None = None,
) -> MeasuredAbortPrefetch:
    """Peek the local SSE stream for the first ``prompt_progress`` measurement.

    Option D (LP-0MVR7IN0O000DPXN AC1) needs the abort decision BEFORE the
    response is committed to the client — once headers/bytes have been sent a
    mid-stream failure can no longer detour the request to a remote provider.
    This helper reads ahead of the stream reframer: it consumes raw chunks
    (returned for byte-identical replay) until one of:

    - a complete reframed event carries ``prompt_progress`` → run the F3
      decision ONCE. Abort ⇒ ``abort=True`` with the decision and the
      :class:`proxy.measured_prefill.MeasuredPrefill` measurement. No abort ⇒
      keep peeking: the first event's ``cache`` is the final reused prefix, so
      later progress events add no decision information (F1/F3), but staying
      in the peek keeps ``local_prefill_deadline_seconds`` bounding the whole
      pre-first-byte wait (with ``return_progress`` the SSE headers arrive at
      prefill START, so no later code path enforces it);
    - a complete reframed non-progress event arrives → stop peeking and replay
      (that event is the first client-visible byte; the peek must not delay
      it — this also reproduces the pre-change "headers at first token"
      timing);
    - the stream ends (``complete=True``), a read raises (``error``), the
      deadline elapses (``asyncio.TimeoutError`` — the caller runs today's
      deadline detour), or the *max_chunks* bound is hit (continue).

    Fail-open by contract (AC5): an unexpected exception while observing an
    event degrades to *continue* with the consumed chunks replayed, never a
    raised error. ``settings``/``priced_new_tokens`` come from the router's
    fail-open-resolved configuration; ``None`` prices simply continue.

    *chunks_sink* lets the caller see every raw read even when this coroutine
    is cancelled (the router bounds the peek with the same pre-first-byte
    monitor it uses for the header wait, LP-0MVR7IXAI002QXXD). The caller then
    replays those bytes through a fresh ``SSEEventReframer``, so a cancelled
    peek never loses or re-orders a byte.

    *latest_sink* (LP-0MWGAEBWJ00334W2) is the same cancellation-safe channel
    for the **latest** measurement: it is refreshed on every ``prompt_progress``
    event (single element, so a caller never has to reason about growth), which
    is what the abandonment cold sample prices when the prefill deadline
    cancels the peek. A peek that is cancelled therefore still leaves the
    progress reached at abandonment with the caller; nothing else about the
    decision changes (only the FIRST event decides).

    *aiter* is the dispatch's ``aiter_bytes()`` iterator and *reframer* its
    :class:`proxy.utils.SSEEventReframer`, both owned by the caller: the peek
    must consume the SAME cursor and event buffer the normal stream loop
    continues with, otherwise a split event would be lost (or the body
    re-read). Neither is re-created here.
    """
    from proxy.measured_cache_abort import (
        AbortSettings,
        decide_measured_cache_abort,
    )
    from proxy.measured_prefill import MeasuredPrefill
    from proxy.prompt_progress import PromptProgressCapture

    effective = AbortSettings() if settings is None else settings
    if not isinstance(effective, AbortSettings) or not effective.enabled:
        return MeasuredAbortPrefetch(chunks=[], abort=False)

    chunks: list[bytes] = [] if chunks_sink is None else chunks_sink
    capture = PromptProgressCapture()
    decided_measured = None
    decided_decision = None
    latest_measured = None

    def _observe_latest(measured) -> None:
        """Refresh the latest-measurement channel (cancellation-safe)."""
        nonlocal latest_measured
        latest_measured = measured
        if latest_sink is None:
            return
        try:
            latest_sink.clear()
            latest_sink.append(measured)
        except Exception:  # pragma: no cover - defensive
            pass

    deadline_at = time.monotonic() + timeout if timeout > 0 else None

    while len(chunks) < max_chunks:
        remaining = None
        if deadline_at is not None:
            remaining = deadline_at - time.monotonic()
            if remaining <= 0:
                raise TimeoutError()
        read_task = asyncio.ensure_future(aiter.__anext__())
        try:
            done, _pending = await asyncio.wait({read_task}, timeout=remaining)
        except BaseException:
            read_task.cancel()
            try:
                await read_task
            except BaseException:
                pass
            raise
        if not done:
            read_task.cancel()
            try:
                await read_task
            except BaseException:
                pass
            raise TimeoutError()
        try:
            chunk = read_task.result()
        except StopAsyncIteration:
            return MeasuredAbortPrefetch(
                chunks=chunks,
                complete=True,
                decision=decided_decision,
                latest_measured=latest_measured,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # read error — fail open, replay + raise later
            return MeasuredAbortPrefetch(
                chunks=chunks,
                error=exc,
                decision=decided_decision,
                latest_measured=latest_measured,
            )
        chunks.append(chunk)

        try:
            for event in reframer.feed(chunk):
                progress = capture.observe(event)
                if progress is None:
                    # First complete client-visible event: stop peeking so the
                    # replay releases it immediately (AC2 latency).
                    return MeasuredAbortPrefetch(
                        chunks=chunks,
                        measured=decided_measured,
                        decision=decided_decision,
                        latest_measured=latest_measured,
                    )
                # Every progress event refreshes the latest measurement: what
                # the prefill reached is the abandonment cold sample's evidence
                # (LP-0MWGAEBWJ00334W2), and only this peek ever observes it
                # before the deadline cancels the dispatch.
                measured = MeasuredPrefill.from_progress(
                    progress, priced_new_tokens=priced_new_tokens
                )
                _observe_latest(measured)
                if decided_measured is not None:
                    # Only the FIRST progress event decides (its ``cache`` is
                    # the final reused prefix); later ones add no decision
                    # information, so keep peeking for the deadline bound.
                    continue
                decided_measured = measured
                decision = decide_measured_cache_abort(
                    progress, priced_new_tokens, effective
                )
                decided_decision = decision
                if decision.abort:
                    return MeasuredAbortPrefetch(
                        chunks=chunks,
                        abort=True,
                        decision=decision,
                        measured=measured,
                        latest_measured=latest_measured,
                    )
                # No abort: keep peeking so ``local_prefill_deadline_seconds``
                # keeps bounding the whole pre-first-byte wait. The declined
                # decision travels with the outcome so the caller can report
                # the benefit-gate evidence (LP-0MVWDZ22I005A26B).
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            raise
        except Exception:  # AC5: an observation error degrades
            return MeasuredAbortPrefetch(
                chunks=chunks,
                measured=decided_measured,
                decision=decided_decision,
                latest_measured=latest_measured,
            )
        # No complete event yet (partial/empty read): keep reading.
    return MeasuredAbortPrefetch(
        chunks=chunks,
        measured=decided_measured,
        decision=decided_decision,
        latest_measured=latest_measured,
    )


class ClientDisconnectedDuringPrefillError(Exception):
    """The client that dispatched a local request is gone before first byte.

    Raised by ``_await_first_byte_with_prefill_monitor`` when it observes a
    confirmed ``request.is_disconnected()`` inside the prefill/first-byte
    wait (LP-0MVLFVY6K003VYEL). The dispatch record, the
    ``local_prefill_in_flight`` marker and the session's slot assignment have
    already been released when this is raised, and the pending upstream
    first-byte wait is cancelled by the monitor, so the caller only has to
    finish its own accounting (counters, client close) and stop serving a
    client that is not there any more.
    """

    def __init__(self, session_id: str | None = None) -> None:
        self.session_id = session_id
        super().__init__(
            f"client disconnected during prefill (session={session_id or 'unknown'})"
        )


_detached_release_tasks: set[asyncio.Task] = set()
"""Strong references to fire-and-forget release tasks.

``_release_client_disconnect_dispatch`` must not await anything (a second
cancellation would skip an awaiting release — LP-0MVLFVY6K003VYEL AC3), so
its upstream-stream close and contention-queue wake are scheduled as
detached tasks. Holding a reference keeps the event loop from garbage
collecting them mid-flight; each task discards itself on completion.
"""


def _reap_detached_release(task: asyncio.Task) -> None:
    """Drop a completed detached release task, retrieving its exception."""
    _detached_release_tasks.discard(task)
    try:
        task.exception()
    except BaseException:
        pass


def _spawn_detached_release(coro) -> None:
    """Schedule *coro* as a detached task (never awaited by the caller).

    Used by the client-disconnect release so it can complete synchronously
    (no ``await`` = no cancellation point). Fail-soft: without a running
    loop the coroutine is closed instead of leaking an "never awaited"
    warning.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is None:
        try:
            coro.close()
        except Exception:
            pass
        return
    try:
        task = loop.create_task(coro)
    except Exception:
        try:
            coro.close()
        except Exception:
            pass
        return
    _detached_release_tasks.add(task)
    task.add_done_callback(_reap_detached_release)


async def _close_stream_cm(stream_cm) -> None:
    """Close a captured upstream stream context manager (best effort)."""
    try:
        await stream_cm.__aexit__(None, None, None)
    except BaseException:
        pass


def _release_client_disconnect_dispatch(
    srv,
    session_key: str | None,
    *,
    endpoint: str | None = None,
    request: Request | None = None,
) -> bool:
    """Release a local dispatch whose client died before the first byte.

    LP-0MVLFVY6K003VYEL: a client that disappears mid-prefill (agent killed,
    CLI CTRL-C, network drop) produces no chunks, so none of the
    post-first-byte disconnect checks can see it. The dispatch record then
    survived as an inactive lease with a fresh ``expires_at`` plus its
    ``local_prefill_in_flight`` marker, and other sessions were refused with
    ``local_dispatch_denied ... reason=local_lease_active`` until the cleanup
    loop's ``idle_timeout`` sweep fired ~5.5-6 minutes later (observation
    2026-10-23 20:58-21:04). This helper releases the dispatch on the spot:

    - deletes the dispatch record (legacy string **and** per-endpoint tuple
      key forms), so the slot is no longer occupied;
    - pops this session's ``local_prefill_in_flight`` marker (own session
      only) so the prefill cap / admission guard stop counting it;
    - frees the session's slot assignment so the slot registry can be
      reused;
    - cancels the captured upstream stream (``stream_cm``) so llama-server
      is not left prefilling for a client that cannot consume the tokens —
      the same behaviour as the prefill-deadline and watchdog releases;
    - wakes the cross-session contention queue so a queued session is
      admitted immediately;
    - logs ``lease_released session=... reason=client_disconnect`` — distinct
      from ``disconnect`` (stream-end path), ``prefill_deadline``,
      ``idle_timeout`` and ``no_progress_watchdog``, so the recovery path is
      attributable.

    **Synchronous by design** (AC3): the release contains no ``await``, so a
    second ``CancelledError`` delivered to the reaper-cancelled request task
    can never interrupt it half-way (the pre-fix ``finally`` cleanup awaited
    the records lock and ``stream_cm.__aexit__`` and could be skipped
    entirely). The two awaiting steps — closing the upstream stream and
    waking the contention queue — are scheduled as detached tasks. Dict
    mutations without an ``await`` cannot interleave with the lock-holding
    readers on a single-threaded event loop, so skipping
    ``local_dispatch_records_lock`` here is safe and is what makes the
    release cancellation-proof.

    Idempotent: a missing record/marker is a no-op and logs nothing, so the
    disconnect release racing the deadline release, the watchdog or the
    orphan sweep logs at most once. Returns True when a record or marker was
    released.

    The per-request counters (``active_queries``, ``local_active_queries``,
    the per-model counter) are deliberately **not** touched here: the caller
    pairs this release with ``_cleanup_after_request(..., decrement_local=
    True)``, which is the single owner of those decrements. Decrementing in
    both places would release another session's capacity
    (``local_active_queries`` is a pool-wide counter).

    LP-0MW0TLPOR002TAFO: a dispatch record is keyed ``(endpoint, session)`` and
    is **shared** by overlapping dispatches of one session — one credit per
    in-flight dispatch. When another dispatch still holds a credit, this
    release must not pop the shared record: doing so destroyed the sibling's
    credit/lease/attribution and left ``local_active_queries`` above the record
    set, which the self-healing clamp then "repaired" with a WARNING. In that
    case the paired ``_cleanup_after_request`` releases this request's
    token-scoped credit and leaves the sibling intact; the synchronous pop is
    correct only when this request's credit is the last one (or the caller
    cannot name it).
    """
    if not session_key:
        return False

    removed = False
    stream_cm = None
    released_record = None
    records = getattr(srv, "local_dispatch_records", None)
    if records is not None:
        try:
            keys = [_dispatch_lease_key(endpoint, session_key)]
            if endpoint:
                # Belt-and-braces tuple-key form (mirrors
                # ``_release_prefill_deadline_dispatch``).
                keys.append((endpoint, session_key))
            dispatch_token = (
                getattr(request, "_local_dispatch_token", None)
                if request is not None
                else None
            )
            shared_with_sibling = False
            for key in keys:
                record = records.get(key)
                if not isinstance(record, dict):
                    continue
                credits = _dispatch_credit_tokens(record)
                if (
                    credits
                    and dispatch_token is not None
                    and dispatch_token in credits
                    and len(credits) > 1
                ):
                    shared_with_sibling = True
                    break
            if not shared_with_sibling:
                for key in keys:
                    record = records.pop(key, None)
                    if isinstance(record, dict):
                        released_record = record
                        stream_cm = record.get("stream_cm")
                        removed = True
                        break
        except Exception:
            removed = False

    if removed:
        try:
            srv.logger.info(
                "lease_released session=%s reason=client_disconnect endpoint=%s",
                session_key,
                endpoint or "default",
                extra=_client_identity_extra(request),
            )
        except Exception:
            pass
        # LP-0MVYWLHNI000AQ7X AC1: release attribution for the clamp. This
        # path is synchronous by design (AC3 of LP-0MVLFVY6K003VYEL), and the
        # helper is deliberately lock-free and non-awaiting.
        _note_local_dispatch_release(
            srv,
            session_key,
            reason="client_disconnect",
            record=released_record,
            endpoint=endpoint,
        )

    # AC (LP-0MWL5KLN1003E990): every record deletion pops the marker — the
    # shared helper reports whether a marker was actually present.
    marker_popped = _pop_prefill_marker(srv, session_key)

    # AC1 (LP-0MVRMI5HK00558TB): resolve the slot identity **before** the
    # assignment is freed below (the released record's pinned ``slot_id`` first,
    # then the live assignment), so the abandonment is attributable to a slot —
    # or, when neither resolves, to an endpoint-wide entry
    # (LP-0MVUVHAQP001IRKK).
    identity = _resolve_abandoned_slot_identity(
        session_key, endpoint=endpoint, record=released_record
    )

    if removed or marker_popped:
        # LP-0MVN1IQTF0037WTG AC6: an observed client disconnect releases the
        # reservation immediately (one cleanup cycle, no waiting). Record the
        # eviction through the shared event and plan the KV snapshot *before*
        # the slot assignment is freed below, so a client that reconnects
        # restores its resident prefix warm.
        _record_local_eviction(
            srv,
            session_key,
            endpoint=endpoint,
            reason="lease_evicted",
        )
        # LP-0MVN4LCED00661MX AC1 (``lease_evicted``): an accepted dispatch
        # whose lease was reclaimed before the first byte.
        _emit_eviction_after_acceptance(
            srv,
            session_key,
            "lease_evicted",
            released_record,
            endpoint=endpoint,
        )
        try:
            from proxy.session import _free_slot_assignment

            _free_slot_assignment(session_key, endpoint=endpoint)
        except Exception:
            pass

    if stream_cm is not None:
        _spawn_detached_release(_close_stream_cm(stream_cm))

    # AC1 (LP-0MVRMI5HK00558TB): a client that vanished mid-prefill abandoned
    # this dispatch. The slot identity is captured before the assignment was
    # freed above; recording it lets the status payload annotate a slot the
    # backend has not released yet as "busy, not ours". An unresolvable
    # identity records the endpoint-wide entry instead of dropping it
    # (LP-0MVUVHAQP001IRKK).
    if removed or marker_popped:
        _record_abandoned_identity(
            srv,
            identity,
            session_id=session_key,
            endpoint=endpoint,
            reason="client_disconnect",
            record=released_record,
        )

    if removed or marker_popped:
        try:
            from proxy.contention_queue import wake

            _spawn_detached_release(wake(1))
        except Exception:
            pass

    return removed or marker_popped


async def _release_completed_dispatch(
    srv,
    session_key: str | None,
    *,
    served_endpoint: str | None = None,
    request: Request | None = None,
) -> bool:
    """Release a local dispatch lease that outlived its completed request.

    Invariant (LP-0MWL5KLN1003E990): **every dispatch-record deletion pops the
    session's ``local_prefill_in_flight`` marker** via
    :func:`_pop_prefill_marker`, so a completed request cannot leave an orphan
    marker behind.

    Parent LP-0MVWEZCB0006WPBQ **AC8** — *no post-completion evictions*
    (LP-0MVWFKI8O001X694).

    The defect (measured 2026-10-31): a request acquired a local dispatch
    lease, the local attempt ended without a first byte, the provider chain
    re-routed the request to a remote provider and the request then completed
    normally — but the local record stayed ``active=True``. Nothing marked it
    terminal, so the ``no_progress_watchdog`` sweep reclaimed it
    ``local_dispatch_no_progress_timeout_seconds`` (180 s) later, emitting
    ``local_eviction reason=tenancy_lease_expired`` / ``local_eviction_after_
    acceptance reason=no_progress_watchdog`` for a request that **succeeded**.
    That eviction feeds the local entry-cooldown machinery (the sibling
    measured-deficit path, parent AC1), so a completed request could poison
    the whole ``local-qwen`` route.

    Called from the router's single end-of-request owner
    (``router._cleanup_after_request``, the same place that decrements the
    per-request counters), this releases every dispatch record still
    ``active`` for *session_key* — i.e. any lease whose own endpoint did not
    receive its end-of-request transition, the shape produced when the
    request finished on a different endpoint than the one that leased the
    dispatch.

    Deliberately **not** an eviction path (AC8b): no ``local_eviction``
    event, no ``local_eviction_after_acceptance`` counter, no
    ``_record_local_eviction`` KV-snapshot plan, no local entry cooldown and
    no abandonment annotation. A completed dispatch is normal churn; the
    abandoned-slot annotation for a *genuinely* abandoned (draining) slot is
    owned by LP-0MVUTYHG7001S6BM / LP-0MVWFKF4M009AEJ9 and is released from
    observed-free snapshots there, so this path must not register one.
    The upstream stream is likewise left alone: this is a lease-lifecycle
    fix, not a prefill-cancel fix (LP-0MVVEQW5Y00962T2 tracks that).

    Releases, in order: the record (marked ``terminal`` with a
    ``completed_at`` stamp before deletion, so a record that somehow survives
    is recognisable by the sweep's guard), **the record's counter credit**, the
    session's ``local_prefill_in_flight`` marker, and the session's slot
    assignment; then wakes the cross-session contention queue. Emits one
    distinct ``lease_released session=... reason=request_completed
    endpoint=...`` line per released record — never ``no_progress_watchdog``
    and never ``tenancy_lease_expired``.

    Parent LP-0MVWF78QK0060TZH **AC1/AC2** (row 19 of the AC2 audit): every
    released lease carried its own increment, so releasing the record without
    it left one unit counted for the proxy's lifetime whenever a request leased
    two local endpoints. The credit is now claimed *with* the pop by
    :func:`_claim_local_dispatch_credit` — one critical section, so a racing
    eviction or sweep can only ever release it once.

    Idempotent: with no active record left the call is a no-op returning
    ``False`` and logging nothing, so it can never race the endpoint-matched
    ``_decrement_local_active_queries`` (which has already marked that
    record inactive on the same completion path).

    Concurrency model: a dispatch record is keyed ``(endpoint, session)``, so
    the proxy holds at most **one** lease per session (a same-session
    re-dispatch reuses the record, and sessions are serialised by
    ``server.session_single_flight_mode`` — ``queue`` by default). At the end
    of a session's request, an active record for that session therefore has no
    live request behind it, which is exactly the invariant this release
    restores; the sibling endpoint-scoped decrement already transitions that
    same shared record on the same assumption.
    """
    if not session_key:
        return False
    records = getattr(srv, "local_dispatch_records", None)
    if not isinstance(records, dict):
        return False
    served_key = _dispatch_lease_key(served_endpoint, session_key)
    released: list[dict] = []
    try:
        lock = getattr(srv, "local_dispatch_records_lock", None)
        if lock is None:
            return False
        # Collect the candidates first (read-only), then claim each credit
        # together with its release. Claiming takes the counter lock *before*
        # the records lock — the documented order — so it cannot be nested in
        # this read pass without inverting that order.
        candidates: list = []
        served_record = None
        async with lock:
            for key in list(records.keys()):
                if key == served_key:
                    # The endpoint the request completed on already owns this
                    # record's end-of-request transition; only leftovers are
                    # ghosts. Its *slot* is still this release's to hand back
                    # (LP-0MXHNBSR0001E88G AC1): the endpoint-scoped decrement
                    # transitions the record but frees no assignment, so
                    # completion used to leave a finished session bound to its
                    # slot until the idle-holder TTL reaped it.
                    served_record = records.get(key)
                    continue
                if _dispatch_key_session_id(key) != session_key:
                    continue
                record = records.get(key)
                if not isinstance(record, dict) or not record.get("active"):
                    continue
                candidates.append(key)
        for key in candidates:
            # LP-0MVWF78QK0060TZH AC1/AC2 (row 19): releasing the *other*
            # endpoint's lease without its credit left one increment counted
            # for the rest of the proxy's life. The claim pairs the decrement
            # with the pop in one critical section, so a racing eviction or
            # sweep can only ever release it once.
            record = await _claim_local_dispatch_credit(
                srv, key, pop_record=True
            )
            if not record:
                continue
            if record.get("active"):
                # Another dispatch of this session is still in flight on that
                # endpoint and now owns the record: its credit was released,
                # the lease was not, so the slot must not be freed here.
                continue
            record["terminal"] = True
            record["completed_at"] = time.monotonic()
            released.append(record)
    except Exception:
        return False

    # Hand back the served endpoint's slot binding (LP-0MXHNBSR0001E88G AC1).
    # A live credit still held on the shared record means a sibling dispatch of
    # this session is in flight on the same endpoint: its slot is still in use,
    # so it must not be freed. Reached for every normal (buffered or streamed)
    # completion — the one terminal path that used to leak the served slot.
    served_has_live_lease = isinstance(served_record, dict) and (
        bool(served_record.get("active"))
        or bool(_dispatch_credit_tokens(served_record))
    )
    served_should_free_slot = not served_has_live_lease
    served_slot_endpoint = (
        _endpoint_from_record(served_record)
        if isinstance(served_record, dict)
        else served_endpoint
    )

    if served_should_free_slot:
        try:
            from proxy.session import _free_slot_assignment

            _free_slot_assignment(session_key, endpoint=served_slot_endpoint)
        except Exception:
            pass

    if not released:
        return False

    # A completed request has no prefill in flight: a leftover marker counts
    # against the pool's prefill cap until the sweep pops it. AC
    # (LP-0MWL5KLN1003E990): every record deletion pops the marker.
    _pop_prefill_marker(srv, session_key)

    for record in released:
        endpoint = _endpoint_from_record(record)
        try:
            srv.logger.info(
                "lease_released session=%s reason=request_completed "
                "endpoint=%s",
                session_key,
                endpoint or "default",
                extra=_client_identity_extra(request),
            )
        except Exception:
            pass
        # LP-0MVYWLHNI000AQ7X AC1: release attribution for the clamp.
        _note_local_dispatch_release(
            srv,
            session_key,
            reason="request_completed",
            record=record,
            endpoint=endpoint,
        )
        try:
            from proxy.session import _free_slot_assignment

            _free_slot_assignment(session_key, endpoint=endpoint)
        except Exception:
            pass

    try:
        from proxy.contention_queue import wake

        await wake(len(released))
    except Exception:
        pass
    return True


async def _query_slot_processing(srv, session_id: str, model_name: str | None, endpoint: str | None = None) -> bool:
    """Check whether the session's llama-server slot is still processing.

    Queries llama-server ``/slots`` (via ``_query_slots_progress``) for the
    slot assigned to *session_id* and returns its ``is_processing`` flag —
    the only per-slot liveness signal llama.cpp b8782 exposes. Used by
    orphan cleanup to avoid freeing the dispatch lease / slot registry
    entry for a stream that is still generating on the backend
    (LP-0MSUO6XRP001MCB2).

    When *endpoint* is provided (a full ``http://host:port`` URL), the
    query targets that llama-server instance so per-endpoint dispatch
    records are verified against the correct server (LP-0MRPILSMW004T4H8).

    Returns False (probe inconclusive) when the session has no slot
    assignment, no *model_name* is known, or the query fails/times out.
    The caller must apply fail-closed semantics (LP-0MVIQ0FJC000YLX0):
    if the record has recent ``last_progress_ts``, treat it as alive
    rather than orphaning on an inconclusive probe.
    """
    if not session_id or not model_name:
        return False
    try:
        from proxy.session import _assigned_slot_for_session

        if endpoint:
            slot_id = _assigned_slot_for_session(session_id, endpoint=endpoint)
        else:
            # Legacy single-server path — call with session_id only so tests
            # that mock the helper with a 1-arg lambda keep working.
            slot_id = _assigned_slot_for_session(session_id)
        if slot_id is None:
            return False  # no slot assignment — cannot verify

        server_cfg = srv.config.get("server", {})
        llama_port = server_cfg.get("llama_server_port", 8080)
        if endpoint:
            _, llama_port = _parse_endpoint_url(endpoint)

        from proxy.observability import _query_slots_progress

        timeout = float(os.environ.get("STATUS_QUERY_TIMEOUT", "1.0"))
        # LP-0MVP7525P008RXMF AC2: lease-liveness probes must not traverse the
        # router — resolve to the discovered child port (the pool of this probe
        # is exactly the giant prefill that makes the router 500).
        # LP-0MVWBXEAI008YZ7B: a definitively unloaded model has no live slot
        # to observe — the (None, None) skip sentinel yields no probe (same
        # outcome as today's probe-failure path: not verified processing).
        _slots_endpoint, _slots_port = _resolve_local_slots_target(
            srv, model=model_name, endpoint=endpoint, router_port=llama_port
        )
        if _slots_port is None:
            return False
        states = await asyncio.wait_for(
            _query_slots_progress(
                _slots_port, timeout=timeout, model=model_name,
                endpoint=_slots_endpoint,
            ),
            timeout=timeout + 0.5,
        )
        state = states.get(slot_id)
        if isinstance(state, dict):
            return bool(state.get("processing", False))
        return False
    except Exception:
        return False


def _projected_prefill_completion_s(record: dict, now: float) -> float | None:
    """Project seconds from dispatch start to prefill completion, or ``None``.

    LP-0MWNRBUUX0015S4A (option ii): the projected-completion bound must only
    cut a dispatch that the *measured* rate says cannot finish by the prefill
    deadline. This helper turns the record's measured progress into that
    projection::

        rate                 = last_progress / elapsed
        projected_completion = elapsed + (estimated_tokens - last_progress) / rate

    which simplifies to ``elapsed * estimated_tokens / last_progress``. Returns
    ``None`` when the projection is unobservable -- no measured token progress
    (``last_progress <= 0``; liveness-only extensions are not progress), no
    admission ``estimated_tokens``, or no ``started_at`` baseline -- so the
    caller keeps the conservative elapsed bound. Measured progress at or past
    the prompt means the prefill is effectively complete, so the projection is
    the elapsed time itself.
    """
    try:
        progress = float(record.get("last_progress"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(progress) or progress <= 0.0:
        return None
    try:
        estimated = float(record.get("estimated_tokens"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(estimated) or estimated <= 0.0:
        return None
    try:
        started_at = float(record.get("started_at"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(started_at):
        return None
    elapsed = max(0.0, now - started_at)
    if elapsed <= 0.0:
        return None
    if progress >= estimated:
        return elapsed
    return elapsed * estimated / progress


#: The distinct reason a not-started dispatch is released for once its queue
#: wait budget is spent (LP-0MX91FB4U003EV5J AC1/AC4). Mirrors
#: :data:`proxy.admission_events.EVICTION_PREFILL_QUEUE_WAIT_EXCEEDED`; kept as a
#: literal here so this hot module takes no import of the eviction sink.
QUEUE_WAIT_EXCEEDED_REASON = "prefill_queue_wait_exceeded"


def _elapsed_since_dispatch_start(record: dict, now: float | None = None) -> float | None:
    """Return seconds since the dispatch record was created, or ``None``.

    ``started_at`` is stamped when the *proxy* admits the dispatch, so this is
    the total time the request has existed — queue time plus any prefill. The
    backend-start gate measures queue wait from here because the record has no
    separate backend-start stamp: a record that never started has spent its
    whole life queued.
    """
    try:
        started_at = float(record.get("started_at"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(started_at):
        return None
    current = time.monotonic() if now is None else float(now)
    return max(0.0, current - started_at)


def _dispatch_backend_started(srv, record: dict, now: float | None = None) -> bool:
    """Whether llama-server has demonstrably begun *record*'s own task.

    Occupancy-derived and read only from the already-cached ``/slots`` snapshot
    (:func:`proxy.observability.slot_task_id_from_cache`) plus the record's own
    liveness clock — never a new upstream ``/slots`` call (llama-server holds
    ``/slots`` for the whole prompt batch, LP-0MUXTW4MD003TVIC).

    Positive evidence, any one of:

    * a first byte has been served;
    * measured numeric prefill progress (``last_progress > 0``);
    * the record's own ``last_progress_ts`` was refreshed inside the no-progress
      window (the prefill extension refreshes it only for *this* dispatch's
      observed numeric progress, and delivered client bytes refresh it in the
      stream loop; liveness no longer refreshes it — LP-0MXQ2WW6F002HIPI);
    * the record's target slot is processing and its pinned ``llama_task_id``
      matches the cached ``id_task``.

    Everything else — no pinned slot, no cached snapshot, an idle target slot,
    a slot running a *different* task, or a task whose ownership cannot be
    proven — is **not started** (fail closed). That is the parent's Q1(a)
    decision (LP-0MX91ERJL0002ER9 § 6.4): a not-started dispatch must never be
    charged prefill attrition it never spent, and an indeterminate record is
    treated as not started rather than inferred to have started.
    """
    if record.get("first_byte_seen"):
        return True
    try:
        if float(record.get("last_progress") or 0.0) > 0.0:
            return True
    except (TypeError, ValueError):
        pass
    current = time.monotonic() if now is None else float(now)
    no_progress_timeout = _get_no_progress_timeout_seconds(srv)
    try:
        last_progress_ts = record.get("last_progress_ts")
        if (
            no_progress_timeout > 0
            and last_progress_ts is not None
            and current - float(last_progress_ts) <= no_progress_timeout
        ):
            return True
    except (TypeError, ValueError):
        pass
    slot_id = record.get("slot_id")
    if not _abandoned_slot_is_real_id(slot_id):
        return False
    try:
        from proxy import observability as _observability

        task_id, _reason = _observability.slot_task_id_from_cache(int(slot_id))
    except Exception:
        task_id = None
    if task_id is None:
        # Idle / not-sampled / unpublished target slot: nothing is running it.
        return False
    pinned = record.get("llama_task_id")
    if pinned is not None:
        try:
            return int(pinned) == int(task_id)
        except (TypeError, ValueError):
            return False
    # No pinned id (stamped at admission while the slot was idle): the record's
    # fresh liveness clock above is the only remaining positive signal, so a
    # task we cannot attribute to this dispatch is treated as not started.
    return False


def _queue_wait_gate(srv, record: dict, now: float | None = None) -> str | None:
    """Decide the backend-start gate for *record*.

    Returns:

    * ``"hold"`` — the dispatch has not started and its queue-wait budget is
      unexpired: the prefill attrition cuts must be suppressed;
    * ``"expired"`` — the dispatch has not started and its budget is spent:
      release it with :data:`QUEUE_WAIT_EXCEEDED_REASON`;
    * ``None`` — the gate does not apply (the dispatch started, has no usable
      ``started_at``, or the kill switch disables it).
    """
    budget = _get_queue_wait_budget_seconds(srv)
    if budget <= 0:
        return None  # kill switch: pre-change decision exactly (AC4)
    if _dispatch_backend_started(srv, record, now=now):
        return None
    elapsed = _elapsed_since_dispatch_start(record, now=now)
    if elapsed is None:
        return None
    return "expired" if elapsed > budget else "hold"


def _served_dispatch_release_reason(
    srv, record: dict, *, now: float | None = None
) -> str | None:
    """Return the release reason for a *served* dispatch, or ``None``.

    A dispatch whose ``first_byte_seen`` flag is set is on the decode clock:
    ``router.py`` refreshes ``last_progress_ts`` on every forwarded data chunk
    (the incident's record had ``stalled_for_s=0.0`` precisely because of
    that), so silence since that stamp is the only evidence that serving has
    stopped. The bound reuses
    ``local_dispatch_no_progress_timeout_seconds`` (180 s) rather than
    inventing a second knob: one window, one meaning -- "no forward progress
    for this long", applied to whichever clock the dispatch is on. ``0``
    disables it, matching every other kill switch in this family.

    Returns ``decode_stalled`` on silence past the window and ``None``
    otherwise. Never raises: the watchdog must not break a routing decision on
    a malformed record.
    """
    try:
        bound = _get_no_progress_timeout_seconds(srv)
    except Exception:
        return None
    if bound <= 0:
        return None
    reference = record.get("last_progress_ts") or record.get("started_at")
    if reference is None:
        return None
    current = time.monotonic() if now is None else float(now)
    try:
        silence = current - float(reference)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(silence):
        return None
    return DECODE_STALLED_REASON if silence > bound else None


def _watchdog_release_reason(srv, record: dict) -> str | None:
    """Return the distinct reason a watchdog release applies, or ``None``.

    This is the single source of truth for *why* the watchdog would release a
    record; :func:`_watchdog_no_progress` is a thin boolean wrapper so the
    decision and the recorded reason can never drift (LP-0MW8VOKB9002W2C1
    AC2/AC3). Reasons, in earliest-abort priority order:

    - ``prefill_eta_exceeded`` — elapsed since ``started_at`` exceeds the
      admission ``eta_prefill_s`` bound by ``local_prefill_eta_factor``.
      LP-0MWNRBUUX0015S4A: when measured progress makes the completion
      timeurable, this now cuts only on a *projected miss* of the prefill
      deadline (``local_prefill_deadline_seconds``) -- an optimistic best-case
      ETA is not, on its own, evidence of failure. Progress-blind records
      (and a disabled deadline) keep the conservative elapsed bound.
    - ``prefill_stalled`` — no observed progress for
      ``local_dispatch_no_progress_timeout_seconds`` (measured progress now
      refreshes ``last_progress_ts``, so a genuinely progressing prefill never
      trips this).
    - ``prefill_max_exceeded`` — total active time exceeds
      ``local_dispatch_max_prefill_seconds`` (the hard backstop).
    - ``prefill_queue_wait_exceeded`` — the backend never started the task and
      the explicit ``local_dispatch_queue_wait_budget_seconds`` was spent
      (LP-0MX91FB4U003EV5J). While a record is *not started* and that budget is
      unexpired the prefill attrition cuts below are suppressed entirely; only
      a finished queue wait releases it.

    LP-0MXKAD9MS0001MOM: a record whose ``first_byte_seen`` flag is set has
    left the prefill clock entirely, so none of the prefill cuts above can
    describe it. It is bounded by :func:`_served_dispatch_release_reason`
    instead (decode clock, distinct ``decode_stalled`` reason).

    Returns ``None`` for a record without a ``last_progress_ts`` baseline
    (legacy records) — the pre-existing expiry/orphan path owns those.
    """
    no_progress_timeout = _get_no_progress_timeout_seconds(srv)
    max_prefill = _get_max_prefill_seconds(srv)
    eta_factor = _get_prefill_eta_factor(srv)
    now = time.monotonic()

    last_progress_ts = record.get("last_progress_ts")
    if last_progress_ts is None:
        return None

    started_at = record.get("started_at")

    # LP-0MXKAD9MS0001MOM AC1: a dispatch that has served a client-visible
    # byte is decoding, not prefilling. Every cut below prices a *prefill*
    # (``eta_prefill_s x factor``, the prefill stall window, the prefill
    # lifetime ceiling), and this branch's exemptions cannot rescue a served
    # record: ``_projected_prefill_completion_s`` needs numeric
    # ``last_progress`` (a ``/slots`` prefill count that is never set during
    # decode), so the conservative elapsed bound -- measured 2026-12-12
    # cutting 6 of 6 abortable dispatches *after* their first byte -- would
    # fire. The decode clock below is the only bound a served record answers
    # to.
    if record.get("first_byte_seen"):
        return _served_dispatch_release_reason(srv, record, now=now)

    # Backend-start gate (LP-0MX91FB4U003EV5J): queue time is not prefill time.
    # While the backend has not started this task, the prefill attrition cuts
    # (ETA, stall, projected-deadline) are suppressed: a dispatch merely
    # waiting behind another session's prefill must not lose the local attempt.
    # The hard lifetime ceiling stays armed below; expiry of the queue-wait
    # budget is the only way a not-started dispatch is released here.
    _queue_gate = _queue_wait_gate(srv, record, now=now)
    if _queue_gate == "hold":
        if (
            max_prefill > 0
            and started_at is not None
            and now - float(started_at) > max_prefill
        ):
            return "prefill_max_exceeded"
        return None
    if _queue_gate == "expired":
        return QUEUE_WAIT_EXCEEDED_REASON

    # Runaway ETA bound: the earliest evidence of failure when progress is
    # measured but far slower than priced. Only applies when an ETA exists.
    if eta_factor > 0:
        try:
            eta = float(record.get("eta_prefill_s"))
        except (TypeError, ValueError):
            eta = 0.0
        if math.isfinite(eta) and eta > 0 and started_at is not None:
            if now - float(started_at) > eta * eta_factor:
                # LP-0MWNRBUUX0015S4A: the elapsed>factor*ETA test alone cut
                # dispatches that were measurably progressing (the admission
                # ETA is a best-case throughput estimate). When progress makes
                # the completion timeurable, only a projected miss of the
                # prefill deadline is evidence of failure. Progress-blind
                # records (no measured tokens) and a disabled deadline keep
                # the conservative elapsed bound. Skipping the ETA cut here
                # still lets the stall and max-prefill bounds below fire.
                _eta_cut = True
                projected = _projected_prefill_completion_s(record, now)
                if projected is not None:
                    deadline = _get_prefill_deadline_seconds(srv)
                    if deadline > 0.0 and projected <= deadline:
                        _eta_cut = False
                if _eta_cut:
                    return "prefill_eta_exceeded"

    # No-progress timeout: no observed progress for longer than the timeout.
    if no_progress_timeout > 0 and now - last_progress_ts > no_progress_timeout:
        return "prefill_stalled"

    # Max-prefill ceiling: total active time exceeds the ceiling.
    if max_prefill > 0:
        if started_at is not None and now - float(started_at) > max_prefill:
            return "prefill_max_exceeded"

    return None


def _streaming_reconcile_reason(
    srv, record: dict, *, now: float | None = None
) -> str | None:
    """Return why the sweep should reconcile *record* now, or ``None``.

    LP-0MXQ2SNLK007S65X. An ``active`` record whose
    ``streaming_dispatch_tokens`` marker is present and **empty** holds no live
    streaming dispatch: every dispatch that took a credit has already emitted
    its terminal chunk, so the record is a finished-but-unreleased lease.
    Once that state has persisted for more than one sweep interval
    (``streaming_idle_since``, capped at 30 s) the sweep releases it as
    :data:`ACTIVE_NO_STREAMING_TOKEN_REASON` instead of waiting for the ~180 s
    no-progress/decode watchdog.

    Never reconciles a live generating record (non-empty streaming set, AC3),
    a legacy/unmarked record (``None`` marker — no evidence either way), or a
    record whose idle stamp is missing or still inside the interval.
    """
    if not isinstance(record, dict) or not record.get("active"):
        return None
    streaming = record.get("streaming_dispatch_tokens")
    if not isinstance(streaming, list) or streaming:
        return None
    idle_since = record.get("streaming_idle_since")
    if idle_since is None:
        return None
    current = time.monotonic() if now is None else float(now)
    try:
        idle_for = current - float(idle_since)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(idle_for):
        return None
    threshold = _get_streaming_reconcile_seconds(srv)
    if threshold > 0 and idle_for > threshold:
        return ACTIVE_NO_STREAMING_TOKEN_REASON
    return None


def _get_slots_divergence_evidence_max_age_seconds(srv) -> float:
    """Return the /slots divergence evidence bound in seconds (default 10).

    LP-0MXQ2WXYP0005OA1: one configured bound governs the free-slot
    reconciliation — how old a ``/slots`` detail snapshot may be and still
    count as **fresh** positive evidence, and how long a record must already
    have shown no progress before that evidence may release it (the
    admit-to-first-byte guard). Configurable through
    ``server.local_slots_divergence_evidence_max_age_seconds``; a
    non-positive, non-finite or unparseable value falls back to the default.
    """
    try:
        server_cfg = srv.config.get("server", {})
        raw = server_cfg.get(
            "local_slots_divergence_evidence_max_age_seconds", 10
        )
        value = float(raw) if raw is not None else 10.0
    except Exception:
        return 10.0
    if not math.isfinite(value) or value <= 0:
        return 10.0
    return max(0.5, value)


def _slots_free_divergence_evidence(
    srv, record: dict, *, now: float | None = None
) -> dict | None:
    """Fresh /slots evidence that *record*'s assigned slot is physically free.

    LP-0MXQ2WXYP0005OA1. Returns ``{"slot_id": int, "evidence_age_s": float}``
    only when **every** freshness and liveness condition holds, so a stale
    record can be released on positively-free evidence alone and a live stream
    never is:

    - the record is ``active``;
    - it holds **no live streaming credit** (``streaming_dispatch_tokens``
      absent or empty) — a live token is never released here (AC2);
    - its backend is the local llama-server the cached snapshot describes —
      a record dispatched to a different port cannot be proven by it;
    - its progress clock (``last_progress_ts``, else ``started_at``) is at
      least one bound old — the admit-to-first-byte window of a young
      request that has not reached the backend yet is inside the bound;
    - the ``/slots`` detail snapshot is **fresh** (age ≤ bound) and contains
      the record's ``slot_id`` with ``is_processing`` false — a missing
      snapshot, a stale snapshot, an absent slot or a processing slot are all
      inconclusive and yield ``None`` (never release on inconclusive evidence).

    Reads the broadcast loop's cached snapshot only (no synchronous ``/slots``
    HTTP under the records lock), mirroring the residency measurement's
    age-the-cache discipline.
    """
    if not isinstance(record, dict) or not record.get("active"):
        return None
    current = time.monotonic() if now is None else float(now)
    bound = _get_slots_divergence_evidence_max_age_seconds(srv)

    # AC2: a live streaming credit is never released by this path.
    streaming = record.get("streaming_dispatch_tokens")
    if isinstance(streaming, list) and streaming:
        return None

    # The cached snapshot describes the local llama-server; a record on a
    # different backend port cannot be proven by it (fail closed).
    endpoint = _endpoint_from_record(record)
    if endpoint:
        try:
            _, port = _parse_endpoint_url(endpoint)
        except Exception:
            return None
        try:
            local_port = int(
                (srv.config.get("server") or {}).get("llama_server_port", 8080)
            )
        except Exception:
            return None
        if port != local_port:
            return None

    try:
        slot_id = int(record.get("slot_id"))
    except (TypeError, ValueError):
        return None  # no assigned slot — the snapshot cannot prove anything

    # No-progress window: the record must already have been idle for at least
    # one bound before the snapshot may release it.
    baseline = record.get("last_progress_ts")
    if baseline is None:
        baseline = record.get("started_at")
    try:
        idle_for = current - float(baseline)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(idle_for) or idle_for < bound:
        return None

    # Fresh, positively-free /slots snapshot.
    try:
        from proxy import observability

        snapshot = list(observability._last_slot_details_cache)
        stamp = float(
            getattr(observability, "_last_slot_details_at", 0.0) or 0.0
        )
    except Exception:
        return None
    if not snapshot or stamp <= 0.0:
        return None  # absence of evidence is never evidence of a free slot
    age = current - stamp
    if not math.isfinite(age) or age > bound:
        return None  # stale snapshot — never release on it
    entry = None
    for candidate in snapshot:
        if isinstance(candidate, dict) and candidate.get("slot_id") == slot_id:
            entry = candidate
            break
    if entry is None:
        return None  # the snapshot does not cover this record's slot
    if entry.get("is_processing"):
        return None  # the backend is still generating on this slot (AC2)
    return {"slot_id": slot_id, "evidence_age_s": round(max(0.0, age), 1)}


def _watchdog_no_progress(srv, session_key: str, record: dict) -> bool:
    """Check whether a dispatch record has exceeded the no-progress timeout.

    Returns ``True`` when the record qualifies for no-progress release:

    - The record is ``active=True`` and carries a ``last_progress_ts``
      baseline (always set at record creation by
      ``_try_acquire_local_dispatch`` / ``_increment_local_active_queries``).
    - ``local_dispatch_no_progress_timeout_seconds`` is non-zero and the
      record's ``last_progress_ts`` is older than the timeout — meaning no
      progress has been observed for that long.
    - Or the record's ``started_at`` exceeds ``local_dispatch_max_prefill_seconds``
      (hard ceiling on any single request's lifetime, even with progress).
    - Or the record's elapsed time exceeds its admission ``eta_prefill_s``
      bound by ``local_prefill_eta_factor`` (runaway prefill, parent AC14).

    Records without a ``last_progress_ts`` baseline (legacy records created
    before this feature) return ``False`` — they fall through to the
    pre-existing expiry/orphan-cleanup path rather than being released by the
    watchdog. This keeps the change surgical and avoids misclassifying
    records whose age was never tracked on a progress clock.

    The reason is available from :func:`_watchdog_release_reason` for the
    caller's release log; this wrapper exists so existing boolean call sites
    and tests are unchanged.

    When ``True``, the caller should release the lease so the session can
    fall through to the next backend (LP-0MUCEFB8E003YVFF).
    """
    return _watchdog_release_reason(srv, record) is not None


def _arm_watchdog_terminal_release(srv, session_key, record, reason) -> None:
    """Make a watchdog-released dispatch terminal for its owning request.

    LP-0MXQ2WV9U0064JR1. Called from the sweep's deferred watchdog release
    loop for a *prefill abort* release (``prefill_eta_exceeded`` /
    ``prefill_stalled`` / ``prefill_max_exceeded``) — the sweep is the only
    release site with no ``Request`` object in scope, so it could not call
    ``_mark_local_dispatch_terminal`` directly. Two effects, mirroring the
    router's deadline and measured-abort detours:

    * record a dispatch-token-keyed terminal marker (consulted by
      ``_local_dispatch_gate``) so the same request cannot re-acquire a local
      lease;
    * arm the existing post-deadline thrash cooldown, scoped to the prompt that
      failed (``prefill_thrash_fp``), so a *new* request from the same session
      is governed by the cooldown rather than a permanent lock (AC3).

    Fail-soft: observability or a malformed record must never fail a release.
    """
    if not isinstance(record, dict):
        return
    try:
        if reason not in WATCHDOG_PREFILL_ABORT_REASONS:
            return
    except Exception:
        return
    try:
        keys = _mark_watchdog_dispatch_terminal(
            record, session_key=session_key, reason=reason
        )
    except Exception:
        keys = []
    try:
        config = _server_config_of(srv)
        fingerprint = record.get("prefill_thrash_fp")
        # Only arm the prompt-scoped window when the record carries the prompt
        # fingerprint. Arming without one would create the session-wide
        # fallback window and refuse unrelated prompts from this session
        # (contradicting AC3). A legacy/hand-built record without the field
        # keeps the pre-change behaviour (terminal marker only).
        if fingerprint:
            deadline = _record_prefill_thrash_cooldown(
                session_key,
                config,
                tokens=record.get("estimated_tokens"),
                fingerprint=fingerprint,
                reason="prefill_thrash_cooldown",
            )
            if deadline > 0:
                try:
                    _turn = record.get("turn")
                    srv.logger.info(
                        "prefill_thrash_cooldown_started session=%s "
                        "cooldown_s=%.0f watchdog_reason=%s%s",
                        session_key if session_key else "unknown",
                        _get_prefill_thrash_cooldown_seconds(config),
                        reason,
                        f" turn={_turn}" if _turn else "",
                    )
                except Exception:
                    pass
    except Exception:
        pass
    try:
        srv.logger.info(
            "local_dispatch_watchdog_terminal session=%s reason=%s turn=%s "
            "markers=%d → local terminal for this request; thrash cooldown "
            "armed",
            session_key if session_key else "unknown",
            reason,
            record.get("turn") or "unknown",
            len(keys),
        )
    except Exception:
        pass


async def _cleanup_stale_local_dispatch(srv) -> int:
    """Remove stale lease records from *local_dispatch_records*.

    Invariant (LP-0MWL5KLN1003E990): **every dispatch-record deletion pops the
    session's ``local_prefill_in_flight`` marker** via
    :func:`_pop_prefill_marker`, so no sweep branch (completed reaping,
    no-progress watchdog, idle timeout, orphan cleanup) can leave an orphan
    marker behind.

    Three categories of stale records are cleaned:

    0a. **Completed records** (LP-0MVWFKI8O001X694, parent LP-0MVWEZCB0006WPBQ
       AC8c) — a record carrying the ``terminal`` / ``completed_at`` marker a
       completed request stamps on release. The completion path
       (``_release_completed_dispatch``) normally deletes the record, so this
       branch is a guard: the record is reaped without an eviction, an
       eviction counter or a cooldown, logging
       ``local_dispatch_completed_record_reaped`` once per record.

    0. **Active records with no observed progress** (LP-0MUCEFB8E003YVFF) —
       the no-progress watchdog releases any active record whose
       ``last_progress_ts`` is older than
       ``local_dispatch_no_progress_timeout_seconds``, or whose
       ``started_at`` exceeds ``local_dispatch_max_prefill_seconds``, even
       when ``expires_at`` is still in the future (a wedged request's
       adaptive lease can be far out). Logged at WARNING level with
       ``reason=no_progress_watchdog``.

    0b. **Active records with no live streaming token**
       (LP-0MXQ2SNLK007S65X) — an active record whose
       ``streaming_dispatch_tokens`` marker is present and empty has reached
       every dispatch's terminal chunk without its release being claimed.
       Once that state has lasted more than one sweep interval
       (``streaming_idle_since``, capped at 30 s) it is released promptly as
       ``reason=active_no_streaming_token`` instead of waiting for the ~180 s
       no-progress/decode watchdog. Its stream is cancelled, its slot
       assignment freed, its marker popped and its credits reclaimed, and
       the contention queue is woken. A record with a live streaming token
       or no marker is never reconciled here (AC3).

   0c. **Active records a fresh /slots snapshot proves free**
       (LP-0MXQ2WXYP0005OA1) — the corrective path for the
       ``local_occupancy_divergence reason=llama_reports_free_slots`` signal:
       when the cached ``/slots`` detail snapshot is fresh (age within
       ``server.local_slots_divergence_evidence_max_age_seconds``, default
       10 s), contains the record's assigned slot with ``is_processing``
       false, and the record holds no live streaming token and no recent
       progress, the record is released as
       ``reason=slots_prove_free`` (same release mechanics as 0b: stream
       cancelled, slot assignment freed, marker popped, credits reclaimed,
       contention queue woken). Stale, missing or inconclusive snapshots never
       release a record, and a live generating stream never does either.

    1. **Inactive records** whose *expires_at* has passed — these represent
       sessions that finished their request but whose idle lease timeout
       has expired. Logged at INFO level with ``reason=idle_timeout``.

    2. **Active records** whose *expires_at* has passed — these represent
       abandoned/orphaned streams where the stream was started but never
       finished (no *active=False* transition). Before freeing, the record's
       slot is verified against llama-server ``/slots``: if the slot is
       still processing, the lease is extended by the chunk-refresh buffer
       instead (``lease_verified_active ... stream_abandoned=False``), so a
       long silent generation cannot lose its lease mid-flight
       (LP-0MSUO6XRP001MCB2). LP-0MVIQ0FJC000YLX0: also extended when the
       /slots probe is inconclusive (fail-closed) but the record has recent
       ``last_progress_ts``. LP-0MXQ2SL950013TS5: the ``recent_progress``
       extension only preserves a *live* generating stream — a record whose
       ``streaming_dispatch_tokens`` set is empty (every dispatch reached its
       terminal chunk) or carries no marker is released promptly instead of
       being extended until ``decode_stalled`` fires. Genuinely idle slots are
       orphan-cleaned as
       before, logged at WARNING level with ``reason=orphan_cleanup`` plus
       an INFO-level ``lease_released reason=orphan_cleanup`` for parity.
       On genuine orphan cleanup, the upstream HTTP stream is cancelled
       (``stream_cm.__aexit__``) so the llama-server slot is actually freed.
       with existing log consumers.

    Active records whose *expires_at* is still in the future are preserved
    (legitimate in-flight requests).

    Returns the number of records removed.
    """
    now = time.monotonic()
    removed = 0
    verify_candidates: list[tuple[str, dict]] = []
    # LP-0MUGQHPJ50046LV8: deferred watchdog-released records (stream_cm, slot
    # freeing, preflight tracking) — processed after releasing the lock.
    deferred_watchdog: list[
        tuple[str, str, str | None, object, dict, str]
    ] = []
    # LP-0MXQ2SNLK007S65X: deferred no-live-token reconciled records (upstream
    # stream close, slot assignment free) — processed after releasing the lock.
    deferred_reconciled: list[
        tuple[str, str, str | None, object, dict, str]
    ] = []

    # Phase 1 (under lock): collect expired records. Inactive records are
    # freed immediately; expired ACTIVE records are deferred to phase 3 so
    # the slot liveness check runs OUTSIDE the records lock (it performs
    # an HTTP query to llama-server). Records are keyed per-endpoint
    # (LP-0MRPILSMW004T4H8); ``_dispatch_key_session_id`` recovers the
    # session portion for logging and slot-registry lookup.
    try:
        async with srv.local_dispatch_records_lock:
            for sid, record in list(srv.local_dispatch_records.items()):
                active = record.get("active", False)
                # LP-0MVWFKI8O001X694 (parent LP-0MVWEZCB0006WPBQ AC8c):
                # belt-and-braces guard. A completed dispatch is released at
                # completion time (``_release_completed_dispatch``), so a
                # record carrying the terminal marker here means the release
                # was missed. Reap it WITHOUT an eviction, an eviction counter
                # or a cooldown, and log once per record with a distinct token
                # so such a miss is diagnosable without any new polling.
                # ``local_active_queries`` is deliberately not decremented: the
                # completion path is the single owner of the per-request
                # decrements (see ``_release_client_disconnect_dispatch``), and
                # a second decrement would release another session's capacity.
                if record.get("terminal") or record.get("completed_at") is not None:
                    session_key = _dispatch_key_session_id(sid)
                    endpoint_from_record = _endpoint_from_record(record)
                    try:
                        age_s = max(
                            0.0,
                            float(now) - float(record.get("completed_at", now) or now),
                        )
                    except Exception:
                        age_s = 0.0
                    del srv.local_dispatch_records[sid]
                    removed += 1
                    try:
                        srv.logger.warning(
                            "local_dispatch_completed_record_reaped "
                            "session=%s reason=completed_record_in_sweep "
                            "endpoint=%s age_s=%.1f → completed dispatch "
                            "record outlived its request; released without "
                            "eviction",
                            session_key if session_key else "unknown",
                            endpoint_from_record or "default",
                            age_s,
                        )
                    except Exception:
                        pass
                    try:
                        from proxy.session import _free_slot_assignment

                        _free_slot_assignment(
                            session_key, endpoint=endpoint_from_record
                        )
                    except Exception:
                        pass
                    # AC (LP-0MWL5KLN1003E990): every record deletion pops the
                    # marker — the completed-record reaping included.
                    _pop_prefill_marker(srv, session_key)
                    # LP-0MX3VMF7Z0024SOK AC3: a disposed lease whose release
                    # was missed still closes its host's live count here — the
                    # record is being destroyed, so its attribution must not
                    # leak into a phantom ``live_local_leases``.
                    _note_local_dispatch_release(
                        srv,
                        session_key,
                        reason="completed_record_in_sweep",
                        record=record,
                        record_key=sid,
                        endpoint=endpoint_from_record,
                    )
                    continue

                # LP-0MXQ2SNLK007S65X: bounded reconciliation of an `active`
                # record that holds no live streaming token. Its terminal
                # chunk has already been seen, so the record is a
                # finished-but-unreleased lease; leaving it to the ~180 s
                # no-progress/decode watchdog keeps its credit and slot
                # assignment pinning the local gate for minutes. Runs before
                # the watchdog so the distinct reconciliation reason wins.
                _reconcile_reason = None
                _reconcile_diag: dict | None = None
                if active:
                    _reconcile_reason = _streaming_reconcile_reason(
                        srv, record, now=now
                    )
                    if not _reconcile_reason:
                        # LP-0MXQ2WXYP0005OA1: bounded corrective path for the
                        # ``llama_reports_free_slots`` divergence — when a fresh
                        # /slots snapshot positively proves the record's
                        # assigned slot free and the record shows no live
                        # streaming credit or progress, reconcile it here
                        # instead of leaving the stale lease to keep blocking
                        # local admission. Mutually exclusive with the sibling
                        # no-live-token path above (it runs first under the
                        # same lock), so a record can never be released twice.
                        _reconcile_diag = _slots_free_divergence_evidence(
                            srv, record, now=now
                        )
                        if _reconcile_diag is not None:
                            _reconcile_reason = (
                                SLOTS_PROVE_FREE_RECONCILE_REASON
                            )
                if _reconcile_reason:
                    session_key = _dispatch_key_session_id(sid)
                    endpoint_from_record = _endpoint_from_record(record)
                    try:
                        _elapsed_s = max(
                            0.0,
                            float(now) - float(record.get("started_at") or now),
                        )
                    except (TypeError, ValueError):
                        _elapsed_s = 0.0
                    try:
                        _stalled_s = max(
                            0.0,
                            float(now)
                            - float(record.get("last_progress_ts") or now),
                        )
                    except (TypeError, ValueError):
                        _stalled_s = 0.0
                    try:
                        _idle_s = max(
                            0.0,
                            float(now)
                            - float(record.get("streaming_idle_since") or now),
                        )
                    except (TypeError, ValueError):
                        _idle_s = 0.0
                    # Each held credit took one ``local_active_queries``
                    # increment that was never released; reclaim them all so
                    # the counter keeps matching the record set. A legacy
                    # record without a credit list is accounted as one.
                    _held_credits = _dispatch_credit_tokens(record)
                    _credit_count = (
                        len(_held_credits)
                        if isinstance(_held_credits, list)
                        else 1
                    )
                    stream_cm = record.pop("stream_cm", None)
                    del srv.local_dispatch_records[sid]
                    removed += 1
                    released_record = dict(record)
                    try:
                        srv.local_active_queries = max(
                            0,
                            int(getattr(srv, "local_active_queries", 0) or 0)
                            - _credit_count,
                        )
                    except Exception:
                        pass
                    try:
                        srv.local_dispatch_reconciliations = (
                            int(
                                getattr(
                                    srv, "local_dispatch_reconciliations", 0
                                )
                                or 0
                            )
                            + 1
                        )
                    except Exception:
                        pass
                    try:
                        from proxy.metrics import (
                            record_local_dispatch_reconciliation,
                        )

                        record_local_dispatch_reconciliation(_reconcile_reason)
                    except Exception:
                        pass
                    try:
                        # AC2: distinct reason plus session, endpoint, record
                        # age (``elapsed_s``) and token evidence
                        # (``streaming_tokens=0`` / ``held_credits``).
                        srv.logger.warning(
                            "lease_released session=%s reason=%s "
                            "endpoint=%s elapsed_s=%.1f stalled_for_s=%.1f "
                            "streaming_tokens=0 idle_s=%.1f held_credits=%d",
                            session_key if session_key else "unknown",
                            _reconcile_reason,
                            endpoint_from_record or "default",
                            _elapsed_s,
                            _stalled_s,
                            _idle_s,
                            _credit_count,
                        )
                    except Exception:
                        pass
                    if _reconcile_diag is not None:
                        try:
                            # LP-0MXQ2WXYP0005OA1 AC3: the free-slot
                            # reconciliation names its own evidence — session,
                            # endpoint, slot, evidence age and outcome — beside
                            # the shared ``lease_released`` line.
                            srv.logger.info(
                                "local_occupancy_reconciled "
                                "session=%s endpoint=%s slot=%s "
                                "evidence_age_s=%.1f outcome=released "
                                "reason=%s",
                                session_key if session_key else "unknown",
                                endpoint_from_record or "default",
                                _reconcile_diag.get("slot_id"),
                                float(
                                    _reconcile_diag.get("evidence_age_s") or 0.0
                                ),
                                _reconcile_reason,
                            )
                        except Exception:
                            pass
                    # LP-0MVYWLHNI000AQ7X AC1: release attribution for the
                    # clamp.
                    _note_local_dispatch_release(
                        srv,
                        session_key,
                        reason=_reconcile_reason,
                        record=released_record,
                        record_key=sid,
                        endpoint=endpoint_from_record,
                    )
                    deferred_reconciled.append(
                        (
                            sid,
                            session_key,
                            endpoint_from_record,
                            stream_cm,
                            released_record,
                            _reconcile_reason,
                        )
                    )
                    continue

                # LP-0MUCEFB8E003YVFF: no-progress watchdog. Runs on every
                # active record regardless of ``expires_at`` — a wedged
                # record's lease may be far in the future (adaptive lease),
                # so expiry alone cannot catch it. Pure time computation, so
                # safe to run under the lock.
                if active and _watchdog_no_progress(
                    srv, _dispatch_key_session_id(sid), record
                ):
                    session_key = _dispatch_key_session_id(sid)
                    endpoint_from_record = _endpoint_from_record(record)
                    # LP-0MW8VOKB9002W2C1 AC2/AC3: record the distinct reason
                    # and elapsed seconds so a pre-deadline abort is
                    # diagnosable and is never a "blind kill". Computed from
                    # the still-live ``record`` dict before it is mutated.
                    _watchdog_reason = (
                        _watchdog_release_reason(srv, record)
                        or "no_progress_watchdog"
                    )
                    _now_wd = time.monotonic()
                    try:
                        _elapsed_s = max(
                            0.0, _now_wd - float(record.get("started_at") or _now_wd)
                        )
                    except (TypeError, ValueError):
                        _elapsed_s = 0.0
                    try:
                        _stalled_s = max(
                            0.0,
                            _now_wd - float(record.get("last_progress_ts") or _now_wd),
                        )
                    except (TypeError, ValueError):
                        _stalled_s = 0.0
                    # LP-0MUGQHPJ50046LV8: capture the upstream stream context
                    # manager before deleting the record so we can cancel the
                    # in-flight request after releasing the lock.
                    stream_cm = record.pop("stream_cm", None)
                    del srv.local_dispatch_records[sid]
                    removed += 1
                    # LP-0MVN4LCED00661MX AC1: the record is captured before
                    # deletion so the eviction event carries its evidence.
                    released_record = dict(record)
                    # LP-0MX91FB4U003EV5J AC1: a queue-wait release reports the
                    # measured backend queue wait (the whole dispatch lifetime
                    # spent waiting) under ``queue_wait_s`` on both the release
                    # and the eviction line, so the expiry is attributable.
                    if _watchdog_reason == QUEUE_WAIT_EXCEEDED_REASON:
                        released_record["queue_wait_s"] = round(_elapsed_s, 4)
                    # Decrement counter while still under the lock for
                    # atomicity (LP-0MUCEFB8E003YVFF).
                    try:
                        srv.local_active_queries = max(
                            0, int(getattr(srv, 'local_active_queries', 0) or 0) - 1
                        )
                    except Exception:
                        pass
                    try:
                        srv.logger.warning(
                            "lease_released session=%s reason=%s "
                            "endpoint=%s elapsed_s=%.1f stalled_for_s=%.1f"
                            "%s",
                            session_key if session_key else "unknown",
                            _watchdog_reason,
                            endpoint_from_record or "default",
                            _elapsed_s,
                            _stalled_s,
                            # Only a queue-wait release carries the measured
                            # backend queue wait; every pre-existing reason
                            # keeps its line byte-identical.
                            (
                                f" queue_wait_s={_elapsed_s:.1f}"
                                if _watchdog_reason == QUEUE_WAIT_EXCEEDED_REASON
                                else ""
                            ),
                        )
                    except Exception:
                        pass
                    # LP-0MVYWLHNI000AQ7X AC1: release attribution for the clamp.
                    _note_local_dispatch_release(
                        srv,
                        session_key,
                        reason=_watchdog_reason,
                        record=released_record,
                        record_key=sid,
                        endpoint=endpoint_from_record,
                    )
                    # LP-0MXBBYHQJ004P07H: record the distinct watchdog verdict
                    # now (before the deferred loop closes the upstream stream)
                    # so the stream-error message can name the prefill abort
                    # instead of the umbrella ``tenancy_lease_expired`` (the
                    # local_eviction* and lease_released grammars stay
                    # unchanged).
                    try:
                        from proxy.local_abort_reason import note_local_abort

                        note_local_abort(session_key, _watchdog_reason)
                    except Exception:
                        pass
                    # Deferred: free slot assignment and preflight tracking
                    # after the lock, and close the upstream stream.
                    deferred_watchdog.append(
                        (
                            sid,
                            session_key,
                            endpoint_from_record,
                            stream_cm,
                            released_record,
                            _watchdog_reason,
                        )
                    )
                    continue

                expires_at = record.get("expires_at", 0)
                if expires_at > now:
                    continue  # still within valid window

                if not active:
                    # Normal idle timeout for inactive records
                    idle_record = dict(record)
                    del srv.local_dispatch_records[sid]
                    removed += 1
                    # LP-0MVN1IQTF0037WTG AC6: record the eviction and plan
                    # the KV snapshot BEFORE the slot assignment is released
                    # (the plan needs it); the slot is then freed for reuse.
                    _record_local_eviction(
                        srv,
                        _dispatch_key_session_id(sid),
                        endpoint=_endpoint_from_record(record),
                        reason="slot_assignment_freed",
                    )
                    # Free the slot registry entry so the slot can be
                    # reused by a new session (LP-0MSB0RP7F000U0WJ)
                    try:
                        from proxy.session import _free_slot_assignment
                        _free_slot_assignment(
                            _dispatch_key_session_id(sid),
                            endpoint=_endpoint_from_record(record),
                        )
                    except Exception:
                        pass
                    # AC (LP-0MWL5KLN1003E990): every record deletion pops the
                    # marker — the idle-timeout path included.
                    _pop_prefill_marker(srv, _dispatch_key_session_id(sid))
                    # LP-0MVN4LCED00661MX AC1 (``idle_timeout``): classified by
                    # the record's ``first_byte_seen`` flag, NOT by this path —
                    # an inactive record that already served its response is
                    # normal churn and is suppressed by the emitter (AC3).
                    _emit_eviction_after_acceptance(
                        srv,
                        _dispatch_key_session_id(sid),
                        "idle_timeout",
                        idle_record,
                        endpoint=_endpoint_from_record(record),
                    )
                    try:
                        srv.logger.info(
                            "lease_released session=%s reason=idle_timeout endpoint=%s",
                            _dispatch_key_session_id(sid) if _dispatch_key_session_id(sid) else "unknown",

                            _endpoint_from_record(record) or "default",
                        )
                    except Exception:
                        pass
                    # LP-0MVYWLHNI000AQ7X AC1: release attribution for the clamp.
                    _note_local_dispatch_release(
                        srv,
                        _dispatch_key_session_id(sid),
                        reason="idle_timeout",
                        record=idle_record,
                        record_key=sid,
                        endpoint=_endpoint_from_record(record),
                    )
                else:
                    verify_candidates.append((sid, record))
    except Exception:
        pass

    # Phase 2 (outside the lock): verify which candidates still have a
    # processing slot on llama-server. A failed/unverifiable query means
    # the record is not in ``alive`` — Phase 3 applies fail-closed semantics
    # (LP-0MVIQ0FJC000YLX0): if the record has recent ``last_progress_ts``,
    # extend the lease rather than orphaning. The no-progress watchdog already
    # ran in phase 1, so records reaching here have shown recent progress.
    alive: set[str] = set()
    for sid, record in verify_candidates:
        try:
            if await _query_slot_processing(
                srv,
                _dispatch_key_session_id(sid),
                record.get("model_name"),
                endpoint=_endpoint_from_record(record),
            ):
                alive.add(sid)
        except Exception:
            pass

    # Phase 3 (under lock again): apply the verdict. Re-check the record
    # still exists and is still expired — it may have been refreshed by the
    # stream loop (chunk-refresh / prefill extension) or released since
    # phase 1.
    if verify_candidates:
        try:
            async with srv.local_dispatch_records_lock:
                for sid, record in verify_candidates:
                    current = srv.local_dispatch_records.get(sid)
                    if current is None:
                        continue  # released concurrently — nothing to do
                    if current.get("expires_at", 0) > time.monotonic():
                        continue  # refreshed since phase 1 — preserved
                    if sid in alive:
                        # Slot still generating: extend the lease instead of
                        # freeing (LP-0MSUO6XRP001MCB2). The watchdog already
                        # filtered out no-progress wedges above, so a slot
                        # verified as alive at this point is making real
                        # progress — extend on its behalf.
                        current["expires_at"] = (
                            time.monotonic() + _get_chunk_refresh_buffer_seconds(srv)
                        )
                        try:
                            srv.logger.info(
                                "lease_verified_active session=%s "
                                "reason=active_slot stream_abandoned=False",
                                _dispatch_key_session_id(sid) if _dispatch_key_session_id(sid) else "unknown",

                            )
                        except Exception:
                            pass
                        continue
                    # LP-0MVIQ0FJC000YLX0: fail-closed on unverifiable liveness.
                    # If the /slots probe failed or timed out (session not in
                    # ``alive``) but the record has recent progress, treat it
                    # as alive and extend the lease rather than orphaning. This
                    # prevents orphaning streams that are still generating but
                    # whose /slots query timed out under heavy prefill load.
                    # LP-0MXQ2SL950013TS5 (parent LP-0MXQ2S74L0063ED9 AC3):
                    # recent progress only preserves a *live* generating
                    # stream — see the ``streaming_dispatch_tokens`` guard
                    # below.
                    no_progress_timeout = _get_no_progress_timeout_seconds(srv)
                    last_progress_ts = current.get("last_progress_ts")
                    if last_progress_ts is not None and no_progress_timeout > 0:
                        now = time.monotonic()
                        if now - last_progress_ts <= no_progress_timeout:
                            # LP-0MXQ2SL950013TS5 (parent LP-0MXQ2S74L0063ED9
                            # AC3): a finished turn's ``last_progress_ts``
                            # stays fresh, so extending on it alone would hold
                            # a record with a leaked credit through the whole
                            # no-progress window until ``decode_stalled``
                            # fires — a watchdog for a supposedly
                            # still-generating stream, not a normal completion
                            # path. ``streaming_dispatch_tokens`` is the
                            # record's dispatch tokens that have not yet
                            # emitted their terminal chunk
                            # (LP-0MWNHBFN6000GH2J): a non-empty set is the
                            # only evidence of live generation. An empty set
                            # (every dispatch finished) or a missing marker
                            # (no evidence at all) must NOT be extended —
                            # such records fall through to the prompt release
                            # below instead.
                            _streaming = _dispatch_streaming_tokens(current)
                            if _streaming is not None and len(_streaming) > 0:
                                # Live generating stream — extend the lease.
                                current["expires_at"] = (
                                    time.monotonic()
                                    + _get_chunk_refresh_buffer_seconds(srv)
                                )
                                try:
                                    srv.logger.info(
                                        "lease_verified_active session=%s "
                                        "reason=recent_progress stream_abandoned=False",
                                        _dispatch_key_session_id(sid) if _dispatch_key_session_id(sid) else "unknown",
                                    )
                                except Exception:
                                    pass
                                continue
                    # Genuinely orphaned active record past its expires_at
                    # Capture stream_cm before deleting so we can cancel
                    # the upstream request and actually free the llama-server slot.
                    stream_cm = current.pop("stream_cm", None)
                    # AC1 (LP-0MVRMI5HK00558TB): resolve the slot identity while
                    # the assignment still exists, so the abandonment recorded
                    # after the release below is attributable to a slot (or to
                    # an endpoint-wide entry when it cannot be resolved,
                    # LP-0MVUVHAQP001IRKK).
                    orphan_identity = _resolve_abandoned_slot_identity(
                        _dispatch_key_session_id(sid),
                        endpoint=_endpoint_from_record(record),
                        record=record,
                    )
                    del srv.local_dispatch_records[sid]
                    # AC (LP-0MWL5KLN1003E990): every record deletion pops the
                    # marker — the orphan sweep included.
                    _pop_prefill_marker(srv, _dispatch_key_session_id(sid))
                    removed += 1
                    # LP-0MVIQ0FJC000YLX0: cancel the upstream stream so the
                    # llama-server slot is actually freed. Without this the
                    # slot stays occupied on the backend while the proxy
                    # thinks it is free (LP-0MUGQHPJ50046LV8).
                    if stream_cm is not None:
                        try:
                            await stream_cm.__aexit__(None, None, None)
                        except Exception:
                            pass
                    # LP-0MVN1IQTF0037WTG AC6: emit the shared eviction event
                    # and plan the KV snapshot before the assignment is freed.
                    _record_local_eviction(
                        srv,
                        _dispatch_key_session_id(sid),
                        endpoint=_endpoint_from_record(record),
                        reason="lease_evicted",
                    )
                    # LP-0MVN4LCED00661MX AC1 (``orphan_cleanup``): the orphan
                    # sweep released an accepted dispatch with no live slot.
                    _emit_eviction_after_acceptance(
                        srv,
                        _dispatch_key_session_id(sid),
                        "orphan_cleanup",
                        record,
                        endpoint=_endpoint_from_record(record),
                    )
                    # Free the slot registry entry so the slot can be
                    # reused by a new session (LP-0MSB0RP7F000U0WJ)
                    try:
                        from proxy.session import _free_slot_assignment
                        _free_slot_assignment(
                            _dispatch_key_session_id(sid),
                            endpoint=_endpoint_from_record(record),
                        )
                    except Exception:
                        pass
                    # AC1 (LP-0MVRMI5HK00558TB): the sweep abandoned this
                    # dispatch and cancelled its upstream stream above; record
                    # the slot so a backend that has not released it yet is
                    # annotated "busy, not ours" — endpoint-wide when the
                    # identity was unresolvable (LP-0MVUVHAQP001IRKK).
                    _record_abandoned_identity(
                        srv,
                        orphan_identity,
                        session_id=_dispatch_key_session_id(sid),
                        endpoint=_endpoint_from_record(record),
                        reason="orphan_cleanup",
                    )
                    # Decrement local_active_queries for orphaned records
                    # that never completed through the normal request path
                    # (LP-0MRKVN93I000XXXX: cleanup orphaned active queries)
                    try:
                        srv.local_active_queries = max(
                            0, int(getattr(srv, 'local_active_queries', 0) or 0) - 1
                        )
                    except Exception:
                        pass
                    try:
                        srv.logger.warning(
                            "lease_released session=%s reason=orphan_cleanup "
                            "stream_abandoned=True endpoint=%s",
                            _dispatch_key_session_id(sid) if _dispatch_key_session_id(sid) else "unknown",

                            _endpoint_from_record(record) or "default",
                        )
                        srv.logger.info(
                            "lease_released session=%s reason=orphan_cleanup",
                            _dispatch_key_session_id(sid) if _dispatch_key_session_id(sid) else "unknown",

                        )
                    except Exception:
                        pass
                    # LP-0MVYWLHNI000AQ7X AC1: release attribution for the clamp.
                    _note_local_dispatch_release(
                        srv,
                        _dispatch_key_session_id(sid),
                        reason="orphan_cleanup",
                        record=record,
                        record_key=sid,
                        endpoint=_endpoint_from_record(record),
                    )
        except Exception:
            pass
    # LP-0MUGQHPJ50046LV8: close upstream streams for watchdog-released
    # records and free their slot assignments (deferred past the lock).
    if deferred_watchdog:
        for (
            sid,
            session_key,
            endpoint_from_record,
            stream_cm,
            released_record,
            watchdog_reason,
        ) in deferred_watchdog:
            try:
                # Close the upstream httpx stream to cancel the in-flight
                # request so the llama-server slot is actually freed.
                if stream_cm is not None:
                    try:
                        await stream_cm.__aexit__(None, None, None)
                    except Exception:
                        # Idempotent — harmless if the stream already closed.
                        pass
            except Exception:
                pass
            # Free the slot registry entry (LP-0MSB0RP7F000U0WJ).
            # LP-0MVN1IQTF0037WTG AC6: a watchdog-released lease is a
            # tenancy that expired without observed activity — record it and
            # plan the KV snapshot before the assignment is freed, so a client
            # that comes back restores warm instead of pre-filling cold.
            # LP-0MXKAD9MS0001MOM AC3: a record that has already served a
            # client-visible byte is excluded — its release is normal churn,
            # so it keeps the snapshot and the steal counter but emits no
            # eviction event and arms no abandoned-slot drain.
            _served_release = bool(released_record.get("first_byte_seen"))
            if _served_release:
                _record_served_dispatch_release(
                    srv,
                    session_key,
                    endpoint=endpoint_from_record,
                    reason=watchdog_reason,
                )
                try:
                    from proxy.session import _free_slot_assignment

                    _free_slot_assignment(
                        session_key,
                        endpoint=endpoint_from_record,
                    )
                except Exception:
                    pass
                _pop_prefill_marker(srv, session_key)
                continue
            # LP-0MXQ2WV9U0064JR1: a prefill-abort watchdog release makes the
            # owning request terminal for local (token/turn-keyed marker, since
            # the sweep holds no Request) and arms the post-deadline thrash
            # cooldown the deadline/measured-abort detours arm.
            _arm_watchdog_terminal_release(
                srv, session_key, released_record, watchdog_reason
            )
            _record_local_eviction(
                srv,
                session_key,
                endpoint=endpoint_from_record,
                reason="tenancy_lease_expired",
                # The eviction event keeps the umbrella reason (AC4 grammar);
                # the abort registry carries the distinct watchdog verdict.
                abort_reason=watchdog_reason,
            )
            # LP-0MVN4LCED00661MX AC1 (``no_progress_watchdog``): the watchdog
            # released an accepted dispatch that never produced a first byte.
            # LP-0MWKQJHSM000CI6W AC1: report the distinct reason the sweep
            # computed (``prefill_eta_exceeded`` / ``prefill_stalled`` /
            # ``prefill_max_exceeded``) rather than the umbrella label, so the
            # eviction line reconciles with the preceding ``lease_released``
            # line and a relabelling cannot be mistaken for a fix.
            _emit_eviction_after_acceptance(
                srv,
                session_key,
                watchdog_reason,
                released_record,
                endpoint=endpoint_from_record,
            )
            # AC1 (LP-0MVRMI5HK00558TB): the watchdog abandoned this dispatch.
            # Resolve the slot identity before the assignment is freed (the
            # record's pin first, then the assignment), then record it so a slot
            # the backend has not released yet is annotated "busy, not ours"
            # instead of reading as live work. An unresolvable identity records
            # the endpoint-wide entry (LP-0MVUVHAQP001IRKK).
            watchdog_identity = _resolve_abandoned_slot_identity(
                session_key,
                endpoint=endpoint_from_record,
                record=released_record,
            )
            try:
                from proxy.session import _free_slot_assignment
                _free_slot_assignment(
                    session_key,
                    endpoint=endpoint_from_record,
                )
            except Exception:
                pass
            _record_abandoned_identity(
                srv,
                watchdog_identity,
                session_id=session_key,
                endpoint=endpoint_from_record,
                reason="no_progress_watchdog",
                record=released_record,
            )
            # Pop from preflight tracking (AC LP-0MWL5KLN1003E990: every
            # record deletion pops the marker).
            _pop_prefill_marker(srv, session_key)
    # LP-0MXQ2SNLK007S65X: close upstream streams and free slot assignments
    # for records reconciled for holding no live streaming token (deferred
    # past the lock). A completed stream has already finished on the backend,
    # so this is normal churn — no eviction event, no abandoned-slot entry.
    if deferred_reconciled:
        for (
            sid,
            session_key,
            endpoint_from_record,
            stream_cm,
            released_record,
            reconcile_reason,
        ) in deferred_reconciled:
            if stream_cm is not None:
                try:
                    await stream_cm.__aexit__(None, None, None)
                except Exception:
                    pass
            try:
                from proxy.session import _free_slot_assignment

                _free_slot_assignment(
                    session_key,
                    endpoint=endpoint_from_record,
                )
            except Exception:
                pass
            # AC4: every record deletion pops the session marker.
            _pop_prefill_marker(srv, session_key)
    # Removed stale leases frees slots — wake the cross-session contention
    # queue (LP-0MSORQVK50012Q4D AC2).
    if removed > 0:
        try:
            from proxy.contention_queue import wake

            await wake(removed)
        except Exception:
            pass
    return removed


async def _recover_stuck_generating_queries(srv) -> None:
    """Detect and reclaim stale ``local_generating_queries`` / ``local_generating_sessions`` entries.

    Session keys stuck in ``local_generating_sessions`` (from an aborted
    ``_decrement_generating_only_slot`` in the streaming generator's finally
    block, ``router.py:1700-1801``) wedge the local dispatch pool when
    ``local_generating_queries >= max_local``. Nothing in
    ``_dispatch_cleanup_loop`` previously reclaimed these entries, causing
    prolonged outages (e.g. 2h 11m, 2026-09-11; LP-0MTYAWDCQ006RGYU).

    This function reconciles ``local_generating_queries`` and
    ``local_generating_sessions`` against ``local_dispatch_records``:

    - For each session key in ``local_generating_sessions``, check whether
      an active dispatch record exists.
    - Keys with **no** active record are stale — removed from the set and
      ``local_generating_queries`` is reset to the count of remaining
      legitimate entries.
    - If **no** active dispatch records exist at all, all generating state
      is considered stale: the session set is emptied and the counter is
      reset to 0. This also reclaims a counter-only leak (positive counter
      with an empty session set), which can occur for anonymous sessions
      where increment/decrement touch the counter but not the set.
    - If the set is empty and the counter is 0 there is nothing to do.

    Designed to be called from ``_dispatch_cleanup_loop`` (server.py)
    as part of the periodic self-healing cycle, providing a bounded
    recovery mechanism that runs every 10 seconds. O(n) in the number
    of generating sessions; no llama-server HTTP calls.

    Lock ordering: acquires ``local_generating_queries_lock`` only. Does
    not acquire ``local_dispatch_records_lock`` — reads the records
    snapshot without holding the lock. This is acceptable because the
    check is self-correcting (runs every 10s) and a slightly stale
    snapshot cannot cause harm (false negatives simply defer recovery;
    false positives are prevented by the ``active`` flag check).

    On reclaim, emits a WARNING log and wakes contention-queue waiters
    so blocked dispatch retries can proceed.
    """
    try:
        generating_sessions: set | None = getattr(
            srv, "local_generating_sessions", None
        )
        if generating_sessions is None:
            # No generating-session tracking at all — nothing to reconcile.
            return

        prev_count = int(
            getattr(srv, "local_generating_queries", 0) or 0
        )
        if not generating_sessions and prev_count == 0:
            return  # Nothing to do

        generating_lock = getattr(
            srv, "local_generating_queries_lock", None
        )
        records = getattr(srv, "local_dispatch_records", None)

        if records is not None:
            has_active = any(
                r.get("active", False) for r in records.values()
            )
        else:
            has_active = False  # legacy mode: no dispatch records

        if not has_active:
            # No in-flight streams anywhere — all generating state is stale
            # (this includes a counter-only leak with an empty session set).
            stale_keys = set(generating_sessions)
            new_count = 0
        else:
            # Identify stale keys: those without an active dispatch record.
            stale_keys = set()
            for key in generating_sessions:
                # Support both string keys and tuple (endpoint, session)
                # keys.
                record = records.get(key)
                if record is None and not isinstance(key, tuple):
                    # Direct string-key lookup failed. Try the legacy
                    # ("local", session) tuple key.
                    record = records.get(("local", key))
                    # If that also fails, the dispatch record may be keyed
                    # by a full endpoint URL tuple (endpoint_url, session).
                    # Search through all tuple keys for a match.
                    if record is None:
                        for rk in records:
                            if isinstance(rk, tuple) and len(rk) == 2:
                                if rk[1] == key:
                                    record = records[rk]
                                    break
                if record is None or not record.get("active", False):
                    stale_keys.add(key)
            # The session set is authoritative for the legitimate count.
            new_count = len(generating_sessions) - len(stale_keys)

        if not stale_keys and prev_count == new_count:
            return  # Nothing to reclaim

        prev_sessions_count = len(generating_sessions)

        if generating_lock is not None:
            async with generating_lock:
                for key in stale_keys:
                    generating_sessions.discard(key)
                srv.local_generating_queries = max(0, new_count)
        else:
            for key in stale_keys:
                generating_sessions.discard(key)
            srv.local_generating_queries = max(0, new_count)

        new_count = int(getattr(srv, "local_generating_queries", 0) or 0)

        # Log the recovery.
        try:
            srv.logger.warning(
                "local_generating_queries counter recovered: "
                "reclaimed %d stale session(s) (reset from %d to %d, "
                "%d sessions removed from local_generating_sessions)",
                prev_count - new_count,
                prev_count,
                new_count,
                prev_sessions_count - len(generating_sessions),
            )
        except Exception:
            pass

        # Wake contention-queue waiters so blocked dispatches can retry.
        try:
            from proxy.contention_queue import wake_all

            await wake_all()
        except Exception:
            pass

    except Exception:
        pass


async def _recover_stuck_local_active_queries(srv) -> None:
    """Detect and repair a stuck ``local_active_queries`` counter.

    The counter can only be as large as the number of truly in-flight local
    dispatches (LP-0MVKSXR4P001V0CM AC2). A leak that outlives the request —
    e.g. a swallowed exception in ``_decrement_local_active_queries`` — is
    repaired by clamping the counter to the number of **outstanding dispatch
    credits** at every tick, rather than only resetting to 0 when *no* active
    records exist. Without the clamp, a leak that coexists with any in-flight
    request (``has_active`` true) survived indefinitely and made
    ``/llama/local/status`` report busy while the GPU was idle (2026-10-22
    night: 66 consecutive ``freeSlots: 0`` refusals).

    LP-0MW0TLPOR002TAFO: the authoritative quantity is the *credit* count, not
    the record count. A dispatch record is keyed ``(endpoint, session)`` and
    now holds one credit per in-flight dispatch (``dispatch_credits``,
    LP-0MVWF78QK0060TZH), so two overlapping dispatches of one session are
    legitimately ``counter == 2`` with **one** active record. Clamping to the
    record count consumed a live credit (the measured ``2→1 (1 active
    dispatch records)`` recovery) and cascaded into the ``1→0`` and global
    ``active_queries`` recoveries once the stranded record was reaped.
    :func:`_outstanding_dispatch_credits` is the record-set counterpart that
    matches what the counter actually counts (and still equals the record
    count for one-credit records, so the pre-existing leak shapes are
    unchanged).

    In legacy mode (no ``local_dispatch_records`` attribute), the counter
    is reset whenever it is > 0, since there is no dispatch-record-based
    way to distinguish a stuck counter from legitimate in-flight requests.
    """
    try:
        records = getattr(srv, "local_dispatch_records", None)
        if records is not None:
            async with srv.local_active_queries_lock:
                if srv.local_active_queries > 0:
                    # Read the records snapshot (not holding records_lock).
                    # This is a self-correcting check that runs every 10s,
                    # so a slightly stale snapshot is acceptable.
                    # LP-0MW0TLPOR002TAFO: clamp to the outstanding credits,
                    # never the record count (one record can carry several
                    # credits for overlapping dispatches of one session).
                    outstanding_credits = _outstanding_dispatch_credits(srv)
                    active_count = _count_active_local_dispatch_records(srv)
                    active_count = active_count if active_count is not None else 0
                    if srv.local_active_queries > outstanding_credits:
                        prev = srv.local_active_queries
                        srv.local_active_queries = outstanding_credits
                        # LP-0MVYWLHNI000AQ7X AC1: name the requests this
                        # recovery could not account for, so a recurrence is
                        # diagnosable from this line alone. Read-only and
                        # lock-free: the clamp's own snapshot plus the bounded
                        # release history (AC2). LP-0MW0TLPOR002TAFO: the
                        # reset target is now the outstanding-credit count;
                        # the parenthetical still reports the active *record*
                        # count (equal to it for one-credit records).
                        identity = _local_dispatch_recovery_identifying_fields(srv)
                        try:
                            srv.logger.warning(
                                "local_active_queries counter recovered: "
                                "reset from %d to %d (%d active dispatch "
                                "records) session=%s turn=%s record=%s "
                                "release_reason=%s release_age_s=%s",
                                prev,
                                outstanding_credits,
                                active_count,
                                identity["session"],
                                identity["turn"],
                                identity["record"],
                                identity["release_reason"],
                                identity["release_age_s"],
                            )
                        except Exception:
                            pass
                        try:
                            from proxy.contention_queue import wake_all

                            await wake_all()
                        except Exception:
                            pass
        else:
            # Legacy mode: no dispatch records system
            async with srv.local_active_queries_lock:
                if srv.local_active_queries > 0:
                    prev = srv.local_active_queries
                    srv.local_active_queries = 0
                    try:
                        srv.logger.warning(
                            "local_active_queries counter recovered: "
                            "reset from %d to 0 (legacy mode, no "
                            "dispatch records)",
                            prev,
                        )
                    except Exception:
                        pass
                    try:
                        from proxy.contention_queue import wake_all

                        await wake_all()
                    except Exception:
                        pass
    except Exception:
        pass


def _count_active_local_dispatch_records(srv) -> int | None:
    """Count dispatch records still marked ``active`` (in-flight local work).

    Returns ``None`` when the server has no dispatch-record registry (legacy
    mode) so callers can distinguish "no records system" from "zero
    in-flight". Best-effort snapshot without a lock, matching the periodic
    recovery loop's tolerance for a slightly stale view.
    """
    records = getattr(srv, "local_dispatch_records", None)
    if records is None:
        return None
    try:
        return sum(
            1
            for r in records.values()
            if isinstance(r, dict) and r.get("active")
        )
    except Exception:
        return None


# -------------------------------------------------------------------
# Recovery-WARNING identifying fields (LP-0MVYWLHNI000AQ7X AC1/AC2)
# -------------------------------------------------------------------
#
# The self-healing clamp is the detector for the ``local_active_queries``
# leak, but its WARNING named only the counts, so 12 % of the recoveries in
# the parent's evidence could not be attributed to a request without a new
# investigation. The clamp runs on a 10 s background tick, *outside* any
# request context, so the leaking request cannot be read from the context
# there. It is captured where it is already known instead:
#
# * at admission, on the dispatch record itself (``session`` / ``turn``), so
#   the clamp names the dispatch it is keeping, and
# * at release, next to the existing ``lease_released ... reason=...`` line, in
#   a small bounded in-memory history, so the clamp names the most recent
#   release that explains the extra increment.
#
# Nothing here takes a lock and nothing is awaited: release paths must stay
# synchronous (``_release_client_disconnect_dispatch`` is cancellation-proof
# by design) and the clamp only *reads* the snapshot it already tolerates
# being slightly stale (AC2, AC4).

#: Placeholder for an identifying field that could not be determined.
UNKNOWN_LOCAL_DISPATCH_IDENTIFIER = "unknown"

#: How many recent releases the clamp can attribute a leak to.
LOCAL_DISPATCH_RELEASE_HISTORY_LIMIT = 4

#: How long a release stays attributable. The clamp ticks every 10 s and a
#: leaked increment is repaired on the first tick that sees it; an older
#: release is someone else's normal churn and naming it would mislead.
LOCAL_DISPATCH_RELEASE_MAX_AGE_SECONDS = 300.0

#: Server attribute holding the bounded release history (set lazily).
LOCAL_DISPATCH_RELEASE_HISTORY_ATTR = "local_dispatch_release_history"


def _local_dispatch_identifier(value) -> str:
    """Render one identifying field, degrading to ``unknown``.

    A missing, empty or non-string-safe value must never break the WARNING
    that is the detector, so an unrepresentable value is reported as
    ``unknown`` rather than raised or silently dropped (AC1).
    """
    if value is None:
        return UNKNOWN_LOCAL_DISPATCH_IDENTIFIER
    try:
        rendered = str(value).strip()
    except Exception:
        return UNKNOWN_LOCAL_DISPATCH_IDENTIFIER
    return rendered or UNKNOWN_LOCAL_DISPATCH_IDENTIFIER


def _local_dispatch_record_identity(
    record_key=None,
    *,
    record=None,
    session=None,
    endpoint=None,
) -> str:
    """Return the dispatch-record id (``<endpoint>|<session>``) or ``unknown``."""
    if record_key is not None:
        return _dispatch_key_label(record_key)
    if isinstance(record, dict):
        session = session or record.get("session")
        endpoint = endpoint if endpoint is not None else record.get("endpoint")
    if not session:
        return UNKNOWN_LOCAL_DISPATCH_IDENTIFIER
    if endpoint:
        return f"{endpoint}|{session}"
    return _local_dispatch_identifier(session)


def _close_record_lease(record: dict) -> bool:
    """Close a dispatch record's host lease **exactly once**.

    LP-0MX6OTV8W002LW1D AC1/AC2: the lease unit is the *record*, not the
    credit — an acquisition opens one lease (one ``observe_start``) and the
    record's retirement must close it exactly once, whatever path retires it.
    The record carries an explicit marker (``lease_closed``) set inside the
    caller's critical section, so the two call sites cannot double-close:
    the retirement point (:func:`_claim_local_dispatch_credit`) and the
    accumulation point that every other release / reaper / teardown path
    funnels through (:func:`_account_local_dispatch_release`). Whichever runs
    first closes the lease; the other is a no-op, so ``leases_closed`` can
    never outrun ``leases_opened`` (the session-eviction double close).

    ``record`` is the dispatch record being retired. The host is the
    ``client_ip`` its acquisition stamped (LP-0MX3VMF7Z0024SOK AC1); a lease
    with no resolvable identity accounts to ``lease_hosts.UNKNOWN_HOST``
    rather than being dropped or fabricated. ``slot_seconds`` is the lease
    wall-clock duration measured from the record's ``started_at`` (the same
    measure the release history uses); an unusable timestamp passes ``None``
    so the accounting module falls back to its acquisition ring.

    Returns ``True`` when this call closed the lease, ``False`` for a no-op
    (an empty/absent record and an already-closed one included). Fail-open:
    the accounting module never raises, and neither does this helper.
    """
    try:
        if not isinstance(record, dict) or not record:
            # No record in scope (a background release): nothing to attribute,
            # and no phantom live count to close.
            return False
        if record.get("lease_closed"):
            # Already closed at the record's retirement point (or by an
            # earlier release path): closing again would double count.
            return False
        # Mark before observing, so even a re-entrant observation cannot
        # produce a second close.
        record["lease_closed"] = True
        host = record.get("client_ip") or lease_hosts.UNKNOWN_HOST
        try:
            slot_seconds = max(0.0, time.monotonic() - float(record.get("started_at")))
        except (TypeError, ValueError):
            slot_seconds = None
        lease_hosts.observe_release(host, slot_seconds)
        return True
    except Exception:
        return False


def _account_local_dispatch_release(record: dict) -> None:
    """Attribute one released lease's slot-seconds to its acquiring host.

    The single accumulation point for every release / reaper / teardown path
    (called from :func:`_note_local_dispatch_release`). LP-0MX6OTV8W002LW1D
    AC3: the slot-seconds history and the *lease* close share one idempotent
    close (:func:`_close_record_lease`), so a record retired by the completion
    claim — which already closed its lease — is not closed a second time here.
    """
    try:
        _close_record_lease(record)
    except Exception:
        pass


def _note_local_dispatch_release(
    srv,
    session=None,
    *,
    reason=None,
    record=None,
    record_key=None,
    endpoint=None,
    turn=None,
) -> None:
    """Remember one released dispatch for the clamp WARNING (AC1).

    Called next to the existing ``lease_released session=... reason=...`` log
    lines, so the fields are exactly the state a release already has and the
    release paths stay synchronous (no lock, no ``await``). Bounded and
    fail-soft: an unknown field becomes ``unknown`` and a broken server object
    can never turn a release into a failure.
    """
    try:
        record = record if isinstance(record, dict) else {}
        # LP-0MX3VMF7Z0024SOK AC2/AC4: this helper is the single accumulation
        # point — every release / reaper / teardown path calls it exactly once
        # per released lease, so the host's slot-seconds land here and nowhere
        # else (a second ``observe_release`` in a caller would double count).
        # LP-0MX6OTV8W002LW1D AC2/AC3: the *lease* close itself is idempotent
        # per record (``_close_record_lease`` honours the retirement marker),
        # so a record whose lease was already closed when it retired does not
        # close (or count) again here, while every path that retires a record
        # without the claim still closes exactly one lease.
        _account_local_dispatch_release(record)
        entry = {
            "session": _local_dispatch_identifier(
                session or record.get("session")
            ),
            "turn": _local_dispatch_identifier(turn or record.get("turn")),
            "record": _local_dispatch_record_identity(
                record_key,
                record=record,
                session=session,
                endpoint=endpoint,
            ),
            "reason": _local_dispatch_identifier(reason),
            "released_at": time.monotonic(),
        }
        history = getattr(srv, LOCAL_DISPATCH_RELEASE_HISTORY_ATTR, None)
        if not isinstance(history, list):
            history = []
            setattr(srv, LOCAL_DISPATCH_RELEASE_HISTORY_ATTR, history)
        history.append(entry)
        del history[: -LOCAL_DISPATCH_RELEASE_HISTORY_LIMIT]
    except Exception:
        pass


#: The watchdog release reasons that are a *prefill* abort: the sweep cut an
#: accepted dispatch before any client-visible byte was served
#: (LP-0MXBBYHQJ004P07H). A stream that dies with one of these reasons in flight
#: is a proxy policy decision about the prompt, not a llama-server fault. Kept
#: as literals (mirroring ``proxy.admission_events.EVICTION_PREFILL_*``) so this
#: hot module takes no import of the eviction sink.
WATCHDOG_PREFILL_ABORT_REASONS: frozenset[str] = frozenset(
    {
        "prefill_eta_exceeded",
        "prefill_stalled",
        "prefill_max_exceeded",
    }
)

#: The umbrella reason the watchdog eviction event carries when no distinct
#: reason applies (mirrors ``admission_events.EVICTION_NO_PROGRESS_WATCHDOG``).
WATCHDOG_UMBRELLA_REASON = "no_progress_watchdog"

#: How long a recorded watchdog release may attribute a later stream error.
#: The measured release -> ``ReadError`` gap is ~1 ms; generous but bounded so
#: an old release cannot describe a new failure.
WATCHDOG_ABORT_ATTRIBUTION_WINDOW_SECONDS = 10.0


def _watchdog_prefill_abort_reason(
    srv,
    session_id: str | None,
    *,
    endpoint: str | None = None,
    slot_id: int | None = None,
    now: float | None = None,
    window_seconds: float | None = None,
) -> str | None:
    """Return the recent watchdog prefill-abort reason that released this dispatch.

    LP-0MXBBYHQJ004P07H. The watchdog releases an accepted dispatch and closes
    the pinned upstream stream; llama-server then drops the connection and the
    stream loop's next read raises. The stream-error handler asks this helper
    whether that death was a proxy prefill abort -- so it can detour before any
    client-visible content (the retryable 503 the provider chain serves from a
    remote provider) or, after content, name the prefill abort instead of
    blaming llama-server health.

    Two seams are consulted, newest evidence first:

    * the bounded release history (:data:`LOCAL_DISPATCH_RELEASE_HISTORY_ATTR`)
      written next to every ``lease_released`` line carries the distinct
      watchdog verdict (``prefill_eta_exceeded`` / ``prefill_stalled`` /
      ``prefill_max_exceeded``);
    * the abandoned-slot seam (:func:`_abandoned_slot_for`, or the endpoint-wide
      entry when there is no slot identity) proves a watchdog abandonment when
      the history entry has already scrolled out, and the per-session abort
      registry (:mod:`proxy.local_abort_reason`, written at the same
      chokepoint) supplies the distinct verdict.

    Only a recent release for this session attributes: a stale release, another
    session's release, or a release for a non-watchdog reason returns ``None``.
    Never raises.
    """
    if not session_id:
        return None
    try:
        current = time.monotonic() if now is None else float(now)
    except (TypeError, ValueError):
        return None
    try:
        window = (
            WATCHDOG_ABORT_ATTRIBUTION_WINDOW_SECONDS
            if window_seconds is None
            else float(window_seconds)
        )
    except (TypeError, ValueError):
        window = WATCHDOG_ABORT_ATTRIBUTION_WINDOW_SECONDS
    if not math.isfinite(window):
        window = WATCHDOG_ABORT_ATTRIBUTION_WINDOW_SECONDS

    try:
        history = (
            getattr(srv, LOCAL_DISPATCH_RELEASE_HISTORY_ATTR, None)
            if srv is not None
            else None
        )
    except Exception:
        history = None
    if isinstance(history, list):
        for entry in reversed(history):
            if not isinstance(entry, dict):
                continue
            if entry.get("session") != session_id:
                continue
            try:
                age = current - float(entry.get("released_at"))
            except (TypeError, ValueError):
                continue
            if age > window:
                continue
            reason = entry.get("reason")
            return reason if reason in WATCHDOG_PREFILL_ABORT_REASONS else None

    # Fallback: the abandoned-slot annotation proves a watchdog release when
    # the history entry has scrolled out; the per-session abort registry names
    # the distinct verdict.
    try:
        if slot_id is not None and _abandoned_slot_is_real_id(slot_id):
            abandonment = _abandoned_slot_for(slot_id, endpoint=endpoint)
        else:
            abandonment = _abandoned_slot_endpoint_wide(endpoint=endpoint)
    except Exception:
        abandonment = None
    if not isinstance(abandonment, dict):
        return None
    if abandonment.get("session_id") != session_id:
        return None
    abandonment_reason = abandonment.get("reason")
    if abandonment_reason in WATCHDOG_PREFILL_ABORT_REASONS:
        return abandonment_reason
    if abandonment_reason not in (None, WATCHDOG_UMBRELLA_REASON):
        return None
    try:
        from proxy.local_abort_reason import last_local_abort

        reason = last_local_abort(session_id)
    except Exception:
        return None
    return reason if reason in WATCHDOG_PREFILL_ABORT_REASONS else None


def _unique_identifiers(values) -> str:
    """Join distinct identifiers with ``,`` (order preserved, never empty)."""
    seen: list[str] = []
    for value in values:
        rendered = _local_dispatch_identifier(value)
        if rendered == UNKNOWN_LOCAL_DISPATCH_IDENTIFIER:
            continue
        if rendered not in seen:
            seen.append(rendered)
    return ",".join(seen) if seen else UNKNOWN_LOCAL_DISPATCH_IDENTIFIER


def _local_dispatch_recovery_identifying_fields(srv) -> dict:
    """Identifying fields for the ``counter recovered`` WARNING (AC1).

    Read-only, lock-free and bounded: the clamp already holds
    ``local_active_queries_lock`` and tolerates a stale record view, so this
    reads the same snapshot the clamp counts plus the bounded release history.

    * Active dispatch records are named first — they are the live work the
      clamp keeps (one entry per record, capped at
      :data:`LOCAL_DISPATCH_RELEASE_HISTORY_LIMIT`).
    * The release reason comes from the most recent release inside
      :data:`LOCAL_DISPATCH_RELEASE_MAX_AGE_SECONDS`; when no record is active,
      that release also supplies ``session``/``turn``/``record`` (the leaking
      request has just been released, so it is the only identity available).

    Every field degrades to ``unknown`` so the WARNING always fires (AC1).
    """
    fields = {
        "session": UNKNOWN_LOCAL_DISPATCH_IDENTIFIER,
        "turn": UNKNOWN_LOCAL_DISPATCH_IDENTIFIER,
        "record": UNKNOWN_LOCAL_DISPATCH_IDENTIFIER,
        "release_reason": UNKNOWN_LOCAL_DISPATCH_IDENTIFIER,
        "release_age_s": UNKNOWN_LOCAL_DISPATCH_IDENTIFIER,
    }
    active_entries: list[dict] = []
    try:
        records = getattr(srv, "local_dispatch_records", None)
        if isinstance(records, dict):
            for key, record in records.items():
                if not isinstance(record, dict) or not record.get("active"):
                    continue
                active_entries.append(
                    {
                        "session": record.get("session")
                        or _dispatch_key_session_id(key),
                        "turn": record.get("turn"),
                        "record": _local_dispatch_record_identity(key),
                    }
                )
                if len(active_entries) >= LOCAL_DISPATCH_RELEASE_HISTORY_LIMIT:
                    break
    except Exception:
        active_entries = []

    latest_release = None
    release_age = None
    try:
        history = getattr(srv, LOCAL_DISPATCH_RELEASE_HISTORY_ATTR, None)
        now = time.monotonic()
        if isinstance(history, list):
            for candidate in reversed(history):
                if not isinstance(candidate, dict):
                    continue
                try:
                    age = now - float(candidate.get("released_at"))
                except (TypeError, ValueError):
                    continue
                if age > LOCAL_DISPATCH_RELEASE_MAX_AGE_SECONDS:
                    # Older releases are unrelated churn: the leak this tick
                    # repairs was released inside the window or not at all.
                    continue
                latest_release = candidate
                release_age = max(0.0, age)
                break
    except Exception:
        latest_release = None
        release_age = None

    if active_entries:
        fields["session"] = _unique_identifiers(
            entry["session"] for entry in active_entries
        )
        fields["turn"] = _unique_identifiers(
            entry["turn"] for entry in active_entries
        )
        fields["record"] = _unique_identifiers(
            entry["record"] for entry in active_entries
        )
    if latest_release is not None:
        fields["release_reason"] = _local_dispatch_identifier(
            latest_release.get("reason")
        )
        if release_age is not None:
            fields["release_age_s"] = f"{release_age:.1f}"
        if not active_entries:
            fields["session"] = _local_dispatch_identifier(
                latest_release.get("session")
            )
            fields["turn"] = _local_dispatch_identifier(
                latest_release.get("turn")
            )
            fields["record"] = _local_dispatch_identifier(
                latest_release.get("record")
            )
    return fields


# ===================================================================
# Local dispatch-lease occupancy: prune, evidence, divergence
# (LP-0MW0KZTWC004HXQ5)
#
# On 2026-11-03 08:49:31 a dispatch was refused (``local_dispatch_denied
# session=audit-... owner=herdr-... active=1``) while ``/llama/local/status``
# reported ``available_slots=2`` on a 2-slot pool. The line named the owner and
# a count, but not *which* of the lease gate's inputs refused, nor whether
# llama-server agreed there was no capacity — so the refusal could not be
# diagnosed without a repro. These three functions make the occupancy view
# explicit: one prune of stale records (AC1), one shared evidence snapshot
# (AC2) and one divergence verdict (AC3).
# ===================================================================

#: Divergence reasons published on the ``local_occupancy_divergence`` line.
#: Each names a way the refusal contradicts the occupancy evidence at the
#: moment it was taken, so a poll reader can tell a genuinely full pool from a
#: bookkeeping disagreement (LP-0MW0KZTWC004HXQ5 AC3).
LOCAL_OCCUPANCY_DIVERGENCE_LLAMA_FREE_SLOTS = "llama_reports_free_slots"
LOCAL_OCCUPANCY_DIVERGENCE_UNEXPLAINED = "occupancy_unexplained"

#: Aggregate fields :func:`_format_occupancy_evidence` always emits. Exposed
#: so the denial-log contract test asserts the vocabulary rather than a
#: rendered string, and so a future field cannot be added on one side only.
OCCUPANCY_EVIDENCE_FIELDS: tuple[str, ...] = (
    "records_total",
    "records_active",
    "records_unexpired",
    "records_stale",
    "active_counter",
    "max_local",
    "generating",
    "prefill_in_flight",
    "prefill_cap",
    "llama_available_slots",
    "llama_total_slots",
)


def _prune_stale_dispatch_records(srv, now: float) -> list:
    """Delete dispatch records that are inactive *and* past their expiry.

    AC1 (LP-0MW0KZTWC004HXQ5): the occupancy check runs this **before** it
    counts, so a stale record can never block a live dispatch. A record is
    stale only when it is both ``active=False`` (the request finished) and
    past ``expires_at`` (its post-request cooldown elapsed); an ``active``
    record past its expiry is live work whose lease lapsed — the no-progress
    watchdog's concern, never the admission gate's — so it is left alone.

    The freed session-slot assignment is released alongside the record so the
    registry cannot describe a slot the gate has already forgotten, and the
    pruned record's ``local_prefill_in_flight`` marker is popped through
    :func:`_pop_prefill_marker` — **every record deletion pops the marker**
    (LP-0MWL5KLN1003E990), so an orphan can never deny local dispatches while
    llama-server reports free slots.

    Returns the keys removed (for diagnostics/tests).
    """
    removed: list = []
    records = getattr(srv, "local_dispatch_records", None)
    if not records:
        return removed
    for existing_key, record in list(records.items()):
        if not isinstance(record, dict):
            continue
        if record.get("active"):
            continue
        try:
            expires_at = float(record.get("expires_at", 0) or 0)
        except (TypeError, ValueError):
            expires_at = 0.0
        if expires_at > now:
            continue
        del records[existing_key]
        removed.append(existing_key)
        try:
            from proxy.session import _free_slot_assignment

            _free_slot_assignment(_dispatch_key_session_id(existing_key))
        except Exception:
            pass
        # AC (LP-0MWL5KLN1003E990): the pruned record's prefill marker is
        # popped alongside the record and slot assignment, so no orphaned
        # marker can survive the deletion and deny every later local dispatch.
        _pop_prefill_marker(srv, _dispatch_key_session_id(existing_key))
    return removed


def _dispatch_key_label(key) -> str:
    """Render a dispatch-lease key as ``<endpoint>|<session>`` (or session)."""
    if isinstance(key, tuple) and len(key) == 2:
        return f"{key[0]}|{key[1]}"
    return str(key)


async def _local_dispatch_occupancy_evidence(srv, max_local: int | None = None) -> dict:
    """Snapshot every input the local dispatch-lease gate refuses on.

    AC2 (LP-0MW0KZTWC004HXQ5): the ``local_dispatch_denied`` line carries this
    snapshot, so a refusal is diagnosable from the log alone — record keys with
    their ``active``/expiry state, the ``local_active_queries`` counter,
    ``max_local``, the generating-only and prefill-in-flight counts with the
    effective prefill cap, and llama-server's last known slot counts (which
    makes an AC3 divergence visible on the same line).

    ``prefill_in_flight`` is the **liveness-filtered** count (the same count
    the gate prices, LP-0MWL5KL0J006ZVDG), not the raw marker count: an orphaned
    marker must never appear here as an in-flight prefill, or a denial line
    could contradict itself (``records_total=0`` with ``prefill_in_flight>0``)
    while llama-server reports free slots.

    Read-only: it takes ``local_dispatch_records_lock`` only to snapshot the
    registry, never mutates it, and never prunes (AC1's prune belongs to the
    admission path, not to diagnostics). Best-effort throughout — every field
    degrades to ``None`` rather than raising on a legacy/partial server object.
    """
    evidence: dict = {field: None for field in OCCUPANCY_EVIDENCE_FIELDS}
    evidence["records"] = []
    evidence["max_local"] = max_local
    now = time.monotonic()

    snapshot: list = []
    try:
        lock = getattr(srv, "local_dispatch_records_lock", None)
        records = getattr(srv, "local_dispatch_records", None) or {}
        if lock is not None:
            async with lock:
                snapshot = list(records.items())
        else:
            snapshot = list(records.items())
    except Exception:
        snapshot = []

    rendered: list[dict] = []
    for key, record in snapshot:
        if not isinstance(record, dict):
            continue
        active = bool(record.get("active"))
        try:
            expires_at = float(record.get("expires_at", 0) or 0)
        except (TypeError, ValueError):
            expires_at = 0.0
        try:
            started_at = float(record.get("started_at", now) or now)
        except (TypeError, ValueError):
            started_at = now
        rendered.append(
            {
                "key": _dispatch_key_label(key),
                "session": _dispatch_key_session_id(key),
                "endpoint": key[0] if isinstance(key, tuple) else "",
                "active": active,
                "expired": expires_at <= now,
                "expires_in_s": round(max(0.0, expires_at - now), 1),
                "age_s": round(max(0.0, now - started_at), 1),
            }
        )
    evidence["records"] = rendered
    evidence["records_total"] = len(rendered)
    evidence["records_active"] = sum(1 for r in rendered if r["active"])
    evidence["records_unexpired"] = sum(1 for r in rendered if not r["expired"])
    evidence["records_stale"] = sum(
        1 for r in rendered if not r["active"] and r["expired"]
    )
    try:
        evidence["active_counter"] = int(getattr(srv, "local_active_queries", 0) or 0)
    except (TypeError, ValueError):
        evidence["active_counter"] = 0
    evidence["generating"] = _get_generating_only_count(srv)
    # LP-0MWL5KL0J006ZVDG: report the count the gate itself prices (the
    # liveness-filtered count), so a ``local_dispatch_denied`` line can never
    # carry ``records_total=0`` with ``prefill_in_flight>0`` while llama-server
    # reports free slots. The field name and line shape are unchanged; the raw
    # ``_get_prefill_in_flight_count`` stays exported for observability and
    # back-compat.
    evidence["prefill_in_flight"] = _get_live_prefill_in_flight_count(srv)
    try:
        evidence["prefill_cap"] = _effective_prefill_cap(
            _server_config_of(srv), max_local or 1
        )
    except Exception:
        evidence["prefill_cap"] = None
    try:
        from proxy.observability import last_known_slot_counts

        known = last_known_slot_counts()
    except Exception:
        known = None
    if known is not None:
        try:
            evidence["llama_available_slots"], evidence["llama_total_slots"] = (
                int(known[0]),
                int(known[1]),
            )
        except (TypeError, ValueError, IndexError):
            pass
    return evidence


def _format_occupancy_evidence(evidence: dict) -> str:
    """Render occupancy evidence as a single ``key=value`` log-line suffix.

    The aggregate fields always appear (``None`` when unavailable) so a reader
    can tell "no data" from "zero", and the per-record detail follows as
    ``records=<key>:<active|idle>:<expires_in=Ns|expired>,...`` (``records=none``
    when the registry is empty).
    """
    parts = [f"{field}={evidence.get(field)}" for field in OCCUPANCY_EVIDENCE_FIELDS]
    tokens: list[str] = []
    for record in evidence.get("records") or []:
        token = f"{record.get('key')}:{'active' if record.get('active') else 'idle'}"
        if record.get("expired"):
            token += ":expired"
        else:
            token += f":expires_in={record.get('expires_in_s')}"
        tokens.append(token)
    parts.append("records=" + (",".join(tokens) if tokens else "none"))
    return " ".join(parts)


def _occupancy_divergence_reason(evidence: dict) -> str | None:
    """Name why a refusal contradicts the occupancy evidence, or ``None``.

    AC3 (LP-0MW0KZTWC004HXQ5): a divergence is logged rather than left for a
    poll reader to notice. Two shapes are recognised, in order:

    - ``llama_reports_free_slots`` — llama-server's last known slot counts say
      a slot is free while the lease gate refused. This is the 2026-11-03
      08:49:31 shape (``available_slots=2``, two-slot pool, dispatch denied).
    - ``occupancy_unexplained`` — the refusal cannot be reproduced from any
      gate input in the snapshot (generating, prefill and unexpired-record
      counts are all below their caps), so something outside the evidence
      decided it.

    ``None`` means the evidence explains the refusal truthfully, which is the
    overwhelmingly common case (a genuinely full pool). Never infers a
    divergence from missing data: an absent llama count is not a disagreement.
    """
    available = evidence.get("llama_available_slots")
    if isinstance(available, int) and available > 0:
        return LOCAL_OCCUPANCY_DIVERGENCE_LLAMA_FREE_SLOTS

    def _int_or_zero(value) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    max_local = evidence.get("max_local")
    if not isinstance(max_local, int) or max_local <= 0:
        return None
    prefill_cap = evidence.get("prefill_cap")
    if not isinstance(prefill_cap, int) or prefill_cap <= 0:
        return None
    if (
        _int_or_zero(evidence.get("generating")) < max_local
        and _int_or_zero(evidence.get("prefill_in_flight")) < prefill_cap
        and _int_or_zero(evidence.get("records_unexpired")) < max_local
    ):
        return LOCAL_OCCUPANCY_DIVERGENCE_UNEXPLAINED
    return None


async def _recover_stuck_global_active_queries(srv) -> None:
    """Detect and reset a stuck ``active_queries`` counter.

    If ``active_queries > 0`` but there is no evidence of in-flight
    work — ``local_active_queries == 0`` and no active dispatch
    records — the global counter is likely stuck (e.g., an abandoned
    stream whose decrement path never ran). Resets to 0 and logs a
    WARNING-level message.

    Mirrors ``_recover_stuck_local_active_queries`` and is designed to
    be called from ``_dispatch_cleanup_loop`` (server.py) right after
    the local recovery, providing a periodic in-process self-recovery
    mechanism (no proxy restart required).

    Rationale for the no-active-work check: the global counter is only
    incremented on the main routing path (router.py), which always
    increments ``local_active_queries`` as well — either via
    ``_try_acquire_local_dispatch`` for explicit sessions or via
    ``_increment_local_active_queries`` for anonymous ones. Remote
    concurrency-limit fallback never touches the global counter.
    Therefore a positive ``active_queries`` with no local activity
    means the counter leaked and can be safely reset.

    In legacy mode (no ``local_dispatch_records`` attribute) the only
    remaining signal is the local counter: if it is 0 and the global
    counter is positive, the global counter leaked.
    """
    try:
        records = getattr(srv, "local_dispatch_records", None)
        if records is not None:
            async with srv.local_active_queries_lock:
                has_active = any(
                    r.get("active", False) for r in records.values()
                )
            if has_active:
                # Legitimate in-flight local work — keep the counter.
                return

        async with srv.local_active_queries_lock:
            local_active = int(getattr(srv, "local_active_queries", 0) or 0)
        if local_active > 0:
            # Local requests in flight — keep the global counter.
            return

        async with srv.active_queries_lock:
            if srv.active_queries > 0:
                prev = srv.active_queries
                srv.active_queries = 0
                try:
                    srv.logger.warning(
                        "active_queries counter recovered: "
                        "reset from %d to 0 (no active dispatch "
                        "records or local queries in flight)",
                        prev,
                    )
                except Exception:
                    pass
    except Exception:
        pass


# ===================================================================
# Header normalization helpers
# ===================================================================

# Upstream response headers that MUST NOT be forwarded to downstream clients.
# These are either set automatically by uvicorn/Starlette (date, server),
# are hop-by-hop (connection), or are incorrect after httpx auto-decompression
# (content-encoding). Forwarding them causes duplicate headers, violated RFCs,
# or downstream decompression failures.
_OUTGOING_STRIPPED_HEADERS = {
    "content-encoding",
    "date",
    "server",
    "connection",
}


def _normalize_outgoing_headers(
    headers: dict, buffered: bool = False
) -> dict:
    """Normalize outgoing response headers.

    Strips upstream headers that should not be forwarded to the downstream
    client:

    - ``content-encoding`` — httpx auto-decompresses upstream bodies;
      forwarding the encoding header causes downstream clients to attempt
      double-decompression and fail.
    - ``date``, ``server`` — uvicorn/Starlette set these automatically;
      forwarding them creates duplicate RFC-violating headers.
    - ``connection`` — hop-by-hop header managed by the HTTP stack.
    - ``transfer-encoding`` — removed in the buffered path (the framework
      computes Content-Length for the new buffered body; forwarding TE as
      well produces conflicting framing headers, LP-0MY6UEPEH00095S7).
    - ``content-length`` — removed when ``transfer-encoding`` is present
      (for streaming), or together with a stripped ``transfer-encoding`` in
      the buffered path (a TE-framed upstream length is untrustworthy).
    """
    result = dict(headers)

    # Always strip headers that uvicorn/Starlette set or that are incorrect
    # after httpx processing
    for k in list(result.keys()):
        if k.lower() in _OUTGOING_STRIPPED_HEADERS:
            del result[k]

    has_te = any(k.lower() == "transfer-encoding" for k in result)
    if buffered:
        # We're returning a buffered body; ensure Transfer-Encoding is not
        # forwarded — Starlette's Response supplies Content-Length itself, so
        # keeping TE would emit both framing headers at once.
        if has_te:
            for k in list(result.keys()):
                if k.lower() in ("transfer-encoding", "content-length"):
                    del result[k]
    else:
        # For streaming, remove content-length if TE is present
        if has_te:
            for k in list(result.keys()):
                if k.lower() == "content-length":
                    del result[k]
    return result


# ===================================================================
# Session handling helper
# ===================================================================


def _evaluate_session_compaction(
    srv,
    session_id: str,
    session_messages: list,
    mode: str,
    summarizer=None,
    estimate_tokens=None,
    churn_collector=None,
    logger_obj=None,
) -> dict:
    """Prompt-assembly-time compaction decision for a session (integration).

    Parent LP-0MTCWE8NG003P0SD: proactive session compaction at
    prompt-assembly / session-persistence time. Wires the pure decision
    (``decide_session_compaction``) to the router's session machinery:

    - Warn-only dry-run (default, AC8 gate not passed): returns
      ``applied=False`` and the ORIGINAL list — the persistence layer
      stores exactly what it would have stored before. Advisory log +
      churn only.
    - Live (opt-in ``compaction_dry_run: false``): when the session
      exceeds the trigger and is compactable, returns ``applied=True``
      with the COMPACTED history for the caller to persist; the slot/KV
      is invalidated by the caller so the next request re-prefills
      cleanly from the compacted history.
    - ``remote_with_guidance``: returns ``applied=False`` and the reason;
      the dispatcher must route remote with guidance rather than dispatch
      local near-full-slot.

    Fail-open: any exception falls back to the untouched plan (original
    messages, ``applied=False``) and logs a warning — compaction must
    never break dispatch.

    Args:
        srv: Server object (config at ``srv.config``).
        session_id: The session being assembled.
        session_messages: The full session message list.
        mode: "fast" or "cheap" compaction-budget key (derived from the
            request's effective priority by the caller — ``low`` → "cheap",
            otherwise "fast"; LP-0MVDT94F0003VHUA AC6).
        summarizer: Production summarizer callable (see compaction module).
        estimate_tokens: Production routing estimator.

    Returns:
        The ``decide_session_compaction`` result (always includes
        ``messages``, ``applied``, ``dry_run``).
    """
    try:
        from proxy.compaction import decide_session_compaction

        server_config = getattr(srv, "config", {}).get("server", {})
        return decide_session_compaction(
            session_messages,
            server_config,
            mode,
            summarizer=summarizer,
            estimate_tokens=estimate_tokens,
            session_id=session_id or "",
            churn_collector=churn_collector,
            logger_obj=logger_obj,
        )
    except Exception:
        getattr(getattr(srv, "logger", None), "warning", lambda *a, **k: None)(
            "Session compaction evaluation failed; dispatching untouched "
            "(session=%s)",
            (session_id or "")[:8],
            exc_info=True,
        )
        return {
            "action": "noop",
            "applied": False,
            "dry_run": True,
            "messages": session_messages,
            "reason": "evaluation_failed",
        }


async def evaluate_and_apply_compaction(
    srv,
    result: dict,
    body_json: dict,
    server_config: dict,
    *,
    session=None,
    session_messages: list | None = None,
    summarizer=None,
    estimate_tokens=None,
    mode: str | None = None,
) -> dict:
    """Evaluate session compaction and apply the decision to ``result``.

    Shared by the local-dispatch path (``_handle_session``) and the router
    bypass path (``_proxy_with_fallback_cycle``) so an oversized session is
    always evaluated for compaction — including sessions the router skips
    for local dispatch on size grounds (LP-0MU5ARWSP001BYYB).

    On a live compact the helper mutates ``body_json`` in place to the
    compacted history and sets the same ``result`` keys the inline
    ``_handle_session`` block did: ``body_override``, ``compaction_applied``,
    ``compaction_estimated_before``, ``compaction_reason``,
    ``compaction_summary_text``, ``compaction_turns_summarized``,
    ``compaction_recent_turns_kept``. On live ``remote_with_guidance`` it
    sets ``result["compaction_remote_with_guidance"]``.

    Idempotent: ``result["compaction_evaluated"]`` gates a second call in the
    same request cycle so compaction never runs twice.

    Fail-open: an exception is logged and leaves dispatch unchanged, exactly
    like the inline block.

    Args:
        srv: Server object (config at ``srv.config``; session manager at
            ``srv.session_manager``; logger at ``srv.logger``).
        result: Per-request session result dict (mutated in place).
        body_json: Parsed request body (mutated in place on live compact).
        server_config: The ``server`` config mapping.
        session: Optional session object exposing ``.messages``.
        session_messages: Optional explicit stored history, used when
            ``session`` is not available.
        summarizer / estimate_tokens: Optional injectable production
            callables (tests); built from config when omitted.
        mode: Optional "fast"/"cheap" compaction-budget override; defaults
            to "fast" (the unified profile, LP-0MVDT94F0003VHUA AC6).

    Returns:
        Outcome dict: ``evaluated``, ``action``, ``applied``, ``dry_run``,
        ``estimated_before``, ``estimated_after``, ``reason``, and
        ``messages`` (compacted messages when applied, else ``None``).
    """
    outcome: dict[str, Any] = {
        "evaluated": False,
        "action": "noop",
        "applied": False,
        "dry_run": True,
        "estimated_before": 0,
        "estimated_after": 0,
        "reason": None,
        "messages": None,
    }

    # Idempotent gating — compaction already evaluated this cycle.
    if result.get("compaction_evaluated"):
        outcome["reason"] = "already_evaluated"
        return outcome

    try:
        from proxy.compaction_summarizer import build_compact_summarizer
        from proxy.provider import (
            _estimate_prompt_tokens_for_routing,
            _get_tokenizer_for_model,
        )

        # Build the production summarizer + token estimator once per request
        # so decide_session_compaction has real capabilities rather than the
        # always-None defaults that caused the compaction hang
        # (LP-0MTPK77WG009A4VH). build_compact_summarizer uses the
        # remote-only ``models.compact`` chain (Muse -> DeepSeek) so summaries
        # never contend with the local GPU slots; it falls back to the local
        # summarizer when ``models.compact`` is absent (LP-0MTT0O74N009E7N2).
        _llama_port = server_config.get("llama_server_port", 8080)
        _top_cfg = getattr(srv, "config", None)
        if not isinstance(_top_cfg, dict):
            _top_cfg = {"server": dict(server_config)}
        if summarizer is None:
            summarizer = build_compact_summarizer(
                _top_cfg,
                llama_port=_llama_port,
            )

        # Resolve the native tokenizer for the model so the compaction
        # trigger uses the same tokenizer + multiplier as routing
        # (LP-0MU5A84YU003YOTY).
        _model_name = body_json.get("model") if isinstance(body_json, dict) else None
        _model_config: dict = {}
        if _model_name:
            try:
                from proxy.lifecycle import get_model_config

                _model_config = get_model_config(_model_name) or {}
            except Exception:
                _model_config = {}
        _model_config = _model_config or {}
        if estimate_tokens is None:
            _tokenizer, _tok_multiplier = _get_tokenizer_for_model(
                _model_config, server_config
            )

            # The summarizer timeout resolves inside build_local_summarizer
            # from config (``compaction_summarizer_timeout``, default 600 s —
            # ``_DEFAULT_SUMMARIZER_TIMEOUT_SECONDS``): a 30 s timeout could
            # not wait for the single local slot to free up while a long
            # generating request held it, so every compaction failed
            # (summarizer_failed/timeout) and the session was routed remote
            # with guidance, stalling until the 900 s upstream timeout. 600 s
            # exceeds the observed worst-case stall (max
            # dispatch_first_byte_ms 713 s). See LP-0MU1RXEY10075TUU.
            def estimate_tokens(msgs):
                return _estimate_prompt_tokens_for_routing(
                    {"messages": msgs}, tokenizer=_tokenizer
                )

        # The full history this request produces: the persistent session
        # history PLUS this request's new turn(s). Compaction must operate on
        # this produced history — evaluating only the stored history would
        # drop the current turn from the compacted dispatch body
        # (LP-0MTVXP7DG00613ZB AC2).
        _stored_messages = getattr(session, "messages", None)
        if _stored_messages is None:
            _stored_messages = session_messages
        _delta_for_compaction = result.get("delta_messages")
        if result.get("is_delta_request") and _delta_for_compaction:
            _pre_compaction_messages = list(_stored_messages or []) + list(
                _delta_for_compaction
            )
        else:
            _pre_compaction_messages = list(
                (body_json.get("messages") if isinstance(body_json, dict) else None)
                or _stored_messages
                or []
            )

        _session_id = result.get("session_id") or ""
        # Compaction budget selection (LP-0MVDT94F0003VHUA AC6): the retired
        # mode axis is replaced by the request's effective priority — ``low``
        # uses the conservative (cheap) budget, everything else the fast
        # budget. Callers may still pass an explicit value; without a
        # request object the medium (default) priority applies → fast budget.
        if mode is None:
            _mode = "fast"
        else:
            _mode = mode

        # Mark evaluated BEFORE the await so a re-entrant call short-circuits.
        result["compaction_evaluated"] = True

        # The summarizer call blocks on the local llama-server slot (up to
        # ``compaction_summarizer_timeout``, default 600 s on a 1-slot backend
        # where a long generating request holds the slot). Run the whole
        # evaluation in a worker thread so the event loop keeps serving other
        # requests (notably the streaming request whose slot we are waiting
        # on) instead of freezing for the whole wait (LP-0MU1RXEY10075TUU).
        _compaction = await asyncio.to_thread(
            _evaluate_session_compaction,
            srv,
            _session_id,
            _pre_compaction_messages,
            _mode,
            summarizer=summarizer,
            estimate_tokens=estimate_tokens,
        )

        outcome["action"] = _compaction.get("action", "noop")
        outcome["applied"] = bool(_compaction.get("applied"))
        outcome["dry_run"] = bool(_compaction.get("dry_run", True))
        outcome["estimated_before"] = int(
            _compaction.get("estimated_before", 0) or 0
        )
        outcome["estimated_after"] = int(
            _compaction.get("estimated_after", 0) or 0
        )
        outcome["reason"] = _compaction.get("reason")
        outcome["evaluated"] = True

        if (
            _compaction.get("action") == "compact"
            and _compaction.get("applied")
            and not _compaction.get("dry_run")
        ):
            # Live: dispatch the compacted history as a full prompt (its
            # prefix no longer matches the client's history).
            body_json["messages"] = list(_compaction["messages"])
            body_json["cache_prompt"] = True
            body_json["session_id"] = _session_id
            result["body_override"] = json.dumps(body_json).encode("utf-8")
            result["is_delta_request"] = False
            result["delta_messages"] = None
            result["compaction_applied"] = True
            result["compaction_estimated_before"] = outcome["estimated_before"]
            result["compaction_reason"] = _compaction.get("reason")
            # LP-0MTYGZ1DI0004QP8: surface the compaction decision so
            # proxy_to_local can emit the X-Compaction-* bridge headers.
            # Set only on the live-applied path (AC6).
            result["compaction_summary_text"] = _compaction.get("summary_text")
            result["compaction_turns_summarized"] = int(
                _compaction.get("turns_summarized", 0) or 0
            )
            result["compaction_recent_turns_kept"] = int(
                _compaction.get("recent_turns_kept", 0) or 0
            )
            outcome["messages"] = list(_compaction["messages"])
            _logger = getattr(srv, "logger", None)
            if _logger is not None:
                from proxy.compaction import _budget_to_priority

                _logger.info(
                    "session_compaction applied session=%s priority=%s "
                    "est_before=%d est_after=%d",
                    str(_session_id)[:8],
                    _budget_to_priority(_compaction.get("mode")),
                    outcome["estimated_before"],
                    outcome["estimated_after"],
                )
            # After compaction, update the session's message history so
            # downstream token estimates (e.g. routing_estimate_session)
            # reflect the compacted count, not the pre-compaction value, and
            # record the client/base anchors the next request needs to heal
            # the sync break (AC2).
            try:
                if _session_id:
                    await srv.session_manager.update_messages(
                        _session_id,
                        list(_compaction["messages"]),
                    )
                    await srv.session_manager.mark_compacted(
                        _session_id,
                        len(_pre_compaction_messages),
                        len(_compaction["messages"]),
                    )
            except Exception:
                pass  # non-fatal: routing estimate still uses body messages
        elif (
            _compaction.get("action") == "remote_with_guidance"
            and not _compaction.get("dry_run")
        ):
            # Never dispatch local near-full-slot when the session cannot be
            # compacted; the dispatcher must escalate remote WITH guidance.
            result["compaction_remote_with_guidance"] = True
            result["compaction_estimated_before"] = outcome["estimated_before"]
            result["compaction_reason"] = _compaction.get("reason")
    except Exception:
        # Fail-open: record that evaluation was attempted (so it is not
        # retried this cycle) and leave dispatch unchanged.
        result["compaction_evaluated"] = True
        outcome["evaluated"] = True
        outcome["reason"] = "evaluation_failed"
        _logger = getattr(srv, "logger", None)
        if _logger is not None:
            _logger.warning(
                "Compaction evaluation failed; continuing unchanged "
                "(session=%s)",
                str(result.get("session_id") or "")[:8],
                exc_info=True,
            )

    return outcome


def _apply_post_compaction_heal(
    srv,
    session,
    body_json: dict,
) -> list | None:
    """Heal a post-compaction client/session sync break (AC2).

    Thin, fail-open wrapper around
    :func:`proxy.session_manager.compute_post_compaction_delta`: returns the
    healed delta when the incoming history still aligns with the stored
    compacted base, otherwise ``None`` so the caller keeps the existing
    ``history_mismatch`` invalidation behavior.
    """
    try:
        from proxy.session_manager import compute_post_compaction_delta

        incoming = body_json.get("messages", []) if isinstance(body_json, dict) else []
        return compute_post_compaction_delta(session, incoming)
    except Exception:
        srv.logger.debug("Post-compaction heal evaluation failed", exc_info=True)
        return None


async def _handle_session(
    srv,
    body_json: dict,
    server_config: dict,
    request_headers,
) -> dict:
    """Handle session resolution and delta calculation.

    Returns a dict with session_id, session_created, is_delta_request,
    session_fallback_reason, delta_messages, and updated body_json/body.
    """
    from proxy.session import (
        _build_slot_context,
        _classify_delta_routing,
        _invalidate_session_and_slot,
        _log_session_header_resolution,
        _record_delta_payload_bytes,
        _record_restore_fallback,
        _resolve_session_id_header,
    )

    result = {
        "session_id": None,
        "session_id_header": None,
        "session_created": False,
        "is_delta_request": False,
        "session_fallback_reason": None,
        "delta_messages": None,
        "body_json": body_json,
        "body_override": None,
        "original_message_count": 0,
        "session_explicit": False,
    }

    session_id_header, session_header_source = _resolve_session_id_header(
        request_headers
    )
    result["session_id_header"] = session_id_header
    result["session_explicit"] = session_id_header is not None

    if isinstance(body_json, dict) and "messages" in body_json:
        result["original_message_count"] = len(body_json["messages"])
        _log_session_header_resolution(session_id_header, session_header_source)

        try:
            session, session_created = await srv.session_manager.get_or_create(
                session_id_header
            )
            result["session_id"] = session.session_id
            result["session_created"] = session_created

            if not session_created and session.message_count > 0:
                delta_messages, history_matches = srv.session_manager.compute_delta(
                    session.messages, body_json["messages"]
                )
                is_delta_request, session_fallback_reason = _classify_delta_routing(
                    history_matches=history_matches,
                    delta_message_count=len(delta_messages),
                    restore_confirmed=bool(session.restore_confirmed),
                    require_restore_signal=bool(
                        server_config.get("session_require_restore_signal", False)
                    ),
                    force_full_prompt=_should_force_full_prompt_from_config(
                        body_json, server_config
                    ),
                )
                result["is_delta_request"] = is_delta_request
                result["session_fallback_reason"] = session_fallback_reason
                result["delta_messages"] = delta_messages

                if is_delta_request:
                    body_json["messages"] = list(delta_messages)
                    try:
                        _record_delta_payload_bytes(
                            len(
                                json.dumps(
                                    delta_messages,
                                    separators=(",", ":"),
                                    ensure_ascii=False,
                                ).encode("utf-8")
                            )
                        )
                    except Exception:
                        pass
                    srv.logger.info(
                        f"Session {result['session_id'][:8]}... strict restore confirmed; "
                        f"forwarding delta ({len(delta_messages)} new messages)"
                    )
                else:
                    if session_fallback_reason == "history_mismatch":
                        # Post-compaction resync (LP-0MTVXP7DG00613ZB AC2):
                        # a live compaction leaves the client holding its
                        # pre-compaction history. When the stored compacted
                        # recent turns + appended messages still align with
                        # the incoming history, accept the new tail as a
                        # delta against the compacted base instead of
                        # invalidating the session (which would undo the
                        # compaction and drop the KV cache).
                        _healed = _apply_post_compaction_heal(
                            srv, session, body_json
                        )
                        if _healed is not None:
                            delta_messages = _healed
                            result["delta_messages"] = _healed
                            result["is_delta_request"] = True
                            result["session_fallback_reason"] = None
                            session_fallback_reason = None
                            body_json["messages"] = list(_healed)
                            try:
                                _record_delta_payload_bytes(
                                    len(
                                        json.dumps(
                                            _healed,
                                            separators=(",", ":"),
                                            ensure_ascii=False,
                                        ).encode("utf-8")
                                    )
                                )
                            except Exception:
                                pass
                            srv.logger.info(
                                "post_compaction_resync session=%s delta_messages=%d",
                                result["session_id"][:8],
                                len(_healed),
                            )
                    if session_fallback_reason == "history_mismatch":
                        from proxy.session import _build_slot_context, _invalidate_session_and_slot
                        _, slot_filename, _ = _build_slot_context(
                            server_config, result["session_id"]
                        )
                        await _invalidate_session_and_slot(
                            result["session_id"],
                            "history_mismatch",
                            slot_filename,
                        )
                        session, session_created = await srv.session_manager.get_or_create(
                            result["session_id"]
                        )
                        result["session_created"] = session_created
                    if session_fallback_reason:
                        _record_restore_fallback(session_fallback_reason)
                    srv.logger.info(
                        f"Session {result['session_id'][:8]}... history match={history_matches} "
                        f"delta_messages={len(delta_messages)} using full prompt "
                        f"reason={session_fallback_reason or 'none'}"
                    )
            elif session_created:
                result["session_fallback_reason"] = "no_existing_history"

            # Proactive session compaction at prompt-assembly time
            # (LP-0MTCWE8NG003P0SD / LP-0MTGBQ01A000ZFT9 wiring). Evaluates
            # the persistent history this request produces. Warn-only
            # dry-run (default, AC8 gate pending) logs advisories only —
            # zero dispatch change. Opt-in live enforcement rewrites the
            # dispatch body to the compacted full history and marks the
            # request full-prompt so forward + persistence stay consistent.
            #
            # Extracted into the shared ``evaluate_and_apply_compaction``
            # helper (LP-0MU5IBXD4000POV0) so the router bypass path can run
            # the same evaluation for oversized sessions it would otherwise
            # skip entirely (LP-0MU5ARWSP001BYYB).
            await evaluate_and_apply_compaction(
                srv,
                result,
                body_json,
                server_config,
                session=session,
            )

            # Add session_id and cache_prompt to request body for llama-server
            body_json["cache_prompt"] = True
            body_json["session_id"] = result["session_id"]
            result["body_override"] = json.dumps(body_json).encode("utf-8")
        except Exception:
            srv.logger.warning(
                "Session handling failed, falling back to full history",
                exc_info=True,
            )
            result["session_id"] = None
            result["is_delta_request"] = False
            result["session_fallback_reason"] = "session_handling_error"
    else:
        result["session_id"] = None

    return result


def _should_force_full_prompt_from_config(
    body_json: dict, server_config: dict
) -> bool:
    """Determine if a full prompt should be forced based on config."""
    # Simplified version of lifecycle._should_force_full_prompt
    try:
        model_name = body_json.get("model") if body_json else None
        if model_name:
            from proxy.lifecycle import get_model_config
            cfg = get_model_config(model_name)
            if cfg:
                return bool(cfg.get("force_full_prompt", False))
    except Exception:
        pass
    return bool(server_config.get("force_full_prompts", False))


# ===================================================================
# Token accounting helpers
# ===================================================================

def _estimate_tokens_sent(
    body: bytes, body_json: dict, model_name: str | None
) -> dict:
    """Estimate tokens sent in the request body, broken down by category.

    Returns a dict with keys ``user``, ``assistant``, ``tool``, ``system``
    mapping to integer token counts for each message role.

    Category mapping:
    - **User messages**: tokens in ``role: "user"`` message content
    - **Agent responses**: tokens in ``role: "assistant"`` message content
    - **Tool Calls**: tokens in ``role: "tool"`` message content +
      tool_use content blocks within assistant messages + ``tools`` array
      definitions
    - **System Prompt**: tokens in the ``system`` field or
      ``role: "system"`` message content

    Falls back to the ``user`` category for non-message formats
    (e.g. raw ``/v1/completions`` input).
    """
    from proxy.utils import count_text_tokens

    result = {"user": 0, "assistant": 0, "tool": 0, "system": 0}

    try:
        if isinstance(body_json, dict) and "messages" in body_json:
            messages = body_json.get("messages", [])
            # First pass: count content tokens per role
            for m in messages:
                role = m.get("role", "")
                content = str(m.get("content", ""))
                tokens = count_text_tokens(content, model_name)
                if role == "user":
                    result["user"] += tokens
                elif role == "assistant":
                    result["assistant"] += tokens
                elif role == "tool":
                    result["tool"] += tokens
                elif role == "system":
                    result["system"] += tokens
                else:
                    # Unknown role — attribute to user as fallback
                    result["user"] += tokens

            # Second pass: count tool_calls embedded in assistant messages
            for m in messages:
                if m.get("role") == "assistant":
                    tool_calls = m.get("tool_calls")
                    if isinstance(tool_calls, list):
                        for tc in tool_calls:
                            func = tc.get("function", {})
                            args_str = func.get("arguments", "")
                            if args_str:
                                result["tool"] += count_text_tokens(
                                    str(args_str), model_name
                                )
                            name_str = func.get("name", "")
                            if name_str:
                                result["tool"] += count_text_tokens(
                                    str(name_str), model_name
                                )

            # Count tools array definitions
            tools = body_json.get("tools")
            if tools:
                import json as _json
                result["tool"] += count_text_tokens(
                    _json.dumps(tools, separators=(",", ":"), ensure_ascii=False),
                    model_name,
                )

        elif isinstance(body_json, dict) and "input" in body_json:
            inp = body_json["input"]
            if isinstance(inp, list):
                for it in inp:
                    result["user"] += count_text_tokens(str(it), model_name)
            else:
                result["user"] += count_text_tokens(str(inp), model_name)
        else:
            result["user"] += count_text_tokens(
                body.decode("utf-8", errors="replace"), model_name
            )
    except Exception:
        result = {"user": 0, "assistant": 0, "tool": 0, "system": 0}
    return result


async def _schedule_token_increment(
    key: str, tokens: Any
) -> None:
    """Schedule a token increment in the running event loop.

    Accepts either:
    - A ``dict`` with per-category keys (``user``, ``assistant``, ``tool``,
      ``system``) for the new per-category breakdown.
    - An ``int`` for backward compatibility with existing callers and tests.

    When a dict is provided, both the category-prefixed keys
    (``sent:<category>:<key>``) and the flat total key (``sent:<key>``)
    are incremented.
    """
    from proxy.observability import _increment_tokens

    try:
        loop = asyncio.get_running_loop()
        if isinstance(tokens, dict):
            total = 0
            for category, count in tokens.items():
                if count > 0:
                    total += count
                    loop.create_task(
                        _increment_tokens("sent", f"{category}:{key}", count)
                    )
            if total > 0:
                loop.create_task(_increment_tokens("sent", key, total))
        else:
            # Legacy int path
            loop.create_task(_increment_tokens("sent", key, int(tokens)))
    except RuntimeError:
        if isinstance(tokens, dict):
            total = 0
            for category, count in tokens.items():
                if count > 0:
                    total += count
                    asyncio.run(
                        _increment_tokens("sent", f"{category}:{key}", count)
                    )
            if total > 0:
                asyncio.run(_increment_tokens("sent", key, total))
        else:
            asyncio.run(_increment_tokens("sent", key, int(tokens)))
    except Exception:
        pass


async def _schedule_recv_token_increment(
    key: str, tokens: int
) -> None:
    """Schedule a received token increment.

    Stores both the flat recv key (``recv:<key>``) for backward
    compatibility and the category-prefixed key
    (``recv:response:<key>``) for the per-category breakdown.
    """
    from proxy.observability import _increment_tokens

    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_increment_tokens("recv", key, tokens))
        loop.create_task(
            _increment_tokens("recv", f"response:{key}", tokens)
        )
    except RuntimeError:
        asyncio.run(_increment_tokens("recv", key, tokens))
        asyncio.run(
            _increment_tokens("recv", f"response:{key}", tokens)
        )
    except Exception:
        pass


# ===================================================================
# Local child-port discovery
# ===================================================================

_QWEN_SPAWN_RE = re.compile(r"name=(\S+) on port (\d+)")
# Alias kept for backward-compat; new code uses _SPAWN_RE.
_SPAWN_RE = _QWEN_SPAWN_RE

#: Live, rotation-proof child-port signal (LP-0MVP7525P008RXMF AC1). The router
#: writes one of these per proxied request, e.g. ``srv  proxy_reques: proxying
#: request to model Qwen on port 41395``. Unlike the spawn line it keeps
#: appearing for the whole life of the process, so it survives logrotate — the
#: 2026-10-26 window had 38,761 of these and zero spawn lines in the current
#: ``llama-server.log``, which is exactly why discovery returned ``None`` for the
#: lifetime of the pid and every ``/slots`` poll silently used the router.
_PROXY_REQUEST_RE = re.compile(r"proxying request to model (\S+) on port (\d+)")

_CHILD_PORT_HEAD_SCAN_BYTES = 256 * 1024
"""Head window scanned for startup spawn lines (unchanged behaviour)."""

_CHILD_PORT_TAIL_SCAN_BYTES = 1024 * 1024
"""Tail window scanned for the live ``proxying request ... on port`` signal.

Only read on a cache miss / re-verification (see the TTLs below), so the
per-request cost stays at zero once a port is cached.
"""

_child_port_cache: dict[Any, int] = {}
"""Cached **positive** child port per (llama-server pid, normalized model).

The router llama-server (port 8080) spawns child instances on dynamic ports
(``--port 0``). The child port is discoverable from the llama-server log:

1. ``spawning server instance with name=Qwen on port 58113`` — written once at
   startup and lost at the next logrotate.
2. ``proxying request to model Qwen on port 58113`` — written for every
   proxied request, so it is present in any non-trivial current log
   (LP-0MVP7525P008RXMF AC1).

The router serializes ``GET /slots?model=...`` behind the busy child's
generation loop (LP-0MTDGBRPU003Z7KU: measured 5-7s via the router vs 0.17s
direct), so availability/status/progress checks must target the child port.

LP-0MTP1FQXH004JYEF: the lookup filters by target model, because the *first*
spawn line is ``mxbai-embed`` (embeddings child); querying it reported
``3/3`` idle while the Qwen child was busy.

Cache policy (LP-0MVP7525P008RXMF): only positives are cached here (a negative
result is cached separately with a short TTL, so a signal that appears later is
picked up instead of being pinned for the life of the pid); a positive entry is
re-verified every :func:`_child_port_cache_ttl` seconds so a child restart with
the same parent pid cannot pin a stale port forever. A bare ``int`` pid key is
still honoured for backward compatibility.
"""

_child_port_cache_at: dict[Any, float] = {}
"""``time.monotonic()`` timestamp of each positive cache entry (re-verify TTL)."""

_child_port_miss_cache: dict[tuple[int, str, str], float] = {}
"""Negative cache: ``(pid, model, log path)`` -> monotonic time of the miss.

TTL-bounded by :func:`_child_port_miss_ttl`. Without this the helper would
re-read the log on every poll while no child port is discoverable; with a
permanent cache it would pin ``None`` for the whole life of the pid (the
2026-10-26 regression). The log path is part of the key so unit tests that
use a fresh ``tmp_path`` per case never collide.
"""


# -------------------------------------------------------------------
# Discovery tuning (env-overridable so an operator can shorten the
# re-verification window without a code change)
# -------------------------------------------------------------------

def _child_port_cache_ttl() -> float:
    """Seconds a positive child-port result is trusted before re-verification."""
    try:
        return max(0.0, float(os.environ.get("CHILD_PORT_CACHE_TTL", "300")))
    except (TypeError, ValueError):
        return 300.0


def _child_port_miss_ttl() -> float:
    """Seconds a negative child-port result is cached (then re-scanned)."""
    try:
        return max(0.0, float(os.environ.get("CHILD_PORT_MISS_TTL", "30")))
    except (TypeError, ValueError):
        return 30.0


def _child_port_validate_timeout() -> float:
    """Seconds allowed for the bounded child-port validation probe.

    Kept sub-second (default 50 ms) so a status poll can never stall behind a
    dead child port (LP-0MXVV1NUF008AZY3 AC4).
    """
    try:
        return max(
            0.001, float(os.environ.get("CHILD_PORT_VALIDATE_TIMEOUT", "0.05"))
        )
    except (TypeError, ValueError):
        return 0.05


_CHILD_PORT_FALLBACK_WARN_INTERVAL = 300.0
"""Seconds between repeated 'no child port / falling back to router' warnings."""

_last_child_port_fallback_warn_ts = 0.0
"""Monotonic timestamp of the last child-port fallback warning (throttle)."""

_last_child_port_skip_debug_ts = 0.0
"""Monotonic timestamp of the last unloaded-model skip debug line (throttle).

LP-0MVWBXEAI008YZ7B AC6: the skip signal is observable in two places — the
``llama_slots_child_port_skipped_total`` counter (every skip) and a throttled
debug log naming the skipped model (one line per
:data:`_CHILD_PORT_FALLBACK_WARN_INTERVAL`, mirroring the fallback warning).
"""

_router_model_ids_snapshot: dict[str, Any] = {}
"""Cached router ``/models`` snapshot (LP-0MVU7ZZIA0092AXW).

Keys: ``ids`` (``list[str]``), ``solo`` (the sole non-embed id, or ``None``),
``loaded`` (``list[str]`` of ids whose ``/models`` entry reports a loaded
status, or ``None`` when the last probe was unparseable — see
:func:`_loaded_models_snapshot`), ``at`` (``time.monotonic()`` fetch time) and
``key`` (router port, llama-server pid, ``srv.current_model``). A changed key
(restart or model switch) invalidates it; :func:`ensure_router_model_ids`
refreshes it when the TTL (:func:`_child_port_cache_ttl`, mirroring the
child-port cache) expires.

LP-0MVWBX2YT001OEYE (slice 2 of LP-0MVVCY3HQ0009F0K) added ``loaded`` so the
synchronous "is this model loaded?" guard reads this **same** cached
``/models`` snapshot instead of opening a second ``/models`` cache (Q3 = B).
"""

_child_model_signal_cache: dict[Any, tuple[str | None, float]] = {}
"""Cached live child-port signal *model id* per (pid, current_model, log path).

Resolution reads the 1 MiB log tail only on a miss; caching it with the
child-port TTL keeps a cold ``srv.current_model`` from re-reading the log on
every ``/slots`` poll (LP-0MVU7ZZIA0092AXW).
"""

_last_model_last_resort_warn_ts = 0.0
"""Monotonic timestamp of the last 'last resort model id' warning (throttle)."""

_last_model_resolution: dict[str, Any] = {}
"""The most recent ``(model, source)`` resolution, for diagnostics/logging."""


def _is_sparse_log(log_path: Path) -> bool:
    """Return True when *log_path* is sparse/NUL-padded/empty (logrotate).

    A non-sparse file with real content (even without a spawn line) returns
    False so :func:`_discover_local_child_port` does NOT fall back to global
    rotated logs — this preserves tmp_path isolation in tests
    (LP-0MTP1FQXH004JYEF).
    """
    try:
        if not log_path.exists():
            return False
        size = log_path.stat().st_size
        if size == 0:
            return True
        read_size = min(8192, size)
        with open(log_path, "rb") as f:
            chunk = f.read(read_size)
        if not chunk:
            return True
        # Sparse if >50% NULs or stripped text is empty/short whitespace.
        nul_ratio = chunk.count(b"\x00") / len(chunk)
        if nul_ratio > 0.5:
            return True
        text = chunk.decode("utf-8", errors="replace").replace("\x00", "").strip()
        return len(text) == 0
    except Exception:
        return False


def _llama_log_path(srv) -> Path:
    """Resolve the llama-server log path for a given server context."""
    log_dir = getattr(srv, "log_dir", None)
    if log_dir:
        return Path(log_dir) / "llama-server.log"
    return Path(__file__).parent / "logs" / "llama-server.log"


_GZ_TAIL_DECOMPRESS_CAP_BYTES = 64 * 1024 * 1024
"""Cap on decompressed bytes streamed from a gzip archive for a tail window.

Gzip streams carry no seekable index, so a tail window has to stream the
compressed stream into a rolling buffer. The cap keeps the status path bounded
(never full-decompressing a pathologically large archive) while staying exact
for realistic rotated logs (<= 64 MiB decompressed).
"""


def _read_gz_log_window(log_path: Path, *, tail: bool, window: int) -> str:
    """Read a bounded head/tail window from a gzip-compressed log archive.

    Head reads stop after *window* decompressed bytes. Tail reads keep a
    rolling *window*-byte buffer over the decompressed stream, capped at
    :data:`_GZ_TAIL_DECOMPRESS_CAP_BYTES` total decompressed bytes
    (LP-0MXVV1N0G0076VBL AC2).
    """
    if window <= 0:
        return ""
    buf = bytearray()
    chunk_size = 64 * 1024
    try:
        with gzip.open(log_path, "rb") as fh:
            if not tail:
                while len(buf) < window:
                    chunk = fh.read(min(chunk_size, window - len(buf)))
                    if not chunk:
                        break
                    buf.extend(chunk)
            else:
                decompressed = 0
                while decompressed < _GZ_TAIL_DECOMPRESS_CAP_BYTES:
                    chunk = fh.read(chunk_size)
                    if not chunk:
                        break
                    decompressed += len(chunk)
                    buf.extend(chunk)
                    if len(buf) > window:
                        del buf[:-window]
        return bytes(buf).decode("utf-8", errors="replace").replace("\x00", "")
    except Exception:
        return ""


def _read_log_window(log_path: Path, *, tail: bool, window: int) -> str:
    """Read up to *window* bytes from the head or tail of *log_path*.

    Gzip-compressed rotated archives (``*.gz``) are read through a bounded
    gzip-aware head/tail window (LP-0MXVV1N0G0076VBL AC2) — the decompressed
    window is bounded, never a full decompression of a large archive on the
    status path.

    Returns the decoded text with NUL padding (sparse logrotate files) stripped,
    or an empty string when the file is missing/unreadable/empty. A tail read
    can start mid-line; the partial first line simply does not match either
    port pattern, so the result is unaffected.
    """
    try:
        if not log_path.exists():
            return ""
        if log_path.suffix == ".gz":
            return _read_gz_log_window(log_path, tail=tail, window=window)
        size = log_path.stat().st_size
        if size == 0 or window <= 0:
            return ""
        n = min(window, size)
        offset = size - n if tail else 0
        with open(log_path, "rb") as f:
            f.seek(offset)
            raw = f.read(n)
        return raw.decode("utf-8", errors="replace").replace("\x00", "")
    except Exception:
        return ""


def _last_matching_signal(
    text: str, target_model: str | None, pattern: re.Pattern[str]
) -> tuple[str, int] | None:
    """Return the ``(model, port)`` of the *last* line matching *pattern*.

    The last match wins so a restart / child re-spawn (which appends a newer
    line) is picked up. When *target_model* is given only an exact
    case-insensitive model match is accepted; otherwise a non-embed model is
    preferred over an embed one (the first spawn line is ``mxbai-embed`` —
    LP-0MTP1FQXH004JYEF). The model id travels with the port so callers can
    resolve the router's own model name (LP-0MVU7ZZIA0092AXW).
    """
    if not text:
        return None
    want = (target_model or "").strip().lower() or None
    matches: list[tuple[str, int]] = []
    for line in text.splitlines():
        m = pattern.search(line)
        if not m:
            continue
        try:
            name = str(m.group(1)).strip()
            port = int(m.group(2))
        except (TypeError, ValueError, IndexError):
            continue
        matches.append((name, port))
    if not matches:
        return None
    if want is not None:
        filtered = [match for match in matches if match[0].lower() == want]
        if filtered:
            return filtered[-1]
        return None
    non_embed = [match for match in matches if "embed" not in match[0].lower()]
    if non_embed:
        return non_embed[-1]
    return matches[-1]


def _last_matching_port(
    text: str, target_model: str | None, pattern: re.Pattern[str]
) -> int | None:
    """Return only the port from :func:`_last_matching_signal` (back-compat)."""
    signal = _last_matching_signal(text, target_model, pattern)
    return signal[1] if signal is not None else None


def _scan_spawn_ports(log_path: Path, target_model: str | None) -> int | None:
    """Scan the head of one log file for startup spawn ports.

    Returns the *last* matching ``spawning server instance with name=<model>
    on port <port>`` line in the first
    :data:`_CHILD_PORT_HEAD_SCAN_BYTES` bytes, filtered by *target_model*
    (case-insensitive). ``None`` means "no matching spawn line in this
    window" — the caller distinguishes sparse vs. real content via
    :func:`_is_sparse_log` and may fall back to
    :func:`_scan_proxy_request_ports` (the live source) or a rotated log.
    """
    text = _read_log_window(
        log_path, tail=False, window=_CHILD_PORT_HEAD_SCAN_BYTES
    )
    return _last_matching_port(text, target_model, _SPAWN_RE)


def _scan_proxy_request_signal(
    log_path: Path, target_model: str | None
) -> tuple[str, int] | None:
    """Scan the tail of one log file for the *live* child-port ``(model, port)``.

    Returns the last ``proxying request to model <model> on port <port>`` line
    in the tail window — the rotation-proof source introduced by
    LP-0MVP7525P008RXMF AC1. Unlike the startup spawn line this keeps being
    written for the whole life of the process, so it survives logrotate.
    """
    text = _read_log_window(
        log_path, tail=True, window=_CHILD_PORT_TAIL_SCAN_BYTES
    )
    return _last_matching_signal(text, target_model, _PROXY_REQUEST_RE)


def _scan_proxy_request_ports(
    log_path: Path, target_model: str | None
) -> int | None:
    """Port from :func:`_scan_proxy_request_signal` (back-compat)."""
    signal = _scan_proxy_request_signal(log_path, target_model)
    return signal[1] if signal is not None else None


def _scan_spawn_signal(
    log_path: Path, target_model: str | None
) -> tuple[str, int] | None:
    """Scan the head of one log file for the startup spawn ``(model, port)``."""
    text = _read_log_window(
        log_path, tail=False, window=_CHILD_PORT_HEAD_SCAN_BYTES
    )
    return _last_matching_signal(text, target_model, _SPAWN_RE)


def _scan_child_port_signal(
    log_path: Path, target_model: str | None
) -> tuple[str, int] | None:
    """Return the newest ``(model, port)`` child-port signal in a log file.

    Tail first (live ``proxying request ... on port`` lines — newer than
    anything in the head window and present even when the startup spawn line
    has been rotated away), then the head window's spawn line (a fresh restart
    writes it before any request is proxied, so the very first polls after a
    restart still resolve — documented risk of the live source).
    """
    signal = _scan_proxy_request_signal(log_path, target_model)
    if signal is not None:
        return signal
    return _scan_spawn_signal(log_path, target_model)


def _scan_child_signal_model_name(log_path: Path) -> str | None:
    """Newest non-embed child-port signal's model id (live source first)."""
    signal = _scan_child_port_signal(log_path, None)
    return signal[0] if signal is not None else None


def _scan_child_port_signals(
    log_path: Path, target_model: str | None
) -> int | None:
    """Return only the port from :func:`_scan_child_port_signal`."""
    signal = _scan_child_port_signal(log_path, target_model)
    return signal[1] if signal is not None else None


def _rotated_log_candidates(
    log_path: Path, *, include_canonical: bool = True
) -> list[Path]:
    """Return rotated llama-server logs, newest first, excluding *log_path*.

    Includes gzip-compressed archives (``llama-server.log-*.gz``,
    ``llama-server.N.log.gz``) alongside uncompressed rotated files
    (LP-0MXVV1N0G0076VBL AC1).

    Scans both the log's own directory and (unless *include_canonical* is
    False) the canonical ``/var/log/llama-proxy`` location (so a worktree/test
    log dir can still find a real spawn line). Callers that must stay
    tmp_path-isolated pass ``include_canonical=False``.
    """
    candidates: list[Path] = []
    try:
        parent = log_path.parent
        bases = {parent}
        if include_canonical:
            bases.add(Path("/var/log/llama-proxy"))
        for base in bases:
            try:
                if not base.exists():
                    continue
                for p in base.glob("llama-server*.log*"):
                    try:
                        if p.resolve() == log_path.resolve():
                            continue
                    except Exception:
                        if p == log_path:
                            continue
                    candidates.append(p)
            except Exception:
                continue
        candidates.sort(
            key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True
        )
    except Exception:
        return []
    return candidates


def _validate_child_port(
    port: int, host: str = "127.0.0.1", timeout: float | None = None
) -> bool:
    """Bounded TCP-connect probe for a candidate child port.

    Runs only on a discovery miss / re-verification (the accepted port is then
    cached in :data:`_child_port_cache`), so the hot ``/slots`` path pays no
    per-request probe. The timeout is sub-second (:func:`_child_port_validate_timeout`)
    and injectable/monkeypatchable so tests never open a real socket
    (LP-0MXVV1NUF008AZY3 AC1/AC3/AC4).
    """
    try:
        port_num = int(port)
    except (TypeError, ValueError):
        return False
    if port_num <= 0 or port_num > 65535:
        return False
    if timeout is None:
        timeout = _child_port_validate_timeout()
    try:
        timeout = max(0.001, float(timeout))
    except (TypeError, ValueError):
        timeout = 0.05
    sock = None
    try:
        sock = socket.create_connection((str(host), port_num), timeout=timeout)
        return True
    except (OSError, TimeoutError, ValueError, TypeError):
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def _invalidate_child_port(
    port: int | None = None, cache_key: Any = None
) -> int:
    """Drop cached positive child-port entries (and their timestamps).

    Called when a ``/slots`` poll fails with ``connection_error`` against the
    resolved child port (LP-0MXVV1NUF008AZY3 AC2/AC3): removing the positive
    cache entry forces the next :func:`_discover_local_child_port` call to
    re-run full discovery instead of serving a dead port for the rest of the
    TTL. With neither *port* nor *cache_key* every positive entry is cleared.
    Returns the number of positive entries removed.
    """
    removed = 0
    try:
        if cache_key is not None:
            keys = [key for key in list(_child_port_cache) if key == cache_key]
        elif port is not None:
            want = int(port)
            keys = [
                key
                for key, value in list(_child_port_cache.items())
                if value == want
            ]
        else:
            keys = list(_child_port_cache)
    except Exception:
        keys = []
    for key in keys:
        if key in _child_port_cache:
            _child_port_cache.pop(key, None)
            removed += 1
        _child_port_cache_at.pop(key, None)
    if removed or port is None or cache_key is None:
        # Drop orphaned timestamps and any stale negative miss so the next
        # discovery re-scans immediately.
        for key in [k for k in list(_child_port_cache_at) if k not in _child_port_cache]:
            _child_port_cache_at.pop(key, None)
        _child_port_miss_cache.clear()
    return removed


def _remember_child_port(cache_key: Any, port: int, now: float) -> int:
    """Cache a positive discovery result and return it."""
    _child_port_cache[cache_key] = int(port)
    _child_port_cache_at[cache_key] = now
    return int(port)


LAST_RESORT_MODEL_ID = "Qwen"
"""The documented **last-resort** model id (LP-0MVU7ZZIA0092AXW).

Routers report model ids as presets (``Qwen``, ``Qwen3-32B``,
``Qwen/Qwen3-Coder-Next-GGUF:Q5_K_M``, …), so no single literal is universally
resolvable. This value is used only when no ``srv.current_model``, no live
child-port log signal and no cached anything is available; the fallback is
logged (see :func:`_warn_model_last_resort`) rather than applied silently.
"""


def _router_port_for(srv) -> int:
    """Return the configured router port (``server.llama_server_port``)."""
    cfg = getattr(srv, "config", None)
    server_cfg = cfg.get("server", {}) if isinstance(cfg, dict) else {}
    try:
        return int(server_cfg.get("llama_server_port", 8080) or 8080)
    except (TypeError, ValueError):
        return 8080


def _router_models_snapshot_key(srv) -> tuple[Any, Any, Any]:
    """Identity of the ``/models`` snapshot: (port, llama-server pid, model)."""
    proc = getattr(srv, "llama_process", None)
    pid = getattr(proc, "pid", None) if proc is not None else None
    return (_router_port_for(srv), pid, getattr(srv, "current_model", None))


def _non_embed_model_ids(ids: list[str]) -> list[str]:
    """Router ids that are not embedding models."""
    return [mid for mid in ids if "embed" not in str(mid).lower()]


def _router_models_snapshot_meta(srv) -> tuple[list[str], str | None]:
    """Return ``(ids, solo)`` from the cached ``/models`` snapshot.

    The snapshot is keyed by router port + llama-server pid + current model so
    a restart or a model switch invalidates it. The *refresh* is driven by
    :func:`ensure_router_model_ids` (async); this sync read never blocks on an
    HTTP round trip, so the hot ``/slots`` discovery path stays cheap.
    """
    snapshot = _router_model_ids_snapshot
    if not snapshot:
        return [], None
    if snapshot.get("key") != _router_models_snapshot_key(srv):
        snapshot.clear()
        return [], None
    ids = list(snapshot.get("ids") or [])
    solo = snapshot.get("solo")
    return ids, solo if isinstance(solo, str) else None


def _cached_router_model_ids(srv) -> list[str]:
    """Cached ``/models`` ids for *srv* (empty when absent/stale/restarted)."""
    ids, _solo = _router_models_snapshot_meta(srv)
    return ids


def _extract_router_loaded_ids(payload) -> set[str] | None:
    """Loaded-model ids from a router ``/models`` payload.

    Returns ``None`` (indeterminate) when the payload is not a parseable
    ``/models`` document — a non-dict, a non-list model array, or a payload the
    lifecycle readiness rules cannot be imported for. That distinction is the
    whole point: an unparseable/failed probe must never be mistaken for "no
    models are loaded", which would turn a transient probe failure into a
    false skip of a real availability gate (LP-0MVWBX2YT001OEYE AC2).

    A parseable payload with an **empty** model array is a genuine "nothing is
    loaded" answer and yields ``set()``.
    """
    if not isinstance(payload, dict):
        return None
    models_payload = payload.get("data") or payload.get("models") or []
    if not isinstance(models_payload, list):
        return None
    try:
        from proxy.lifecycle import _model_entry_is_loaded
    except Exception:
        return None
    loaded: set[str] = set()
    for entry in models_payload:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if not model_id:
            continue
        if _model_entry_is_loaded(entry):
            loaded.add(str(model_id))
    return loaded


def _loaded_models_snapshot(srv) -> set[str] | None:
    """Synchronously readable loaded-model id set from the cached snapshot.

    Never performs an HTTP round trip: it reads
    :data:`_router_model_ids_snapshot` (warmed by
    :func:`ensure_router_model_ids` on the async dispatch path) so the hot
    ``/slots`` resolution path adds **zero** ``/models`` requests once warm
    (LP-0MVWBX2YT001OEYE AC1/AC3).

    Returns the set of ids whose ``/models`` entry reports a loaded status, or
    ``None`` (indeterminate) when the snapshot is absent, belongs to another
    router/pid/model, has outlived its TTL, or was produced by an unparseable
    probe. Callers must **fail open** on ``None`` — poll as today — and never
    treat it as "nothing is loaded".
    """
    _ids, _solo = _router_models_snapshot_meta(srv)  # clears a stale key
    snapshot = _router_model_ids_snapshot
    if not snapshot:
        return None
    at = float(snapshot.get("at", 0.0) or 0.0)
    if time.monotonic() - at >= _child_port_cache_ttl():
        return None
    loaded = snapshot.get("loaded")
    if loaded is None:
        return None
    return {str(model_id) for model_id in loaded}


def is_model_known_unloaded(srv, model_name: str | None) -> bool | None:
    """Tri-state "is *model_name* definitively not loaded?" for the guard.

    ``True`` — the cached ``/models`` snapshot is trustworthy and
    *model_name* is **not** in the loaded set (skip the poll). ``False`` — the
    model is loaded. ``None`` — indeterminate (no successful probe, stale
    snapshot, or an unresolved/empty name); the caller must fail open and poll
    as today.

    Matching is case-insensitive membership against the router's own ids. The
    caller is expected to pass an id resolved from ``/models``
    (:func:`resolve_local_model_id` guarantees that), so an alias/preset
    mismatch is not guessed here — guessing would risk a false skip.

    Readiness uses the same rules as ``srv.router_is_model_loaded()``
    (:func:`proxy.lifecycle._model_entry_is_loaded`), so the async and
    synchronous "is it loaded" views cannot disagree
    (LP-0MVWBX2YT001OEYE AC5).

    ``True`` additionally requires the model to be **listed** in the router's
    ``/models`` ids: a model the router does not list at all is *indeterminate*
    (``None``), never a skip. The loaded-subset alone cannot distinguish "the
    router reports this model with an unloaded/error status" from "the model
    is absent from ``/models`` entirely", and a false skip on the latter
    would remove a real availability gate (LP-0MVVCY3HQ0009F0K Risks: treat
    "unknown/not present" as *not* evidence of unloaded and poll as today).
    """
    name = str(model_name or "").strip()
    if not name:
        return None
    loaded = _loaded_models_snapshot(srv)
    if loaded is None:
        return None
    want = name.lower()
    ids, _solo = _router_models_snapshot_meta(srv)
    if not any(str(model_id).strip().lower() == want for model_id in ids):
        # Not present in the router's /models at all: cannot prove absence.
        return None
    return not any(str(model_id).strip().lower() == want for model_id in loaded)


async def ensure_loaded_models_snapshot(srv) -> set[str] | None:
    """Refresh the shared ``/models`` snapshot and return the loaded-id set.

    Async entry point for callers that already have a place to await (the
    dispatch path calls :func:`ensure_router_model_ids` directly); it exists so
    a caller can express "warm the loaded set now" without reaching into the
    snapshot internals. It reuses :func:`ensure_router_model_ids`, so it never
    adds a second ``/models`` cache or an extra request while warm
    (LP-0MVWBX2YT001OEYE AC3/AC4).
    """
    await ensure_router_model_ids(srv)
    return _loaded_models_snapshot(srv)


async def ensure_router_model_ids(srv) -> list[str]:
    """Refresh the cached router ``/models`` id snapshot when it is stale.

    Reuses the existing lifecycle helpers: ``srv.router_list_models()`` (the
    server module binds it from :mod:`proxy.lifecycle`) and
    :func:`proxy.lifecycle._extract_router_model_ids`. The fetch is skipped
    when the snapshot is fresh (TTL = :func:`_child_port_cache_ttl`, mirroring
    the child-port cache), and when *srv* exposes no lister (unit-test stubs),
    so the hot ``/slots`` path costs **zero** ``/models`` requests once warm
    (LP-0MVU7ZZIA0092AXW).

    The same fetch also populates the snapshot's ``loaded`` key (via
    :func:`_extract_router_loaded_ids`), so the synchronous
    :func:`_loaded_models_snapshot` view is served from this one request rather
    than a second ``/models`` cache (LP-0MVWBX2YT001OEYE AC3).
    """
    ids, _solo = _router_models_snapshot_meta(srv)
    if _router_model_ids_snapshot:
        at = float(_router_model_ids_snapshot.get("at", 0.0) or 0.0)
        if time.monotonic() - at < _child_port_cache_ttl():
            return ids
    lister = getattr(srv, "router_list_models", None)
    if not callable(lister):
        return ids
    try:
        payload = await lister()
    except Exception:
        return ids
    try:
        from proxy.lifecycle import _extract_router_model_ids

        fetched = _extract_router_model_ids(payload)
    except Exception:
        fetched = []
    # The loaded set shares this snapshot (Q3 = B). ``None`` here means the
    # probe was unparseable/failed, so the synchronous guard must fail open
    # rather than conclude that nothing is loaded (LP-0MVWBX2YT001OEYE AC2).
    loaded = _extract_router_loaded_ids(payload)
    non_embed = _non_embed_model_ids(fetched)
    solo = non_embed[0] if len(non_embed) == 1 else None
    _router_model_ids_snapshot.clear()
    _router_model_ids_snapshot.update(
        {
            "ids": list(fetched),
            "solo": solo,
            "loaded": sorted(loaded) if loaded is not None else None,
            "at": time.monotonic(),
            "key": _router_models_snapshot_key(srv),
        }
    )
    return list(fetched)


def _match_model_preset(candidate: str | None, ids: list[str]) -> str | None:
    """Case-insensitive match of *candidate* against router model ids.

    Presets are not one universal name: the router may report the alias
    ``Qwen`` while ``/models`` lists ``Qwen3-32B`` (or the reverse), so an
    exact case-insensitive match wins, then an alias/preset prefix match
    (``qwen`` ↔ ``Qwen3-32B``). Returns the router's spelling of the id.
    """
    want = str(candidate or "").strip().lower()
    if not want:
        return None
    for mid in ids:
        if str(mid).strip().lower() == want:
            return str(mid)
    for mid in ids:
        low = str(mid).strip().lower()
        if low.startswith(want) or want.startswith(low):
            return str(mid)
    return None


def _warn_model_last_resort(srv) -> None:
    """Log (throttled) the fallback to :data:`LAST_RESORT_MODEL_ID`."""
    global _last_model_last_resort_warn_ts
    now = time.monotonic()
    if now - _last_model_last_resort_warn_ts < _CHILD_PORT_FALLBACK_WARN_INTERVAL:
        return
    _last_model_last_resort_warn_ts = now
    try:
        srv.logger.warning(
            "slots_model_resolution_last_resort: no srv.current_model, no "
            "router /models id and no child-port log signal; falling back to "
            f"the documented last_resort id {LAST_RESORT_MODEL_ID!r} "
            "(LP-0MVU7ZZIA0092AXW)"
        )
    except Exception:
        pass


def _remember_model_resolution(model: str, source: str) -> None:
    """Record the last resolution for diagnostics/logging."""
    _last_model_resolution.clear()
    _last_model_resolution.update({"model": model, "source": source})


def _cached_child_signal_model(srv, log_path: Path) -> str | None:
    """Newest child-port signal's model id, cached with the child-port TTL."""
    proc = getattr(srv, "llama_process", None)
    pid = getattr(proc, "pid", None) if proc is not None else None
    key = (pid, getattr(srv, "current_model", None), str(log_path))
    now = time.monotonic()
    entry = _child_model_signal_cache.get(key)
    if isinstance(entry, tuple) and len(entry) == 2:
        model, at = entry
        if now - float(at) < _child_port_cache_ttl():
            return model
    model = _scan_child_signal_model_name(log_path)
    _child_model_signal_cache[key] = (model, now)
    return model


def resolve_local_model_id(srv, model: str | None = None) -> tuple[str, str]:
    """Resolve the model id a proxy ``/slots`` query must send.

    Order (LP-0MVU7ZZIA0092AXW AC2): explicit *model* → ``srv.current_model`` →
    the sole non-embed ``/models`` preset (unambiguous) → the live child-port
    log signal canonicalised against the ``/models`` ids (case-insensitive) →
    the log signal verbatim (it is the id the router itself reports, so it is
    resolvable by definition) → :data:`LAST_RESORT_MODEL_ID` as a *logged*
    last resort.

    Returns ``(model_id, source)``; *source* is one of ``explicit``,
    ``current_model``, ``models_snapshot``, ``log_signal+models_snapshot``,
    ``log_signal`` or ``last_resort``.
    """
    explicit = str(model).strip() if model is not None else ""
    if explicit:
        _remember_model_resolution(explicit, "explicit")
        return explicit, "explicit"
    current = getattr(srv, "current_model", None)
    current = str(current).strip() if current is not None else ""
    if current:
        _remember_model_resolution(current, "current_model")
        return current, "current_model"
    ids, solo = _router_models_snapshot_meta(srv)
    if solo:
        _remember_model_resolution(solo, "models_snapshot")
        return solo, "models_snapshot"
    signal = _cached_child_signal_model(srv, _llama_log_path(srv))
    if signal:
        matched = _match_model_preset(signal, ids)
        if matched:
            _remember_model_resolution(matched, "log_signal+models_snapshot")
            return matched, "log_signal+models_snapshot"
        _remember_model_resolution(signal, "log_signal")
        return signal, "log_signal"
    non_embed = _non_embed_model_ids(ids)
    if non_embed:
        preferred = (
            _match_model_preset(LAST_RESORT_MODEL_ID, non_embed) or non_embed[0]
        )
        _remember_model_resolution(preferred, "models_snapshot")
        return preferred, "models_snapshot"
    _warn_model_last_resort(srv)
    _remember_model_resolution(LAST_RESORT_MODEL_ID, "last_resort")
    return LAST_RESORT_MODEL_ID, "last_resort"


def _scan_child_port_with_alias(log_path: Path, target: str) -> int | None:
    """Scan for *target*'s child port, tolerating a preset/alias mismatch.

    The resolved id may be the ``/models`` preset (``Qwen3-32B``) while the log
    only names the alias the router reported (``Qwen``); when the direct scan
    finds nothing, retry with the newest signal model if it canonicalises to
    *target*.
    """
    port = _scan_child_port_signals(log_path, target)
    if port is not None:
        return port
    alias = _scan_child_signal_model_name(log_path)
    if (
        alias
        and alias.strip().lower() != str(target).strip().lower()
        and _match_model_preset(alias, [str(target)])
    ):
        return _scan_child_port_signals(log_path, alias)
    return None


def _discover_local_child_port(srv, model: str | None = None) -> int | None:
    """Discover the local model child port from the llama-server log.

    The router (``llama_server_port``) spawns model children on dynamic ports
    (``--port 0``); the child port is discoverable from the llama-server log:

    1. ``spawning server instance with name=<model> on port <port>`` — written
       near the top of the fresh log on startup, lost at the next logrotate.
    2. ``proxying request to model <model> on port <port>`` — written for every
       proxied request, so it is present in any live current log
       (LP-0MVP7525P008RXMF AC1).

    Args:
        srv: Server module / namespace with ``llama_process.pid`` and
            ``log_dir`` / ``current_model``.
        model: Optional target model name to filter by (e.g. ``"Qwen3-32B"``).
            When ``None`` the id is resolved by
            :func:`resolve_local_model_id` (``srv.current_model`` → ``/models``
            preset → live child-port log signal → a *logged*
            :data:`LAST_RESORT_MODEL_ID`). Matching is case-insensitive, and a
            preset/alias mismatch (``Qwen3-32B`` vs the log's ``Qwen``) still
            resolves the port via :func:`_scan_child_port_with_alias`.
            Passing the wrong model previously returned the embed child port
            (first spawn line ``mxbai-embed``) — LP-0MTP1FQXH004JYEF.

    When the live log has no matching signal, rotated candidates in the log's
    own directory (including gzip-compressed archives, read through a bounded
    gzip-aware window) are scanned newest-first: on a non-sparse log the live
    spawn line may have rotated into an archive; during the copytruncate
    empty-file window (current log size 0) only finalised ``*.gz`` archives
    are trusted, never unvalidated uncompressed rotated spawn lines
    (LP-0MXVV1N0G0076VBL AC3/AC4).

    Returns the port for the target model, or ``None`` when the log is
    missing/unreadable or contains no matching child-port signal (caller
    should fall back to the router port). NUL padding from sparse logrotate
    files is stripped before matching.

    Cache policy (LP-0MVP7525P008RXMF AC1): positives are cached per
    ``(pid, normalized target model)`` and re-verified every
    :func:`_child_port_cache_ttl` seconds (a child restart with the same
    parent pid cannot pin a stale port); negatives are cached per
    ``(pid, model, log-path)`` with the short TTL from
    :func:`_child_port_miss_ttl`, so a signal that appears later (e.g. the
    first proxied request after a restart) is picked up instead of being
    pinned for the life of the pid. A new pid (restart) re-parses.

    The *loadedness* classification is **layered above** this function
    (LP-0MVWBXEAI008YZ7B): a model the router's cached ``/models`` snapshot
    definitively reports as not loaded is skipped by
    :func:`_resolve_local_slots_target` **before** discovery runs. The
    three-way outcome is therefore: **loaded** ⇒ poll (this function), i.e.
    return the child port or ``None``; **definitively not loaded** ⇒ skip with
    the ``llama_slots_child_port_skipped_total{reason="model_not_loaded"}``
    signal and no request; **indeterminate** ⇒ fail open to polling. Semantics
    here are unchanged — a missing child-port signal is still "no port"
    (``None``), never "the model is unloaded", and a caller that is not the
    shared resolver keeps falling back to the router port exactly as before.
    """
    try:
        proc = getattr(srv, "llama_process", None)
        pid = getattr(proc, "pid", None) if proc is not None else None
        if pid is None:
            return None
        # Resolve the target model id: explicit arg → srv.current_model → the
        # router /models preset → the live log signal (canonicalised) → a
        # *logged* last resort (LP-0MVU7ZZIA0092AXW — never a silent "Qwen").
        target, _model_source = resolve_local_model_id(srv, model)
        cache_key = (int(pid), target.lower())
        log_path = _llama_log_path(srv)
        now = time.monotonic()
        # --- Positive cache (re-verified every _child_port_cache_ttl()) ---
        cached = _child_port_cache.get(cache_key)
        if not isinstance(cached, int):
            # Compatibility: legacy cache used int pid -> port; honour it for
            # the live default Qwen target (and its historical `Qwen3` spelling)
            # so old tests that populate {pid: port} still hit.
            legacy = _child_port_cache.get(int(pid))  # type: ignore[arg-type]
            if legacy is not None and target.lower() in ("qwen", "qwen3"):
                cached = legacy
        if isinstance(cached, int):
            at = _child_port_cache_at.get(cache_key, 0.0)
            if now - at < _child_port_cache_ttl():
                return cached
            # TTL expired: re-verify. A model reload / child re-spawn with the
            # same parent pid can move the child port; the live signal at the
            # log tail reflects the newest mapping. If no newer signal exists
            # we keep serving the last known-good port instead of regressing
            # to the router (LP-0MVP7525P008RXMF AC1 — sticky positive).
            fresh = _scan_child_port_with_alias(log_path, target)
            if fresh is not None and _validate_child_port(fresh):
                return _remember_child_port(cache_key, fresh, now)
            if fresh is None:
                _child_port_cache_at[cache_key] = now
                return cached
            # A newer signal was found but failed validation: drop the stale
            # positive entry and fall through to full discovery rather than
            # pinning a dead port (LP-0MXVV1NUF008AZY3 AC3).
            _invalidate_child_port(cached, cache_key=cache_key)
        # --- Negative cache (TTL-bounded so a late signal is picked up) ---
        miss_key = (int(pid), target.lower(), str(log_path))
        miss_at = _child_port_miss_cache.get(miss_key)
        if miss_at is not None and now - miss_at < _child_port_miss_ttl():
            return None
        # Missing file -> no fallback scan (test isolation: tmp_path that
        # does not contain the log should stay None, not find the global
        # /var/log/llama-proxy file — LP-0MTP1FQXH004JYEF).
        if not log_path.exists():
            _child_port_miss_cache[miss_key] = now
            return None
        # 1. Live signal first: the proxying-request line survives logrotate
        #    (the 2026-10-26 production log had 38,761 of them and zero spawn
        #    lines — the exact shape that previously pinned None for the whole
        #    pid lifetime). LP-0MVP7525P008RXMF AC1.
        port = _scan_child_port_with_alias(log_path, target)
        if port is not None and _validate_child_port(port):
            return _remember_child_port(cache_key, port, now)
        try:
            primary_size = log_path.stat().st_size
        except Exception:
            primary_size = -1
        if primary_size == 0:
            # Copytruncate empty-file window (LP-0MXVV1N0G0076VBL AC4): the
            # current log was just truncated to 0 bytes. Uncompressed rotated
            # files (llama-server.N.log) hold pre-truncation content whose
            # spawn lines may belong to dead process generations, so they
            # must never win unvalidated here. Only finalised, immutable .gz
            # archives from the log's own directory are trusted, newest
            # first (the live spawn line of the current generation, AC3).
            # A missing file already returned above (tmp_path isolation).
            try:
                for cand in _rotated_log_candidates(
                    log_path, include_canonical=False
                )[:8]:
                    if cand.suffix != ".gz":
                        continue
                    cand_port = _scan_child_port_with_alias(cand, target)
                    if cand_port is not None and _validate_child_port(cand_port):
                        return _remember_child_port(cache_key, cand_port, now)
            except Exception:
                pass
            _child_port_miss_cache[miss_key] = now
            return None
        # Primary had real content but no matching child-port signal for this
        # target (e.g. test file "[58113] main: model loaded" or a router log
        # with no proxying-request lines): newest rotated candidates from the
        # log's own directory only may still hold the live spawn line
        # (LP-0MXVV1N0G0076VBL AC3). Never the canonical /var/log/llama-proxy
        # directory — otherwise tmp_path isolation leaks into tests
        # (LP-0MTP1FQXH004JYEF).
        if not _is_sparse_log(log_path):
            try:
                for cand in _rotated_log_candidates(
                    log_path, include_canonical=False
                )[:8]:
                    cand_port = _scan_child_port_with_alias(cand, target)
                    if cand_port is not None and _validate_child_port(cand_port):
                        return _remember_child_port(cache_key, cand_port, now)
            except Exception:
                pass
            _child_port_miss_cache[miss_key] = now
            return None
        # Sparse current log (e.g. NUL-padded after logrotate) — scan
        # rotated logs (llama-server*.log*, including .gz archives) by mtime
        # descending for the most recent matching signal. Only when the
        # primary file exists but had no matching signal; a missing file
        # already returned above.
        try:
            for cand in _rotated_log_candidates(log_path)[:8]:
                cand_port = _scan_child_port_with_alias(cand, target)
                if cand_port is not None and _validate_child_port(cand_port):
                    return _remember_child_port(cache_key, cand_port, now)
        except Exception:
            pass
        _child_port_miss_cache[miss_key] = now
        return None
    except Exception:
        return None


_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"}
"""Hosts that resolve to the local router instance (never rewritten)."""


def _warn_child_port_fallback(srv, model: str | None, router_port: int) -> None:
    """Throttled warning + counter when a proxy ``/slots`` query falls back
    to the router port because no child port could be discovered
    (LP-0MVP7525P008RXMF AC3).

    The old implementation swallowed the discovery failure
    (``except Exception: pass``) and silently used the router for the whole
    life of the pid — the 2026-10-26 log had 1,754 router 500s and zero child
    500s because of it. Now the fallback is observable in ``proxy.log``
    (throttled to one line per :data:`_CHILD_PORT_FALLBACK_WARN_INTERVAL`
    seconds) and in the ``llama_slots_child_port_fallbacks_total`` counter.

    In single-server mode (``llama_router_mode`` off) the router port *is* the
    model instance, so the fallback is expected behaviour: we log at debug
    level there and still count it under ``no_child_port_single_server``.
    """
    global _last_child_port_fallback_warn_ts
    cfg = getattr(srv, "config", None)
    server_cfg = cfg.get("server", {}) if isinstance(cfg, dict) else {}
    router_mode = bool(server_cfg.get("llama_router_mode", False))
    try:
        from proxy.metrics import record_slots_child_port_fallback

        record_slots_child_port_fallback(
            "no_child_port_router_mode"
            if router_mode
            else "no_child_port_single_server"
        )
    except Exception:
        pass
    now = time.monotonic()
    if now - _last_child_port_fallback_warn_ts < _CHILD_PORT_FALLBACK_WARN_INTERVAL:
        return
    _last_child_port_fallback_warn_ts = now
    resolved_model, model_source = resolve_local_model_id(srv, model)
    message = (
        "slots_child_port_unavailable: no model child port discovered for "
        f"model={resolved_model} (source={model_source}); "
        f"falling back to router port {router_port} — every proxy-initiated "
        "/slots poll will traverse the router and can 500 during giant "
        "prefills (LP-0MVP7525P008RXMF AC3)"
    )
    try:
        if router_mode:
            srv.logger.warning(message)
        else:
            srv.logger.debug(message)
    except Exception:
        pass


def _record_slots_skip(srv, model: str, source: str) -> None:
    """Throttled debug log + counter when a proxy ``/slots`` poll is skipped.

    A poll for a model the router's cached ``/models`` snapshot definitively
    reports as **not loaded** is skipped before any request
    (LP-0MVWBXEAI008YZ7B AC1/AC6): the signal is the
    ``llama_slots_child_port_skipped_total{reason="model_not_loaded"}`` counter
    (every skip) plus a throttled debug line naming the skipped model — so a
    skipped poll is distinguishable from a poll that was never attempted,
    while the genuine loaded-model fallback signal
    (``_warn_child_port_fallback``, ``no_child_port_router_mode``) stays
    untouched.
    """
    global _last_child_port_skip_debug_ts
    try:
        from proxy.metrics import record_slots_child_port_skipped

        record_slots_child_port_skipped("model_not_loaded")
    except Exception:
        pass
    now = time.monotonic()
    if now - _last_child_port_skip_debug_ts < _CHILD_PORT_FALLBACK_WARN_INTERVAL:
        return
    _last_child_port_skip_debug_ts = now
    message = (
        "slots_child_port_skipped: model not loaded — skipping /slots poll "
        f"for model={model} (source={source}) (LP-0MVWBXEAI008YZ7B AC6)"
    )
    try:
        srv.logger.debug(message)
    except Exception:
        pass


def _resolve_local_slots_target(
    srv,
    model: str | None = None,
    endpoint: str | None = None,
    router_port: int | None = None,
) -> tuple[str | None, int]:
    """Resolve ``(endpoint, port)`` for a proxy-initiated ``/slots`` query.

    Single shared path for every proxy ``/slots`` call site (status handler,
    SSE payload, slot-availability check, progress/liveness probes) so no
    query silently traverses the router (LP-0MVP7525P008RXMF AC2).

    Rules:

    - When *endpoint* points at a genuinely different llama-server instance
      (non-loopback host, or a loopback port that is not the configured router
      port — e.g. it is already a child port), the endpoint is returned
      untouched.
    - When the router's cached ``/models`` snapshot **definitively** reports
      the model as not loaded (:func:`is_model_known_unloaded`), the poll is
      **skipped**: the ``(None, None)`` skip sentinel is returned, the
      ``llama_slots_child_port_skipped_total{reason="model_not_loaded"}``
      counter is incremented once and a throttled debug line names the model
      (``_record_slots_skip``, LP-0MVWBXEAI008YZ7B AC1/AC6). Callers must
      **not** issue the ``/slots`` request on the sentinel — the current
      definitive-400 fall-through is behaviourally equivalent, so skipping
      never refuses or blocks a request (AC7). An *indeterminate* loadedness
      answer (``None``) fails open: discovery proceeds exactly as today. The
      guard reads the shared TTL-cached ``/models`` snapshot
      (:func:`_loaded_models_snapshot`) — there is no second cache and no new
      hot-path round trip while it is warm — and compares against the router's
      own ids so an alias/preset spelling can never be misread as unloaded.
    - When *endpoint* is the local router (loopback host on
      ``server.llama_server_port``) or omitted, the discovered child port is
      returned as ``(None, child_port)``; when discovery yields nothing, the
      router port is returned after a throttled warning + counter
      (``_warn_child_port_fallback``, AC3).

    Returns ``(endpoint_or_None, port)``: pass the tuple to
    ``_query_slots*`` so it builds the URL from the resolved port instead of
    the router. The ``(None, None)`` tuple is the documented **skip
    sentinel** — a port of ``None`` can never be a real llama-server port, so
    a call site that ignores the sentinel fails loudly (it would build a
    ``None``-port URL) instead of silently traversing the router.

    The three-way outcome (loaded ⇒ poll, definitively not loaded ⇒ skip with
    signal, indeterminate ⇒ fail open) is pinned by
    ``proxy/tests/test_slots_unloaded_model_skip.py``
    (``TestUnloadedModelSkipSignal`` = AC1/AC6,
    ``TestLoadedModelFallbackSignal`` = AC2, ``TestFailOpenCharacterisation``,
    ``TestAdmissionUnchanged`` = AC7) and documented for operators in
    ``docs/dev/slots-500-triage.md`` (*Observability signal* / *Target signal
    going forward*) and ``proxy/README.md`` (*Child-port discovery* →
    *Unloaded-model skip*). :func:`_discover_local_child_port` keeps its
    unchanged semantics — a missing signal is still "no port"; the unloaded
    classification is layered above it.
    """
    cfg = getattr(srv, "config", None)
    server_cfg = cfg.get("server", {}) if isinstance(cfg, dict) else {}
    if router_port is None:
        try:
            router_port = int(server_cfg.get("llama_server_port", 8080) or 8080)
        except (TypeError, ValueError):
            router_port = 8080
    else:
        router_port = int(router_port)
    if endpoint:
        host, port = _parse_endpoint_url(endpoint)
        if host not in _LOOPBACK_HOSTS or port != router_port:
            # A genuinely different instance — the router-proxied-500 problem
            # does not apply, never rewrite it.
            return endpoint, port
    # LP-0MVWBXEAI008YZ7B: consult the synchronous loaded-set guard *before*
    # discovery. ``resolve_local_model_id()`` may return a preset/alias
    # spelling (explicit arg, ``srv.current_model``) while the router lists
    # the actual id, so canonicalise against the router's own /models ids
    # first — an alias must never be misread as an unloaded model (a false
    # skip would swallow the loaded-model fallback signal,
    # LP-0MVVCY3HQ0009F0K AC2). An indeterminate (``None``) answer fails
    # open: poll as today.
    resolved_model, model_source = resolve_local_model_id(srv, model)
    _ids, _solo = _router_models_snapshot_meta(srv)
    canonical = _match_model_preset(resolved_model, _ids) or resolved_model
    if is_model_known_unloaded(srv, canonical) is True:
        _record_slots_skip(srv, canonical, model_source)
        return None, None
    child = _discover_local_child_port(srv, model=model)
    if child is not None:
        return None, child
    _warn_child_port_fallback(srv, model, router_port)
    return None, router_port


# ===================================================================
# Slot availability check
# ===================================================================

async def _check_slot_availability(
    srv,
    server_config: dict,
    llama_port: int,
    slot_model_name: str | None,
    model_name: str | None,
    path: str,
    lease_held: bool = False,

    endpoint: str | None = None,
) -> JSONResponse | None:
    """Check llama-server slot availability.

    Returns a 503 JSONResponse if no slots are available, None otherwise.

    When *lease_held* is True the check is skipped entirely: the caller has
    already acquired a dispatch lease (``_try_acquire_local_dispatch``),
    which gates concurrency to ``session_slot_pool_size`` — the /slots query
    would be redundant and, via the router, can take 5-7s under load
    (LP-0MTDGBRPU003Z7KU).

    The query targets the discovered local child port when one is known —
    including when *endpoint* is the local router URL (the local provider
    endpoint in router mode) — because the router serializes
    ``GET /slots?model=...`` behind the busy child's generation loop and turns a
    cancelled proxied poll into an HTTP 500. A genuinely different
    llama-server instance passed as *endpoint* is used unchanged. Resolution is
    centralised in :func:`_resolve_local_slots_target`
    (LP-0MVP7525P008RXMF AC2).

    The query uses a dedicated per-call ``httpx.AsyncClient`` with a short
    timeout (``session_slot_availability_timeout_seconds``, default 2.0) so a
    slow router/child response fails fast and can never exhaust the shared
    ``_http_client`` pool (LP-0MTDH2U6V0062TUF).

    """
    if lease_held:
        return None
    if not (path == "v1/chat/completions" or path.endswith("chat/completions")):
        return None

    try:
        # Warm the cached /models id snapshot on the async dispatch path (the
        # sync discovery path never blocks on HTTP) and resolve the id so the
        # `?model=` component is always a router-resolvable preset
        # (LP-0MVU7ZZIA0092AXW AC2).
        await ensure_router_model_ids(srv)
        slot_model, _model_source = resolve_local_model_id(
            srv, slot_model_name or model_name
        )
        # LP-0MVP7525P008RXMF AC2: single shared resolution path — a
        # *local* endpoint (the router) is rewritten to the discovered child
        # port so this availability check never serializes behind the busy
        # child via the router (LP-0MTDGBRPU003Z7KU measured 5-7s vs 0.17s).
        slots_endpoint, slots_port = _resolve_local_slots_target(
            srv, model=slot_model, endpoint=endpoint, router_port=llama_port
        )
        if slots_port is None:
            # LP-0MVWBXEAI008YZ7B AC7: the resolver's (None, None) skip
            # sentinel — the model is definitively not loaded. Skipping the
            # availability check returns the same admission result (``None``)
            # as today's definitive-400 fall-through (a /slots 400 never
            # produced a 503): the fix must never start refusing or blocking
            # requests for an unloaded model.
            return None
        if slots_endpoint:
            slots_url = f"{slots_endpoint.rstrip('/')}/slots?model={slot_model}"
        else:
            slots_url = f"http://localhost:{slots_port}/slots?model={slot_model}"
        availability_timeout = float(
            server_config.get(
                "session_slot_availability_timeout_seconds", 2.0
            )
            or 2.0

        )
        # Dedicated per-call client with a short timeout — never borrow the
        # shared _http_client, so a slow /slots response cannot hold shared
        # pool connections and starve slot_save/status under multi-session
        # load (LP-0MTDH2U6V0062TUF).
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(availability_timeout)
        ) as client:
            slots_resp = await client.get(slots_url, timeout=availability_timeout)
            if slots_resp.status_code == 200:
                slots_data = slots_resp.json()
                available_slots = 0
                total_slots = 0
                if isinstance(slots_data, list):
                    total_slots = len(slots_data)
                    available_slots = sum(
                        1
                        for s in slots_data
                        if not s.get("is_processing", True)
                    )
                if available_slots == 0 and total_slots > 0:
                    return _build_slot_exhaustion_response(
                        server_config, srv, total_slots
                    )
    except HTTPException:
        raise
    except Exception:
        pass  # best effort

    return None


# ===================================================================
# Request timeout computation
# ===================================================================

def _compute_request_timeout(
    server_config: dict,
    body_json: dict,
    remote: bool = False,
) -> httpx.Timeout:
    """Compute the request timeout, using adaptive timeout if enabled.

    Parameters
    ----------
    server_config : dict
        The server configuration dictionary.
    body_json : dict
        The parsed request body, used to estimate prompt tokens.
    remote : bool, optional
        When True, use remote-specific timeout override keys
        (``llama_remote_request_timeout_base_seconds`` and
        ``llama_remote_request_timeout_per_token_seconds``) if
        configured. Falls back to the local keys when remote-specific
        keys are not set.  Defaults to False (local path).

    Returns
    -------
    httpx.Timeout
        The computed timeout value.
    """
    from proxy.lifecycle import _compute_adaptive_timeout, _estimate_prompt_tokens

    adaptive_enabled = server_config.get("llama_adaptive_timeout_enabled", False)
    if adaptive_enabled and body_json:
        # Resolve base and per-token timeout: use remote-specific keys when
        # *remote=True* and they are explicitly configured; otherwise fall
        # back to the local/default keys for backward compatibility.
        if remote:
            base_timeout = float(
                server_config.get(
                    "llama_remote_request_timeout_base_seconds",
                    server_config.get("llama_adaptive_timeout_base_seconds", 60),
                )
            )
            per_token_timeout = float(
                server_config.get(
                    "llama_remote_request_timeout_per_token_seconds",
                    server_config.get("llama_adaptive_timeout_per_token_seconds", 0.01),
                )
            )
        else:
            base_timeout = float(
                server_config.get("llama_adaptive_timeout_base_seconds", 60)
            )
            per_token_timeout = float(
                server_config.get("llama_adaptive_timeout_per_token_seconds", 0.01)
            )
        max_timeout = float(server_config.get("llama_request_timeout", 1800))
        timeout_seconds = _compute_adaptive_timeout(
            body_json, base_timeout, per_token_timeout, max_timeout
        )
        _srv().logger.debug(
            "Adaptive timeout: tokens=%d timeout=%.1fs%s",
            _estimate_prompt_tokens(body_json),
            timeout_seconds,
            " remote=True" if remote else "",
        )
    else:
        timeout_seconds = server_config.get("llama_request_timeout", 1800)
    return httpx.Timeout(timeout_seconds)


# ---------------------------------------------------------------------------
# Session traffic recording helpers (LP-0MR8FEKK6005V9ML)
# ---------------------------------------------------------------------------


def _schedule_traffic_recording(
    session_id: str,
    client_payload: Any | None = None,
    proxy_payload: Any | None = None,
    response_payload: Any | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> None:
    """Schedule fire-and-forget recording of session traffic.

    Records the client→proxy request, proxy→provider request, and
    provider→client response for a single proxied call. All writes
    are dispatched to the event loop as background tasks and do not
    block the caller.

    Args:
        session_id: The session identifier for the call being recorded.
        client_payload: The original client→proxy request payload.
        proxy_payload: The processed proxy→provider request payload.
        response_payload: The assembled provider→client response.
        model: Optional model name to include in recording metadata.
        provider: Optional provider name to include in recording metadata.
    """
    if not session_id:
        return

    try:
        from proxy.session_recorder import SessionRecorder

        loop = asyncio.get_running_loop()
        recorder = SessionRecorder.from_config(_srv().config)

        if client_payload is not None:
            loop.create_task(
                recorder.record_request(
                    session_id, "client_to_proxy", client_payload,
                    model=model, provider=provider,
                )
            )

        if proxy_payload is not None:
            loop.create_task(
                recorder.record_request(
                    session_id, "proxy_to_provider", proxy_payload,
                    model=model, provider=provider,
                )
            )

        if response_payload is not None:
            # Try to parse string payload as JSON for consistent format
            if isinstance(response_payload, str):
                try:
                    parsed = json.loads(response_payload)
                except (json.JSONDecodeError, ValueError):
                    parsed = response_payload
            elif isinstance(response_payload, bytes):
                try:
                    parsed = json.loads(response_payload.decode("utf-8", errors="replace"))
                except (json.JSONDecodeError, ValueError):
                    parsed = response_payload.decode("utf-8", errors="replace")
            else:
                parsed = response_payload

            loop.create_task(
                recorder.record_response(
                    session_id, "provider_to_client", parsed,
                    model=model, provider=provider,
                )
            )
    except Exception as exc:
        try:
            _srv().logger.warning(
                "Failed to schedule session recording for %s: %s",
                session_id[:8] if session_id else "unknown",
                exc,
            )
        except Exception:
            pass


def _other_session_dispatch_active(
    srv,
    session_id: str | None,
    endpoint: str | None = None,
    now: float | None = None,
) -> bool:
    """True when *another* session holds a live dispatch in this endpoint.

    LP-0MVS9Y76R004B5M8: co-residency evidence at first-byte time. Prefill is
    serialised but prefill+decode batching is not, so an occupant that is
    *generating* halves a newcomer's prefill throughput. This helper answers
    "was another session's dispatch live while this prefill ran?" from the live
    dispatch records, complementing the admission-time ``busy_slots`` snapshot
    stamped on the request (the two are ORed by the sample recorder).

    Scope matches the admission gate: only records in the same *endpoint*
    scope count (endpoint-aware pools), and the requesting session's own
    record never makes its own dispatch contended. A record is live when it is
    ``active`` or holds an unexpired no-preemption lease — a released record is
    not consuming the gate.

    Fail-open: any error/missing state returns False (never blocks a stream
    and never fabricates a contended sample).
    """
    try:
        records = getattr(srv, "local_dispatch_records", None)
        if not isinstance(records, dict) or not records:
            return False
        _now = time.monotonic() if now is None else float(now)
        ep_scope = endpoint or ""
        for key, record in list(records.items()):
            if not isinstance(record, dict):
                continue
            key_endpoint = key[0] if isinstance(key, tuple) and key else ""
            if key_endpoint != ep_scope:
                continue
            owner = _dispatch_key_session_id(key)
            if not owner or owner == session_id:
                continue
            live = bool(record.get("active")) or float(
                record.get("expires_at") or 0.0
            ) > _now
            if live:
                return True
        return False
    except Exception:
        return False


def dispatch_sample_contended(
    srv,
    session_id: str | None,
    *,
    endpoint: str | None = None,
    admission_busy_slots: int | None = None,
    now: float | None = None,
) -> bool:
    """Co-residency flag for a first-byte calibration sample.

    LP-0MVS9Y76R004B5M8: a prefill observed while the gate was contended
    belongs in the contended calibration window. Two independent signals are
    ORed (either marks the sample contended):

    - the **admission-time** ``busy_slots`` snapshot stamped on the request
      (``>= 1``), and
    - a **first-byte-time live check** that *another* session's dispatch
      record is still active for the same endpoint
      (:func:`_other_session_dispatch_active`).

    Fail-open: an unparseable/absent snapshot contributes 0 and a missing
    record set contributes False, so a stream is never mis-tagged because
    observability state is missing.
    """
    try:
        busy = max(0, int(admission_busy_slots or 0))
    except (TypeError, ValueError):
        busy = 0
    if busy >= 1:
        return True
    return _other_session_dispatch_active(
        srv, session_id, endpoint=endpoint, now=now
    )
