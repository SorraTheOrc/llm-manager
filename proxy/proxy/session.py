"""
Session Coordination Module

Session routing orchestration, delta/fallback/single-flight/slot coordination,
session restore signal detection, and content streaming output.

Uses a lazy server import (_srv()) to access module-level state without
circular import issues.
"""

import asyncio
import json
import logging
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("llama-proxy.session")


# ---------------------------------------------------------------------------
# Lazy server import — avoids circular imports when server.py imports us
# ---------------------------------------------------------------------------
def _srv():
    import proxy.server as _m
    return _m


# ===================================================================
# Session observability state (initialized on import, but tests should
# monkeypatch via server module for isolation)
# ===================================================================

session_restore_observability: dict = {
    "restore_success_total": 0,
    "restore_fallback_total": {},
    "delta_payload_bytes_total": 0,
}

session_single_flight_observability: dict = {
    "queue_events_total": 0,
    "reject_events_total": 0,
    "duplicate_events_total": 0,
    "active_sessions_current": 0,
    "queue_depth_current": 0,
}

session_guardrail_observability: dict = {
    "guardrail_cutoff_total": 0,
    "guardrail_cutoff_reasons": {},
    "session_invalidation_total": 0,
    "session_invalidation_reasons": {},
}


# ===================================================================
# Observability recorders (access state via srv for test monkeypatch compat)
# ===================================================================

def _record_restore_success() -> None:
    srv = _srv()
    try:
        srv.session_restore_observability["restore_success_total"] = (
            int(srv.session_restore_observability.get("restore_success_total", 0))
            + 1
        )
    except Exception:
        pass


def _record_restore_fallback(reason: str) -> None:
    if not reason:
        return
    srv = _srv()
    try:
        bucket = srv.session_restore_observability.setdefault(
            "restore_fallback_total", {}
        )
        bucket[reason] = int(bucket.get(reason, 0)) + 1
    except Exception:
        pass


def _record_delta_payload_bytes(value: int) -> None:
    if value <= 0:
        return
    srv = _srv()
    try:
        srv.session_restore_observability["delta_payload_bytes_total"] = (
            int(srv.session_restore_observability.get("delta_payload_bytes_total", 0))
            + int(value)
        )
    except Exception:
        pass


def _record_single_flight_queue() -> None:
    srv = _srv()
    try:
        srv.session_single_flight_observability["queue_events_total"] = (
            int(srv.session_single_flight_observability.get("queue_events_total", 0))
            + 1
        )
    except Exception:
        pass


def _record_single_flight_reject() -> None:
    srv = _srv()
    try:
        srv.session_single_flight_observability["reject_events_total"] = (
            int(
                srv.session_single_flight_observability.get(
                    "reject_events_total", 0
                )
            )
            + 1
        )
    except Exception:
        pass


def _record_guardrail_cutoff(reason: str) -> None:
    if not reason:
        return
    srv = _srv()
    try:
        srv.session_guardrail_observability["guardrail_cutoff_total"] = (
            int(
                srv.session_guardrail_observability.get(
                    "guardrail_cutoff_total", 0
                )
            )
            + 1
        )
        bucket = srv.session_guardrail_observability.setdefault(
            "guardrail_cutoff_reasons", {}
        )
        bucket[reason] = int(bucket.get(reason, 0)) + 1
    except Exception:
        pass


def _record_session_invalidation(reason: str) -> None:
    if not reason:
        return
    srv = _srv()
    try:
        srv.session_guardrail_observability["session_invalidation_total"] = (
            int(
                srv.session_guardrail_observability.get(
                    "session_invalidation_total", 0
                )
            )
            + 1
        )
        bucket = srv.session_guardrail_observability.setdefault(
            "session_invalidation_reasons", {}
        )
        bucket[reason] = int(bucket.get(reason, 0)) + 1
    except Exception:
        pass


# ===================================================================
# Session restore signal detection
# ===================================================================

def _detect_restore_signal_from_log_slice(
    log_path: Path,
    start_offset: int,
) -> bool:
    """Return True when restore evidence exists in newly appended log bytes."""
    if not log_path.exists():
        return False
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            f.seek(max(0, int(start_offset)))
            data = f.read()
    except Exception:
        return False

    if not data:
        return False

    text = data.lower()
    phrases = (
        "restored context checkpoint",
        "load_session",
        "session restore",
        "restore session",
        "loading kv cache",
        "kv cache restored",
    )
    return any(p in text for p in phrases)


def _detect_restore_signal_from_llama_log(
    session_id: str | None,
    log_path: Path | None = None,
    lookback_lines: int = 400,
) -> bool:
    """Best-effort compatibility signal from llama-server logs.

    Prefer session-id-specific lines when available.
    """
    srv = _srv()

    if not session_id:
        return False

    target_path = log_path or srv._resolve_log_path("llama")
    if not target_path.exists():
        return False

    try:
        with open(target_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-max(1, int(lookback_lines)):]
    except Exception:
        return False

    sid = str(session_id).strip()
    sid_lower = sid.lower()
    phrases = (
        "load_session",
        "session restore",
        "restore session",
        "loading kv cache",
        "kv cache restored",
        "restored context checkpoint",
    )

    for line in reversed(lines):
        text = line.strip().lower()
        if sid_lower in text and any(p in text for p in phrases):
            return True

    # Fallback: if no session id appears in log format, accept recent
    # restore phrases.
    return any(
        any(p in line.strip().lower() for p in phrases) for line in lines
    )


# ===================================================================
# Log path resolution
# ===================================================================

def _resolve_log_path(source: str = "proxy") -> Path:
    """Resolve the log file path for a given source.

    Args:
        source: Either 'proxy' for proxy.log or 'llama' for llama-server.log

    Returns:
        Path to the requested log file
    """
    srv = _srv()
    if source == "llama":
        if srv.log_dir:
            return srv.log_dir / "llama-server.log"
        else:
            return Path(__file__).parent / "logs" / "llama-server.log"
    else:
        if srv.log_dir:
            return srv.log_dir / "proxy.log"
        else:
            return Path(__file__).parent / "logs" / "proxy.log"


# ===================================================================
# Content extraction from SSE chunks
# ===================================================================


def extract_streamed_content_from_chunk(chunk_str: str) -> str | None:
    """Extract concatenated delta.content and delta.reasoning_content strings
    from an SSE chunk.

    Returns the concatenated content (may include newlines as provided by the
    delta values) or None if no parseable content is found.
    Handles both 'content' and 'reasoning_content' fields used by models like
    Qwen during their thinking/reasoning phase.
    """
    if not chunk_str:
        return None
    try:
        contents: list[str] = []
        # First attempt: parse lines prefixed with 'data:' (SSE style)
        for line in chunk_str.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("data:"):
                payload = line[len("data:"):].strip()
                try:
                    j = json.loads(payload)
                except Exception:
                    continue
                if isinstance(j, dict):
                    choices = j.get("choices") or []
                    for choice in choices:
                        if not isinstance(choice, dict):
                            continue
                        delta = choice.get("delta") or {}
                        if isinstance(delta, dict):
                            for key in ("reasoning_content", "content"):
                                content_piece = delta.get(key)
                                if content_piece is not None:
                                    contents.append(str(content_piece))
        if contents:
            return "".join(contents)

        # Second attempt: try to parse the whole chunk as JSON
        s = chunk_str.strip()
        if s:
            try:
                j = json.loads(s)
                if isinstance(j, dict):
                    choices = j.get("choices") or []
                    for choice in choices:
                        if not isinstance(choice, dict):
                            continue
                        delta = choice.get("delta") or {}
                        if isinstance(delta, dict):
                            for key in ("reasoning_content", "content"):
                                content_piece = delta.get(key)
                                if content_piece is not None:
                                    contents.append(str(content_piece))
                if contents:
                    return "".join(contents)
            except Exception:
                pass
    except Exception:
        pass
    return None


def extract_streamed_assistant_message_from_sse(
    sse_text: str,
) -> dict[str, Any] | None:
    """Reconstruct an assistant message from streaming SSE text.

    Collects ``content``, ``reasoning_content``, and streamed ``tool_calls``
    deltas so the persisted session history retains the same token-bearing
    fields that were present in the upstream response.
    """
    if not sse_text:
        return None

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, Any]] = {}

    def _merge_tool_call(target: dict[str, Any], delta: dict[str, Any]) -> None:
        if not isinstance(delta, dict):
            return
        if delta.get("id") and not target.get("id"):
            target["id"] = str(delta["id"])
        if delta.get("type") and not target.get("type"):
            target["type"] = str(delta["type"])
        function_delta = delta.get("function")
        if isinstance(function_delta, dict):
            function_target = target.setdefault("function", {})
            name = function_delta.get("name")
            if isinstance(name, str) and name and not function_target.get("name"):
                function_target["name"] = name
            arguments = function_delta.get("arguments")
            if arguments is not None:
                function_target["arguments"] = str(function_target.get("arguments", "")) + str(arguments)

    try:
        for line in sse_text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                j = json.loads(payload)
            except Exception:
                continue
            if not isinstance(j, dict):
                continue
            for choice in j.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                content = delta.get("content")
                if content is not None:
                    content_parts.append(str(content))
                reasoning = delta.get("reasoning_content")
                if reasoning is not None:
                    reasoning_parts.append(str(reasoning))
                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list):
                    for fallback_index, tool_call in enumerate(tool_calls):
                        if not isinstance(tool_call, dict):
                            continue
                        raw_index = tool_call.get("index", fallback_index)
                        try:
                            tool_index = int(raw_index)
                        except Exception:
                            tool_index = fallback_index
                        target = tool_calls_by_index.setdefault(
                            tool_index,
                            {"function": {}},
                        )
                        _merge_tool_call(target, tool_call)
    except Exception:
        return None

    if not (content_parts or reasoning_parts or tool_calls_by_index):
        return None

    assistant_message: dict[str, Any] = {"role": "assistant"}
    if content_parts:
        assistant_message["content"] = "".join(content_parts)
    if reasoning_parts:
        assistant_message["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls_by_index:
        assistant_message["tool_calls"] = [
            tool_calls_by_index[index] for index in sorted(tool_calls_by_index)
        ]
    return assistant_message


# ===================================================================
# Content-only console handler
# ===================================================================

class ContentOnlyConsoleHandler(logging.StreamHandler):
    """Console handler for streaming-related log records.

    For log records whose formatted message begins with the prefix
    "STREAM CHUNK | ", this handler **suppresses** console output entirely
    (the raw JSON continues to be logged to file handlers only).

    For other records (e.g., lifecycle log lines like ``Stream started:``,
    ``Stream finished:``, ``Stream error:``), normal formatting is used.

    This is intentionally a no-op for STREAM CHUNK records to prevent
    interleaved content in the console when multiple streaming responses
    are active simultaneously (LP-0MR90HJED005WI1Z).
    """

    PREFIX = "STREAM CHUNK | "

    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover
        try:
            msg = record.getMessage()
            if isinstance(msg, str) and msg.startswith(self.PREFIX):
                # Suppress STREAM CHUNK content from console output.
                # The raw JSON continues to be written to file handlers
                # independently (LP-0MR90HJED005WI1Z).
                return
            super().emit(record)
        except Exception:
            try:
                super().emit(record)
            except Exception:
                pass


# ===================================================================
# Slot directory and persistence helpers
# ===================================================================


def _ensure_slot_dir(slot_path: str | None) -> Path | None:
    if not slot_path:
        return None
    try:
        path = Path(slot_path)
        path.mkdir(parents=True, exist_ok=True)
        return path
    except Exception:
        return None


def _slot_persistence_enabled(slot_path: Path | str | None, slot_pool_size: int) -> bool:
    return bool(slot_path and slot_pool_size > 0)


# ---------------------------------------------------------------------------
# Slot persistence safeguards (LP-0MS91DHPZ001VWQO)
#
# llama-server serializes the whole KV cache on slot save/restore, so large
# contexts can take longer than the client timeout (ReadTimeout). A copy that
# never completes leaves the GPU busy with idle slots, degrading all local
# inference. These safeguards are proxy-side only (no llama.cpp changes):
#
#   1. Context-size gating: skip persistence when the request context exceeds
#      ``session_slot_max_prompt_tokens``.
#   2. Adaptive timeout: scale the save/restore timeout with context size
#      (``session_slot_timeout_per_token_seconds``, capped at
#      ``session_slot_max_timeout_seconds``).
#   3. Circuit breaker: after ``session_slot_max_consecutive_failures``
#      failures, stop issuing save/restore for a slot until the cooldown
#      (``session_slot_failure_cooldown_seconds``) expires.
# ---------------------------------------------------------------------------

_slot_failure_state: dict[int, tuple[int, float]] = {}
"""{slot_id: (consecutive_failures, last_failure_epoch)} for the circuit breaker."""


def _record_slot_success(slot_id: int) -> None:
    """Reset the failure state for *slot_id* after a successful save/restore."""
    _slot_failure_state.pop(slot_id, None)


def _record_slot_failure(slot_id: int) -> None:
    """Increment the consecutive-failure counter for *slot_id*."""
    count, _ = _slot_failure_state.get(slot_id, (0, time.time()))
    _slot_failure_state[slot_id] = (count + 1, time.time())


def _estimate_slot_prompt_tokens(
    body_json: dict | None,
    server_config: dict | None = None,
    model_config: dict | None = None,
) -> int:
    """Estimate request context tokens for slot persistence decisions.

    Uses the SAME shared tokenizer resolution chain as the routing estimate
    (``_get_tokenizer_for_model`` in provider.py, LP-0MSEQ71IF0003FRT): a
    named tokenizer on the model entry gives exact native counts (multiplier
    forced to 1.0), otherwise tiktoken + the server-level
    ``token_estimate_multiplier`` applies. This guarantees the persistence
    cap compares Qwen-native token counts consistently with the routing
    clamp (LP-0MSEGPO77005CYCQ F2, AC3).

    Args:
        body_json: Parsed request body.
        server_config: Server config section (may carry
            ``token_estimate_multiplier`` for the fallback path).
        model_config: Optional model entry config (may carry
            ``tokenizer: <name>``). When None, resolves to the
            server-level multiplier fallback (no native tokenizer).
    """
    if not isinstance(body_json, dict):
        return 0
    from proxy.provider import (
        _estimate_prompt_tokens_for_routing,
        _get_tokenizer_for_model,
    )

    tokenizer, multiplier = _get_tokenizer_for_model(model_config, server_config or {})
    estimate = _estimate_prompt_tokens_for_routing(body_json, tokenizer=tokenizer) or 0
    if multiplier != 1.0:
        estimate = int(estimate * multiplier)
    return estimate


def _slot_in_failure_cooldown(slot_id: int, server_config: dict) -> bool:
    """True when a slot has exceeded the failure threshold within the cooldown window."""
    failures, last_fail = _slot_failure_state.get(slot_id, (0, 0.0))
    max_failures = int(server_config.get("session_slot_max_consecutive_failures", 3) or 3)
    cooldown = float(server_config.get("session_slot_failure_cooldown_seconds", 300.0) or 300.0)
    if failures < max_failures:
        return False
    remaining = cooldown - (time.time() - last_fail)
    if remaining > 0:
        logger.warning(
            "slot persistence disabled slot=%s consecutive_failures=%s cooldown_remaining=%.0fs",
            slot_id, failures, remaining,
        )
        # LP-0MW3GKZDW000WSKV AC3: count the skip so a slot stuck in cooldown
        # is measurable on /metrics (a rising per-slot counter) alongside the
        # warning line, without raising the log level. A gated save/restore
        # leaves no slot_save success trace, so the counter is the only
        # non-log signal of the degradation to full cold re-prefill.
        try:
            from proxy.metrics import record_slot_persistence_cooldown_skip

            record_slot_persistence_cooldown_skip(slot_id)
        except Exception:
            pass
        return True
    # Cooldown expired - allow retries again
    _slot_failure_state.pop(slot_id, None)
    return False


def _truncate_body(body: str, maxlen: int = 500) -> str:
    """Truncate *body* to *maxlen* characters, appending '...' if truncated.

    Used when logging HTTP response bodies to prevent sensitive data
    (conversation content, model responses) from flooding logs.
    """
    if len(body) <= maxlen:
        return body
    return body[:maxlen] + "..."


def _slot_busy_state_snapshot(
    slot_id: int | None = None,
    exclude_session: str | None = None,
) -> dict:
    """Snapshot proxy-side load state used to judge slot busyness.

    Returns a JSON-serializable dict with:

    - ``active_queries``: total in-flight queries (local + remote backends).
    - ``local_active_queries``: in-flight queries on the local backend.
    - ``active_sessions``: sessions holding an *active* dispatch lease
      (a request currently in flight on the local backend), excluding
      *exclude_session* when provided.
    - ``slot_busy``: whether *slot_id*'s owning session has an active
      dispatch lease (a request in flight on that slot).

    Correlation evidence (LP-0MSI1RWLM007N367 F1): slot save/restore
    ReadTimeouts cluster when other local streams are active — llama-server
    serializes each KV-cache copy behind its slot work, so a save issued
    while another slot is generating can exceed the adaptive timeout. This
    snapshot gives the correlation script (and the F3 load gate) a concrete
    busy definition from proxy-side state, with no extra llama-server calls.

    *exclude_session* is used by the F3 load gate so the requesting
    session's own active lease does not make the slot look busy (the gate
    must reflect *other* sessions' load).
    """
    state = {
        "active_queries": 0,
        "local_active_queries": 0,
        "active_sessions": 0,
        "slot_busy": False,
    }
    try:
        srv = _srv()
    except Exception:
        return state
    try:
        state["active_queries"] = int(
            getattr(srv, "active_queries", 0) or 0
        )
    except Exception:
        pass
    try:
        state["local_active_queries"] = int(
            getattr(srv, "local_active_queries", 0) or 0
        )
    except Exception:
        pass
    try:
        records = getattr(srv, "local_dispatch_records", None)
        if isinstance(records, dict):
            state["active_sessions"] = sum(
                1
                for owner, rec in records.items()
                if isinstance(rec, dict)
                and rec.get("active")
                and owner != exclude_session
            )
            if slot_id is not None:
                owner = None
                for sid, owner_id in _slot_owners.items():
                    if sid == slot_id:
                        owner = owner_id
                        break
                if owner is not None and owner in records:
                    rec = records.get(owner)
                    state["slot_busy"] = bool(
                        isinstance(rec, dict) and rec.get("active")
                    )
    except Exception:
        pass
    return state


#: Deferred snapshots (LP-0MXMI4T8N006NR8B AC2). When the load-aware gate skips a
#: save because another session is streaming, the KV cache it would have captured
#: is dropped outright — measured 2026-12-14: **276** `slot_busy` skips, and the
#: snapshot that survives is eviction-only, so a returning session's snapshot
#: covers a median **12 %** of its prompt. A deferral keeps the intent instead of
#: discarding it: the save is retried the next time the pool is idle, and dropped
#: with a named reason if it never is.
#:
#: Keyed by ``(session_id, slot_id)`` so a session that is skipped twice collapses
#: to one pending save (the latest wins — an older snapshot of the same session is
#: strictly less useful). Bounded by ``session_slot_deferred_save_ttl_seconds``.
_deferred_slot_saves: dict[tuple[str, int], dict] = {}

#: Default lifetime of a deferred save. Long enough to cover a busy decode window
#: (the observed `slot_busy` skips cluster inside minutes), short enough that a
#: pending entry cannot pin memory or surprise a much later eviction.
DEFAULT_DEFERRED_SAVE_TTL_SECONDS = 900.0


def _deferred_save_ttl(server_config: dict | None) -> float:
    """Resolve ``session_slot_deferred_save_ttl_seconds`` (default 900)."""
    try:
        raw = (server_config or {}).get(
            "session_slot_deferred_save_ttl_seconds", DEFAULT_DEFERRED_SAVE_TTL_SECONDS
        )
        value = float(raw)
    except (TypeError, ValueError, AttributeError):
        return DEFAULT_DEFERRED_SAVE_TTL_SECONDS
    return value if value >= 0 else DEFAULT_DEFERRED_SAVE_TTL_SECONDS


def record_deferred_slot_save(
    session_id: str | None,
    slot_id: int | None,
    *,
    estimated_tokens: int | None = None,
    server_config: dict | None = None,
    endpoint: str | None = None,
    now: float | None = None,
) -> bool:
    """Remember that *session_id*'s snapshot still needs saving.

    Returns True when an entry was recorded (or refreshed). Never raises: a
    bookkeeping failure must not turn a skipped save into a failed request.
    """
    if not session_id or slot_id is None:
        return False
    try:
        stamp = time.time() if now is None else float(now)
        ttl = _deferred_save_ttl(server_config)
        _deferred_slot_saves[(session_id, int(slot_id))] = {
            "session_id": session_id,
            "slot_id": int(slot_id),
            # The directory the snapshot belongs to. A deferral is only
            # meaningful for the same store it was skipped in, so the flush never
            # writes into a directory that has since changed (config reload,
            # another deployment, or another test's tmp_path).
            "slot_dir": str(_ensure_slot_dir((server_config or {}).get("session_slot_save_path")) or ""),
            "estimated_tokens": estimated_tokens,
            "endpoint": endpoint,
            "recorded_at": stamp,
            "deadline": stamp + ttl,
        }
        logger.info(
            "slot_persistence_deferred session=%s slot=%s estimated_tokens=%s "
            "ttl_s=%.0f reason=slot_busy",
            session_id[:8] if session_id else "unknown",
            slot_id,
            estimated_tokens if estimated_tokens is not None else "unknown",
            ttl,
        )
        return True
    except Exception:  # pragma: no cover - defensive
        return False


def pending_deferred_slot_saves() -> list[dict]:
    """Snapshot of the deferral registry (diagnostics and tests)."""
    return [dict(entry) for entry in _deferred_slot_saves.values()]


def clear_deferred_slot_saves() -> None:
    """Forget every deferral (tests and process reset)."""
    _deferred_slot_saves.clear()


def _expire_deferred_slot_saves(now: float | None = None) -> list[dict]:
    """Drop expired deferrals, returning them so the caller can log them."""
    stamp = time.time() if now is None else float(now)
    expired = [
        entry for entry in _deferred_slot_saves.values() if entry["deadline"] <= stamp
    ]
    for entry in expired:
        _deferred_slot_saves.pop((entry["session_id"], entry["slot_id"]), None)
    return expired


def _slot_persistence_skip_when_busy(
    server_config: dict,
    slot_id: int | None,
    session_id: str | None = None,
) -> bool:
    """Return True when the load-aware gate says persistence should be skipped.

    Implements the F3 busy-signal decision (LP-0MSI1RWLM007N367 F3, per the
    F1 decision record): skip slot save/restore when another local session is
    actively streaming — llama-server serializes each KV-cache copy behind
    its slot work, so saves issued under concurrent load exceed the adaptive
    timeout. The signal is proxy-side dispatch-lease state (no llama-server
    calls); the requesting session's own lease is excluded.

    Disabled when ``session_slot_skip_when_busy`` is false. The gate is
    enabled explicitly by the deployed config (``proxy/config.yaml`` sets
    ``session_slot_skip_when_busy: true``); a non-dict *server_config* or an
    absent key is treated as gate-off so `_build_slot_context` does not
    depend on ambient global server state unless the feature is opted in.
    """
    if not isinstance(server_config, dict):
        return False
    if not server_config.get("session_slot_skip_when_busy", False):
        return False
    busy = _slot_busy_state_snapshot(slot_id, exclude_session=session_id)
    return busy["active_sessions"] > 0


#: Last failure class per ``(action, slot_id)`` for the immediately preceding
#: call. Deliberately tiny and single-entry-per-slot: it exists so a caller can
#: ask "did that save fail *because of a timeout*" without changing the widely
#: used boolean signature of :func:`_call_slot_endpoint`.
_last_slot_call_failure: dict[tuple[str, int], str] = {}


def _set_last_slot_call_failure(action: str, slot_id: int, exc_type: str | None) -> None:
    """Record (or clear) the failure class of the last slot call."""
    key = (str(action), int(slot_id))
    if exc_type is None:
        _last_slot_call_failure.pop(key, None)
    else:
        _last_slot_call_failure[key] = exc_type


def slot_call_failed_with_timeout(action: str, slot_id: int) -> bool:
    """True when the last *action* on *slot_id* failed with a timeout class."""
    exc_type = _last_slot_call_failure.get((str(action), int(slot_id)))
    return bool(exc_type) and "timeout" in exc_type.lower()


async def _call_slot_endpoint(
    llama_port: int,
    slot_id: int,
    action: str,
    filename: str,
    timeout: float,
    model: str | None = None,
    endpoint: str | None = None,
    source: str = "unknown",
    session_id: str | None = None,
) -> bool:
    """Make a slot save/restore HTTP call to llama-server.

    When *endpoint* is provided (a full ``http://host:port`` URL), the
    save/restore targets that specific llama-server instance
    (LP-0MRPILSMW004T4H8). Otherwise the legacy
    ``http://localhost:{llama_port}`` URL is used.

    Slot-persistence latch (LP-0MW3EECKY0083S7L): when
    ``srv.slot_persistence_disabled`` is set (the live backend was adopted
    without ``--slot-save-path``, or it answered 501 for a slot action), the
    call returns False without contacting the server. A 501 is reported as
    exactly one WARNING carrying the remediation and latches the flag — it is
    never logged as a routine per-request warning.

    Improved logging (LP-0MQWXX17C005BX1E):
    - Exceptions include the exception type name in the warning message so
      empty __str__ values never produce empty error fields.
    - Non-200 responses are logged at WARNING with status code and a truncated
      (≤500 char) response body.
    - A DEBUG-level log with exc_info=True is emitted for every exception,
      capturing the full stack trace for post-hoc diagnosis.

    Failure-path instrumentation (LP-0MSI1RWLM007N367 F1): every failed
    save/restore logs the elapsed time at timeout, the applied timeout, and a
    proxy-side busy-state snapshot (``_slot_busy_state_snapshot``) so the
    correlation script can prove whether the failure was load-starved. The
    success path logs elapsed time at DEBUG for latency measurement.

    Failures feed the circuit breaker (``_slot_failure_state``) so repeated
    timeouts disable persistence for the slot instead of piling doomed
    KV-cache copies onto the GPU (LP-0MS91DHPZ001VWQO).

    *source* names the call path that issued the request (``router`` or
    ``eviction``) and is appended to every log line. Both paths reach this
    helper, so without it a ``slot_save failed`` line could not be attributed
    to a path — the measurement error behind the 2026-10-29..31 "66 %
    router-path failure" reading, which was mostly eviction saves
    (LP-0MVVX6RM3001P4EY).

    Every issued attempt and failure is counted on /metrics
    (LP-0MW3GKZDW000WSKV): attempts carry ``action``+``outcome``
    (success/failure), failures carry ``action``+``cause`` (exception class
    name or ``http_<status>``), and *session_id* — when available — is
    appended to the failure log lines as an additive ``session=`` field that
    leaves the existing ``slot_save failed slot=<n> error=<cause>`` prefix
    parseable by ``scripts/slot_persistence_harness.py`` (the failure line
    stays backwards-compatible; the new field is purely additive).
    """
    from proxy.metrics import (
        SLOT_PERSISTENCE_OUTCOME_FAILURE,
        SLOT_PERSISTENCE_OUTCOME_SUCCESS,
        record_slot_persistence_attempt,
        record_slot_persistence_failure,
    )

    if not filename:
        return False
    srv = _srv()
    # Explicit ``is True``: the latch is only ever set to a real ``True``;
    # an explicit identity check keeps mock/sentinel srv objects (which may
    # auto-generate arbitrary attributes) from tripping the guard.
    if getattr(srv, "slot_persistence_disabled", False) is True:
        # LP-0MW3EECKY0083S7L: the live backend cannot persist slots — it was
        # adopted without --slot-save-path or answered 501 for a slot action.
        # The condition was already reported once as a single WARNING; never
        # issue another save/restore call for this backend generation.
        return False
    url = f"http://localhost:{llama_port}/slots/{slot_id}?action={action}"
    if endpoint:
        url = f"{endpoint.rstrip('/')}/slots/{slot_id}?action={action}"
    payload = {"filename": Path(filename).name}
    if model:
        payload["model"] = model
    client = srv._http_client if srv._http_client else httpx.AsyncClient(timeout=timeout)
    start = time.monotonic()
    try:
        response = await client.post(url, json=payload, timeout=timeout)
        elapsed = time.monotonic() - start
        if getattr(response, "status_code", None) == 501:
            # LP-0MW3EECKY0083S7L: 501 means "server does not support slot
            # actions" — the launch omitted --slot-save-path. Latch slot
            # persistence off with exactly one WARNING carrying the
            # remediation; every further save/restore returns early. A 501 is
            # never logged as a routine per-request warning again.
            try:
                srv.slot_persistence_disabled = True
            except Exception:
                pass
            try:
                record_slot_persistence_failure(action, "http_501")
                record_slot_persistence_attempt(
                    action, SLOT_PERSISTENCE_OUTCOME_FAILURE
                )
            except Exception:
                pass
            _set_last_slot_call_failure(action, slot_id, "http_501")
            srv.logger.warning(
                "slot_%s rejected with 501: server does not support slot "
                "actions — slot persistence disabled; --slot-save-path must "
                "be passed at llama-server launch; further save/restore "
                "attempts skipped for this backend generation (slot=%s "
                "source=%s session=%s)",
                action,
                slot_id,
                source,
                session_id or "unknown",
            )
            return False
        if getattr(response, "status_code", None) != 200:
            body = getattr(response, "text", "")
            busy = _slot_busy_state_snapshot(slot_id)
            srv.logger.warning(
                "slot_%s failed slot=%s status=%s body=%s elapsed=%.1fs timeout=%.1fs busy=%s source=%s session=%s",
                action,
                slot_id,
                response.status_code,
                _truncate_body(body),
                elapsed,
                timeout,
                json.dumps(busy),
                source,
                session_id or "unknown",
            )
            _record_slot_failure(slot_id)
            # LP-0MW3GKZDW000WSKV: count the failure by cause
            # (``http_<status>``) and the attempt outcome, so a non-200
            # response is distinguishable from an exception failure on
            # /metrics and from a successful save.
            try:
                record_slot_persistence_failure(
                    action, f"http_{response.status_code}"
                )
                record_slot_persistence_attempt(action, SLOT_PERSISTENCE_OUTCOME_FAILURE)
            except Exception:
                pass
            return False
        _record_slot_success(slot_id)
        # LP-0MW3GKZDW000WSKV: a successful HTTP call counts one success
        # attempt; it never creates a failure-cause series.
        try:
            record_slot_persistence_attempt(action, SLOT_PERSISTENCE_OUTCOME_SUCCESS)
        except Exception:
            pass
        # Elapsed-time on success lets the correlation script measure real
        # save/restore latency vs the adaptive timeout (llama-server logs
        # lack timestamps; LP-0MSI1RWLM007N367 F1).
        srv.logger.debug(
            "slot_%s ok slot=%s elapsed=%.1fs timeout=%.1fs source=%s",
            action,
            slot_id,
            elapsed,
            timeout,
            source,
        )
        _set_last_slot_call_failure(action, slot_id, None)
        return True
    except asyncio.CancelledError:
        # A cancelled handler (client disconnect) while the slot-save HTTP call
        # is in flight: llama-server may still run the deferred SLOT_SAVE and
        # leave a .bin with no sidecar. Before LP-0MXIXXGIU001MEBY this left no
        # log line at all (CancelledError is a BaseException, not Exception).
        elapsed = time.monotonic() - start
        srv.logger.info(
            "slot_%s cancelled slot=%s elapsed=%.1fs timeout=%.1fs source=%s "
            "session=%s pairing=no_sidecar",
            action,
            slot_id,
            elapsed,
            timeout,
            source,
            session_id or "unknown",
        )
        _set_last_slot_call_failure(action, slot_id, "CancelledError")
        raise
    except Exception as exc:
        elapsed = time.monotonic() - start
        # Log exception type name in the warning so empty __str__ values
        # never produce an empty error field (LP-0MQWXX17C005BX1E).
        exc_type = type(exc).__name__
        detail = str(exc) if str(exc) else exc_type
        busy = _slot_busy_state_snapshot(slot_id)
        srv.logger.warning(
            "slot_%s failed slot=%s error=%s/%s elapsed=%.1fs timeout=%.1fs busy=%s source=%s session=%s",
            action,
            slot_id,
            exc_type,
            detail,
            elapsed,
            timeout,
            json.dumps(busy),
            source,
            session_id or "unknown",
        )
        # Feed the circuit breaker so repeated timeouts disable persistence.
        _record_slot_failure(slot_id)
        # LP-0MW3GKZDW000WSKV: count the failure by cause (the exception class
        # name the log line already carries) and the attempt outcome. A
        # failure is never also counted as a success attempt.
        try:
            record_slot_persistence_failure(action, exc_type)
            record_slot_persistence_attempt(action, SLOT_PERSISTENCE_OUTCOME_FAILURE)
        except Exception:
            pass
        # Debug log with full traceback for post-hoc diagnosis.
        srv.logger.debug(
            "slot_%s failed slot=%s",
            action,
            slot_id,
            exc_info=True,
        )
        # Expose the failure CLASS (LP-0MX69A1OG008IOLF): a client-side timeout
        # is the one failure where llama-server may still have written the file,
        # so the caller needs to tell it apart from a genuine failure before
        # deciding whether to reconcile against the disk.
        _set_last_slot_call_failure(action, slot_id, exc_type)
        return False
    finally:
        if not srv._http_client:
            try:
                await client.aclose()
            except Exception:
                pass


async def _restore_slot_snapshot(
    llama_port: int,
    slot_id: int,
    filename: str,
    timeout: float,
    model: str | None = None,
    endpoint: str | None = None,
    source: str = "unknown",
    session_id: str | None = None,
    *,
    server_config: dict | None = None,
    body_json: dict | None = None,
    estimated_tokens: int | None = None,
) -> bool:
    try:
        if not Path(filename).exists():
            return False
    except Exception:
        return False
    # Restore break-even gate (LP-0MXNUGC3H006THEC): skip a restore whose
    # predicted cached ratio does not clear the break-even threshold and fall
    # back to cold prefill. Inert when the virtual-slot scheduler is disabled
    # (no server_config, or the config key is absent).
    if server_config is not None:
        try:
            from proxy.virtual_slot_scheduler import gate_restore

            prompt_tokens = int(estimated_tokens or 0)
            if prompt_tokens <= 0 and isinstance(body_json, dict):
                prompt_tokens = _estimate_slot_prompt_tokens(body_json, server_config)
            messages = body_json.get("messages") if isinstance(body_json, dict) else None
            decision = gate_restore(
                session_id,
                filename,
                prompt_tokens,
                server_config,
                incoming_messages=len(messages) if isinstance(messages, list) else None,
            )
            if not decision.restore:
                return False
        except Exception:
            logger.debug("virtual slot restore gate failed", exc_info=True)
    restored = await _call_slot_endpoint(
        llama_port,
        slot_id,
        "restore",
        filename,
        timeout,
        model=model,
        endpoint=endpoint,
        source=source,
        session_id=session_id,
    )
    if server_config is not None:
        try:
            from proxy.virtual_slot_scheduler import (
                get_scheduler,
                note_restore_outcome,
            )

            note_restore_outcome(session_id, restored=restored, server_config=server_config)
            if restored:
                scheduler = get_scheduler(server_config)
                if scheduler is not None and session_id:
                    scheduler.touch_snapshot(session_id)
        except Exception:
            logger.debug("virtual slot restore outcome failed", exc_info=True)
    return restored


async def _save_slot_snapshot(
    llama_port: int,
    slot_id: int,
    filename: str,
    timeout: float,
    model: str | None = None,
    endpoint: str | None = None,
    source: str = "unknown",
    session_id: str | None = None,
) -> bool:
    return await _call_slot_endpoint(
        llama_port,
        slot_id,
        "save",
        filename,
        timeout,
        model=model,
        endpoint=endpoint,
        source=source,
        session_id=session_id,
    )


#: How long the timeout reconciliation waits for a timed-out save's file to
#: stop growing before deciding it is incomplete. Bounded on purpose: a save
#: path must never block the request pipeline (LP-0MX69A1OG008IOLF).
_RECONCILE_STABILITY_SECONDS = 0.25


def reconcile_timed_out_save(filename: str | None) -> int | None:
    """Bytes on disk when a timed-out save demonstrably completed, else ``None``.

    llama-server joins the basename onto its own cache directory, and the proxy's
    save call is the only thing that writes it, so a present, non-empty and
    **size-stable** file means the write finished even though the HTTP response
    never arrived. Anything else (absent, empty, still growing, unreadable)
    returns ``None`` so the caller leaves today's behaviour untouched and records
    the abandonment instead.
    """
    if not filename:
        return None
    path = Path(filename)
    if not path.is_absolute():
        # A basename is resolved by llama-server; without the configured save
        # directory there is nothing to check, so do not guess.
        return None
    try:
        first = path.stat().st_size
        if first <= 0:
            return None
        time.sleep(_RECONCILE_STABILITY_SECONDS)
        second = path.stat().st_size
    except OSError:
        return None
    if second != first or second <= 0:
        return None
    return second


def _reconcile_slot_save_after_timeout(
    slot_id: int | None,
    filename: str | None,
    session_id: str | None,
    source: str,
) -> bool:
    """Reconcile a client-side save timeout against the snapshot on disk.

    Shared by the completion, deferred and eviction save paths; the router has
    the same check inline. Only a timeout failure is reconciled, and only a
    present, non-empty, size-stable snapshot counts as saved
    (LP-0MX69A1OG008IOLF).
    """
    if slot_id is None or not filename:
        return False
    try:
        if not slot_call_failed_with_timeout("save", int(slot_id)):
            return False
    except Exception:
        return False
    reconciled = reconcile_timed_out_save(filename)
    short = session_id[:8] if session_id else "unknown"
    if reconciled:
        logger.info(
            "slot_save reconciled session=%s slot=%s "
            "reason=read_timeout_but_snapshot_present size=%s source=%s",
            short,
            slot_id,
            reconciled,
            source,
        )
        return True
    logger.info(
        "slot_save abandoned session=%s slot=%s "
        "reason=read_timeout_and_no_stable_snapshot source=%s",
        short,
        slot_id,
        source,
    )
    return False


def _slot_timeout_for_estimate(
    server_config: dict | None, estimated_tokens: int | None
) -> float:
    """The configured adaptive save/restore timeout for a context estimate.

    ``base + session_slot_timeout_per_token_seconds * estimated`` capped at
    ``session_slot_max_timeout_seconds``. With no estimate (or no per-token
    knob) the static base is returned unchanged, matching
    ``_build_slot_context``.
    """
    cfg = server_config if isinstance(server_config, dict) else {}
    try:
        base = float(cfg.get("session_slot_timeout_seconds", 3.0) or 3.0)
    except (TypeError, ValueError):
        base = 3.0
    try:
        per_token = float(cfg.get("session_slot_timeout_per_token_seconds", 0.0) or 0.0)
    except (TypeError, ValueError):
        per_token = 0.0
    try:
        estimate = int(estimated_tokens or 0)
    except (TypeError, ValueError):
        estimate = 0
    if per_token <= 0.0 or estimate <= 0:
        return base
    try:
        max_timeout = float(cfg.get("session_slot_max_timeout_seconds", 60.0) or 60.0)
    except (TypeError, ValueError):
        max_timeout = 60.0
    return min(base + per_token * estimate, max_timeout)


def _recorded_eviction_prompt_tokens(
    session_id: str | None, server_config: dict | None = None
) -> int:
    """Measured prompt tokens for an evicted/completed session (``0`` unknown).

    The save paths with no request body cannot estimate the slot's context size
    themselves. Without an estimate the adaptive timeout degrades to the static
    base (``session_slot_timeout_seconds``, 3.0 s deployed) and large snapshots
    ReadTimeout (LP-0MVVX6RM3001P4EY). The session's recorded measured prefix
    is the same trustworthy token count the sidecar writer uses, so the save
    plan feeds it into the existing adaptive formula rather than introducing a
    new tuning value.

    When a post-measurement divergence corrected the routing prefix to zero
    (``_apply_divergence_ceiling``) the snapshot still holds the whole measured
    prompt, so — with ``local_residency_sidecar_full_coverage_enabled`` on — the
    uncapped sidecar measurement is the fallback, exactly as the sidecar writer
    does (LP-0MXB3EIRL00627QL). That stops a fully-prefilled slot from being
    saved with the 3 s base timeout and stranding the snapshot. Returns ``0``
    when nothing is measured, keeping the base timeout for an unknown context.
    """
    if not session_id:
        return 0
    try:
        from proxy.provider import (
            get_recorded_prompt_prefix,
            get_sidecar_prefix_measurement,
        )

        model = getattr(_srv(), "current_model", None)
        if not model:
            return 0
        recorded = get_recorded_prompt_prefix(model, session_id)
        if recorded:
            tokens, _fingerprints = recorded
            value = int(tokens or 0)
            if value > 0:
                return value
        try:
            from proxy.slot_cache_ratio import full_coverage_enabled

            if full_coverage_enabled(server_config):
                uncapped = get_sidecar_prefix_measurement(model, session_id)
                if uncapped:
                    return int(uncapped[0] or 0)
        except Exception:
            pass
        return 0
    except Exception:
        return 0


def plan_eviction_snapshot(
    session_id: str | None,
    server_config: dict,
    *,
    endpoint: str | None = None,
) -> tuple[int, str, float] | None:
    """Resolve ``(slot_id, filename, timeout)`` for an evicted session's save.

    Runs the *existing* persistence gates through ``_build_slot_context`` —
    pool size / ``_slot_persistence_enabled``, ``session_slot_skip_when_busy``,
    the context-size cap and the per-slot failure circuit breaker — so an
    eviction never introduces a second save path or bypasses a safeguard.

    Returns ``None`` when persistence is gated off *or* when the session owns
    no slot. The second condition matters: ``_build_slot_context`` assigns a
    free slot on demand, and an eviction must never allocate one just to save
    an empty cache into it.

    Call this **before** releasing the session's slot assignment (the plan
    needs the assignment it is about to save).
    """
    if not session_id:
        return None
    try:
        if _assigned_slot_for_session(session_id, endpoint=endpoint) is None:
            return None
        slot_id, filename, timeout = _build_slot_context(
            server_config,
            session_id,
            None,
            endpoint=endpoint,
            estimated_tokens=_recorded_eviction_prompt_tokens(
                session_id, server_config
            ),
        )
    except Exception:
        return None
    if slot_id is None or not filename:
        return None
    return int(slot_id), str(filename), float(timeout)


#: Per-session bookkeeping for the completion save (LP-0MXNI4MCY000Q1NL): the
#: monotonic time of the last completion save, so a busy session cannot turn every
#: turn into a KV-cache write. A save costs 0.13-0.58 s p50 at 38-100k tokens
#: (LP-0MVKU2ID0005FOJN), which is why the interval exists at all.
_last_completion_save: dict[str, float] = {}


def _completion_save_enabled(server_config: dict | None) -> bool:
    """Whether a served local turn refreshes the session's snapshot (default on)."""
    try:
        return bool((server_config or {}).get("session_slot_completion_save_enabled", True))
    except Exception:  # pragma: no cover - defensive
        return True


def _completion_save_interval(server_config: dict | None) -> float:
    """Resolve ``session_slot_completion_save_min_interval_seconds`` (default 60)."""
    try:
        value = float(
            (server_config or {}).get(
                "session_slot_completion_save_min_interval_seconds", 60.0
            )
        )
    except (TypeError, ValueError, AttributeError):
        return 60.0
    return max(0.0, value)


def clear_completion_save_state() -> None:
    """Forget the per-session interval bookkeeping (tests and process reset)."""
    _last_completion_save.clear()


async def save_slot_on_turn_completion(
    session_id: str | None,
    server_config: dict,
    *,
    endpoint: str | None = None,
    now: float | None = None,
    plan: tuple[int, str, float] | None = None,
) -> dict:
    """Refresh the session's KV snapshot after a served local turn.

    LP-0MXNI4MCY000Q1NL. Snapshots used to be written **only on eviction**, so by
    the time one was taken the recorded prefix was old: measured 2026-12-14, seed
    coverage (`stored_messages / incoming_messages`) had a **p50 of 0.335**, with
    observed pairs of 9/66, 5/205, 20/77. A credit is capped at its coverage, so
    a third-size snapshot caps every residency credit at a third — the guard then
    prices the rest of the prompt cold.

    Writing after each served turn keeps the snapshot close to the live
    conversation, which raises coverage and therefore the credit that the existing
    bounds (correctly) cap.

    Every existing gate still applies, because the save goes through the same
    planner an eviction uses: pool size, ``session_slot_skip_when_busy`` (the
    session's own lease excluded), the context cap and the per-slot circuit
    breaker. Rate-limited per session by
    ``session_slot_completion_save_min_interval_seconds`` and disabled by
    ``session_slot_completion_save_enabled: false``.

    Never raises: this runs detached from the response path.
    """
    report = {"saved": False, "reason": "not_attempted"}
    try:
        if not session_id:
            return report
        if not _completion_save_enabled(server_config):
            report["reason"] = "disabled"
            return report
        stamp = time.time() if now is None else float(now)
        interval = _completion_save_interval(server_config)
        previous = _last_completion_save.get(session_id)
        if previous is not None and interval > 0 and (stamp - previous) < interval:
            report["reason"] = "rate_limited"
            logger.debug(
                "slot_completion_save_skipped session=%s reason=rate_limited age_s=%.0f",
                session_id[:8],
                stamp - previous,
            )
            return report
        # *plan* is computed by the caller while the session still owns its slot:
        # by the time this task runs the dispatch has been released and the
        # assignment is gone, so planning here would gate every save (measured
        # 2026-12-14: 14 of 14 completion saves skipped `reason=gated`).
        if plan is None:
            plan = plan_eviction_snapshot(session_id, server_config, endpoint=endpoint)
        if plan is None:
            # Gated (busy / too large / breaker) or the session owns no slot.
            report["reason"] = "gated"
            logger.info(
                "slot_completion_save_skipped session=%s reason=gated",
                session_id[:8] if session_id else "unknown",
            )
            return report
        slot_id, filename, timeout = plan
        server_cfg = server_config or {}
        llama_port = int(server_cfg.get("llama_server_port", 8080) or 8080)
        model = getattr(_srv(), "current_model", None)
        saved = await _save_slot_snapshot(
            llama_port,
            slot_id,
            filename,
            timeout,
            model=model,
            endpoint=endpoint,
            source="completion",
            session_id=session_id,
        )
        if not saved:
            saved = _reconcile_slot_save_after_timeout(
                slot_id, filename, session_id, "completion"
            )
        if saved:
            # Pair the refreshed snapshot with its routing-ratio sidecar
            # (LP-0MXB3EIRL00627QL / this item): a completion save used to
            # write only the .bin, leaving every served-turn snapshot
            # unseedable (`missing_sidecar`).
            _write_eviction_sidecar(
                session_id,
                model,
                filename,
                slot_id=slot_id,
                server_config=server_config,
                source="completion",
            )
            # Retain the refreshed snapshot in the bounded LRU pool
            # (LP-0MXNUGC3H006THEC): bounded by entry count and disk budget,
            # evicting LRU entries together with their .ratio.json sidecars.
            try:
                from proxy.virtual_slot_scheduler import note_snapshot_saved

                note_snapshot_saved(
                    session_id,
                    filename,
                    server_config,
                    tokens=_recorded_eviction_prompt_tokens(
                        session_id, server_config
                    ),
                )
            except Exception:
                pass
        _last_completion_save[session_id] = stamp
        report["saved"] = bool(saved)
        report["slot_id"] = slot_id
        report["reason"] = "completion" if saved else "completion_failed"
        logger.info(
            "slot_save session=%s slot=%s reason=turn_completion saved=%s "
            "source=completion",
            session_id[:8] if session_id else "unknown",
            slot_id,
            bool(saved),
        )
    except Exception:  # pragma: no cover - defensive
        logger.debug("completion slot save failed", exc_info=True)
        report["reason"] = "error"
    return report


async def flush_deferred_slot_saves(
    server_config: dict,
    *,
    endpoint: str | None = None,
    now: float | None = None,
) -> dict:
    """Complete deferred snapshots whose pool is now idle (LP-0MXMI4T8N006NR8B).

    Each entry recorded by :func:`record_deferred_slot_save` is retried here:

    - **pool idle** (no other session streaming) → save it now, log
      ``slot_persistence_deferred_completed``;
    - **still busy** → leave it pending;
    - **past its TTL** → drop it and log
      ``slot_persistence_deferred_abandoned reason=ttl``, so a snapshot that is
      never captured is counted rather than silently lost.

    Never raises: this runs on a request path and a deferral is an optimisation,
    not a correctness requirement. Returns a small report for tests and callers.
    """
    report = {"completed": 0, "pending": 0, "abandoned": 0}
    try:
        for entry in _expire_deferred_slot_saves(now):
            report["abandoned"] += 1
            logger.info(
                "slot_persistence_deferred_abandoned session=%s slot=%s "
                "reason=ttl age_s=%.0f",
                entry["session_id"][:8] if entry.get("session_id") else "unknown",
                entry.get("slot_id"),
                time.time() - float(entry.get("recorded_at") or time.time()),
            )
        current_dir = str(
            _ensure_slot_dir((server_config or {}).get("session_slot_save_path")) or ""
        )
        for key, entry in list(_deferred_slot_saves.items()):
            session_id = entry["session_id"]
            slot_id = entry["slot_id"]
            if entry.get("slot_dir", current_dir) != current_dir:
                # A deferral for another store is not ours to write.
                _deferred_slot_saves.pop(key, None)
                report["abandoned"] += 1
                logger.info(
                    "slot_persistence_deferred_abandoned session=%s slot=%s "
                    "reason=store_changed",
                    session_id[:8] if session_id else "unknown",
                    slot_id,
                )
                continue
            busy = _slot_busy_state_snapshot(slot_id, exclude_session=session_id)
            if busy["active_sessions"] > 0:
                report["pending"] += 1
                continue
            # The pool is idle now: build the plan with the busy gate bypassed,
            # then save through the same path an eviction uses so every other
            # safeguard (context cap, circuit breaker, filename) still applies.
            try:
                slot_dir = _ensure_slot_dir(server_config.get("session_slot_save_path"))
                if not slot_dir:
                    report["pending"] += 1
                    continue
                _deferred_estimate = entry.get("estimated_tokens")
                if not _deferred_estimate:
                    _deferred_estimate = _recorded_eviction_prompt_tokens(
                        session_id, server_config
                    )
                timeout = _slot_timeout_for_estimate(server_config, _deferred_estimate)
                filename = _slot_filename_for_session(session_id, slot_dir)
                server_cfg = server_config or {}
                llama_port = int(server_cfg.get("llama_server_port", 8080) or 8080)
                model = getattr(_srv(), "current_model", None)
                saved = await _save_slot_snapshot(
                    llama_port,
                    slot_id,
                    filename,
                    timeout,
                    model=model,
                    endpoint=entry.get("endpoint") or endpoint,
                    source="deferred",
                    session_id=session_id,
                )
                if not saved:
                    saved = _reconcile_slot_save_after_timeout(
                        slot_id, filename, session_id, "deferred"
                    )
            except Exception:
                logger.debug("deferred slot save failed", exc_info=True)
                report["pending"] += 1
                continue
            _deferred_slot_saves.pop(key, None)
            if saved:
                _write_eviction_sidecar(
                    session_id,
                    model,
                    filename,
                    slot_id=slot_id,
                    server_config=server_config,
                    source="deferred",
                )
                try:
                    from proxy.virtual_slot_scheduler import note_snapshot_saved

                    note_snapshot_saved(
                        session_id,
                        filename,
                        server_config,
                        tokens=_recorded_eviction_prompt_tokens(
                            session_id, server_config
                        ),
                    )
                except Exception:
                    pass
                report["completed"] += 1
                logger.info(
                    "slot_persistence_deferred_completed session=%s slot=%s "
                    "age_s=%.0f",
                    session_id[:8] if session_id else "unknown",
                    slot_id,
                    time.time() - float(entry.get("recorded_at") or time.time()),
                )
            else:
                report["abandoned"] += 1
                logger.info(
                    "slot_persistence_deferred_abandoned session=%s slot=%s "
                    "reason=save_failed",
                    session_id[:8] if session_id else "unknown",
                    slot_id,
                )
    except Exception:  # pragma: no cover - defensive
        logger.debug("flush_deferred_slot_saves failed", exc_info=True)
    return report


async def save_evicted_session_snapshot(
    session_id: str | None,
    server_config: dict,
    *,
    endpoint: str | None = None,
    reason: str = "eviction",
    plan: tuple[int, str, float] | None = None,
) -> dict:
    """Persist the evicted session's KV snapshot so it restores warm later.

    LP-0MVN1IQTF0037WTG AC6: when a tenancy/lease reclaims a slot, the KV cache
    the session spent its prefill budget building is about to be overwritten
    by the next tenant. Saving it as ``slot_<session>.bin`` (the existing
    per-session filename convention) lets the returning client restore instead
    of pre-filling cold.

    Subject to every existing gate: the plan is built by
    :func:`plan_eviction_snapshot` (pool size, busy, context cap, circuit
    breaker), and a missing plan is a no-op. Never raises.

    Returns a small report ``{"saved": bool, "slot_id": int|None,
    "reason": str}`` for the caller's eviction record.
    """
    report: dict = {"saved": False, "slot_id": None, "reason": reason}
    # Complete any snapshot the busy gate deferred earlier (LP-0MXMI4T8N006NR8B).
    # An eviction is the natural idle window: the pool is being reclaimed, so a
    # deferred save for another session can run here instead of being lost.
    # Best-effort and never fatal — a deferral is an optimisation.
    try:
        await flush_deferred_slot_saves(server_config, endpoint=endpoint)
    except Exception:  # pragma: no cover - defensive
        logger.debug("deferred flush skipped", exc_info=True)
    if plan is None:
        plan = plan_eviction_snapshot(session_id, server_config, endpoint=endpoint)
    if plan is None:
        report["reason"] = f"{reason}:snapshot_gated"
        return report
    slot_id, filename, timeout = plan
    report["slot_id"] = slot_id
    try:
        server_cfg = server_config or {}
        llama_port = int(server_cfg.get("llama_server_port", 8080) or 8080)
        model = getattr(_srv(), "current_model", None)
        saved = await _save_slot_snapshot(
            llama_port,
            slot_id,
            filename,
            timeout,
            model=model,
            endpoint=endpoint,
            source="eviction",
            session_id=session_id,
        )
        if not saved:
            saved = _reconcile_slot_save_after_timeout(
                slot_id, filename, session_id, "eviction"
            )
        report["saved"] = bool(saved)
        try:
            logger.info(
                "slot_save session=%s slot=%s reason=%s saved=%s source=eviction",
                session_id[:8] if session_id else "unknown",
                slot_id,
                reason,
                bool(saved),
            )
        except Exception:
            pass
        if saved:
            _write_eviction_sidecar(
                session_id,
                model,
                filename,
                slot_id=slot_id,
                server_config=server_config,
                source="eviction",
            )
            # Retain the snapshot in the bounded LRU pool only after its
            # sidecar exists, so the pool records the measured token count and
            # any eviction retires the pair together (LP-0MXNUGC3H006THEC).
            try:
                from proxy.virtual_slot_scheduler import note_snapshot_saved

                note_snapshot_saved(
                    session_id,
                    filename,
                    server_config,
                    tokens=_recorded_eviction_prompt_tokens(
                        session_id, server_config
                    ),
                )
            except Exception:
                pass
    except Exception:
        report["reason"] = f"{reason}:snapshot_error"
    return report


def _eviction_sidecar_source(
    session_id: str | None,
    model: str | None,
    server_config: dict | None = None,
) -> tuple[int, list[str]] | None:
    """Return the measured prompt available to pair an eviction save.

    Prefers the session's recorded prefix (:func:`get_recorded_prompt_prefix`),
    which is the value the routing model may also credit. When that is absent
    or was corrected to zero by a measured divergence
    (``_apply_divergence_ceiling``), fall back — with
    ``local_residency_sidecar_full_coverage_enabled`` on — to the **uncapped**
    sidecar measurement: the same measured prompt size paired with the same
    fingerprints. A divergence correction answers "how much may the next turn
    be credited?", not "how many tokens does the snapshot hold?", so the saved
    KV still contains the whole measured prompt; using the capped value would
    strand the snapshot as ``missing_sidecar`` (LP-0MXB3EIRL00627QL).

    Returns ``None`` when the session has no trustworthy measurement: the
    eviction path has no request body, so there is no honest token count. Never
    raises.
    """
    if not session_id or not model:
        return None
    try:
        from proxy.provider import (
            get_recorded_prompt_prefix,
            get_sidecar_prefix_measurement,
        )

        recorded = get_recorded_prompt_prefix(model, session_id)
        if recorded is not None:
            return recorded
        try:
            from proxy.slot_cache_ratio import full_coverage_enabled

            if full_coverage_enabled(server_config):
                return get_sidecar_prefix_measurement(model, session_id)
        except Exception:
            pass
        return None
    except Exception:
        return None


def _write_eviction_sidecar(
    session_id: str | None,
    model: str | None,
    slot_filename: str | None,
    slot_id: int | None = None,
    server_config: dict | None = None,
    source: str = "eviction",
) -> None:
    """Pair an eviction-saved snapshot with its routing-ratio sidecar.

    LP-0MVK0E80C009HUQC AC1: ``save_evicted_session_snapshot()`` used to write
    only the ``.bin``, so every eviction save was structurally unseedable (98
    saves across 32 sessions, overlapping 17 of the 31 ``missing_sidecar``
    sessions).

    The eviction path has no request body, so a measured prompt is the only
    trustworthy token count: the session's recorded prompt prefix
    (``provider.record_prompt_prefix`` → ``_last_prompt_prefix``) or, when a
    divergence correction zeroed that prefix, the uncapped sidecar measurement
    for the same dispatch (``provider.get_sidecar_prefix_measurement``). Both
    are measurements of exactly the prompt the slot held; nothing is estimated
    or invented. A session with no trustworthy measurement gets no sidecar
    rather than a fabricated count. The skip itself is logged at INFO
    (``slot_sidecar_write_skipped reason=no_trustworthy_count source=eviction
    pairing=no_sidecar_source``, LP-0MVVX6RAR002QAUT AC4) so the unpaired save
    stays attributable from logs. Setting
    ``local_residency_sidecar_full_coverage_enabled: false`` disables the
    uncapped-measurement fallback and restores the pre-change writer coverage
    exactly (LP-0MXB3EIRL00627QL). Never raises — pairing is best effort and
    must not fail a save that already succeeded.
    """
    if not session_id or not model or not slot_filename:
        return
    try:
        from proxy.slot_cache_ratio import write_slot_ratio_sidecar

        recorded = _eviction_sidecar_source(session_id, model, server_config)
        if recorded is None:
            logger.info(
                "slot_sidecar_write_skipped reason=no_trustworthy_count "
                "source=%s pairing=no_sidecar_source session=%s "
                "slot=%s model=%s",
                source,
                session_id[:8],
                slot_id,
                model,
            )
            return
        cached_tokens, fingerprints = recorded
        written = write_slot_ratio_sidecar(
            slot_filename,
            session_id=session_id,
            model=model,
            cached_tokens=cached_tokens,
            prompt_tokens=cached_tokens,
            fingerprints=fingerprints,
        )
        if not written:
            # A trustworthy count existed and the write still did not happen.
            # Before LP-0MXIXXGIU001MEBY this was silent: the snapshot stayed
            # unpaired, the later seed reported ``missing_sidecar``, and the
            # writer looked innocent. 27 % of snapshots were unpaired with only
            # two skip events logged, so the unpaired population had no
            # attributable cause at all.
            logger.info(
                "slot_sidecar_write_failed reason=write_returned_false "
                "source=%s pairing=no_sidecar session=%s slot=%s model=%s",
                source,
                session_id[:8],
                slot_id,
                model,
            )
        else:
            # Per-save pairing outcome on the eviction path too
            # (LP-0MXIXXGIU001MEBY AC1): the equation saves = skips + writes
            # needs the eviction success line beside the router one.
            logger.info(
                "slot_sidecar_written source=%s session=%s slot=%s cached_tokens=%s",
                source,
                session_id[:8] if session_id else "unknown",
                slot_id,
                cached_tokens,
            )
    except Exception as exc:
        # INFO, not DEBUG: a swallowed pairing failure is indistinguishable
        # from "this path never runs", which is precisely how 38 unpaired
        # snapshots went unexplained (LP-0MXIXXGIU001MEBY AC1).
        logger.info(
            "slot_sidecar_write_failed reason=exception error=%s "
            "source=%s pairing=no_sidecar session=%s slot=%s model=%s",
            type(exc).__name__,
            source,
            session_id[:8] if session_id else "unknown",
            slot_id,
            model,
        )


# ===================================================================
# Session ID helpers
# ===================================================================


def _sanitize_session_id(session_id: str) -> str:
    if not session_id:
        return ""
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", session_id)


# ---------------------------------------------------------------------------
# Slot assignment registry
#
# Tracks which session_id currently owns each slot number, replacing the
# previous hash-based deterministic mapping. Slots are assigned on demand
# (lowest-numbered free slot first) so that session_id ↔ slot_number is
# transparent and doesn't rely on a digest. With multiple local backends
# (LP-0MRPILSMW004T4H8) the mapping is keyed by endpoint so each
# llama-server instance has its own independent slot pool.
# ---------------------------------------------------------------------------

_slot_owners: dict[tuple, str] = {}
"""Active slot assignments: ``{(endpoint_or_empty, slot_id): session_id}``."""

_slot_bound_at: dict[tuple, float] = {}
"""Monotonic time each registry key was bound: ``{key: bound_at}``.

The holder's age, used by two liveness guarantees
(LP-0MXHNBSR0001E88G):

- the idle-holder reaper (:func:`reap_idle_slot_owners`) only reaps a
  binding older than ``server.slot_owner_ttl_s`` whose session has no live
  dispatch record, so a *leaked* binding self-heals instead of starving the
  pool until a proxy restart;
- the exhaustion line (:data:`_slot_pool_exhausted_state`) reports each
  holder's age, so starvation is attributable from the log alone.

A key with no entry here (a binding installed by a test fixture or a
pre-change registry) is **adopted**, never reaped: the reaper stamps the
current time and moves on, because an unknown age must not be read as a very
old one."""

_slot_pool_exhausted_state: dict[str, tuple] = {}
"""Last logged exhaustion signature per endpoint: ``{endpoint: signature}``.

``_assign_slot_locked`` refuses an admission when every slot of the endpoint's
pool is bound. That refusal is logged once per **pool-state change** (the
first exhaustion, and any change of holders), never once per denied request:
a storm of thousands of denials must not produce thousands of lines, but the
onset and every change of hands must be visible in the log
(LP-0MXHNBSR0001E88G AC4). Cleared when an assignment succeeds, so a later
exhaustion of the same pool is logged again."""

_slot_registry_lock = threading.Lock()
"""Serialises registry mutation (assignment and release).

The lookup-then-assign step is a single atomic operation over
:data:`_slot_owners` (LP-0MW959QJ9002MKEI AC3a): candidate-first admission
moves capacity acquisition into the admission path, so two concurrent
admissions must never be handed the same slot. Held only across pure dict
work — never across an ``await``, an upstream call or a config read.
"""

_slot_last_tenant: dict[tuple, str] = {}
"""The session that most recently held each ``(endpoint, slot_id)``.

Remembered across a release so the *next* admission can tell a same-session
re-entry from a change of hands (LP-0MW959P9S005DJY7 AC1d). A same-session
release keeps the session's measured prefill (its next turn is priced from the
measurement instead of ``unavailable:no_slot``); a slot taken by a different
session forgets the previous tenant's measurement at the moment of assignment,
so a stale total can never be read back as this session's warm prefix.
"""


@dataclass(frozen=True)
class SlotCandidate:
    """One admission's slot candidate.

    Assigned *before* the admission verdict (LP-0MW959P9S005DJY7 AC1a) so the
    resident-prefix probe measures the candidate slot instead of predicting
    from a not-yet-existing assignment. Acquisition registers ownership in
    :data:`_slot_owners`, which is the registry every residency rung already
    reads, so no new residency input is needed.
    """

    session_id: str
    slot_id: int
    endpoint: str = ""


def candidate_pool_size(server_config: dict | None) -> int:
    """Return the slot pool eligible for candidate assignment, or ``0``.

    Candidate-first admission may only assign a slot when the existing slot
    bookkeeping is active — a *pure* read of the config that mirrors
    ``_build_slot_context``'s gate (pool size > 0 **and** a configured save
    path) without creating the save directory, so the admission hot path keeps
    no filesystem side effect. ``0`` means "no candidates": the ladder then
    keeps its pre-change behaviour (``unavailable:no_slot`` /
    ``unavailable:stale_view``) instead of fabricating occupancy.
    """
    if not isinstance(server_config, dict):
        return 0
    try:
        pool_size = int(server_config.get("session_slot_pool_size", 0) or 0)
    except (TypeError, ValueError):
        return 0
    if pool_size <= 0:
        return 0
    if not server_config.get("session_slot_save_path"):
        return 0
    return pool_size


def _slot_registry_key(endpoint: str | None, slot_id: int) -> tuple:
    """Build the per-endpoint slot-registry key.

    Endpoints are normalized (None/empty -> "") so legacy single-server
    usage and multi-backend usage share the same registry.
    """
    return (endpoint or "", slot_id)


def _slot_key_endpoint(key) -> str:
    """Return the endpoint component of a slot-registry key.

    Legacy integer keys (pre-multi-backend) are treated as the empty
    endpoint so existing tests / callers that populate the registry with
    bare slot ids keep working (LP-0MRPILSMW004T4H8).
    """
    if isinstance(key, tuple) and len(key) == 2:
        return key[0]
    return ""


def _slot_key_slot_id(key) -> int:
    """Return the slot-id component of a slot-registry key.

    Legacy integer keys return themselves.
    """
    if isinstance(key, tuple) and len(key) == 2:
        return key[1]
    return key


def _forget_previous_tenant(key: tuple, session_id: str) -> None:
    """Forget the previous tenant's measurement when *key* changes hands.

    A same-session re-entry keeps its measurement (LP-0MW959P9S005DJY7 AC1d:
    the session's next turn is measured instead of unpriced); a different
    session taking the slot clears the previous tenant's entry for **every**
    model, because the assignment path does not know which model it was routed
    under and a partial clear would leave an orphan a later decision could read
    as warm. Fail-open: bookkeeping never fails an assignment.
    """
    previous = _slot_last_tenant.pop(key, None)
    if not previous or previous == session_id:
        return
    try:
        from proxy.measured_prefill import clear_measured_prefill

        clear_measured_prefill(None, previous)
    except Exception:
        pass


def _slot_id_for_session(
    session_id: str, pool_size: int, endpoint: str | None = None
) -> int | None:
    """Return the slot number assigned to *session_id*.

    If the session already has an assigned slot on this endpoint, returns it.
    Otherwise assigns the lowest-numbered free slot in ``[0, pool_size)``.
    Returns ``None`` when *session_id* is empty or *pool_size* ≤ 0.

    The registry is keyed per-endpoint so different llama-server instances
    track their own slot pools independently (LP-0MRPILSMW004T4H8).

    Assignment is also where a slot changes hands, so a **different** session
    taking the slot invalidates the previous tenant's measured prefill
    (LP-0MW959P9S005DJY7 AC1d); a same-session re-entry keeps it.

    The lookup-then-assign step runs under :data:`_slot_registry_lock`, so two
    admissions can never be handed the same slot candidate
    (LP-0MW959QJ9002MKEI AC3a).
    """
    if not session_id or pool_size <= 0:
        return None

    with _slot_registry_lock:
        return _assign_slot_locked(session_id, pool_size, endpoint)


def _assign_slot_locked(
    session_id: str, pool_size: int, endpoint: str | None
) -> int | None:
    """The registry's assign step; callers hold :data:`_slot_registry_lock`.

    Assignment stamps the binding's age in :data:`_slot_bound_at` and clears
    the endpoint's exhaustion signature, so the reaper has an age to measure
    and a later exhaustion is logged as a new pool state
    (LP-0MXHNBSR0001E88G AC3/AC4).
    """
    ep = endpoint or ""
    # Check existing assignment on this endpoint
    for key, owner in list(_slot_owners.items()):
        if owner == session_id and _slot_key_endpoint(key) == ep:
            return _slot_key_slot_id(key)

    # Find the lowest-numbered free slot on this endpoint
    used = {
        _slot_key_slot_id(key)
        for key in _slot_owners.keys() if _slot_key_endpoint(key) == ep
    }
    for sid in range(pool_size):
        if sid not in used:
            key = _slot_registry_key(endpoint, sid)
            _forget_previous_tenant(key, session_id)
            _slot_owners[key] = session_id
            _slot_bound_at[key] = time.monotonic()
            # A slot is free again: the pool is no longer exhausted, so the
            # next exhaustion is a new state worth a line.
            _slot_pool_exhausted_state.pop(ep, None)
            return sid

    # All slots occupied — pool is exhausted. Log once per pool-state change
    # (onset, or a change of holders) rather than once per denied request.
    _log_slot_pool_exhausted_locked(ep, pool_size)
    return None


def _slot_binding_age(key: tuple, now: float) -> float:
    """Return how long *key* has been bound, in seconds (never negative)."""
    bound_at = _slot_bound_at.get(key)
    if bound_at is None:
        return 0.0
    return max(0.0, now - bound_at)


def _log_slot_pool_exhausted_locked(ep: str, pool_size: int) -> bool:
    """Log ``slot_pool_exhausted`` when the pool's holder set changed.

    *ep* is the normalised endpoint label, and callers hold
    :data:`_slot_registry_lock`. Returns ``True`` when a line was emitted.

    The signature is the ordered set of ``(slot_id, holder)`` pairs, so a
    change of *hands* is a new pool state while repeated denials against an
    unchanged holder set are not. The line names every holder and its age
    (``holders=<session>@<slot>:<age>s``), which is what makes starvation
    attributable, and is countable by the usage report
    (``residency_pool_exhausted_events``).
    """
    now = time.monotonic()
    holders: list[tuple[int, str, float]] = []
    for key, owner in list(_slot_owners.items()):
        if _slot_key_endpoint(key) != ep:
            continue
        slot_id = _slot_key_slot_id(key)
        if not isinstance(slot_id, int):
            continue
        holders.append((slot_id, owner, _slot_binding_age(key, now)))
    holders.sort()
    signature = tuple((sid, owner) for sid, owner, _age in holders)
    if _slot_pool_exhausted_state.get(ep) == signature:
        return False
    _slot_pool_exhausted_state[ep] = signature
    logger.info(
        "slot_pool_exhausted endpoint=%s pool_size=%s holder_count=%s "
        "holders=%s",
        ep or "none",
        pool_size,
        len(holders),
        ",".join(f"{owner}@slot{sid}:{age:.1f}s" for sid, owner, age in holders)
        or "none",
    )
    return True


def slot_pool_holders(
    endpoint: str | None = None,
) -> tuple[tuple[int, str, float], ...]:
    """Snapshot every slot registered as held on *endpoint*.

    Each entry is ``(slot_id, session_id, age_seconds)``, sorted by slot id, so
    the admission line's ``no_slot_cause=pool_exhausted`` attribution can name
    the holders and their ages without a second log join
    (LP-0MXHNB0N2002WBOT AC2). Read-only: it takes the registry lock only
    across pure dict work, mutates nothing and adopts no binding, so it is safe
    on the admission hot path. Never raises — a bookkeeping/snapshot failure
    must not become an admission failure mode.
    """
    try:
        ep = endpoint or ""
        now = time.monotonic()
        holders: list[tuple[int, str, float]] = []
        with _slot_registry_lock:
            for key, owner in list(_slot_owners.items()):
                if _slot_key_endpoint(key) != ep:
                    continue
                slot_id = _slot_key_slot_id(key)
                if not isinstance(slot_id, int):
                    continue
                holders.append((slot_id, owner, _slot_binding_age(key, now)))
        holders.sort()
        return tuple(holders)
    except Exception:  # pragma: no cover - defensive
        return ()


def _release_slot_locked(key: tuple, session_id: str) -> bool:
    """Pop *key*'s assignment when *session_id* still owns it.

    The single registry-level release step every release seam shares
    (``_free_slot_assignment``, ``release_slot_candidate``,
    ``release_session_candidate``). Callers hold :data:`_slot_registry_lock`.
    Returns ``True`` only when an assignment was actually removed, so a second
    release of the same candidate is a no-op rather than a double-free
    (LP-0MW959PWL001WYSM AC2e).
    """
    if _slot_owners.get(key) != session_id:
        return False
    # Remember who held it: the next assignment to a *different* session is
    # what invalidates this session's measurement.
    _slot_last_tenant[key] = session_id
    _slot_owners.pop(key, None)
    _slot_bound_at.pop(key, None)
    return True


def _dispatch_record_is_live(record, now: float | None = None) -> bool:
    """Whether a dispatch lease *record* still reserves its slot.

    Live means *active* (a dispatch is in flight) or inactive but **inside**
    its post-stream cooldown (``expires_at`` in the future) — the exact window
    in which an idle lease holder legitimately looks busy. The same predicate
    the status payload uses (``observability._build_status_slot_owners``), so
    the reaper and the reported per-slot lease state cannot disagree
    (LP-0MXHNBSR0001E88G AC3).

    Fail-open by shape: a non-dict record, or an unreadable ``expires_at`` on
    a record that is not active, reads as *not live* — the same reading the
    status payload already used. A record is never assumed live on absent data.
    """
    if not isinstance(record, dict):
        return False
    if record.get("active"):
        return True
    try:
        expires_at = float(record.get("expires_at", 0) or 0)
    except (TypeError, ValueError):
        return False
    return expires_at > (time.monotonic() if now is None else now)


#: Default idle-holder TTL: 15 minutes. Rationale in ``proxy/config.yaml``
#: (``slot_owner_ttl_s``) and ``docs/dev/residency-slot-ownership.md``.
DEFAULT_SLOT_OWNER_TTL_S: float = 900.0


def slot_owner_ttl_seconds(server_config: dict | None) -> float:
    """Return the idle-holder TTL (``server.slot_owner_ttl_s``) in seconds.

    Absent or unreadable reads as :data:`DEFAULT_SLOT_OWNER_TTL_S` (900 s); a
    non-positive value **disables** the reaper, the documented operator
    opt-out. Pure read: never mutates the config and never raises.
    """
    raw = None
    if isinstance(server_config, dict):
        raw = server_config.get("slot_owner_ttl_s")
    if raw is None:
        return DEFAULT_SLOT_OWNER_TTL_S
    try:
        ttl = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_SLOT_OWNER_TTL_S
    if ttl != ttl or ttl in (float("inf"), float("-inf")):  # NaN / infinity
        return DEFAULT_SLOT_OWNER_TTL_S
    return max(0.0, ttl)


def _live_dispatch_session_ids(
    records: dict | None, now: float
) -> set[str]:
    """Session ids with a live dispatch record, whatever the key shape.

    Records are keyed by the bare session id (legacy single-server mode) or by
    an ``(endpoint, session_id)`` tuple, so the session component is recovered
    through ``router_helpers._dispatch_key_session_id`` — a key-form
    normalisation, never a registry change. The record itself is judged by
    :func:`_dispatch_record_is_live`. Never raises.
    """
    if not isinstance(records, dict) or not records:
        return set()
    try:
        from proxy.router_helpers import _dispatch_key_session_id
    except Exception:  # pragma: no cover - import cycle guard
        def _dispatch_key_session_id(key):  # type: ignore[misc]
            if isinstance(key, tuple) and len(key) == 2:
                return key[1]
            return key
    live: set[str] = set()
    for key, record in list(records.items()):
        try:
            if not _dispatch_record_is_live(record, now):
                continue
            session_id = _dispatch_key_session_id(key)
        except Exception:
            continue
        if isinstance(session_id, str) and session_id:
            live.add(session_id)
    return live


def _server_dispatch_records() -> dict:
    """Best-effort read of the proxy's live dispatch-lease records.

    Liveness lives in ``proxy.server.local_dispatch_records``; importing the
    server module lazily keeps this module import-time free of it. Any failure
    (a partially initialised server, a test harness without it) reads as *no
    records*, which the reaper treats as "no live dispatch" — the same
    conclusion the status payload draws, and the safe one for a leak.
    """
    try:
        from proxy.server import local_dispatch_records
    except Exception:
        return {}
    return local_dispatch_records if isinstance(local_dispatch_records, dict) else {}


def reap_idle_slot_owners(
    server_config: dict | None = None,
    *,
    records: dict | None = None,
    now: float | None = None,
) -> list[dict]:
    """Reap registry bindings whose holder is no longer live (fail-open).

    The liveness half of LP-0MXHNBSR0001E88G (AC3/AC5): a binding older than
    ``server.slot_owner_ttl_s`` (default 900 s) whose session has **no live
    dispatch record** is a stale registry entry, not a lease, and is released
    here so a starved pool recovers on its own instead of waiting for a proxy
    restart. A session with a live record — active, or inside its post-stream
    cooldown — is never reaped.

    This is the only sanctioned *time-based* release: it is not an
    end-of-turn release, and it never fires before the TTL, so a deliberate
    retention window is honoured. Each reap logs one ``slot_owner_reaped``
    line naming the session, the slot, the endpoint and the held-for seconds.

    Args:
        server_config: The ``server:`` config section (absent = default TTL).
        records: Dispatch-lease records to judge liveness from; ``None`` reads
            the proxy's live records (tests pass an explicit mapping).
        now: Monotonic clock override (tests); ``None`` reads the clock.

    Returns the reaped entries (``session_id``, ``slot_id``, ``endpoint``,
    ``held_s``). **Never raises** — the admission path calls it before
    assigning a candidate, and a reaping failure must not refuse local work.
    """
    try:
        ttl = slot_owner_ttl_seconds(server_config)
        if ttl <= 0:
            return []
        _now = time.monotonic() if now is None else now
        if records is None:
            records = _server_dispatch_records()
        live_sessions = _live_dispatch_session_ids(records, _now)
        reaped: list[dict] = []
        with _slot_registry_lock:
            for key, owner in list(_slot_owners.items()):
                if owner in live_sessions:
                    continue
                if key not in _slot_bound_at:
                    # Unknown age (a fixture-installed or pre-change binding):
                    # adopt it now rather than reaping on a fabricated age.
                    _slot_bound_at[key] = _now
                    continue
                held_s = _slot_binding_age(key, _now)
                if held_s < ttl:
                    continue
                session_id = _slot_owners.get(key)
                if session_id is None:
                    continue
                if not _release_slot_locked(key, session_id):
                    continue
                entry = {
                    "session_id": session_id,
                    "slot_id": _slot_key_slot_id(key),
                    "endpoint": _slot_key_endpoint(key),
                    "held_s": round(held_s, 1),
                }
                reaped.append(entry)
                logger.info(
                    "slot_owner_reaped session=%s slot=%s endpoint=%s "
                    "held_s=%.1f ttl_s=%.0f",
                    session_id,
                    entry["slot_id"],
                    entry["endpoint"] or "none",
                    held_s,
                    ttl,
                )
        return reaped
    except Exception:
        logger.debug("slot-owner reap failed (fail-open)", exc_info=True)
        return []


def _clear_release_feedback(session_id: str) -> None:
    """Drop the state derived from the slot this session just handed back.

    A divergence correction derived from that measurement is equally invalid
    once the slot changes hands (LP-0MW81DS4W008DKDV AC3). Fail-open: bookkeeping
    never fails a release.
    """
    try:
        from proxy.provider import clear_divergence_feedback

        clear_divergence_feedback(None, session_id)
    except Exception:
        pass


def _log_candidate_released(
    session_id: str, slot_id: int, endpoint: str, reason: str | None
) -> None:
    """Emit the one ``candidate_released`` line for a refused admission.

    AC2b (LP-0MW959PWL001WYSM): an acquired-and-returned candidate must be
    operationally visible, naming the refusing reason, so a refusal that gave
    the slot back can be told apart from one that leaked it. Never emitted by
    the ordinary end-of-turn release (``_free_slot_assignment``), which is a
    dispatched slot being handed back, not a refused admission.
    """
    logger.info(
        "candidate_released reason=%s session=%s slot=%s endpoint=%s",
        reason or "admission_refused",
        session_id,
        slot_id,
        endpoint or "none",
    )


def _normalise_release_target(
    session_id: str | tuple | None, endpoint: str | None
) -> tuple[str, str | None, bool]:
    """Normalise a release seam's identity and endpoint form.

    Release call sites do not all speak the acquisition path's vocabulary
    (LP-0MXHNBSR0001E88G AC2): the end-of-turn seam may be handed a
    **dispatch-lease key** (``(endpoint, session_id)``, or a bare session id in
    legacy mode) instead of the session id, and the endpoint may arrive as the
    concrete URL, the empty label or the legacy ``"local"`` literal — while
    the registry keys the binding by ``(endpoint_or_empty, slot_id)``. A
    release that compares those forms literally matches nothing and leaks the
    binding.

    Returns ``(session_id, endpoint, wildcard)``:

    - *session_id* is the session component (a tuple key is unwrapped);
    - *endpoint* is ``""`` for "unspecified" (``None``, ``""``,
      ``"local"``) and the concrete URL otherwise;
    - *wildcard* is ``True`` exactly when the caller did not name an endpoint
      (legacy single-server mode), in which case any owned binding is a
      candidate — the pre-change contract.

    Intentional ambiguity: an ``(endpoint, int)`` registry key is **not** a
    release form; only the dispatch-lease key shape (its second element is a
    non-empty session id) is unwrapped.
    """
    if isinstance(session_id, tuple) and len(session_id) == 2:
        key_endpoint, key_session = session_id
        if key_session and not isinstance(key_session, int):
            if endpoint is None:
                endpoint = key_endpoint
            session_id = key_session
    if not isinstance(session_id, str):
        return "", endpoint, False
    wildcard = endpoint is None
    if endpoint in (None, "", "local"):
        return session_id, "", wildcard
    return session_id, endpoint, wildcard


def _release_target_key_locked(
    session_id: str, endpoint: str, wildcard: bool
) -> tuple | None:
    """Find the registry key a release should free; callers hold the lock.

    Resolution order (LP-0MXHNBSR0001E88G AC2):

    1. the session's binding on *endpoint* — the exact key, so a concrete
       backend release never frees another backend's slot;
    2. *wildcard* (no endpoint named): the first binding the session owns
       (the legacy single-server contract);
    3. the session's binding on the **other** endpoint form — the registry's
       empty label when the caller named a URL, or any endpoint when the
       caller's form was unspecified (``""`` / ``"local"``). This is the
       URL-vs-empty mismatch that leaked a finished session's slot: the
       release form did not name the backend the admission keyed with. A
       **live** binding is never freed by this fallback: if a dispatch may
       still be in flight under another endpoint, an early free would hand its
       slot to a second session, which is worse than a stale entry (the
       reaper's TTL bounds that).
    """
    if endpoint:
        for key, owner in list(_slot_owners.items()):
            if owner == session_id and _slot_key_endpoint(key) == endpoint:
                return key
    owned = [
        (key, owner)
        for key, owner in list(_slot_owners.items())
        if owner == session_id
    ]
    if not owned:
        return None
    if wildcard:
        return owned[0][0]
    # A concrete URL release may only fall back to the registry's empty
    # (legacy/single-server) label; an unspecified release may fall back to
    # any endpoint. Both fallbacks require the binding to be provably not live.
    fallback = [
        key for key, _owner in owned if not endpoint or _slot_key_endpoint(key) == ""
    ]
    if not fallback:
        return None
    live = _live_dispatch_session_ids(_server_dispatch_records(), time.monotonic())
    if session_id in live:
        return None
    return fallback[0]


def _free_slot_assignment(session_id: str, endpoint: str | None = None) -> bool:
    """Release the slot assigned to *session_id* on *endpoint*, if any.

    *session_id* may also be a **dispatch-lease key** (``(endpoint,
    session_id)``), and *endpoint* may be a concrete URL, the empty label or
    the legacy ``"local"`` literal: every form is normalised to the registry's
    own key shape before matching (:func:`_normalise_release_target`), so a
    release whose vocabulary differs from its acquisition's cannot silently
    leak the binding (LP-0MXHNBSR0001E88G AC2).

    When *endpoint* is None (legacy single-server mode), the first matching
    assignment is released for backward compatibility.

    The session's **measured prefill survives this release**
    (LP-0MW959P9S005DJY7 AC1d): every local dispatch ends with the slot handed
    back, so clearing on release would make the session's next admission
    unmeasurable (the measured ``unavailable:no_slot`` on 3 363 of ~4 500
    checks). The measurement is invalidated where the slot actually changes
    hands — a different session's assignment (:func:`_slot_id_for_session`),
    eviction (``router_helpers._record_local_eviction``), an invalidation
    (:func:`_invalidate_session_and_slot`) and a model switch
    (``lifecycle.ensure_model_loaded``). Fail-open: releasing never raises.

    Returns ``True`` when an assignment was released, ``False`` when the session
    owned no slot on *endpoint* (or already released it) — the return value
    makes the refused-admission release (:func:`release_slot_candidate`)
    idempotent without a second registry lookup.
    """
    if not session_id:
        return False
    try:
        target, endpoint_key, wildcard = _normalise_release_target(
            session_id, endpoint
        )
    except Exception:
        return False
    if not target:
        return False
    _clear_release_feedback(target)
    with _slot_registry_lock:
        key = _release_target_key_locked(target, endpoint_key, wildcard)
        if key is None:
            return False
        return _release_slot_locked(key, target)


def acquire_slot_candidate(
    session_id: str,
    *,
    endpoint: str | None = None,
    pool_size: int | None = None,
) -> SlotCandidate | None:
    """Assign (or re-use) this admission's slot candidate.

    The explicit, read-only-for-reporting seam the admission path calls
    **before** its residency verdict (LP-0MW959P9S005DJY7 AC1a) instead of
    relying on the assign-as-side-effect call inside ``_build_slot_context``.
    Semantics are the registry's own:

    - a session that already owns a slot on *endpoint* re-enters idempotently
      and never consumes a second slot;
    - otherwise the lowest-numbered free slot is assigned, and the previous
      tenant's measured prefill is forgotten if this is a change of hands;
    - ``None`` when *session_id* is empty, *pool_size* is 0/absent, or the pool
      is full — the caller then falls back one rung (``unavailable:no_slot``
      only here, when the pool is genuinely exhausted).

    Never raises: an unavailable candidate degrades one rung of the admission
    ladder, it never refuses local on absent data.
    """
    if not session_id:
        return None
    try:
        size = int(pool_size or 0)
    except (TypeError, ValueError):
        return None
    if size <= 0:
        return None
    try:
        slot_id = _slot_id_for_session(session_id, size, endpoint=endpoint)
    except Exception:
        return None
    if slot_id is None:
        return None
    return SlotCandidate(
        session_id=session_id, slot_id=slot_id, endpoint=endpoint or ""
    )


def release_slot_candidate(
    candidate: SlotCandidate | None, *, reason: str | None = None
) -> bool:
    """Release an acquired-but-refused slot candidate (idempotent).

    The single seam a **refused** admission returns its candidate through
    (LP-0MW959PWL001WYSM AC2a/AC2b/AC2e): the candidate is released through the
    same registry release the ordinary end-of-turn path uses, so no refusal
    path invents its own release, no lease or slot snapshot is left behind (a
    refusal never dispatches) and an admitted request is never released here —
    its ownership passes to the existing slot bookkeeping unchanged (AC2d).

    *reason* names the refusing rung (``resident_prefix_insufficient``,
    ``tenant_limit``, …) and is emitted on the one ``candidate_released`` line.
    Returns ``True`` only when this call actually released the candidate: a
    second release of the same candidate is a **no-op** (never a double-free),
    which is what makes the ``finally``-style safety releases safe.
    """
    if candidate is None:
        return False
    session_id = getattr(candidate, "session_id", "") or ""
    slot_id = getattr(candidate, "slot_id", None)
    if not session_id or slot_id is None:
        return False
    endpoint = getattr(candidate, "endpoint", "") or ""
    _clear_release_feedback(session_id)
    key = _slot_registry_key(endpoint, slot_id)
    with _slot_registry_lock:
        released = _release_slot_locked(key, session_id)
    if released:
        _log_candidate_released(session_id, slot_id, endpoint, reason)
    return released


def release_session_candidate(
    session_id: str | None,
    *,
    endpoint: str | None = None,
    reason: str | None = None,
) -> bool:
    """Release whatever candidate *session_id* holds on *endpoint*, if any.

    The session-scoped form of :func:`release_slot_candidate`, for a refusal
    whose candidate was acquired somewhere other than the local variable the
    caller holds — the contention-queue refusal, where the admission ladder
    ran inside the queue's bypass mirror (LP-0MW959PWL001WYSM AC2c). Falls back
    to the whole registry when *endpoint* is ``None`` (legacy single-server
    mode, matching :func:`_free_slot_assignment`). The endpoint and identity
    forms are normalised exactly like :func:`_free_slot_assignment`, so a
    refusal cannot leak a candidate whose key form differs from its
    acquisition's (LP-0MXHNBSR0001E88G AC2). Idempotent: ``False`` when the
    session holds no candidate, so a second release is never a double-free.
    """
    if not session_id:
        return False
    try:
        target, endpoint_key, wildcard = _normalise_release_target(
            session_id, endpoint
        )
    except Exception:
        return False
    if not target:
        return False
    _clear_release_feedback(target)
    released: int | None = None
    with _slot_registry_lock:
        key = _release_target_key_locked(target, endpoint_key, wildcard)
        if key is not None and _release_slot_locked(key, target):
            released = _slot_key_slot_id(key)
    if released is None:
        return False
    _log_candidate_released(target, released, endpoint_key, reason)
    return True


def _assigned_slot_for_session(
    session_id: str, endpoint: str | None = None
) -> int | None:
    """Return the slot currently assigned to *session_id*, if any.

    Read-only lookup: unlike ``_slot_id_for_session`` it never assigns a
    new slot. Used by orphan-cleanup verification to check whether a
    session's slot is still processing on llama-server before freeing the
    dispatch lease (LP-0MSUO6XRP001MCB2). Returns ``None`` when the session
    has no slot assignment or *session_id* is empty.

    When *endpoint* is provided, only assignments on that llama-server
    instance are considered (LP-0MRPILSMW004T4H8).
    """
    if not session_id:
        return None
    ep = endpoint or ""
    for key, owner in list(_slot_owners.items()):
        if owner == session_id and (
            endpoint is None or _slot_key_endpoint(key) == ep
        ):
            return _slot_key_slot_id(key)
    return None


# ===================================================================
# Hot same-slot reuse detection (LP-0MTIHXPP9005182I)
#
# Tracks the last saving session per slot so a hot same-slot turn can
# be recognised without extra I/O.  Zero GPU footprint: only in-memory
# timestamps and string comparisons; no new config, timeouts, or
# llama-server calls.  The proxy already serializes same-slot restores
# via SlotLockCoordinator — the "restore-before-save" guarantee is that
# a streaming save re-acquires that lock, so a hot restore cannot be
# clobbered.  This helper is the detector the router/correlation
# harness uses to measure that ordering (AC1/AC3).
# ===================================================================

HOT_SLOT_REUSE_WINDOW_SECONDS: float = 120.0
_slot_hot_last_owner: dict[int, tuple[str, float]] = {}
"""{slot_id: (session_id, last_save_monotonic)} for hot-reuse detection."""


def _is_hot_same_slot_session(
    slot_id: int | None, session_id: str | None
) -> bool:
    """True when *session_id* last saved *slot_id* within the hot window.

    Hot = same session reusing the same slot across turns without an
    intervening different owner.  Used to measure AC1/AC3 ordering:
    when hot, the restore-before-save serialization is the behaviour that
    recovers reuse; a miss here is a save-clobbered candidate.
    """
    if slot_id is None or not session_id:
        return False
    entry = _slot_hot_last_owner.get(slot_id)
    if entry is None:
        return False
    last_owner, last_at = entry
    if last_owner != session_id:
        return False
    return (time.monotonic() - last_at) <= HOT_SLOT_REUSE_WINDOW_SECONDS


def _record_hot_slot_owner(slot_id: int | None, session_id: str | None) -> None:
    """Record *session_id* as the last saver of *slot_id* for hot detection."""
    if slot_id is None or not session_id:
        return
    _slot_hot_last_owner[slot_id] = (session_id, time.monotonic())

# Back-compat alias used by some harnesses
is_hot_same_slot_session = _is_hot_same_slot_session


def _slot_filename_for_session(session_id: str, base_dir: Path | str) -> str:
    safe_id = _sanitize_session_id(session_id)
    return str(Path(base_dir) / f"slot_{safe_id}.bin")


def _endpoint_host_port(endpoint: str) -> tuple[str, int]:
    """Derive ``(host, port)`` from an endpoint URL for slot-path naming.

    Examples::

        http://192.168.0.199:8080  -> ("192.168.0.199", 8080)
        http://localhost:8080      -> ("localhost", 8080)
        http://my-host.org         -> ("my-host.org", 8080)

    Falls back to ``("localhost", 8080)`` when the URL cannot be parsed.
    """
    try:
        m = re.match(r"https?://([^/:]+):?(\d*)", endpoint or "")
        if m:
            host = m.group(1)
            port = int(m.group(2) or 8080)
            return host, port
    except Exception:
        pass
    return "localhost", 8080


def _build_slot_context(
    server_config: dict,
    session_id: str | None,
    body_json: dict | None = None,
    endpoint: str | None = None,
    estimated_tokens: int | None = None,
) -> tuple[int | None, str | None, float]:
    """Build the slot context for a request, applying persistence safeguards.

    Returns ``(None, None, timeout)`` — disabling slot persistence for this
    request — when any of these apply (LP-0MS91DHPZ001VWQO):

    - the request context exceeds ``session_slot_max_prompt_tokens``
      (saves serialize the whole KV cache, so large contexts ReadTimeout
      and can wedge the GPU), or
    - another local session is actively streaming (load-aware gate,
      ``session_slot_skip_when_busy``; LP-0MSI1RWLM007N367 F3), or
    - the slot is in circuit-breaker cooldown after repeated save/restore
      failures.

    When *endpoint* is provided the save/restore still targets that specific
    llama-server instance (LP-0MRPILSMW004T4H8), but the snapshot path is the
    shared ``session_slot_save_path`` root. llama-server accepts only a bare
    filename (``fs_validate_filename(..., allow_subdirs=False)``) and writes
    it under its own ``--slot-save-path``; a ``{host}-{port}`` subdirectory on
    the proxy side would therefore separate the snapshot from its sidecar and
    make every restore short-circuit (LP-0MVVI8TEU006KTOZ).

    When ``session_slot_timeout_per_token_seconds`` is configured, the
    returned timeout scales with the estimated context size, capped at
    ``session_slot_max_timeout_seconds``.

    *estimated_tokens* supplies that estimate for a caller with no request
    body of its own (the eviction save path, which holds a session prefix but
    not the request that filled the slot). It feeds the SAME estimate and the
    SAME adaptive formula as the body-derived path; ``0``/``None`` falls back
    to the body estimate, and an unknown context keeps the static base timeout
    (LP-0MVVX6RM3001P4EY).
    """
    slot_path = server_config.get("session_slot_save_path")
    slot_pool_size = int(server_config.get("session_slot_pool_size", 0) or 0)
    slot_timeout = float(server_config.get("session_slot_timeout_seconds", 3.0) or 3.0)
    slot_dir = _ensure_slot_dir(slot_path)
    if not session_id or not _slot_persistence_enabled(slot_dir, slot_pool_size):
        return None, None, slot_timeout
    slot_id = _slot_id_for_session(session_id, slot_pool_size, endpoint=endpoint)
    if slot_id is None:
        return None, None, slot_timeout

    # 1) Context-size gating: skip persistence for oversized contexts.
    max_prompt_tokens = int(server_config.get("session_slot_max_prompt_tokens", 0) or 0)
    # Dynamic derivation (LP-0MSEGPO77005CYCQ F3): when the static config
    # key is absent/0, derive the cap from the effective per-slot clamp — the
    # SAME source as the routing clamp (local_model_ctx_size // active_slots
    # - output headroom) — so it auto-adapts to slot-count/ctx-size changes
    # instead of freezing at a static value.
    # LP-0MTBOX45O005LD1S: when a hard-routing cap is configured, use that
    # as the single source for both persistence and routing so cache-restore
    # is never attempted above the routing cap (consistent AC4).
    if max_prompt_tokens <= 0:
        # Try the hard cap first; fall through to the
        # per-slot threshold when no hard cap is configured. The cap ratios
        # were mode-aware; with the mode axis removed (LP-0MVDT94F0003VHUA)
        # a single unified profile applies.
        try:
            from proxy.provider import compute_hard_routing_cap
            _hard_cap = compute_hard_routing_cap("fast", server_config)
            if _hard_cap > 0:
                max_prompt_tokens = _hard_cap
        except Exception:
            pass
        # LP-0MTE9HAF8008909G F3: pin the dynamic persistence cap to the
        # per-slot routing clamp (83285 / 126976 for the live 262K schedule)
        # so the router and the persistence gate use the same threshold.
        # The previous hard-cap derivation (70000 / 61440) left a gap where
        # the router accepted a request but persistence gated it out, which
        # disabled KV reuse for the largest sessions that benefit most.
        from proxy.provider import (
            _get_active_local_ctx_size as _persist_ctx_size,
        )
        from proxy.provider import (
            _get_active_local_slots as _persist_slots,
        )
        from proxy.provider import (
            effective_per_slot_threshold as _persist_clamp,
        )
        _persist_ctx = _persist_ctx_size(server_config)
        _persist_n = _persist_slots(server_config)
        _persist_threshold = _persist_clamp(_persist_ctx, _persist_n)
        if _persist_threshold > max_prompt_tokens:
            max_prompt_tokens = _persist_threshold
    per_token = float(server_config.get("session_slot_timeout_per_token_seconds", 0.0) or 0.0)
    explicit_estimate = int(estimated_tokens or 0)
    need_estimate = explicit_estimate > 0 or max_prompt_tokens > 0 or per_token > 0
    # Resolve the request's model config so the persistence estimate uses the
    # SAME tokenizer resolution chain as the routing clamp (AC3,
    # LP-0MSEQ71IF0003FRT). Falls back to None (server-level multiplier only)
    # when the model cannot be resolved (e.g. unit tests without a live
    # server, or requests with no model field). Skipped when the caller
    # already supplies the estimate.
    model_config = None
    if (
        explicit_estimate <= 0
        and isinstance(body_json, dict)
        and body_json.get("model")
    ):
        try:
            from proxy.lifecycle import get_model_config

            model_config = get_model_config(body_json.get("model"))
        except Exception:
            model_config = None
    if explicit_estimate > 0:
        estimated = explicit_estimate
    elif need_estimate:
        estimated = _estimate_slot_prompt_tokens(body_json, server_config, model_config)
    else:
        estimated = 0
    if max_prompt_tokens > 0 and estimated > max_prompt_tokens:
        logger.info(
            "slot persistence skipped session=%s estimated_tokens=%d max_prompt_tokens=%d reason=context_too_large",
            session_id[:8] if session_id else "unknown",
            estimated,
            max_prompt_tokens,
        )
        return None, None, slot_timeout

    # 2) Load-aware gating (LP-0MSI1RWLM007N367 F3): skip persistence when
    #    another local session is actively streaming. llama-server serializes
    #    each KV-cache copy behind its slot work, so saves issued under
    #    concurrent load exceed the adaptive timeout (ReadTimeout). The busy
    #    signal is proxy-side dispatch-lease state (no llama-server calls);
    #    the requesting session's own lease is excluded (at request start the
    #    session is not yet in the records anyway). Configurable via
    #    ``session_slot_skip_when_busy`` (enabled by the deployed config.yaml).
    if _slot_persistence_skip_when_busy(server_config, slot_id, session_id):
        busy = _slot_busy_state_snapshot(slot_id, exclude_session=session_id)
        logger.info(
            "slot persistence skipped session=%s slot=%s reason=slot_busy active_sessions=%s",
            session_id[:8] if session_id else "unknown",
            slot_id,
            busy["active_sessions"],
        )
        # Defer instead of dropping (LP-0MXMI4T8N006NR8B AC2): the snapshot is
        # still wanted, the pool is just busy. The retry happens on the next idle
        # window (flush_deferred_slot_saves) or is abandoned with a named reason.
        record_deferred_slot_save(
            session_id,
            slot_id,
            estimated_tokens=estimated,
            server_config=server_config,
            endpoint=endpoint,
        )
        return None, None, slot_timeout

    # 3) Adaptive timeout: scale with context size so legitimate saves of
    #    medium contexts don't spuriously time out.
    if per_token > 0:
        max_timeout = float(server_config.get("session_slot_max_timeout_seconds", 60.0) or 60.0)
        slot_timeout = min(slot_timeout + per_token * estimated, max_timeout)

    # 4) Circuit breaker: stop issuing saves/restores for a failing slot.
    if _slot_in_failure_cooldown(slot_id, server_config):
        return None, None, slot_timeout

    return slot_id, _slot_filename_for_session(session_id, slot_dir), slot_timeout


async def _invalidate_session_and_slot(
    session_id: str | None,
    reason: str,
    slot_filename: str | None,
) -> None:
    """
    Invalidate a session and clean up its slot file.

    The dispatch lease system (``_try_acquire_local_dispatch``) handles
    concurrency gating, session ownership, and timeout-based release
    independently — no scheduler admission layer exists.

    Args:
        session_id: The session to invalidate.
        reason: Invalidation reason string.
        slot_filename: Path to the slot persistence file to remove.

    Invariant (LP-0MWL5KLN1003E990): **every dispatch-record deletion pops the
    session's ``local_prefill_in_flight`` marker.** The resident record is
    deleted below, so the marker is popped through the shared
    :func:`proxy.router_helpers._pop_prefill_marker` helper — otherwise an
    orphaned marker outlives the session and denies every later local
    dispatch while llama-server reports free slots (the 2026-11-17 incident).
    """
    if session_id:
        try:
            srv = _srv()
            # Carry the invalidation class to the eviction callback so the
            # later ``session_evicted`` release line can name it
            # (LP-0MXKM6FHG003LJK1 AC3).
            try:
                await srv.session_manager.invalidate(session_id, reason=reason)
            except TypeError:
                # A session manager double without the additive keyword.
                await srv.session_manager.invalidate(session_id)
        except Exception:
            pass

        # Also release any dispatch lease record for this session
        try:
            from proxy.turn_id import get_turn_id, turn_field

            srv = _srv()
            async with srv.local_dispatch_records_lock:
                matching = [
                    k for k in srv.local_dispatch_records
                    if (isinstance(k, tuple) and k[1] == session_id)
                    or k == session_id
                ]
                for k in matching:
                    removed_record = srv.local_dispatch_records.pop(k, None)
                    try:
                        _srv().logger.info(
                            "lease_released session=%s reason=%s%s",
                            session_id if session_id else "unknown",
                            reason or "invalidation",
                            # Additive: the per-request turn id (empty when no
                            # turn is bound, keeping the legacy grammar).
                            turn_field(),
                        )
                    except Exception:
                        pass
                    # LP-0MVYWLHNI000AQ7X AC1: release attribution for the
                    # self-healing clamp. Imported here (session.py does not
                    # import router_helpers at module scope) and fail-soft, so
                    # an invalidation can never fail on the enrichment.
                    try:
                        from proxy.router_helpers import (
                            _note_local_dispatch_release,
                        )

                        _note_local_dispatch_release(
                            srv,
                            session_id,
                            reason=reason or "invalidation",
                            record=removed_record,
                            record_key=k,
                            turn=get_turn_id(),
                        )
                    except Exception:
                        pass
        except Exception:
            pass

        # AC (LP-0MWL5KLN1003E990): every dispatch-record deletion pops the
        # marker. Imported inside the function (session.py does not import
        # router_helpers at module scope) and fail-soft, so an invalidation can
        # never fail on the pop.
        try:
            from proxy.router_helpers import _pop_prefill_marker

            _pop_prefill_marker(_srv(), session_id)
        except Exception:
            pass
    # Free the slot registry entry (the measured prefill survives an ordinary
    # release, so an invalidation — which drops this session's prefix — must
    # forget it explicitly, LP-0MW959P9S005DJY7 AC1d).
    if session_id:
        try:
            from proxy.measured_prefill import clear_measured_prefill

            clear_measured_prefill(None, session_id)
        except Exception:
            pass
    _free_slot_assignment(session_id)

    # Clear cached ratio entries for this session (LP-0MRMMBZ7T007ER59)
    if session_id:
        try:
            from proxy.provider import clear_cached_ratio_for_session

            clear_cached_ratio_for_session(session_id)
        except Exception:
            pass
        # The session no longer owns a slot: drop its retention priority so a
        # parked waiter cannot jump the queue on stale credit
        # (LP-0MVI2VRT2000V1AP).
        try:
            from proxy import contention_queue

            contention_queue.forget_local_grant(session_id)
        except Exception:
            pass

    if reason:
        _record_session_invalidation(reason)
    # Drop the session's retained snapshot from the virtual-slot pool so a
    # stale entry cannot be restored into a free slot after invalidation
    # (LP-0MXNUGC3H006THEC).
    if session_id:
        try:
            from proxy.virtual_slot_scheduler import forget_session_snapshot

            server_cfg = getattr(_srv(), "config", None) or {}
            if isinstance(server_cfg, dict) and isinstance(server_cfg.get("server"), dict):
                server_cfg = server_cfg["server"]
            forget_session_snapshot(session_id, server_cfg)
        except Exception:
            pass
    # Every snapshot unlink goes through the coupling helper so a sidecar can
    # never outlive (or precede the removal of) its snapshot.
    # LP-0MVK0E80C009HUQC AC3.
    _retire_session_slot_snapshots(
        session_id, slot_filename, _session_slot_root()
    )


def _session_slot_root() -> str | None:
    """Return the configured slot-cache root (``None`` when unset)."""
    try:
        server_config = getattr(_srv(), "config", None) or {}
        if isinstance(server_config, dict) and isinstance(
            server_config.get("server"), dict
        ):
            server_config = server_config["server"]
        root = server_config.get("session_slot_save_path")
    except Exception:
        return None
    return str(root) if root else None


def _session_slot_candidates(session_id: str, slot_root: str | Path) -> list[str]:
    """Every snapshot path *session_id* could own: root plus endpoint dirs.

    Mirrors ``slot_cache_ratio._candidate_slot_filenames`` but without knowing
    which endpoint served the session, so the per-endpoint subdirectories
    (``{host}-{port}``) are enumerated rather than resolved
    (LP-0MRPILSMW004T4H8, LP-0MVK0E80C009HUQC).
    """
    name = f"slot_{_sanitize_session_id(session_id)}.bin"
    root = Path(slot_root)
    candidates = [str(root / name)]
    try:
        candidates.extend(str(child / name) for child in sorted(root.glob("*/")))
    except Exception:
        pass
    return candidates


def _retire_slot_snapshot(slot_filename: str | Path | None) -> None:
    """Delete a snapshot together with its routing-ratio sidecar.

    Never raises: retiring a slot file is best effort.
    """
    if not slot_filename:
        return
    try:
        Path(slot_filename).unlink(missing_ok=True)
    except Exception:
        pass
    try:
        from proxy.slot_cache_ratio import delete_slot_ratio_sidecar

        delete_slot_ratio_sidecar(slot_filename)
    except Exception:
        pass


def _retire_session_slot_snapshots(
    session_id: str | None,
    slot_filename: str | Path | None,
    slot_root: str | Path | None,
) -> None:
    """Retire a session's snapshot(s) and sidecar(s) as one unit.

    The named snapshot is retired first; then every candidate path for
    *session_id* (root layout plus endpoint subdirectories) is retired, which
    also clears an orphan sidecar whose snapshot is already gone. Callers that
    cannot resolve a filename (the router's history-mismatch path passes
    ``None``) therefore still leave no orphan behind — previously the whole
    block was skipped, which is how 139 sidecars accumulated against 0
    snapshots (LP-0MVK0E80C009HUQC AC3). Never raises.
    """
    retired: set[str] = set()
    try:
        if slot_filename:
            retired.add(str(slot_filename))
            _retire_slot_snapshot(slot_filename)
        if session_id and slot_root:
            for candidate in _session_slot_candidates(session_id, slot_root):
                if candidate in retired:
                    continue
                retired.add(candidate)
                _retire_slot_snapshot(candidate)
    except Exception:
        pass


# ===================================================================
# Slot lock coordination
# ===================================================================


class SlotLockCoordinator:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._locks: dict[int, asyncio.Lock] = {}
    def acquire(self, slot_id: int | None):
        @asynccontextmanager
        async def _guard():
            if slot_id is None:
                yield
                return
            async with self._lock:
                lock = self._locks.get(slot_id)
                if lock is None:
                    lock = asyncio.Lock()
                    self._locks[slot_id] = lock
            await lock.acquire()
            try:
                yield
            finally:
                lock.release()

        return _guard()


slot_lock_coordinator = SlotLockCoordinator()


# ===================================================================
# Session single-flight coordination
# ===================================================================


class SessionSingleFlightRejectedError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class SessionSingleFlightDuplicateError(Exception):
    """Raised when an identical request is already in flight for a session.

    Distinct from ``SessionSingleFlightRejectedError``: a duplicate is a
    retry of the *same* prompt while the original prefill is still running.
    The router returns a retryable 409 + Retry-After instead of queueing the
    retry (which would later re-prefill) or cancelling the original
    (LP-0MUCEFCV5006UKSZ).
    """

    def __init__(self, reason: str = "duplicate_inflight") -> None:
        super().__init__(reason)
        self.reason = reason


def _record_single_flight_duplicate() -> None:
    srv = _srv()
    try:
        srv.session_single_flight_observability["duplicate_events_total"] = (
            int(
                srv.session_single_flight_observability.get(
                    "duplicate_events_total", 0
                )
            )
            + 1
        )
    except Exception:
        pass


class SessionSingleFlightCoordinator:
    def __init__(self) -> None:
        self._state_lock = asyncio.Lock()
        self._states: dict[str, dict[str, Any]] = {}

    async def _get_state(self, session_id: str) -> dict[str, Any]:
        async with self._state_lock:
            state = self._states.get(session_id)
            if state is None:
                state = {
                    "lock": asyncio.Lock(),
                    "waiters": 0,
                    "active": False,
                    "request_hash": None,
                }
                self._states[session_id] = state
            return state

    def acquire(self, session_id: str | None, mode: str, max_queue_depth: int, queue_timeout_seconds: float | None = None, request_hash: str | None = None):
        @asynccontextmanager
        async def _guard():
            if not session_id:
                yield
                return

            state = await self._get_state(session_id)
            mode_norm = (mode or "queue").strip().lower()
            if mode_norm not in {"queue", "reject"}:
                mode_norm = "queue"

            is_waiting = False
            async with self._state_lock:
                if state["lock"].locked():
                    # LP-0MUCEFCV5006UKSZ: an identical request (same session +
                    # same messages hash) is a client retry of the prompt
                    # already being prefilled. Reject it as a duplicate so it
                    # neither queues behind (then re-prefills) nor cancels the
                    # original.
                    if request_hash is not None and state.get("request_hash") == request_hash:
                        _record_single_flight_duplicate()
                        raise SessionSingleFlightDuplicateError("duplicate_inflight")
                    if mode_norm == "reject":
                        _record_single_flight_reject()
                        raise SessionSingleFlightRejectedError("active_inflight")
                    if max_queue_depth is not None and state["waiters"] >= max_queue_depth:
                        _record_single_flight_reject()
                        raise SessionSingleFlightRejectedError("queue_full")
                    state["waiters"] += 1
                    is_waiting = True
                    _record_single_flight_queue()

            try:
                if queue_timeout_seconds is not None and queue_timeout_seconds > 0:
                    await asyncio.wait_for(
                        state["lock"].acquire(), timeout=queue_timeout_seconds
                    )
                else:
                    await state["lock"].acquire()
            except TimeoutError:
                async with self._state_lock:
                    if is_waiting:
                        state["waiters"] = max(0, state["waiters"] - 1)
                _record_single_flight_reject()
                raise SessionSingleFlightRejectedError("queue_timeout")
            async with self._state_lock:
                if is_waiting:
                    state["waiters"] = max(0, state["waiters"] - 1)
                state["active"] = True
                state["request_hash"] = request_hash
                session_single_flight_observability["active_sessions_current"] = sum(
                    1 for s in self._states.values() if s.get("active")
                )
                session_single_flight_observability["queue_depth_current"] = sum(
                    int(s.get("waiters", 0)) for s in self._states.values()
                )

            try:
                yield
            finally:
                state["lock"].release()
                async with self._state_lock:
                    state["active"] = False
                    state["request_hash"] = None
                    if not state["lock"].locked() and state["waiters"] == 0:
                        self._states.pop(session_id, None)
                    session_single_flight_observability["active_sessions_current"] = sum(
                        1 for s in self._states.values() if s.get("active")
                    )
                    session_single_flight_observability["queue_depth_current"] = sum(
                        int(s.get("waiters", 0)) for s in self._states.values()
                    )

        return _guard()

    def metrics_snapshot(self) -> dict:
        return dict(session_single_flight_observability)


session_single_flight_coordinator = SessionSingleFlightCoordinator()


# ===================================================================
# Guardrail / repetition detection
# ===================================================================


def _should_cutoff_for_repetition(
    response_text: str,
    min_pattern_chars: int,
    min_repeats: int,
) -> bool:
    if not response_text:
        return False
    pattern_len = max(1, int(min_pattern_chars))
    repeats = max(2, int(min_repeats))
    tail_len = pattern_len * repeats
    if len(response_text) < tail_len:
        return False
    tail = response_text[-tail_len:]
    pattern = tail[-pattern_len:]
    if not pattern.strip():
        return False
    return tail == pattern * repeats


def _evaluate_token_rate_guardrail(
    chunk_history: list[tuple[float, str]],
    max_token_rate: int,
    window_seconds: int,
    model_name: str | None = None,
) -> bool:
    """Evaluate whether token generation rate exceeds threshold over a rolling window.

    Computes tokens/second from the chunk history using ``count_text_tokens``
    and triggers only when the rate has been sustained over the *full* window
    duration (i.e. the window is fully populated with data).

    Args:
        chunk_history: List of ``(timestamp, chunk_text)`` tuples in chronological
            order. Timestamps are from ``time.monotonic()``.
        max_token_rate: Maximum allowed tokens per second. 0 or negative = disabled.
        window_seconds: Duration of the rolling window in seconds.
        model_name: Optional model name passed to ``count_text_tokens``.

    Returns:
        True if the sustained token rate exceeds ``max_token_rate`` over the
        full window; False otherwise.
    """
    if max_token_rate <= 0 or not chunk_history or len(chunk_history) < 2:
        return False

    from proxy.utils import count_text_tokens

    now = chunk_history[-1][0]
    window_start = now - window_seconds

    # Only consider chunks within the rolling window
    window_chunks = [(t, text) for t, text in chunk_history if t >= window_start]

    if len(window_chunks) < 2:
        return False

    # Compute total tokens and elapsed time over the window
    total_tokens = sum(
        count_text_tokens(text, model_name) for _, text in window_chunks
    )
    elapsed = window_chunks[-1][0] - window_chunks[0][0]

    if elapsed <= 0:
        return False

    tokens_per_second = total_tokens / elapsed

    # Only trigger once the window is fully populated (elapsed >= window_seconds)
    # to avoid false positives on short bursts.
    if elapsed >= window_seconds and tokens_per_second > max_token_rate:
        return True

    return False


def evaluate_stream_guardrail(
    runtime_seconds: float,
    completion_tokens: int,
    response_text: str,
    max_runtime_seconds: float | None,
    max_completion_tokens: int | None,
    repetition_min_pattern_chars: int,
    repetition_min_repeats: int,
    # Token-rate guardrail parameters (new in token-rate feature)
    chunk_history: list[tuple[float, str]] | None = None,
    max_token_rate: int = 0,
    token_rate_window_seconds: int = 5,
) -> str | None:
    """Evaluate whether the stream should be stopped due to guardrail violations.

    Priority order:
    1. Runtime cutoff - indicates a true runaway loop
    2. Repetition detection - indicates the model is stuck in a loop
    3. Token-rate guardrail - monitors tokens/second over a rolling window
       (only evaluated when enabled, i.e. ``max_token_rate > 0``)

    Note: The hard completion_tokens cutoff has been removed. Legitimate long
    responses should not be cut off. Loop detection via repetition check is
    used instead to catch runaway generation.
    """
    if max_runtime_seconds and runtime_seconds >= max_runtime_seconds:
        return "runtime"
    if _should_cutoff_for_repetition(response_text, repetition_min_pattern_chars, repetition_min_repeats):
        return "repetition"
    if max_token_rate > 0 and _evaluate_token_rate_guardrail(
        chunk_history or [],
        max_token_rate,
        token_rate_window_seconds,
    ):
        return "token_rate"
    return None


def _should_invalidate_on_guardrail(
    guardrail_reason: str | None,
    invalidate_on_cutoff: bool,
    invalidate_on_repetition: bool,
) -> bool:
    """Determine whether a session should be invalidated due to a guardrail.

    By default:
    - "runtime" guardrail invalidates the session (indicates true runaway loop)
    - "repetition" guardrail does NOT invalidate by default (let client retry)
    - "token_rate" guardrail does NOT invalidate (consistent with repetition)
    - "completion_tokens" guardrail never invalidates (removed in favor of loop detection)
    """
    if not guardrail_reason:
        return False
    if guardrail_reason == "repetition":
        return bool(invalidate_on_repetition)
    # token_rate guardrail does not invalidate by default (consistent with repetition)
    if guardrail_reason == "token_rate":
        return False
    # completion_tokens reason should never cause invalidation
    # (it's no longer a guardrail reason, but handle defensively)
    if guardrail_reason == "completion_tokens":
        return False
    return bool(invalidate_on_cutoff)


# ===================================================================
# Session history helpers
# ===================================================================


def merge_session_history_for_update(
    existing_messages: list[dict[str, Any]],
    request_messages: list[dict[str, Any]],
    delta_messages: list[dict[str, Any]] | None,
    is_delta_request: bool,
    assistant_content: str | None,
    assistant_message: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Merge session history for update after a response.

    When ``is_delta_request`` and ``delta_messages`` are present, appends
    the delta to the existing messages. Otherwise replaces the session's
    history with ``request_messages`` from the client.

    **Dispatch-base contract (LP-0MTXGU9N1009QNSB AC3):** when compaction
    fires, the dispatch body carries the compacted history (not the
    client's original full history). The ``request_messages`` in that
    case ARE the compacted messages, so this function correctly stores
    the compacted base — ensuring durability across turns.
    """
    if is_delta_request and delta_messages:
        merged = list(existing_messages) + list(delta_messages)
    else:
        merged = list(request_messages)

    if assistant_message is not None:
        merged.append(dict(assistant_message))
    elif assistant_content:
        if (
            not merged
            or merged[-1].get("role") != "assistant"
            or merged[-1].get("content") != assistant_content
        ):
            merged.append({"role": "assistant", "content": assistant_content})
    return merged


# ===================================================================
# Delta routing classification
# ===================================================================


def _classify_delta_routing(
    history_matches: bool,
    delta_message_count: int,
    restore_confirmed: bool,
    require_restore_signal: bool = True,
    force_full_prompt: bool = False,
) -> tuple[bool, str | None]:
    """Decide whether to use delta routing.

    When ``require_restore_signal`` is True, delta routing requires explicit
    restore confirmation from backend signals/logs.

    ``force_full_prompt=True`` (set by config for all proxy models) disables
    delta routing — the session must dispatch its full prompt every turn.
    This is the legacy path that prevented compaction from being durable
    (LP-0MTXGU9N1009QNSB): the client resends its full, uncompacted history
    every request, and ``force_full_prompt`` causes the proxy to reject
    delta routing and replace the session store with the client's full body.

    Returns (use_delta, reason) where reason is None when delta can be used,
    or a string explaining why a full re-process is required.
    """
    if not history_matches:
        logger.warning(
            "cache_invalidation: full re-process required - history_mismatch"
        )
        return False, "history_mismatch"
    if delta_message_count <= 0:
        logger.warning(
            "cache_invalidation: full re-process required - no_new_messages "
            "(delta_message_count=%s)", delta_message_count
        )
        return False, "no_new_messages"
    if force_full_prompt:
        logger.info(
            "cache_invalidation: full re-process required - "
            "delta_disabled (force_full_prompt=True)"
        )
        return False, "delta_disabled"
    if require_restore_signal and not restore_confirmed:
        logger.warning(
            "cache_invalidation: full re-process required - "
            "missing_restore_signal"
        )
        return False, "missing_restore_signal"
    return True, None


def _has_explicit_restore_signal(
    response_headers: dict[str, str],
    response_json: dict[str, Any] | None = None,
) -> bool:
    """Return True only when explicit backend restore evidence is present."""
    header_candidates = {
        "x-llama-session-restored",
        "x-session-restored",
        "x-llama-cache-restored",
        "x-kv-cache-restored",
        "x-cache-restored",
    }
    for key, value in response_headers.items():
        if key.lower() not in header_candidates:
            continue
        normalized = str(value).strip().lower()
        if normalized in {"1", "true", "yes", "restored", "hit"}:
            return True

    if isinstance(response_json, dict):
        for field in (
            "session_restored",
            "cache_restored",
            "restore_success",
            "kv_cache_restored",
        ):
            if response_json.get(field) is True:
                return True
    return False


# ===================================================================
# Session header resolution
# ===================================================================


def _resolve_session_id_header(
    headers: dict,
) -> tuple[str | None, str | None]:
    """Resolve a session identifier from request headers.

    Priority order:
    1. ``X-Session-Id``
    2. ``session_id``
    3. ``X-Client-Request-Id``
    4. ``X-Session-Affinity``

    Header lookup is case-insensitive **by construction**: Starlette's
    ``Headers`` already is, but a plain dict (in-process callers, test doubles,
    a hand-built request) is not, so a lowercase miss falls back to a
    case-insensitive scan. Without that, the same request resolves a session
    id through the HTTP stack and loses it through an in-process caller — which
    silently disables every per-session behaviour keyed on it (the bounded
    deferral budget, LP-0MVUH9PL0005PW90).

    Returns ``(session_id, source_header_name)``.
    """
    for header_name in ("x-session-id", "session_id", "x-client-request-id", "x-session-affinity"):
        value = headers.get(header_name)
        if not value:
            value = _case_insensitive_header_value(headers, header_name)
        if value:
            return value, header_name
    return None, None


def _case_insensitive_header_value(headers: dict, header_name: str):
    """``headers[header_name]`` ignoring key case (plain-dict tolerant)."""
    try:
        items = headers.items()
    except Exception:  # pragma: no cover - exotic header containers
        return None
    try:
        for key, value in items:
            if str(key).lower() == header_name and value:
                return value
    except Exception:  # pragma: no cover - exotic header containers
        return None
    return None


def _log_session_header_resolution(
    session_id_header: str | None,
    header_source: str | None,
) -> None:
    """Log whether a session header was provided on the request."""
    try:
        srv = _srv()
        if header_source:
            prefix = session_id_header[:8] if session_id_header else "unknown"
            srv.logger.info(
                "Session header resolved: source=%s session=%s...",
                header_source,
                prefix,
            )
        else:
            srv.logger.info("No session header provided; proxy will generate session id")
    except Exception:
        pass


async def save_idle_lease_owners_before_lend(
    server_config: dict | None,
    *,
    endpoint: str | None = None,
) -> list[dict]:
    """Persist bound lease owners' snapshots before a verified-idle lend.

    LP-0MXMI4T8N006NR8B AC1: at the verified-idle reuse decision the owner's KV
    is still intact — saving it before another session is admitted onto the
    slot keeps the warmth restorable. Every save goes through the existing
    eviction gate (``plan_eviction_snapshot``), so a busy slot defers with a
    named reason rather than blocking admission. Never raises: a save failure
    must not refuse local work.
    """
    reports: list[dict] = []
    try:
        owners = [
            owner
            for key, owner in list(_slot_owners.items())
            if endpoint is None or _slot_key_endpoint(key) in ("", endpoint)
        ]
    except Exception:
        return reports
    for owner in owners:
        try:
            report = await save_evicted_session_snapshot(
                owner, server_config or {}, endpoint=endpoint, reason="idle_lease_lend"
            )
            reports.append(report)
        except Exception:
            continue
    return reports
