"""
Session management for incremental prompt ingestion.

Provides a SessionManager that tracks per-session message history and
supports hybrid session ID generation (client-supplied X-Session-Id
header or proxy-generated UUID v4).

Sessions expire after a configurable TTL of inactivity (default 3 hours)
and are evicted from memory by a background cleanup task.
"""

import asyncio
import inspect
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger("llama-proxy")

# Default session inactivity TTL in seconds (3 hours)
DEFAULT_SESSION_TTL_SECONDS = 3 * 60 * 60


@dataclass
class Session:
    """Represents a single conversation session."""

    session_id: str
    created_at: float = field(default_factory=time.monotonic)
    last_activity_at: float = field(default_factory=time.monotonic)
    message_count: int = 0
    # Stores the list of messages (role, content) tuples for delta computation
    messages: list[dict[str, Any]] = field(default_factory=list)
    # Tracks whether the session has been invalidated (e.g. due to message edit)
    invalidated: bool = False
    # Why the session was invalidated (the ``history_mismatch`` /
    # ``guardrail_*`` class), so the eviction release line can name it
    # (LP-0MXKM6FHG003LJK1 AC3). ``None`` when unknown.
    invalidation_reason: str | None = None
    # Set to True after explicit backend restore evidence is observed.
    restore_confirmed: bool = False
    # Number of client messages that made up the full history at the last
    # live compaction (LP-0MTVXP7DG00613ZB AC2). The client keeps resending
    # its pre-compaction history, so this offset anchors the delta heal.
    # None = never compacted.
    compacted_from_count: int | None = None
    # Length of the stored compacted base at compaction time. Messages
    # appended after the compaction (the assistant response, tool results)
    # live at ``messages[compacted_base_count:]`` and are already present in
    # the client's next request; the heal uses this to strip them from the
    # computed delta. None = never compacted.
    compacted_base_count: int | None = None
    # Count of turns this session has been served by the local model
    # (LP-0MVTDU6Y1004ZCGX AC2). Recorded on the successful local-completion
    # path and read by the local→remote boundary-compaction decision. This is
    # a *recorded* counter, deliberately never derived from a live slot
    # assignment: releasing, evicting or save/restoring a slot must not
    # disqualify an otherwise locally-served session.
    locally_served_turns: int = 0

    @property
    def age_seconds(self) -> float:
        return time.monotonic() - self.created_at

    @property
    def idle_seconds(self) -> float:
        return time.monotonic() - self.last_activity_at

    def touch(self) -> None:
        """Update last_activity_at to now."""
        self.last_activity_at = time.monotonic()

    def is_expired(self, ttl: float) -> bool:
        """Return True if this session has been idle longer than ttl seconds."""
        return self.idle_seconds > ttl


def _callback_accepts_reason(callback: Callable[..., Awaitable[None]]) -> bool:
    """True when *callback* accepts a second positional ``reason`` argument.

    Used to forward the invalidation class to eviction callbacks without
    breaking one-argument callbacks (LP-0MXKM6FHG003LJK1 AC3). Fail-open: an
    uninspectable callable is treated as one-argument.
    """
    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        return False
    positional = [
        param
        for param in signature.parameters.values()
        if param.kind
        in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD, param.VAR_POSITIONAL)
    ]
    return len(positional) >= 2 or any(
        param.kind is param.VAR_KEYWORD
        for param in signature.parameters.values()
    )


def _role_content_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Same prefix comparison the delta protocol uses (role + content only)."""
    return (
        isinstance(a, dict)
        and isinstance(b, dict)
        and a.get("role") == b.get("role")
        and a.get("content") == b.get("content")
    )


def compute_post_compaction_delta(
    session,
    incoming_messages: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Heal the client/session sync break after a live compaction (AC2).

    A live compaction replaces the stored history with a shortened list, but
    the client keeps sending its full pre-compaction history. The next
    request therefore prefix-mismatches and would normally invalidate the
    session — undoing the compaction and dropping the KV cache.

    The stored history records ``compacted_from_count`` (the client's full
    history length at compaction time) and ``compacted_base_count`` (the
    length of the stored compacted base), see
    :meth:`SessionManager.mark_compacted`.

    Let ``block`` be everything in the stored history after the injected
    summary marker — the compacted recent turns plus the messages appended
    after compaction (assistant / tool results). In the client's incoming
    history those messages appear verbatim ending at
    ``known_end = compacted_from_count + len(appended)``. When the block
    matches there, everything at ``incoming[known_end:]`` is genuinely new
    and the delta protocol can append it to the compacted base — the
    compacted history persists and the session is not invalidated.

    Returns the delta message list when the heal applies, otherwise ``None``
    (the caller keeps the existing invalidation behavior).
    """
    try:
        from proxy.compaction import _is_compaction_summary_message
    except Exception:
        return None

    from_count = getattr(session, "compacted_from_count", None)
    base_count = getattr(session, "compacted_base_count", None)
    if not isinstance(from_count, int) or from_count <= 0:
        return None
    if not isinstance(base_count, int) or base_count <= 0:
        return None
    if not isinstance(incoming_messages, list):
        return None
    stored = list(getattr(session, "messages", None) or [])
    if not stored or base_count > len(stored):
        return None

    base = stored[:base_count]
    appended_count = len(stored) - base_count
    summary_idx = next(
        (i for i, m in enumerate(base) if _is_compaction_summary_message(m)),
        None,
    )
    if summary_idx is None:
        return None

    # Everything after the summary marker: compacted recent turns + appended.
    block = stored[summary_idx + 1 :]
    block_len = len(block)
    if block_len <= 0:
        return None

    known_end = from_count + appended_count
    if known_end >= len(incoming_messages) or known_end - block_len < 0:
        return None

    anchor = incoming_messages[known_end - block_len : known_end]
    if not all(
        _role_content_equal(a, b) for a, b in zip(block, anchor, strict=False)
    ):
        return None

    delta = list(incoming_messages[known_end:])
    if not delta:
        return None
    return delta


class SessionManager:
    """In-memory session registry with TTL-based eviction.

    Usage::

        manager = SessionManager(ttl_seconds=10800)
        # Create or retrieve a session
        session = manager.get_or_create("client-provided-id")
        # Update session with new messages
        manager.update_messages(session.session_id, messages)
    """

    def __init__(self, ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS, cleanup_interval_seconds: float = 300.0):
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, Session] = {}
        self._lock = asyncio.Lock()
        self._cleanup_task: asyncio.Task | None = None
        self._cleanup_interval_seconds: float = cleanup_interval_seconds
        # Metrics
        self._sessions_created: int = 0
        self._sessions_expired: int = 0
        # Optional callback fired when a session is evicted (expired/invalidated/removed)
        # Signature: async def callback(session_id: str) -> None, or an optional
        # second positional ``reason: str | None`` naming the invalidation class
        # (LP-0MXKM6FHG003LJK1 AC3).
        self._eviction_callback: Callable[..., Awaitable[None]] | None = None

    # ----------------------------------------------------------------
    # Session lifecycle
    # ----------------------------------------------------------------

    def set_eviction_callback(self, callback: Callable[..., Awaitable[None]]) -> None:
        """Register a callback invoked when a session is evicted (expired/removed).

        The callback receives the evicted session_id (plus the invalidation
        ``reason`` when it declares a second positional parameter) and is
        fire-and-forget (exceptions are logged but not propagated).
        """
        self._eviction_callback = callback

    async def _fire_eviction_callback(
        self, session_id: str, reason: str | None = None
    ) -> None:
        """Fire the eviction callback for the given session_id (fire-and-forget).

        *reason* is the invalidation class (``history_mismatch`` ...) when the
        eviction follows an explicit invalidation; callbacks that accept only
        the session id are called with that one argument so existing callers
        stay compatible (LP-0MXKM6FHG003LJK1 AC3). Exceptions are caught and
        logged so they do not propagate to the caller.
        """
        cb = self._eviction_callback
        if cb is None:
            return
        try:
            if reason is not None and _callback_accepts_reason(cb):
                await cb(session_id, reason)
            else:
                await cb(session_id)
        except Exception:
            logger.exception(
                "Eviction callback failed for session %s",
                session_id[:8] if session_id else "unknown",
            )

    async def get_or_create(
        self, session_id: str | None = None
    ) -> tuple[Session, bool]:
        """Return an existing session or create a new one.

        Args:
            session_id: Client-supplied session ID. If None, a UUID v4
                is generated.

        Returns:
            A tuple ``(session, created)`` where *created* is True when
            a new session was created.
        """
        evicted: tuple[str, str | None] | None = None
        async with self._lock:
            if session_id is not None:
                existing = self._sessions.get(session_id)
                if existing is not None:
                    if existing.is_expired(self.ttl_seconds):
                        # Session expired – evict and create fresh
                        del self._sessions[session_id]
                        self._sessions_expired += 1
                        evicted = (session_id, None)
                        logger.info(
                            f"Session {session_id} expired (idle "
                            f"{existing.idle_seconds:.0f}s), evicting"
                        )
                    elif existing.invalidated:
                        # Session was invalidated (e.g. message edit) –
                        # remove and create fresh
                        del self._sessions[session_id]
                        self._sessions_expired += 1
                        evicted = (session_id, existing.invalidation_reason)
                        logger.info(
                            f"Session {session_id} invalidated, creating new"
                        )
                    else:
                        # Valid session – touch and return
                        existing.touch()
                        return existing, False

            # Create new session
            new_id = session_id if session_id is not None else str(uuid.uuid4())
            session = Session(session_id=new_id)
            self._sessions[new_id] = session
            self._sessions_created += 1
            logger.info(f"Created new session {new_id[:8]}...")

        # Fire callback after lock release
        if evicted is not None:
            await self._fire_eviction_callback(evicted[0], evicted[1])

        return session, True

    async def get(self, session_id: str) -> Session | None:
        """Return a session by ID without creating one.

        Returns None if the session does not exist or has expired.
        Expired sessions are evicted.
        """
        evicted_reason: str | None = None
        evicted = False
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if session.is_expired(self.ttl_seconds) or session.invalidated:
                evicted_reason = (
                    session.invalidation_reason if session.invalidated else None
                )
                del self._sessions[session_id]
                self._sessions_expired += 1
                evicted = True
                session = None
            else:
                session.touch()

        # Fire callback after lock release
        if evicted:
            await self._fire_eviction_callback(session_id, evicted_reason)

        return session

    async def invalidate(self, session_id: str, reason: str | None = None) -> bool:
        """Mark a session as invalidated so the next request creates a fresh one.

        *reason* is the invalidation class (``history_mismatch``, a
        ``guardrail_*`` token, ...); it is carried to the eviction callback so
        a later ``session_evicted`` release line can name why the session was
        invalidated (LP-0MXKM6FHG003LJK1 AC3).

        Returns True if the session was found and invalidated, False otherwise.
        """
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            session.invalidated = True
            session.invalidation_reason = reason
            suffix = f" reason={reason}" if reason else ""
            logger.info(f"Session {session_id[:8]}... invalidated{suffix}")
            return True

    async def remove(self, session_id: str) -> bool:
        """Remove a session from the registry.

        Returns True if the session existed and was removed.  The eviction
        callback (e.g. dispatch lease release) is fired after the lock is
        released.
        """
        async with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                _to_notify = session_id
            else:
                _to_notify = None

        if _to_notify is not None:
            await self._fire_eviction_callback(_to_notify)

        return _to_notify is not None

    async def list_sessions(self) -> list[dict[str, Any]]:
        """Return all active session IDs with their metadata.

        Returns a list of dicts with session info including
        ``session_id``, ``created_at``, ``last_activity_at``,
        ``response_time`` (ISO8601), ``message_count``,
        ``idle_seconds``, ``age_seconds``, ``invalidated``, and
        ``restore_confirmed``.

        Expired sessions are evicted before listing.
        """
        now = time.monotonic()
        wall_now = time.time()
        monotonic_offset = wall_now - now
        sessions: list[dict[str, Any]] = []
        async with self._lock:
            expired_ids = []
            for sid, session in self._sessions.items():
                if now - session.last_activity_at > self.ttl_seconds:
                    expired_ids.append(sid)
                else:
                    # Convert monotonic timestamps to wall-clock ISO8601 for sorting
                    wall_last = monotonic_offset + session.last_activity_at
                    _wall_created = monotonic_offset + session.created_at
                    response_time_str = datetime.fromtimestamp(wall_last, tz=UTC).isoformat(timespec="seconds")
                    sessions.append({
                        "session_id": sid,
                        "created_at": session.created_at,
                        "last_activity_at": session.last_activity_at,
                        "response_time": response_time_str,
                        "last_activity": response_time_str,
                        "message_count": session.message_count,
                        "idle_seconds": round(session.idle_seconds, 1),
                        "age_seconds": round(session.age_seconds, 1),
                        "invalidated": session.invalidated,
                        "restore_confirmed": session.restore_confirmed,
                    })
            for sid in expired_ids:
                del self._sessions[sid]
                self._sessions_expired += 1
        return sessions

    # ----------------------------------------------------------------
    # Message history management
    # ----------------------------------------------------------------

    def compute_delta(
        self,
        existing_messages: list[dict[str, Any]],
        incoming_messages: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], bool]:
        """Compute the delta (new messages) between existing and incoming.

        The incoming message list must start with the same messages as the
        existing history. Any messages that extend beyond the existing
        history are the delta.

        If the incoming messages do not match the existing history prefix
        (indicating an edit), returns the entire incoming messages and
        marks the session for invalidation.

        Returns:
            A tuple ``(delta_messages, history_matches)`` where
            *delta_messages* is the list of new messages and
            *history_matches* is True if the prefix matched.
        """
        if not existing_messages:
            # No prior history – entire incoming is the delta
            return list(incoming_messages), True

        if not incoming_messages:
            return [], True

        # Check that the incoming messages start with the existing history
        if len(incoming_messages) < len(existing_messages):
            # Incoming is shorter than existing – can't be a prefix match.
            # This means the conversation was edited.
            return list(incoming_messages), False

        # Compare prefix
        for i, existing_msg in enumerate(existing_messages):
            incoming_msg = incoming_messages[i]
            if (
                existing_msg.get("role") != incoming_msg.get("role")
                or existing_msg.get("content") != incoming_msg.get("content")
            ):
                # Mismatch – history was edited
                return list(incoming_messages), False

        # Prefix matches – delta is the remaining messages
        delta = incoming_messages[len(existing_messages) :]
        return delta, True

    def compute_delta_metrics(
        self,
        existing_messages: list[dict[str, Any]],
        incoming_messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Return deterministic payload metrics for full vs delta ingestion.

        The output is intended for tests/diagnostics and can be used to
        quantify payload reduction independently from backend restore behavior.
        """
        delta_messages, history_matches = self.compute_delta(
            existing_messages, incoming_messages
        )

        # Stable JSON serialization for byte-size comparisons.
        full_payload_bytes = len(
            json.dumps(incoming_messages, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
        delta_payload_bytes = len(
            json.dumps(delta_messages, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )

        reduction_ratio = 0.0
        if full_payload_bytes > 0:
            reduction_ratio = max(0.0, min(1.0, 1.0 - (delta_payload_bytes / full_payload_bytes)))

        reason: str | None = None
        mode = "delta"
        if not history_matches:
            mode = "full"
            reason = "history_mismatch"
            reduction_ratio = 0.0
        elif not existing_messages:
            mode = "full"
            reason = "no_existing_history"
            reduction_ratio = 0.0
        elif not delta_messages:
            mode = "delta"
            reason = "no_new_messages"

        return {
            "history_matches": history_matches,
            "mode": mode,
            "fallback_reason": reason,
            "full_payload_bytes": full_payload_bytes,
            "delta_payload_bytes": delta_payload_bytes,
            "reduction_ratio": reduction_ratio,
            "reduction_percent": round(reduction_ratio * 100.0, 2),
            "delta_message_count": len(delta_messages),
            "incoming_message_count": len(incoming_messages),
        }

    async def update_messages(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
    ) -> bool:
        """Update the session's message history with the full message list.

        This replaces the stored history with the provided messages and
        increments the message count.

        Note: the compaction anchors (``compacted_from_count`` /
        ``compacted_base_count``) are deliberately NOT cleared here — the
        post-compaction delta heal (LP-0MTVXP7DG00613ZB AC2) relies on them
        across subsequent response-time history updates. A genuinely new
        session starts with the attributes unset.

        Returns True if the session was found and updated, False otherwise.
        """
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            session.messages = list(messages)
            session.message_count = len(messages)
            session.touch()
            return True

    async def mark_compacted(
        self, session_id: str, from_count: int, base_count: int | None = None,
    ) -> bool:
        """Record the anchors produced by a live compaction.

        Called after the compacted history has been stored (LP-0MTVXP7DG00613ZB
        AC2). *from_count* is the number of messages in the full client
        history at compaction time; *base_count* is the number of messages in
        the stored compacted base (defaults to the current stored length).

        Returns True when the session was found and updated.
        """
        try:
            count = int(from_count)
        except (TypeError, ValueError):
            return False
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            if base_count is None:
                base = len(session.messages)
            else:
                try:
                    base = int(base_count)
                except (TypeError, ValueError):
                    base = len(session.messages)
            session.compacted_from_count = max(0, count)
            session.compacted_base_count = max(0, base)
            session.touch()
            return True

    async def set_restore_confirmed(self, session_id: str, confirmed: bool) -> bool:
        """Update strict restore-confirmed state for a session."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            session.restore_confirmed = bool(confirmed)
            session.touch()
            return True

    async def mark_locally_served(self, session_id: str, turns: int = 1) -> bool:
        """Record that *turns* more turns were served by the local model.

        Called from the successful local-dispatch completion path
        (LP-0MVTDU6Y1004ZCGX AC2). The counter is the provenance signal the
        local→remote boundary-compaction decision reads: it lives in the
        session store, so it survives slot release, eviction of the slot
        assignment and KV save/restore.

        Returns True when the session was found and updated, False otherwise
        (unknown session, or a non-positive *turns* value).
        """
        try:
            increment = int(turns)
        except (TypeError, ValueError):
            return False
        if increment <= 0:
            return False
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            session.locally_served_turns += increment
            session.touch()
            return True

    async def has_local_provenance(self, session_id: str) -> bool:
        """True when the session store records ≥1 locally-served turn.

        The boundary-compaction provenance signal (LP-0MVTDU6Y1004ZCGX AC2).
        Reads the recorded counter only — never the live slot registry — so a
        released or save/restored slot does not disqualify a session. Unknown
        sessions (never seen, or evicted) have no provenance.
        """
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            return session.locally_served_turns > 0

    async def append_messages(
        self,
        session_id: str,
        new_messages: list[dict[str, Any]],
    ) -> bool:
        """Append new messages to the session's history.

        Returns True if the session was found and updated, False otherwise.
        """
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            session.messages.extend(new_messages)
            session.message_count = len(session.messages)
            session.touch()
            return True

    # ----------------------------------------------------------------
    # Cleanup and metrics
    # ----------------------------------------------------------------

    async def cleanup_expired(self) -> int:
        """Evict all expired and invalidated sessions.

        Returns the number of sessions evicted.  Eviction callbacks
        (e.g. dispatch lease release) are fired after the lock is
        released so the callback does not prolong lock contention.
        """
        async with self._lock:
            expired_ids = [
                sid
                for sid, session in self._sessions.items()
                if session.is_expired(self.ttl_seconds) or session.invalidated
            ]
            reasons = {
                sid: self._sessions[sid].invalidation_reason
                for sid in expired_ids
            }
            for sid in expired_ids:
                del self._sessions[sid]
            self._sessions_expired += len(expired_ids)
            if expired_ids:
                logger.info(
                    f"Evicted {len(expired_ids)} expired/invalidated session(s)"
                )
            # Collect IDs (and invalidation reasons) to fire callbacks for
            # after lock release.
            _to_notify = (
                [(sid, reasons.get(sid)) for sid in expired_ids]
                if self._eviction_callback
                else []
            )

        # Fire callbacks outside the lock to avoid deadlocks
        for sid, reason in _to_notify:
            await self._fire_eviction_callback(sid, reason)

        return len(expired_ids)

    async def _cleanup_loop(self) -> None:
        """Background task that periodically evicts expired sessions."""
        try:
            while True:
                await asyncio.sleep(self._cleanup_interval_seconds)
                evicted = await self.cleanup_expired()
                if evicted:
                    logger.info(
                        f"Background cleanup evicted {evicted} session(s)"
                    )
        except asyncio.CancelledError:
            logger.info("Session cleanup task cancelled")
        except Exception:
            logger.exception("Unexpected error in session cleanup loop")

    def start_cleanup_task(self) -> None:
        """Start the background cleanup task.

        Safe to call multiple times; only starts one task.
        """
        if self._cleanup_task is None or self._cleanup_task.done():
            try:
                loop = asyncio.get_running_loop()
                self._cleanup_task = loop.create_task(self._cleanup_loop())
                logger.info("Session cleanup task started")
            except RuntimeError:
                logger.warning(
                    "No running event loop; session cleanup task not started"
                )

    def stop_cleanup_task(self) -> None:
        """Cancel the background cleanup task."""
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()
            self._cleanup_task = None
            logger.info("Session cleanup task stopped")

    @property
    def active_session_count(self) -> int:
        """Return the number of active sessions (excluding expired)."""
        return len(self._sessions)

    @property
    def total_sessions_created(self) -> int:
        return self._sessions_created

    @property
    def total_sessions_expired(self) -> int:
        return self._sessions_expired

    def get_metrics(self) -> dict[str, Any]:
        """Return session metrics as a dict for observability."""
        return {
            "sessions_active": self.active_session_count,
            "sessions_created_total": self.total_sessions_created,
            "sessions_expired_total": self.total_sessions_expired,
        }

    def get_session_info(self, session_id: str) -> dict[str, Any] | None:
        """Return session info as a dict without creating it.

        Returns None if session not found.
        """
        session = self._sessions.get(session_id)
        if session is None:
            return None
        return {
            "session_id": session.session_id,
            "created_at": session.created_at,
            "last_activity_at": session.last_activity_at,
            "message_count": session.message_count,
            "idle_seconds": round(session.idle_seconds, 1),
            "age_seconds": round(session.age_seconds, 1),
            "invalidated": session.invalidated,
            "restore_confirmed": session.restore_confirmed,
            "locally_served_turns": session.locally_served_turns,
        }
