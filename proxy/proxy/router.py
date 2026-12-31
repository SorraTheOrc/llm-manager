"""
Router Module

Core proxy routing function (proxy_to_local) for routing requests to the
local llama-server with session-based incremental ingestion.

Helper functions and remote-proxying have been moved to router_helpers.py
and proxy_remote.py respectively to keep individual modules focused.

Functions in this module:
    - proxy_to_local: Route to local llama-server with session handling
"""

import asyncio
import base64
import json
import logging
import time
from pathlib import Path

import httpx
from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

# Per-turn correlation id stamped on every structured line this module emits
# (LP-0MVMBM467005BT4A).
from proxy.turn_id import bind_turn_id, turn_field

logger = logging.getLogger("llama-proxy.router")


# Lazy server import — avoids circular imports when server.py imports us
def _abort_priced_basis(measured, decision) -> str:
    """The priced basis of an aborted dispatch, for the abort line.

    LP-0MXNW7LT6006YC2Q: the abort join used to read the session's last ladder
    source, which names what the *router* saw — not what the **guard** priced.
    After `recorded_prefix` was removed from the guard's evidence set the two
    disagree, and the join still blamed a rung the guard could no longer use.

    ``priced_basis=<measured|cold>`` and ``priced_cached_ratio=`` come from the
    abort decision itself: a dispatch priced from a measured prefix has
    ``priced_new_tokens`` below the whole prompt.
    """
    try:
        total = int(getattr(measured, "total", 0) or 0)
        priced = int(getattr(decision, "priced_new_tokens", 0) or 0)
    except (TypeError, ValueError):
        return "priced_basis=unknown"
    if total <= 0:
        return "priced_basis=unknown"
    ratio = max(0.0, min(1.0, 1.0 - (priced / float(total))))
    basis = "measured" if priced < total else "cold"
    return f"priced_basis={basis} priced_cached_ratio={ratio:.4f}"


def _srv():
    import proxy.server as _m
    return _m


def _note_dispatch_outcome(
    request,
    session_id,
    kind,
    *,
    endpoint=None,
    prompt_fp=None,
):
    """Emit one ``local_dispatch_outcome`` line (LP-0MWM0CPQN009SHJR).

    ``kind`` is ``"accepted"`` / ``"refused"`` / ``"remote"``; it is
    resolved to the canonical outcome vocabulary in
    :mod:`proxy.retry_outcome`. The line records that this client's dispatch
    was admitted locally, refused locally, or served remotely, so an earlier
    abort of the same session/prompt can be joined to what followed.
    Measurement-only — wrapped so it can never raise into a dispatch path and
    never changes an admission decision, abort policy or threshold (AC4).

    *request* is forwarded as evidence (LP-0MX3VMQHB000DQJ4): the helper
    resolves ``client_ip`` / ``client_ip_source`` through the existing
    ``_client_identity_extra`` seam, so per-host local slot-seconds are
    derivable from the proxy log alone (see :mod:`proxy.retry_outcome`).
    """
    try:
        from proxy import retry_outcome as _retry_outcome

        outcome = {
            "accepted": _retry_outcome.OUTCOME_LOCAL_ACCEPTED,
            "refused": _retry_outcome.OUTCOME_LOCAL_REFUSED,
            "remote": _retry_outcome.OUTCOME_REMOTE,
        }.get(kind, kind)
        if prompt_fp is None:
            prompt_fp = _retry_outcome.request_prompt_fingerprint(request)
        _retry_outcome.record_dispatch_outcome(
            _srv(),
            session_id,
            prompt_fp,
            outcome,
            endpoint=endpoint,
            request=request,
        )
    except Exception:
        pass


def _log_local_stream_client_disconnect(srv, session_id, model_name):
    """Log a terminal ``Stream finished: reason=client_disconnect`` line.

    Emitted when a local stream is aborted because the client disconnected
    mid-stream (in-loop ``is_disconnected()`` check, GeneratorExit from the
    ASGI framework closing the generator, or the disconnect reaper cancelling
    the in-flight request task). The line is parseable by the
    proxy-usage-analysis log_parser as a ``stream_finished`` event with
    reason ``client_disconnect`` (distinct from the ``reason=error``
    synthetic events), so the stream pairs and its compute time becomes known
    instead of being reported as "aborted or still running"
    (LP-0MSVRRTAB0078TMK). Logging is best-effort and must never change
    stream behaviour (AC4).
    """
    try:
        srv.logger.info(
            "Stream finished: reason=client_disconnect session=%s provider=local model=%s%s",
            session_id or "unknown",
            model_name,
            turn_field(),
        )
    except Exception:
        pass


def _log_local_stream_internal_discard(srv, session_id, model_name):
    """Log a terminal ``Stream finished: reason=internally_discarded`` line.

    Emitted when a local stream generator is closed because the proxy itself
    abandoned the response (an unconsumed ``StreamingResponse`` dropped after
    a routing decision), never because a downstream client left
    (LP-0MXWBZU5A009KYLD AC3). The line is parseable like the
    ``client_disconnect`` variant but attributes the close to a proxy-internal
    event, so usage analysis never reads an internal discard as a downstream
    disconnect. Logging is best-effort and must never change stream
    behaviour.
    """
    try:
        srv.logger.info(
            "Stream finished: reason=internally_discarded session=%s provider=local model=%s%s",
            session_id or "unknown",
            model_name,
            turn_field(),
        )
    except Exception:
        pass


def _attribute_local_stream_close(srv, session_id, model_name, request) -> bool:
    """Attribute a local stream generator close (``GeneratorExit``).

    LP-0MXWBZU5A009KYLD AC3: a close whose request scope carries the
    internal-discard verdict (set by the proxy before abandoning the stream)
    is logged as ``internally_discarded``; every other close keeps the
    ``client_disconnect`` attribution (in-loop disconnect detection, the
    disconnect reaper's confirmed verdict, or an unconfirmed close).

    Returns ``True`` when the close was attributed to a downstream disconnect,
    ``False`` for a proxy-internal discard.
    """
    if stream_internal_discard_observed(request):
        _log_local_stream_internal_discard(srv, session_id, model_name)
        return False
    _log_local_stream_client_disconnect(srv, session_id, model_name)
    return True


#: Connection-level failures raised while peeking the first chunk: the upstream
#: socket died before any byte reached the client, so the request can safely be
#: re-issued on another provider (LP-0MX5CN15F003KJUR AC2).
_PEEK_CONNECTION_ERRORS = (
    httpx.ReadError,
    httpx.ConnectError,
    httpx.RemoteProtocolError,
)


def _peek_failure_is_detour(error: BaseException | None, buffered_chunks) -> bool:
    """Whether a captured peek error must detour (503) instead of streaming.

    LP-0MXP2NSSP004ELU0. The first-iteration failure observed on 2026-12-15
    (18:51:54) was a `ReadError` the peek had **captured** in ``_prefetch.error``
    and then *replayed* into the stream loop one chunk later — so the client got
    `finish_reason=error tokens=missing` although nothing had been yielded.

    A connection-level error with **no buffered chunk** is a detour: nothing has
    reached the client, so raising now lets the outer handler release the dispatch
    and return the retryable 503 the provider chain detours on. A non-empty buffer
    means bytes were already read and replayed, so the stream path keeps them.
    """
    if error is None:
        return False
    if not isinstance(error, _PEEK_CONNECTION_ERRORS):
        return False
    try:
        return len(buffered_chunks or ()) == 0
    except Exception:  # pragma: no cover - defensive
        return False


def _is_pre_content_stream_detour(
    error: BaseException | None, yielded_any: bool
) -> bool:
    """Whether a stream-loop failure must detour (503) instead of erroring.

    LP-0MXP2NSSP004ELU0. The failures measured on 2026-12-15 (18:51:54 and
    19:37:59) died in the stream loop on the first iteration with a
    `ReadError` **before any chunk reached the client** (`tokens=missing`), on a
    path the peek-only detour could not reach (the peek had buffered a
    ``prompt_progress`` chunk, or the error arrived on the live read after the
    peek exited).

    A connection-level error with nothing yielded yet is a detour: the stream
    is not committed, so raising hands it to ``proxy_to_local`` which returns
    the retryable 503 the provider chain detours on. Once any chunk was yielded
    the stream is committed and the behaviour is unchanged (no duplicated
    output; accurate error naming the proxy-side abort).
    """
    if error is None or yielded_any:
        return False
    return isinstance(error, _PEEK_CONNECTION_ERRORS)


class PreContentStreamDetourError(Exception):
    """Unwinds the local stream generator on a pre-content connection error.

    LP-0MXP2NSSP004ELU0. Raised out of the generator (instead of synthesising
    ``finish_reason=error``) when its first iteration fails with a
    connection-level error and nothing has been yielded to the client. The
    generator is only primed by ``proxy_to_local`` before the response is
    committed, so this unwinds to the detour there.
    """

    def __init__(self, cause: BaseException) -> None:
        self.cause = cause
        super().__init__(
            f"pre-content local stream error ({type(cause).__name__})"
        )


async def _replay_primed_stream(first_chunk, inner):
    """Replay the primed first chunk, then continue *inner* verbatim.

    LP-0MXP2NSSP004ELU0: ``proxy_to_local`` primes the local stream generator
    by one chunk before committing the ``StreamingResponse`` so a connection
    error on the first iteration can still detour instead of synthesising
    ``finish_reason=error``. The primed chunk is forwarded byte-for-byte.
    """
    try:
        if first_chunk is not None:
            yield first_chunk
        async for chunk in inner:
            yield chunk
    finally:
        try:
            await inner.aclose()
        except Exception:
            pass


def _local_stream_error_message(
    error_type: str,
    watchdog_abort_reason: str | None,
    abort_reason: str | None,
) -> tuple[str, str]:
    """Return the (message, suggested_action) for a synthetic stream error.

    LP-0MXBBYHQJ004P07H: a watchdog prefill abort
    (``prefill_eta_exceeded`` / ``prefill_stalled`` / ``prefill_max_exceeded``)
    is a proxy policy decision, not a llama-server fault — the message names
    the abort. Otherwise the existing proxy-side-release / llama-server-health
    wording is kept byte-identical.
    """
    if watchdog_abort_reason:
        abort_label = (
            "prefill-ETA abort"
            if watchdog_abort_reason == "prefill_eta_exceeded"
            else "prefill abort"
        )
        return (
            f"Local stream ended after a {abort_label} "
            f"(reason={watchdog_abort_reason}, {error_type}); "
            "the turn can be retried",
            "The proxy aborted this local prefill "
            f"(reason={watchdog_abort_reason}); retry the turn",
        )
    if abort_reason:
        return (
            f"Local stream ended after a proxy-side {abort_reason} release "
            f"({error_type}); the turn can be retried",
            "The proxy released this local dispatch "
            f"(reason={abort_reason}); retry the turn",
        )
    return (
        f"Local stream error ({error_type}); llama-server may be unhealthy",
        "Check llama-server logs; the request may be retried",
    )


class MeasuredCacheAbortDetourError(Exception):
    """Raised when a dispatch is released early on a measured cache deficit.

    Not a real error: the router uses it to unwind from the peek ahead to the
    prefetch handler that releases the lease and returns the retryable 503 the
    provider chain turns into a remote detour (LP-0MVR7IN0O000DPXN AC1/AC3).
    """

    def __init__(self, decision, measured) -> None:
        self.decision = decision
        self.measured = measured
        super().__init__("measured_cache_deficit")


def _format_abort_seconds(value) -> str:
    """Format a benefit-gate seconds value for the abort log line.

    Unusable values (``None`` / non-numeric) render as ``unknown``: the
    ``measured_cache_abort`` line is diagnostics and must never break dispatch
    by raising inside the format call.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "unknown"
    return f"{value:.1f}"


def _log_measured_prefill(srv, session_id, model_name, measured) -> None:
    """Emit the one-per-dispatch ``prefill_progress_measured`` line (F2 AC6).

    Shared by the streaming capture loop and the early-abort path so an
    aborted dispatch still reports the measured-vs-priced numbers (F4 AC6).
    Never raises.
    """
    try:
        srv.logger.info(
            "%s session=%s model=%s %s",
            _measured_prefill.PREFILL_PROGRESS_EVENT,
            session_id or "unknown",
            model_name or "unknown",
            measured.log_fields(),
        )
    except Exception:
        pass


async def _record_prefill_progress(
    srv, endpoint, session_id, processed: int | None
) -> None:
    """Feed the measured prefill progress into the dispatch record.

    LP-0MWNRBUUX0015S4A: ``record["last_progress"]`` is what the runaway-ETA cut
    consults to project completion from the *measured* rate
    (``_projected_prefill_completion_s``). Nothing populated it on this build —
    measured 2026-12-15, **107 of 111** abandoned-slot records were
    ``progress_observed=no`` — so the conservative ``elapsed > 2 x ETA`` bound
    still cut dispatches that were progressing. The proxy already observes the
    count in each ``prompt_progress`` event (``processed``); record the maximum
    seen so a reordered or duplicate event cannot move it backwards. Never raises.
    """
    try:
        if processed is None or session_id is None:
            return
        value = int(processed)
        if value <= 0:
            return
        _lock = getattr(srv, "local_dispatch_records_lock", None)
        if _lock is None:
            return
        record_key = _dispatch_lease_key(endpoint, session_id)
        async with _lock:
            _record = getattr(srv, "local_dispatch_records", {}).get(record_key)
            if isinstance(_record, dict):
                try:
                    current = int(_record.get("last_progress") or 0)
                except (TypeError, ValueError):
                    current = 0
                if value > current:
                    _record["last_progress"] = value
    except Exception:
        pass


async def _stamp_measured_prefill_record(srv, endpoint, session_id, measured) -> None:
    """Expose the measurement on the dispatch record (F2 AC3). Never raises."""
    try:
        _lock = getattr(srv, "local_dispatch_records_lock", None)
        if _lock is None:
            return
        record_key = _dispatch_lease_key(endpoint, session_id)
        async with _lock:
            _record = getattr(srv, "local_dispatch_records", {}).get(record_key)
            if isinstance(_record, dict):
                _record[_measured_prefill.DISPATCH_RECORD_KEY] = measured.as_dict()
    except Exception:
        pass


# Imports from sibling extracted modules
import proxy.metrics as metrics  # noqa: E402
from proxy import cold_start  # noqa: E402
from proxy import measured_prefill as _measured_prefill  # noqa: E402
from proxy import slot_pin as _slot_pin  # noqa: E402
from proxy.disconnect_reaper import (  # noqa: E402,F401
    client_disconnect_observed,
    stream_internal_discard_observed,
)
from proxy.lifecycle import (  # noqa: E402
    _compute_adaptive_timeout,
    _is_self_healing_active,
    _resolve_slot_model_name,
    _self_healing_response,
    is_sanctioned_local_model,
)
from proxy.local_route_starvation import (  # noqa: E402
    LOCAL_ROUTE_REASON_PREFILL_THRASH,
)
from proxy.measured_cache_abort import (  # noqa: E402
    DETAIL_WITHIN_ETA_BUDGET,
    MEASURED_CACHE_DEFICIT_REASON,
    AbortSettings,
)
from proxy.observability import (  # noqa: E402
    _increment_tokens,
    _record_backend_signal,
)
from proxy.prompt_progress import PromptProgressCapture  # noqa: E402
from proxy.session import (  # noqa: E402
    SessionSingleFlightDuplicateError,
    SessionSingleFlightRejectedError,
    _build_slot_context,
    _detect_restore_signal_from_llama_log,
    _detect_restore_signal_from_log_slice,
    _has_explicit_restore_signal,
    _invalidate_session_and_slot,
    _record_guardrail_cutoff,
    _record_restore_success,
    _restore_slot_snapshot,
    _save_slot_snapshot,
    _should_invalidate_on_guardrail,
    evaluate_stream_guardrail,
    extract_streamed_assistant_message_from_sse,
    merge_session_history_for_update,
    session_single_flight_coordinator,
    slot_lock_coordinator,
)

# legacy alias for convenience
record_http_error = metrics.record_http_error

from proxy.utils import (  # noqa: E402
    SSEEventReframer,
    _extract_assistant_content,
    _extract_assistant_content_from_sse,
    _extract_delta_text_from_sse_chunk,
    count_text_tokens,
)

# Imports from sibling router helpers
from .router_helpers import (  # noqa: E402  # noqa: E402, F401
    LOCAL_GATE_REASON_WATCHDOG_TERMINAL,
    LOCAL_OCCUPANCY_DIVERGENCE_UNEXPLAINED,
    ClientDisconnectedDuringPrefillError,
    _apply_queue_wait_to_timeout,
    _await_first_byte_with_prefill_monitor,
    _build_backend_error_response,
    _build_backend_unavailable_response,
    _call_with_backend_retries,
    _call_with_empty_retry,
    _check_slot_availability,
    _clear_prefill_thrash_cooldown,
    _client_identity_extra,
    _compute_request_timeout,
    _decrement_active_queries,
    _decrement_per_model_query,
    _dispatch_credit_tokens,
    _dispatch_lease_key,
    _estimate_tokens_sent,
    _extend_lease_during_prefill,
    _format_occupancy_evidence,
    _get_chunk_refresh_buffer_seconds,
    _get_first_byte_timeout_seconds,
    _get_lease_timeout_seconds,
    _get_prefill_deadline_seconds,
    _get_prefill_thrash_cooldown_seconds,
    _get_request_preview,
    _handle_session,
    _increment_active_queries,
    _increment_local_active_queries,
    _increment_per_model_query,
    _local_dispatch_gate,
    _local_dispatch_occupancy_evidence,
    _mark_local_dispatch_stream_finished,
    _mark_local_dispatch_terminal,
    _normalize_outgoing_headers,
    _note_local_dispatch_release,
    _occupancy_divergence_reason,
    _prefetch_measured_cache_abort,
    _prefill_thrash_fingerprint,
    _record_abandoned_prefill_cold_sample,
    _record_prefill_thrash_cooldown,
    _release_client_disconnect_dispatch,
    _release_completed_dispatch,
    _release_local_dispatch_lease,
    _release_measured_cache_abort_dispatch,
    _release_prefill_deadline_dispatch,
    _request_dedup_hash,
    _schedule_recv_token_increment,
    _schedule_token_increment,
    _schedule_traffic_recording,
    _spawn_detached_release,
    _try_acquire_local_dispatch,
    _watchdog_prefill_abort_reason,
    _watchdog_terminal_mark_for,
    flush_pending_stream_finish,
    is_usage_only_chunk,
    log_non_stream_usage,
    log_request,
    log_response,
    log_response_chunk,
    normalize_upstream_request_headers,
)


def _get_local_max_concurrent_queries(server_config: dict) -> int:
    """
    Read the local-model concurrency limit from config.

    Returns the configured parallel session count, which determines how
    many concurrent sessions can hold local dispatch leases simultaneously.

    Reads ``session_slot_pool_size`` (same value that controls
    ``--parallel`` in llama-server). The legacy
    ``local_max_concurrent_queries`` fallback was removed (LP-0MTCZ35X7009IZKE)
    and a missing value is caught at launch by
    ``validate_local_routing_config``.  Defaults to 1.

    This limit is separate from the global ``max_concurrent_queries``
    which applies to remote providers.
    """
    try:
        return max(1, int(server_config.get("session_slot_pool_size", 1) or 1))
    except (ValueError, TypeError):
        return 1


def _get_contention_queue_config(server_config: dict) -> dict:
    """
    Resolve the per-mode contention-queue policy and caps with sane clamps.

    Returns a dict with keys:
      - ``policy``: "queue" or "fallback" (absent keys default to fallback,
        fast-mode behavior)
      - ``max_wait_seconds``: clamped to [1, session_guardrail_max_runtime_seconds]
      - ``max_depth``: clamped to [1, 16]

    Invalid values are logged and clamped, never crash (LP-0MSORQVK50012Q4D
    F2 AC3/AC4). Entry is gated per request by the effective priority (AC3,
    LP-0MVDT94F0003VHUA): ``low`` always queues, ``high`` never queues,
    ``medium`` engages when the merged base config's policy is ``queue``.

    This is the ONE place the budget is resolved (LP-0MVIKPRMD000Y97R AC2):
    ``prefill_eta.wait_budget_seconds`` reads ``max_wait_seconds`` from here,
    and both the prefill-ETA admission guard and ``POST /llama/local/reserve``
    compare against that same number — no second constant, no per-call
    default, no per-reason budget.
    """
    policy = str(
        server_config.get("contention_queue_policy", "fallback") or "fallback"
    ).strip().lower()
    if policy not in ("queue", "fallback"):
        logger.warning(
            "Invalid contention_queue_policy=%r — coercing to 'fallback' "
            "(valid: queue, fallback)",
            server_config.get("contention_queue_policy"),
        )
        policy = "fallback"
    # Wait cap: [1, session_guardrail_max_runtime_seconds]
    try:
        max_runtime = int(
            server_config.get("session_guardrail_max_runtime_seconds", 1800) or 1800
        )
    except (TypeError, ValueError):
        logger.warning(
            "Invalid session_guardrail_max_runtime_seconds=%r — using default 1800",
            server_config.get("session_guardrail_max_runtime_seconds"),
        )
        max_runtime = 1800
    # Below is the INERT no-config fallback: an absent
    # ``contention_queue_policy`` resolves to ``fallback`` (nothing queues),
    # so these defaults never govern a running proxy. The shipped values live
    # in ``proxy/config.yaml`` (30 s / depth 2 since LP-0MVT1146V007WXA4).
    raw_wait = server_config.get("contention_queue_max_wait_seconds", 60)
    try:
        wait = float(raw_wait) if raw_wait is not None else 60.0
    except (TypeError, ValueError):
        logger.warning(
            "Invalid contention_queue_max_wait_seconds=%r — using default 60",
            raw_wait,
        )
        wait = 60.0
    max_wait_seconds = max(1.0, min(wait, float(max(1, max_runtime))))
    if max_wait_seconds != wait:
        logger.warning(
            "contention_queue_max_wait_seconds=%r clamped to %s "
            "(bounds [1, session_guardrail_max_runtime_seconds=%s])",
            raw_wait, max_wait_seconds, max_runtime,
        )
    # Depth cap: [1, 16]
    raw_depth = server_config.get("contention_queue_max_depth", 4)
    try:
        depth = int(raw_depth) if raw_depth is not None else 4
    except (TypeError, ValueError):
        logger.warning(
            "Invalid contention_queue_max_depth=%r — using default 4",
            raw_depth,
        )
        depth = 4
    max_depth = max(1, min(depth, 16))
    if max_depth != depth:
        logger.warning(
            "contention_queue_max_depth=%r clamped to %s (bounds [1, 16])",
            raw_depth, max_depth,
        )
    # Lease-owner retention grace (LP-0MVI2VRT2000V1AP): [0, max_runtime].
    # 0 disables retention priority (the rollback path). The ceiling is the
    # session guardrail ceiling (the same one the wait cap uses), NOT the wait
    # cap itself: the grace must be able to exceed one queue budget so a
    # returning session always re-queues as retained, and clamping to the wait
    # cap made the shipped 300 s default unrepresentable — it logged a WARNING
    # on every request (LP-0MVI63OM1009K51W).
    raw_grace = server_config.get("contention_queue_lease_grace_seconds", 300)
    try:
        grace = float(raw_grace) if raw_grace is not None else 300.0
    except (TypeError, ValueError):
        logger.warning(
            "Invalid contention_queue_lease_grace_seconds=%r — using default 300",
            raw_grace,
        )
        grace = 300.0
    lease_grace_seconds = max(0.0, min(grace, float(max(1, max_runtime))))
    if lease_grace_seconds != grace:
        logger.warning(
            "contention_queue_lease_grace_seconds=%r clamped to %s "
            "(bounds [0, session_guardrail_max_runtime_seconds=%s])",
            raw_grace, lease_grace_seconds, max_runtime,
        )
    # ETA-aware admission ordering (LP-0MVIQ0G2M0006QF6 AC1): within a
    # retention class, admit the shortest projected prefill first so a long
    # prefill cannot be head-of-line blocking for a queue of short turns.
    # ``contention_queue_eta_ordering`` (default on) is the rollback switch;
    # ``contention_queue_eta_promotion_seconds`` bounds starvation by
    # promoting a waiter older than this to the front of its class.
    raw_eta_ordering = server_config.get("contention_queue_eta_ordering", True)
    if isinstance(raw_eta_ordering, str):
        eta_ordering = raw_eta_ordering.strip().lower() not in (
            "false", "0", "no", "off", "",
        )
    else:
        eta_ordering = bool(raw_eta_ordering)
    raw_promotion = server_config.get(
        "contention_queue_eta_promotion_seconds", 30
    )
    try:
        promotion = float(raw_promotion) if raw_promotion is not None else 30.0
    except (TypeError, ValueError):
        logger.warning(
            "Invalid contention_queue_eta_promotion_seconds=%r — using default 30",
            raw_promotion,
        )
        promotion = 30.0
    eta_promotion_seconds = max(0.0, min(promotion, float(max(1, max_runtime))))
    return {
        "policy": policy,
        "max_wait_seconds": max_wait_seconds,
        "max_depth": max_depth,
        "lease_grace_seconds": lease_grace_seconds,
        "eta_ordering": eta_ordering,
        "eta_promotion_seconds": eta_promotion_seconds,
    }


def _get_local_active_count(srv) -> int:
    """
    Get the current number of active local requests.

    Returns the count stored on the server for local-provider requests.
    """
    try:
        return int(getattr(srv, 'local_active_queries', 0) or 0)
    except (ValueError, TypeError):
        return 0


# ===================================================================
# Extracted helpers for proxy_to_local
# ===================================================================


def _build_session_headers(
    session_id: str | None,
    session_created: bool,
    is_delta_request: bool,
    session_fallback_reason: str | None,
) -> dict:
    """Build the X-Session-* response headers common to both paths."""
    headers = {}
    if session_id:
        headers["X-Session-Id"] = session_id
        headers["X-Session-Created"] = "true" if session_created else "false"
        headers["X-Session-Delta"] = "true" if is_delta_request else "false"
        if session_fallback_reason:
            headers["X-Session-Fallback-Reason"] = session_fallback_reason
    return headers


def _build_compaction_headers(session_result: dict) -> dict:
    """Build the compaction metadata response headers (LP-0MTYGZ1DI0004QP8).

    Returns an empty dict unless live compaction was applied *and* the
    summary text is available. ``X-Compaction-Marker`` is the base64 encoding
    of the exact summary message the proxy injected into the compacted history
    (``_SUMMARY_MARKER`` / ``_SUMMARY_MARKER_END`` delimiters included), so
    clients never replicate the marker format and can never drift from it.

    Fail-safe (AC4): any error yields no headers and never affects dispatch —
    the emission is additive, after compaction has already been applied.
    """
    try:
        if not session_result.get("compaction_applied"):
            return {}
        summary_text = session_result.get("compaction_summary_text")
        if not isinstance(summary_text, str) or not summary_text:
            return {}
        from proxy.compaction import _SUMMARY_MARKER, _SUMMARY_MARKER_END

        marker_message = f"{_SUMMARY_MARKER}{summary_text}{_SUMMARY_MARKER_END}"
        marker_b64 = base64.b64encode(marker_message.encode("utf-8")).decode("ascii")
        return {
            "X-Compaction-Occurred": "true",
            "X-Compaction-Marker": marker_b64,
            "X-Compaction-Turns-Summarized": str(
                int(session_result.get("compaction_turns_summarized", 0) or 0)
            ),
            "X-Compaction-Recent-Turns-Kept": str(
                int(session_result.get("compaction_recent_turns_kept", 0) or 0)
            ),
        }
    except Exception:
        logger.debug("Failed to build compaction headers; omitting", exc_info=True)
        return {}


def _get_guardrail_config(server_config: dict) -> dict:
    """Extract guardrail parameters from server config.

    Defaults (when config keys are absent or falsy):
        max_runtime_seconds: 1800 (30 minutes) — acts as safety cap for adaptive budget
        max_completion_tokens: 2048
        repetition_min_pattern_chars: 64
        repetition_min_repeats: 10
        invalidate_on_guardrail: False
    """
    return {
        "max_runtime_seconds": float(
            server_config.get("session_guardrail_max_runtime_seconds", 1800) or 1800
        ),
        "max_completion_tokens": int(
            server_config.get("session_guardrail_max_completion_tokens", 16384) or 16384
        ),
        "repetition_min_pattern_chars": int(
            server_config.get("session_guardrail_repetition_min_pattern_chars", 64) or 64
        ),
        "repetition_min_repeats": int(
            server_config.get("session_guardrail_repetition_min_repeats", 10) or 10
        ),
        "invalidate_on_guardrail": bool(
            server_config.get("session_guardrail_invalidate_on_cutoff", True)
        ),
        "invalidate_on_repetition": server_config.get(
            "session_guardrail_invalidate_on_repetition", False
        ),
        "max_token_rate": int(
            server_config.get("session_guardrail_max_token_rate", 0) or 0
        ),
        "token_rate_window_seconds": int(
            server_config.get("session_guardrail_token_rate_window_seconds", 5) or 5
        ),
    }


async def _update_session_and_slot(
    srv,
    session_id: str | None,
    body_json: dict,
    is_delta_request: bool,
    delta_messages: list,
    original_message_count: int,
    response,
    llama_port: int,
    slot_id: str | None,
    slot_filename: str | None,
    slot_timeout: float,
    slot_model_payload: str | None,
    slot_enabled: bool,
    upstream_status: int,
    slot_save_allowed: bool = True,
    collected_content: list | None = None,
    llama_log_path=None,
    llama_log_offset: int = 0,
    endpoint: str | None = None,
    persist_history: bool = True,
    history_skip_reason: str = "aborted_turn",
) -> None:
    """Update session history and save slot snapshot after a response.

    Shared by both streaming and buffered paths. When *endpoint* is
    provided, the slot snapshot is saved to that specific llama-server
    instance (LP-0MRPILSMW004T4H8).

    *persist_history* is False for an aborted/incomplete local stream
    (LP-0MXKM6FHG003LJK1): persisting a partial assistant message made the
    client's identical retry fail ``compute_delta`` (incoming shorter than the
    stored history) and evict the session as ``session_evicted`` ~2 s later.
    The last completed turn stays the stored history so the retry
    prefix-matches it and is admitted locally. Default True keeps every
    completed-turn caller unchanged.
    """
    if not session_id:
        return

    # Restore signal detection and confirmation
    try:
        resp_content = (
            response.content.decode("utf-8", errors="replace")
            if hasattr(response, "content") and isinstance(getattr(response, 'content', None), (bytes, str))
            else None
        )
        restore_signal_detected = _has_explicit_restore_signal(
            dict(response.headers) if hasattr(response, "headers") else {},
            json.loads(resp_content) if resp_content else None,
        )
    except Exception:
        restore_signal_detected = False
    if not restore_signal_detected:
        restore_signal_detected = _detect_restore_signal_from_llama_log(session_id)
    if not restore_signal_detected and llama_log_path is not None:
        restore_signal_detected = _detect_restore_signal_from_log_slice(
            llama_log_path, llama_log_offset
        )
    if restore_signal_detected:
        _record_restore_success()
    try:
        await srv.session_manager.set_restore_confirmed(session_id, restore_signal_detected)
    except Exception:
        srv.logger.debug(
            "Failed to set restore-confirmed state", exc_info=True
        )

    # Update session history
    if not persist_history:
        try:
            from proxy.turn_id import turn_field

            # LP-0MXWBZU5A009KYLD AC3: the skip reason names what aborted the
            # turn — a downstream ``aborted_turn`` (default) or a proxy-internal
            # ``internal_discard`` — so an internal discard is never logged as
            # a downstream abort.
            srv.logger.info(
                "session_history_skipped session=%s reason=%s%s",
                session_id,
                history_skip_reason,
                turn_field(),
            )
        except Exception:
            pass
    elif (
        session_id
        and isinstance(body_json, dict)
        and "messages" in body_json
        and original_message_count > 0
    ):
        try:
            if collected_content is not None and collected_content:
                full_response = "".join(collected_content)
                assistant_content = _extract_assistant_content_from_sse(full_response)
                assistant_message = extract_streamed_assistant_message_from_sse(
                    full_response
                )
                existing_messages = []
                if is_delta_request and delta_messages:
                    session_obj = await srv.session_manager.get(session_id)
                    if session_obj:
                        existing_messages = list(session_obj.messages)
                full_messages = merge_session_history_for_update(
                    existing_messages=existing_messages,
                    request_messages=list(body_json.get("messages", [])),
                    delta_messages=delta_messages,
                    is_delta_request=is_delta_request,
                    assistant_content=assistant_content,
                    assistant_message=assistant_message,
                )
                await srv.session_manager.update_messages(session_id, full_messages)
            elif hasattr(response, "content") and isinstance(getattr(response, 'content', None), (bytes, str)):
                # Buffered path: parse JSON response
                resp_content = response.content.decode("utf-8", errors="replace")
                resp_json = json.loads(resp_content) if resp_content else {}
                assistant_content = _extract_assistant_content(resp_json)
                assistant_message = None
                if isinstance(resp_json, dict):
                    choices = resp_json.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        maybe_message = choices[0].get("message")
                        if isinstance(maybe_message, dict):
                            assistant_message = maybe_message
                existing_messages = []
                if is_delta_request and delta_messages:
                    session_obj = await srv.session_manager.get(session_id)
                    if session_obj:
                        existing_messages = list(session_obj.messages)
                full_messages = merge_session_history_for_update(
                    existing_messages=existing_messages,
                    request_messages=list(body_json.get("messages", [])),
                    delta_messages=delta_messages,
                    is_delta_request=is_delta_request,
                    assistant_content=assistant_content,
                    assistant_message=assistant_message,
                )
                await srv.session_manager.update_messages(session_id, full_messages)
            else:
                if not is_delta_request and original_message_count > 0:
                    await srv.session_manager.update_messages(
                        session_id, body_json.get("messages", [])
                    )
                elif is_delta_request and delta_messages:
                    await srv.session_manager.append_messages(session_id, delta_messages)
        except Exception:
            srv.logger.debug(
                f"Failed to update session {session_id[:8]}... history",
                exc_info=True,
            )

    # Record local-served provenance in the session store
    # (LP-0MVTDU6Y1004ZCGX AC2). The local→remote boundary-compaction decision
    # reads this recorded counter, never a live slot assignment, so a
    # released/save-restored slot does not disqualify the session. Only a
    # successful (non-4xx/5xx) local completion counts as a served turn — the
    # same success bound the slot save uses below. Fail-open: a bookkeeping
    # failure must never affect the response.
    if isinstance(upstream_status, int) and 0 <= upstream_status < 400:
        try:
            await srv.session_manager.mark_locally_served(session_id)
        except Exception:
            srv.logger.debug(
                "Failed to record local-served provenance",
                exc_info=True,
            )

    # Update per-session cached-tokens ratio from REAL usage data
    # (LP-0MS9GAN2P009KK6G). The final usage chunk in the local response
    # reports prompt_tokens + prompt_tokens_details.cached_tokens; use the
    # true cache-hit fraction when available. The save-success 1.0 below
    # remains the fallback when no usage data is present.
    _real_usage_applied = False
    _measured_prompt_tokens = 0
    if session_id and srv.current_model:
        try:
            from proxy.provider import (
                _extract_cached_tokens_from_usage,
                _extract_usage_from_sse_text,
                update_cached_ratio,
            )
            _full_text = None
            if collected_content is not None and collected_content:
                _full_text = "".join(collected_content)
            elif hasattr(response, "content") and isinstance(
                getattr(response, "content", None), (bytes, str)
            ):
                _full_text = response.content.decode(
                    "utf-8", errors="replace"
                )
            _usage = None
            if _full_text:
                # Streaming SSE path: the final chunk carries a usage event.
                _usage = _extract_usage_from_sse_text(_full_text)
                if _usage is None:
                    # Buffered path: JSON body with a top-level usage field.
                    try:
                        _body = json.loads(_full_text)
                        if isinstance(_body, dict) and isinstance(
                            _body.get("usage"), dict
                        ):
                            _usage = _body["usage"]
                    except Exception:
                        _usage = None
            if isinstance(_usage, dict):
                _cached = _extract_cached_tokens_from_usage(_usage)
                _prompt = int(_usage.get("prompt_tokens", 0) or 0)
                if _prompt > 0:
                    update_cached_ratio(
                        srv.current_model,
                        session_id,
                        cached_tokens=_cached,
                        prompt_tokens=_prompt,
                    )
                    # Confirm or invalidate a pending restored snapshot from
                    # the measured cached ratio (LP-0MXNUGC3H006THEC): a
                    # restored-but-invalidated (hybrid-attention) snapshot is
                    # dropped and the session cooled down so the next turn
                    # falls back to cold prefill instead of thrashing.
                    try:
                        from proxy.router_helpers import _server_config_of
                        from proxy.virtual_slot_scheduler import note_measured_turn

                        note_measured_turn(
                            session_id,
                            cached_tokens=_cached,
                            prompt_tokens=_prompt,
                            server_config=_server_config_of(srv),
                        )
                    except Exception:
                        pass
                    # Record the prompt size + message fingerprints so the
                    # *next* turn can earn expected-reuse credit even when
                    # this turn measured 0 cached tokens (LP-0MVI2XOTY008Q4UV).
                    try:
                        from proxy.provider import record_prompt_prefix

                        record_prompt_prefix(
                            srv.current_model,
                            session_id,
                            _prompt,
                            list(body_json.get("messages", []))
                            if isinstance(body_json, dict)
                            else None,
                        )
                    except Exception:
                        pass
                    _real_usage_applied = True
                    _measured_prompt_tokens = _prompt
                    # LP-0MVWPK2VH008YWBD AC1: count the served stream's reuse
                    # outcome (reused vs cold) from the measured cached tokens.
                    # This is the cause-side signal E7 used to infer only from
                    # a rising prefill-seconds ratio. Best-effort: an
                    # unmeasured stream (prompt <= 0) counts nothing.
                    try:
                        from proxy.metrics import record_prefix_cache_reuse

                        record_prefix_cache_reuse(_cached, _prompt)
                    except Exception:
                        pass
        except Exception:
            srv.logger.debug(
                "update_cached_ratio from usage failed", exc_info=True
            )

    # Save slot snapshot if enabled
    if slot_save_allowed and slot_enabled and upstream_status < 400:
        try:
            saved = await _save_slot_snapshot(
                llama_port,
                slot_id,
                slot_filename,
                slot_timeout,
                model=slot_model_payload,
                endpoint=endpoint,
                session_id=session_id,
            )
            if not saved and slot_filename and _save_failed_with_timeout(slot_id):
                # A client-side ReadTimeout on the save call does not mean the
                # write failed: llama-server usually finishes it and the proxy
                # never sees the 200 (LP-0MX69A1OG008IOLF). The `.bin` then sat
                # on disk unseedable until the session saved again — which is
                # the residual the sidecar reconciliation kept finding.
                #
                # Reconcile against the disk instead of trusting the timeout:
                # if the snapshot exists and its size is stable, the write
                # completed, so treat it as saved and pair the sidecar from a
                # trustworthy count as usual. The stability check is bounded and
                # prevents pairing a file still being written.
                reconciled = _reconcile_timed_out_save(slot_filename)
                if reconciled:
                    srv.logger.info(
                        "slot_save reconciled session=%s slot=%s "
                        "reason=read_timeout_but_snapshot_present size=%s",
                        session_id[:8] if session_id else "unknown",
                        slot_id,
                        reconciled,
                    )
                    saved = True
                else:
                    srv.logger.info(
                        "slot_save abandoned session=%s slot=%s "
                        "reason=read_timeout_and_no_stable_snapshot",
                        session_id[:8] if session_id else "unknown",
                        slot_id,
                    )
            if saved:
                srv.logger.info(
                    "slot_save success session=%s slot=%s",
                    session_id[:8] if session_id else "unknown",
                    slot_id,
                )
                # Retain the fresh snapshot in the bounded LRU pool
                # (LP-0MXNUGC3H006THEC): bounds entries and disk budget and
                # retires evicted snapshots together with their sidecars.
                try:
                    from proxy.router_helpers import _server_config_of
                    from proxy.virtual_slot_scheduler import note_snapshot_saved

                    note_snapshot_saved(
                        session_id,
                        slot_filename,
                        _server_config_of(srv),
                        tokens=_measured_prompt_tokens,
                    )
                except Exception:
                    pass
                # Update per-session cached-tokens ratio (LP-0MRMMBZ7T007ER59)
                # as a FALLBACK when no real usage data was reported.
                if session_id and srv.current_model and not _real_usage_applied:
                    try:
                        from proxy.provider import (
                            _CACHED_RATIO_SOURCE_SAVE,
                            update_cached_ratio,
                        )
                        update_cached_ratio(
                            srv.current_model,
                            session_id,
                            cached_tokens=1,
                            prompt_tokens=1,
                            source=_CACHED_RATIO_SOURCE_SAVE,
                        )
                    except Exception:
                        srv.logger.debug(
                            "update_cached_ratio failed", exc_info=True
                        )
                # Persist the routing cache state next to the snapshot so it
                # survives a proxy restart (LP-0MVGD9YXH008O304 AC1/AC6): the
                # served prompt's tokens are now resident in the saved KV
                # cache, so a later request whose message list extends this
                # one can be credited for them at routing time.
                #
                # A missing usage block must NOT skip the write
                # (LP-0MVK0E80C009HUQC AC2): before this, a snapshot saved from
                # an unmeasured response got no sidecar and was structurally
                # unseedable — one of the two writer-side gaps behind 3,402
                # `slot_ratio_seed outcome=missing_sidecar` decisions in 155 h.
                # `sidecar_cached_tokens()` falls back to the session's
                # recorded measured prefix (prefix-matched) and then to the
                # router's own prompt estimate, and returns 0 only when there
                # is no trustworthy count at all — then we write nothing rather
                # than invent a measurement.
                if not (session_id and srv.current_model):
                    # Block-level skip (LP-0MXKS3P0G005MDYM). Before this line the
                    # whole pairing block was guarded but had no ``else``, so a
                    # save with no session identity or no current model wrote an
                    # unseedable snapshot and logged *nothing at all* — neither a
                    # sidecar nor a skip. That is the one branch the per-write
                    # attribution could not reach, and it is why an unpaired
                    # snapshot used to be indistinguishable from a failed write.
                    srv.logger.info(
                        "slot_sidecar_write_skipped reason=%s source=router "
                        "session=%s slot=%s model=%s",
                        "no_session_id" if not session_id else "no_current_model",
                        session_id[:8] if session_id else "unknown",
                        slot_id,
                        srv.current_model or "unknown",
                    )
                if session_id and srv.current_model:
                    try:
                        from proxy.provider import sidecar_cached_tokens
                        from proxy.slot_cache_ratio import (
                            write_slot_ratio_sidecar,
                        )

                        _sidecar_messages = (
                            body_json.get("messages")
                            if isinstance(body_json, dict)
                            else None
                        )
                        try:
                            from proxy.router_helpers import _server_config_of

                            _sidecar_server_cfg = _server_config_of(srv)
                        except Exception:
                            _sidecar_server_cfg = {}
                        _sidecar_tokens = sidecar_cached_tokens(
                            srv.current_model,
                            session_id,
                            _sidecar_messages,
                            measured_prompt_tokens=_measured_prompt_tokens,
                            server_config=_sidecar_server_cfg,
                        )
                        if _sidecar_tokens > 0:
                            _sidecar_written = write_slot_ratio_sidecar(
                                slot_filename,
                                session_id=session_id,
                                model=srv.current_model,
                                cached_tokens=_sidecar_tokens,
                                prompt_tokens=_sidecar_tokens,
                                messages=_sidecar_messages,
                            )
                            if _sidecar_written:
                                # Per-save pairing outcome (LP-0MXKS3P0G005MDYM
                                # AC2): every `slot_save success` maps 1:1 to a
                                # sidecar write, a skip or a failure line, so
                                # the reconciliation can join saves to sidecar
                                # outcomes per save with a zero remainder
                                # instead of comparing separate totals.
                                srv.logger.info(
                                    "slot_sidecar_written source=router "
                                    "session=%s slot=%s cached_tokens=%s",
                                    session_id[:8] if session_id else "unknown",
                                    slot_id,
                                    _sidecar_tokens,
                                )
                            else:
                                srv.logger.info(
                                    "slot_sidecar_write_failed "
                                    "reason=write_returned_false source=router "
                                    "pairing=no_sidecar session=%s slot=%s",
                                    session_id[:8] if session_id else "unknown",
                                    slot_id,
                                )
                        else:
                            # LP-0MVVX6RAR002QAUT AC2: a 0-token fallback
                            # used to leave an unseedable snapshot with no log
                            # evidence at all. Behaviour-neutral (the snapshot
                            # is saved either way) — the pairing skip is now
                            # attributable from logs instead of inferred from
                            # later seed outcomes.
                            srv.logger.info(
                                "slot_sidecar_write_skipped "
                                "reason=no_trustworthy_count source=router "
                                "session=%s slot=%s model=%s",
                                session_id[:8] if session_id else "unknown",
                                slot_id,
                                srv.current_model,
                            )
                    except Exception as exc:
                        # INFO, not DEBUG (LP-0MXIXXGIU001MEBY): a pairing
                        # failure that only exists at DEBUG makes an unpaired
                        # snapshot indistinguishable from one written by a path
                        # with no sidecar step at all.
                        srv.logger.info(
                            "slot_sidecar_write_failed reason=exception error=%s "
                            "source=dispatch pairing=no_sidecar session=%s slot=%s",
                            type(exc).__name__,
                            session_id[:8] if session_id else "unknown",
                            slot_id,
                        )

        except Exception:
            srv.logger.debug("slot_save failed", exc_info=True)


def _save_failed_with_timeout(slot_id: int | None) -> bool:
    """True when this save's failure class was a client-side timeout."""
    if slot_id is None:
        return False
    try:
        from proxy.session import slot_call_failed_with_timeout

        return slot_call_failed_with_timeout("save", slot_id)
    except Exception:
        return False


#: How long the reconciliation waits for a timed-out save's file to stop
#: growing before deciding it is incomplete. Bounded on purpose: a save path
#: must never block the request pipeline (LP-0MX69A1OG008IOLF constraint).
_RECONCILE_STABILITY_SECONDS = 0.25


def _reconcile_timed_out_save(filename: str | None) -> int | None:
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


async def _cleanup_after_request(
    srv,
    session_id: str | None,
    disconnected: bool = False,
    decrement_local: bool = True,
    session_explicit: bool = False,
    model_name: str | None = None,
    request: Request | None = None,
    backend: str | None = None,
) -> None:
    """Decrement active query counters and clean up dispatch records.

    The dispatch lease system (``_try_acquire_local_dispatch``) handles
    concurrency gating, session ownership, and timeout-based release
    independently. This cleanup ensures counters and lease records are
    properly released after a request completes.

    When *disconnected* is True and *session_id* is known, any dispatch
    lease record for that session is also removed immediately (the client
    is gone, so no lease should persist).

    When *session_explicit* is True and *session_id* is known, the
    corresponding dispatch record is marked as inactive with a future
    expires_at timestamp, keeping the lease alive for a returning session.

    When *model_name* is provided, the per-model active query counter
    is also decremented.

    When *backend* is provided (endpoint URL), the per-endpoint dispatch
    record for that llama-server instance is targeted — required with
    multiple local backends (LP-0MRPILSMW004T4H8).

    When *request* is provided, ``lease_released`` log events carry the
    caller's client identity (``client_ip`` / ``client_port``) for poller
    attribution (LP-0MSKV3IEQ004ZV88).
    """
    # Idle-aware routing signal (LP-0MVGD9Z8Z0055Y5J): the request ending is
    # the last local-activity event, so an idle backend is measurable from the
    # moment its final stream closed.
    try:
        from proxy.local_activity import record_local_activity

        record_local_activity("finish")
    except Exception:
        pass
    # Capacity accounting (LP-0MVGDUVS6003T2IX): record this dispatch's
    # slot-busy interval so idle slot-time is measured, not assumed.
    try:
        from proxy.capacity_admission import record_slot_busy

        record_slot_busy(
            getattr(request, "_local_dispatch_started_at", None),
            time.monotonic(),
        )
    except Exception:
        pass
    await _decrement_active_queries(srv)
    await _decrement_per_model_query(srv, model_name)
    _completion_plan = None
    _completion_cfg = None
    if decrement_local:
        # Refresh the session's KV snapshot now the turn is served
        # (LP-0MXNI4MCY000Q1NL). Eviction-only snapshots covered a median 33 % of
        # the prompt, which caps every residency credit at a third.
        #
        # The PLAN is computed HERE, before the release: once the dispatch is
        # released the session owns no slot and `plan_eviction_snapshot` returns
        # None, so planning inside the task gated every save (measured
        # 2026-12-14: 14 of 14 skipped `reason=gated`). A streamed turn that ran
        # the terminal-chunk logical release already planned it while the slot
        # assignment was still held and carried it on the request
        # (LP-0MXQ2SJNQ004OGE4). Detached and fail-soft: a save must never
        # delay or fail a completed response, and the helper rate-limits per
        # session.
        if session_id:
            try:
                from proxy import session as _session_mod

                _completion_cfg = (
                    srv.config.get("server", srv.config)
                    if isinstance(getattr(srv, "config", None), dict)
                    else {}
                )
                _completion_plan = (
                    getattr(request, "_local_completion_plan", None)
                    if request is not None
                    else None
                )
                if _completion_plan is None:
                    _completion_plan = _session_mod.plan_eviction_snapshot(
                        session_id, _completion_cfg, endpoint=backend
                    )
                if _completion_plan is not None and request is not None:
                    try:
                        request._local_completion_plan = _completion_plan
                    except Exception:
                        pass
            except Exception:
                _completion_plan = None
        # LP-0MWNHBFN6000GH2J AC4: a non-streaming local response reaches its
        # terminal state here, so its dispatch is marked stream-finished
        # immediately before the credit is claimed and released. The streaming
        # path has already marked at its terminal chunk (a no-op here thanks to
        # the per-request guard). A client disconnect is deliberately NOT a
        # terminal chunk: the record keeps counting for as long as its credit
        # is held (AC5).
        if not disconnected:
            try:
                await _mark_local_dispatch_stream_finished(
                    srv, session_id, endpoint=backend, request=request
                )
            except Exception:
                pass
        # Logical lease release (LP-0MXQ2SJNQ004OGE4): token-scoped,
        # exactly-once credit claim/release; record retirement
        # (``virtual_slot_turn_end`` / ``non_explicit``); virtual-slot turn
        # end; slot assignment free; prefill marker pop; contention wake. A
        # streamed turn already ran this at its terminal chunk — the
        # per-request guard makes this second pass a no-op, so the cleanup
        # cannot claim a sibling dispatch's credit on a shared record.
        try:
            await _release_local_dispatch_lease(
                srv,
                session_id,
                endpoint=backend,
                request=request,
                session_explicit=session_explicit,
            )
        except Exception:
            pass
        if session_id and _completion_plan is not None:
            try:
                from proxy import session as _session_mod

                asyncio.create_task(
                    _session_mod.save_slot_on_turn_completion(
                        session_id,
                        _completion_cfg or {},
                        endpoint=backend,
                        plan=_completion_plan,
                    )
                )
            except Exception:
                pass

    # LP-0MVWFKI8O001X694 (parent LP-0MVWEZCB0006WPBQ AC8/AC8b): this is the
    # request's single end-of-request cleanup, so it is also where a dispatch
    # lease that outlived its request must be released. The endpoint-scoped
    # decrement above transitions only the record of the endpoint the request
    # completed on; a lease taken on *another* (local) endpoint — the shape
    # produced when the local attempt ended without a first byte and the chain
    # re-routed the request to a remote provider — used to stay ``active`` and
    # be evicted 180 s later as ``local_eviction_after_acceptance
    # reason=no_progress_watchdog``, arming a local entry cooldown for a
    # request that succeeded. Released here, at completion, it is never seen by
    # the tenancy-expiry / no-progress sweep at all.
    if decrement_local and session_id:
        try:
            await _release_completed_dispatch(
                srv,
                session_id,
                served_endpoint=backend,
                request=request,
            )
        except Exception:
            pass

    # On client disconnect, immediately remove the dispatch lease record.
    # The ``disconnect`` reason is the stream-end path (a client that vanished
    # *after* the first byte, LP-0MQTHP828000JYM6); a client that vanished
    # during prefill is released earlier with ``reason=client_disconnect``
    # (LP-0MVLFVY6K003VYEL). Both are idempotent, so either may run first.
    if disconnected and session_id:
        try:
            lock = getattr(srv, "local_dispatch_records_lock", None)
            if lock is not None:
                async with lock:
                    records = getattr(srv, "local_dispatch_records", {})
                    record_key = _dispatch_lease_key(backend, session_id)
                    # LP-0MW0TLPOR002TAFO: same credit guard as the
                    # non-explicit pop above — a disconnect must not delete a
                    # record another in-flight dispatch of this session still
                    # owns.
                    if record_key in records and not _dispatch_credit_tokens(
                        records.get(record_key)
                    ):
                        removed_record = records.pop(record_key, None)
                        try:
                            srv.logger.info(
                                "lease_released session=%s reason=disconnect",
                                session_id if session_id else "unknown",
                                extra=_client_identity_extra(request),
                            )
                        except Exception:
                            pass
                        # LP-0MVYWLHNI000AQ7X AC1: release attribution for the
                        # self-healing clamp.
                        _note_local_dispatch_release(
                            srv,
                            session_id,
                            reason="disconnect",
                            record=removed_record,
                            record_key=record_key,
                        )
        except Exception:
            pass
        # A disconnect also drops the prefill hold (if the client vanished
        # while prefilling and the marker somehow survived the release):
        # an orphan marker counts against the prefill cap for the whole pool.
        try:
            markers = getattr(srv, "local_prefill_in_flight", None)
            if markers is not None and session_id in markers:
                markers.pop(session_id, None)
                try:
                    from proxy.contention_queue import wake

                    await wake(1)
                except Exception:
                    pass
        except Exception:
            pass


async def _release_single_flight_detour(
    srv,
    session_id: str | None,
    *,
    endpoint: str | None,
    request: Request,
    model_name: str | None,
    session_explicit: bool,
) -> None:
    """Finish the accounting for a request refused by the single-flight guard.

    Parent LP-0MVWF78QK0060TZH **AC1/AC2**, rows 16/17 (and their buffered twin
    row 18) of the AC2 audit. The ``local_active_queries`` increment happens at
    lease acquisition — *before* the single-flight guard runs — so both detour
    handlers used to assume every refused request owned a credit: the streaming
    handler suppressed the decrement (``decrement_local=False``) and then
    deleted the dispatch record, and the buffered handler decremented
    unconditionally. Both halves were wrong for the shape the guard produces:

    * the lease the refusal leaves behind belongs to the **in-flight** request
      that the coordinator just detected — it already holds the counter's one
      credit and the one record for ``(endpoint, session)``;
    * the refused request's own credit — it did acquire, so it owns exactly one
      and must release exactly that one (LP-0MVYZEYZY003IQAH scopes the release
      to its own dispatch token, so the in-flight owner's credit and
      attribution survive), but;
    * it must **not** delete the dispatch record: the record (and the rest of
      its attribution) belongs to the in-flight request the coordinator just
      detected. Deleting it stranded that owner's own decrement, which is the
      streaming leak the audit measured as the dominant ``2→1`` recovery shape.

    ``_cleanup_after_request`` owns both halves — it releases this request's
    credit with its token and (for non-explicit sessions) removes a record it
    created — so the detour only has to stop deleting the record itself. The
    caller's ``session_explicit`` is threaded through for exactly that reason:
    an explicit session keeps its record (marked inactive only once the last
    credit is released, which is the in-flight owner's own teardown), while an
    anonymous one still removes a record it owns.
    """
    await _cleanup_after_request(
        srv,
        session_id,
        decrement_local=True,
        session_explicit=session_explicit,
        model_name=model_name,
        request=request,
        backend=endpoint,
    )


# ===================================================================
# Core proxy routing: Local llama-server dispatch
# ===================================================================


def _compaction_guidance_value(server_config: dict, estimated_tokens: int) -> str:
    """Build the client-facing ``context_pressure`` guidance signal.

    Non-compactable oversized sessions are routed remote with this signal
    attached to the response (LP-0MTVXP7DG00613ZB AC1). It is informational —
    no protocol change and no client cooperation is required; clients that
    understand it can compact proactively.
    """
    try:
        from proxy.provider import (
            _get_active_local_ctx_size,
            _get_active_local_slots,
            effective_per_slot_threshold,
        )

        ctx_size = _get_active_local_ctx_size(server_config)
        slots = _get_active_local_slots(server_config)
        per_slot = effective_per_slot_threshold(ctx_size, slots)
    except Exception:
        per_slot = 0
    ratio = (estimated_tokens / per_slot) if per_slot > 0 else 0.0
    return (
        "context_pressure;"
        f"estimated_tokens={int(estimated_tokens)};"
        f"per_slot_ctx={int(per_slot)};"
        f"ratio={ratio:.2f};"
        "action=compact_session_history"
    )


async def _route_remote_with_compaction_guidance(
    srv,
    request: Request,
    path: str,
    model_name: str | None,
    session_id: str | None,
    session_result: dict,
) -> Response:
    """Route a non-compactable oversized session remote with guidance (AC1).

    The session exceeded the compaction trigger but could not be compacted
    (summarizer unavailable / failed), so dispatching local would run a
    near-full-slot request — the slow path this work item removes. Remote
    providers do not consume local KV slots, so the request escalates there
    with the ``context_pressure`` guidance attached to the response.

    When the model has no remote provider, the explicit compaction gate is
    returned instead (the client must compact before retrying) — local
    dispatch is never attempted in either case.
    """
    server_config = (
        srv.config.get("server", {}) if isinstance(getattr(srv, "config", None), dict) else {}
    )
    estimated = int(session_result.get("compaction_estimated_before", 0) or 0)
    reason = session_result.get("compaction_reason") or "remote_with_guidance"
    guidance = _compaction_guidance_value(server_config, estimated)
    try:
        from proxy import priority as _priority_mod

        priority = _priority_mod.request_priority(request, server_config)
    except Exception:
        priority = "medium"

    model_cfg = None
    if model_name:
        try:
            model_cfg = srv.get_model_config(model_name)
        except Exception:
            model_cfg = None
    remote_providers = [
        p
        for p in ((model_cfg or {}).get("providers") or [])
        if isinstance(p, dict) and p.get("type") == "remote"
    ]

    srv.logger.warning(
        "compaction_remote_with_guidance session=%s model=%s priority=%s "
        "estimated_tokens=%d reason=%s remote_providers=%d; refusing local "
        "near-full-slot dispatch",
        session_id or "unknown",
        model_name or "unknown",
        priority,
        estimated,
        reason,
        len(remote_providers),
    )

    if not remote_providers:
        # No remote provider to escalate to: surface the explicit gate so the
        # client compacts, rather than dispatching local near-full-slot.
        from proxy.provider import (
            _build_compaction_gate_response,
            compute_hard_routing_cap,
        )

        try:
            cap = compute_hard_routing_cap("fast", server_config)
        except Exception:
            cap = 0
        if cap <= 0:
            cap = estimated
        gate = _build_compaction_gate_response(
            estimated, cap, priority, session_id, model_name,
        )
        try:
            gate.headers["X-Session-Compaction-Guidance"] = guidance
        except Exception:
            pass
        return gate

    from proxy.provider import proxy_with_remote_fallback

    resp = await proxy_with_remote_fallback(
        request, path, {"providers": remote_providers}, srv.config,
    )
    try:
        resp.headers["X-Session-Compaction-Guidance"] = guidance
    except Exception:
        pass
    return resp


def apply_local_disable_thinking(body_json, model_cfg) -> bool:
    """Inject the llama-server ``enable_thinking=false`` flag for a model.

    Per-model opt-in (``disable_thinking: true`` on the model config) mirroring
    the summariser's ``summarizer_disable_thinking`` flag (LP-0MU58PBRD004OV1I).
    Applied only on the local dispatch path so reasoning models (local Qwen4) do
    not spend a small ``max_tokens`` budget on ``reasoning_content`` and return
    empty ``content`` (LP-0MY76K79Q004LRDW — the ``author`` release-focus route).

    A client-supplied ``enable_thinking`` is respected (never clobbered) and
    any other ``chat_template_kwargs`` entries are preserved. Returns ``True``
    when *body_json* was modified.
    """
    if not isinstance(body_json, dict) or not isinstance(model_cfg, dict):
        return False
    if not model_cfg.get("disable_thinking"):
        return False
    kwargs = body_json.get("chat_template_kwargs")
    if not isinstance(kwargs, dict):
        kwargs = {}
    if "enable_thinking" in kwargs:
        return False
    body_json["chat_template_kwargs"] = {**kwargs, "enable_thinking": False}
    return True


async def proxy_to_local(request: Request, path: str, endpoint: str | None = None) -> Response:
    """Proxy request to local llama-server with session-based incremental ingestion.

    Uses session headers (X-Session-Id, session_id, X-Client-Request-Id,
    X-Session-Affinity) to track per-session message history and forward
    only new messages (delta) on subsequent requests.

    When *endpoint* is provided (a full ``http://host:port`` URL), the
    request is routed to that specific llama-server instance instead of the
    default ``http://localhost:{llama_port}`` (LP-0MRPILSMW004T4H8).

    """
    # Per-turn correlation id (LP-0MVMBM467005BT4A): bound at the local entry
    # point so this dispatch's lines carry it. Idempotent — a call from inside
    # a provider chain keeps the id the chain already bound.
    bind_turn_id(request)
    srv = _srv()
    server_config = srv.config.get("server", {})
    llama_port = server_config.get("llama_server_port", 8080)
    if endpoint:
        target_url = f"{endpoint.rstrip('/')}/{path}"
    else:
        target_url = f"http://localhost:{llama_port}/{path}"

    # Self-healing is active — record 5xx with reason "self_healing"
    if _is_self_healing_active():
        record_http_error("v1/chat/completions", "5xx", "self_healing")
        return _self_healing_response(path)

    # LP-0MQ4GQ2LO005PZPY: Return 503 immediately when backend is unavailable.
    # An explicit *endpoint* implies a pre-existing (externally managed)
    # llama-server instance, so the single-server process/ready gate does not
    # apply — the per-endpoint health probe and fallback chain cover it
    # (LP-0MRPILSMW004T4H8).
    if not endpoint and (not srv.backend_ready or srv.llama_process is None):
        return _build_backend_unavailable_response(srv, path)

    # Get request body (keep original for logging before any modifications)
    body = await request.body()
    body_for_logging = body

    # Parse body once and determine method/key/model for attribution
    try:
        body_json = json.loads(body) if body else {}
    except Exception:
        body_json = {}

    # LP-0MVSAMN14001DMTY AC2: fingerprint the **client's** prompt here, before
    # ``_handle_session`` rewrites ``body_json["messages"]`` to the delta it is
    # about to prefill. provider.py's chain gate fingerprints the original
    # client body it parsed, so arming the cooldown from the post-delta body
    # produced a key the gate could never look up — the 2026-10-26 incident's
    # session logged zero ``routing_skip_local reason=prefill_thrash_cooldown``
    # lines across four successive local dispatches. The digest is
    # turn-scoped (``_prefill_thrash_fingerprint``), so the two bodies agree
    # either way; capturing the original keeps the arming site honest about
    # which prompt failed.
    _client_prompt_fingerprint = _prefill_thrash_fingerprint(body_json)

    # LP-0MWM0CPQN009SHJR: the stable prompt identity for the retry-outcome
    # join, captured from the client's ORIGINAL body before ``_handle_session``
    # rewrites ``messages`` to a delta. Stamped on the request so the dispatch
    # record, the eviction line and every ``local_dispatch_outcome`` line carry
    # one value; measurement-only and never raises.
    _prompt_fp = None
    try:
        from proxy import retry_outcome as _retry_outcome

        _prompt_fp = _retry_outcome.stamp_prompt_fingerprint(request, body_json)
    except Exception:
        _prompt_fp = None

    # Session handling – incremental prompt ingestion
    session_result = await _handle_session(
        srv, body_json, server_config, request.headers
    )
    session_id = session_result["session_id"]
    session_created = session_result["session_created"]
    is_delta_request = session_result["is_delta_request"]
    session_fallback_reason = session_result["session_fallback_reason"]
    delta_messages = session_result["delta_messages"]
    original_message_count = session_result["original_message_count"]
    session_explicit = session_result.get("session_explicit", False)
    if session_result["body_override"] is not None:
        body = session_result["body_override"]
        body_json = session_result["body_json"]

    # Capture original client→proxy request payload for recording (LP-0MR8FEKK6005V9ML)
    _client_request_payload = body_json

    # Determine model name from request for recording context
    _recording_model = None
    try:
        if isinstance(body_json, dict):
            _recording_model = body_json.get("model") or srv.current_model
    except Exception:
        pass

    # Schedule fire-and-forget recording of the client→proxy request
    if session_id and _client_request_payload:
        _schedule_traffic_recording(
            session_id=session_id,
            client_payload=_client_request_payload,
            model=_recording_model,
        )

    # ── Compaction guidance enforcement (LP-0MTVXP7DG00613ZB AC1) ──
    # When prompt-assembly compaction resolves to ``remote_with_guidance``
    # (summarizer unavailable / failed), the session cannot be compacted and
    # MUST NOT be dispatched local near-full-slot. Route to the model's
    # remote providers instead, carrying the context_pressure guidance.
    # Checked before any slot context / lease / cap resource is acquired.
    if session_result.get("compaction_remote_with_guidance"):
        return await _route_remote_with_compaction_guidance(
            srv,
            request,
            path,
            _recording_model or srv.current_model,
            session_id,
            session_result,
        )

    slot_id = None
    slot_filename = None
    slot_timeout = 3.0
    slot_enabled = False

    # Use hash-based slot context (dispatch lease system handles concurrency gating)
    # Endpoint passed positionally so legacy mocks/lambdas that accept 3 args
    # keep working (LP-0MRPILSMW004T4H8).
    slot_id, slot_filename, slot_timeout = _build_slot_context(
        server_config, session_id, body_json, endpoint
    )
    slot_enabled = slot_id is not None and slot_filename is not None
    # Per-turn virtual-slot scheduler (LP-0MXNUGC3H006THEC): bind this turn's
    # physical slot so turn-end release and the bounded snapshot pool observe
    # the real assignment. Inert unless session_virtual_slot_enabled is set.
    if slot_id is not None and session_id:
        try:
            from proxy.virtual_slot_scheduler import note_turn_start

            note_turn_start(session_id, server_config, slot_id=slot_id)
        except Exception:
            pass

    # Log request with resolved session_id and slot_id (LP-0MQQSM1V7004QOGL)
    log_request(
        request,
        body_for_logging,
        "local",
        session_id=session_id,
        slot_id=slot_id if slot_id is not None else "none",
    )

    method = request.method.upper()
    key = f"{method} {request.url.path} -> local"
    model_name = None
    try:
        model_name = body_json.get("model")
    except Exception:
        model_name = None
    if not model_name:
        model_name = srv.current_model

    slot_model_name = _resolve_slot_model_name(
        model_name, srv.current_model, server_config
    )

    # Guard: never forward an unsanctioned local model name to the router.
    # The router runs ``--models-autoload``, so a literal name that is not a
    # configured local model would autoload an arbitrary ``models.ini`` preset
    # (a stray loopback request naming ``Qwen3-Coder-Next`` autoloaded a second
    # 35B model, exhausted RAM and OOM-killed the backend - LP-0MXF2VNIM008ACMI).
    # Refuse loudly and name the caller so a bad test/client identifies itself.
    if server_config.get("llama_router_mode", False) and slot_model_name:
        if not is_sanctioned_local_model(
            srv.config, slot_model_name, srv.current_model
        ):
            srv.logger.error(
                "Refusing local dispatch for unsanctioned local model: "
                "requested=%r resolved=%r session=%s endpoint=%s "
                "(not a configured local llama_model; the router would "
                "autoload it)",
                model_name,
                slot_model_name,
                session_id,
                endpoint,
            )
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown local model {slot_model_name!r}: it is not a "
                    "configured local model. Use the default model or a "
                    "configured tier (e.g. code, plan), or add the model to "
                    "models.ini and its llama_model to config.yaml first."
                ),
            )

    if server_config.get("llama_router_mode", False) and isinstance(
        body_json, dict
    ):
        if slot_model_name and body_json.get("model") != slot_model_name:
            body_json["model"] = slot_model_name
            body = json.dumps(body_json).encode("utf-8")

    # LP-0MY76K79Q004LRDW: per-model thinking suppression for local dispatches.
    # A model opted in via ``disable_thinking: true`` gets the llama-server
    # ``chat_template_kwargs.enable_thinking=false`` flag so reasoning does not
    # consume a small output budget and return empty content (e.g. the shared
    # ship-skill release-focus call on the ``author`` alias). ``model_name`` is
    # still the requested alias here (it is not yet rewritten to the llama model
    # below), so the per-alias config resolves correctly. Fail-open: an unreadable
    # config never breaks local dispatch.
    try:
        _disable_thinking_cfg = (
            srv.get_model_config(model_name) if model_name else None
        )
        if apply_local_disable_thinking(body_json, _disable_thinking_cfg):
            body = json.dumps(body_json).encode("utf-8")
    except Exception:
        pass

    # LP-0MVMHNVKT003PRIK AC1: ask llama-server for the measured OpenAI
    # ``usage`` block on streamed responses (``stream_options.include_usage``,
    # supported by the deployed llama.cpp b8782 build). Local streams never
    # reported usage, so ``Stream finished`` lines carried no ``tokens=`` and
    # the usage-driven cache-credit path was dead for local. When the client
    # did not request usage itself, the extra usage-only chunk is suppressed
    # below so the client-visible SSE stream is byte-compatible.
    _expect_usage_chunk = False
    _suppress_usage_chunk = False
    if isinstance(body_json, dict) and body_json.get("stream"):
        _stream_opts = body_json.get("stream_options")
        _client_wants_usage = bool(
            isinstance(_stream_opts, dict) and _stream_opts.get("include_usage")
        )
        if not _client_wants_usage:
            _stream_opts = (
                dict(_stream_opts) if isinstance(_stream_opts, dict) else {}
            )
            _stream_opts["include_usage"] = True
            body_json["stream_options"] = _stream_opts
            body = json.dumps(body_json).encode("utf-8")
            _suppress_usage_chunk = True
        _expect_usage_chunk = True

    # Capture the processed proxy→provider request payload for recording (LP-0MR8FEKK6005V9ML)
    _proxy_provider_payload = body_json if session_id else None
    if _proxy_provider_payload:
        _schedule_traffic_recording(
            session_id=session_id,
            proxy_payload=_proxy_provider_payload,
            model=model_name,
            provider="local",
        )

    if slot_model_name:
        model_name = slot_model_name

    slot_model_payload = (
        slot_model_name
        if server_config.get("llama_router_mode", False)
        else None
    )

    single_flight_mode = server_config.get("session_single_flight_mode", "queue")
    single_flight_max_queue_depth = int(
        server_config.get("session_single_flight_max_queue_depth", 1) or 1
    )
    single_flight_queue_timeout = float(
        server_config.get("session_single_flight_queue_timeout_seconds", 120) or 120
    )

    # ── Hard local-routing cap (LP-0MTBOX45O005LD1S) ──
    # Check BEFORE concurrency/lease/slot gating so requests above the cap
    # never acquire a dispatch lease or consume slot resources.
    # Fast mode: skip local with context_too_large when above cap.
    # Cheap mode: return a 429 compaction-gate response (no silent remote).
    #
    # The estimate MUST use the provider's authoritative pipeline
    # (``_get_tokenizer_for_model`` + ``_estimate_effective_prompt_tokens_for_routing``)
    # — native tokenizer + session history + multiplier — IDENTICAL to the
    # provider smart-routing block (provider.py ``_should_skip_local`` path),
    # so the gate fires whenever the provider would skip local.  The body-
    # only tiktoken estimate (``_estimate_tokens_sent``, which returns a DICT
    # and would crash the cap comparison) undercounts session-heavy /
    # native-tokenized requests (~1.69x vs Qwen).  With a lower gate
    # estimate an over-cap cheap request passes the gate, then the provider
    # block fires ``context_too_large`` → routes to the next REMOTE provider
    # = silent remote fallback in cheap mode (AC2 violation).
    try:
        from proxy.provider import (
            _estimate_effective_prompt_tokens_for_routing,
            _get_tokenizer_for_model,
        )
        _model_cfg = srv.get_model_config(model_name) if model_name else None
        _tokenizer, _multiplier = _get_tokenizer_for_model(_model_cfg, server_config)
        _estimated_tokens = await _estimate_effective_prompt_tokens_for_routing(
            request, body_json, tokenizer=_tokenizer,
        )
        if _multiplier != 1.0:
            _estimated_tokens = int(_estimated_tokens * _multiplier)
    except Exception:
        # Fail-open: an estimate error must never break local routing.  The
        # provider smart-routing block re-estimates per attempt anyway.
        _estimated_tokens = 0

    # ── Measured prefill capture (LP-0MVR7DAFF006HBRX) ──
    # AC1: for local streaming dispatches, ask llama-server (b8782) to emit
    # ``prompt_progress`` events inside the existing SSE stream so the proxy
    # can measure the ACTUAL KV-cache reuse during prefill (parent Option D).
    # The key is injected into a COPY of the parsed body (never rewritten):
    # ``body_json`` remains the client-visible/recorded payload, so the
    # internal key cannot leak into stored or recorded payloads. A client that
    # asked for ``return_progress`` itself keeps its progress events (they are
    # client-visible by its own request and are not re-injected).
    #
    # Purely additive here: capture never decides anything. The abort wiring
    # (F4) consumes the measurement; the rollback key
    # ``local_measured_cache_abort_enabled`` disables the whole feature
    # (parent AC4).
    _prompt_progress_capture_enabled = False
    _suppress_progress_events = False
    _priced_new_tokens = None
    # Resolved early-abort settings (LP-0MVR7IN0O000DPXN AC4). ``None`` means
    # "no decision can fire": the feature is disabled, or the configuration
    # was unreadable (``AbortSettings.from_config`` fails open to disabled).
    _measured_abort_settings = None
    if isinstance(body_json, dict) and body_json.get("stream"):
        try:
            if _measured_prefill.capture_enabled(server_config):
                _prompt_progress_capture_enabled = True
                _injected_body = _measured_prefill.inject_return_progress(body_json)
                # Why a measured ratio is or is not available for this dispatch
                # (LP-0MXKIYBXN005VV1B): 94 of 123 local dispatches captured no
                # ``prompt_progress`` and there was no way to tell whether the
                # proxy never asked, asked and was refused, or asked and the
                # events never came. One attributable line per dispatch closes
                # that gap; it is metadata only and never changes routing.
                srv.logger.info(
                    "prompt_progress_injection session=%s injected=%s"
                    " already_present=%s",
                    session_id or "unknown",
                    "true" if _injected_body is not None else "false",
                    "true" if _measured_prefill.RETURN_PROGRESS_KEY in body_json else "false",
                )
                if _injected_body is not None:
                    body = _injected_body
                    # The proxy asked for progress on its own behalf: the
                    # progress chunks are internal and must not reach the
                    # client (AC4).
                    _suppress_progress_events = True
                _priced_new_tokens = _measured_prefill.priced_new_tokens(
                    getattr(request, "_local_admission_evidence", None),
                    _estimated_tokens,
                )
                _resolved_abort_settings = AbortSettings.from_config(
                    server_config, model=model_name
                )
                if _resolved_abort_settings.enabled:
                    _measured_abort_settings = _resolved_abort_settings
        except Exception:
            # Fail-open (AC5): an injection failure forwards the original body.
            _prompt_progress_capture_enabled = False
            _suppress_progress_events = False
            _measured_abort_settings = None

    if not _prompt_progress_capture_enabled:
        # The other half of the vocabulary: capture off for this dispatch, and
        # which of the two reasons applied. ``not_streaming`` is legitimate (a
        # non-streaming body cannot carry SSE progress); ``capture_disabled`` is
        # a configuration state, not a per-request defect.
        _why = (
            "not_streaming"
            if not (isinstance(body_json, dict) and body_json.get("stream"))
            else "capture_disabled"
        )
        srv.logger.info(
            "prompt_progress_capture_skipped session=%s reason=%s",
            session_id or "unknown",
            _why,
        )

    # ── Slot affinity: serve the slot this session owns (LP-0MXHNBJYD008YTRO) ──
    # Candidate-first admission already assigned and *measured* a slot, but
    # nothing told llama-server which slot to serve, so ``kv_unified=false``
    # (``--parallel 2``) meant the engine picked one and the owned slot's KV
    # was never reused (measured 2026-12-10: 321 of 330 measured decisions read
    # ``n_past_actual=0`` even when the session *was* the registry holder). The
    # pin is applied to a COPY of the body, after every other body rewrite and
    # before the send, so ``body_json`` (the recorded/client-visible payload)
    # never carries the internal key; with no ownership the body is forwarded
    # byte-for-byte unchanged (AC1). Best-effort: see ``_slot_pin.body()`` and
    # the rejection fallback on both send paths (AC4).
    # The pin rebuilds the outbound body from ``body_json`` (the client-visible
    # payload), which is deliberate for the *pin* key — but it therefore also
    # discards any upstream-only rewrite that happened in between. That silently
    # dropped the injected ``return_progress`` on every pinned dispatch, so the
    # engine never emitted progress and measured cache capture fell to zero
    # (LP-0MXL3FSED004775W). Carry the injected key into the pinned base.
    _pin_body_json = body_json
    try:
        if _suppress_progress_events and isinstance(body_json, dict):
            _pin_body_json = {
                **body_json,
                _measured_prefill.RETURN_PROGRESS_KEY: True,
            }
    except Exception:
        _pin_body_json = body_json
    _dispatch_slot_pin = _slot_pin.plan_pin(
        session_id,
        _pin_body_json,
        body,
        endpoint=endpoint,
        server_config=server_config,
    )
    # One attributable line per dispatch: what the outbound body actually asks
    # for. Without it, "the engine emitted nothing" and "we never asked" are
    # indistinguishable from the logs (LP-0MXL3FSED004775W AC1).
    try:
        _outbound = _dispatch_slot_pin.body() if _dispatch_slot_pin is not None else body
        _outbound_text = _outbound.decode("utf-8", "replace") if isinstance(_outbound, (bytes, bytearray)) else ""
        srv.logger.info(
            "prompt_progress_outbound session=%s pinned=%s return_progress=%s stream=%s",
            session_id or "unknown",
            "true" if _dispatch_slot_pin is not None else "false",
            "true" if _measured_prefill.RETURN_PROGRESS_KEY in _outbound_text else "false",
            "true" if '"stream": true' in _outbound_text or '"stream":true' in _outbound_text else "false",
        )
    except Exception:
        pass

    def _upstream_body() -> bytes:
        """The body the next upstream attempt sends (pinned, unless degraded)."""
        return _dispatch_slot_pin.body() if _dispatch_slot_pin is not None else body

    async def _note_slot_pin_rejection(status_code, message) -> None:
        """Fail open to the unpinned body when llama-server rejects the pin.

        Called only on the client-error statuses (400/404/422): no generation
        happened, so the single unpinned retry is free of side effects. The
        ``slot_pin_fallback`` line is emitted once per dispatch.
        """
        if _dispatch_slot_pin is None or not _dispatch_slot_pin.can_degrade():
            return
        if not _slot_pin.is_slot_pin_rejection(status_code, message):
            return
        _dispatch_slot_pin.degrade(
            status_code, session_id=session_id, endpoint=endpoint
        )

    try:
        from proxy import priority as _priority_mod

        _priority = _priority_mod.request_priority(request, server_config)
    except Exception:
        _priority = "medium"
    from proxy.provider import (
        check_hard_routing_cap,
        compute_hard_routing_cap,
    )
    # Effective priority replaces the retired fast/cheap mode (AC3). The
    # unified config keeps both ratio keys as legacy labels: a ``low``
    # priority uses the conservative (cheap) ratio and, over-cap, is gated
    # with a 429 compaction response (never spends on a paid remote);
    # ``medium``/``high`` use the fast ratio and escalate remote with
    # ``context_too_large``. Both ratios are retired in the shipped config
    # (0 → disabled).
    _cap_mode = "cheap" if _priority == "low" else "fast"
    if check_hard_routing_cap(_estimated_tokens, _cap_mode, server_config):
        _cap = compute_hard_routing_cap(_cap_mode, server_config)
        if _priority == "low":
            # Low priority: return a 429 compaction-gate response.
            srv.logger.info(
                "compaction_gate session=%s tokens=%d cap=%d priority=%s",
                session_id or "anonymous",
                _estimated_tokens,
                _cap,
                _priority,
            )
            from proxy.provider import _build_compaction_gate_response
            return _build_compaction_gate_response(
                _estimated_tokens, _cap, _priority, session_id, model_name,
            )
        else:
            # Medium/high priority: skip local with context_too_large.
            srv.logger.info(
                "context_too_large session=%s tokens=%d cap=%d priority=%s",
                session_id or "anonymous",
                _estimated_tokens,
                _cap,
                _priority,
            )
            _record_backend_signal("context_too_large")
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Context ({_estimated_tokens} tokens) exceeds the "
                    f"{model_name or 'model'} local routing cap ({_cap} tokens) "
                    "for this priority tier. Compact the session and retry."
                ),
                headers={"X-Context-Too-Large": "true"},
            )

    # Check concurrency limit
    max_queries = server_config.get("max_concurrent_queries", 4)
    try:
        async with srv.active_queries_lock:
            cur_active = srv.active_queries
    except Exception:
        cur_active = 0

    if cur_active >= max_queries:
        # Concurrency limit reached. Attempt to serve from remote providers
        # for the requested model before rejecting, since remote calls do not
        # consume local backend slots.
        try:
            model_cfg = srv.get_model_config(model_name)
            if model_cfg:
                providers = model_cfg.get("providers") or []
                remote_providers = [p for p in providers if isinstance(p, dict) and p.get("type") == "remote"]
                if remote_providers:
                    from proxy.provider import proxy_with_remote_fallback
                    remote_cfg = {"providers": remote_providers}
                    try:
                        resp = await proxy_with_remote_fallback(request, f"v1/{path}", remote_cfg, srv.config)
                        return resp
                    except Exception:
                        srv.logger.exception("Remote fallback during concurrency limit failed; will return concurrency 503")
        except Exception:
            srv.logger.debug("Failed to attempt remote fallback under concurrency limit", exc_info=True)

        # No remote providers or remote attempts failed — reject due to concurrency
        _record_backend_signal("concurrency_rejects")
        # LP-0MWM0CPQN009SHJR: record the refusal as the caller's next-dispatch
        # outcome so an earlier abort of this session can be joined to it.
        _note_dispatch_outcome(request, session_id, "refused", endpoint=endpoint)
        srv.logger.warning(
            "concurrency_reject active=%s max=%s path=%s",
            cur_active,
            max_queries,
            path,
        )
        # Concurrency limit reached — record 5xx with reason "concurrency_rejected"
        record_http_error(
            "v1/chat/completions", "5xx", "concurrency_rejected"
        )
        raise HTTPException(
            status_code=503,
            detail=f"Server overloaded: {cur_active} queries active. Retry later.",
        )

    # -------------------------------------------------------------------
    # Post-deadline local thrash gate (LP-0MVSAMN14001DMTY AC1/AC2)
    #
    # Every local dispatch reaches this point — the provider chain, the
    # provider's in-request local retry loops, ``ui.py``'s direct dispatch and
    # the contention-queue re-dispatch all end up in ``proxy_to_local``. The
    # gate therefore sits here, *before* any local resource is acquired (lease,
    # slot, counters), so it also covers the anonymous/non-explicit path that
    # acquires its record through ``_increment_local_active_queries`` rather
    # than through the lease choke point.
    #
    # Two refusals, both logged by the helper as ``routing_skip_local``:
    # - ``post_deadline_terminal``: this very request's local dispatch was
    #   already cancelled by ``prefill_deadline_exceeded`` — local is terminal
    #   for it, so the in-request re-dispatch that re-armed a fresh lease 147-150
    #   ms after the release (2026-10-26 10:39-10:47) cannot recur.
    # - ``prefill_thrash_cooldown``: the session's post-deadline window is armed
    #   for this prompt, so the chain falls to the next provider instead of
    #   burning the prefill again.
    #
    # The detour response is the same retryable 503 ``backend_error`` shape the
    # deadline path returns — deliberately **not** ``local_lease_active``/
    # ``no_slots_available``, which would make provider.py queue for a local slot
    # the gate is refusing to grant.
    _local_gate_refused, _local_gate_reason, _local_gate_remaining = (
        _local_dispatch_gate(
            srv,
            session_id,
            request=request,
            config=server_config,
            fingerprint=_client_prompt_fingerprint,
            entry="router_dispatch",
        )
    )
    if _local_gate_refused:
        # LP-0MWM0CPQN009SHJR: the gate refused local for this request.
        _note_dispatch_outcome(request, session_id, "refused", endpoint=endpoint)
        try:
            record_http_error(
                "v1/chat/completions", "5xx", _local_gate_reason
            )
        except Exception:
            pass
        return _build_backend_error_response(
            srv, path, session_id, session_created,
            is_delta_request, session_fallback_reason,
            # LP-0MVXSSYTN001TBW5 AC1: a thrash-gate refusal is a verdict on
            # *this* request/prompt (already terminal for local, or inside its
            # post-deadline window), never on local's health. Naming the reason
            # on the response (header + in-process marker) is what makes the
            # fallback loop defer this one 503 instead of quarantining the whole
            # local entry for every session for 60 s.
            local_dispatch_reason=_local_gate_reason,
        )

    # -------------------------------------------------------------------
    # Local dispatch gating — no-preemption lease check
    # Only applies to explicitly-provided sessions (X-Session-Id header).
    # Anonymous/auto-generated sessions are ephemeral and should not
    # acquire a persistent lease.
    # -------------------------------------------------------------------
    acquired = False
    if session_id and session_explicit:
        # LP-0MUCEFCAT005NFNN: cold-start admission control. The cold window
        # is armed by the lifecycle load paths (``note_model_loaded``) when a
        # model becomes ready, and lifts on the first completed prefill
        # (``mark_warm``). While cold, cap concurrent local dispatches so a
        # post-restart thundering-herd of large prefills cannot run at once.
        # Warm state returns the configured max unchanged (no added latency).
        local_max = _get_local_max_concurrent_queries(server_config)
        local_max = cold_start.effective_max_concurrent(server_config, local_max)
        backend_label = endpoint or "local"
        acquired, owner, active_count, retry_after = await _try_acquire_local_dispatch(
            srv,
            max_local=local_max,
            session_key=session_id,
            backend=backend_label,
            body_json=body_json if isinstance(body_json, dict) else None,
            model_name=model_name,
            # LP-0MVODJ3P6000AIUM AC1: the routing/admission decision's
            # pricing snapshot (stamped by provider before dispatch), stored
            # verbatim on the dispatch record so the post-acceptance eviction
            # event reports the numbers the admission model used.
            admission_evidence=getattr(request, "_local_admission_evidence", None),
            # LP-0MVSAMN14001DMTY AC2: defence in depth — the lease choke point
            # re-checks the same gates (the early return above already refused
            # a request that arrived with either gate armed).
            request=request,
        )
        if not acquired:
            # LP-0MWM0CPQN009SHJR: the local lease/occupancy gate refused this
            # dispatch (cold start or no slots) — the caller was not admitted
            # locally on this attempt. Recorded as a next-dispatch outcome so
            # an earlier abort of this session can be joined to it (AC1/AC2).
            _note_dispatch_outcome(
                request, session_id, "refused", endpoint=endpoint
            )
            _cold = cold_start.is_cold(server_config)
            # LP-0MVOJ6KAW004EBV0 AC2: a fairness yield is a deliberate
            # request-boundary hand-over to queued sessions, not a capacity
            # denial. Keep the local_lease_active routing signal (so the
            # provider queues/falls through) but log it under its own name and
            # skip the denial counter/diagnostic noise.
            _fairness_yield = (
                bool(getattr(request, "_local_fairness_yield", False))
                and not _cold
            )
            if _fairness_yield:
                srv.logger.info(
                    "local_dispatch_yield session=%s retry_after=%.0fs%s",
                    session_id if session_id else "unknown",
                    float(retry_after or 1.0),
                    turn_field(),
                )
            else:
                # AC2/AC3 (LP-0MW0KZTWC004HXQ5): a refusal must be diagnosable from
                # the log alone. The evidence snapshot names every input the gate
                # refuses on (record keys with active/expiry state, the active
                # counter, max_local, generating/prefill counts and the effective
                # prefill cap, plus llama-server's last known slot counts), and a
                # contradiction between the refusal and that view gets its own
                # ``local_occupancy_divergence`` line instead of being left for a
                # poll reader to spot. Both are additive suffixes: the
                # operator-facing prefix of the denial line is unchanged.
                _occupancy = await _local_dispatch_occupancy_evidence(
                    srv, max_local=local_max
                )
                srv.logger.info(
                    "local_dispatch_denied session=%s owner=%s active=%s cold_start=%s%s %s",
                    session_id if session_id else "unknown",
                    owner if owner else "none",
                    active_count,
                    _cold,
                    turn_field(),
                    _format_occupancy_evidence(_occupancy),
                )
                _divergence = _occupancy_divergence_reason(_occupancy)
                if _divergence:
                    # ``occupancy_unexplained`` is a bookkeeping defect (our
                    # numbers cannot reproduce the refusal) and is worth a
                    # WARNING; ``llama_reports_free_slots`` is an expected
                    # capacity-view disagreement (an idle-leased slot counts as
                    # free to llama while the prefill cap refuses), so it is
                    # logged at INFO beside the denial rather than flooding the
                    # WARNING stream that produced 2,633 denial lines in the
                    # observed window.
                    _log = (
                        srv.logger.warning
                        if _divergence == LOCAL_OCCUPANCY_DIVERGENCE_UNEXPLAINED
                        else srv.logger.info
                    )
                    _log(
                        "local_occupancy_divergence reason=%s session=%s owner=%s %s",
                        _divergence,
                        session_id if session_id else "unknown",
                        owner if owner else "none",
                        _format_occupancy_evidence(_occupancy),
                    )
                _record_backend_signal("local_dispatch_denied")

            if _cold:
                # Retryable deferral with a short, cold-specific Retry-After
                # so clients re-queue during the warmup rather than waiting
                # for the (potentially adaptive) lease timeout.
                _retry_after = cold_start.retry_after_seconds(server_config)
                payload = {
                    "error": {
                        "type": "server_busy",
                        "code": "cold_start",
                        "message": (
                            "Local backend is warming up after a restart; "
                            "retry shortly."
                        ),
                    },
                    "status": 503,
                    "retry_after": _retry_after,
                    "reason": "cold_start",
                    "local_owner_session_id": owner,
                }
                return JSONResponse(
                    status_code=503,
                    content=payload,
                    headers={
                        "Retry-After": str(_retry_after),
                        "Cache-Control": "no-store",
                    },
                )

            _lease_retry_after = max(1, int(retry_after))
            if _fairness_yield:
                _lease_message = (
                    "Local backend yielded to a queued session; retry."
                )
            else:
                _lease_message = (
                    f"Local backend busy. Owner session "
                    f"{(owner[:8] + '...') if owner else 'unknown'} "
                    f"holds the lease."
                )
            payload = {
                "error": {
                    "type": "server_busy",
                    "code": "no_slots_available",
                    "message": _lease_message,
                },
                "status": 503,
                "retry_after": _lease_retry_after,
                "reason": "local_lease_active",
                "local_owner_session_id": owner,
            }
            if _fairness_yield:
                payload["local_fairness_yield"] = True
            # LP-0MUCEFCV5006UKSZ: denied sessions must be able to honor
            # Retry-After — surface it as a header (not just the JSON body).
            return JSONResponse(
                status_code=503,
                content=payload,
                headers={
                    "Retry-After": str(_lease_retry_after),
                    "Cache-Control": "no-store",
                },
            )

    # Check slot availability — skipped when the dispatch lease was acquired
    # (the lease already gates concurrency to session_slot_pool_size; the
    # router /slots?model= check is redundant and can take 5-7s under load,
    # LP-0MTDGBRPU003Z7KU).
    _lease_held = bool(session_id and session_explicit) and acquired
    slot_response = await _check_slot_availability(
        srv, server_config, llama_port, slot_model_name, model_name, path,
        lease_held=_lease_held, endpoint=endpoint,

    )
    if slot_response is not None:
        # LP-0MWM0CPQN009SHJR: the slot-availability probe refused the dispatch.
        _note_dispatch_outcome(request, session_id, "refused", endpoint=endpoint)
        return slot_response

    # Mark active query
    await _increment_active_queries(srv)
    try:
        await _increment_per_model_query(srv, model_name)
    except Exception:
        srv.logger.warning("Failed to increment per-model query counter", exc_info=True)
    # Only increment local_active_queries if _try_acquire_local_dispatch did not
    # already do so (LP-0MR96QL8400022BW: double-increment bug). When the lease
    # check above ran (session_id and session_explicit), _try_acquire_local_dispatch
    # already incremented local_active_queries and created the dispatch record.
    if not (session_id and session_explicit):
        # Anonymous/non-explicit sessions: apply the adaptive lease timeout
        # for large prompts so the lease covers the prefill phase (which
        # produces no stream chunks to refresh it) instead of expiring after
        # the base 60s and being orphan-cleaned mid-prefill
        # (LP-0MSEHMMBK0062ZPI).
        await _increment_local_active_queries(
            srv,
            session_key=session_id,
            backend=endpoint or "local",
            body_json=body_json if isinstance(body_json, dict) else None,
            model_name=model_name,
            # LP-0MVODJ3P6000AIUM AC1: same admission-time snapshot for the
            # anonymous-session path (verbatim; never a recompute).
            admission_evidence=getattr(request, "_local_admission_evidence", None),
            # LP-0MW0TLPOR002TAFO: stamp this request with its credit token so
            # its cancellation/teardown release is scoped to its own credit.
            request=request,
        )

    # Token accounting
    tokens_sent = _estimate_tokens_sent(body, body_json, model_name)
    await _schedule_token_increment(key, tokens_sent)

    # Dispatch→first-byte capture (LP-0MTJET616005S7PN: prefill/audit latency).
    _dispatch_start = None
    _slot_acquired_ts = None
    try:
        _dispatch_start = time.monotonic()
    except Exception:
        pass
    # Idle-aware routing signal (LP-0MVGD9Z8Z0055Y5J): a dispatch is local
    # activity, so the idle clock restarts here.
    try:
        from proxy.local_activity import record_local_activity

        record_local_activity("dispatch")
    except Exception:
        pass
    # Capacity accounting (LP-0MVGDUVS6003T2IX): stamp the dispatch start so
    # the completion path can record the slot-busy interval.
    try:
        request._local_dispatch_started_at = _dispatch_start
    except Exception:
        pass
    # LP-0MWM0CPQN009SHJR: the dispatch is admitted locally — record it as the
    # caller's next-dispatch outcome. This fires for explicit and anonymous
    # sessions alike (both record-create paths are above). An abort of THIS
    # dispatch is logged separately by the eviction sink; an in-request retry
    # re-enters here and emits its own line, which is exactly the "next
    # attempt" the join needs.
    _note_dispatch_outcome(request, session_id, "accepted", endpoint=endpoint, prompt_fp=_prompt_fp)

    # Forward headers (strip hop-by-hop transport headers)
    headers = normalize_upstream_request_headers(request.headers)

    from proxy.session import _resolve_log_path
    llama_log_path = _resolve_log_path("llama")
    try:
        llama_log_offset = (
            llama_log_path.stat().st_size
            if llama_log_path.exists()
            else 0
        )
    except Exception:
        llama_log_offset = 0

    is_streaming = body_json.get("stream", False)
    # LP-0MUCEFCV5006UKSZ: stable hash of the message list so a client retry
    # of the same prompt can be detected while the original is in flight.
    _dedup_hash = _request_dedup_hash(body_json if isinstance(body_json, dict) else None)

    # Compute request timeout (adaptive if enabled)
    request_timeout = _compute_request_timeout(server_config, body_json)
    # Contention-queue wait subtracts from the client-visible adaptive
    # timeout budget (Q2=a, LP-0MSORQVK50012Q4D): total (wait + serve) stays
    # within llama_adaptive_timeout_* so clients never see queue wait + serve
    # exceed the adaptive envelope. provider.py sets this attribute when a
    # queued request wins a slot.
    _queue_wait = float(getattr(request, "_contention_queue_wait_seconds", 0.0) or 0.0)
    if _queue_wait > 0:
        request_timeout = _apply_queue_wait_to_timeout(request_timeout, _queue_wait)

    if is_streaming:
        session_guard = session_single_flight_coordinator.acquire(
            session_id,
            single_flight_mode,
            single_flight_max_queue_depth,
            queue_timeout_seconds=single_flight_queue_timeout,
            request_hash=_dedup_hash,
        )
        slot_guard = slot_lock_coordinator.acquire(slot_id)
        try:
            async with session_guard:
                async with slot_guard:
                    # Queue-wait split (LP-0MV6CFMU9005WU2E): the moment the
                    # slot lock is held marks the end of the single-slot queue
                    # wait; ``queue_wait_ms`` = this minus ``_dispatch_start``
                    # so the warm-cache first-byte metric excludes contention.
                    try:
                        _slot_acquired_ts = time.monotonic()
                    except Exception:
                        pass
                    if slot_enabled:
                        restored = await _restore_slot_snapshot(
                            llama_port,
                            slot_id,
                            slot_filename,
                            slot_timeout,
                            model=slot_model_payload,
                            endpoint=endpoint,
                            session_id=session_id,
                            server_config=server_config,
                            body_json=body_json,
                        )

                        if restored:
                            srv.logger.info(
                                "slot_restore success session=%s slot=%s",
                                session_id[:8] if session_id else "unknown",
                                slot_id,
                            )
                    slot_save_allowed = slot_enabled

                    client = httpx.AsyncClient(timeout=request_timeout)

                    async def _open_stream_once():
                        stream_cm = client.stream(
                            request.method,
                            target_url,
                            headers=headers,
                            content=_upstream_body(),
                        )
                        stream_resp = await stream_cm.__aenter__()
                        # Slot pin rejected upstream? Fail open once, unpinned
                        # (LP-0MXHNBJYD008YTRO AC4): the error body is tiny and
                        # only read for a client-error status.
                        if (
                            _dispatch_slot_pin is not None
                            and _dispatch_slot_pin.can_degrade()
                            and stream_resp.status_code
                            in _slot_pin.SLOT_REJECTION_STATUSES
                        ):
                            try:
                                _rejection_body = await stream_resp.aread()
                            except Exception:
                                _rejection_body = b""
                            await _note_slot_pin_rejection(
                                stream_resp.status_code, _rejection_body
                            )
                            if _dispatch_slot_pin.degraded:
                                try:
                                    await stream_cm.__aexit__(None, None, None)
                                except Exception:
                                    pass
                                stream_cm = client.stream(
                                    request.method,
                                    target_url,
                                    headers=headers,
                                    content=_upstream_body(),
                                )
                                stream_resp = await stream_cm.__aenter__()
                        return stream_cm, stream_resp

                    # Enter the stream with bounded retries on transient backend failures.
                    # LP-0MUCEFB8E003YVFF: bound the first-byte wait by
                    # ``local_dispatch_first_byte_timeout_seconds`` so a local request
                    # that never reaches first byte is aborted server-side (lease
                    # released by the cleanup path) and the client receives a
                    # retryable 503 instead of hanging indefinitely. The default 840 s
                    # sits strictly below the client's 900 s queue-timeout deadline; the
                    # lifetime wedge bound stays ``local_dispatch_max_prefill_seconds``
                    # (LP-0MV6BR3HI00957PF).
                    # LP-0MUCEFC0T009V7ZY: while awaiting the first byte, poll
                    # prefill progress concurrently so progress is observable
                    # before the SSE headers arrive (previously the poll sat
                    # after ``stream_cm.__aenter__`` and never ran during a real
                    # prefill).
                    _first_byte_ceiling = _get_first_byte_timeout_seconds(srv, request)
                    _first_byte_poll_seconds = float(
                        server_config.get(
                            "local_dispatch_lease_prefill_poll_seconds", 10
                        )
                        or 10
                    )
                    _first_byte_warn_seconds = float(
                        server_config.get(
                            "local_dispatch_prefill_observability_warn_seconds", 30
                        )
                        or 30
                    )
                    # AC1 (LP-0MVRMI5HK00558TB): the upstream stream context
                    # manager is the only handle that can actually cancel this
                    # dispatch on llama-server. Bind it to ``cm`` *before* the
                    # first-byte wait so the deadline handler below can close
                    # it even when the monitor raised (a partially entered
                    # stream is closed best-effort by ``_close_stream_cm``).
                    cm = None
                    try:
                        cm, response = await _await_first_byte_with_prefill_monitor(
                            srv,
                            _call_with_backend_retries(
                                _open_stream_once,
                                path=path,
                                stream=True,
                            ),
                            timeout=_first_byte_ceiling,
                            poll_seconds=_first_byte_poll_seconds,
                            warn_seconds=_first_byte_warn_seconds,
                            session_id=session_id if session_explicit else None,
                            endpoint=endpoint,
                            llama_port=llama_port,
                            model_name=model_name,
                            slot_id=slot_id,
                            # LP-0MVLFVY6K003VYEL: pre-first-byte disconnect
                            # detection + release (the in-loop check only runs
                            # once chunks flow, which a prefill never emits).
                            request=request,
                            dispatch_session_id=session_id,
                        )
                        # LP-0MVKUKFHH005UDWL AC3: a successful local first
                        # byte clears the session's post-deadline cooldown —
                        # this dispatch just proved prefill works again, so
                        # the next request may route local without waiting
                        # out the window. LP-0MVQITN6P008DPLB: only when the
                        # dispatch is comparable in size to the prompt that
                        # armed the window — a small warm success says nothing
                        # about the large prompt the deadline just cancelled.
                        # LP-0MVT2KSXY002O75C: scoped to the prompt that just
                        # succeeded, so a comparable success on prompt P never
                        # releases a window armed by a different prompt Q.
                        _clear_prefill_thrash_cooldown(
                            session_id,
                            tokens=_estimated_tokens,
                            config=server_config,
                            fingerprint=_client_prompt_fingerprint,
                        )
                        srv.backend_ready = True
                        # LP-0MUGQHPJ50046LV8: pin the stream context manager
                        # on the dispatch record so the watchdog can cancel the
                        # upstream request when releasing a wedged dispatch.
                        try:
                            _record_key = _dispatch_lease_key(
                                endpoint, session_id
                            )
                            async with srv.local_dispatch_records_lock:
                                if _record_key in srv.local_dispatch_records:
                                    srv.local_dispatch_records[_record_key]["stream_cm"] = cm
                                    # NOTE (LP-0MVR7IN0O000DPXN): the
                                    # ``first_byte_seen`` flag is NOT set here
                                    # any more. With ``return_progress``
                                    # injected (F2) the SSE headers arrive at
                                    # prefill START, so this point no longer
                                    # proves a byte was served — marking it
                                    # would hide a later measured-deficit or
                                    # deadline eviction (AC6). It is marked
                                    # when the first client-visible data chunk
                                    # is actually forwarded below.
                        except Exception:
                            pass
                        # ── Measured cache-deficit early abort (LP-0MVR7IN0O000DPXN) ──
                        # Option D's abort must be decided BEFORE this handler commits
                        # the response: once SSE headers reach the client a local
                        # dispatch can no longer fall through to a remote provider, so
                        # the abort would be a hard client-visible cut instead of the
                        # deadline's detour (AC3). The peek consumes raw upstream
                        # chunks (replayed by ``stream_generator`` in order, so the
                        # client-visible stream is byte-identical) until the first
                        # ``prompt_progress`` measurement decides, or the first
                        # client-visible event arrives.
                        #
                        # Fail-open (AC5): any peek problem (exception, no progress,
                        # unreadable measurement) simply hands the already-read bytes
                        # plus the same iterator to the normal loop, which is then
                        # exactly the pre-change behaviour.
                        #
                        # The peek keeps its OWN reframer and the loop always
                        # builds a fresh one: the peek's raw reads are replayed
                        # through that fresh reframer in order, so the two never
                        # share a partial-event buffer (a shared buffer double-
                        # fed the bytes and corrupted a chunk that carried a
                        # complete event plus the start of the next one —
                        # LP-0MVR7IXAI002QXXD).
                        _prefetched_chunks: list[bytes] = []
                        _prefetched_aiter = None
                        _prefetch_error = None
                        # Latest ``prompt_progress`` observation of this dispatch
                        # (LP-0MWGAEBWJ00334W2): refreshed on every progress
                        # event so the abandonment cold sample still has it when
                        # the prefill deadline cancels the peek.
                        _prefetched_latest: list = []
                        if (
                            _prompt_progress_capture_enabled
                            and _measured_abort_settings is not None
                        ):
                            _peek_bound_is_deadline = True
                            try:
                                _peek_reframer = SSEEventReframer()
                                _prefetched_aiter = response.aiter_bytes().__aiter__()
                                # The prefill deadline (and the wedge ceiling it
                                # tightens) still bounds the pre-first-byte wait: with
                                # ``return_progress`` the headers arrive at prefill
                                # start, so this peek — not the first-byte monitor — is
                                # where that bound now applies.
                                _prefetch_timeout = _get_first_byte_timeout_seconds(srv, request)
                                if isinstance(_dispatch_start, float):
                                    _peek_elapsed = max(
                                        0.0, time.monotonic() - _dispatch_start
                                    )
                                    if _prefetch_timeout > 0:
                                        _prefetch_timeout -= _peek_elapsed
                                        if _prefetch_timeout <= 0:
                                            # The ceiling already expired: run the
                                            # deadline detour instead of an
                                            # unbounded peek.
                                            raise TimeoutError()
                                    # The stream loop's runtime budget bounds the
                                    # peek too: a completely hung upstream must keep
                                    # today's heartbeats + synthesised termination
                                    # instead of waiting out the (longer) prefill
                                    # ceiling and returning a 503.
                                    try:
                                        _peek_runtime_budget = float(
                                            server_config.get(
                                                "session_guardrail_max_runtime_seconds",
                                                1800,
                                            )
                                            or 1800
                                        )
                                    except (TypeError, ValueError):
                                        _peek_runtime_budget = 1800.0
                                    _peek_remaining_runtime = (
                                        _peek_runtime_budget - _peek_elapsed
                                    )
                                    if _peek_remaining_runtime <= 0:
                                        # The runtime budget is already spent before
                                        # the peek could start (the pre-peek path was
                                        # slowed past the whole budget, e.g. by host
                                        # load). Fail open to the stream loop NOW:
                                        # the loop applies its own budget and
                                        # heartbeats, whereas leaving the peek
                                        # bounded only by the much longer first-byte
                                        # ceiling turns a hung upstream into an
                                        # 840 s wait followed by a 503 detour instead
                                        # of the budget's heartbeats + synthesised
                                        # termination (LP-0MX3AVZUO006K20G).
                                        _peek_bound_is_deadline = False
                                        raise TimeoutError()
                                    if _prefetch_timeout <= 0 or (
                                        0 < _peek_remaining_runtime < _prefetch_timeout
                                    ):
                                        _prefetch_timeout = _peek_remaining_runtime
                                        _peek_bound_is_deadline = False
                                # Keep the pre-first-byte monitor's duties while
                                # peeking (LP-0MVR7IXAI002QXXD): with
                                # ``return_progress`` the headers arrive at prefill
                                # start, so without this the dispatch lease is no
                                # longer extended and a client that dies mid-peek is
                                # no longer detected.
                                _prefetch = await _await_first_byte_with_prefill_monitor(
                                    srv,
                                    _prefetch_measured_cache_abort(
                                        _prefetched_aiter,
                                        _peek_reframer,
                                        settings=_measured_abort_settings,
                                        priced_new_tokens=_priced_new_tokens,
                                        # The monitor owns the bound.
                                        timeout=0,
                                        # Keep every raw read even if the
                                        # monitor cancels the peek.
                                        chunks_sink=_prefetched_chunks,
                                        # ...and the latest progress observation,
                                        # for the abandonment cold sample.
                                        latest_sink=_prefetched_latest,
                                    ),
                                    timeout=_prefetch_timeout,
                                    poll_seconds=_first_byte_poll_seconds,
                                    warn_seconds=_first_byte_warn_seconds,
                                    session_id=(
                                        session_id if session_explicit else None
                                    ),
                                    endpoint=endpoint,
                                    llama_port=llama_port,
                                    model_name=model_name,
                                    slot_id=slot_id,
                                    request=request,
                                    dispatch_session_id=session_id,
                                )
                                _prefetch_error = _prefetch.error
                                # A connection error the peek *captured* (rather
                                # than raised) used to be replayed into the stream
                                # loop, ending the turn with `tokens=missing`
                                # (LP-0MXP2NSSP004ELU0). With nothing buffered,
                                # detour now — the outer handler returns the
                                # retryable 503 and the chain serves the request
                                # elsewhere.
                                if _peek_failure_is_detour(
                                    _prefetch_error, _prefetched_chunks
                                ):
                                    raise _prefetch_error
                                if _prefetch.abort:
                                    raise MeasuredCacheAbortDetourError(
                                        _prefetch.decision, _prefetch.measured
                                    )
                                # ── Benefit gate declined (LP-0MVWDZ22I005A26B) ──
                                # The gate priced the measured deficit inside the
                                # request's own prefill-deadline budget, so the
                                # dispatch keeps running. Report the gate's own
                                # evidence (``measured_eta_s`` / ``budget_s`` /
                                # ``detail``) on the same ``measured_cache_abort``
                                # line the abort uses, so an operator can see why
                                # the deficit was tolerated (parent AC5). Nothing
                                # else changes: no release, no detour, no
                                # cooldown (the arming site is inside the abort
                                # branch below and is never reached).
                                _continue_decision = _prefetch.decision
                                if (
                                    _continue_decision is not None
                                    and _continue_decision.detail
                                    == DETAIL_WITHIN_ETA_BUDGET
                                ):
                                    _continue_eta_s = (
                                        _continue_decision.measured_eta_s
                                    )
                                    _continue_budget_s = _continue_decision.budget_s
                                    try:
                                        srv.logger.warning(
                                            "measured_cache_abort session=%s "
                                            "model=%s detail=%s total=%s "
                                            "cache=%s measured_new_tokens=%s "
                                            "priced_new_tokens=%s "
                                            "deficit_ratio=%s bound_tokens=%s "
                                            "measured_eta_s=%s budget_s=%s %s "
                                            "→ measured deficit fits the "
                                            "prefill budget, continuing local "
                                            "dispatch",
                                            session_id or "unknown",
                                            model_name or "unknown",
                                            _continue_decision.detail,
                                            _prefetch.measured.total
                                            if _prefetch.measured is not None
                                            else "unknown",
                                            _prefetch.measured.cache
                                            if _prefetch.measured is not None
                                            else "unknown",
                                            _continue_decision.measured_new_tokens,
                                            _continue_decision.priced_new_tokens,
                                            _continue_decision.deficit_ratio,
                                            _continue_decision.bound_tokens,
                                            _format_abort_seconds(
                                                _continue_eta_s
                                            ),
                                            _format_abort_seconds(
                                                _continue_budget_s
                                            ),
                                            # The credit the guard actually
                                            # priced (LP-0MXNW7LT6006YC2Q /
                                            # LP-0MXNZCOIU007W873): the
                                            # continuing variant is the one that
                                            # fires in practice, so without the
                                            # field the abort join still read the
                                            # ladder's verdict.
                                            _abort_priced_basis(
                                                _prefetch.measured,
                                                _continue_decision,
                                            ),
                                        )
                                    except Exception:
                                        pass
                            except MeasuredCacheAbortDetourError:
                                raise
                            except TimeoutError:
                                if _peek_bound_is_deadline:
                                    # The deadline expired while peeking: run
                                    # TODAY'S deadline detour (release +
                                    # retryable 503) rather than losing the bound
                                    # to the early-abort feature.
                                    raise
                                # Runtime budget exhausted while peeking (a
                                # completely hung upstream): fail open. The
                                # consumed reads are replayed and the stream loop
                                # applies its own heartbeat + termination path.
                                _prefetch_error = None
                            except _PEEK_CONNECTION_ERRORS as _peek_conn_exc:
                                # A dead connection before the first byte is a
                                # detour, not an unanswered turn
                                # (LP-0MX5CN15F003KJUR AC2). The fail-open below
                                # swallows the error and lets the stream loop hit
                                # the same dead socket, which ends the response in
                                # a terminal `finish_reason=error` with no tokens.
                                # Re-raising hands it to the outer handler, which
                                # releases the dispatch and returns the retryable
                                # 503 the provider chain already knows how to
                                # detour on (the same shape as the deadline path).
                                # Nothing has been yielded to the client at this
                                # point, so no duplicate output is possible.
                                raise
                            except Exception:
                                # Fail-open (AC5): keep every byte already read.
                                _prefetch_error = None

                        restore_signal_detected = _has_explicit_restore_signal(
                            dict(response.headers), None
                        )
                        if session_id and not restore_signal_detected:
                            restore_signal_detected = (
                                _detect_restore_signal_from_llama_log(
                                    session_id
                                )
                            )
                    except ClientDisconnectedDuringPrefillError:
                        # LP-0MVLFVY6K003VYEL: the client died while the
                        # dispatch was prefilling. The monitor already logged
                        # ``client_disconnect_during_prefill``, released the
                        # dispatch record, the ``local_prefill_in_flight``
                        # marker, the slot assignment and the upstream
                        # first-byte wait (``lease_released ...
                        # reason=client_disconnect``); finish the per-request
                        # accounting and stop — there is no client left to
                        # read a response, and the backend itself is healthy
                        # (do NOT mark it not ready, which would cool the
                        # local provider down).
                        try:
                            await _cleanup_after_request(
                                srv, session_id,
                                disconnected=True,
                                # Counters are decremented here (the only
                                # owner of the per-request decrements); the
                                # disconnect release removed the record and
                                # marker already, so this is a no-op for them.
                                decrement_local=True,
                                session_explicit=session_explicit,
                                model_name=model_name,
                                request=request,
                                backend=endpoint,
                            )
                        except Exception:
                            pass
                        try:
                            await client.aclose()
                        except Exception:
                            pass
                        return Response(status_code=499, content=b"")
                    except asyncio.CancelledError:
                        # LP-0MVLFVY6K003VYEL: the disconnect reaper cancels
                        # the in-flight request task when the client drops
                        # the connection. Pre-fix that cancellation skipped
                        # the whole cleanup (no chunk loop had started), so
                        # the dispatch record and marker outlived the client.
                        # The reaper records its confirmed verdict on the ASGI
                        # scope before cancelling; release synchronously (no
                        # ``await`` that a second cancel could skip) and
                        # schedule the counter cleanup as a detached task, then
                        # let the cancellation propagate.
                        #
                        # LP-0MVWF78QK0060TZH AC1/AC2 (row 4 of the AC2 audit):
                        # the release used to be conditional on that verdict, so
                        # any other cancellation (client-stall guard, a
                        # supervisor/queue cancellation, a cancel that raced the
                        # reaper's verdict) skipped it and leaked the record
                        # *and* its ``local_active_queries`` credit. A cancelled
                        # request has no owner left to release them, so the
                        # cancellation itself must — unconditionally. The
                        # exactly-once claim in ``_cleanup_after_request`` keeps
                        # this safe when a verdict *was* recorded (the reaper's
                        # own release has already consumed the record).
                        _release_client_disconnect_dispatch(
                            srv, session_id, endpoint=endpoint,
                            request=request,
                        )
                        _spawn_detached_release(
                            _cleanup_after_request(
                                srv, session_id,
                                disconnected=True,
                                decrement_local=True,
                                session_explicit=session_explicit,
                                model_name=model_name,
                                request=request,
                                backend=endpoint,
                            )
                        )
                        raise
                    except MeasuredCacheAbortDetourError as _abort_exc:
                        # ── Option D early release (LP-0MVR7IN0O000DPXN) ──
                        # The measured ``prompt_progress`` proved this dispatch is
                        # re-prefilling far more than admission priced. Release
                        # the accepted dispatch NOW (seconds, not the 120 s
                        # deadline), log ``local_eviction_after_acceptance
                        # reason=measured_cache_deficit`` with the measured
                        # evidence, and return the same retryable 503 the
                        # deadline returns so the provider chain detours to a
                        # remote provider (AC1/AC3/AC6).
                        _abort_measured = _abort_exc.measured
                        _abort_decision = _abort_exc.decision
                        try:
                            _abort_elapsed = (
                                max(0.0, time.monotonic() - _dispatch_start)
                                if isinstance(_dispatch_start, float)
                                else 0.0
                            )
                        except Exception:
                            _abort_elapsed = 0.0
                        # The measurement itself stays attributable exactly as
                        # on a served dispatch (F2 AC6) — the aborted dispatch
                        # never reaches the stream loop that would log it.
                        _log_measured_prefill(
                            srv, session_id, model_name, _abort_measured
                        )
                        await _stamp_measured_prefill_record(
                            srv, endpoint, session_id, _abort_measured
                        )
                        # LP-0MW81DS4W008DKDV: the aborted dispatch never
                        # reaches the stream loop's capture, so its measured
                        # divergence is fed back here — the same measurement
                        # corrects the session's pricing model for the next
                        # turn.
                        try:
                            if _abort_measured is not None:
                                from proxy.provider import (
                                    record_measured_divergence,
                                )

                                record_measured_divergence(
                                    model_name,
                                    session_id,
                                    _abort_measured.total,
                                    _abort_measured.cache,
                                    server_config,
                                    priced_new_tokens=_priced_new_tokens,
                                )
                        except Exception:
                            pass
                        try:
                            srv.logger.warning(
                                "measured_cache_abort session=%s model=%s "
                                "reason=%s detail=%s total=%s cache=%s "
                                "measured_new_tokens=%s priced_new_tokens=%s "
                                "deficit_ratio=%s bound_tokens=%s "
                                "measured_eta_s=%s budget_s=%s "
                                "elapsed_s=%.1f %s → cancelling local dispatch "
                                "early and detouring to the next provider",
                                session_id or "unknown",
                                model_name or "unknown",
                                MEASURED_CACHE_DEFICIT_REASON,
                                _abort_decision.detail,
                                _abort_measured.total
                                if _abort_measured is not None else "unknown",
                                _abort_measured.cache
                                if _abort_measured is not None else "unknown",
                                _abort_decision.measured_new_tokens,
                                _abort_decision.priced_new_tokens,
                                _abort_decision.deficit_ratio,
                                _abort_decision.bound_tokens,
                                _format_abort_seconds(
                                    _abort_decision.measured_eta_s
                                ),
                                _format_abort_seconds(_abort_decision.budget_s),
                                _abort_elapsed,
                                # The credit the GUARD actually priced
                                # (LP-0MXNW7LT6006YC2Q): a join on the ladder
                                # source cannot tell "the router saw a prefix"
                                # from "the guard priced one", and after the
                                # recorded_prefix revert those differ.
                                _abort_priced_basis(
                                    _abort_measured, _abort_decision
                                ),
                            )
                        except Exception:
                            pass
                        # Cooldown machinery (AC7): the dispatch just proved
                        # local cannot serve this prompt in time, so arm the
                        # same window the deadline arms — the next request must
                        # not re-prefill the identical prompt. LP-0MVT2KSXY002O75C:
                        # the window is scoped to this prompt's fingerprint, so
                        # only that prompt is refused (an unrelated, usually
                        # smaller prompt from the same session is admitted).
                        try:
                            _abort_cooldown_deadline = _record_prefill_thrash_cooldown(
                                session_id,
                                server_config,
                                tokens=_estimated_tokens,
                                fingerprint=_client_prompt_fingerprint,
                                reason=MEASURED_CACHE_DEFICIT_REASON,
                            )
                            if _abort_cooldown_deadline > 0:
                                srv.logger.info(
                                    "prefill_thrash_cooldown_started "
                                    "session=%s cooldown_s=%.0f",
                                    session_id if session_id else "unknown",
                                    _get_prefill_thrash_cooldown_seconds(
                                        server_config
                                    ),
                                )
                        except Exception:
                            pass
                        # Release the lease/marker/counters exactly like the
                        # deadline path (AC7) and close the upstream stream.
                        # LP-0MVSAMN14001DMTY AC2: the same measured deficit is
                        # terminal for local inside this request, for the same
                        # reason the deadline detour is.
                        _mark_local_dispatch_terminal(request)
                        try:
                            # LP-0MVUVHAQP001IRKK: forward the pinned slot
                            # identity and the live upstream stream, exactly as
                            # the deadline twin does, so this earliest-abort
                            # path cancels the backend task and annotates the
                            # abandoned slot instead of relying on a
                            # post-free session lookup.
                            await _release_measured_cache_abort_dispatch(
                                srv,
                                session_id,
                                endpoint=endpoint,
                                request=request,
                                measured=_abort_measured,
                                priced_new_tokens=_priced_new_tokens,
                                abandoned_slot_id=slot_id,
                                upstream_stream_cm=cm,
                            )
                        except Exception:
                            pass
                        _abort_cleanup_timeout = server_config.get(
                            "disconnect_cleanup_timeout", 5.0
                        )
                        try:
                            await asyncio.wait_for(
                                cm.__aexit__(None, None, None),
                                timeout=_abort_cleanup_timeout,
                            )
                        except Exception:
                            pass
                        try:
                            await asyncio.wait_for(
                                client.aclose(), timeout=_abort_cleanup_timeout
                            )
                        except Exception:
                            pass
                        await _cleanup_after_request(
                            srv, session_id,
                            decrement_local=True,
                            session_explicit=session_explicit,
                            request=request,
                            backend=endpoint,
                        )
                        return _build_backend_error_response(
                            srv, path, session_id, session_created,
                            is_delta_request, session_fallback_reason,
                            # LP-0MVWFKESK0005G61 AC1b: name the reason on the
                            # response (header + in-process marker) so the
                            # fallback loop defers *this* 503 instead of
                            # quarantining the whole local entry for every
                            # session. The abort is a verdict on the prompt, not
                            # on local's health.
                            local_dispatch_reason=MEASURED_CACHE_DEFICIT_REASON,
                        )
                    except Exception as _exc:
                        # LP-0MXBBYHQJ004P07H: a watchdog prefill abort that
                        # killed the upstream stream before any client-visible
                        # content is the same retryable detour as the deadline
                        # and connection-error detours — a proxy policy
                        # decision, not a llama-server fault. Mark local
                        # terminal for this request and do not blame the
                        # backend (``backend_ready`` stays True).
                        _watchdog_abort_reason = None
                        try:
                            _watchdog_abort_reason = (
                                _watchdog_prefill_abort_reason(
                                    srv,
                                    session_id,
                                    endpoint=endpoint,
                                    slot_id=slot_id,
                                )
                            )
                        except Exception:
                            _watchdog_abort_reason = None
                        if _watchdog_abort_reason:
                            _mark_local_dispatch_terminal(request)
                            try:
                                srv.logger.warning(
                                    "local_stream_pre_content_detour session=%s "
                                    "provider=local model=%s reason=%s error=%s%s "
                                    "→ nothing was yielded; detouring to the next "
                                    "provider",
                                    session_id or "unknown",
                                    model_name,
                                    _watchdog_abort_reason,
                                    type(_exc).__name__,
                                    turn_field(),
                                )
                            except Exception:
                                pass
                        # LP-0MUCEFB8E003YVFF: distinct, observable log line
                        # when the first-byte ceiling aborts a stuck prefill.
                        # LP-0MVIQ0G2M0006QF6: when the (tighter) prefill
                        # deadline is what fired, log it as the safety detour
                        # so the automatics are attributable.
                        _prefill_deadline_fired = False
                        if isinstance(_exc, asyncio.TimeoutError):
                            try:
                                _prefill_deadline = _get_prefill_deadline_seconds(srv, request)
                                if (
                                    _prefill_deadline > 0
                                    and _first_byte_ceiling <= _prefill_deadline
                                ):
                                    _prefill_deadline_fired = True
                                    srv.logger.warning(
                                        "prefill_deadline_exceeded session=%s "
                                        "deadline=%.0fs → cancelling local "
                                        "dispatch and detouring to the next "
                                        "provider",
                                        session_id if session_id else "unknown",
                                        _prefill_deadline,
                                    )
                                    # LP-0MVKUKFHH005UDWL: the deadline just
                                    # proved this session cannot get a first
                                    # byte inside the window — re-dispatching
                                    # the identical prompt would burn the
                                    # whole prefill again (the incident's 41
                                    # local POSTs). Arm the session cooldown
                                    # so the next request from this session
                                    # skips local (provider.py) until it
                                    # expires or a comparable successful
                                    # first byte clears it (LP-0MVQITN6P008DPLB:
                                    # record the failing prompt size so a much
                                    # smaller success cannot release it).
                                    # LP-0MVT2KSXY002O75C: keyed by the
                                    # prompt fingerprint (fail-open to the
                                    # session-wide window when the payload
                                    # cannot be fingerprinted), so the veto
                                    # covers only the prompt that failed.
                                    _prefill_cooldown_deadline = (
                                        _record_prefill_thrash_cooldown(
                                            session_id,
                                            server_config,
                                            tokens=_estimated_tokens,
                                            fingerprint=_prefill_thrash_fingerprint(
                                                body_json
                                            ),
                                            reason=LOCAL_ROUTE_REASON_PREFILL_THRASH,
                                        )
                                    )
                                    if _prefill_cooldown_deadline > 0:
                                        srv.logger.info(
                                            "prefill_thrash_cooldown_started "
                                            "session=%s cooldown_s=%.0f",
                                            session_id if session_id else "unknown",
                                            _get_prefill_thrash_cooldown_seconds(
                                                server_config
                                            ),
                                        )
                                else:
                                    srv.logger.warning(
                                        "dispatch_first_byte_timeout session=%s "
                                        "ceiling=%.0fs%s",
                                        session_id if session_id else "unknown",
                                        _first_byte_ceiling,
                                        turn_field(),
                                    )
                            except Exception:
                                pass
                        # LP-0MVKUKFSO008GI6O AC1: a local dispatch cancelled
                        # by the prefill deadline never produced a first byte,
                        # so its lease and in-flight marker must be released
                        # now — not retained as an inactive record with a
                        # future ``expires_at`` (the 2026-10-23 ~4 h wedge).
                        # AC1 (LP-0MVRMI5HK00558TB): the deadline used to leave
                        # the upstream prefill running (only ``client.aclose()``
                        # reached llama-server, which acts on it only at its
                        # next write), so 332 dispatches a night became ghosts.
                        # Hand the captured upstream stream and the dispatched
                        # slot to the release so the real task is cancelled and
                        # the slot is recorded as abandoned for the status
                        # annotation.
                        # LP-0MWGAEBWJ00334W2: a prefill the deadline (or the
                        # max-prefill ceiling) abandons is the ONLY evidence the
                        # cold calibration window can get for the buckets that
                        # carry large cold prompts — it never emits a first byte,
                        # so the first-byte sample site below can never see it.
                        # Record one cold sample from the latest progress the
                        # peek observed (tokens actually prefilled against the
                        # dispatch's own measured elapsed). Fail-open: no
                        # observation, the rollback key off, or any problem
                        # simply records nothing.
                        if isinstance(_exc, asyncio.TimeoutError):
                            try:
                                _record_abandoned_prefill_cold_sample(
                                    srv,
                                    model_name,
                                    _prefetched_latest
                                    if "_prefetched_latest" in locals()
                                    else None,
                                    server_config,
                                    session_id=session_id,
                                )
                            except Exception:
                                pass
                        if _prefill_deadline_fired:
                            # LP-0MVSAMN14001DMTY AC2: the deadline detour is
                            # TERMINAL for local inside this request. Marking
                            # the request object (not the session) is what makes
                            # the 2026-10-26 re-dispatch impossible: the retry
                            # loops re-enter ``proxy_to_local`` with the *same*
                            # ``Request``, and the dispatch gate refuses it
                            # (``routing_skip_local reason=post_deadline_terminal``)
                            # instead of arming a fresh lease 147-150 ms after the
                            # release below. A concurrent request from the same
                            # session has its own ``Request`` object and is
                            # covered by the session-wide cooldown instead.
                            _mark_local_dispatch_terminal(request)
                            try:
                                await _release_prefill_deadline_dispatch(
                                    srv,
                                    session_id,
                                    endpoint=endpoint,
                                    # LP-0MVYZEYZY003IQAH: scope the release to
                                    # this turn's dispatch, so a newer turn
                                    # that already re-acquired the session
                                    # record is not deleted by a late release.
                                    request=request,
                                    abandoned_slot_id=slot_id,
                                    upstream_stream_cm=cm,
                                )
                            except Exception:
                                pass
                            cm = None
                        if isinstance(_exc, _PEEK_CONNECTION_ERRORS):
                            # LP-0MXP2NSSP004ELU0: the peek connection-error
                            # detour is terminal for local inside this request
                            # too (the same marking the deadline detour uses),
                            # so an in-request retry cannot re-dispatch local.
                            _mark_local_dispatch_terminal(request)
                        if not _watchdog_abort_reason:
                            # LP-0MXBBYHQJ004P07H: a watchdog prefill abort is
                            # not evidence that llama-server is unhealthy.
                            srv.backend_ready = False
                        await _cleanup_after_request(
                            srv, session_id,
                            decrement_local=True,
                            session_explicit=session_explicit,
                            request=request,
                            backend=endpoint,
                        )
                        try:
                            await client.aclose()
                        except Exception:
                            pass
                        # Self-healing became active during streaming — record 5xx with reason "self_healing"
                        if _is_self_healing_active():
                            record_http_error(
                                "v1/chat/completions", "5xx", "self_healing"
                            )
                            return _self_healing_response(path)
                        # Backend connection/read error — record 5xx with reason "backend_error"
                        record_http_error(
                            "v1/chat/completions", "5xx", "backend_error"
                        )
                        return _build_backend_error_response(
                            srv, path, session_id, session_created,
                            is_delta_request, session_fallback_reason,
                            # LP-0MXQ2WV9U0064JR1: a watchdog prefill abort is
                            # terminal for this request/turn, so name it with
                            # the distinct marker — the provider chain then
                            # classifies the detour as a non-quarantining
                            # deferral and its local retry loops stop instead
                            # of re-POSTing the same turn.
                            local_dispatch_reason=(
                                LOCAL_GATE_REASON_WATCHDOG_TERMINAL
                                if _watchdog_abort_reason
                                else None
                            ),
                        )
                    upstream_status = response.status_code
                    upstream_content_type = response.headers.get(
                        "content-type", ""
                    )

                    # Return buffered response for non-SSE upstream errors.
                    if upstream_status >= 400 or "text/event-stream" not in upstream_content_type.lower():
                        try:
                            body_bytes = await response.aread()
                        except Exception:
                            body_bytes = b""
                        try:
                            await cm.__aexit__(None, None, None)
                        except Exception:
                            pass
                        try:
                            await client.aclose()
                        except Exception:
                            pass

                        # Upstream returned 5xx — record 5xx with reason "upstream_error"
                        if upstream_status >= 500:
                            record_http_error(
                                "v1/chat/completions", "5xx", "upstream_error"
                            )

                        # A successful buffered reply to a streaming request
                        # still carries measured usage (LP-0MVMHNVKT003PRIK AC1).
                        if upstream_status < 400:
                            log_non_stream_usage(
                                body_bytes,
                                session_id=session_id,
                                model=model_name,
                                provider="local",
                            )

                        err_headers = _normalize_outgoing_headers(
                            dict(response.headers), buffered=True
                        )
                        err_headers.update(
                            _build_session_headers(
                                session_id, session_created,
                                is_delta_request, session_fallback_reason,
                            )
                        )
                        await _cleanup_after_request(
                            srv, session_id,
                            decrement_local=True,
                            session_explicit=session_explicit,
                            request=request,
                            backend=endpoint,
                        )
                        return Response(
                            content=body_bytes,
                            status_code=upstream_status,
                            headers=err_headers,
                        )

                    outgoing_headers = _normalize_outgoing_headers(
                        dict(response.headers), buffered=False
                    )
                    if "cache-control" not in {
                        k.lower()
                        for k in outgoing_headers.keys()
                    }:
                        outgoing_headers["Cache-Control"] = "no-cache"

                    outgoing_headers.update(
                        _build_session_headers(
                            session_id, session_created,
                            is_delta_request, session_fallback_reason,
                        )
                    )
                    # LP-0MR4ZIGDT004A3E1: Surface resolved provider/model for Pi extension
                    outgoing_headers["X-Resolved-Model"] = f"local/{model_name}"
                    # LP-0MTYGZ1DI0004QP8: Surface server-side compaction metadata
                    # so the Pi client can mirror the compacted dispatch base.
                    outgoing_headers.update(_build_compaction_headers(session_result))
                    media_type = response.headers.get(
                        "content-type", "text/event-stream"
                    )

                    guardrail_reason: str | None = None
                    guardrail_response_text = ""
                    completion_tokens_total = 0
                    stream_start = time.monotonic()
                    chunk_history: list[tuple[float, str]] = []
                    gc = _get_guardrail_config(server_config)
                    max_runtime_seconds = gc["max_runtime_seconds"]
                    # Compute adaptive guardrail budget when adaptive timeout is enabled
                    # (LP-0MRB9AZDJ00716OT).  Reuses the same adaptive timeout formula
                    # from lifecycle.py that is already used for the HTTP request timeout.
                    _adaptive_enabled = server_config.get(
                        "llama_adaptive_timeout_enabled", False
                    )
                    if _adaptive_enabled and isinstance(body_json, dict):
                        _adaptive_base = float(
                            server_config.get(
                                "llama_adaptive_timeout_base_seconds", 60
                            )
                        )
                        _adaptive_per_token = float(
                            server_config.get(
                                "llama_adaptive_timeout_per_token_seconds", 0.01
                            )
                        )
                        runtime_budget = _compute_adaptive_timeout(
                            body_json,
                            _adaptive_base,
                            _adaptive_per_token,
                            max_runtime_seconds,
                        )
                    else:
                        runtime_budget = float(max_runtime_seconds)
                    max_completion_tokens = gc["max_completion_tokens"]
                    repetition_min_pattern_chars = gc["repetition_min_pattern_chars"]
                    repetition_min_repeats = gc["repetition_min_repeats"]
                    invalidate_on_guardrail = gc["invalidate_on_guardrail"]
                    invalidate_on_repetition = gc["invalidate_on_repetition"]
                    max_token_rate = gc["max_token_rate"]
                    token_rate_window_seconds = gc["token_rate_window_seconds"]
                    stream_idle_timeout = float(
                        server_config.get("stream_idle_timeout_seconds", 120) or 120
                    )
                    stream_heartbeat_interval = float(
                        server_config.get("stream_heartbeat_interval_seconds", 10) or 10
                    )

                    async def stream_generator():
                        nonlocal guardrail_reason, guardrail_response_text, completion_tokens_total, slot_save_allowed, chunk_history
                        # Track assistant response for session history update
                        collected_content: list[str] = []
                        saw_done = False
                        saw_finish = False
                        # LP-0MWNHBFN6000GH2J: the dispatch's stream reaches its
                        # terminal chunk at most once; the per-request guard in
                        # ``_mark_local_dispatch_stream_finished`` makes a
                        # repeated detection a no-op too.
                        _stream_finished_marked = False
                        # Client disconnect detection (LP-0MQTHP828000JYM6)
                        disconnected = False
                        _disconnect_check_count = 0
                        # Re-frame upstream bytes to SSE event boundaries
                        # (LP-0MUOBUPBC002GYTL): only complete events reach the
                        # client; a trailing partial is dropped before the
                        # synthesised terminal events. The early-abort peek
                        # (LP-0MVR7IN0O000DPXN) hands over the raw reads it
                        # consumed; they are replayed first and re-framed here
                        # from a FRESH reframer, so a partial event is never
                        # double-fed (LP-0MVR7IXAI002QXXD).
                        _reframer = SSEEventReframer()

                        # LP-0MVR7DAFF006HBRX AC2: per-dispatch capture of the
                        # measured ``prompt_progress`` events. ``None`` when the
                        # feature is disabled, so the stream path is exactly
                        # the pre-change code.
                        _prompt_progress = (
                            PromptProgressCapture()
                            if _prompt_progress_capture_enabled
                            else None
                        )
                        # A progress event split across two upstream reads is
                        # still proxy-internal: this flag carries that state
                        # between chunks so a split read is never counted as
                        # client data (parent AC3: first-byte path unchanged).
                        _progress_fragment_open = False
                        # LP-0MXP2NSSP004ELU0: whether any chunk has been yielded
                        # to the consumer yet, and whether this unwound as a
                        # pre-content detour (skip session/slot persistence).
                        _yielded_any = False
                        _pre_content_detour = False
                        # LP-0MXKM6FHG003LJK1: the turn was cut mid-stream
                        # (client disconnect / cancel / stream error), so its
                        # partial output must not become session history.
                        _stream_aborted = False
                        # LP-0MXWBZU5A009KYLD AC3: the stream was closed by a
                        # proxy-internal discard (not a downstream disconnect);
                        # the history-skip line names that reason instead of
                        # ``aborted_turn``.
                        _internal_discard = False

                        async def _stamp_measured_prefill(_measured):
                            """Expose the measurement on the dispatch record (AC3)."""
                            await _stamp_measured_prefill_record(
                                srv, endpoint, session_id, _measured
                            )

                        async def _observe_prompt_progress(_event):
                            """Capture one reframed event; True when it carried progress.

                            Fail-open (AC5): neither a parse failure nor a
                            bookkeeping failure escapes the stream loop or
                            changes the bytes delivered to the client.
                            """
                            try:
                                _progress = _prompt_progress.observe(_event)
                            except Exception:
                                return False
                            if _progress is None:
                                return False
                            try:
                                _measured = _measured_prefill.MeasuredPrefill.from_progress(
                                    _progress,
                                    priced_new_tokens=_priced_new_tokens,
                                )
                                _measured_prefill.set_measured_prefill(
                                    model_name, session_id, _measured
                                )
                                # Advance the dispatch record's progress clock so
                                # the runaway-ETA cut is priced from the measured
                                # rate rather than a blind elapsed bound
                                # (LP-0MWNRBUUX0015S4A). Every event, not only the
                                # first: the projection needs the latest count.
                                try:
                                    await _record_prefill_progress(
                                        srv,
                                        endpoint,
                                        session_id,
                                        getattr(_progress, "processed", None),
                                    )
                                except Exception:
                                    pass
                                if _prompt_progress.events_seen == 1:
                                    # AC6: one attributable line per dispatch.
                                    # LP-0MW81DS4W008DKDV: the same (first)
                                    # measurement is the post-measurement
                                    # divergence that corrects the session's
                                    # pricing model, so the next turn is not
                                    # priced with the under-estimate this
                                    # dispatch just disproved. Only the first
                                    # event decides (its ``cache`` is the final
                                    # reused prefix), so the correction is
                                    # recorded once per dispatch. Fail-open.
                                    try:
                                        from proxy.provider import (
                                            record_measured_divergence,
                                        )

                                        record_measured_divergence(
                                            model_name,
                                            session_id,
                                            _progress.total,
                                            _progress.cache,
                                            server_config,
                                            priced_new_tokens=_priced_new_tokens,
                                        )
                                    except Exception:
                                        pass
                                    _log_measured_prefill(
                                        srv, session_id, model_name, _measured
                                    )
                                    await _stamp_measured_prefill(_measured)
                                    # LP-0MXB3EIRL00627QL: this dispatch's
                                    # measured prompt size (llama-server's
                                    # ``n_tokens``) is what the slot now holds.
                                    # Record it — paired with this request's
                                    # fingerprints — so an eviction/router save
                                    # can pair a sidecar even when the turn
                                    # carries no extractable usage block. This
                                    # is the *sidecar* measurement, not the
                                    # routing-credit prefix, so no routing
                                    # decision changes. Gated by the
                                    # one-value rollback key
                                    # ``local_residency_sidecar_full_coverage_enabled``
                                    # (LP-0MXB3EIRL00627QL).
                                    try:
                                        from proxy.provider import (
                                            record_sidecar_prefix_measurement,
                                        )
                                        from proxy.slot_cache_ratio import (
                                            full_coverage_enabled,
                                        )

                                        if full_coverage_enabled(server_config):
                                            # Key the measurement the same way
                                            # the eviction and router writers
                                            # look it up (``srv.current_model``),
                                            # so a request-model alias cannot
                                            # hide it from them.
                                            record_sidecar_prefix_measurement(
                                                getattr(srv, "current_model", None)
                                                or model_name,
                                                session_id,
                                                int(_progress.total or 0),
                                                body_json.get("messages")
                                                if isinstance(body_json, dict)
                                                else None,
                                            )
                                            # Cross-session warmth index
                                            # (LP-0MWRWBPFV00339XP): llama-server's
                                            # prompt cache is global, so this
                                            # measurement describes warmth ANY later
                                            # session can be given. Written here —
                                            # off the admission path — and read at
                                            # admission only.
                                            from proxy import warm_prefix

                                            warm_prefix.record(
                                                getattr(srv, "current_model", None)
                                                or model_name,
                                                body_json.get("messages")
                                                if isinstance(body_json, dict)
                                                else None,
                                                _progress.total,
                                                _progress.cache,
                                            )
                                    except Exception:
                                        pass
                            except Exception:
                                pass
                            return True

                        # Log stream started with session context (LP-0MR90HJED005WI1Z)
                        try:
                            _request_preview = _get_request_preview(body_json)
                            srv.logger.info(
                                "Stream started: provider=local model=%s session=%s request=%s%s",
                                model_name,
                                session_id or "unknown",
                                _request_preview or "",
                                turn_field(),
                            )
                        except Exception:
                            pass

                        # Count local↔remote provider transitions per session
                        # (LP-0MVI2VRT2000V1AP AC5).
                        try:
                            from proxy.provider import note_routing_hop

                            note_routing_hop(
                                session_id, "local", model_name=model_name
                            )
                        except Exception:
                            pass

                        try:
                            # Use asyncio.wait(FIRST_COMPLETED) to concurrently
                            # listen for two events:
                            #   1. A chunk from the upstream (aiter_bytes)
                            #   2. A heartbeat interval expiry
                            #
                            # Unlike asyncio.wait_for(), this approach does NOT
                            # cancel the pending tasks when the heartbeat fires.
                            # Cancelling an in-flight httpx read would destroy the
                            # underlying HTTP connection (llama-server sees "Connection
                            # handling canceled").
                            #
                            # Budget tracking:
                            #   Phase 1 (pre-fill / first chunk): budget =
                            #     max_runtime_seconds (long — large prompt ingestion).
                            #   Phase 2 (between chunks): budget =
                            #     stream_idle_timeout_seconds (short).
                            _generating_slot_counted = False
                            # Dispatch→first-byte capture uses this stable per-stream scope
                            _first_byte_emitted = False
                            _stream_aiter = (
                                _prefetched_aiter
                                if _prefetched_aiter is not None
                                else response.aiter_bytes().__aiter__()
                            )
                            # LP-0MVR7IN0O000DPXN: raw reads the early-abort peek
                            # already consumed are replayed FIRST (in order, byte
                            # for byte) so the peek never loses or reorders
                            # client-visible data. A read error the peek captured
                            # is re-raised once the buffer is drained, so the
                            # existing stream-error path still reports it.
                            _pending_chunks = _prefetched_chunks
                            _pending_error = _prefetch_error

                            async def _next_stream_chunk():
                                """Next upstream read: replayed peek bytes, then live."""
                                if _pending_chunks:
                                    return _pending_chunks.pop(0)
                                if _pending_error is not None:
                                    raise _pending_error
                                return await _stream_aiter.__anext__()

                            _stream_iter = asyncio.ensure_future(
                                _next_stream_chunk()
                            )
                            _heartbeat_interval = stream_heartbeat_interval
                            remaining_budget = runtime_budget
                            # ── Prefill-phase dispatch-lease tracking ──
                            # The prefill phase emits no stream data chunks, so
                            # the chunk-based lease refresh below never fires;
                            # instead we poll llama-server for observed prefill
                            # progress on the heartbeat branch and extend the
                            # lease while progress advances (LP-0MSE05J53004C6EL).
                            _saw_actual_data = False
                            _last_prefill_poll = 0.0
                            _prefill_progress = 0
                            _prefill_poll_seconds = float(
                                server_config.get(
                                    "local_dispatch_lease_prefill_poll_seconds", 10
                                ) or 10
                            )
                            while True:
                                _hb_task = asyncio.ensure_future(
                                    asyncio.sleep(_heartbeat_interval)
                                )
                                done, pending = await asyncio.wait(
                                    [_stream_iter, _hb_task],
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                                # CRITICAL: only cancel the heartbeat task (the
                                # one we just created), NEVER cancel _stream_iter
                                # (the pending upstream read).  Cancelling an
                                # in-flight httpx read would destroy the HTTP
                                # connection to llama-server.
                                if _hb_task in done:
                                    # Heartbeat interval elapsed with no chunk.
                                    if remaining_budget < _heartbeat_interval:
                                        srv.logger.info(
                                            "stream_idle_timeout session=%s "
                                            "idle=%.1fs budget=%.1fs",
                                            session_id[:8] if session_id else "unknown",
                                            stream_idle_timeout,
                                            remaining_budget,
                                        )
                                        break
                                    remaining_budget -= _heartbeat_interval
                                    # ── Prefill-phase lease extension ──
                                    # While the request is still in the prefill
                                    # phase (no actual data chunk yet) and the
                                    # session is explicit, poll llama-server for
                                    # observed prefill progress at the configured
                                    # cadence and extend the dispatch lease by
                                    # the safety buffer while progress advances or
                                    # the slot is observed processing
                                    # (LP-0MUXQ5QL40027VZ4: liveness is the only
                                    # signal b8782 exposes). This branch only
                                    # runs while no actual data has arrived, so
                                    # the open stream itself is passed as
                                    # prefill_in_flight=True — the reliable
                                    # liveness signal when /slots is blocked
                                    # (LP-0MUXTW4MD003TVIC).
                                    # This covers very large prefills beyond the
                                    # adaptive token-estimate cap (1500s); the
                                    # existing chunk-refresh path takes over once
                                    # the first data chunk arrives.
                                    if (
                                        not _saw_actual_data
                                        and session_id
                                        and session_explicit
                                        and _prefill_poll_seconds > 0
                                    ):
                                        _now_ts = time.monotonic()
                                        if (
                                            _now_ts - _last_prefill_poll
                                            >= _prefill_poll_seconds
                                        ):
                                            _last_prefill_poll = _now_ts
                                            _prefill_progress, _extended = (
                                                await _extend_lease_during_prefill(
                                                    srv,
                                                    session_id,
                                                    endpoint=endpoint,
                                                    llama_port=llama_port,
                                                    model_name=model_name,
                                                    slot_id=slot_id,
                                                    last_progress=_prefill_progress,
                                                    prefill_in_flight=True,
                                                )
                                            )
                                    # Build heartbeat JSON with token progress (LP-0MRDFUHMP005SFU2)
                                    _pct = (
                                        round(completion_tokens_total / max_completion_tokens * 100, 1)
                                        if max_completion_tokens > 0
                                        else 0.0
                                    )
                                    _hb = (
                                        'data: {"type":"heartbeat",'
                                        f'"tokens":{completion_tokens_total},'
                                        f'"max_tokens":{max_completion_tokens},'
                                        f'"pct":{_pct}}}' + '\n\n'
                                    ).encode("utf-8")
                                    _yielded_any = True
                                    yield _hb
                                    continue

                                # A chunk arrived — cancel the heartbeat task
                                _hb_task.cancel()
                                try:
                                    await _hb_task
                                except asyncio.CancelledError:
                                    pass

                                try:
                                    chunk = _stream_iter.result()
                                except StopAsyncIteration:
                                    break

                                # ── process this chunk ──────────────────────
                                # Re-frame the raw backend read to SSE event
                                # boundaries (LP-0MUOBUPBC002GYTL) BEFORE the
                                # chunk-level accounting: complete events are
                                # flushed immediately, a trailing partial is
                                # held. Proxy-internal ``prompt_progress``
                                # events are captured here and withheld from
                                # both the client-visible stream and the
                                # client-data accounting (LP-0MVR7DAFF006HBRX
                                # AC2/AC4; parent AC3: first-byte path
                                # unchanged).
                                _client_events: list[bytes] = []
                                _saw_progress_event = False
                                for _event in _reframer.feed(chunk):
                                    if _prompt_progress is not None:
                                        _is_progress = (
                                            await _observe_prompt_progress(
                                                _event
                                            )
                                        )
                                        if _is_progress:
                                            _saw_progress_event = True
                                            if _suppress_progress_events:
                                                continue
                                    _client_events.append(_event)

                                if _saw_progress_event:
                                    _progress_fragment_open = False
                                if (
                                    _prompt_progress is not None
                                    and _suppress_progress_events
                                ):
                                    if (
                                        _saw_progress_event
                                        or _progress_fragment_open
                                    ):
                                        # Only internal progress bytes were
                                        # seen in this read: classify on the
                                        # client-visible remainder (empty for
                                        # a progress-only read).
                                        _classification_chunk = b"".join(
                                            _client_events
                                        )
                                    elif b'"prompt_progress"' in chunk:
                                        # Start of a progress event split
                                        # across reads: nothing client-visible
                                        # yet.
                                        _progress_fragment_open = True
                                        _classification_chunk = b""
                                    else:
                                        _classification_chunk = chunk
                                else:
                                    _classification_chunk = chunk

                                try:
                                    chunk_text = _classification_chunk.decode(
                                        "utf-8", errors="replace"
                                    )
                                except Exception:
                                    chunk_text = ""

                                chunk_tokens = count_text_tokens(
                                    chunk_text, model_name
                                )
                                delta_text = _extract_delta_text_from_sse_chunk(
                                    chunk_text
                                )
                                if delta_text:
                                    completion_tokens_total += count_text_tokens(
                                        delta_text, model_name
                                    )
                                    guardrail_response_text = (
                                        guardrail_response_text + delta_text
                                    )[-2000:]
                                try:
                                    loop = asyncio.get_running_loop()
                                    loop.create_task(
                                        _increment_tokens("recv", key, chunk_tokens)
                                    )
                                    loop.create_task(
                                        _increment_tokens("recv", f"response:{key}", chunk_tokens)
                                    )
                                except RuntimeError:
                                    asyncio.run(
                                        _increment_tokens("recv", key, chunk_tokens)
                                    )
                                    asyncio.run(
                                        _increment_tokens("recv", f"response:{key}", chunk_tokens)
                                    )

                                now_ts = time.monotonic()
                                chunk_history.append((now_ts, chunk_text))

                                # token-rate metrics
                                try:
                                    if getattr(metrics, '_enabled', False) and session_id:
                                        if len(chunk_history) >= 2:
                                            t_prev, _ = chunk_history[-2]
                                            t_curr, _ = chunk_history[-1]
                                            elapsed = t_curr - t_prev
                                            if elapsed > 0:
                                                token_rate = float(chunk_tokens) / float(elapsed)
                                                metrics.llama_token_rate_gauge.labels(session_id=session_id).set(token_rate)
                                                metrics.llama_token_rate_histogram.labels(session_id=session_id).observe(token_rate)
                                except Exception:
                                    pass

                                # Determine if this chunk carries actual SSE data
                                # (as opposed to a keepalive comment ":").
                                # Only actual data chunks reset the between-chunks
                                # budget, preventing premature timeout on slow
                                # upstream processing. ``chunk_text`` excludes
                                # proxy-internal prompt_progress events, so a
                                # progress read is never mistaken for a first
                                # byte (LP-0MVR7DAFF006HBRX, parent AC3).
                                txt = chunk_text
                                _has_actual_data = bool(
                                    txt.strip()
                                    and not txt.strip().startswith(":")
                                )
                                # Idle-aware routing signal
                                # (LP-0MVGD9Z8Z0055Y5J): a forwarded chunk is
                                # local activity, so a long stream never looks
                                # idle.
                                if _has_actual_data:
                                    try:
                                        from proxy.local_activity import (
                                            record_local_activity,
                                        )

                                        record_local_activity("chunk")
                                    except Exception:
                                        pass

                                # SSE finish indicators
                                try:
                                    for line in txt.splitlines():
                                        line = line.strip()
                                        if not line.startswith("data:"):
                                            continue
                                        payload = line[5:].strip()
                                        if payload == "[DONE]":
                                            saw_done = True
                                            _has_actual_data = True
                                        else:
                                            try:
                                                j = json.loads(payload)
                                                for choice in j.get("choices", []):
                                                    if choice.get("finish_reason") is not None:
                                                        saw_finish = True
                                            except Exception:
                                                pass
                                except Exception:
                                    pass

                                # Terminal-chunk finished marking
                                # (LP-0MWNHBFN6000GH2J AC1) and logical lease
                                # release (LP-0MXQ2SJNQ004OGE4 AC1-AC4): the
                                # moment the response's terminal chunk is seen,
                                # this dispatch's credit token leaves the
                                # record's ``streaming_dispatch_tokens`` set
                                # AND the turn's lease is released — credit
                                # claim/release (token-scoped, exactly-once),
                                # record retirement (``lease_released
                                # reason=virtual_slot_turn_end``), slot
                                # assignment free, prefill marker pop and
                                # contention-queue wake. Everything slow
                                # (history update, slot save, upstream close,
                                # client close) stays after this point, so the
                                # completed turn cannot hold its slot through
                                # that window. A failure is caught and the
                                # record keeps counting (the conservative
                                # direction).
                                if (
                                    (saw_done or saw_finish)
                                    and not _stream_finished_marked
                                ):
                                    _stream_finished_marked = True
                                    try:
                                        await _mark_local_dispatch_stream_finished(
                                            srv,
                                            session_id,
                                            endpoint=endpoint,
                                            request=request,
                                        )
                                    except Exception:
                                        pass
                                    try:
                                        await _release_local_dispatch_lease(
                                            srv,
                                            session_id,
                                            endpoint=endpoint,
                                            request=request,
                                            session_explicit=session_explicit,
                                        )
                                    except Exception:
                                        pass

                                if _has_actual_data:
                                    # Dispatch→first-byte capture: first actual data chunk marks the
                                    # generating phase and gives the distribution-relevant latency
                                    # without request-ID correlation (LP-0MTJET616005S7PN).
                                    if not _first_byte_emitted:
                                        # LP-0MVN4LCED00661MX AC3: a real
                                        # client-visible data chunk means the
                                        # dispatch is served, so any LATER
                                        # release is normal churn rather than a
                                        # post-acceptance eviction. Stamped
                                        # here (not at the SSE headers) because
                                        # ``return_progress`` makes the headers
                                        # arrive at prefill start
                                        # (LP-0MVR7IN0O000DPXN).
                                        try:
                                            from proxy.router_helpers import (
                                                mark_local_first_byte,
                                            )

                                            mark_local_first_byte(
                                                srv, session_id, endpoint=endpoint
                                            )
                                        except Exception:
                                            pass
                                        try:
                                            _now = time.monotonic()
                                            _delta = (_now - _dispatch_start) if isinstance(_dispatch_start, float) else None
                                            if _delta is not None and _delta >= 0:
                                                # AC2 re-scope (LP-0MV6CFMU9005WU2E): segment
                                                # warm/cold from the routing cached_ratio and
                                                # separate the single-slot queue wait from
                                                # service time. dispatch_first_byte_ms stays the
                                                # total (includes queue); dispatch_to_first_byte_ms
                                                # is the service time once the slot is held, so the
                                                # warm-cache p99 (excluding contention) is measurable.
                                                try:
                                                    from proxy.router_helpers import _lookup_dispatch_cache_state
                                                except Exception:
                                                    # No helper ⇒ no evidence: "unknown", never "cold"
                                                    # (LP-0MXHNAWEG000Y9OE).
                                                    _cache_state, _cached_ratio = "unknown", 0.0
                                                else:
                                                    _cache_state, _cached_ratio = _lookup_dispatch_cache_state(
                                                        model_name, session_id
                                                    )
                                                _qwait_ms = 0.0
                                                if isinstance(_slot_acquired_ts, float) and isinstance(_dispatch_start, float):
                                                    _qwait_ms = max(0.0, (_slot_acquired_ts - _dispatch_start) * 1000.0)
                                                _first_byte_total_ms = _delta * 1000.0
                                                _first_byte_service_ms = max(0.0, _first_byte_total_ms - _qwait_ms)
                                                # ``priority=`` and ``estimated_tokens=`` are emitted for the
                                                # idle-admission impact measurement (LP-0MVGHXD59008UOUD): AC2
                                                # compares idle-admitted dispatches with non-idle ones in the
                                                # SAME context bucket and AC4 compares high-priority latency, so
                                                # both need to be carried by the dispatch event itself rather than
                                                # joined heuristically from ``routing_check`` lines. Both values are
                                                # already computed above in this function; appending them keeps
                                                # every existing log consumer (and regex) byte-compatible.
                                                #
                                                # LP-0MWRWBJPP001Q5JX (path (c) of
                                                # docs/dev/prompt-cache-tuning.md): feed the
                                                # priced calibration window from the dispatch's
                                                # MEASURED prompt_progress reuse when one exists,
                                                # so a cross-session cache hit is recorded as a
                                                # hit instead of a whole-prompt cold prefill.
                                                # Falls back to the routing prediction
                                                # byte-for-byte whenever no usable measurement
                                                # exists, and never raises on the stream path.
                                                # The resolved ratio/basis are also logged on the
                                                # dispatch_first_byte_ms line so the window's
                                                # composition is attributable.
                                                _window_measured = None
                                                _window_ratio = _cached_ratio
                                                _window_ratio_basis = "predicted"
                                                try:
                                                    from proxy.prefill_eta import (
                                                        resolve_window_ratio,
                                                    )

                                                    _window_measured = (
                                                        _measured_prefill.get_measured_prefill(
                                                            model_name, session_id
                                                        )
                                                    )
                                                    _window_ratio, _window_ratio_basis = (
                                                        resolve_window_ratio(
                                                            _cached_ratio,
                                                            _window_measured.measured_cached_ratio
                                                            if _window_measured is not None
                                                            else None,
                                                        )
                                                    )
                                                except Exception:
                                                    _window_measured = None
                                                    _window_ratio = _cached_ratio
                                                    _window_ratio_basis = "predicted"
                                                # Provenance of the two cache fields above
                                                # (LP-0MXHNAWEG000Y9OE, parent AC1): the line
                                                # now says whether they are evidence, so a
                                                # predicted 0.000 can never be read as "the
                                                # cache stopped working". Derived from the
                                                # same resolution that made
                                                # ``window_ratio_basis`` — ``measured``
                                                # exactly when that is ``measured`` — and it
                                                # is metadata only: the priced ratio and the
                                                # recorded calibration sample are untouched
                                                # (parent AC4). Fail-open: a marker that
                                                # cannot be resolved says ``unavailable``
                                                # rather than claiming a measurement.
                                                try:
                                                    from proxy.router_helpers import (
                                                        _dispatch_cache_ratio_basis,
                                                    )

                                                    _cache_ratio_basis = (
                                                        _dispatch_cache_ratio_basis(
                                                            _cache_state,
                                                            _window_ratio_basis,
                                                        )
                                                    )
                                                except Exception:
                                                    _cache_ratio_basis = "unavailable"
                                                srv.logger.info(
                                                    "dispatch_first_byte_ms=%.1f dispatch_to_first_byte_ms=%.1f "
                                                    "cache_state=%s cached_ratio=%.3f queue_wait_ms=%.1f session=%s model=%s "
                                                    "priority=%s estimated_tokens=%d "
                                                    "window_cached_ratio=%.4f window_ratio_basis=%s cache_ratio_basis=%s%s",
                                                    _first_byte_total_ms,
                                                    _first_byte_service_ms,
                                                    _cache_state,
                                                    _cached_ratio,
                                                    _qwait_ms,
                                                    session_id or "unknown",
                                                    model_name or "unknown",
                                                    _priority or "unknown",
                                                    int(_estimated_tokens or 0),
                                                    _window_ratio,
                                                    _window_ratio_basis,
                                                    _cache_ratio_basis,
                                                    turn_field(),
                                                )
                                                # Feed the prefill-ETA calibration window
                                                # (LP-0MVGDUV5E005UWBQ): the observed service
                                                # time for this prompt/cache state becomes a
                                                # sample of the per-(model, context-bucket)
                                                # prefill cost. Never breaks the stream.
                                                # Co-residency tag (LP-0MVS9Y76R004B5M8): the
                                                # sample is marked contended when EITHER the
                                                # admission-time busy_slots snapshot (>= 1) OR a
                                                # live check at first-byte time shows another
                                                # session's dispatch active for this endpoint.
                                                try:
                                                    from proxy.prefill_eta import (
                                                        record_dispatch_sample,
                                                    )
                                                    from proxy.router_helpers import (
                                                        dispatch_sample_contended,
                                                    )

                                                    _admission_snapshot = getattr(
                                                        request, "_local_admission_evidence", None
                                                    )
                                                    _admission_busy = None
                                                    if isinstance(_admission_snapshot, dict):
                                                        _admission_busy = _admission_snapshot.get(
                                                            "busy_slots"
                                                        )
                                                    _is_contended = dispatch_sample_contended(
                                                        srv,
                                                        session_id,
                                                        endpoint=endpoint,
                                                        admission_busy_slots=_admission_busy,
                                                    )
                                                    record_dispatch_sample(
                                                        model_name,
                                                        _estimated_tokens,
                                                        _window_ratio,
                                                        _first_byte_service_ms,
                                                        contended=_is_contended,
                                                        ratio_basis=_window_ratio_basis,
                                                    )
                                                    # Q410 AC1 / Q2(option a):
                                                    # feed the genuinely-cold
                                                    # MEASURED window from the
                                                    # measured-prefill record
                                                    # at the point the
                                                    # measurement is finalised
                                                    # (first-byte time, where
                                                    # both the measured record
                                                    # and the service time
                                                    # exist). The existing
                                                    # priced window above stays
                                                    # untouched. Fail-open: no
                                                    # measurement (feature
                                                    # disabled / no progress
                                                    # observed) simply records
                                                    # nothing.
                                                    try:
                                                        from proxy.prefill_eta import (
                                                            record_cold_measured_sample,
                                                        )

                                                        if _window_measured is not None:
                                                            record_cold_measured_sample(
                                                                model_name,
                                                                _estimated_tokens,
                                                                _window_measured.measured_cached_ratio,
                                                                _window_measured.processed,
                                                                _first_byte_service_ms,
                                                            )
                                                    except Exception:
                                                        pass
                                                except Exception:
                                                    pass
                                            _first_byte_emitted = True
                                        except Exception:
                                            try:
                                                _first_byte_emitted = True
                                            except Exception:
                                                pass
                                    remaining_budget = float(stream_idle_timeout)
                                    # First actual data chunk marks the
                                    # generating phase for the pool gate
                                    # (LP-0MTH7JX82000YS5N).
                                    if not _generating_slot_counted and _has_actual_data:
                                        try:
                                            from proxy.router_helpers import _increment_generating_only_slot

                                            await _increment_generating_only_slot(
                                                srv, session_key=session_id
                                            )
                                            _generating_slot_counted = True
                                        except Exception:
                                            pass
                                    # Prefill phase is over: the first actual data
                                    # chunk has arrived, so stop progress-based
                                    # lease extension — the chunk-refresh path
                                    # below takes over (LP-0MSE05J53004C6EL).
                                    _saw_actual_data = True
                                    # LP-0MUCEFCAT005NFNN: the local prompt cache
                                    # is now warm for this model; lift the
                                    # cold-start admission cap so subsequent
                                    # requests see the full concurrency.
                                    try:
                                        from proxy import cold_start as _cold_start

                                        _cold_start.mark_warm()
                                    except Exception:
                                        pass

                                # Refresh dispatch lease expiry for long-running
                                # streams (LP-0MRDKV44T003FRBP).  Extend the lease
                                # whenever real data arrives, not on heartbeats,
                                # so that streams lasting longer than
                                # local_dispatch_lease_timeout_seconds do not lose
                                # their lease mid-stream.
                                #
                                # Non-explicit (anonymous) sessions also refresh
                                # here: they acquire an adaptive lease but have no
                                # prefill-progress path, so data-chunk refresh is
                                # their only runtime protection against a 15s base
                                # lease expiring during long silent generation
                                # (LP-0MSUO6HLX0089MNQ). They refresh by a dedicated
                                # safety buffer (default 30s) instead of the base
                                # lease timeout.
                                if _has_actual_data and session_id:
                                    try:
                                        _lease_lock = getattr(srv, 'local_dispatch_records_lock', None)
                                        if _lease_lock is not None:
                                            if session_explicit:
                                                _lease_timeout = _get_lease_timeout_seconds(srv)
                                            else:
                                                _lease_timeout = _get_chunk_refresh_buffer_seconds(srv)
                                            async with _lease_lock:
                                                _record_key = _dispatch_lease_key(
                                                    endpoint, session_id
                                                )
                                                if _record_key in srv.local_dispatch_records:
                                                    srv.local_dispatch_records[_record_key]['expires_at'] = (
                                                        time.monotonic() + _lease_timeout
                                                    )
                                                    # LP-0MUCEFB8E003YVFF: a real
                                                    # data chunk is forward
                                                    # progress — reset the
                                                    # no-progress watchdog so a
                                                    # long silent generation is
                                                    # not falsely released.
                                                    srv.local_dispatch_records[_record_key]['last_progress_ts'] = (
                                                        time.monotonic()
                                                    )
                                    except Exception:
                                        pass

                                # guardrail check
                                if not guardrail_reason:
                                    guardrail_reason = evaluate_stream_guardrail(
                                        runtime_seconds=time.monotonic() - stream_start,
                                        completion_tokens=completion_tokens_total,
                                        response_text=guardrail_response_text,
                                        max_runtime_seconds=max_runtime_seconds,
                                        max_completion_tokens=max_completion_tokens,
                                        repetition_min_pattern_chars=repetition_min_pattern_chars,
                                        repetition_min_repeats=repetition_min_repeats,
                                        chunk_history=chunk_history,
                                        max_token_rate=max_token_rate,
                                        token_rate_window_seconds=token_rate_window_seconds,
                                    )
                                    if guardrail_reason:
                                        _record_guardrail_cutoff(guardrail_reason)
                                        srv.logger.warning(
                                            "session_guardrail_cutoff session=%s reason=%s",
                                            session_id[:8] if session_id else "unknown",
                                            guardrail_reason,
                                        )
                                        should_invalidate = _should_invalidate_on_guardrail(
                                            guardrail_reason,
                                            invalidate_on_guardrail,
                                            bool(invalidate_on_repetition),
                                        )
                                        if session_id and should_invalidate:
                                            await _invalidate_session_and_slot(
                                                session_id,
                                                f"guardrail_{guardrail_reason}",
                                                slot_filename,
                                            )
                                            slot_save_allowed = False
                                        break

                                # collect session history
                                if session_id:
                                    try:
                                        collected_content.append(
                                            _classification_chunk.decode(
                                                "utf-8", errors="replace"
                                            )
                                        )
                                    except Exception:
                                        pass

                                # client disconnect
                                _disconnect_check_count += 1
                                if _disconnect_check_count % 10 == 0:
                                    try:
                                        _dc = await request.is_disconnected()
                                        if isinstance(_dc, bool) and _dc:
                                            disconnected = True
                                            _stream_aborted = True
                                            # Terminal line so the aborted stream
                                            # is attributable (LP-0MSVRRTAB0078TMK)
                                            _log_local_stream_client_disconnect(
                                                srv, session_id, model_name
                                            )
                                            srv.logger.info(
                                                "client_disconnect session=%s slot=%s",
                                                session_id[:8] if session_id else "unknown",
                                                slot_id,
                                            )
                                            break
                                    except Exception:
                                        pass

                                # Forward this read's client-visible events.
                                # Proxy-internal prompt_progress events were
                                # already captured and withheld above
                                # (LP-0MVR7DAFF006HBRX AC4).
                                for _event in _client_events:
                                    if (
                                        _suppress_usage_chunk
                                        and b'"usage"' in _event
                                        and is_usage_only_chunk(_event)
                                    ):
                                        # The proxy asked for usage on the
                                        # client's behalf: measure it but do not
                                        # change the client-visible stream
                                        # (LP-0MVMHNVKT003PRIK AC1).
                                        log_response_chunk(
                                            _event,
                                            session_id=session_id,
                                            model=model_name,
                                            provider="local",
                                            body_json=body_json,
                                            expect_usage=True,
                                        )
                                        continue
                                    _yielded_any = True
                                    yield _event
                                    log_response_chunk(_event, session_id=session_id, model=model_name, provider="local", body_json=body_json, expect_usage=_expect_usage_chunk)

                                # Prepare the next anext task
                                _stream_iter = asyncio.ensure_future(
                                    _next_stream_chunk()
                                )

                            # Synthesize final SSE event if upstream closed without finish marker.
                            if not disconnected and not saw_done and not saw_finish:
                                # Drop any trailing partial so the synthetic
                                # terminal events are standalone
                                # (LP-0MUOBUPBC002GYTL).
                                _reframer.discard_pending()
                                finish_reason = (
                                    "stop"
                                    if not guardrail_reason
                                    else "stop"
                                )
                                final_obj = {
                                    "choices": [
                                        {
                                            "delta": {},
                                            "finish_reason": finish_reason,
                                            "index": 0,
                                        }
                                    ]
                                }
                                final_bytes = (
                                    f"data: {json.dumps(final_obj)}\n\n"
                                ).encode()
                                _yielded_any = True
                                yield final_bytes
                                log_response_chunk(final_bytes, session_id=session_id, model=model_name, provider="local", body_json=body_json)
                                # Emit [DONE] marker after synthetic finish event
                                # so client agents detect stream completion (LP-0MS14PM7I0077MXD)
                                done_bytes = b"data: [DONE]\n\n"
                                _yielded_any = True
                                yield done_bytes
                                log_response_chunk(done_bytes, session_id=session_id, model=model_name, provider="local", body_json=body_json)
                        except GeneratorExit:
                            # Client disconnected or generator is being closed.
                            # Log a terminal line so the aborted stream is
                            # attributable (LP-0MSVRRTAB0078TMK), then skip the
                            # final event yield and proceed directly to cleanup.
                            # LP-0MXWBZU5A009KYLD AC3: a proxy-internal discard
                            # (scope verdict) is attributed as
                            # ``internally_discarded``, never as a downstream
                            # ``client_disconnect``.
                            _stream_aborted = True
                            _internal_discard = not _attribute_local_stream_close(
                                srv, session_id, model_name, request
                            )
                        except asyncio.CancelledError:
                            # The disconnect reaper (LP-0MQTHP828000JYM6) cancels
                            # the in-flight request task when the client drops
                            # the connection. Log a terminal line so the aborted
                            # stream is attributable, then re-raise so the task
                            # cancellation propagates normally (LP-0MSVRRTAB0078TMK).
                            _stream_aborted = True
                            _log_local_stream_client_disconnect(
                                srv, session_id, model_name
                            )
                            raise
                        except Exception as exc:
                            # LP-0MXBBYHQJ004P07H: a watchdog prefill abort is a
                            # proxy policy decision, not a llama-server fault.
                            # Before any client-visible chunk the dispatch must
                            # detour (the same retryable 503 the connection-error
                            # detour returns) so the provider chain serves the
                            # request remotely; after content it must never
                            # re-dispatch and must name the prefill abort.
                            try:
                                _watchdog_abort_reason = (
                                    _watchdog_prefill_abort_reason(
                                        srv,
                                        session_id,
                                        endpoint=endpoint,
                                        slot_id=slot_id,
                                    )
                                )
                            except Exception:
                                _watchdog_abort_reason = None
                            if _watchdog_abort_reason and not _yielded_any:
                                _pre_content_detour = True
                                slot_save_allowed = False
                                raise PreContentStreamDetourError(exc) from exc
                            # LP-0MXP2NSSP004ELU0: a connection-level error before
                            # any chunk was yielded means nothing reached the
                            # client. Unwind instead of synthesising
                            # ``finish_reason=error`` so ``proxy_to_local`` can
                            # return the retryable 503 detour the provider chain
                            # serves from the next provider.
                            if _is_pre_content_stream_detour(exc, _yielded_any):
                                _pre_content_detour = True
                                slot_save_allowed = False
                                raise PreContentStreamDetourError(exc) from exc
                            # LP-0MXKM6FHG003LJK1: the stream died mid-turn and
                            # is about to synthesise a terminal error — the
                            # partial turn is not persisted as session history.
                            _stream_aborted = True
                            # httpx stream error (e.g. RemoteProtocolError, ReadTimeout).
                            # Log and let the finally block handle cleanup so backend_ready
                            # is not spuriously set to False (which would cooldown the
                            # local provider and trigger fallback to remotes).
                            #
                            # Proxy-code bug classification (LP-0MSDRRPV0001TCLX):
                            # NameError/AttributeError raised in the loop are proxy-side
                            # coding bugs (undefined name / bad attribute access), never an
                            # upstream fault. On Aug 3 a missing import raised NameError 3x
                            # and was masked as a generic stream error with no traceback.
                            # Log a full traceback for these so they are self-diagnosing,
                            # while still emitting the synthetic finish_reason:error / [DONE]
                            # terminal events clients depend on.
                            try:
                                _error_type = type(exc).__name__
                                if isinstance(exc, (NameError, AttributeError)):
                                    srv.logger.exception(
                                        "PROXY-CODE BUG in local stream loop: %s - this "
                                        "is NOT an upstream stream error (session=%s "
                                        "provider=local model=%s); fix router.py",
                                        _error_type,
                                        session_id or "unknown",
                                        model_name,
                                    )
                                else:
                                    srv.logger.warning(
                                        "Stream error: session=%s provider=local model=%s error=%s%s",
                                        session_id or "unknown",
                                        model_name,
                                        _error_type,
                                        turn_field(),
                                    )
                            except Exception:
                                pass
                            # Drop any trailing partial so the synthetic error is
                            # emitted as its own event (LP-0MUOBUPBC002GYTL).
                            _reframer.discard_pending()
                            # Terminal-chunk finished marking on the error path
                            # (LP-0MWOZFF7T001YA87 AC1): the synthesised
                            # ``finish_reason=error`` + ``[DONE]`` pair emitted
                            # below *is* this dispatch's terminal chunk, so the
                            # credit token leaves ``streaming_dispatch_tokens``
                            # here exactly as it does for an upstream terminal
                            # chunk above. Without this the marker survived
                            # until request teardown — which the slot save in
                            # this generator's ``finally`` block delays by
                            # ~10-25 s — so the routing gate kept counting the
                            # session's own record and exiled its retry with
                            # ``local_concurrency_limit``.
                            #
                            # LP-0MXQ2SJNQ004OGE4: the synthesised terminal
                            # chunk is also the turn's logical end, so the
                            # lease is released here exactly as on a clean
                            # finish (token-scoped credit claim/release, record
                            # retirement, slot assignment free, prefill marker
                            # pop, contention wake) — before the slow
                            # post-stream work. A client disconnect never
                            # reaches this branch (``GeneratorExit`` /
                            # ``CancelledError`` have their own handlers), so a
                            # disconnected-but-credit-holding stream keeps
                            # counting until its cleanup owns the release.
                            try:
                                await _mark_local_dispatch_stream_finished(
                                    srv,
                                    session_id,
                                    endpoint=endpoint,
                                    request=request,
                                )
                            except Exception:
                                pass
                            try:
                                await _release_local_dispatch_lease(
                                    srv,
                                    session_id,
                                    endpoint=endpoint,
                                    request=request,
                                    session_explicit=session_explicit,
                                )
                            except Exception:
                                pass
                            # Synthesize a final SSE event so the client receives a
                            # proper finish_reason marker even on stream error.
                            # Name the real cause (LP-0MX5CN15F003KJUR AC2): when
                            # the proxy released this dispatch moments ago, the
                            # stream death is a policy decision, not a
                            # llama-server fault — measured 2026-12-15, 18 of 18
                            # local ReadErrors followed a proxy-side release with
                            # a 0 ms gap. The old message pointed the operator at
                            # the wrong subsystem.
                            _abort_reason = None
                            try:
                                from proxy.local_abort_reason import (
                                    last_local_abort,
                                )

                                _abort_reason = last_local_abort(session_id)
                            except Exception:
                                _abort_reason = None
                            _err_message, _err_action = (
                                _local_stream_error_message(
                                    _error_type,
                                    _watchdog_abort_reason,
                                    _abort_reason,
                                )
                            )
                            final_obj = _build_stream_error_event(
                                provider="local",
                                model=model_name,
                                error_type="stream_exception",
                                message=_err_message,
                                suggested_action=_err_action,
                                session_id=session_id,
                            )
                            final_bytes = _stream_error_event_bytes(
                                provider="local",
                                model=model_name,
                                error_type="stream_exception",
                                message=_err_message,
                                suggested_action=_err_action,
                                session_id=session_id,
                            )
                            _yielded_any = True
                            yield final_bytes
                            log_response_chunk(final_bytes, session_id=session_id, model=model_name, provider="local", body_json=body_json)
                            # Emit [DONE] marker after synthetic error finish event
                            # so client agents detect stream completion (LP-0MS14PM7I0077MXD)
                            done_bytes = b"data: [DONE]\n\n"
                            _yielded_any = True
                            yield done_bytes
                            log_response_chunk(done_bytes, session_id=session_id, model=model_name, provider="local", body_json=body_json)
                        finally:
                            # A stream that never delivered its usage chunk
                            # (client disconnect, aborted upstream) still logs
                            # its deferred ``Stream finished`` line
                            # (LP-0MVMHNVKT003PRIK AC1).
                            flush_pending_stream_finish(
                                session_id, provider="local", model=model_name
                            )
                            # AC1 (LP-0MXL3FSED004775W): a dispatch that saw zero
                            # progress frames leaves an attributable line at
                            # stream end instead of being known only by absence.
                            _pp_probe = locals().get("_prompt_progress")
                            if _pp_probe is not None and _pp_probe.events_seen == 0:
                                logger.info(
                                    "prompt_progress_capture_absent session=%s "
                                    "model=%s events_seen=0 reason=no_progress_frames",
                                    session_id or "unknown",
                                    model_name or "unknown",
                                )

                            # Record assembled streaming response (fire-and-forget)
                            if session_id and collected_content:
                                _stream_full_response = "".join(collected_content)
                                _schedule_traffic_recording(
                                    session_id=session_id,
                                    response_payload=_stream_full_response,
                                    model=model_name,
                                    provider="local",
                                )

                            try:
                                # Restore-before-save ordering (LP-0MTIHXPP9005182I):
                                # streaming saves previously ran outside slot_guard,
                                # so a hot same-slot restore could race behind the
                                # save and overwrite the candidate (~438K tokens/day).
                                # Re-acquire the slot lock around the save so
                                # same-slot restores (which also hold the lock at
                                # request start) are serialized before the save.
                                # Zero GPU footprint: same save/restore calls and
                                # timeouts (AC4), just ordered behind the existing
                                # SlotLockCoordinator (AC2 unchanged).
                                if (
                                    not _pre_content_detour
                                    and slot_save_allowed
                                    and slot_enabled
                                    and slot_id is not None
                                ):
                                    async with slot_lock_coordinator.acquire(slot_id):
                                        await _update_session_and_slot(
                                            srv, session_id, body_json,
                                            is_delta_request, delta_messages,
                                            original_message_count,
                                            response,
                                            llama_port, slot_id, slot_filename,
                                            slot_timeout, slot_model_payload,
                                            slot_enabled,
                                            upstream_status=upstream_status,
                                            slot_save_allowed=slot_save_allowed,
                                            collected_content=collected_content,
                                            llama_log_path=llama_log_path,
                                            llama_log_offset=llama_log_offset,
                                            endpoint=endpoint,
                                            persist_history=not _stream_aborted,
                                            history_skip_reason=(
                                                "internal_discard"
                                                if _internal_discard
                                                else "aborted_turn"
                                            ),
                                        )
                                        try:
                                            from proxy.session import _record_hot_slot_owner
                                            _record_hot_slot_owner(slot_id, session_id)
                                        except Exception:
                                            pass
                                elif not _pre_content_detour:
                                    # Nothing was yielded on a pre-content detour and
                                    # the provider chain will serve this request
                                    # elsewhere: do not persist session history or a
                                    # slot snapshot.
                                    await _update_session_and_slot(
                                        srv, session_id, body_json,
                                        is_delta_request, delta_messages,
                                        original_message_count,
                                        response,
                                        llama_port, slot_id, slot_filename,
                                        slot_timeout, slot_model_payload,
                                        slot_enabled,
                                        upstream_status=upstream_status,
                                        slot_save_allowed=slot_save_allowed,
                                        collected_content=collected_content,
                                        llama_log_path=llama_log_path,
                                        llama_log_offset=llama_log_offset,
                                        endpoint=endpoint,
                                        persist_history=not _stream_aborted,
                                        history_skip_reason=(
                                            "internal_discard"
                                            if _internal_discard
                                            else "aborted_turn"
                                        ),
                                    )


                                # Wrap both cm.__aexit__ and client.aclose() with a
                                # configurable timeout so that an unresponsive upstream
                                # (llama-server stalled mid-stream) does not block the
                                # generator cleanup, which would prevent session counter
                                # and dispatch lease release (LP-0MRE7CMVZ002D2QU).
                                disconnect_cleanup_timeout = server_config.get("disconnect_cleanup_timeout", 5.0)
                                try:
                                    await asyncio.wait_for(
                                        cm.__aexit__(None, None, None),
                                        timeout=disconnect_cleanup_timeout,
                                    )
                                except (TimeoutError, Exception):
                                    pass
                                try:
                                    await asyncio.wait_for(client.aclose(), timeout=disconnect_cleanup_timeout)
                                except (TimeoutError, Exception):
                                    pass
                                # Clean up the pending _stream_iter future if the
                                # stream_generator used FIRST_COMPLETED waiting.
                                # CRITICAL: NEVER cancel _stream_iter — cancelling an
                                # in-flight httpx read would destroy the underlying HTTP
                                # connection to llama-server (LP-0MQTHP828000JYM6).
                                # Instead, retrieve the exception (if any) to prevent
                                # "Task exception was never retrieved" warnings from
                                # abandoned asyncio futures (LP-0MRCMKG9O004XE0Q).
                                try:
                                    if _stream_iter is not None:
                                        if _stream_iter.done():
                                            # Retrieve the exception (if any) to prevent
                                            # the "never retrieved" warning.  Safe: returns
                                            # None if the future completed successfully.
                                            _stream_iter.exception()
                                        else:
                                            # Future is still pending (in-flight httpx
                                            # read).  Do NOT cancel (CRITICAL constraint).
                                            # Attach a done callback that retrieves the
                                            # exception to prevent the warning when the
                                            # future eventually completes.
                                            def _suppress_abandoned_future(fut):
                                                try:
                                                    fut.exception()
                                                except (asyncio.InvalidStateError, Exception):
                                                    pass
                                            _stream_iter.add_done_callback(
                                                _suppress_abandoned_future
                                            )
                                except (NameError, AttributeError):
                                    # _stream_iter may not exist in all code paths
                                    pass

                                if _generating_slot_counted:
                                    try:
                                        from proxy.router_helpers import _decrement_generating_only_slot

                                        await _decrement_generating_only_slot(
                                            srv, session_key=session_id
                                        )
                                    except Exception:
                                        pass
                                # Decrement local active queries now that the stream
                                # has finished (LP-0MR96QL8400022BW: streaming path was
                                # not decrementing local_active_queries, causing subsequent
                                # requests to the same session to be rejected with 503).
                                await _cleanup_after_request(
                                    srv, session_id,
                                    disconnected=disconnected,
                                    decrement_local=True,
                                    session_explicit=session_explicit,
                                    model_name=model_name,
                                    request=request,
                                    backend=endpoint,
                                )
                            except (asyncio.CancelledError, GeneratorExit):
                                # LP-0MXQ2SKGF006ASEQ: the post-stream cleanup
                                # is cancellation-proof. A client that closes
                                # immediately after the final chunk (the
                                # disconnect reaper cancelling this request
                                # task) used to interrupt the awaits above —
                                # ``except (TimeoutError, Exception)`` does not
                                # catch ``CancelledError`` — and skip the
                                # release, leaking the dispatch credit, lease
                                # record, slot assignment and prefill marker.
                                # Release synchronously (no ``await`` a second
                                # cancellation could skip) and schedule the
                                # per-request accounting as a detached task,
                                # matching the pre-first-byte disconnect
                                # release pattern; then let the cancellation
                                # propagate like the cancelled path above.
                                _release_client_disconnect_dispatch(
                                    srv,
                                    session_id,
                                    endpoint=endpoint,
                                    request=request,
                                )
                                _spawn_detached_release(
                                    _cleanup_after_request(
                                        srv, session_id,
                                        disconnected=True,
                                        decrement_local=True,
                                        session_explicit=session_explicit,
                                        model_name=model_name,
                                        request=request,
                                        backend=endpoint,
                                    )
                                )
                                raise

                    _stream_iterator = stream_generator()
                    try:
                        _first_stream_chunk = await _stream_iterator.__anext__()
                    except StopAsyncIteration:
                        _first_stream_chunk = None
                    except PreContentStreamDetourError as _pre_detour_exc:
                        # LP-0MXP2NSSP004ELU0: the stream loop's first iteration
                        # failed with a connection error before anything reached
                        # the client. Nothing is committed, so this is the same
                        # retryable 503 detour as the peek/deadline path: mark
                        # local terminal for this request (existing terminal
                        # marking) and let the provider chain serve it from the
                        # next provider (respecting its quota and failure
                        # domains). The generator's own ``finally`` already
                        # released the dispatch and closed the upstream stream.
                        _mark_local_dispatch_terminal(request)
                        # LP-0MXQ2WV9U0064JR1: a first-iteration death caused by
                        # a watchdog prefill abort carries the distinct terminal
                        # marker (release-history attribution or the sweep's
                        # dispatch-token marker), so the provider defers this turn
                        # instead of quarantining local or re-POSTing it.
                        _watchdog_detour_reason = None
                        try:
                            _watchdog_detour_reason = (
                                _watchdog_prefill_abort_reason(
                                    srv,
                                    session_id,
                                    endpoint=endpoint,
                                    slot_id=slot_id,
                                )
                            )
                        except Exception:
                            _watchdog_detour_reason = None
                        try:
                            srv.logger.warning(
                                "local_stream_pre_content_detour session=%s "
                                "provider=local model=%s error=%s%s → nothing was "
                                "yielded; detouring to the next provider",
                                session_id or "unknown",
                                model_name,
                                type(_pre_detour_exc.cause).__name__,
                                turn_field(),
                            )
                        except Exception:
                            pass
                        return _build_backend_error_response(
                            srv, path, session_id, session_created,
                            is_delta_request, session_fallback_reason,
                            # LP-0MXQ2WV9U0064JR1: when the stream death was a
                            # watchdog prefill abort, name it with the distinct
                            # terminal marker so the provider classifies the
                            # detour as a non-quarantining deferral and its
                            # local retry loops do not re-POST the same turn.
                            local_dispatch_reason=(
                                LOCAL_GATE_REASON_WATCHDOG_TERMINAL
                                if (
                                    _watchdog_detour_reason
                                    or _watchdog_terminal_mark_for(request)
                                    is not None
                                )
                                else None
                            ),
                        )
                    return StreamingResponse(
                        _replay_primed_stream(
                            _first_stream_chunk, _stream_iterator
                        ),
                        media_type=media_type,
                        headers=outgoing_headers,
                        status_code=upstream_status,
                    )
        except SessionSingleFlightDuplicateError as exc:
            # LP-0MUCEFCV5006UKSZ: identical request already in flight — the
            # original prefill continues. Return a retryable 409 + Retry-After
            # so the client backs off instead of re-prefilling.
            await _release_single_flight_detour(
                srv,
                session_id,
                endpoint=endpoint,
                request=request,
                model_name=model_name,
                session_explicit=session_explicit,
            )
            retry_after = int(
                server_config.get("session_single_flight_duplicate_retry_after_seconds", 10)
                or 10
            )
            payload = {
                "error": {
                    "type": "session_single_flight",
                    "code": "duplicate_inflight",
                    "message": "An identical request is already in flight for this session",
                    "reason": exc.reason,
                },
                "status": 409,
                "session_id": session_id,
                "retry_after": retry_after,
                "mode": single_flight_mode,
            }
            return JSONResponse(
                status_code=409,
                content=payload,
                headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
            )
        except SessionSingleFlightRejectedError as exc:
            await _release_single_flight_detour(
                srv,
                session_id,
                endpoint=endpoint,
                request=request,
                model_name=model_name,
                session_explicit=session_explicit,
            )
            payload = {
                "error": {
                    "type": "session_single_flight",
                    "code": "session_single_flight",
                    "message": "Another request is already active for this session",
                    "reason": exc.reason,
                },
                "status": 429,
                "session_id": session_id,
                "mode": single_flight_mode,
            }
            return JSONResponse(status_code=429, content=payload)
    else:
        session_guard = session_single_flight_coordinator.acquire(
            session_id,
            single_flight_mode,
            single_flight_max_queue_depth,
            queue_timeout_seconds=single_flight_queue_timeout,
            request_hash=_dedup_hash,
        )
        slot_guard = slot_lock_coordinator.acquire(slot_id)
        try:
            async with session_guard:
                async with slot_guard:
                    if slot_enabled:
                        restored = await _restore_slot_snapshot(
                            llama_port,
                            slot_id,
                            slot_filename,
                            slot_timeout,
                            model=slot_model_payload,
                            endpoint=endpoint,
                            source="router",
                            session_id=session_id,
                            server_config=server_config,
                            body_json=body_json,
                        )

                        if restored:
                            srv.logger.info(
                                "slot_restore success session=%s slot=%s",
                                session_id[:8] if session_id else "unknown",
                                slot_id,
                            )
                    slot_save_allowed = slot_enabled

                    try:
                        async with httpx.AsyncClient(
                            timeout=request_timeout
                        ) as client:
                            method = request.method.lower()

                            async def _send_once():
                                _sent = await getattr(client, method)(
                                    target_url,
                                    headers=headers,
                                    content=_upstream_body(),
                                )
                                # Fail open once when the pin itself is what
                                # upstream refused (LP-0MXHNBJYD008YTRO AC4).
                                if (
                                    _dispatch_slot_pin is not None
                                    and _dispatch_slot_pin.can_degrade()
                                ):
                                    await _note_slot_pin_rejection(
                                        _sent.status_code,
                                        getattr(_sent, "content", b""),
                                    )
                                    if _dispatch_slot_pin.degraded:
                                        _sent = await getattr(client, method)(
                                            target_url,
                                            headers=headers,
                                            content=_upstream_body(),
                                        )
                                return _sent

                            try:
                                response = (
                                    await _call_with_backend_retries(
                                        _send_once, path=path, stream=False
                                    )
                                )
                                srv.backend_ready = True
                            except Exception:
                                srv.backend_ready = False
                                # Self-healing became active during retry — record 5xx with reason "self_healing"
                                if _is_self_healing_active():
                                    record_http_error(
                                        "v1/chat/completions",
                                        "5xx",
                                        "self_healing",
                                    )
                                    return _self_healing_response(path)
                                # Backend error during retry — record 5xx with reason "backend_error"
                                record_http_error(
                                    "v1/chat/completions",
                                    "5xx",
                                    "backend_error",
                                )
                                return _build_backend_error_response(
                                    srv, path, session_id, session_created,
                                    is_delta_request, session_fallback_reason,
                                )

                            response = await _call_with_empty_retry(
                                _send_once, path=path
                            )

                            recv_tokens = 0
                            try:
                                resp_text = response.content.decode(
                                    "utf-8", errors="replace"
                                )
                                recv_tokens = count_text_tokens(
                                    resp_text, model_name
                                )
                                await _schedule_recv_token_increment(
                                    key, recv_tokens
                                )
                            except Exception:
                                pass

                            # Note: Hard completion_tokens cutoff has been removed.
                            # Loop detection via repetition check is used instead.
                            # The max_completion_tokens config is now ignored.

                            # Record provider→client response (fire-and-forget)
                            if session_id and hasattr(response, "content"):
                                _schedule_traffic_recording(
                                    session_id=session_id,
                                    response_payload=response.content,
                                    model=model_name,
                                    provider="local",
                                )

                            # Update session history and save slot (shared helper)
                            await _update_session_and_slot(
                                srv, session_id, body_json,
                                is_delta_request, delta_messages,
                                original_message_count,
                                response,
                                llama_port, slot_id, slot_filename,
                                slot_timeout, slot_model_payload,
                                slot_enabled,
                                upstream_status=response.status_code,
                                llama_log_path=llama_log_path,
                                llama_log_offset=llama_log_offset,
                                endpoint=endpoint,
                            )

                            log_response(
                                response.status_code, response.content
                            )

                            # AC1 non-streaming path (LP-0MVMHNVKT003PRIK): the
                            # buffered reply carries llama-server's measured
                            # ``usage`` block, so the terminal line reports it.
                            log_non_stream_usage(
                                response.content,
                                session_id=session_id,
                                model=model_name,
                                provider="local",
                            )

                            # Build response headers with session info
                            resp_headers = _normalize_outgoing_headers(
                                dict(response.headers), buffered=True
                            )
                            resp_headers.update(
                                _build_session_headers(
                                    session_id, session_created,
                                    is_delta_request, session_fallback_reason,
                                )
                            )
                            # LP-0MR4ZIGDT004A3E1: Surface resolved provider/model for Pi extension
                            resp_headers["X-Resolved-Model"] = f"local/{model_name}"
                            # LP-0MTYGZ1DI0004QP8: Surface server-side compaction metadata.
                            resp_headers.update(_build_compaction_headers(session_result))

                            return Response(
                                content=response.content,
                                status_code=response.status_code,
                                headers=resp_headers,
                            )
                    finally:
                        await _cleanup_after_request(
                            srv, session_id,
                            decrement_local=True,
                            session_explicit=session_explicit,
                            request=request,
                            backend=endpoint,
                        )
        except SessionSingleFlightDuplicateError as exc:
            await _release_single_flight_detour(
                srv,
                session_id,
                endpoint=endpoint,
                request=request,
                model_name=model_name,
                session_explicit=session_explicit,
            )
            retry_after = int(
                server_config.get("session_single_flight_duplicate_retry_after_seconds", 10)
                or 10
            )
            payload = {
                "error": {
                    "type": "session_single_flight",
                    "code": "duplicate_inflight",
                    "message": "An identical request is already in flight for this session",
                    "reason": exc.reason,
                },
                "status": 409,
                "session_id": session_id,
                "retry_after": retry_after,
                "mode": single_flight_mode,
            }
            return JSONResponse(
                status_code=409,
                content=payload,
                headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
            )
        except SessionSingleFlightRejectedError as exc:
            await _release_single_flight_detour(
                srv,
                session_id,
                endpoint=endpoint,
                request=request,
                model_name=model_name,
                session_explicit=session_explicit,
            )
            payload = {
                "error": {
                    "type": "session_single_flight",
                    "code": "session_single_flight",
                    "message": "Another request is already active for this session",
                    "reason": exc.reason,
                },
                "status": 429,
                "session_id": session_id,
                "mode": single_flight_mode,
            }
            return JSONResponse(status_code=429, content=payload)

#: Shipped default for the warm-cache ``remote-ok`` contention-queue wait
#: budget (LP-0MXW0AKJB000VA4E). ``0`` disables the warm-queue path and
#: restores the immediate remote fall-through.
DEFAULT_REMOTE_OK_WARM_QUEUE_MAX_WAIT_SECONDS = 45.0

#: Shipped default for the LOW-MODE warm-cache ``remote-ok`` contention-queue
#: wait budget (LP-0MXZASTRD000SYOG): selected while the proxy's cheap window
#: is active (inside the window), so overnight idle local capacity can serve
#: warm sessions locally instead of sending them remote after the standard
#: budget. ``0`` disables the warm queue in low mode only.
DEFAULT_REMOTE_OK_WARM_QUEUE_MAX_WAIT_SECONDS_LOW = 300.0


def _resolve_remote_ok_warm_queue_max_wait_seconds(
    server_config: dict, key: str, default: float
) -> float:
    """Shared parse/clamp rules for a warm-cache ``remote-ok`` wait budget.

    A non-zero value bounds the wait (clamped to the session guardrail
    ceiling) and ``0`` (or negative) disables the warm-queue behaviour
    (immediate remote fall-through). Unparseable values fail safe to the
    shipped *default* for this *key*. Used by both the standard and the
    low-mode resolvers so the two budgets behave identically apart from
    their shipped defaults.
    """
    server_config = server_config if isinstance(server_config, dict) else {}
    raw = server_config.get(key, default)
    try:
        value = float(raw) if raw is not None else default
    except (TypeError, ValueError):
        logger.warning("Invalid %s=%r — using default %s", key, raw, default)
        value = default
    if value != value or value in (float("inf"), float("-inf")):  # NaN / inf
        logger.warning("Invalid %s=%r — using default %s", key, raw, default)
        value = default
    if value <= 0:
        return 0.0
    try:
        max_runtime = int(
            server_config.get("session_guardrail_max_runtime_seconds", 1800) or 1800
        )
    except (TypeError, ValueError):
        max_runtime = 1800
    bounded = min(value, float(max(1, max_runtime)))
    if bounded != value:
        logger.warning(
            "%s=%r clamped to %s "
            "(bounds (0, session_guardrail_max_runtime_seconds=%s])",
            key, raw, bounded, max_runtime,
        )
    return bounded


def _get_remote_ok_warm_queue_max_wait_seconds(server_config: dict) -> float:
    """Resolve ``remote_ok_warm_queue_max_wait_seconds`` (LP-0MXW0AKJB000VA4E).

    A warm-cache ``remote-ok`` request may wait up to this budget for a local
    slot before falling through remote. The shipped default is 45 seconds; a
    non-zero value bounds the wait (clamped to the session guardrail ceiling)
    and ``0`` (or negative) disables the warm-queue behaviour (today's
    immediate remote fall-through). Unparseable values fail safe to the
    default. This is the STANDARD-mode budget; inside the cheap window the
    low-mode key below is selected instead (LP-0MXZASTRD000SYOG).
    """
    return _resolve_remote_ok_warm_queue_max_wait_seconds(
        server_config,
        "remote_ok_warm_queue_max_wait_seconds",
        DEFAULT_REMOTE_OK_WARM_QUEUE_MAX_WAIT_SECONDS,
    )


def _get_remote_ok_warm_queue_max_wait_seconds_low(server_config: dict) -> float:
    """Resolve ``remote_ok_warm_queue_max_wait_seconds_low`` (LP-0MXZASTRD000SYOG).

    The LOW-MODE warm-cache ``remote-ok`` wait budget, selected at warm-queue
    entry while the proxy's cheap window is active (``in_cheap_window``). The
    shipped default is 300 seconds; the same parse/clamp rules as the standard
    key apply (clamped to the session guardrail ceiling) and ``0`` (or
    negative) disables the warm queue in low mode only — the standard budget
    is unaffected. Unparseable values fail safe to the default.
    """
    return _resolve_remote_ok_warm_queue_max_wait_seconds(
        server_config,
        "remote_ok_warm_queue_max_wait_seconds_low",
        DEFAULT_REMOTE_OK_WARM_QUEUE_MAX_WAIT_SECONDS_LOW,
    )


# Backward-compatibility re-exports for tests
from .proxy_remote import (  # noqa: E402, F401
    _build_stream_error_event,
    _stream_error_event_bytes,
    proxy_to_remote,
)
from .router_helpers import (  # noqa: E402, F811
    log_request,
    log_response,
    log_response_chunk,
)


