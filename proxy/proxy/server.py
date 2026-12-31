#!/usr/bin/env python3
"""
LLama Proxy Server

A proxy server that routes OpenAI API requests to either a local llama-server
or remote API services based on configuration.
"""

import asyncio
import logging
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

import proxy.metrics as metrics
from proxy import cold_start
from proxy.disconnect_reaper import DisconnectReaperMiddleware
from proxy.session_manager import DEFAULT_SESSION_TTL_SECONDS, SessionManager

# Global state
llama_process: subprocess.Popen | None = None
tts_process: subprocess.Popen | None = None
llama_log_file: Any | None = None
# LP-0MW3EEBX5008YA82: llama log source liveness verdict, set by
# lifecycle.ensure_log_liveness / _verify_adopted_log_relay and surfaced by
# /health. ``llama_log_source_error`` names the watched path, the resolved
# actual-writer path and the container (when containerised) — a frozen log
# is never the silent "no samples".
llama_log_source_unhealthy: bool = False
llama_log_source_error: str = ""
current_model: str | None = None
last_start_failure: str | None = None
model_switch_lock = asyncio.Lock()
# Mark if a background model load is in progress (model_name -> True)
background_loads: dict = {}
# Track last-used timestamps for models (model_id -> ISO8601 string)
model_last_used: dict = {}
# Reference count for model switch/load operations to provide a
# cross-task (and cross-thread-safe observable) indicator that a model
# switch is in progress. We prefer a simple integer refcount rather
# than relying solely on asyncio.Lock.locked() because background
# loaders may run in different event loops/threads during tests and
# startup, making Lock visibility unreliable across contexts.
model_switch_refcount: int = 0
# Lock to protect model_switch_refcount updates across threads
model_switch_refcount_lock = threading.Lock()

# Version information captured at startup (llama-server and ROCm)
llama_server_version: str = "unknown"
rocm_version: str = "unknown"
# Monotonic timestamp of this process start (for startup-ramp throttling).
# Set by the lifespan handler immediately before ``yield``.
PROXY_START_TIME: float = 0.0

# Exclusive single-instance lock handle (LP-0MVLHMAWV008EKTI AC2). Held for the
# whole process lifetime and released on shutdown; ``None`` when not held.
_instance_lock: Any | None = None

# Session manager for incremental prompt ingestion
session_manager: SessionManager = SessionManager(ttl_seconds=DEFAULT_SESSION_TTL_SECONDS)


# Shared httpx client for connection pooling (local/internal operations)
_http_client: httpx.AsyncClient | None = None
# Shared httpx client for remote upstream requests (LP-0MRE8G3JK0099Y4J)
_remote_http_client: httpx.AsyncClient | None = None
# Cache for which llama-server endpoint successfully provided status
_llama_status_endpoint_cache: str | None = None
# Record recent failures for endpoints to avoid hammering endpoints that 404
_llama_status_endpoint_failures: dict = {}
# One-time discovery markers: avoid repeated discovery for the same process
_llama_status_discovered: bool = False
_llama_status_discovered_pid: int | None = None

#   extract_progress_data, poll_slots_for_model, start_slot_polling, format_progress
# The module-level state they reference remains here.
from .handlers import (  # noqa: E402, F401
    extract_progress_data,
    format_progress,
    poll_slots_for_model,
    start_slot_polling,
)

# Polling state for /slots API (model -> latest data)
slot_polling_state: dict = {}
# Internal record of active polling tasks (model -> asyncio.Task)
_slot_polling_tasks: dict = {}

# Request counting
request_counts: dict = {}
counts_lock = asyncio.Lock()
counts_filename = "request_counts.json"
# Dirty flags and persist tasks
counts_dirty = False
counts_persist_task: asyncio.Task | None = None
periodic_broadcast_task: asyncio.Task | None = None

# CLOSE-WAIT disconnect reaper instance (LP-0MSNM9UCC002CHYU).
_disconnect_reaper: Any = None

# Active local queries counter (global, all providers)
active_queries: int = 0
active_queries_lock = asyncio.Lock()

# Per-model active query counters (model_name -> count)
per_model_queries: dict[str, int] = {}
per_model_queries_lock = asyncio.Lock()



# Local-only active queries counter (LP-0MR5MAJNM005R905)
local_active_queries: int = 0
local_active_queries_lock = asyncio.Lock()

# Process-lifetime count of active dispatch records reconciled by the cleanup
# sweep for holding no live streaming token (LP-0MXQ2SNLK007S65X). Published on
# /health; resets on proxy restart.
local_dispatch_reconciliations: int = 0

# Generating-only pool occupancy (LP-0MTH7JX82000YS5N)
# Slots are counted only during the generating phase (first-byte onward)
# and released immediately on stream end — prefill time does NOT count
# against session_slot_pool_size.
#
# Self-healing: when the streaming generator's finally block aborts before
# calling ``_decrement_generating_only_slot`` (router.py:1700-1801), session
# keys can leak into ``local_generating_queries`` / ``local_generating_sessions``.
# The dispatch cleanup loop periodically reclaims these stale entries via
# ``_recover_stuck_generating_queries`` (LP-0MTYAWDCQ006RGYU), so the local
# dispatch pool self-heals within a bounded interval (~20s) without a proxy
# restart.
local_generating_queries: int = 0
local_generating_queries_lock = asyncio.Lock()
local_generating_sessions: set = set()

# Prefill-aware guard (LP-0MTJET4I5009EHNX): caps concurrent prefills to
# ``parallel`` / ``session_slot_pool_size``. Initialised as empty so a
# fresh start has 0 in-flight prefills without leaking cross-restart state.
local_prefill_in_flight: dict = {}
local_prefill_in_flight_lock = asyncio.Lock()

# Dispatch lease tracking — per-session records that persist as inactive
# leases after a request completes, preventing other sessions from
# acquiring the local backend for a configured timeout.
local_dispatch_records: dict = {}
local_dispatch_records_lock = asyncio.Lock()

# Session observability counters (for SSE events and metrics)
session_observability: dict = {
    "session_activity_total": 0,
}

# Provider fallback counters (provider_name → count)
provider_fallback_count: dict = {}

# Background lease cleanup task (started in lifespan)
_dispatch_cleanup_task: asyncio.Task | None = None

# Session→model grandfathering registry, the other-mode config and the
# mode-switch machinery were removed with the fast/cheap mode axis
# (LP-0MVDT94F0003VHUA AC4). No routing policy change ever restarts the
# proxy, so sessions never need cross-restart grandfathering.

# Periodic prune task for session recordings (retention, LP-0MT2TC3PB005H1RD).
# The recorder prunes on startup (immediately) and then on an interval.
_recording_prune_task: asyncio.Task | None = None

# Slot-occupancy sampler task (LP-0MVT1O0VG00905EL). Started in the lifespan
# only when prometheus_client is importable, so a proxy without the optional
# client does not poll /slots for metrics nobody can scrape.
slot_metrics_task: asyncio.Task | None = None


# Lazy self-import helper returns this module (avoids circular imports)
def _srv():
    import sys
    return sys.modules[__name__]


def _select_current_model_from_preload(resolved: list[str]) -> str | None:
    """Select a chat model from the resolved preload list for ``current_model``.

    LP-0MVWBYAGL004BV8X: prefer a non-embed model so that model-scoped paths
    (slot polling, ``/status`` capacity reporting, SSE per-slot detail) target
    the chat child rather than an embed preset such as ``mxbai-embed``.

    Returns the first non-embed model id, falling back to ``resolved[0]`` when
    every preload entry is embed, or ``None`` when ``resolved`` is empty.
    """
    non_embed = _non_embed_model_ids(resolved)
    return non_embed[0] if non_embed else resolved[0] if resolved else None


async def _release_lease_on_session_eviction(
    session_id: str, invalidation_reason: str | None = None
) -> None:
    """Callback invoked when a session is evicted from the session manager.

    Releases the local dispatch lease for the evicted session so that
    other sessions can acquire the local backend immediately, rather
    than waiting for the lease timeout (LP-0MRHV4UYE0013F6P).

    *invalidation_reason* is the invalidation class (``history_mismatch`` ...)
    when the eviction follows an explicit invalidation. It and the per-request
    turn id are appended to the ``lease_released reason=session_evicted`` line
    as additive fields so a same-turn eviction is diagnosable without a
    rebuild (LP-0MXKM6FHG003LJK1 AC3); with neither present the line is
    byte-identical to the pre-change grammar.
    """
    try:
        import proxy.server as _srv
        from proxy.router_helpers import (
            _claim_local_dispatch_credit,
            _close_stream_cm,
            _dispatch_key_session_id,
            _dispatch_lease_key,
            _emit_eviction_after_acceptance,
            _endpoint_from_record,
            _note_local_dispatch_release,
            _record_abandoned_identity,
            _release_local_dispatch,
            _resolve_abandoned_slot_identity,
            _spawn_detached_release,
        )

        # LP-0MVN4LCED00661MX AC1 (``slot_assignment_freed``): capture the
        # record BEFORE the release so a slot released after a session
        # eviction can still be reported as a post-acceptance eviction when it
        # had not served a first byte (the emitter classifies by the record's
        # ``first_byte_seen`` flag, so normal churn stays quiet).
        #
        # LP-0MVO7IDTP005S92D: the lookup must cover EVERY key shape the
        # session's records can live under — the legacy bare ``session_id``
        # string AND per-endpoint ``(endpoint, session_id)`` tuples
        # (LP-0MRPILSMW004T4H8). A string-only lookup always missed in
        # production, which both leaked per-endpoint leases until their
        # timeout and fed the post-acceptance emitter a ``None`` record, i.e.
        # it fired an ERROR with zero evidence for sessions that may never
        # have been dispatched at all.
        released_records: list[tuple[str | None, dict]] = []
        try:
            records = getattr(_srv, "local_dispatch_records", None) or {}
            for record_key in list(records):
                if _dispatch_key_session_id(record_key) != session_id:
                    continue
                record = records.get(record_key)
                if isinstance(record, dict):
                    released_records.append(
                        (_endpoint_from_record(record), record)
                    )
        except Exception:
            released_records = []
        # AC1 (LP-0MVRMI5HK00558TB): capture the slot identities the evicted
        # session owns BEFORE the release frees the assignments (the release
        # below pops the records, the markers and the slot registry entries).

        abandoned_slots = []
        for record_endpoint, _record in released_records:
            abandoned_slots.append(
                (
                    # Resolve the identity while the assignment still exists;
                    # the record's pin is preferred, and an unresolvable one is
                    # recorded endpoint-wide rather than dropped
                    # (LP-0MVUVHAQP001IRKK).
                    _resolve_abandoned_slot_identity(
                        session_id,
                        endpoint=record_endpoint,
                        record=_record,
                    ),
                    record_endpoint,
                    # The released record still carries the eviction's
                    # progress evidence, so the registry entry can describe
                    # why it is deferrable (LP-0MXAZW503008YHN2).
                    _record,
                )
            )
        # ``_release_local_dispatch`` holds no upstream handle (it pops the
        # record off the registry), so the pinned ``stream_cm`` — the only
        # thing that can abort the llama-server task — is captured here.
        upstream_streams = [
            record.get("stream_cm")
            for _ep, record in released_records
            if isinstance(record, dict) and record.get("stream_cm") is not None
        ]
        # Release every record owned by the session: the legacy string key
        # first, then each per-endpoint record (AC1). ``_release_local_dispatch``
        # also frees the corresponding slot assignments and prefill markers.
        #
        # LP-0MVWF78QK0060TZH AC1/AC2 (row 13 of the AC2 audit): releasing an
        # evicted session's records used to drop the record and keep its
        # ``local_active_queries`` increment — the session is gone, so no
        # owning request cleanup exists to release it and the counter stayed
        # inflated until the self-healing clamp repaired it. The credit is now
        # claimed together with its record in one critical section, so a racing
        # completion cleanup for the same lease cannot decrement it twice.
        for record_endpoint, record in released_records:
            record_key = _dispatch_lease_key(record_endpoint, session_id)
            # One credit per outstanding dispatch on the record: the session is
            # gone, so every one of them is released here (a single shared
            # record can hold several after overlapping turns).
            while await _claim_local_dispatch_credit(_srv, record_key):
                pass
        await _release_local_dispatch(_srv, session_id)
        for record_endpoint in {ep for ep, _ in released_records if ep}:
            await _release_local_dispatch(_srv, session_id, endpoint=record_endpoint)
        # AC1 (LP-0MVRMI5HK00558TB): cancel the upstream streams so llama-server
        # stops computing work for a session that no longer exists, and record
        # the abandoned slots so a slot the backend has not released yet is
        # annotated "busy, not ours" instead of reading as live work.
        for stream_cm in upstream_streams:
            _spawn_detached_release(_close_stream_cm(stream_cm))
        for identity, record_endpoint, record in abandoned_slots:
            _record_abandoned_identity(
                _srv,
                identity,
                session_id=session_id,
                endpoint=record_endpoint,
                reason="session_evicted",
                record=record,
            )
        try:
            from proxy.turn_id import turn_field

            _turn_field = turn_field()
        except Exception:
            _turn_field = ""
        logger.info(
            "lease_released session=%s reason=session_evicted%s%s",
            session_id if session_id else "unknown",
            (
                f" mismatch_class={invalidation_reason}"
                if invalidation_reason
                else ""
            ),
            _turn_field,
        )
        # LP-0MVYWLHNI000AQ7X AC1: release attribution for the self-healing
        # clamp (the evicted session's request never runs its own cleanup).
        for record_endpoint, record in released_records:
            _note_local_dispatch_release(
                _srv,
                session_id,
                reason="session_evicted",
                record=record,
                endpoint=record_endpoint,
            )
        # Report each accepted-but-unserved dispatch exactly once (AC3); a
        # session with no dispatch record was never accepted, so it is normal
        # churn — no ERROR, no counter increment (AC2).
        for record_endpoint, record in released_records:
            _emit_eviction_after_acceptance(
                _srv,
                session_id,
                "slot_assignment_freed",
                record,
                endpoint=record_endpoint,
            )
    except Exception:
        logger.exception(
            "Failed to release dispatch lease on session eviction for %s",
            session_id if session_id else "unknown",
        )


async def _dispatch_cleanup_loop() -> None:
    """Background task that periodically cleans up stale dispatch state.

    Runs every 10 seconds and invokes a chain of recovery functions that
    re-establish counter consistency:

    1. ``_cleanup_stale_local_dispatch`` — evicts inactive lease records
       whose *expires_at* has passed.
    2. ``_reclaim_orphaned_prefill_markers`` — drops every
       ``local_prefill_in_flight`` marker with no backing dispatch record
       (LP-0MWL5KM8X00193B3), so an orphan left by an older build or a future
       leak cannot deny local dispatch forever.
    3. ``_recover_stuck_local_active_queries`` — resets a stuck
       ``local_active_queries`` counter when no active dispatch records exist.
    4. ``_recover_stuck_global_active_queries`` — resets the global
       ``active_queries`` counter when no local work remains.
    5. ``_recover_stuck_generating_queries`` — reclaims stale
       ``local_generating_queries`` / ``local_generating_sessions`` entries
       (session keys leaked by an aborted decrement in the streaming
       generator's finally block, LP-0MTYAWDCQ006RGYU).

    Together these provide a bounded self-healing mechanism (~20s) that
    recovers the local dispatch pool without a proxy restart.
    """
    while True:
        try:
            # Import via _srv() to get the current module state
            import proxy.server as _srv
            from proxy.router_helpers import (
                _cleanup_stale_local_dispatch,
                _get_dispatch_cleanup_interval_seconds,
                _reclaim_orphaned_prefill_markers,
                _recover_stuck_generating_queries,
                _recover_stuck_global_active_queries,
                _recover_stuck_local_active_queries,
            )
            # LP-0MXQ2SNLK007S65X AC1: the sweep interval is configured
            # (default 10 s); the same value is the threshold above which the
            # sweep reconciles an active record that holds no live streaming
            # token, so the two can never drift.
            await asyncio.sleep(_get_dispatch_cleanup_interval_seconds(_srv))
            removed = await _cleanup_stale_local_dispatch(_srv)
            if removed:
                try:
                    logger.info(
                        "dispatch_cleanup removed %s stale lease(s)",
                        removed,
                    )
                except Exception:
                    pass
            # LP-0MWKWGLRT003AUG4 AC6 (LP-0MWL5KM8X00193B3): a marker with no
            # backing dispatch record is reclaimed by the next tick instead of
            # needing a restart or a hand-issued lease release. The pass runs
            # after the stale-record cleanup, holds no ``await`` and logs one
            # line per reclaimed marker; a healthy tick logs nothing.
            reclaimed_markers = _reclaim_orphaned_prefill_markers(_srv)
            for reclaimed_session in reclaimed_markers:
                try:
                    logger.info(
                        "prefill_marker_reclaimed session=%s reason=orphaned",
                        reclaimed_session,
                    )
                except Exception:
                    pass
            # LP-0MWM8BQ5H008N3WF AC2: reclaiming a marker frees a prefill slot
            # in the wake predicate, so wake queued waiters to re-evaluate the
            # gate instead of losing the rest of their queue budget. The wake
            # is issued here, in the async caller, preserving the own-await-free
            # sweep.
            if reclaimed_markers:
                try:
                    from proxy.contention_queue import wake

                    await wake(len(reclaimed_markers))
                except Exception:
                    pass
            await _recover_stuck_local_active_queries(_srv)
            await _recover_stuck_global_active_queries(_srv)
            await _recover_stuck_generating_queries(_srv)
        except asyncio.CancelledError:
            logger.info("Dispatch lease cleanup task cancelled")
            return
        except Exception:
            logger.exception(
                "Unexpected error in dispatch lease cleanup loop, continuing..."
            )

# Backend resilience/observability signals
# Health/readiness signal for local backend
backend_ready: bool = False

# LP-0MW42T6IJ006EQA3: monotonic deadline until which local routing skips
# the backend (armed by a deterministic connection-refused local dispatch or
# a failed reachability probe; cleared by a successful dispatch or probe).
# ``0.0`` = not armed. Owned by ``proxy.observability`` helpers.
local_backend_unreachable_until: float = 0.0

# Self-healing state for backend recovery attempts
backend_recovery_state: dict = {
    "in_progress": False,
    "attempt_timestamps": [],
    "max_attempts": 3,
    "window_seconds": 300,
    "retry_after_seconds": 30,
    "last_failure": None,
}

# Background watchdog task (started in lifespan)
backend_watchdog_task: asyncio.Task | None = None

# Background TTS watchdog task (started in lifespan)
tts_watchdog_task: asyncio.Task | None = None

# Background death-capture sampling task (LP-0MW3K7WD6003TJKZ). It self-disables
# unless ``server.death_capture_enabled`` is true, so it can be spawned
# unconditionally alongside the watchdogs.
death_capture_task: asyncio.Task | None = None

# TTS self-healing recovery state
# Mirrors backend_recovery_state but for TTS server
# "in_progress": bool, "attempt_timestamps": list[float],
# "max_attempts": int, "window_seconds": int, "last_failure": str|None
tts_recovery_state: dict = {
    "in_progress": False,
    "attempt_timestamps": [],
    "max_attempts": 3,
    "window_seconds": 120,
    "last_failure": None,
}

# Background model health monitoring task (started in lifespan)
model_health_task: asyncio.Task | None = None

# Token counting
token_counts: dict = {}
token_lock = asyncio.Lock()
token_counts_filename = "token_counts.json"
# Dirty flags and persist tasks for tokens
tokens_dirty = False
tokens_persist_task: asyncio.Task | None = None


# Optional process metrics (psutil)
try:
    import psutil
except Exception:
    psutil = None


config: dict = {}


log_dir: Path | None = None
logger: logging.Logger = logging.getLogger("llama-proxy")


# SSE clients for real-time status updates


async def _capture_llama_server_version() -> str:
    """Capture the llama-server version by running `llama-server --version`.

    Runs once at startup. Returns the version string or "unknown" on failure.
    """
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            ["llama-server", "--version"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode != 0:
            logger.warning("llama-server --version returned %d", result.returncode)
            return "unknown"
        stdout = result.stdout.strip()
        if not stdout:
            return "unknown"
        # Return the first non-empty line as the version string
        # Typical outputs: "build: 4321 (abc12345)" or "version: X.Y.Z (deadbeef)"
        lines = stdout.split("\n")
        for line in lines:
            line = line.strip()
            if line:
                return line
        return "unknown"
    except FileNotFoundError:
        logger.warning("llama-server not found in PATH")
        return "unknown"
    except subprocess.TimeoutExpired:
        logger.warning("llama-server --version timed out")
        return "unknown"
    except Exception as e:
        logger.warning("Failed to capture llama-server version: %s", e)
        return "unknown"


async def _capture_rocm_version() -> str:
    """Capture the ROCm version by running `rocm-smi --showtag`.

    Falls back to `rocm-smi --version` if --showtag is unavailable.
    Returns the version string or "unknown" on failure.
    """
    # Try primary command: rocm-smi --showtag
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            ["rocm-smi", "--showtag"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            stdout = result.stdout.strip()
            if stdout:
                return stdout
    except FileNotFoundError:
        pass
    except subprocess.TimeoutExpired:
        pass
    except Exception as e:
        logger.warning("rocm-smi --showtag failed: %s", e)

    # Fallback: rocm-smi --version
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            ["rocm-smi", "--version"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            stdout = result.stdout.strip()
            if stdout:
                return stdout
    except FileNotFoundError:
        logger.warning("rocm-smi not found in PATH")
    except subprocess.TimeoutExpired:
        logger.warning("rocm-smi --version timed out")
    except Exception as e:
        logger.warning("rocm-smi --version failed: %s", e)

    return "unknown"


# ---------------------------------------------------------------------------
# Extracted startup phase helpers
# ---------------------------------------------------------------------------


def _startup_validate_local_routing_config(config: dict) -> None:
    """Validate the ctx-size / slot-count routing clamp configuration.

    Mirrors the effective-threshold math in provider.py (LP-0MSAZXXDY005AWA1)
    so a misconfigured ctx/slot combination cannot silently move ALL local
    traffic to remote providers (LP-0MSAOQTJS000FFVM / LP-0MSCABA5K0010LW2).

    Logs a WARNING per problem by default; raises ValueError at startup when
    ``min_local_routing_threshold_fatal`` is enabled (hard floor).
    """
    from proxy.provider import validate_local_routing_config

    problems = validate_local_routing_config(config)
    for problem in problems:
        if problem.startswith("FATAL: "):
            logger.error("Local routing config validation FAILED: %s", problem)
        else:
            logger.warning("Local routing config validation: %s", problem)
    if any(p.startswith("FATAL: ") for p in problems):
        raise ValueError(
            "Local routing config validation failed: " + "; ".join(problems)
        )


def _startup_validate_prefill_timeout_config(config: dict) -> None:
    """Validate the local prefill timeout ordering (LP-0MVN4LBEQ005QRVL).

    Asserts ``contention_queue_max_wait_seconds < local_prefill_deadline_seconds
    < local_dispatch_first_byte_timeout_seconds <
    local_dispatch_max_prefill_seconds`` and keeps the deadline strictly below
    the client's 900 s queue deadline. Every problem this validator reports is
    FATAL: an out-of-order timeout set either cuts off requests the admission
    guard legitimately admitted or races the client's own deadline, so a
    silently degraded startup is worse than a refused one.
    """
    from proxy.prefill_eta import validate_prefill_timeout_ordering

    problems = validate_prefill_timeout_ordering(config)
    for problem in problems:
        logger.error("Prefill timeout config validation FAILED: %s", problem)
    if problems:
        raise ValueError(
            "Prefill timeout config validation failed: " + "; ".join(problems)
        )


def _startup_validate_compaction_config(config: dict) -> None:
    """Validate the compaction configuration (LP-0MTG6RW3L003X122).

    Logs a WARNING per problem by default; raises ValueError at startup when
    a FATAL problem is detected.
    """
    from proxy.provider import validate_compaction_config

    problems = validate_compaction_config(config)
    for problem in problems:
        if problem.startswith("FATAL: "):
            logger.error("Compaction config validation FAILED: %s", problem)
        else:
            logger.warning("Compaction config validation: %s", problem)
    if any(p.startswith("FATAL: ") for p in problems):
        raise ValueError(
            "Compaction config validation failed: " + "; ".join(problems)
        )


def _log_effective_routing_thresholds(config: dict) -> None:
    """Log the resolved large-context routing thresholds at startup.

    LP-0MU1RXF6R004S8XL / LP-0MU466L1X003RTHN AC5: operators can confirm the
    computed physical per-slot clamp, the latency-derived economic ceiling and
    the effective warm/cold thresholds for the active profile. Best-effort:
    never blocks startup.
    """
    try:
        from proxy.provider import (
            _effective_large_context_thresholds as _eff_thresholds,
        )
        from proxy.provider import _get_active_local_ctx_size as _eff_ctx
        from proxy.provider import _get_active_local_slots as _eff_slots
        from proxy.provider import (
            effective_large_context_economic_ceiling as _eff_ceiling,
        )
        from proxy.provider import effective_per_slot_threshold as _eff_cap

        _cold, _warm = _eff_thresholds(config)
        _ctx = _eff_ctx(config)
        _slots = _eff_slots(config)
        _per_slot = _eff_cap(_ctx, _slots)
        _ceiling = _eff_ceiling(config)
        if _ctx > 0 and _slots > 0:
            logger.info(
                "Large-context routing thresholds: cold=%s warm=%s "
                "(ctx=%s slots=%s per_slot_cap=%s economic_ceiling=%s)",
                _cold, _warm, _ctx, _slots, _per_slot, _ceiling,
            )
    except Exception:
        pass  # Logging is best-effort; don't block startup


def _log_restart_attribution() -> None:
    """Echo the restart attribution supplied by the starting process.

    LP-0MVAPNC2900145RH: ``start-proxy.sh --restart`` (and mode.py's spawn
    path) export ``LLAMA_PROXY_RESTART_REASON`` (plus optional
    ``LLAMA_PROXY_RESTART_SOURCE``/``LLAMA_PROXY_RESTART_ACTOR``) into the new
    process's environment. When present, log them right before the
    ``Starting LLama Proxy Server`` marker so every restart is attributable
    from the logs alone. A fresh unattributed start logs nothing (backwards
    compatible).
    """
    import os

    reason = os.environ.get("LLAMA_PROXY_RESTART_REASON")
    if not reason:
        return
    source = os.environ.get("LLAMA_PROXY_RESTART_SOURCE") or "manual"
    actor = os.environ.get("LLAMA_PROXY_RESTART_ACTOR") or "unknown"
    logger.info(
        "Proxy restart attribution: source=%s actor=%s reason=%s",
        source,
        actor,
        reason,
    )


def _startup_acquire_instance_lock(lock_path: Path | None = None) -> Any | None:
    """Acquire the exclusive single-instance lock for the proxy log directory.

    Only one proxy process may own a log directory: on 2026-10-23 a second
    ``uvicorn proxy.server:app`` process stayed alive with no listener but
    with ``proxy.log`` open for write, and two writers on one log lost a
    3 h 35 m verification window. Port binding cannot catch a bound-less twin;
    this ``flock`` can (LP-0MVLHMAWV008EKTI AC2).

    Returns the held lock (idempotent — a second call in the same process
    returns the same handle) or ``None`` when the guard is disabled with
    ``LLAMA_PROXY_SKIP_INSTANCE_LOCK=1`` (dev/isolated runs).

    Raises ``RuntimeError`` naming the holder pid when another live instance
    owns the log directory, so the caller fails fast instead of starting a
    second writer. ``flock`` is released by the kernel when the holder exits,
    so a crashed process never leaves a stale lock behind.
    """
    global _instance_lock
    if _instance_lock is not None:
        return _instance_lock

    import os

    from proxy.single_instance import (
        LOCK_FILENAME,
        acquire_instance_lock,
        read_holder_pid,
    )

    if os.environ.get("LLAMA_PROXY_SKIP_INSTANCE_LOCK") == "1":
        logger.warning(
            "Single-instance lock skipped (LLAMA_PROXY_SKIP_INSTANCE_LOCK=1); "
            "ensure no other proxy writes this log directory"
        )
        return None

    if lock_path is None:
        # Resolve the log directory the same way setup_logging() will, because
        # the lock is taken *before* logging is configured (see
        # _startup_config_logging): a rejected second instance must never touch
        # the log files of the instance that owns them.
        from proxy.utils import resolve_log_dir

        lock_path = resolve_log_dir(config) / LOCK_FILENAME

    lock = acquire_instance_lock(lock_path)
    if lock is None:
        holder = read_holder_pid(lock_path)
        message = (
            "Another LLama Proxy instance is already running "
            f"(holder pid {holder if holder is not None else 'unknown'}, "
            f"lock {lock_path}); refusing to start a second writer for the "
            "same log. Stop that process (kill the specific pid, never a "
            "blanket kill) and retry."
        )
        logger.critical(message)
        raise RuntimeError(message)

    _instance_lock = lock
    logger.info(
        "Single-instance lock acquired: %s pid=%s", lock_path, lock.holder_pid
    )
    return lock


def _startup_release_instance_lock() -> None:
    """Release the single-instance lock (idempotent; kernel releases on exit)."""
    global _instance_lock
    lock, _instance_lock = _instance_lock, None
    if lock is None:
        return
    try:
        lock.release()
    except Exception:  # pragma: no cover - release is best-effort at shutdown
        pass


def _startup_config_logging():
    """Load configuration and set up logging.

    Sets global ``config`` and ``logger``.
    Returns ``(config, logger)`` for convenience.
    """
    global config, logger
    config = load_config()
    # Exactly one proxy per log directory (LP-0MVLHMAWV008EKTI AC2): a second
    # instance must fail fast, not become a second writer of the same log.
    # Acquired BEFORE setup_logging(): setup_logging() archives the live log
    # (renames a non-empty proxy.log aside for restart safety), so a rejected
    # second instance must be refused before that rename can strand the live
    # writer's file. The message goes to stderr (logging is not configured yet);
    # start-proxy.sh captures stderr into proxy-startup.log.
    _startup_acquire_instance_lock()
    logger = setup_logging(config)
    # Record the held lock now that logging exists: the guard runs before
    # logging is configured (see above), so its own log lines cannot reach
    # proxy.log. This line is what lets an operator confirm from the log alone
    # that the single-writer guard is active.
    if _instance_lock is not None:
        logger.info(
            "Single-instance lock held: %s pid=%s",
            _instance_lock.path,
            _instance_lock.holder_pid,
        )

    # LP-0MVZ810NG008A3EW (AC1, AC2, AC3): record how the previous run ended and
    # how much headroom this one starts with, then raise the proxy's OOM
    # ranking. On 2026-11-02 a global OOM killed the proxy with no in-log
    # trace of the pressure that preceded it and no figure for the ~10.5 min
    # outage; these three lines close both gaps. Entirely best-effort: a host
    # without /proc or amdgpu sysfs must still start.
    try:
        from proxy import host_pressure

        host_pressure.log_startup_gap(logger, log_dir)
        _pressure_snapshot = host_pressure.read_memory_snapshot()
        host_pressure.log_pressure(logger, _pressure_snapshot, context="startup")
        _oom_score_adj = host_pressure.protect_proxy_process(config, logger)
        try:
            from proxy.metrics import record_host_pressure

            record_host_pressure(
                _pressure_snapshot, time.time(), oom_score_adj=_oom_score_adj
            )
        except Exception:
            pass
    except Exception:
        logger.warning("Host memory pressure probe failed", exc_info=True)

    # Prompt log (LP-0MVP79OBP002G6Z1): the JSONL writer needs the resolved log
    # directory, which setup_logging() assigns just above. Fail-open — a broken
    # prompt log must never prevent startup.
    try:
        from proxy import prompt_log as _prompt_log

        _plog = _prompt_log.configure(config, log_dir)
        logger.info(
            "Prompt log: %s (file=%s max_prompt_chars=%s max_entries=%s)",
            "enabled" if _plog.enabled else "disabled",
            _plog.path,
            _plog.config.max_prompt_chars,
            _plog.config.max_entries,
        )
    except Exception:
        logger.warning(
            "Prompt log initialisation failed; prompt logging disabled",
            exc_info=True,
        )
    _startup_validate_local_routing_config(config)
    _startup_validate_compaction_config(config)
    _startup_validate_prefill_timeout_config(config)

    # Audit budget migration warning (LP-0MW95FYMH006XYNK AC5): the per-host
    # ContextHub budget.json is no longer authoritative for audit admission;
    # warn when it conflicts with the proxy cap. Best-effort — never blocks
    # startup (a missing/unreadable file logs nothing).
    try:
        from proxy.audit_budget import warn_on_conflicting_client_cap

        warn_on_conflicting_client_cap(config)
    except Exception:  # pragma: no cover - defensive, never block startup
        pass

    # Log resolved hard-routing caps (LP-0MTBOX45O005LD1S). With the mode
    # axis removed (LP-0MVDT94F0003VHUA AC4) there is a single unified cap
    # derived from the base profile's ratio against the active per-slot
    # threshold.
    try:
        from proxy.provider import compute_hard_routing_cap
        _cap = compute_hard_routing_cap("fast", config)
        logger.info(
            "Hard-routing cap: %s",
            _cap if _cap > 0 else "disabled",
        )
    except Exception:
        pass  # Logging is best-effort; don't block startup

    # Log effective warm/cold thresholds resolved through the 3-term model
    # (LP-0MU1RXF6R004S8XL / LP-0MU466L1X003RTHN AC5). Operators can verify the
    # runtime threshold matches expectations for their slot count and context
    # size, including the computed economic ceiling.
    _log_effective_routing_thresholds(config)

    # LP-0MVAPNC2900145RH: operator/initiator restart reason (if supplied)
    # must appear before the startup marker so restarts are attributable.
    _log_restart_attribution()

    logger.info("Starting LLama Proxy Server")
    return config, logger


def _startup_initialize_backend_state():
    """Initialize backend-ready flag and recovery state dicts.

    Sets ``backend_ready = False`` and builds ``backend_recovery_state``
    and ``tts_recovery_state`` from the current config (with sensible defaults).
    Returns the backend recovery state dict.
    """
    global backend_ready, backend_recovery_state, tts_recovery_state
    backend_ready = False
    backend_recovery_state = {
        "in_progress": False,
        "attempt_timestamps": [],
        "max_attempts": int(config.get("server", {}).get("llama_self_heal_max_attempts", 3) or 3),
        "window_seconds": int(config.get("server", {}).get("llama_self_heal_window_seconds", 300) or 300),
        "retry_after_seconds": int(config.get("server", {}).get("llama_self_heal_retry_after_seconds", 30) or 30),
        "last_failure": None,
    }
    tts_recovery_state = {
        "in_progress": False,
        "attempt_timestamps": [],
        "max_attempts": int(config.get("server", {}).get("tts_self_heal_max_attempts", 3) or 3),
        "window_seconds": int(config.get("server", {}).get("tts_self_heal_window_seconds", 120) or 120),
        "last_failure": None,
    }
    return backend_recovery_state


def _startup_create_http_client(config: dict) -> httpx.AsyncClient:
    """Create the local ``_http_client`` for internal operations.

    Uses a 5-second timeout and connection-pool limits.
    Returns the created client.
    """
    global _http_client
    _http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(5.0),
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20)
    )
    return _http_client


def _startup_create_remote_http_client(config: dict) -> httpx.AsyncClient:
    """Create the remote ``_remote_http_client`` for upstream requests (LP-0MRE8G3JK0099Y4J).

    Reads timeouts and pool limits from ``config["server"]["remote_http_client"]``.
    Returns the created client.
    """
    global _remote_http_client
    _remote_client_config = config.get("server", {}).get("remote_http_client", {})
    _remote_http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=float(_remote_client_config.get("connect_timeout_seconds", 30) or 30),
            read=float(_remote_client_config.get("read_timeout_seconds", 300) or 300),
            write=float(_remote_client_config.get("write_timeout_seconds", 300) or 300),
            pool=float(_remote_client_config.get("pool_timeout_seconds", 30) or 30),
        ),
        limits=httpx.Limits(
            max_connections=int(_remote_client_config.get("pool_connections", 50) or 50),
            max_keepalive_connections=int(_remote_client_config.get("pool_keepalive_connections", 10) or 10),
            keepalive_expiry=float(_remote_client_config.get("keepalive_expiry", 60) or 60),
        ),
    )
    return _remote_http_client


def _startup_launch_version_capture() -> asyncio.Task:
    """Spawn a background task to capture llama-server and ROCm versions.

    The captured values are stored in the module-level globals
    ``llama_server_version`` and ``rocm_version``.
    Returns the created task.
    """
    loop = asyncio.get_running_loop()

    async def _capture_versions():
        global llama_server_version, rocm_version
        llama_server_version = await _capture_llama_server_version()
        rocm_version = await _capture_rocm_version()
        logger.info(
            "Version info: llama-server=%s, ROCm=%s",
            llama_server_version, rocm_version
        )

    task = loop.create_task(_capture_versions())
    return task


def _startup_podman_migrate():
    """Run one-time podman rootless state reset.

    Kills stale catatonit pause processes, runs ``podman system migrate``,
    and logs the result. Errors are caught and logged — startup continues
    regardless of the outcome.
    """
    try:
        subprocess.run(
            ["pkill", "-9", "catatonit"],
            capture_output=True, timeout=5
        )
        time.sleep(1)
        migrate_result = subprocess.run(
            ["podman", "system", "migrate"],
            capture_output=True, text=True, timeout=30
        )
        if migrate_result.returncode == 0:
            logger.info("podman system migrate completed successfully")
        else:
            logger.warning(
                f"podman system migrate returned {migrate_result.returncode}: "
                f"{migrate_result.stderr.strip()}"
            )
    except FileNotFoundError:
        logger.warning("podman not found in PATH, skipping system migrate")
    except Exception as e:
        logger.warning(f"podman system migrate failed: {e}")


def _startup_launch_default_model_loader() -> asyncio.Task:
    """Spawn a background task to load the default model with retries.

    Reads ``default_model`` and router-mode settings from the current
    module-level ``config``. The task re-attempts loading up to 6 times
    with an increasing delay schedule.
    Returns the created task.
    """
    loop = asyncio.get_running_loop()

    default_model = config.get("default_model", "Qwen")
    router_mode = config.get("server", {}).get("llama_router_mode", False)
    router_preload = config.get("server", {}).get("llama_router_preload", [])
    router_preload_list = list(router_preload) if isinstance(router_preload, list) else []
    if router_mode:
        if "embeddings" not in router_preload_list:
            router_preload_list.append("embeddings")
        if default_model and default_model not in router_preload_list:
            router_preload_list.append(default_model)

    async def _load_default_model():
        """Load the default model with retries, running in the background."""
        global current_model, llama_process, backend_ready
        max_attempts = 6
        retry_delays = [0, 30, 60, 120, 240, 300]
        for attempt, delay in enumerate(retry_delays[:max_attempts], 1):
            if delay > 0:
                logger.info(
                    f"Background retry {attempt}/{max_attempts} for "
                    f"default model '{default_model}' in {delay}s"
                )
                await asyncio.sleep(delay)
            if current_model is not None and not router_mode:
                logger.info("Model already loaded by another request, stopping background loader")
                return
            try:
                if router_mode:
                    # LP-0MW3EE9Y1001Q65O: launch-authority gate before the
                    # router adopt-or-spawn decision — a foreign backend is
                    # reported and refused, never adopted or spawned against.
                    if llama_process is None or llama_process.poll() is not None:
                        try:
                            import proxy.server as _authority_srv
                            from proxy import launch_authority as _launch_authority

                            if not _launch_authority.check_launch_authority(
                                _authority_srv
                            ):
                                return
                        except Exception:
                            pass
                    _adopted_router = False
                    if llama_process is None:
                        # LP-0MUCEFCL6001ZXYN: adopt a router-mode
                        # llama-server preserved across a proxy-only restart
                        # instead of spawning a duplicate.
                        try:
                            import proxy.lifecycle as _lc
                            import proxy.server as _srv_mod

                            _adopted_router = await _lc._try_adopt_running_llama_server(
                                _srv_mod, None, router_mode=True
                            )
                            if _adopted_router:
                                llama_process = _srv_mod.llama_process
                        except Exception:
                            _adopted_router = False
                    if llama_process is None or llama_process.poll() is not None:
                        llama_process = start_llama_server(None)
                        if llama_process is None:
                            raise RuntimeError("Failed to start router-mode llama-server")
                    if not await wait_for_llama_server(config.get("server", {}).get("llama_startup_timeout", 300)):
                        raise RuntimeError("Router-mode llama-server failed to become ready")
                    backend_ready = True
                    # LP-0MUCEFCAT005NFNN: arm the cold window only when the
                    # server was freshly started — an adopted server keeps its
                    # warm cache and must not be throttled.
                    if not _adopted_router:
                        try:
                            cold_start.note_model_loaded()
                        except Exception:
                            pass
                    # LP-0MW3EEBX5008YA82: prove the log source is live before
                    # declaring startup complete (container-aware, bounded by
                    # the configured window, never restarts the backend).
                    try:
                        import proxy.lifecycle as _lc

                        await _lc.ensure_log_liveness(_srv_mod)
                    except Exception:
                        pass

                    resolved = []
                    if router_preload_list:
                        resolved = [get_local_model_name(name) or name for name in router_preload_list]
                        if not await router_preload_models(resolved):
                            raise RuntimeError(f"Router preload failed for {router_preload_list}")
                        logger.info(f"Router preload complete: {router_preload_list}")
                        current_model = _select_current_model_from_preload(resolved)

                    return

                if await ensure_model_loaded(default_model):
                    backend_ready = True
                    # LP-0MUCEFCAT005NFNN: default model just loaded at
                    # startup — arm the cold window.
                    try:
                        cold_start.note_model_loaded()
                    except Exception:
                        pass
                    # LP-0MW3EEBX5008YA82: prove the log source is live before
                    # declaring startup complete (container-aware, bounded by
                    # the configured window, never restarts the backend).
                    try:
                        import proxy.lifecycle as _lc
                        import proxy.server as _srv_mod

                        await _lc.ensure_log_liveness(_srv_mod)
                    except Exception:
                        pass
                    logger.info(f"Default model '{default_model}' loaded successfully")
                    return
            except Exception as e:
                logger.error(f"Exception loading default model (attempt {attempt}): {e}")
            logger.warning(f"Attempt {attempt}/{max_attempts} to load default model failed")
        logger.error(
            f"All attempts exhausted for default model '{default_model}'. "
            f"Model will be loaded on first matching request."
        )

    task = loop.create_task(_load_default_model())
    return task


def _startup_launch_tts_server():
    """Start the qwentts TTS server in the background.

    Uses the configured tts_start_script (default proxy/scripts/start-qwentts.sh)
    to launch the tts-server binary. The server is started asynchronously and
    health-check is performed by the caller.
    """
    global tts_process
    from .lifecycle import start_tts_server, wait_for_tts_server
    loop = asyncio.get_running_loop()

    async def _launch():
        global tts_process
        try:
            server_cfg = config.get("server", {})
            tts_enabled = server_cfg.get("tts_enabled", True)
            if not tts_enabled:
                logger.info("TTS server is disabled via config (tts_enabled=false)")
                return

            tts_process = start_tts_server()
            if tts_process is None:
                logger.warning("TTS server failed to start")
                return

            tts_port = int(server_cfg.get("tts_server_port", 8081))
            if await wait_for_tts_server(tts_port, timeout=30):
                logger.info(f"TTS server is ready on port {tts_port}")
            else:
                logger.warning(f"TTS server did not become ready on port {tts_port} within timeout")
        except Exception:
            logger.exception("Exception during TTS server startup")

    task = loop.create_task(_launch())
    return task


def _startup_launch_watchdog_tasks():
    """Spawn the backend watchdog, TTS watchdog, and model health background loops.

    Skips creation if any task is already set (guards against
    double-initialization).
    """
    global backend_watchdog_task, tts_watchdog_task, model_health_task
    global death_capture_task
    loop = asyncio.get_running_loop()
    if backend_watchdog_task is None:
        backend_watchdog_task = loop.create_task(_backend_watchdog_loop())
    if tts_watchdog_task is None:
        tts_watchdog_task = loop.create_task(_tts_watchdog_loop())
    if model_health_task is None:
        model_health_task = loop.create_task(_router_model_health_loop())
    if death_capture_task is None:
        from .death_capture import death_capture_loop

        death_capture_task = loop.create_task(death_capture_loop())


def _startup_restore_provider_state() -> tuple[int, int]:
    """Restore persisted provider cooldowns and usage-limit quarantine.

    Best-effort: the loader is corruption-tolerant and never raises, but this
    wrapper additionally swallows any unexpected error so a bad state file can
    never block proxy startup. The loader logs the restored entry counts at
    INFO (``provider-state: restored N cooldown entries and M usage-limit
    quarantine entries``) — see LP-0MUI6KB67005X44B.

    Returns:
        ``(restored_cooldowns, restored_quarantine)``; ``(0, 0)`` when the
        restore fails.
    """
    try:
        return load_provider_state()
    except Exception:
        logger.warning(
            "Failed to restore provider availability state; starting with "
            "empty cooldown/quarantine state",
            exc_info=True,
        )
        return (0, 0)


def _startup_restore_prefill_eta_calibration() -> tuple[int, int]:
    """Restore persisted prefill-ETA calibration windows (LP-0MXRHA4W70039U80 AC1).

    Configures the module's snapshot target (or leaves persistence disabled
    when the env override resolves an unusable path) and reloads the sample
    windows so a restart keeps the admission guard calibrated — the 2026-12-17
    00:53 restart wiped the windows and repriced every dispatch probe with the
    cold prior. Best-effort: the loader is corruption-tolerant and never
    raises, and this wrapper additionally swallows any unexpected error so a
    bad state file can never block proxy startup.

    Returns:
        ``(restored_mixed, restored_cold)`` window counts; ``(0, 0)`` when the
        restore fails or no snapshot exists.
    """
    try:
        from proxy.prefill_eta import (
            configure_calibration_state,
            default_calibration_state_file,
            load_calibration_state,
        )

        configure_calibration_state(default_calibration_state_file())
        return load_calibration_state()
    except Exception:
        logger.warning(
            "Failed to restore prefill-ETA calibration; starting from the "
            "fresh-process cold prior",
            exc_info=True,
        )
        return (0, 0)


def _startup_launch_persistence_tasks():
    """Load persisted counts and spawn background persist/broadcast loops."""
    global counts_persist_task, tokens_persist_task, periodic_broadcast_task
    load_counts()
    load_token_counts()
    _startup_restore_provider_state()
    _startup_restore_prefill_eta_calibration()
    try:
        loop = asyncio.get_running_loop()
        if counts_persist_task is None:
            counts_persist_task = loop.create_task(_counts_persist_loop())
        if tokens_persist_task is None:
            tokens_persist_task = loop.create_task(_tokens_persist_loop())
        if periodic_broadcast_task is None:
            periodic_broadcast_task = loop.create_task(_periodic_broadcast_loop())
    except RuntimeError:
        pass


def _startup_start_session_cleanup():
    """Start the session manager's periodic cleanup task
    and register the session-eviction → lease-release callback."""
    try:
        # Register eviction callback so dispatch leases are released
        # when sessions expire/are evicted (LP-0MRHV4UYE0013F6P).
        session_manager.set_eviction_callback(_release_lease_on_session_eviction)
    except Exception as e:
        logger.warning(f"Failed to register eviction callback: {e}")
    try:
        session_manager.start_cleanup_task()
    except Exception as e:
        logger.warning(f"Failed to start session cleanup task: {e}")


def _startup_start_dispatch_cleanup():
    """Start the dispatch lease cleanup background task.

    Skips creation if ``_dispatch_cleanup_task`` is already set.
    """
    global _dispatch_cleanup_task
    if _dispatch_cleanup_task is None:
        try:
            loop = asyncio.get_running_loop()
            _dispatch_cleanup_task = loop.create_task(_dispatch_cleanup_loop())
            logger.info("Dispatch lease cleanup task started")
        except Exception as e:
            logger.warning(f"Failed to start dispatch lease cleanup task: {e}")


def _startup_launch_slot_metrics_sampler():
    """Start the slot-occupancy sampler for the Prometheus surface.

    Publishes ``llama_slots_total`` / ``llama_slots_busy`` /
    ``llama_slot_busy{slot}`` / ``llama_slots_in_flight_tasks`` and the
    ``llama_slots_sample_timestamp_seconds`` heartbeat on ``/metrics``
    (LP-0MVT1O0VG00905EL), so "the GPU drew 115 W" can be attributed to
    llama-server work.

    Only started when ``prometheus_client`` is importable (``metrics._enabled``):
    without the client the gauges are no-ops, so polling ``/slots`` every
    interval would add load for series nobody can scrape. Skips creation when a
    sampler is already running, and never blocks startup — a failure is logged
    and leaves the task unset.
    """
    global slot_metrics_task
    if slot_metrics_task is not None:
        return
    try:
        if not metrics._enabled:
            logger.info(
                "Slot occupancy sampler not started: prometheus_client is not "
                "installed"
            )
            return
        from proxy.observability import _slot_metrics_loop

        loop = asyncio.get_running_loop()
        slot_metrics_task = loop.create_task(_slot_metrics_loop())
    except Exception as e:
        logger.warning("Failed to start the slot occupancy sampler: %s", e)
        slot_metrics_task = None


def _shutdown_stop_slot_metrics_sampler():
    """Cancel the slot-occupancy sampler task."""
    global slot_metrics_task
    if slot_metrics_task is not None:
        try:
            slot_metrics_task.cancel()
        except Exception:
            pass
        slot_metrics_task = None


def _startup_launch_recording_prune():
    """Start the session-recording retention prune task (non-blocking).

    The prune loop runs once immediately on startup and then on a periodic
    interval. Skips creation when already running, and never blocks startup:
    failures are logged and the task is left unset so startup continues
    (LP-0MT2TC3PB005H1RD).
    """
    global _recording_prune_task
    if _recording_prune_task is not None:
        return
    try:
        loop = asyncio.get_running_loop()
        _recording_prune_task = loop.create_task(_recording_prune_loop())
        logger.info("Session recording prune task started")
    except Exception as e:
        logger.warning(
            "Failed to start session recording prune task: %s", e
        )
        _recording_prune_task = None


async def _recording_prune_loop(
    interval_seconds: float | None = None,
) -> None:
    """Periodically prune recordings older than the retention window.

    Runs once immediately so startup cleans up any files that aged out
    while the proxy was stopped, then re-runs on an interval derived from
    the ``session_recording.prune_interval_seconds`` config (default
    DEFAULT_PRUNE_INTERVAL_SECONDS). When retention is disabled
    (``retention_days <= 0``) the loop exits without pruning
    (LP-0MT2TC3PB005H1RD).
    """
    try:
        from proxy.session_recorder import (
            DEFAULT_PRUNE_INTERVAL_SECONDS,
            SessionRecorder,
        )

        recorder = SessionRecorder.from_config(config)
        if recorder.retention_days <= 0:
            logger.info(
                "Session recording pruning disabled "
                "(session_recording.retention_days=%s)",
                recorder.retention_days,
            )
            return
        if interval_seconds is None:
            interval_seconds = recorder.prune_interval_seconds or DEFAULT_PRUNE_INTERVAL_SECONDS

        # Immediate start: prune anything that aged out while stopped.
        try:
            stats = await recorder.prune_older_than(recorder.retention_days)
            logger.info(
                "Session recording startup prune: %d file(s) deleted, "
                "%d dir(s) removed",
                stats.get("files_deleted", 0),
                stats.get("dirs_removed", 0),
            )
        except Exception as exc:
            logger.warning("Session recording startup prune failed: %s", exc)

        while True:
            await asyncio.sleep(interval_seconds)
            try:
                stats = await recorder.prune_older_than(recorder.retention_days)
                if stats.get("files_deleted") or stats.get("dirs_removed"):
                    logger.info(
                        "Session recording prune: %d file(s) deleted, "
                        "%d dir(s) removed",
                        stats.get("files_deleted", 0),
                        stats.get("dirs_removed", 0),
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Session recording prune failed: %s", exc)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("Session recording prune loop error: %s", exc)


def _shutdown_stop_recording_prune():
    """Cancel the session-recording retention prune task."""
    global _recording_prune_task
    if _recording_prune_task is not None:
        try:
            _recording_prune_task.cancel()
        except Exception:
            pass
        _recording_prune_task = None


def _startup_launch_quota_poller():
    """Start the proactive OpenCode quota poller (LP-0MVF7KEG7007C8MF).

    Polls ``GET /v1/usage`` per distinct ``opencode-*`` account on the
    configured interval and caches the derived quota state in
    :mod:`proxy.quota_state`. Best-effort and non-blocking: a failed poll
    (or a failure to start) must never break proxy startup.
    """
    try:
        from proxy.lifecycle import start_quota_poller

        start_quota_poller(config)
    except Exception as e:
        logger.warning("Failed to start the quota poller: %s", e)


async def _shutdown_quota_poller():
    """Cancel the background quota poller on shutdown."""
    try:
        from proxy.lifecycle import stop_quota_poller

        await stop_quota_poller()
    except Exception as e:
        logger.warning("Failed to stop the quota poller: %s", e)


def _startup_launch_disconnect_reaper():
    """Start the CLOSE-WAIT disconnect reaper background loop.

    Cancels in-flight request tasks whose client disconnected mid-request,
    so abandoned sockets do not accumulate in CLOSE-WAIT
    (LP-0MSNM9UCC002CHYU).
    """
    global _disconnect_reaper
    try:
        from proxy.disconnect_reaper import DisconnectReaper
        reaper = DisconnectReaper()
        _disconnect_reaper = reaper
        import asyncio
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(reaper.start())
        except RuntimeError:
            # No running loop (sync call path) — the lifespan caller runs
            # inside a loop, so this is a defensive fallback only.
            pass
        logger.info("Disconnect reaper: started")
    except Exception as e:
        logger.warning("Failed to start disconnect reaper: %s", e)


async def _shutdown_disconnect_reaper():
    """Stop the disconnect reaper and clear its registry."""
    global _disconnect_reaper
    if _disconnect_reaper is not None:
        await _disconnect_reaper.stop()
        _disconnect_reaper = None


def _startup_register_session_routes(app):
    """Register session recording admin routes on the FastAPI app.

    Errors are caught and logged — startup continues even if route
    registration fails.
    """
    try:
        from proxy.ui import list_session_recording_routes
        list_session_recording_routes(app)
    except Exception as e:
        logger.warning(f"Failed to register session recording routes: {e}")


# ---------------------------------------------------------------------------
# Extracted shutdown phase helpers
# ---------------------------------------------------------------------------


def _shutdown_stop_session_cleanup():
    """Stop the session manager's periodic cleanup task."""
    try:
        session_manager.stop_cleanup_task()
    except Exception:
        pass


async def _shutdown_cleanup_tasks():
    """Cancel and await the dispatch lease cleanup, watchdog, and TTS watchdog tasks.

    Sets each task reference to ``None`` after completion.
    """
    global _dispatch_cleanup_task, backend_watchdog_task, tts_watchdog_task
    global death_capture_task
    if _dispatch_cleanup_task is not None:
        _dispatch_cleanup_task.cancel()
        try:
            await _dispatch_cleanup_task
        except (Exception, asyncio.CancelledError):
            pass
        _dispatch_cleanup_task = None

    if backend_watchdog_task is not None:
        backend_watchdog_task.cancel()
        try:
            await backend_watchdog_task
        except (Exception, asyncio.CancelledError):
            pass
        backend_watchdog_task = None

    if tts_watchdog_task is not None:
        tts_watchdog_task.cancel()
        try:
            await tts_watchdog_task
        except (Exception, asyncio.CancelledError):
            pass
        tts_watchdog_task = None

    if death_capture_task is not None:
        death_capture_task.cancel()
        try:
            await death_capture_task
        except (Exception, asyncio.CancelledError):
            pass
        death_capture_task = None


async def _shutdown_http_client():
    """Close both HTTP clients and clear their references."""
    global _http_client, _remote_http_client
    if _http_client is not None:
        try:
            await _http_client.aclose()
        except Exception:
            pass
        _http_client = None
    if _remote_http_client is not None:
        try:
            await _remote_http_client.aclose()
        except Exception:
            pass
        _remote_http_client = None


def _shutdown_llama_server():
    """Reset backend-ready flag and stop the local llama-server process."""
    global backend_ready
    backend_ready = False
    stop_llama_server()


def _shutdown_tts_server():
    """Stop the qwentts TTS server process."""
    stop_tts_server()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler.

    High-level orchestration that delegates startup/shutdown phases to
    extracted helper functions for clarity and maintainability.
    """
    global llama_process

    # ------------------------------------------------------------------ #
    # Startup phase
    # ------------------------------------------------------------------ #
    # LP-0MXAB72LA0041NM3: fail closed if a shadowing prometheus_client module
    # is active. The repo-root pytest stub satisfies the attribute probes in
    # proxy.metrics, so without this check the proxy would start and serve a
    # fixed fake /metrics payload while `up` reports 1 — silently disabling
    # every proxy alert and the GPU-workload recording rule. Honest absence
    # (client not installed) keeps the existing "metrics disabled" path.
    from proxy import prometheus_guard as _prometheus_guard

    _prom_client_status, _prom_client_detail = (
        _prometheus_guard.assert_real_prometheus_client(allow_absent=True)
    )
    logger.info(
        "prometheus_client (%s): %s", _prom_client_status, _prom_client_detail
    )
    _startup_config_logging()
    # AC17 (LP-0MVUH9PUU005HVS4): name the active X-Local-Preference vocabulary,
    # its default and the retired values so a deploy can be proven from
    # proxy.log alone. One line per process (the helper is idempotent).
    try:
        from proxy import admission_reserve as _pref_vocab

        _pref_vocab.log_vocabulary_banner()
    except Exception:  # pragma: no cover - a banner must never block startup
        pass
    _startup_initialize_backend_state()
    _startup_create_http_client(config)
    _startup_create_remote_http_client(config)
    _startup_launch_version_capture()
    _startup_podman_migrate()
    _startup_launch_default_model_loader()
    _startup_launch_tts_server()
    _startup_launch_watchdog_tasks()
    _startup_launch_persistence_tasks()
    _startup_start_session_cleanup()
    _startup_start_dispatch_cleanup()
    _startup_register_session_routes(app)
    _startup_launch_disconnect_reaper()
    _startup_launch_recording_prune()
    _startup_launch_quota_poller()
    _startup_launch_slot_metrics_sampler()

    # Record the monotonic start time for the startup-ramp gate.
    global PROXY_START_TIME
    PROXY_START_TIME = time.monotonic()
    # Resolve and propagate the startup_ramp config (extracted from the
    # retired mode module, LP-0MVDT94F0003VHUA AC4).
    from proxy import startup_ramp as _ramp_mod

    _server_cfg = config.get("server", {}) if isinstance(config, dict) else {}
    _ramp_mod.set_startup_ramp_config(_ramp_mod._startup_ramp_config_section(_server_cfg))

    # Cardinality cap for the bounded per-host lease accounting
    # (LP-0MX3VLSBB004VPNR). Fail-open: a bad/missing value keeps the module's
    # own default rather than blocking startup.
    try:
        from proxy import lease_hosts as _lease_hosts_mod

        _effective_hosts_max = _lease_hosts_mod.configure(
            _server_cfg.get("local_lease_hosts_max")
        )
        logger.info(
            "Per-host lease accounting cap: %s hosts", _effective_hosts_max
        )
    except Exception:
        logger.warning(
            "Per-host lease accounting configuration failed; using default cap",
            exc_info=True,
        )

    yield

    # ------------------------------------------------------------------ #
    # Shutdown phase
    # ------------------------------------------------------------------ #
    logger.info("Shutting down LLama Proxy Server")
    _shutdown_stop_session_cleanup()
    _shutdown_stop_recording_prune()
    _shutdown_stop_slot_metrics_sampler()
    await _shutdown_cleanup_tasks()
    await _shutdown_quota_poller()
    _shutdown_tts_server()
    await _shutdown_http_client()
    _shutdown_llama_server()
    await _shutdown_disconnect_reaper()
    _startup_release_instance_lock()


app = FastAPI(
    title="LLama Proxy Server",
    description="Proxy server for routing OpenAI API requests",
    lifespan=lifespan
)

# Register the CLOSE-WAIT disconnect-reaper middleware (LP-0MSNM9UCC002CHYU).
app.add_middleware(DisconnectReaperMiddleware)

# Register the downstream write-stall guard (LP-0MVWZ9CH6006NW1H). Added AFTER
# the reaper so it is the OUTERMOST wrapper: it must see every ``send`` —
# including the responses the inner middleware stack renders during unwinding.
# The reaper handles a client that has gone; this handles a client that is
# still connected but has stopped reading, which is_disconnected() never sees.
from proxy.client_stall_guard import ClientStallGuardMiddleware  # noqa: E402

app.add_middleware(ClientStallGuardMiddleware)

# Include handlers from the extracted handlers module
from . import handlers  # noqa: E402

app.include_router(handlers.router)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return await _ui_index(request)

@app.get("/events")
async def status_events():
    return await _ui_status_events()

def _resolve_log_path(source: str = "proxy") -> Path:
    """Resolve the log file path for a given source.

    Args:
        source: Either 'proxy' for proxy.log or 'llama' for llama-server.log

    Returns:
        Path to the requested log file
    """
    if source == "llama":
        if log_dir:
            return log_dir / "llama-server.log"
        else:
            return Path(__file__).parent / "logs" / "llama-server.log"
    else:
        if log_dir:
            return log_dir / "proxy.log"
        else:
            return Path(__file__).parent / "logs" / "proxy.log"


@app.get("/logs/tail")
async def tail_logs(
    request: Request,
    lines: int = 100,
    source: str = "proxy",
    slot: int | None = None,
    session: str | None = None,
):
    return await _ui_tail_logs(request, lines, source, slot, session)

@app.get("/logs/tail/slot")
async def tail_slot_logs(
    request: Request,
    lines: int = 100,
    slot: int = 0,
    session: str | None = None,
):
    return await _ui_tail_slot_logs(request, lines, slot, session)


@app.get("/logs")
async def view_logs(request: Request):
    return await _ui_view_logs(request)


@app.get("/logs/prompt-log")
async def prompt_log_recent(request: Request, limit: int | None = None):
    """Recent prompt-log window for the Prompt Log tab (LP-0MVP79OBP002G6Z1)."""
    return await _ui_prompt_log_recent(request, limit)

@app.post("/v1/embeddings")
async def create_embeddings(request: Request):
    return await _ui_create_embeddings(request)


@app.api_route(
    "/v1/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"]
)
async def proxy_openai_api(request: Request, path: str):
    return await _ui_proxy_openai_api(request, path)

@app.post("/admin/switch-model/{model_name}")
async def switch_model(model_name: str):
    return await _ui_switch_model(model_name)


@app.get("/debug/prompt")
async def debug_prompt(request: Request, alias: str = "", full: bool = False):
    """Debug endpoint to inspect resolved prompt for a given alias.

    Gated by server.debug config flag or localhost access.
    Returns {
        alias, resolved: bool, mode, source_path, content_preview, size_bytes
    }
    """
    from proxy.prompt_resolver import resolve_system_prompt

    debug_mode = config.get("server", {}).get("debug", False)
    client_host = request.client.host if request.client else ""
    is_local = client_host in ("127.0.0.1", "::1", "localhost")

    if not debug_mode and not is_local:
        raise HTTPException(status_code=403, detail="Debug endpoint is not enabled")

    if not alias:
        raise HTTPException(status_code=400, detail="Query parameter 'alias' is required")

    model_cfg = get_model_config(alias)
    if model_cfg is None:
        return JSONResponse({
            "alias": alias,
            "resolved": False,
            "mode": None,
            "source_path": None,
            "content_preview": None,
            "size_bytes": None,
            "reason": "Model config not found",
        })

    prompt_result = resolve_system_prompt(alias, model_cfg)

    if prompt_result is None:
        return JSONResponse({
            "alias": alias,
            "resolved": False,
            "mode": model_cfg.get("system_prompt", {}).get("mode") if isinstance(model_cfg.get("system_prompt"), dict) else None,
            "source_path": None,
            "content_preview": None,
            "size_bytes": None,
            "reason": "No prompt file found or configured",
        })

    content = prompt_result["content"]
    content_bytes = content.encode("utf-8")
    size_bytes = len(content_bytes)

    if full and debug_mode:
        content_preview = content
    else:
        content_preview = content[:200] + ("..." if len(content) > 200 else "")

    return JSONResponse({
        "alias": alias,
        "resolved": True,
        "mode": prompt_result["mode"],
        "source_path": prompt_result["source"],
        "content_preview": content_preview,
        "size_bytes": size_bytes,
    })


def main():
    """Main entry point."""
    import argparse
    import os

    import uvicorn

    parser = argparse.ArgumentParser(description="LLM proxy server")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help=(
            "Enable verbose per-chunk SSE logging (STREAM CHUNK lines at INFO "
            "level). Equivalent to LLAMA_PROXY_VERBOSE=1 or config "
            "logging.verbose_chunks: true."
        ),
    )
    args, _ = parser.parse_known_args()
    if args.verbose:
        os.environ["LLAMA_PROXY_VERBOSE"] = "1"

    # Load config for server settings
    cfg = load_config()
    server_cfg = cfg.get("server", {})

    host = server_cfg.get("host", "0.0.0.0")
    port = server_cfg.get("port", 8000)

    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
        # Close keep-alive sockets whose client has gone idle, and bound the
        # graceful-shutdown drain. Prevents CLOSE-WAIT socket accumulation
        # from abandoned connections (LP-0MSNM9UCC002CHYU).
        timeout_keep_alive=server_cfg.get("timeout_keep_alive", 5),
        timeout_graceful_shutdown=server_cfg.get("timeout_graceful_shutdown", 30),
    )


# ---------------------------------------------------------------------------
# Backward-compatibility re-exports for tests that import these from server
# ---------------------------------------------------------------------------
from .handlers import (  # noqa: E402, F401
    admin_clear_usage_limit,
    admin_delete_session,
    admin_dump_counts,
    admin_metrics,
    admin_reset_counts,
    admin_stop_server,
    get_llama_local_status,
    health_check,
    list_models,
    prometheus_metrics,
    reload_config,
)
from .lifecycle import (  # noqa: E402, F401
    _attempt_router_self_heal,
    _attempt_tts_self_heal,
    _backend_recovery_snapshot,
    _backend_watchdog_loop,
    _call_with_backend_retries,
    _compute_adaptive_timeout,
    _compute_retry_delay,
    _dec_model_switch_refcount,
    _estimate_prompt_tokens,
    _extract_model_port_from_args,
    _extract_router_model_ids,
    _get_tts_self_heal_max_attempts,
    _get_tts_watchdog_interval,
    _inc_model_switch_refcount,
    _is_retryable_backend_exception,
    _is_self_healing_active,
    _kill_process_group,
    _model_loading_response,
    _probe_backend_reachable,
    _probe_model_instance,
    _prune_recovery_attempts,
    _resolve_slot_model_name,
    _router_model_health_loop,
    _self_heal_retry_after_seconds,
    _self_healing_response,
    _should_force_full_prompt,
    _tts_recovery_snapshot,
    _tts_watchdog_loop,
    _worker_process_unhealthy,
    ensure_model_loaded,
    get_local_model_name,
    get_model_config,
    restart_services,
    rotate_llama_logs,
    router_is_model_loaded,
    router_list_models,
    router_load_model,
    router_preload_models,
    router_wait_for_model,
    schedule_background_load,
    start_llama_server,
    stop_llama_server,
    stop_tts_server,
    wait_for_llama_server,
)
from .observability import (  # noqa: E402, F401
    _classify_backend_exception,
    _counts_file_path,
    _counts_persist_loop,
    _increment_count,
    _increment_count_multi,
    _increment_tokens,
    _periodic_broadcast_loop,
    _record_backend_signal,
    _token_file_path,
    _tokens_persist_loop,
    backend_signal_counts,
    broadcast_status,
    broadcast_status_sync,
    load_counts,
    load_token_counts,
    log_tail_clients,
    query_llama_status,
    save_counts,
    save_counts_sync,
    save_token_counts,
    save_token_counts_sync,
    sse_clients,
)
from .provider import (  # noqa: E402, F401
    _is_connection_error,
    _is_http_error_status,
    _is_provider_unavailable,
    _is_slot_exhaustion_response,
    _parse_retry_after,
    _provider_unavailable_until,
    load_provider_state,
    mark_provider_unavailable,
    proxy_with_fallback,
    proxy_with_remote_fallback,
    resolve_provider,
)
from .router import (  # noqa: E402, F401
    log_request,
    log_response,
    log_response_chunk,
    proxy_to_local,
    proxy_to_remote,
)
from .router_helpers import (  # noqa: E402
    _non_embed_model_ids,
)
from .session import (  # noqa: E402, F401
    ContentOnlyConsoleHandler,
    SessionSingleFlightCoordinator,
    SessionSingleFlightRejectedError,
    SlotLockCoordinator,
    _build_slot_context,
    _call_slot_endpoint,
    _classify_delta_routing,
    _detect_restore_signal_from_llama_log,
    _detect_restore_signal_from_log_slice,
    _ensure_slot_dir,
    _has_explicit_restore_signal,
    _invalidate_session_and_slot,
    _log_session_header_resolution,
    _record_delta_payload_bytes,
    _record_guardrail_cutoff,
    _record_restore_fallback,
    _record_restore_success,
    _record_session_invalidation,
    _record_single_flight_queue,
    _record_single_flight_reject,
    _resolve_session_id_header,
    _restore_slot_snapshot,
    # Session coordination helpers
    _sanitize_session_id,
    _save_slot_snapshot,
    _should_cutoff_for_repetition,
    _should_invalidate_on_guardrail,
    _slot_filename_for_session,
    _slot_id_for_session,
    _slot_persistence_enabled,
    evaluate_stream_guardrail,
    extract_streamed_content_from_chunk,
    merge_session_history_for_update,
    session_guardrail_observability,
    session_restore_observability,
    session_single_flight_coordinator,
    session_single_flight_observability,
    slot_lock_coordinator,
)
from .ui import (  # noqa: E402
    create_embeddings as _ui_create_embeddings,
)
from .ui import (  # noqa: E402
    index as _ui_index,
)
from .ui import (  # noqa: E402
    prompt_log_recent as _ui_prompt_log_recent,
)
from .ui import (  # noqa: E402
    proxy_openai_api as _ui_proxy_openai_api,
)
from .ui import (  # noqa: E402
    status_events as _ui_status_events,
)
from .ui import (  # noqa: E402
    switch_model as _ui_switch_model,
)
from .ui import (  # noqa: E402
    tail_logs as _ui_tail_logs,
)
from .ui import (  # noqa: E402
    tail_slot_logs as _ui_tail_slot_logs,
)
from .ui import (  # noqa: E402
    view_logs as _ui_view_logs,
)
from .utils import (  # noqa: E402, F401
    _call_with_empty_retry,
    _extract_assistant_content,
    _extract_assistant_content_from_sse,
    _extract_delta_text_from_sse_chunk,
    _extract_tool_call_from_reasoning,
    _get_tiktoken_encoding_for_model,
    _is_empty_response,
    _normalize_outgoing_headers,
    count_text_tokens,
    load_config,
    load_merged_config,
    normalize_provider_name,
    setup_logging,
)

if __name__ == "__main__":
    main()
