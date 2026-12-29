"""
Observability Module

Centralizes backend signal tracking (connect/read/timeout/other failures),
SSE client management for real-time status and log tail broadcasts, and
exception classification for observability.

Uses a lazy server import (_srv()) to access module-level state without
circular import issues.

Shared HTTP helpers for llama-server queries
--------------------------------------------

The module exposes several helpers that were extracted from the duplicated
HTTP JSON parsing and URL building patterns found in both
``query_llama_status()`` (here) and ``get_llama_local_status()``
(``handlers.py``):

- ``_safe_parse_json_response(response)`` — Defensive JSON parsing with
  async/sync ``.json()`` → ``.text`` → ``json.loads()`` fallback.
- ``_build_llama_url(llama_port, endpoint)`` — URL builder for llama-server
  endpoints.
- ``_query_slots(client, llama_port, timeout)`` — Query the ``/slots``
  endpoint, returning ``(available_slots, total_slots)``. Records the last
  successful counts (``_last_slot_counts_cache``) and increments
  ``llama_slots_query_failures_total`` on failure (graceful degradation,
  LP-0MSVP7XJ6008QPKX). Reads inside :func:`slots_read_scope` share one
  snapshot with ``_query_slots_detail``, so a poll performs at most one
  upstream fetch and the counts pair cannot disagree with the detail
  (LP-0MVVXGLTM008ROJ9).
- ``last_known_slot_counts()`` — Last successful ``(available, total)`` when
  fresh (bounded by ``SLOT_COUNTS_STALE_AFTER_SECONDS``), served by the
  status endpoint when a fresh ``/slots`` query fails so orchestrators see
  known capacity instead of ``total_slots=0``.
- ``_query_slots_detail(llama_port, timeout, model)`` — Query the ``/slots``
  endpoint with an optional ``model`` query parameter, returning a list of
  per-slot dicts with keys ``slot_id``, ``is_processing``, ``n_decoded``,
  ``context_tokens`` (prefill progress) and ``cached_prefix_tokens``
  (resident prefix; LP-0MXUAJQS60060IO4).
  Both query helpers derive their values from one shared payload via
  ``derive_slots_from_payload()`` (LP-0MVVXGLTM008ROJ9).
- ``_query_slots_progress(llama_port, timeout, model)`` — Query the ``/slots``
  endpoint and return a dict mapping slot id -> prefill state
  ``{"progress": int|None, "processing": bool}`` where *progress* is the max
  of ``n_past`` / ``n_prompt_tokens_processed`` (older llama.cpp builds) and
  *processing* is the slot's ``is_processing`` flag (the only per-slot
  liveness signal llama.cpp b8782 still exposes), used by the
  prefill-progress dispatch-lease extension (LP-0MSE05J53004C6EL,
  LP-0MSUO5Z0K007HBSS).
- ``_sample_slot_occupancy(srv)`` / ``_slot_metrics_loop()`` — slot-occupancy
  sampler (LP-0MVT1O0VG00905EL): publishes total/busy/per-slot/in-flight slot
  gauges and a last-successful-sample heartbeat on the proxy's ``/metrics``,
  sampling through the coalesced path at
  ``server.llama_slot_metrics_interval_seconds`` (default 10 s). A failed
  ``/slots`` query publishes nothing, so a gap is visible instead of looking
  like an idle GPU.

See LP-0MR6Y11OP005UHIH for the consolidation rationale.
"""

import asyncio
import contextlib
import contextvars
import errno
import functools
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


# ---------------------------------------------------------------------------
# Lazy server import — avoids circular imports when server.py imports us
# ---------------------------------------------------------------------------
def _srv():
    import proxy.server as _m
    return _m


# ===================================================================
# Backend signal counters (connect/read/timeout/other/concurrency)
# ===================================================================

backend_signal_counts: dict = {
    "connect_failures": 0,
    "read_failures": 0,
    "timeout_failures": 0,
    "other_failures": 0,
    "concurrency_rejects": 0,
    "gpu_wedge": 0,
    "grandfathered": 0,
    "context_too_large": 0,  # LP-0MTBOX45O005LD1S fast-mode cap skip
    # Per-entry ``max_context_tokens`` ceiling skip (LP-0MVF9N3BV00155RI):
    # mirrors ``context_too_large``; a size mismatch, never a failure signal.
    "provider_context_exceeded": 0,
    # Downstream write stall: the client stopped draining its socket and the
    # response was abandoned after the write-progress deadline
    # (LP-0MVWZ9CH6006NW1H). Not a backend failure — a wedged/absent reader.
    "client_stall": 0,
}


def _record_backend_signal(signal_name: str) -> None:
    """Increment a backend signal counter for observability."""
    srv = _srv()
    try:
        if signal_name in srv.backend_signal_counts:
            srv.backend_signal_counts[signal_name] = (
                int(srv.backend_signal_counts.get(signal_name, 0)) + 1
            )
    except Exception:
        pass


def _classify_backend_exception(exc: Exception) -> str:
    """Map backend transport exceptions to signal buckets."""
    import httpx

    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        return "connect_failures"
    if isinstance(exc, (httpx.ReadError,)):
        return "read_failures"
    if isinstance(exc, (httpx.ReadTimeout, httpx.TimeoutException)):
        return "timeout_failures"
    return "other_failures"


# ===================================================================
# Local-backend reachability skip state (LP-0MW42T6IJ006EQA3)
#
# The 2026-11-05 21:36 incident: a dead llama-server (killed ~15:13) was
# still advertised available, so every request dispatched local and burned
# ~28 s on ``backend_retry_attempts=8`` x chain-hold cycles of deterministic
# ``ConnectError`` (connection refused) before falling to a remote provider.
# The retry loop retried a *deterministic* error — nothing inside the
# backoff horizon can fix a refused connect — and no pre-dispatch check
# consulted the reachability evidence ``/health`` already had.
#
# This module owns the reachability bookkeeping shared by the dispatcher
# (lifecycle.py), the ``/health`` handler (handlers.py) and the routing
# cycle (provider.py):
#
#   - :func:`_is_connection_refused` — deterministic connection-refused
#     detection used by the dispatch fail-fast (AC1).
#   - the skip deadline on the server module
#     (``srv.local_backend_unreachable_until``), armed by a refused local
#     dispatch or a failed reachability probe and cleared by a successful
#     dispatch or probe (AC3 — bounded, so a recovered backend is re-tried
#     promptly, never a permanent quarantine).
#   - :func:`_local_backend_unreachable_remaining_seconds` — the pre-dispatch
#     routing gate combining the armed deadline with the slots-snapshot
#     staleness signal (AC2).
#
# LP-0MWCOMI160011F6C (2026-11-11 starvation): the staleness signal above is
# an observation about *the poll*, not proof the backend is down. After a
# llama-server respawn the ``/slots`` probe failed for 93 minutes while
# ``/health`` reported ``backend_reachable=true`` the whole time, so the
# staleness branch skipped local forever (60 s per call, never probing) and
# starved a healthy idle backend. The gate now refuses to treat a stale
# snapshot alone as unreachability: it requires *corroborating reachability
# evidence* — a probe result (``/health``/``/models`` probe, or a refused
# connect) recorded within ``local_reachability_probe_max_age_seconds``.
# Failing open is the designed outcome: a real attempt re-establishes the
# evidence, and a refused connect fail-fasts and arms the skip as before.
# ===================================================================


def _local_backend_skip_seconds(config: dict | None = None) -> float:
    """TTL (seconds) of the local-backend-unreachable routing skip.

    Reads ``server.local_backend_skip_seconds`` (default 60). The skip is
    bounded so a recovered backend is re-tried promptly (AC3): a real
    dispatcher re-arms it on the next refused attempt, and a fresh
    ``/health`` probe clears it before the TTL when health is being polled.
    """
    server_cfg = {}
    if isinstance(config, dict):
        server_cfg = config.get("server") or {}
        if not isinstance(server_cfg, dict):
            server_cfg = {}
    try:
        val = float(server_cfg.get("local_backend_skip_seconds") or 60)
    except (TypeError, ValueError):
        val = 60.0
    return val if val > 0 else 60.0


def _arm_local_backend_unreachable(config: dict | None = None) -> None:
    """Arm the routing skip: local is not to be dispatched for
    ``local_backend_skip_seconds``.

    Every caller arms the skip on *measured* unreachability — a failed
    reachability probe or a deterministic connection-refused dispatch — so the
    arm also records unreachable evidence for the staleness corroboration of
    :func:`_local_backend_unreachable_remaining_seconds`
    (LP-0MWCOMI160011F6C AC1/AC2).
    """
    try:
        _srv().local_backend_unreachable_until = (
            time.monotonic() + _local_backend_skip_seconds(config)
        )
    except Exception:
        pass
    record_local_backend_reachability(False)


def _clear_local_backend_unreachable() -> None:
    """Clear the routing skip — the backend just proved reachable."""
    try:
        _srv().local_backend_unreachable_until = 0.0
    except Exception:
        pass


def _is_connection_refused(exc: Exception) -> bool:
    """Return True when *exc* is a deterministic connection-refused error.

    A refused connection (``ECONNREFUSED``) is deterministic: the local port
    has no listener and nothing inside the retry/backoff horizon can change
    that, so retrying it only burns latency (AC1). Non-refused connect
    errors (timeouts, DNS, network unreachable) stay retryable. The cause
    chain is walked because httpx attaches the socket error via ``from`` and
    an OSError may or may not be a ``ConnectionRefusedError`` instance.
    """
    if not isinstance(exc, httpx.ConnectError):
        return False
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ConnectionRefusedError):
            return True
        if isinstance(cur, OSError) and cur.errno == errno.ECONNREFUSED:
            return True
        cur = cur.__cause__ or cur.__context__
    return "connection refused" in f"{exc}".lower()


def _record_connection_refused_fail_fast(
    path: str, stream: bool, attempt: int, max_attempts: int, exc: Exception
) -> None:
    """Record, arm and re-raise a deterministic connection-refused error.

    The local dispatch retry loop (``lifecycle._call_with_backend_retries``)
    calls this instead of retrying (LP-0MW42T6IJ006EQA3 AC1): a refused
    connect cannot be fixed by the backoff horizon, so retrying it only burns
    ~28 s per request (8 attempts x chain-hold cycles on 2026-11-05). The
    caller's fallback chain serves the next provider after the raise.

    Effects (all idempotent): the ``connect_failures`` signal is recorded,
    ``backend_ready`` flips to ``False``, the routing skip is armed (AC2/AC3,
    read by the pre-dispatch gate) and a log line naming the fail-fast reason
    is emitted.
    """
    srv = _srv()
    _record_backend_signal("connect_failures")
    try:
        srv.backend_ready = False
    except Exception:
        pass
    _arm_local_backend_unreachable(getattr(srv, "config", None))
    try:
        srv.logger.warning(
            "backend_fail_fast path=%s stream=%s attempt=%s/%s "
            "signal=%s error=%s reason=connection_refused",
            path,
            stream,
            attempt,
            max_attempts,
            "connect_failures",
            type(exc).__name__,
        )
    except Exception:
        pass
    raise exc


# ===================================================================
# Reachability evidence (LP-0MWCOMI160011F6C)
#
# The staleness branch below used to treat an over-age slots snapshot as
# proof of unreachability. Observed 2026-11-11: from 20:55 the ``/slots``
# probe failed on every call (``reason="unknown"``) after a llama-server
# respawn moved the child port, so the counts cache froze; at 300 s of age
# the gate started skipping local and never probed again, starving a healthy
# idle backend for 93 minutes while ``/health`` reported
# ``backend_reachable=true``. A stale *observation* is therefore never used
# alone: the gate needs a reachability probe result recorded inside the probe
# window, which is what makes the skip both evidence-based and self-healing.
# ===================================================================

_local_reachability_probe: tuple[bool, float] | None = None
"""Last measured ``(reachable, monotonic_ts)`` from a reachability probe.

Written by :func:`record_local_backend_reachability` from the ``/health`` /
``/models`` probe (:func:`proxy.lifecycle._probe_backend_reachable`) and from
the fail-fast arm path. Consumed only by the staleness corroboration in
:func:`_local_backend_unreachable_remaining_seconds` (LP-0MWCOMI160011F6C).
"""

_REACHABILITY_LOCK = threading.Lock()


def record_local_backend_reachability(reachable: bool) -> None:
    """Record the outcome of a reachability probe (best-effort).

    A recorder fault must never break a dispatch or a probe, so any exception
    is swallowed.
    """
    global _local_reachability_probe
    try:
        with _REACHABILITY_LOCK:
            _local_reachability_probe = (bool(reachable), time.monotonic())
    except Exception:
        pass


def local_reachability_probe_max_age_seconds(config: dict | None = None) -> float:
    """Freshness window (seconds) for a reachability probe result.

    Reads ``server.local_reachability_probe_max_age_seconds`` (default 60 s —
    the same order as ``local_backend_skip_seconds``, so a skip decided from
    probe evidence is re-decided on the next probe cycle instead of being
    permanent). A non-positive/non-numeric value falls back to the default.
    """
    server_cfg = config.get("server") if isinstance(config, dict) else None
    if not isinstance(server_cfg, dict):
        server_cfg = {}
    try:
        val = float(
            server_cfg.get("local_reachability_probe_max_age_seconds") or 60
        )
    except (TypeError, ValueError):
        val = 60.0
    return val if val > 0 else 60.0


def last_local_backend_reachability(config: dict | None = None) -> bool | None:
    """Recent reachability verdict: ``True``/``False``, or ``None``.

    ``None`` means "not measured recently" — either no probe has run or the
    last result is older than
    :func:`local_reachability_probe_max_age_seconds`. Callers must treat
    ``None`` as *no evidence*, never as unreachable (LP-0MWCOMI160011F6C AC1:
    a missing observation is not a negative one).
    """
    entry = _local_reachability_probe
    if entry is None:
        return None
    reachable, ts = entry
    try:
        if (time.monotonic() - ts) > local_reachability_probe_max_age_seconds(config):
            return None
    except Exception:
        return None
    return reachable


def reset_local_backend_reachability() -> None:
    """Clear the recorded reachability evidence (test isolation)."""
    global _local_reachability_probe
    with _REACHABILITY_LOCK:
        _local_reachability_probe = None


def _local_backend_unreachable_remaining_seconds(config: dict | None = None) -> float:
    """Seconds local routing should keep skipping the backend (0 = usable).

    Two independent signals (AC2):

    1. the armed fail-fast deadline
       (``srv.local_backend_unreachable_until``, set by a refused local
       dispatch or a failed reachability probe);
    2. a slots snapshot older than the configured staleness bound
       (``local_slots_max_snapshot_age_seconds``) **corroborated by negative
       reachability evidence** — a missing snapshot (``None``) is *not*
       evidence of staleness, mirroring :func:`slots_snapshot_too_old`, and a
       stale snapshot alone is no longer treated as unreachability
       (LP-0MWCOMI160011F6C AC1). The corroborating evidence must be recent
       (``local_reachability_probe_max_age_seconds``), which bounds the skip
       by the probe interval (AC2) instead of by a lucky ``/slots`` success.

    Returns 0.0 when neither signal says unreachable, so a healthy backend is
    always dispatched (fail-open).
    """
    srv = _srv()
    try:
        deadline = float(getattr(srv, "local_backend_unreachable_until", 0.0) or 0.0)
        if deadline > 0:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                return remaining
    except Exception:
        pass
    try:
        stamp = last_known_slot_counts_stamp()
        if stamp is not None:
            ceiling = local_slots_max_snapshot_age_seconds(config)
            if slots_snapshot_too_old(max(0.0, time.monotonic() - stamp), ceiling):
                # LP-0MWCOMI160011F6C AC1/AC2: staleness is an observation
                # about the poll, not proof of unreachability. Skip only when
                # a *recent* probe also measured unreachable; otherwise fail
                # open and let the attempt (or the next /health probe)
                # produce fresh evidence.
                if last_local_backend_reachability(config) is False:
                    return _local_backend_skip_seconds(config)
    except Exception:
        pass
    return 0.0


# ===================================================================
# Shared HTTP helpers for llama-server queries
# ===================================================================

async def _safe_parse_json_response(response) -> Any:
    """Parse JSON from an HTTP response, handling async/sync variants and text fallback.

    Uses the pattern from ``query_llama_status()``:
    ``.json()`` (async/sync) → ``.text`` (async/sync) → ``json.loads()``
    with full exception safety.

    Returns the parsed data (dict, list, etc.) or ``None`` if all parse paths
    fail.
    """
    data = None
    if hasattr(response, "json"):
        try:
            maybe = response.json()
            data = await maybe if asyncio.iscoroutine(maybe) else maybe
        except Exception:
            data = None
    if data is None and hasattr(response, "text"):
        try:
            txt = response.text if not asyncio.iscoroutine(response.text) else await response.text
            data = json.loads(txt)
        except Exception:
            data = None
    return data


def _build_llama_url(llama_port: int, endpoint: str, base_url: str | None = None) -> str:
    """Build a URL for a llama-server endpoint.

    Args:
        llama_port: The port llama-server is listening on. Ignored when
            *base_url* is provided (LP-0MRPILSMW004T4H8).
        endpoint: The API path (e.g. ``"/slots"``). A leading slash is
            added if missing.
        base_url: Optional full server base URL (e.g.
            ``http://192.168.0.199:8080``) for multi-backend deployments.
            When provided, the URL is built from it instead of
            ``http://localhost:{llama_port}``.
    """
    if not endpoint.startswith("/"):
        endpoint = "/" + endpoint
    if base_url:
        return f"{base_url.rstrip('/')}{endpoint}"
    return f"http://localhost:{llama_port}{endpoint}"


# ===================================================================
# Last-known slot counts cache (graceful degradation, LP-0MSVP7XJ6008QPKX)
#
# After a cheap-mode restart, llama-server's /slots endpoint returns HTTP
# 500 while the model reloads. Reporting total_slots=0 during that window
# fail-closed the herdr downtime worker (isIdleStatus false → zero
# dispatches overnight). We keep the last successful (available, total)
# counts and serve them on transient /slots failure, bounded by
# SLOT_COUNTS_STALE_AFTER_SECONDS so a genuinely-unavailable llama-server
# eventually fail-closes instead of serving stale capacity forever.
# ===================================================================

_last_slot_counts_cache: tuple[int, int, float] | None = None
"""Last successful (available, total, monotonic_ts) from ``_query_slots()``.

Served by ``last_known_slot_counts()`` when a fresh /slots query fails so
orchestrators (herdr downtime worker) still see known capacity instead of
total_slots=0 (LP-0MSVP7XJ6008QPKX).
"""


def _slots_counts_stale_after_seconds() -> float:
    """Staleness bound (seconds) for the last-known slot counts cache.

    Configurable via ``SLOT_COUNTS_STALE_AFTER_SECONDS`` (default 3600s = 1h).
    The bound exists so a llama-server that is genuinely down for a long
    period eventually fail-closes (returns 0/0) instead of serving stale
    capacity; the /slots failure-rate alert (monitoring/slots_query_alerts.yaml)
    surfaces sustained failures.
    """
    import os

    try:
        return float(os.environ.get("SLOT_COUNTS_STALE_AFTER_SECONDS", "3600"))
    except (TypeError, ValueError):
        return 3600.0


def last_known_slot_counts() -> tuple[int, int] | None:
    """Return the last known (available, total) slot counts when fresh.

    Returns ``None`` when no successful query has been recorded or the
    cached counts are older than ``SLOT_COUNTS_STALE_AFTER_SECONDS``.
    """
    cache = _last_slot_counts_cache
    if cache is None:
        return None
    available, total, ts = cache
    if time.monotonic() - ts > _slots_counts_stale_after_seconds():
        return None
    return (available, total)


# ===================================================================
# Enumerated slot-staleness reason (LP-0MW1VVIPG008896N)
#
# ``slots_stale`` was a bare boolean, so the 2026-11-04 freeze (a per-slot
# snapshot served unchanged for 8 h 17 m) could only be diagnosed by decoding
# Prometheus counter labels. ``/llama/local/status`` now also publishes
# ``slots_stale_reason`` from this single canonical vocabulary: one constant
# so no call site spells a reason inline, and a test can assert every member
# is produced by a covered path.
#
# Deliberately *additive*: the existing ``llama_slots_query_failures_total``
# label vocabulary (``timeout``, ``http_<code>``, ``connection_error``,
# ``invalid_payload``, ``unknown``) is unchanged, so
# ``monitoring/slots_query_alerts.yaml`` keeps matching. The metric labels are
# *mapped onto* this vocabulary rather than replaced by it.
# ===================================================================

SLOTS_STALE_REASON_ROUTER_MODEL_MISSING = "router_model_missing"
"""No usable model id: resolution fell through to its last resort and the
server rejected the query. Router mode requires ``?model=``."""

SLOTS_STALE_REASON_CHILD_PORT_UNDISCOVERED = "child_port_undiscovered"
"""Router mode with no discoverable child port, so the poll went to the router
port (``llama_slots_child_port_fallbacks_total{reason="no_child_port_router_mode"}``)."""

SLOTS_STALE_REASON_QUERY_TIMEOUT = "query_timeout"
"""The ``/slots`` fetch timed out."""

SLOTS_STALE_REASON_QUERY_ERROR = "query_error"
"""Any other ``/slots`` fetch failure: non-200 HTTP status, connection error or
malformed payload."""

SLOTS_STALE_REASON_SNAPSHOT_TOO_OLD = "snapshot_too_old"
"""The served snapshot is older than the configured ceiling. Declared here so
the vocabulary is complete; the ceiling that *produces* it end-to-end is
supplied by LP-0MW1VVKPF001ZAV5."""

SLOTS_STALE_REASONS: tuple[str, ...] = (
    SLOTS_STALE_REASON_ROUTER_MODEL_MISSING,
    SLOTS_STALE_REASON_CHILD_PORT_UNDISCOVERED,
    SLOTS_STALE_REASON_QUERY_TIMEOUT,
    SLOTS_STALE_REASON_QUERY_ERROR,
    SLOTS_STALE_REASON_SNAPSHOT_TOO_OLD,
)
"""The complete, ordered ``slots_stale_reason`` vocabulary.

Precedence when several conditions hold at once (see
:func:`select_slots_stale_reason`): ``snapshot_too_old`` dominates every
transport reason, and the per-slot **detail** phase dominates the **counts**
phase — a cached ``is_processing`` is a fossil of a past request, and detail is
what ``capacity_hint`` consumes.

Consumer rule: treat any unrecognised value as *stale* (fail closed); never as
fresh. Additive values may appear in future schema versions.
"""

_STALE_REASON_LOCK = threading.Lock()
_last_slots_stale_reason: str | None = None


def classify_slots_failure_reason(label: str | None) -> str:
    """Map a ``llama_slots_query_failures_total`` label onto the vocabulary.

    ``timeout`` becomes ``query_timeout``; every other failure label (a
    ``http_<code>`` status, ``connection_error``, ``invalid_payload``,
    ``unknown``, or anything unrecognised) becomes ``query_error``. A reason is
    never silently dropped: an unknown label still reports a failure.
    """
    if isinstance(label, str) and label.strip().lower() == "timeout":
        return SLOTS_STALE_REASON_QUERY_TIMEOUT
    return SLOTS_STALE_REASON_QUERY_ERROR


def select_slots_stale_reason(
    detail_reason: str | None,
    counts_reason: str | None,
    snapshot_too_old: bool = False,
) -> str | None:
    """Pick the single published reason under the documented precedence.

    * ``snapshot_too_old`` wins over every transport reason — an over-age
      snapshot is the condition a consumer must act on regardless of why the
      last fetch failed.
    * Otherwise the detail phase wins over the counts phase (detail is what
      capacity consumes).
    * A value outside the vocabulary is reported as ``query_error`` rather
      than published verbatim, so the field can never carry an invented
      spelling.
    """
    if snapshot_too_old:
        return SLOTS_STALE_REASON_SNAPSHOT_TOO_OLD
    for candidate in (detail_reason, counts_reason):
        if candidate is None:
            continue
        if candidate in SLOTS_STALE_REASONS:
            return candidate
        return SLOTS_STALE_REASON_QUERY_ERROR
    return None


def record_slots_stale_reason(reason: str | None) -> None:
    """Remember the staleness reason for the current poll (fail-open).

    Best-effort by contract: a recorder fault must never break the status
    endpoint, so any exception is swallowed. A value outside the vocabulary is
    ignored (``None`` clears the record), keeping the published field free of
    invented spellings.
    """
    global _last_slots_stale_reason
    try:
        with _STALE_REASON_LOCK:
            if reason is None:
                _last_slots_stale_reason = None
            elif reason in SLOTS_STALE_REASONS:
                _last_slots_stale_reason = reason
    except Exception:
        pass


def last_slots_stale_reason() -> str | None:
    """Current recorded reason, or ``None`` when the surface is fresh.

    Fail-open: a recorder fault reports ``None`` ("no reason claimed") rather
    than raising inside the status path.
    """
    try:
        with _STALE_REASON_LOCK:
            return _last_slots_stale_reason
    except Exception:
        return None


def reset_slots_stale_reason() -> None:
    """Clear the recorded reason (test isolation, and a fresh healthy poll)."""
    record_slots_stale_reason(None)
# Snapshot age ceiling (LP-0MW1VVKPF001ZAV5)
#
# The 2026-11-04 defect was not a missing *measurement* — the payload
# published ``slots_snapshot_age_seconds=29825.67`` (8 h 17 m) — but a missing
# *bound*: the per-slot detail cache was served, and availability claimed from
# it, indefinitely. The counts cache was already bounded
# (``SLOT_COUNTS_STALE_AFTER_SECONDS``, 1 h); the detail cache had no ceiling
# at all.
#
# The bound is expressed as a small multiple of the status poll cadence
# (``STATUS_POLL_CADENCE_SECONDS``) rather than an hour: the point is that a
# consumer can never act on a snapshot older than roughly the next few polls.
# ===================================================================

STATUS_POLL_CADENCE_SECONDS: float = 30.0
"""Assumed cadence (seconds) of the ``/llama/local/status`` consumers.

A downtime dispatcher decides whether to schedule work on each poll; ~30 s is
the observed decision cadence. Kept as a named constant so the default ceiling
is *derived* from it in code (and asserted by a test) instead of hard-coding a
magic number.
"""

_SLOTS_MAX_SNAPSHOT_AGE_FLOOR_SECONDS: float = 120.0
"""Lower bound (seconds) for the derived ceiling.

Even a fast poll cadence must not produce a ceiling so tight that ordinary
jitter turns a healthy surface into ``snapshot_too_old``.
"""

_SLOTS_MAX_SNAPSHOT_AGE_CADENCE_MULTIPLE: float = 10.0
"""How many poll intervals a snapshot may lag before it is too old to serve."""


def _default_slots_max_snapshot_age_seconds() -> float:
    """Cadence-derived default ceiling (seconds)."""
    return max(
        _SLOTS_MAX_SNAPSHOT_AGE_FLOOR_SECONDS,
        _SLOTS_MAX_SNAPSHOT_AGE_CADENCE_MULTIPLE * STATUS_POLL_CADENCE_SECONDS,
    )


def _positive_float(value: object) -> float | None:
    """Return *value* as a positive float, or ``None`` when unusable."""
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if parsed != parsed or parsed <= 0.0:  # NaN or non-positive
        return None
    return parsed


def local_slots_max_snapshot_age_seconds(config: dict | None = None) -> float:
    """Resolve ``local_slots_max_snapshot_age_seconds`` (seconds).

    Order: ``server.local_slots_max_snapshot_age_seconds`` in *config* → the
    ``LOCAL_SLOTS_MAX_SNAPSHOT_AGE_SECONDS`` environment variable → the
    cadence-derived default from
    :func:`_default_slots_max_snapshot_age_seconds`.

    An unparseable, non-positive or absent value falls through to the next
    source, so a bad setting **never** disables the bound or raises inside the
    status endpoint — the ceiling is a safety limit, not a preference.

    This is the status-surface *presentation* ceiling (default
    ``max(120, 10 × STATUS_POLL_CADENCE_SECONDS)`` = 300 s): it bounds what
    ``/llama/local/status`` and ``/health`` may present as live. It is
    deliberately looser than the 5 s residency *measurement* ceiling
    (:data:`proxy.residency.RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS`), which gates
    whether admission may trust the snapshot's ``context_tokens`` and fails
    open to unknown past it — see ``docs/local-slots-observability.md``
    (LP-0MXBECPK70033O2U; decided policy LP-0MXBECO6U003HK6O keeps the 5 s
    ceiling strict and hardens the refresh path instead).
    """
    server_cfg = {}
    if isinstance(config, dict):
        server_cfg = config.get("server") or {}
        if not isinstance(server_cfg, dict):
            server_cfg = {}
    resolved = _positive_float(server_cfg.get("local_slots_max_snapshot_age_seconds"))
    if resolved is not None:
        return resolved
    import os

    resolved = _positive_float(os.environ.get("LOCAL_SLOTS_MAX_SNAPSHOT_AGE_SECONDS"))
    if resolved is not None:
        return resolved
    return _default_slots_max_snapshot_age_seconds()


def slots_snapshot_too_old(
    age_seconds: float | None, ceiling_seconds: float
) -> bool:
    """True when a served snapshot is older than *ceiling_seconds*.

    Total by construction: an unknown age (``None``, NaN) is **not** too old —
    a missing measurement is not evidence of staleness, and the ceiling must
    never turn a healthy poll into a degraded one. The ceiling itself is the
    last acceptable age, so ``age == ceiling`` is still servable.
    """
    if age_seconds is None:
        return False
    try:
        age = float(age_seconds)
        ceiling = float(ceiling_seconds)
    except (TypeError, ValueError):
        return False
    if age != age or ceiling != ceiling:  # NaN
        return False
    return age > ceiling


def slots_snapshot_stale(
    age_seconds: float | None, ceiling_seconds: float | None
) -> bool:
    """The published ``slots_stale`` observable (LP-0MVVXGM54009TOXD).

    Once the status path serves a warm shared ``/slots`` snapshot by design,
    "served from cache" is true for almost every poll and no longer measures
    staleness. ``slots_stale`` therefore answers a different question: **can
    this poll prove the snapshot it served is inside the freshness ceiling?**

    * A datable snapshot at or below *ceiling_seconds* → ``False``. The
      ceiling is the last acceptable age, so ``age == ceiling`` is fresh
      (the same boundary as :func:`slots_snapshot_too_old`).
    * An age above the ceiling → ``True``.
    * No datable age (``None``/NaN: no snapshot at all, or one whose fetch
      stamp was never recorded) → ``True``. This is deliberately stricter
      than :func:`slots_snapshot_too_old`, which only *withholds* a served
      list: absence of evidence is not evidence of freshness for the metric,
      so a poll that cannot date its snapshot is reported stale.
    * An unusable ceiling with a known age → ``False`` (fail-open). A
      misconfigured bound must not fabricate staleness on every poll; the
      ceiling resolver already falls back to a default for this reason.

    ``slot_counts_stale`` / ``slots_detail_stale`` keep their own meaning (a
    phase was served from the last-known cache) and are untouched by this
    derivation, so ``capacity_hint`` reconciliation still keys on
    ``slots_detail_stale``.
    """
    try:
        age = None if age_seconds is None else float(age_seconds)
    except (TypeError, ValueError):
        age = None
    if age is None or age != age:  # absent or NaN: no datable snapshot
        return True
    try:
        ceiling = None if ceiling_seconds is None else float(ceiling_seconds)
    except (TypeError, ValueError):
        ceiling = None
    if ceiling is None or ceiling != ceiling:  # unprovable bound: fail open
        return False
    return age > ceiling


SLOTS_SURFACE_OK = "ok"
SLOTS_SURFACE_STALE = "stale"
SLOTS_SURFACE_UNKNOWN = "unknown"

SLOTS_SURFACE_STATES: tuple[str, ...] = (
    SLOTS_SURFACE_OK,
    SLOTS_SURFACE_STALE,
    SLOTS_SURFACE_UNKNOWN,
)
"""The ``slots_surface_status`` vocabulary published on ``/health``."""


def _age_of_stamp(stamp: float | None) -> float | None:
    """Age (seconds) of a monotonic *stamp*, or ``None`` when unset.

    A non-positive or NaN stamp means "never fetched", which is an *unknown*
    age — never "infinitely old" (the same discipline as the status handler's
    ``_snapshot_age_seconds``, LP-0MW1VVKPF001ZAV5).
    """
    if stamp is None:
        return None
    try:
        value = float(stamp)
    except (TypeError, ValueError):
        return None
    if value != value or value <= 0.0:
        return None
    return max(0.0, time.monotonic() - value)


def evaluate_slots_surface(
    config: dict | None = None,
    backend_available: bool = True,
    served_age_seconds: float | None = None,
    served_from_snapshot: bool = False,
) -> dict:
    """Single source of truth for slot-surface freshness.

    Both ``/llama/local/status`` and ``/health`` consume this, so the ceiling
    arithmetic and the reason precedence exist once (LP-0MW1VVMI1005XU0J AC3).

    Args:
        config: server configuration (for the ceiling).
        backend_available: whether the backend is reachable at all. When it is
            not, the surface is simply unobservable — reported ``unknown``,
            never ``stale``, so an ordinary idle window is not a defect.
        served_age_seconds: the age of the snapshot this poll actually served,
            when the caller knows it (the status handler does, from its
            provenance). ``None`` falls back to the cache stamps.
        served_from_snapshot: whether the served data came from a cache.

    Returns a dict with ``status`` (one of :data:`SLOTS_SURFACE_STATES`),
    ``slots_stale`` (bool), ``slots_stale_reason`` (vocabulary member or
    ``None``), ``snapshot_age_seconds`` and ``max_snapshot_age_seconds``.

    Never raises: a fault yields an ``unknown`` surface rather than breaking a
    health or status poll.
    """
    try:
        ceiling = local_slots_max_snapshot_age_seconds(config)
    except Exception:  # pragma: no cover - defensive
        ceiling = _default_slots_max_snapshot_age_seconds()

    try:
        if served_age_seconds is not None:
            age = served_age_seconds
        elif _last_slot_details_cache:
            age = _age_of_stamp(_last_slot_details_at)
        else:
            age = _age_of_stamp(
                _last_slot_counts_cache[2] if _last_slot_counts_cache else None
            )
    except Exception:  # pragma: no cover - defensive
        age = None

    try:
        too_old = slots_snapshot_too_old(age, ceiling)
        recorded = last_slots_stale_reason()
    except Exception:  # pragma: no cover - defensive
        too_old, recorded = False, None

    reason = select_slots_stale_reason(
        detail_reason=recorded, counts_reason=None, snapshot_too_old=too_old
    )

    if reason is not None:
        status = SLOTS_SURFACE_STALE
    elif not backend_available:
        status = SLOTS_SURFACE_UNKNOWN
    else:
        status = SLOTS_SURFACE_OK

    return {
        "status": status,
        "slots_stale": reason is not None or (
            served_from_snapshot and bool(too_old)
        ),
        "slots_stale_reason": reason,
        "snapshot_age_seconds": age,
        "max_snapshot_age_seconds": ceiling,
    }


def last_known_slot_counts_stamp() -> float | None:
    """Monotonic stamp of the last successful counts fetch, or ``None``.

    Published so the status handler can report the age of a graceful-
    degradation snapshot exactly (LP-0MVVXGHT1001I5YX AC1 ``slots_"
    "snapshot_age_seconds``) rather than guessing from the read time — the
    age is the distance from when the data was fetched, not from when it was
    served (LP-0MVECWYWK000U3E1 discipline).
    """
    if _last_slot_counts_cache is None:
        return None
    return _last_slot_counts_cache[2]


STATUS_QUERY_TIMEOUT_DEFAULT_SECONDS: float = 1.0
"""Default ``/slots`` detail budget (``STATUS_QUERY_TIMEOUT`` env var).

Justified by the LP-0MW3ED5IC000L82Z busy-engine measurement
(``docs/dev/slots-busy-engine-measurement.md`` §4.2), not taste: ``/slots``
answers in ~31-124 ms under decode, so 1 s is ample, while a long prefill
blocks it for seconds (10 of 11 reads > 1 s). Raising the budget to cover a
prefill would serialise every 1 s status poller behind that prefill, so a
poll that exceeds it degrades to the last-known snapshot with explicit
staleness instead of blocking. The authoritative source per payload field is
``/props`` for slot geometry, ``/health`` for liveness, ``/v1/models`` for
cheap model state, and this bounded ``/slots`` read for ``available_slots`` /
``slots[]``; ``/metrics`` is never queried. Contract:
``proxy/docs/routing.md`` → *Occupancy read policy under a busy engine*.
"""


# ===================================================================
# /slots poll coalescing (LP-0MUCEFD5B003TURT)
#
# Every herdr client polls /llama/local/status, and each poll queries
# llama-server /slots. Under N concurrent pollers that is N upstream
# requests per poll interval, which amplifies load on an already-saturated
# backend (4554 cancel-task warnings in the wedge window). A short-TTL
# cache plus single-flight coalescing bounds upstream /slots volume by the
# TTL instead of by N. A failed fetch is cached for a longer backoff window
# so an unavailable backend is not hammered, and callers fall back to the
# last-known counts (with the stale flag) via ``last_known_slot_counts``.
#
# Invariant (LP-0MVJML600003CQ6Y, AC1-AC3, AC5):
#
#   1. The shared single-flight future is ALWAYS settled before its owner
#      stops owning it: ``set_result``/``set_exception`` on a completed fetch,
#      or ``cancel()`` when the leader itself is cancelled. A failure nobody is
#      following is marked as retrieved by its owner (``_consume_slots_inflight_outcome``)
#      so asyncio logs no "Future exception was never retrieved" at arbitrary
#      GC times for the usual lone-failure case (LP-0MVK6QUAQ002KFHU). The second case is
#      the 2026-10-22 Web UI freeze: ``asyncio.CancelledError`` derives from
#      ``BaseException``, so a browser disconnect cancelling the SSE handler
#      bypassed the old ``except Exception`` and left the future pending with
#      no owner while ``finally`` removed the registry entry.
#   2. A follower NEVER waits on that future unboundedly. It waits at most its
#      own caller timeout using ``asyncio.wait`` — which, unlike
#      ``asyncio.wait_for``/``asyncio.timeout``, does not cancel the awaited
#      future, so one impatient follower cannot break the wait of the others.
#      Only once that bound elapses does it promote itself: the abandoned
#      future is cancelled (releasing any remaining follower of it) and a fresh
#      one is installed under the lock, with this caller as the new leader.
#   3. A registry entry is only removed by the caller that still owns it, so a
#      promoted leader's future is never evicted by the task it replaced.
#
# Together these guarantee ``_periodic_broadcast_loop()`` — which reaches this
# helper through ``query_llama_status()`` and ``_query_slots_detail()`` — can
# never stall on an abandoned future, so one cancelled request can no longer
# freeze status updates for every connected Web UI client.
# ===================================================================

_slots_poll_cache: dict[str, tuple[float, int, object]] = {}
_slots_poll_inflight: dict[str, "asyncio.Future"] = {}
_slots_poll_lock: "asyncio.Lock | None" = None

# How many bounded waits a follower performs before it degrades instead of
# retrying: one to notice the original owner is cancelled/stuck, one to notice
# that the promotion race handed it a future that is itself stuck.
_SLOTS_POLL_FOLLOWER_ATTEMPTS = 2


def _get_slots_poll_lock() -> "asyncio.Lock":
    global _slots_poll_lock
    if _slots_poll_lock is None:
        _slots_poll_lock = asyncio.Lock()
    return _slots_poll_lock


def _slots_poll_ttl_seconds() -> float:
    """Freshness window (seconds) for the coalesced /slots snapshot."""
    import os

    try:
        return max(0.0, float(os.environ.get("SLOTS_POLL_TTL_SECONDS", "1.0")))
    except (TypeError, ValueError):
        return 1.0


def _slots_poll_failure_backoff_seconds() -> float:
    """Backoff window (seconds) cached after a failed /slots fetch."""
    import os

    try:
        return max(
            0.0,
            float(os.environ.get("SLOTS_POLL_FAILURE_BACKOFF_SECONDS", "5.0")),
        )
    except (TypeError, ValueError):
        return 5.0


def _slots_poll_follower_timeout_seconds(caller_timeout) -> float:
    """Upper bound (seconds) on a follower's wait for the shared future.

    Defaults to the caller's own *timeout* — the budget it would have spent
    fetching upstream itself — so a follower degrades no later than it would
    have failed on its own. ``SLOTS_POLL_FOLLOWER_TIMEOUT_SECONDS`` may lower
    that bound, never raise it. A follower that takes over leadership gets a
    fresh caller-sized fetch budget, so its total work is bounded by two
    caller timeouts (LP-0MVJML600003CQ6Y, AC2).
    """
    import os

    try:
        budget = max(0.0, float(caller_timeout))
    except (TypeError, ValueError):
        budget = 5.0
    try:
        configured = float(os.environ.get("SLOTS_POLL_FOLLOWER_TIMEOUT_SECONDS", ""))
    except (TypeError, ValueError):
        return budget
    if configured <= 0:
        return budget
    return min(budget, configured)


def reset_slots_poll_cache() -> None:
    """Clear the coalesced /slots cache (tests / config reload)."""
    _slots_poll_cache.clear()


def _cached_slots_payload_entry(url: str) -> tuple[float, int, object] | None:
    """Return the cached ``(fetched_at, status, data)`` for *url* when fresh.

    ``fetched_at`` is the ``time.monotonic()`` stamp of the upstream fetch that
    produced the entry, so callers can publish the age of the snapshot they
    were served (LP-0MVVXGHT1001I5YX). Never re-stamped on a cache read: a
    cache hit must not make stale data look fresh (LP-0MVECWYWK000U3E1).
    """
    cached = _slots_poll_cache.get(url)
    if cached is None:
        return None
    ts, status, data = cached
    ttl = _slots_poll_ttl_seconds()
    if status != 200:
        ttl = max(ttl, _slots_poll_failure_backoff_seconds())
    if time.monotonic() - ts < ttl:
        return ts, status, data
    return None


def _cached_slots_payload(url: str) -> tuple[int, object] | None:
    """Return the cached (status, data) for *url* when still fresh."""
    entry = _cached_slots_payload_entry(url)
    if entry is None:
        return None
    return entry[1], entry[2]


def _note_slots_provenance(
    provenance_out: dict | None,
    *,
    source: str,
    fetched_at: float | None,
    upstream_calls: int,
) -> None:
    """Record how a ``/slots`` read was served (LP-0MVVXGHT1001I5YX).

    Fills the caller's optional dict with the provenance of one read path so
    the status handler can publish per-poll attribution (which phase asked
    upstream, which was served from cache, and how old the served snapshot
    is). Best-effort: a provenance failure must never break a status poll.
    """
    if provenance_out is None:
        return
    try:
        provenance_out["source"] = source
        provenance_out["fetched_at"] = fetched_at
        provenance_out["upstream_calls"] = int(upstream_calls)
    except Exception:
        pass


async def _do_slots_fetch(
    url: str, timeout: float, client=None
) -> tuple[int, object]:
    """Perform one raw /slots fetch, returning ``(status_code, parsed)``."""
    if client is not None:
        resp = await asyncio.wait_for(client.get(url), timeout=timeout)
    else:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as _c:
            resp = await asyncio.wait_for(_c.get(url), timeout=timeout)
    status = int(getattr(resp, "status_code", 0) or 0)
    if status == 200:
        return status, await _safe_parse_json_response(resp)
    return status, None


def _consume_slots_inflight_outcome(fut: "asyncio.Future") -> None:
    """Retrieve a settled shared future's outcome so asyncio logs no late warning.

    The single-flight future is a broadcast channel that is usually
    *unobserved*: the common case is a lone poller whose ``/slots`` fetch fails
    (e.g. ConnectionError while llama-server restarts) and no follower ever
    calls ``fut.result()``. A settled exception nobody retrieves makes
    ``Future.__del__`` log "Future exception was never retrieved" whenever the
    cyclic GC later reclaims the traceback cycle -- production log noise whose
    timestamp is pure GC timing, and a cross-test flake source in the suite
    (LP-0MVK6QUAQ002KFHU). Calling ``exception()`` here marks the outcome as
    observed without changing semantics: a follower that does call
    ``fut.result()`` still re-raises the leader's failure.
    """
    if fut.cancelled():
        return
    with contextlib.suppress(BaseException):
        fut.exception()


def _new_slots_inflight_future() -> "asyncio.Future":
    """Create the shared single-flight future on the running loop."""
    fut = asyncio.get_running_loop().create_future()
    fut.add_done_callback(_consume_slots_inflight_outcome)
    return fut


async def _release_slots_inflight(url: str, fut: "asyncio.Future") -> None:
    """Drop *url*'s registry entry, but only when *fut* is still the entry.

    A promoted leader may already have replaced the entry for *url*; popping it
    blindly would let a third caller start a duplicate upstream fetch
    (LP-0MVJML600003CQ6Y, invariant 3).
    """
    async with _get_slots_poll_lock():
        if _slots_poll_inflight.get(url) is fut:
            _slots_poll_inflight.pop(url, None)


async def _promote_slots_follower(
    url: str, stale: "asyncio.Future"
) -> tuple["asyncio.Future", bool]:
    """Promote a follower whose leader never resolved the shared future.

    The abandoned *stale* future is cancelled (releasing any other follower of
    it) and evicted, and a fresh future is installed under the lock. Returns
    ``(future, is_leader)``; ``is_leader`` is ``False`` when another caller won
    the promotion race and already installed a newer future, in which case that
    future is returned for this caller to follow.
    """
    async with _get_slots_poll_lock():
        current = _slots_poll_inflight.get(url)
        if current is not None and current is not stale:
            return current, False
        if not stale.done():
            stale.cancel()
        fut = _new_slots_inflight_future()
        _slots_poll_inflight[url] = fut
        return fut, True


async def _await_slots_inflight(fut: "asyncio.Future", wait_seconds: float) -> bool:
    """Wait at most *wait_seconds* for *fut*; return whether it is done.

    Uses ``asyncio.wait`` rather than ``asyncio.wait_for``/``asyncio.timeout``
    because those cancel the awaited future on timeout, which would break the
    wait for every *other* follower sharing it (LP-0MVJML600003CQ6Y, AC2).
    """
    if fut.done():
        return True
    if wait_seconds <= 0:
        return fut.done()
    await asyncio.wait({fut}, timeout=wait_seconds)
    return fut.done()


async def _run_slots_fetch_as_leader(
    url: str,
    timeout: float,
    client,
    fut: "asyncio.Future",
    provenance_out: dict | None = None,
) -> tuple[int, object]:
    """Fetch /slots and settle the shared future for every follower."""
    try:
        status, data = await _do_slots_fetch(url, timeout, client)
        fetched_at = time.monotonic()
        _slots_poll_cache[url] = (fetched_at, status, data)
        _note_slots_provenance(
            provenance_out,
            source="upstream",
            fetched_at=fetched_at,
            upstream_calls=1,
        )
        if not fut.done():
            fut.set_result((status, data))
        return status, data
    except BaseException as exc:
        # The attempt still reached upstream: record the cost even when it
        # failed, so an error poll is not mislabelled as a cache hit.
        _note_slots_provenance(
            provenance_out, source="upstream", fetched_at=None, upstream_calls=1
        )
        # ``CancelledError`` derives from ``BaseException``, so a leader
        # cancelled by a client disconnect used to skip this path entirely and
        # leave the future pending with no owner (LP-0MVJML600003CQ6Y, AC1).
        # Always settle the future before re-raising. Cancelling — rather than
        # setting an exception — also keeps asyncio's "Future exception was
        # never retrieved" warning out of the logs when nobody is following.
        if not fut.done():
            if isinstance(exc, Exception):
                fut.set_exception(exc)
            else:
                fut.cancel()
        raise
    finally:
        await _release_slots_inflight(url, fut)


async def _fetch_slots_payload(
    url: str, timeout: float, client=None, provenance_out: dict | None = None
) -> tuple[int, object]:
    """Fetch /slots with TTL caching and single-flight coalescing.

    Concurrent callers for the same *url* share one upstream request; a
    fresh cached result (within ``SLOTS_POLL_TTL_SECONDS``) is returned
    without touching the backend. A non-200 result is cached for
    ``SLOTS_POLL_FAILURE_BACKOFF_SECONDS`` so a failing backend is not
    hammered. Returns ``(status_code, parsed_data)``.

    ``provenance_out`` (optional, additive) is filled with how the read was
    served — ``source`` (``upstream`` | ``ttl_cache`` | ``failure_backoff``),
    the monotonic ``fetched_at`` of the served payload and the number of
    upstream calls this read caused — so the status path can attribute a poll
    to a phase and a cache path instead of inferring it from an aggregate
    latency (LP-0MVVXGHT1001I5YX AC1/AC2).

    Cancellation safety (LP-0MVJML600003CQ6Y): the shared future is always
    settled by its owner, and a follower waits for it only for a bounded time
    before promoting itself to leader — see the invariant block above.
    """
    entry = _cached_slots_payload_entry(url)
    if entry is not None:
        _note_slots_provenance(
            provenance_out,
            source="failure_backoff" if entry[1] != 200 else "ttl_cache",
            fetched_at=entry[0],
            upstream_calls=0,
        )
        return entry[1], entry[2]

    lock = _get_slots_poll_lock()
    leader = False
    async with lock:
        entry = _cached_slots_payload_entry(url)
        if entry is not None:
            _note_slots_provenance(
                provenance_out,
                source="failure_backoff" if entry[1] != 200 else "ttl_cache",
                fetched_at=entry[0],
                upstream_calls=0,
            )
            return entry[1], entry[2]
        inflight = _slots_poll_inflight.get(url)
        if inflight is not None:
            fut = inflight
        else:
            fut = _new_slots_inflight_future()
            _slots_poll_inflight[url] = fut
            leader = True

    if leader:
        return await _run_slots_fetch_as_leader(
            url, timeout, client, fut, provenance_out=provenance_out
        )

    # Follower: bounded wait, then take over leadership (AC1/AC2).
    wait_seconds = _slots_poll_follower_timeout_seconds(timeout)
    for attempt in range(_SLOTS_POLL_FOLLOWER_ATTEMPTS):
        if await _await_slots_inflight(fut, wait_seconds) and not fut.cancelled():
            # Followed a leader this poll caused no upstream call of its own.
            _note_slots_provenance(
                provenance_out, source="upstream", fetched_at=None, upstream_calls=0
            )
            # Re-raises the leader's exception, preserving the old shared-await
            # semantics for genuine upstream failures.
            return fut.result()
        # The leader was cancelled or never resolved: this caller makes its own
        # progress rather than waiting forever.
        fut, leader = await _promote_slots_follower(url, fut)
        if leader:
            return await _run_slots_fetch_as_leader(
                url, timeout, client, fut, provenance_out=provenance_out
            )
        if attempt + 1 >= _SLOTS_POLL_FOLLOWER_ATTEMPTS:
            break

    # Every shared future this caller followed was abandoned: degrade to a
    # still-fresh cached payload, else report the timeout to the caller (which
    # records a /slots failure and falls back to last-known counts).
    entry = _cached_slots_payload_entry(url)
    if entry is not None:
        _note_slots_provenance(
            provenance_out,
            source="failure_backoff" if entry[1] != 200 else "ttl_cache",
            fetched_at=entry[0],
            upstream_calls=0,
        )
        return entry[1], entry[2]
    raise TimeoutError(
        f"/slots single-flight follower waited {_SLOTS_POLL_FOLLOWER_ATTEMPTS} "
        f"bounded attempts for {url} without a payload"
    )


# ===================================================================
# Shared /slots snapshot for the status path (LP-0MVVXGLTM008ROJ9)
#
# ``GET /llama/local/status`` used to read ``/slots`` twice in series: a
# counts query with its own 2 s budget and a detail query with
# ``STATUS_QUERY_TIMEOUT``. Each read could promote its own upstream fetch,
# so a busy backend doubled the upstream load and the two budgets added up in
# the poll's latency (F2 measured 28 % of stale polls issuing two fetches and
# child-port ``/slots`` answering in p95 ~32 s while a prefill ran).
#
# One shared snapshot provider now performs **at most one** bounded fetch per
# poll and derives BOTH the counts pair and the per-slot detail from that one
# payload, so ``available_slots``/``total_slots`` can never disagree with the
# ``is_processing`` values in ``slots[]`` (AC1/AC3). A ``slots_read_scope()``
# groups the counts and detail reads of one poll behind one snapshot; the
# fetch itself is a per-URL shared task so concurrent polls (and the 1 s
# refresh loop) join one upstream request. A poll whose budget expires
# degrades to the last-known snapshot **without cancelling the shared fetch**,
# which still lands in the coalesced cache for later polls (AC2).
# ===================================================================


@dataclass(frozen=True)
class SlotsSnapshot:
    """Counts and per-slot detail derived from ONE ``/slots`` payload.

    Attributes:
        status: HTTP status of the payload (``None`` when unknown/pending).
        reason: failure label (``timeout``, ``http_<code>``,
            ``invalid_payload``, …) or ``None`` on success.
        fetched_at: ``time.monotonic()`` stamp of the fetch that produced the
            payload; ``None`` when unknown (never re-stamped on reuse).
        available_slots: slots derived as *not* processing, counted from the
            same derived detail list as ``slots`` — never a second read.
        total_slots: number of slots in the payload.
        slots: the derived per-slot detail dicts.
        source: how the read was served (``upstream`` | ``ttl_cache`` |
            ``failure_backoff`` | ``none``).
        upstream_calls: upstream fetches this read caused (0 or 1).
        pending: a shared fetch is still in flight and this poll's budget
            expired before it landed; nothing is asserted about the backend.
    """

    status: int | None = None
    reason: str | None = None
    fetched_at: float | None = None
    available_slots: int = 0
    total_slots: int = 0
    slots: tuple[dict, ...] = ()
    source: str = "none"
    upstream_calls: int = 0
    pending: bool = False

    @property
    def ok(self) -> bool:
        """True when a payload was derived successfully (possibly empty)."""
        return self.reason is None and not self.pending

    @property
    def model_absent(self) -> bool:
        """True for llama-server's definitive "no such model" answer."""
        return self.reason in ("http_400", "http_404")


def derive_slots_from_payload(
    payload: object,
) -> tuple[int, int, tuple[dict, ...]] | None:
    """Derive ``(available, total, slots)`` from ONE raw ``/slots`` payload.

    This is the single derivation behind both the counts pair and the served
    per-slot detail (AC3): ``available`` is counted from the *derived* list,
    not re-read from the raw payload, so the summary can never contradict its
    own ``slots[]``. Returns ``None`` when the payload is not a list of
    objects, which callers classify as ``invalid_payload``.

    The per-slot dict shape is unchanged from the previous detail query
    (``slot_id``, ``is_processing``, ``n_decoded``, ``context_tokens``,
    ``id_task``) plus the additive ``cached_prefix_tokens`` resident-prefix
    measurement (LP-0MXUAJQS60060IO4), so payload parity holds for consumers
    (AC4).
    """
    if not isinstance(payload, list):
        return None
    slots: list[dict] = []
    for i, raw in enumerate(payload):
        if not isinstance(raw, dict):
            return None
        next_token = raw.get("next_token")
        n_decoded = None
        if isinstance(next_token, dict):
            n_decoded = next_token.get("n_decoded")
        elif isinstance(next_token, list) and next_token:
            first = next_token[0]
            if isinstance(first, dict):
                n_decoded = first.get("n_decoded")
        slots.append(
            {
                "slot_id": raw.get("id", i),
                "is_processing": bool(raw.get("is_processing", False)),
                "n_decoded": n_decoded,
                "context_tokens": _slot_context_tokens(raw),
                "id_task": raw.get("id_task"),
                "cached_prefix_tokens": _slot_cached_prefix_tokens(raw),
            }
        )
    total = len(slots)
    available = sum(1 for slot in slots if not slot["is_processing"])
    return available, total, tuple(slots)


_slots_read_scope_var: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "slots_read_scope", default=None
)
"""Per-poll scope grouping the counts and detail reads behind one snapshot.

A ``ContextVar`` (not module state) so two concurrent status polls never
share a snapshot: each request runs in its own context.
"""

_SLOTS_READ_SCOPE_URL = "url"
_SLOTS_READ_SCOPE_SNAPSHOT = "snapshot"
_SLOTS_READ_SCOPE_BUDGET = "budget_seconds"

_SLOTS_SNAPSHOT_WAIT_GRACE_SECONDS: float = 0.05
"""Grace a bounded reader waits past its budget for the shared fetch's outcome.

The shared fetch is bounded by the same ``STATUS_QUERY_TIMEOUT`` budget as the
reader, so without a hair of grace the two expiries race and a genuine fetch
timeout can be misreported as "still pending" (no failure recorded). 50 ms is
well inside the AC2 slack (250 ms) and only applies when the reader's own
budget is positive.
"""

_slots_snapshot_tasks: dict[str, "asyncio.Task"] = {}
"""One in-flight shared ``/slots`` fetch task per URL.

Everything that reads ``/slots`` on a poll cadence (``/llama/local/status``,
``_query_slots_detail()`` callers, the refresh loop) joins the same task, so
concurrent callers produce one upstream fetch instead of one each. A caller
whose own budget expires stops awaiting the task but never cancels it.
"""


@contextlib.contextmanager
def slots_read_scope(budget_seconds: float | None = None):
    """Group one poll's ``/slots`` reads behind a single shared snapshot.

    Inside the scope the first read performs (at most) one bounded fetch; the
    subsequent reads reuse its snapshot instead of fetching again, so a poll
    cannot fan out into a counts fetch plus a detail fetch (AC1).
    *budget_seconds* bounds each read's wait; when it expires the read degrades
    and the shared fetch keeps running in the background (AC2).

    Yields the scope dict (the snapshot is recorded under a private key) —
    callers must not depend on its shape.
    """
    token = _slots_read_scope_var.set(
        {
            _SLOTS_READ_SCOPE_URL: None,
            _SLOTS_READ_SCOPE_SNAPSHOT: None,
            _SLOTS_READ_SCOPE_BUDGET: budget_seconds,
        }
    )
    try:
        yield _slots_read_scope_var.get()
    finally:
        _slots_read_scope_var.reset(token)


def _discard_slots_snapshot_task(url: str, task: "asyncio.Task") -> None:
    """Forget a finished shared fetch and retrieve its outcome.

    Retrieving the outcome keeps asyncio from logging "Future exception was
    never retrieved" when every reader timed out before the fetch failed (the
    same discipline as ``_consume_slots_inflight_outcome``).
    """
    if _slots_snapshot_tasks.get(url) is task:
        _slots_snapshot_tasks.pop(url, None)
    if not task.cancelled():
        with contextlib.suppress(BaseException):
            task.exception()


def _shared_slots_snapshot_task(
    url: str, timeout: float, client
) -> tuple["asyncio.Task", bool]:
    """Return ``(task, created)`` for *url*'s in-flight shared fetch."""
    task = _slots_snapshot_tasks.get(url)
    if task is not None:
        try:
            usable = task.get_loop() is asyncio.get_running_loop() and not task.done()
        except Exception:  # pragma: no cover - defensive
            usable = False
        if usable:
            return task, False
        if _slots_snapshot_tasks.get(url) is task:
            _slots_snapshot_tasks.pop(url, None)
    task = asyncio.create_task(_fetch_slots_payload(url, timeout, client))
    _slots_snapshot_tasks[url] = task
    task.add_done_callback(functools.partial(_discard_slots_snapshot_task, url))
    return task, True


def reset_slots_snapshot_state() -> None:
    """Cancel in-flight shared ``/slots`` fetches and forget them.

    Best-effort and loop-safe: a task bound to another (closed) loop is only
    forgotten. Used by test isolation and shutdown; callers that can await
    should use :func:`acancel_slots_snapshot_tasks` instead.
    """
    for task in list(_slots_snapshot_tasks.values()):
        try:
            if not task.done():
                task.cancel()
        except Exception:  # pragma: no cover - closed loop
            pass
    _slots_snapshot_tasks.clear()


async def acancel_slots_snapshot_tasks() -> None:
    """Cancel and await this loop's in-flight shared fetches (tests)."""
    tasks = [
        task
        for task in _slots_snapshot_tasks.values()
        if not task.done()
        and task.get_loop() is asyncio.get_running_loop()
    ]
    for task in tasks:
        task.cancel()
    for task in tasks:
        with contextlib.suppress(BaseException):
            await task
    reset_slots_snapshot_state()


def _snapshot_from_payload(
    status,
    payload,
    *,
    fetched_at: float | None,
    source: str,
    upstream_calls: int,
    status_out: dict | None,
) -> SlotsSnapshot:
    """Build a :class:`SlotsSnapshot` from one raw fetch result."""
    if status == 200:
        derived = derive_slots_from_payload(payload)
        if derived is not None:
            _set_slots_status_out(status_out, status=200, reason=None)
            available, total, slots = derived
            return SlotsSnapshot(
                status=200,
                fetched_at=fetched_at,
                available_slots=available,
                total_slots=total,
                slots=slots,
                source=source,
                upstream_calls=upstream_calls,
            )
        reason = "invalid_payload"
    else:
        reason = f"http_{status}"
    _set_slots_status_out(status_out, status=status, reason=reason)
    return SlotsSnapshot(
        status=status,
        reason=reason,
        fetched_at=fetched_at,
        source=source,
        upstream_calls=upstream_calls,
    )


async def _read_slots_snapshot(
    url: str,
    *,
    timeout: float,
    client=None,
    budget_seconds: float | None = None,
    provenance_out: dict | None = None,
    status_out: dict | None = None,
) -> SlotsSnapshot:
    """Read one shared ``/slots`` snapshot, at most one fetch per call.

    Serves the coalesced cache when it is within its freshness window
    (``SLOTS_POLL_TTL_SECONDS``); otherwise joins — or starts — the URL's one
    shared fetch task. With *budget_seconds* the wait is bounded: on expiry the
    snapshot is reported ``pending`` and the shared fetch is left running so a
    later poll can serve its payload (AC2). Never raises for a backend
    failure — the failure is classified into the snapshot instead.
    """
    entry = _cached_slots_payload_entry(url)
    if entry is not None:
        fetched_at, status, payload = entry
        source = "failure_backoff" if status != 200 else "ttl_cache"
        _note_slots_provenance(
            provenance_out, source=source, fetched_at=fetched_at, upstream_calls=0
        )
        return _snapshot_from_payload(
            status,
            payload,
            fetched_at=fetched_at,
            source=source,
            upstream_calls=0,
            status_out=status_out,
        )

    task, created = _shared_slots_snapshot_task(url, timeout, client)
    calls = 1 if created else 0
    _note_slots_provenance(
        provenance_out, source="upstream", fetched_at=None, upstream_calls=calls
    )
    try:
        if budget_seconds is None:
            status, payload = await task
        else:
            wait_seconds = max(0.0, float(budget_seconds))
            if wait_seconds > 0.0:
                # Let the shared fetch's own (equal) timeout land first so a
                # genuine timeout is classified as a failure, not "pending".
                wait_seconds += _SLOTS_SNAPSHOT_WAIT_GRACE_SECONDS
            status, payload = await asyncio.wait_for(
                asyncio.shield(task), timeout=wait_seconds
            )
    except asyncio.CancelledError:
        if task.cancelled():
            # The shared fetch was cancelled (shutdown/test cleanup), not this
            # caller: report it as pending instead of cancelling the request.
            return SlotsSnapshot(source="upstream", upstream_calls=calls, pending=True)
        raise
    except TimeoutError:
        if task.done() and not task.cancelled():
            exc = task.exception()
            if exc is None:
                # The shared fetch landed as our bound expired. A cancelled
                # shared fetch falls through to the pending result below.
                status, payload = task.result()
            elif isinstance(exc, TimeoutError):
                _set_slots_status_out(status_out, reason="timeout")
                return SlotsSnapshot(
                    reason="timeout", source="upstream", upstream_calls=calls
                )
            else:
                reason = classify_slots_transport_failure(exc)
                _set_slots_status_out(status_out, reason=reason)
                return SlotsSnapshot(
                    reason=reason, source="upstream", upstream_calls=calls
                )
        else:
            # Our budget expired; the shared fetch keeps running.
            return SlotsSnapshot(source="upstream", upstream_calls=calls, pending=True)
    except Exception as exc:
        reason = classify_slots_transport_failure(exc)
        _set_slots_status_out(status_out, reason=reason)
        return SlotsSnapshot(reason=reason, source="upstream", upstream_calls=calls)

    fetched_at = time.monotonic()
    cached = _slots_poll_cache.get(url)
    if cached is not None and cached[1] == status and cached[2] is payload:
        fetched_at = cached[0]
    # Publish the landing fetch's stamp (LP-0MW1VVGHT1001I5YX): the pre-await
    # note above records ``fetched_at=None`` because nothing had landed yet.
    # Without this, the poll that *performs* the fetch reports an undatable
    # snapshot, which the age-derived ``slots_stale``
    # (LP-0MVVXGM54009TOXD) would have to call stale even though the data is
    # seconds old.
    _note_slots_provenance(
        provenance_out,
        source="upstream",
        fetched_at=fetched_at,
        upstream_calls=calls,
    )
    return _snapshot_from_payload(
        status,
        payload,
        fetched_at=fetched_at,
        source="upstream",
        upstream_calls=calls,
        status_out=status_out,
    )


async def _shared_slots_snapshot(
    url: str,
    *,
    timeout: float,
    client=None,
    provenance_out: dict | None = None,
    status_out: dict | None = None,
) -> SlotsSnapshot:
    """Return the poll-scoped shared snapshot, fetching only when needed."""
    scope = _slots_read_scope_var.get()
    if (
        scope is not None
        and scope.get(_SLOTS_READ_SCOPE_URL) == url
        and scope.get(_SLOTS_READ_SCOPE_SNAPSHOT) is not None
    ):
        snapshot = scope[_SLOTS_READ_SCOPE_SNAPSHOT]
        _set_slots_status_out(
            status_out,
            status=None if snapshot.pending else snapshot.status,
            reason=None if snapshot.pending else snapshot.reason,
        )
        if isinstance(status_out, dict):
            # ``shared_read`` tells the status handler this read reused the
            # poll's snapshot, so a failure it observes was already recorded
            # by the read that performed the fetch (no double metric).
            status_out["shared_read"] = True
        _note_slots_provenance(
            provenance_out,
            source=snapshot.source,
            fetched_at=snapshot.fetched_at,
            upstream_calls=0,
        )
        return snapshot

    snapshot = await _read_slots_snapshot(
        url,
        timeout=timeout,
        client=client,
        budget_seconds=(
            scope.get(_SLOTS_READ_SCOPE_BUDGET) if scope is not None else None
        ),
        provenance_out=provenance_out,
        status_out=status_out,
    )
    if scope is not None:
        scope[_SLOTS_READ_SCOPE_URL] = url
        scope[_SLOTS_READ_SCOPE_SNAPSHOT] = snapshot
    return snapshot


# ===================================================================
# Cheap geometry read: /props (LP-0MW3ED6K5000RT5R)
#
# The occupancy-source policy settled by LP-0MW3ED5IC000L82Z
# (``docs/dev/slots-busy-engine-measurement.md`` §4.1) makes ``/props`` the
# authoritative source for slot **geometry** (``total_slots``): it answers on
# llama.cpp's HTTP thread in 0.2-0.9 ms even while a long prefill blocks
# ``/slots`` for seconds, and it also advertises the engine's capabilities
# (``endpoint_metrics`` / ``endpoint_slots`` / ``is_sleeping``).
#
# ``/metrics`` was measured and **rejected** (HTTP 501 on the deployed engine,
# aggregate-only on the scratch instance), so the chosen path never reads it.
#
# A new upstream read must be cheap per poll, so this one carries the same TTL
# cache + single-flight coalescing discipline as ``/slots``: geometry changes
# only when the engine restarts or the preset changes, so a 5 s TTL plus one
# shared in-flight fetch bounds the added load to a handful of requests per
# minute instead of one per poll.
#
# Budget: ``/props`` p95 measured 0.60 ms under a saturated GPU, so a 0.25 s
# bound is three orders of magnitude of headroom while keeping the poll's
# documented worst case (``/slots`` buddy 1.0 s + this 0.25 s = 1.25 s) far
# inside the legacy 3.0 s counts+detail budget it replaces.
# ===================================================================

PROPS_GEOMETRY_TIMEOUT_SECONDS: float = 0.25
"""Per-read bound for the cheap ``/props`` geometry read (measured p95 0.6 ms)."""

PROPS_GEOMETRY_TTL_SECONDS: float = 5.0
"""How long a successful ``/props`` geometry read is served from cache."""

PROPS_GEOMETRY_FAILURE_BACKOFF_SECONDS: float = 5.0
"""How long a failed ``/props`` attempt is not retried (single outage shape)."""


@dataclass(frozen=True)
class PropsGeometry:
    """The cheap geometry/capability facts ``/props`` publishes.

    Attributes:
        source: where the answer came from — ``upstream`` | ``ttl_cache`` |
            ``failure_backoff`` | ``none``.
        fetched_at: ``time.monotonic()`` stamp of the fetch that produced the
            served payload (never re-stamped when a cache entry is reused).
        total_slots: the engine's configured slot count, or ``None`` when the
            payload did not carry a usable value.
        is_sleeping: llama.cpp's ``is_sleeping`` (``None`` when unreported).
        endpoint_metrics: whether the engine advertises ``/metrics`` — the
            capability the rejected ``/metrics`` path would need.
        endpoint_slots: whether the engine advertises ``/slots``.
        reason: failure label (``timeout``, ``http_<code>``, ``invalid_payload``,
            ``connection_error``, …) when no geometry was derived.
        upstream_calls: upstream fetches this read caused (0 or 1).
    """

    source: str = "none"
    fetched_at: float | None = None
    total_slots: int | None = None
    is_sleeping: bool | None = None
    endpoint_metrics: bool | None = None
    endpoint_slots: bool | None = None
    reason: str | None = None
    upstream_calls: int = 0


_props_geometry_cache: dict[str, tuple[float, dict | None, str | None]] = {}
"""``url -> (fetched_at, derived_geometry | None, failure_reason | None)``."""

_props_geometry_tasks: dict[str, "asyncio.Task"] = {}
"""One in-flight ``/props`` fetch per URL (single-flight for concurrent pollers)."""


def _props_ttl_seconds() -> float:
    """TTL for a successful geometry read (env-overridable for tests)."""
    try:
        return float(os.environ.get("PROPS_GEOMETRY_TTL_SECONDS", PROPS_GEOMETRY_TTL_SECONDS))
    except (TypeError, ValueError):
        return PROPS_GEOMETRY_TTL_SECONDS


def _props_failure_backoff_seconds() -> float:
    """Backoff for a failed geometry read (env-overridable for tests)."""
    try:
        return float(
            os.environ.get(
                "PROPS_GEOMETRY_FAILURE_BACKOFF_SECONDS",
                PROPS_GEOMETRY_FAILURE_BACKOFF_SECONDS,
            )
        )
    except (TypeError, ValueError):
        return PROPS_GEOMETRY_FAILURE_BACKOFF_SECONDS


def reset_props_geometry_cache() -> None:
    """Forget the cached geometry reads and their in-flight fetches (tests)."""
    _props_geometry_cache.clear()
    for task in list(_props_geometry_tasks.values()):
        try:
            if not task.done():
                task.cancel()
        except Exception:  # pragma: no cover - closed loop
            pass
    _props_geometry_tasks.clear()


def derive_props_geometry(payload: object) -> dict | None:
    """Extract the geometry/capability facts from one ``/props`` payload.

    Pure and total: any non-dict payload (or one carrying none of the fields we
    need) yields ``None`` so the caller can label the read ``invalid_payload``.
    The fields are read individually because llama.cpp builds differ: geometry
    is always present, while the capability flags are newer additions.
    """
    if not isinstance(payload, dict):
        return None

    total_slots = payload.get("total_slots")
    if not isinstance(total_slots, int) or isinstance(total_slots, bool) or total_slots <= 0:
        total_slots = None

    def _flag(name: str) -> bool | None:
        value = payload.get(name)
        return value if isinstance(value, bool) else None

    if total_slots is None and not any(
        isinstance(payload.get(name), bool)
        for name in ("is_sleeping", "endpoint_metrics", "endpoint_slots")
    ):
        return None
    return {
        "total_slots": total_slots,
        "is_sleeping": _flag("is_sleeping"),
        "endpoint_metrics": _flag("endpoint_metrics"),
        "endpoint_slots": _flag("endpoint_slots"),
    }


async def _do_props_fetch(
    url: str, timeout: float, client=None
) -> tuple[int, object]:
    """Perform one raw ``/props`` fetch, returning ``(status_code, parsed)``.

    Mirrors :func:`_do_slots_fetch` (``asyncio.wait_for`` around the client
    call), so the busy-engine tests can stand in for it with the same
    ``TimeoutError`` semantics.
    """
    if client is not None:
        resp = await asyncio.wait_for(client.get(url), timeout=timeout)
    else:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as _c:
            resp = await asyncio.wait_for(_c.get(url), timeout=timeout)
    status = int(getattr(resp, "status_code", 0) or 0)
    if status == 200:
        return status, await _safe_parse_json_response(resp)
    return status, None


def _cached_props_geometry(url: str) -> PropsGeometry | None:
    """Serve a cached geometry read while it is within TTL/backoff."""
    entry = _props_geometry_cache.get(url)
    if entry is None:
        return None
    fetched_at, derived, reason = entry
    age = time.monotonic() - fetched_at
    if reason is not None:
        if age > _props_failure_backoff_seconds():
            return None
        return PropsGeometry(
            source="failure_backoff", fetched_at=fetched_at, reason=reason
        )
    if age > _props_ttl_seconds():
        return None
    return PropsGeometry(source="ttl_cache", fetched_at=fetched_at, **(derived or {}))


async def _fetch_props_geometry_entry(
    url: str, timeout: float, client
) -> PropsGeometry:
    """Perform the shared geometry fetch and cache the outcome for followers."""
    try:
        status, payload = await _do_props_fetch(url, timeout, client)
    except Exception as exc:
        reason = classify_slots_transport_failure(exc)
        _props_geometry_cache[url] = (time.monotonic(), None, reason)
        return PropsGeometry(source="upstream", reason=reason, upstream_calls=1)

    fetched_at = time.monotonic()
    if status != 200:
        reason = f"http_{status}"
        _props_geometry_cache[url] = (fetched_at, None, reason)
        return PropsGeometry(
            source="upstream", fetched_at=fetched_at, reason=reason, upstream_calls=1
        )
    derived = derive_props_geometry(payload)
    if derived is None:
        _props_geometry_cache[url] = (fetched_at, None, "invalid_payload")
        return PropsGeometry(
            source="upstream",
            fetched_at=fetched_at,
            reason="invalid_payload",
            upstream_calls=1,
        )
    _props_geometry_cache[url] = (fetched_at, derived, None)
    return PropsGeometry(
        source="upstream", fetched_at=fetched_at, upstream_calls=1, **derived
    )


def _discard_props_task(url: str, task: "asyncio.Task") -> None:
    """Forget a finished geometry fetch and retrieve its outcome."""
    if _props_geometry_tasks.get(url) is task:
        _props_geometry_tasks.pop(url, None)
    if not task.cancelled():
        with contextlib.suppress(BaseException):
            task.exception()


async def read_props_geometry(
    llama_port: int,
    *,
    timeout: float = PROPS_GEOMETRY_TIMEOUT_SECONDS,
    client=None,
    base_url: str | None = None,
) -> PropsGeometry:
    """Read the cheap ``/props`` geometry facts, TTL-cached and coalesced.

    Never raises: a hung or failing engine degrades to a
    :class:`PropsGeometry` carrying a ``reason`` and no geometry, so the status
    poll keeps its last-known-counts fallback and gains no new failure mode
    (LP-0MW3ED6K5000RT5R AC3). Concurrent callers share one upstream request
    and a successful answer is reused for ``PROPS_GEOMETRY_TTL_SECONDS``.
    """
    url = _build_llama_url(llama_port, "/props", base_url=base_url)
    cached = _cached_props_geometry(url)
    if cached is not None:
        return cached

    task = _props_geometry_tasks.get(url)
    created = False
    try:
        usable = (
            task is not None
            and not task.done()
            and task.get_loop() is asyncio.get_running_loop()
        )
    except Exception:  # pragma: no cover - defensive
        usable = False
    if not usable:
        task = asyncio.create_task(_fetch_props_geometry_entry(url, timeout, client))
        _props_geometry_tasks[url] = task
        task.add_done_callback(functools.partial(_discard_props_task, url))
        created = True

    budget = max(0.0, float(timeout))
    try:
        # A follower must not cancel the leader's shared fetch when its own
        # budget expires, hence the shield; the leader's own read is bounded
        # by the same ``timeout``.
        return await asyncio.wait_for(asyncio.shield(task), timeout=budget + 0.05)
    except TimeoutError:
        return PropsGeometry(
            source="upstream", reason="timeout", upstream_calls=1 if created else 0
        )
    except Exception as exc:  # pragma: no cover - _fetch settles its own outcome
        return PropsGeometry(
            source="upstream",
            reason=classify_slots_transport_failure(exc),
            upstream_calls=1 if created else 0,
        )


def _resolve_slots_model_id(model: str | None) -> str:
    """Return *model*, or a cached ``/models``-derived id when none was given.

    Guarantees every proxy ``/slots`` request carries ``?model=``
    (LP-0MVP7HV7Q001AJF8 AC2): the three query helpers append it
    unconditionally, so a model-less request is unreachable. Resolution is
    cache-only on this (sync) path —
    :func:`proxy.router_helpers.resolve_local_model_id` never performs HTTP;
    the async dispatch path warms the ``/models`` snapshot with
    ``ensure_router_model_ids``, keeping the hot path round-trip free
    (LP-0MVU7ZZIA0092AXW).
    """
    explicit = str(model).strip() if model is not None else ""
    if explicit:
        return explicit
    try:
        from proxy.router_helpers import (
            LAST_RESORT_MODEL_ID,
            resolve_local_model_id,
        )

        resolved, _source = resolve_local_model_id(_srv())
        return resolved or LAST_RESORT_MODEL_ID
    except Exception:
        return "Qwen"


async def _query_slots(
    client, llama_port: int, timeout: float = 2.0, model: str | None = None,
    base_url: str | None = None,
    status_out: dict | None = None,
    provenance_out: dict | None = None,
) -> tuple:
    """Query the llama-server ``/slots`` endpoint.

    Returns a ``(available_slots, total_slots)`` tuple.  Both default to
    ``0`` on any failure (HTTP error, connection error, timeout, or
    unexpected response shape).

    Many llama-server instances require ``?model=...`` on the ``/slots``
    endpoint and return HTTP 400 without it (LP-0MSHFGO0M003Q5BL), so
    pass *model* when the current model is known.

    When *base_url* is provided (a full ``http://host:port`` URL), the
    query targets that specific llama-server instance (LP-0MRPILSMW004T4H8).
    Otherwise ``http://localhost:{llama_port}`` is used.


    The 2.0-second default timeout matches the original inline query in
    ``get_llama_local_status()``.

    On a successful query with total > 0 the last-known counts cache is
    updated (graceful degradation, LP-0MSVP7XJ6008QPKX); on failure the
    ``llama_slots_query_failures_total`` metric is incremented so a
    sustained /slots outage surfaces as an alert.

    ``status_out`` (optional, additive) is filled with the *outcome* of the
    fresh query — ``{"status": int | None, "reason": str | None}`` — so a
    caller can distinguish a definitive answer (e.g. HTTP 400 "model not
    found": llama-server's router has unloaded the idle model) from a
    transient failure (500/timeout/connection). Both collapse to ``(0, 0)``
    here; only the caller can decide whether serving cached counts is
    truthful (LP-0MVKSXR4P001V0CM AC3).
    """
    try:
        resolved_model = _resolve_slots_model_id(model)
        url = _build_llama_url(llama_port, "/slots", base_url=base_url)
        url = f"{url}?model={resolved_model}"
        # LP-0MUCEFD5B003TURT: coalesce concurrent /slots polls behind a
        # short TTL so N status pollers produce a bounded number of upstream
        # requests (not N per interval).
        # LP-0MVVXGLTM008ROJ9: the counts pair and the per-slot detail of the
        # same poll are derived from ONE shared snapshot, so this read performs
        # at most one bounded upstream fetch per poll.
        snapshot = await _shared_slots_snapshot(
            url,
            timeout=timeout,
            client=client,
            provenance_out=provenance_out,
            status_out=status_out,
        )
        if snapshot.ok:
            _record_slots_query_success()
            if snapshot.total_slots > 0:
                _record_last_slot_counts(
                    snapshot.available_slots, snapshot.total_slots
                )
                # A successful counts read is fresh evidence: clear any
                # recorded staleness reason so the published field never
                # lingers from an earlier failed poll
                # (LP-0MW1VVIPG008896N).
                reset_slots_stale_reason()
            return snapshot.available_slots, snapshot.total_slots
        if snapshot.pending:
            # The poll's budget expired while the shared fetch is still in
            # flight. Nothing failed (yet), so no failure metric and no stale
            # reason are recorded: the caller's caches serve the poll.
            return 0, 0
        _record_slots_query_failure(snapshot.reason or "unknown", port=llama_port)
        return 0, 0
    except TimeoutError:
        _record_slots_query_failure("timeout", port=llama_port)
        _set_slots_status_out(status_out, reason="timeout")
    except Exception as exc:
        reason = classify_slots_transport_failure(exc)
        _record_slots_query_failure(reason, port=llama_port)
        _set_slots_status_out(status_out, reason=reason)
    return 0, 0


def classify_slots_transport_failure(exc: BaseException) -> str:
    """Map a ``/slots`` transport exception onto the failure-label vocabulary.

    The ``llama_slots_query_failures_total`` labels are shared by every
    ``/slots`` caller (``monitoring/slots_query_alerts.yaml`` matches them), so
    the mapping lives once here instead of being re-spelled per call site
    (LP-0MWCOMI160011F6C AC3):

    * ``httpx.TimeoutException`` — ``ConnectTimeout``, ``ReadTimeout``,
      ``WriteTimeout``, ``PoolTimeout`` — becomes ``timeout``.
    * ``httpx.NetworkError`` (``ConnectError``, ``ReadError``, ``WriteError``,
      ``CloseError``) and the builtin ``ConnectionError``/``OSError`` family
      become ``connection_error``.
    * Anything else stays ``unknown``.

    Before this mapping every httpx transport error fell into the generic
    branch and was recorded as ``unknown``, so the 2026-11-11 starvation (a
    permanently failing ``/slots`` probe after a child-port change) could not
    be diagnosed from the metric.
    """
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, (httpx.NetworkError, ConnectionError, OSError)):
        return "connection_error"
    return "unknown"


def _set_slots_status_out(
    status_out: dict | None, *, status: int | None = None, reason: str | None = None
) -> None:
    """Fill the optional ``status_out`` dict from ``_query_slots``."""
    if status_out is None:
        return
    try:
        status_out["status"] = status
        status_out["reason"] = reason
    except Exception:
        pass


def slots_failure_is_definitive_model_absent(status_out: dict | None) -> bool:
    """True when the fresh ``/slots`` failure is a definitive "no such model".

    llama-server's router answers ``/slots?model=<name>`` with HTTP 400 (or
    404) when no instance of *name* is loaded — its idle-model unload does
    this, as does the window before a preload finishes. That is a fresh,
    truthful "no slots right now", not a transient outage, so callers must
    not substitute cached counts/detail (a fossil snapshot of the last
    request) for it. Any other reason (500, timeout, connection error, bad
    payload) is transient and keeps the graceful-degradation path
    (LP-0MSVP7XJ6008QPKX, LP-0MVKSXR4P001V0CM AC3).
    """
    if not isinstance(status_out, dict):
        return False
    return status_out.get("reason") in ("http_400", "http_404")


def _record_last_slot_counts(available_slots: int, total_slots: int) -> None:
    """Store the last successful slot counts with a monotonic timestamp."""
    global _last_slot_counts_cache
    _last_slot_counts_cache = (available_slots, total_slots, time.monotonic())


def _invalidate_child_port_on_connection_error(
    reason: str | None, port: int | None
) -> None:
    """Drop a cached positive child-port entry after a connection failure.

    A ``/slots`` poll failing with ``connection_error`` against a previously
    discovered child port means the port is dead (the child moved/restarted).
    Clearing the positive cache entry forces the next discovery to re-run and
    validate a fresh signal instead of pinning the dead port until the 300 s
    TTL expires (LP-0MXVV1NUF008AZY3 AC2/AC3). Best-effort: discovery must
    never break failure recording.
    """
    if reason != "connection_error" or port is None:
        return
    try:
        from proxy.router_helpers import _invalidate_child_port

        _invalidate_child_port(port)
    except Exception:
        pass


# ===================================================================
# Sustained connection_error escalation (LP-0MXVV1OMS007LDKR)
#
# The 2026-12-20 blackout was a sustained ~0.3/s connection_error stream
# against a dead discovered child port. The existing ``rate > 1`` alert never
# fired, the per-failure cache invalidation was not enough to force a fresh
# discovery window, and nothing reached proxy.log. Track consecutive
# connection_error failures inside a rolling window; once the threshold is
# reached, invalidate the child-port positive cache through the
# LP-0MXVV1NUF008AZY3 hook (forcing re-discovery within the normal cadence) and
# emit a throttled WARNING naming the sustained condition. A success or any
# non-connection_error outcome resets the streak.
# ===================================================================

_SLOTS_CONNECTION_ERROR_THRESHOLD_DEFAULT = 3
_SLOTS_CONNECTION_ERROR_WINDOW_SECONDS_DEFAULT = 60.0
_SLOTS_CONNECTION_ERROR_WARN_INTERVAL_SECONDS_DEFAULT = 300.0

_sustained_connection_error_lock = threading.Lock()
_sustained_connection_error_events: list[float] = []
_sustained_connection_error_last_warn_ts: float | None = None


def _sustained_connection_error_threshold() -> int:
    """Consecutive connection_error failures required to escalate."""
    raw = os.environ.get(
        "SLOTS_CONNECTION_ERROR_SUSTAINED_THRESHOLD",
        str(_SLOTS_CONNECTION_ERROR_THRESHOLD_DEFAULT),
    )
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return _SLOTS_CONNECTION_ERROR_THRESHOLD_DEFAULT


def _sustained_connection_error_window_seconds() -> float:
    """Rolling window (seconds) over which failures must stay consecutive."""
    raw = os.environ.get(
        "SLOTS_CONNECTION_ERROR_SUSTAINED_WINDOW_SECONDS",
        str(_SLOTS_CONNECTION_ERROR_WINDOW_SECONDS_DEFAULT),
    )
    try:
        return max(0.001, float(raw))
    except (TypeError, ValueError):
        return _SLOTS_CONNECTION_ERROR_WINDOW_SECONDS_DEFAULT


def _sustained_connection_error_warn_interval_seconds() -> float:
    """Minimum seconds between repeated sustained-condition warnings."""
    raw = os.environ.get(
        "SLOTS_CONNECTION_ERROR_WARN_INTERVAL_SECONDS",
        str(_SLOTS_CONNECTION_ERROR_WARN_INTERVAL_SECONDS_DEFAULT),
    )
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return _SLOTS_CONNECTION_ERROR_WARN_INTERVAL_SECONDS_DEFAULT


def reset_sustained_connection_error_state() -> None:
    """Clear the sustained connection_error tracker (test isolation)."""
    global _sustained_connection_error_last_warn_ts
    with _sustained_connection_error_lock:
        _sustained_connection_error_events.clear()
        _sustained_connection_error_last_warn_ts = None


def _record_slots_query_success() -> None:
    """Reset the consecutive connection_error streak after a good /slots read."""
    with _sustained_connection_error_lock:
        _sustained_connection_error_events.clear()


def _track_sustained_connection_error(
    reason: str | None, port: int | None
) -> None:
    """Track connection_error streaks and escalate once sustained.

    Escalation is throttled: while the condition persists, re-invalidation and
    the WARNING happen at most once per
    :func:`_sustained_connection_error_warn_interval_seconds`.
    """
    global _sustained_connection_error_last_warn_ts
    if reason != "connection_error":
        _record_slots_query_success()
        return
    now = time.monotonic()
    threshold = _sustained_connection_error_threshold()
    window = _sustained_connection_error_window_seconds()
    warn_interval = _sustained_connection_error_warn_interval_seconds()
    with _sustained_connection_error_lock:
        _sustained_connection_error_events[:] = [
            ts
            for ts in _sustained_connection_error_events
            if now - ts <= window
        ]
        _sustained_connection_error_events.append(now)
        count = len(_sustained_connection_error_events)
        if count < threshold:
            return
        last_warn = _sustained_connection_error_last_warn_ts
        if last_warn is not None and now - last_warn < warn_interval:
            return
        _sustained_connection_error_last_warn_ts = now
        span = now - _sustained_connection_error_events[0]
        escalation = (count, span)
    try:
        from proxy.router_helpers import _invalidate_child_port

        _invalidate_child_port(port)
    except Exception:
        pass
    try:
        _srv().logger.warning(
            "slots_connection_error_sustained: %d consecutive /slots "
            "connection_error failures within %.1fs (port=%s); "
            "invalidated cached child port and forcing re-discovery",
            escalation[0],
            escalation[1],
            port,
        )
    except Exception:
        pass


def _record_slots_query_failure(reason: str, port: int | None = None) -> None:
    """Increment the /slots query failure metric and record the stale reason.

    Best-effort on both counts (LP-0MW1VVIPG008896N): the metric increment is
    wrapped exactly as before, and the reason is mapped onto the enumerated
    ``slots_stale_reason`` vocabulary and recorded for the status payload. The
    metric *label* is passed through unchanged, so
    ``monitoring/slots_query_alerts.yaml`` keeps matching.

    *port* is the resolved target port (optional, keyword-compatible): on a
    ``connection_error`` the matching positive child-port cache entry is
    invalidated so the next discovery re-runs instead of serving a dead port
    (LP-0MXVV1NUF008AZY3 AC2/AC3).
    """
    try:
        from proxy.metrics import record_slots_query_failure

        record_slots_query_failure(reason)
    except Exception:
        pass
    record_slots_stale_reason(classify_slots_failure_reason(reason))
    _invalidate_child_port_on_connection_error(reason, port)
    _track_sustained_connection_error(reason, port)


def _slot_context_tokens(slot: dict) -> int | None:
    """Return the slot's current **prefill progress** (tokens processed).

    The maximum of the slot's ``n_past`` and ``n_prompt_tokens_processed``
    fields when present (older llama.cpp builds that still report per-slot
    prefill progress; LP-0MSE05J53004C6EL), else ``None``. llama.cpp b8782
    removed both fields from the ``/slots`` response
    (LP-0MSUO5Z0K007HBSS), so ``None`` is the *honest* value on modern
    builds — the caller must not fabricate a context size (LP-0MVGDUVGE0024YAI
    AC3/AC7: null ETA rather than a misleading estimate).

    This is **not** the resident (cached) prefix size: on the deployed build
    ``n_prompt_tokens_processed`` is the count of *newly prefilled* tokens
    (LP-0MXUAJQS60060IO4). Residency reads
    :func:`_slot_cached_prefix_tokens` instead.
    """
    candidates = [
        c
        for c in (slot.get("n_past"), slot.get("n_prompt_tokens_processed"))
        if isinstance(c, (int, float)) and c >= 0
    ]
    return int(max(candidates)) if candidates else None


def _slot_cached_prefix_tokens(slot: dict) -> int | None:
    """Return the slot's resident (cached) prefix size, or ``None``.

    Prefers ``n_prompt_tokens_cache`` — the count llama-server reports as
    served from its prompt cache — and falls back to ``n_past`` on older
    builds that report no cache field. ``n_prompt_tokens_processed`` is
    deliberately **not** a candidate: it counts newly prefilled tokens, not
    the resident prefix (LP-0MXUAJQS60060IO4). ``None`` is the honest
    *unknown* (a build that reports neither field) and must never be read as
    a zero-size prefix.
    """
    for key in ("n_prompt_tokens_cache", "n_past"):
        value = slot.get(key)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value >= 0
        ):
            return int(value)
    return None


async def _query_slots_detail(
    llama_port: int,
    timeout: float = 2.0,
    model: str | None = None,
    endpoint: str | None = None,
    _client: httpx.AsyncClient | None = None,
    provenance_out: dict | None = None,
    status_out: dict | None = None,
) -> list[dict]:
    """Query the llama-server ``/slots`` endpoint and return per-slot details.

    By default creates its own ``httpx.AsyncClient`` for each call,
    avoiding shared-client state issues.  Uses httpx's built-in timeout
    (not ``asyncio.wait_for``) to avoid cancellation-related bugs with
    httpx's internal connection management (Python 3.12+).

    Args:
        llama_port: Port llama-server is listening on.
        timeout: Request timeout in seconds.
        model: Optional model name to filter slots.  Many llama-server
            instances require ``?model=...`` on the ``/slots`` endpoint
            and return HTTP 400 without it.
        _client: Internal — for testing only.  Pass a mock client to
            avoid real HTTP calls in unit tests.
        status_out: Optional (additive) outcome dict filled with the failure
            ``{"status": int | None, "reason": str | None}`` — the same shape
            ``_query_slots`` publishes — so the ``/llama/local/status`` detail
            path can record ``llama_slots_query_failures_total{reason=...}``
            with ``timeout`` and ``http_<code>`` distinguished
            (LP-0MW3ED73W007JYGI). ``status_out is None`` (every call site but
            the status path) records nothing and changes no behaviour; the
            general caller-tagged call-site instrumentation remains
            LP-0MVTDMXXH005D5D5's.

    Returns a list of dicts, one per slot, with keys:

    - ``slot_id`` (int) — slot identifier from the response.
    - ``is_processing`` (bool) — whether the slot is actively processing.
    - ``n_decoded`` (int or ``None``) — the number of decoded tokens so far.
    - ``context_tokens`` (int or ``None``) — current prompt progress
      (``max(n_past, n_prompt_tokens_processed)``) when the build reports it,
      else ``None``; feeds per-slot ``phase``/``prefill_eta_seconds``
      (LP-0MVGDUVGE0024YAI AC5/AC3).
    - ``id_task`` (int or ``None``) — the llama task id the deployed build
      publishes for the slot (``None`` when it publishes none, ``-1`` for its
      idle sentinel); read by
      :func:`slot_task_id_from_cache` to attribute a dispatch to a backend
      task (LP-0MW959RRO008AAH9 AC10b). Appended last so the pre-existing
      keys keep their positions.
    - ``cached_prefix_tokens`` (int or ``None``) — the resident (cached)
      prefix size (:func:`_slot_cached_prefix_tokens`: ``n_prompt_tokens_cache``
      else ``n_past``, ``None`` when unknown), kept separate from the
      prefill-progress ``context_tokens`` so the admission ladder never reads
      newly prefilled tokens as resident (LP-0MXUAJQS60060IO4). Appended last
      so the pre-existing keys keep their positions.

    Returns an empty list on any failure (HTTP error, connection error,
    timeout, or unexpected response shape).

    LP-0MVVXGLTM008ROJ9: when the read runs inside ``slots_read_scope()`` it is
    served from the same shared snapshot as ``_query_slots()``, so a status
    poll performs at most one upstream fetch and the per-slot
    ``is_processing`` values cannot disagree with the counts pair.
    """
    resolved_model = _resolve_slots_model_id(model)
    url = ""
    try:
        url = _build_llama_url(llama_port, "/slots", base_url=endpoint)
        url = f"{url}?model={resolved_model}"
        if _client is not None:
            # Test-only direct path: one caller-supplied client, no coalescing.
            _note_slots_provenance(
                provenance_out, source="upstream", fetched_at=None, upstream_calls=1
            )
            slots_resp = await _client.get(url)
            status = int(getattr(slots_resp, "status_code", 0) or 0)
            payload = (
                await _safe_parse_json_response(slots_resp) if status == 200 else None
            )
            snapshot = _snapshot_from_payload(
                status,
                payload,
                fetched_at=None,
                source="upstream",
                upstream_calls=1,
                status_out=status_out,
            )
        else:
            # LP-0MUCEFD5B003TURT: coalesce concurrent /slots polls.
            snapshot = await _shared_slots_snapshot(
                url,
                timeout=timeout,
                provenance_out=provenance_out,
                status_out=status_out,
            )
        if not snapshot.reason and not snapshot.pending:
            _record_slots_query_success()
        if snapshot.reason and not snapshot.pending:
            # LP-0MW3ED73W007JYGI: publish the phase outcome (opt-in via
            # ``status_out``) so the status handler can record the failure
            # reason instead of the detail path swallowing it into a debug log
            # (the measured 36 % failure rate was invisible in the metrics
            # surface).
            _invalidate_child_port_on_connection_error(
                snapshot.reason, llama_port
            )
            _srv().logger.debug(
                "Slot detail query failed [%s] for %s", snapshot.reason, url
            )
        return [dict(slot) for slot in snapshot.slots]
    except TimeoutError:
        # LP-0MW3ED73W007JYGI: distinguish a timeout from an HTTP error on the
        # status detail path (``_query_slots`` already does this for counts).
        _set_slots_status_out(status_out, reason="timeout")
        _srv().logger.debug("Slot detail query timed out for %s", url)
    except Exception as exc:
        # LP-0MWCOMI160011F6C AC3: httpx transport errors are classified, not
        # collapsed into ``unknown`` (the shared mapping keeps the label
        # vocabulary identical to ``_query_slots``).
        reason = classify_slots_transport_failure(exc)
        _invalidate_child_port_on_connection_error(reason, llama_port)
        _set_slots_status_out(status_out, reason=reason)
        _srv().logger.debug(
            "Slot detail query failed [%s] for %s: %s",
            type(exc).__name__, url, exc,
        )
    return []


# ===================================================================
# Slot-occupancy sampling for Prometheus (LP-0MVT1O0VG00905EL)
#
# Power/VRAM/GTT reach Prometheus through node_exporter, but nothing published
# llama-server *workload*, so "the GPU drew 115 W" could not be attributed to
# llama-server. The proxy is the only component with a working /slots path
# (child-port discovery, single-flight coalescing, failure counter), so the
# sampler lives here rather than in a second host-side poller.
#
# Two hard requirements shape this code:
#
#   1. **Reuse the coalesced path.** A dedicated /slots client would multiply
#      upstream requests on an endpoint that has already produced 1 392 timeout
#      failures on this host, so every sample goes through
#      ``_fetch_slots_payload()`` (1 s TTL, single-flight, 5 s failure backoff)
#      targeting the discovered child port via ``_resolve_local_slots_target()``.
#   2. **A failed query publishes nothing.** ``record_slot_occupancy(None)``
#      leaves every gauge untouched; the heartbeat
#      ``llama_slots_sample_timestamp_seconds`` therefore stops advancing, which
#      is what makes a gap queryable instead of invisible.
# ===================================================================

DEFAULT_SLOT_METRICS_INTERVAL_SECONDS = 10.0
"""Default sampler cadence (``server.llama_slot_metrics_interval_seconds``).

One sample per 10 s bounds the added upstream load to less than the existing
model-health loop's cadence, and Prometheus scrapes at 15 s so the extra
resolution is not wasted.
"""

_SLOT_METRICS_TIMEOUT_SECONDS = 2.0
"""``/slots`` budget for one sampler fetch — the existing 2 s default.

Deliberately not configurable: the sampler must never extend the timeout budget
of the status/progress paths that share the coalesced fetch.
"""


def _slot_metrics_interval_seconds(server_cfg: dict | None = None) -> float:
    """Resolve the sampler cadence from the ``server`` config section.

    Args:
        server_cfg: The config's ``server`` mapping (or ``None``/``{}`` when
            absent).

    Returns:
        The configured interval in seconds. An absent or malformed value falls
        back to :data:`DEFAULT_SLOT_METRICS_INTERVAL_SECONDS`; a value ``<= 0``
        means "disabled" and is returned as ``0.0`` (distinguishable from the
        default so an explicit opt-out is honoured rather than silently
        replaced by 10 s).
    """
    if not isinstance(server_cfg, dict):
        return DEFAULT_SLOT_METRICS_INTERVAL_SECONDS
    raw = server_cfg.get("llama_slot_metrics_interval_seconds")
    if raw is None:
        return DEFAULT_SLOT_METRICS_INTERVAL_SECONDS
    try:
        interval = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_SLOT_METRICS_INTERVAL_SECONDS
    return max(0.0, interval)


async def _fetch_slots_payload_for_sampler(
    url: str, timeout: float
) -> tuple[list | None, str | None]:
    """Fetch one ``/slots`` payload for the sampler, classifying failures.

    Returns ``(payload, None)`` on a healthy 200 list body, else
    ``(None, reason)`` where *reason* is the label the existing
    ``llama_slots_query_failures_total{reason=...}`` counter uses
    (``http_<code>``, ``timeout``, ``connection_error``, ``invalid_payload``,
    ``unknown``).

    The classification mirrors ``_query_slots()`` on purpose: the sampler needs
    the raw list (per-slot ``is_processing`` / ``id_task``) rather than the
    ``(available, total)`` tuple, so it calls the shared coalesced fetch itself
    and must keep the failure vocabulary identical for the alert to work.
    """
    try:
        status, data = await _fetch_slots_payload(url, timeout, None)
    except TimeoutError:
        return None, "timeout"
    except Exception as exc:
        return None, classify_slots_transport_failure(exc)
    if status != 200:
        return None, f"http_{status}"
    if not isinstance(data, list):
        return None, "invalid_payload"
    return data, None


async def _sample_slot_occupancy(srv) -> dict | None:
    """Take one slot-occupancy sample, or ``None`` when ``/slots`` failed.

    Targets the discovered local child port (the router serialises
    ``/slots?model=...`` behind the busy child and answers 500 to a cancelled
    proxied poll) and goes through the coalesced fetch, so the sampler adds no
    new HTTP client and no new request volume beyond its interval.

    On failure the existing failure counter is incremented and ``None`` is
    returned — the caller must publish nothing (never zero busy slots).
    """
    from proxy.metrics import summarise_slot_occupancy

    config = getattr(srv, "config", None) or {}
    server_cfg = config.get("server", {}) if isinstance(config, dict) else {}
    try:
        llama_port = int(server_cfg.get("llama_server_port", 8080) or 8080)
    except (TypeError, ValueError):
        llama_port = 8080
    model = getattr(srv, "current_model", None) or None

    try:
        from proxy.router_helpers import _resolve_local_slots_target

        # Filter to the current model so the sample does not describe the idle
        # embedding child while the chat model is the one doing work.
        _, llama_port = _resolve_local_slots_target(
            srv, model=model, router_port=llama_port
        )
    except Exception:
        # Discovery is best-effort: fall back to the router port and let the
        # fetch below report the outcome (a failure still publishes nothing).
        pass

    if llama_port is None:
        # LP-0MVWBXEAI008YZ7B AC6: the resolver's (None, None) skip sentinel —
        # the model is definitively not loaded. The sampler publishes nothing
        # (no gauges, no failure counter: the poll was deliberately skipped,
        # not a failed sample) exactly like its failure path.
        return None

    url = _build_llama_url(llama_port, "/slots")
    # Never model-less: the router answers a bare /slots with HTTP 400, so a
    # missing current_model is filled from the cached /models resolution
    # (slice 4, LP-0MVU7ZZIA0092AXW).
    url = f"{url}?model={_resolve_slots_model_id(model)}"

    payload, reason = await _fetch_slots_payload_for_sampler(
        url, _SLOT_METRICS_TIMEOUT_SECONDS
    )
    if payload is None:
        _record_slots_query_failure(reason or "unknown", port=llama_port)
        return None
    _record_slots_query_success()
    return summarise_slot_occupancy(payload, sampled_at=time.time())


async def _slot_metrics_loop(
    interval_seconds: float | None = None, srv=None
) -> None:
    """Refresh the slot-occupancy gauges on a fixed interval.

    Takes one sample immediately so the first Prometheus scrape after a proxy
    restart already sees occupancy, then repeats every *interval_seconds*.

    Args:
        interval_seconds: Cadence override; resolved from
            ``server.llama_slot_metrics_interval_seconds`` when ``None``. A value
            ``<= 0`` disables sampling and returns immediately.
        srv: Server module stand-in (tests); defaults to the live
            ``proxy.server`` module.

    Never lets a sample failure escape: an exception is swallowed so one bad
    iteration cannot cancel the sampler (or the proxy's lifespan) — the gauge
    values simply stay at the previous successful sample.
    """
    if srv is None:
        srv = _srv()
    if interval_seconds is None:
        config = getattr(srv, "config", None) or {}
        server_cfg = config.get("server", {}) if isinstance(config, dict) else {}
        interval_seconds = _slot_metrics_interval_seconds(server_cfg)

    logger = getattr(srv, "logger", None)
    if interval_seconds <= 0:
        if logger is not None:
            logger.info(
                "Slot occupancy sampler disabled "
                "(server.llama_slot_metrics_interval_seconds=%s)",
                interval_seconds,
            )
        return

    if logger is not None:
        logger.info(
            "Slot occupancy sampler started (interval %.1fs)", interval_seconds
        )

    while True:
        try:
            snapshot = await _sample_slot_occupancy(srv)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A sampler bug must not take the proxy down; the gauges keep their
            # last successful values and the failure counter stays untouched
            # (only classified /slots failures are counted there).
            if logger is not None:
                logger.debug(
                    "Slot occupancy sample failed [%s]: %s",
                    type(exc).__name__,
                    exc,
                )
            snapshot = None
        try:
            from proxy.metrics import record_slot_occupancy

            record_slot_occupancy(snapshot)
        except Exception:
            pass
        # LP-0MVZ810NG008A3EW AC3: the same cadence refreshes the host-memory
        # pressure gauges. Cheap (one /proc read and two sysfs reads) and
        # independent of the /slots result — pressure is what warns before the
        # kernel watermark, so it must not stop when a slot query fails.
        try:
            from proxy import host_pressure as _host_pressure
            from proxy.metrics import record_host_pressure

            record_host_pressure(
                _host_pressure.read_memory_snapshot(), time.time()
            )
        except Exception:
            pass
        await asyncio.sleep(interval_seconds)


async def _query_slots_progress(
    llama_port: int,
    timeout: float = 2.0,
    model: str | None = None,
    endpoint: str | None = None,
    _client: httpx.AsyncClient | None = None,
) -> dict[int, dict]:
    """Query the llama-server ``/slots`` endpoint for per-slot prefill state.

    Returns a dict mapping slot id -> ``{"progress": int|None,
    "processing": bool}``:

    - *progress* — the maximum of the slot's ``n_past`` and
      ``n_prompt_tokens_processed`` fields when present (older llama.cpp
      builds that still report per-slot prefill progress;
      LP-0MSE05J53004C6EL), else ``None``. llama.cpp b8782 removed both
      fields from the ``/slots`` response (LP-0MSUO5Z0K007HBSS).
    - *processing* — the slot's ``is_processing`` flag, the only per-slot
      liveness signal b8782 still exposes. While True the slot is actively
      working a request (prefill or generation), so the dispatch lease can
      be kept alive on liveness even when no numeric progress is reported.

    When *endpoint* is provided (a full ``http://host:port`` URL), the
    query targets that specific llama-server instance
    (LP-0MRPILSMW004T4H8). Otherwise ``http://localhost:{llama_port}``
    is used.

    Returns an empty dict on any failure (HTTP error, connection error,
    timeout, or unexpected response shape), mirroring ``_query_slots_detail``.

    Pass ``_client`` only in tests to avoid real HTTP.
    """
    resolved_model = _resolve_slots_model_id(model)
    url = ""
    try:
        url = _build_llama_url(llama_port, "/slots", base_url=endpoint)
        url = f"{url}?model={resolved_model}"
        if _client is not None:
            slots_resp = await _client.get(url)
            if slots_resp.status_code == 200:
                slots_data = await _safe_parse_json_response(slots_resp)
            else:
                slots_data = None
        else:
            # LP-0MUCEFD5B003TURT: coalesce concurrent /slots polls.
            status, slots_data = await _fetch_slots_payload(url, timeout, None)
            if status != 200:
                slots_data = None
        if isinstance(slots_data, list):
            result: dict[int, dict] = {}
            for i, slot in enumerate(slots_data):
                if not isinstance(slot, dict):
                    continue
                sid = slot.get("id", i)
                progress = _slot_context_tokens(slot)
                result[sid] = {
                    "progress": progress,
                    "processing": bool(slot.get("is_processing", False)),
                }
            return result
    except Exception as exc:
        _srv().logger.debug(
            "Slot progress query failed [%s] for %s: %s",
            type(exc).__name__, url, exc,
        )
    return {}


# ===================================================================
# SSE clients for real-time broadcasts
# ===================================================================

sse_clients: set[asyncio.Queue] = set()
log_tail_clients: set[asyncio.Queue] = set()


# ===================================================================
# Last-known slot details cache
#
# Shared module-level cache so that both ``_periodic_broadcast_loop()`` and
# per-connection SSE handlers (``ui.status_events()``) can survive transient
# timeouts when llama-server is busy generating tokens.
# ===================================================================

_last_slot_details_cache: list[dict] = []
"""Last successful result from ``_query_slots_detail()``.

Updated by ``_periodic_broadcast_loop()`` on each successful query.
Read by ``status_events()`` in ``proxy.ui`` and by the
``/llama/local/status`` handler (``proxy.handlers``) as a fallback when
the initial /slots query fails or times out (LP-0MUFSVXID0039ZAQ).

Also the measurement source of the residency-aware admission view
(``proxy.residency.get_residency_view()``, LP-0MVN1IQTF0037WTG AC1): local
admission must never issue a synchronous ``/slots`` call, so it ages this
cache instead. Its freshness stamp is ``_last_slot_details_at``.
"""


_last_slot_details_at: float = 0.0
"""``time.monotonic()`` stamp of the last successful ``/slots`` snapshot.

Set only when a fresh ``/slots`` query populated
``_last_slot_details_cache`` (never when the last-known cache is reused), so
``proxy.residency`` can age the measurement and fail open when it is stale.
"""


# ---------------------------------------------------------------------------
# Budget-aware ``/slots`` poll timeout (LP-0MXBECO6U003HK6O, Option 2)
#
# ``_periodic_broadcast_loop`` is the single writer of ``_last_slot_details_at``
# (through ``_resolve_slot_details_for_enrichment``) — documented in
# LP-0MXBECPK70033O2U (docs/local-slots-observability.md) together with the
# four failure modes that leave the stamp unadvanced (timeout, empty
# response, skip sentinel, server not running). A poll that times out
# consumes its whole timeout without advancing the stamp, so the pre-fix loop
# (1 s sleep + 5 s poll timeout + 1 s sleep) aged the snapshot past the 5 s
# residency ceiling after a single failed poll -- the ``refresh_stalled``
# attribution class (1,045 of 1,257 ``unavailable:stale_view`` decisions,
# 83.1 %).
#
# Each attempt's timeout is now bounded to half the remaining trust budget, so
# a failed or slow poll always leaves room for the next poll to land inside the
# ceiling. A failed poll never advances the stamp (no fabricated freshness),
# and once the ceiling is already blown the loop falls back to one full-cap
# best-effort attempt per iteration (natural backoff: a hard-down backend is
# polled at the slow cadence instead of hammered).
# ---------------------------------------------------------------------------

#: Per-attempt cap for a ``/slots`` poll (the pre-fix inline 5.0 s timeout;
#: used when the freshness budget is already exhausted or no stamp exists yet).
_SLOTS_POLL_TIMEOUT_SECONDS: float = 5.0

#: Minimum worth-attempting poll budget; below this an attempt cannot land
#: useful data inside the ceiling and the full-cap best-effort attempt is used.
_SLOTS_POLL_MIN_ATTEMPT_SECONDS: float = 0.5


def _slots_poll_attempt_timeout() -> float:
    """Timeout (seconds) for the next ``/slots`` poll attempt.

    Bounded to half of the remaining residency freshness budget so that a
    timed-out attempt still leaves room for the following poll to land inside
    :data:`proxy.residency.RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS`. When the
    ceiling is already blown (or no snapshot stamp exists yet) the full
    per-attempt cap is used best-effort: a successful poll fully restores
    freshness either way. Fail-open: never raises and never returns less than
    :data:`_SLOTS_POLL_MIN_ATTEMPT_SECONDS` while the ceiling is intact.
    """
    try:
        from proxy.residency import RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS

        stamp = float(_last_slot_details_at or 0.0)
        if _last_slot_details_cache and stamp > 0.0:
            remaining = RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS - (
                time.monotonic() - stamp
            )
            if remaining > _SLOTS_POLL_MIN_ATTEMPT_SECONDS:
                return max(
                    _SLOTS_POLL_MIN_ATTEMPT_SECONDS,
                    min(_SLOTS_POLL_TIMEOUT_SECONDS, remaining / 2.0),
                )
    except Exception:
        pass
    return _SLOTS_POLL_TIMEOUT_SECONDS


# ===================================================================
# Residency refresh-outcome record (LP-0MXBECMTA006JU7R)
#
# The decision line's ``residency_snapshot_age_s=`` says how old the snapshot
# was; this record says *why* — the outcome of the most recent refresh attempt
# that feeds ``_last_slot_details_cache`` / ``_last_slot_details_at``. It is
# the small module-level record updated by the refresh path
# (``_periodic_broadcast_loop`` and the SSE initial payload), read by
# ``proxy.provider._log_residency_decision`` and mapped onto a closed
# vocabulary so a failed poll is distinguishable from an aged snapshot.
#
# Fail-open by contract: the refresh path must never break because a metric
# recorder failed, so every function here swallows its own faults and the
# published value is always a member of
# :data:`RESIDENCY_REFRESH_OUTCOME_VOCABULARY`.
# ===================================================================

#: The snapshot stamp advanced inside the residency age ceiling.
RESIDENCY_REFRESH_OUTCOME_FRESH = "fresh"
#: A snapshot exists but its stamp is older than the residency age ceiling.
RESIDENCY_REFRESH_OUTCOME_AGED = "aged"
#: Never sampled (no snapshot stamp / no snapshot).
RESIDENCY_REFRESH_OUTCOME_ABSENT = "absent"
#: The most recent poll returned an empty/failed response.
RESIDENCY_REFRESH_OUTCOME_POLL_FAILED = "poll_failed"
#: The most recent poll timed out.
RESIDENCY_REFRESH_OUTCOME_POLL_TIMEOUT = "poll_timeout"
#: The most recent poll was skipped by the ``_resolve_local_slots_target``
#: ``(None, None)`` sentinel — no ``/slots`` request was issued.
RESIDENCY_REFRESH_OUTCOME_POLL_SKIPPED = "poll_skipped"

#: The whole closed vocabulary of ``residency_refresh_outcome=`` values.
RESIDENCY_REFRESH_OUTCOME_VOCABULARY: tuple[str, ...] = (
    RESIDENCY_REFRESH_OUTCOME_FRESH,
    RESIDENCY_REFRESH_OUTCOME_AGED,
    RESIDENCY_REFRESH_OUTCOME_ABSENT,
    RESIDENCY_REFRESH_OUTCOME_POLL_FAILED,
    RESIDENCY_REFRESH_OUTCOME_POLL_TIMEOUT,
    RESIDENCY_REFRESH_OUTCOME_POLL_SKIPPED,
)

#: Internal refresh-attempt outcomes accepted by
#: :func:`record_slots_refresh_outcome`. A successful attempt is rendered as
#: ``fresh`` or ``aged`` from the snapshot stamp at decision time; the failure
#: attempts map 1:1 onto their published tokens.
SLOTS_REFRESH_ATTEMPT_SUCCESS = "success"
SLOTS_REFRESH_ATTEMPT_TIMEOUT = "timeout"
SLOTS_REFRESH_ATTEMPT_EMPTY_RESPONSE = "empty_response"
SLOTS_REFRESH_ATTEMPT_SKIPPED = "skipped"
SLOTS_REFRESH_ATTEMPT_VOCABULARY: tuple[str, ...] = (
    SLOTS_REFRESH_ATTEMPT_SUCCESS,
    SLOTS_REFRESH_ATTEMPT_TIMEOUT,
    SLOTS_REFRESH_ATTEMPT_EMPTY_RESPONSE,
    SLOTS_REFRESH_ATTEMPT_SKIPPED,
)

_REFRESH_OUTCOME_LOCK = threading.Lock()
_last_slots_refresh_attempt: str | None = None


def record_slots_refresh_outcome(outcome: str | None) -> None:
    """Record the outcome of the most recent refresh attempt (fail-open).

    *outcome* is one of :data:`SLOTS_REFRESH_ATTEMPT_VOCABULARY` (``success``
    / ``timeout`` / ``empty_response`` / ``skipped``); ``None`` clears the
    record. An unrecognised value is ignored rather than stored, so a typo or
    a future producer cannot widen the vocabulary; a fault in the recorder is
    swallowed so the refresh path can never fail on observability.
    """
    global _last_slots_refresh_attempt
    try:
        if outcome is None:
            with _REFRESH_OUTCOME_LOCK:
                _last_slots_refresh_attempt = None
        elif outcome in SLOTS_REFRESH_ATTEMPT_VOCABULARY:
            with _REFRESH_OUTCOME_LOCK:
                _last_slots_refresh_attempt = outcome
    except Exception:
        pass


def last_slots_refresh_attempt() -> str | None:
    """The recorded refresh-attempt outcome, or ``None`` (fail-open)."""
    try:
        with _REFRESH_OUTCOME_LOCK:
            return _last_slots_refresh_attempt
    except Exception:
        return None


def reset_slots_refresh_outcome() -> None:
    """Clear the refresh-outcome record (test isolation)."""
    record_slots_refresh_outcome(None)


def _record_slots_refresh_result(
    slot_details,
    *,
    status_out=None,
    skipped: bool = False,
) -> None:
    """Classify one refresh attempt's result and record its outcome.

    Distinguishes the four refresh-path outcomes the decision line reports:

    - ``skipped`` (the resolver's ``(None, None)`` skip sentinel — no request);
    - a non-empty detail list ⇒ ``success``;
    - an empty list whose ``status_out`` reason is ``timeout`` ⇒ ``timeout``;
    - any other empty list (HTTP/connection error, invalid payload, empty
      slot list) ⇒ ``empty_response``.

    Never raises: observability must not become a refresh failure mode.
    """
    try:
        if skipped:
            record_slots_refresh_outcome(SLOTS_REFRESH_ATTEMPT_SKIPPED)
            return
        if slot_details:
            record_slots_refresh_outcome(SLOTS_REFRESH_ATTEMPT_SUCCESS)
            return
        reason = None
        if isinstance(status_out, dict):
            reason = status_out.get("reason")
        if reason == "timeout":
            record_slots_refresh_outcome(SLOTS_REFRESH_ATTEMPT_TIMEOUT)
        else:
            record_slots_refresh_outcome(SLOTS_REFRESH_ATTEMPT_EMPTY_RESPONSE)
    except Exception:
        pass


def residency_refresh_outcome(*, now: float | None = None) -> str:
    """The closed-vocabulary ``residency_refresh_outcome=`` for a decision.

    Derived from the recorded refresh attempt plus the snapshot stamp:

    - the last attempt's failure reasons map directly (``poll_timeout`` /
      ``poll_failed`` / ``poll_skipped``), because they explain *why* the
      snapshot is not being refreshed;
    - a successful attempt (or no recorded attempt, e.g. a snapshot installed
      directly) is aged against :data:`proxy.residency.RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS`:
      inside the ceiling ⇒ ``fresh``, older ⇒ ``aged``, missing stamp/cache
      ⇒ ``absent``.

    *now* freezes the monotonic clock for deterministic tests. Never raises and
    always returns a member of
    :data:`RESIDENCY_REFRESH_OUTCOME_VOCABULARY` (``absent`` on any fault).
    """
    try:
        attempt = last_slots_refresh_attempt()
        if attempt == SLOTS_REFRESH_ATTEMPT_TIMEOUT:
            return RESIDENCY_REFRESH_OUTCOME_POLL_TIMEOUT
        if attempt == SLOTS_REFRESH_ATTEMPT_EMPTY_RESPONSE:
            return RESIDENCY_REFRESH_OUTCOME_POLL_FAILED
        if attempt == SLOTS_REFRESH_ATTEMPT_SKIPPED:
            return RESIDENCY_REFRESH_OUTCOME_POLL_SKIPPED
        if not _last_slot_details_cache:
            return RESIDENCY_REFRESH_OUTCOME_ABSENT
        stamp = float(_last_slot_details_at or 0.0)
        if stamp <= 0.0:
            return RESIDENCY_REFRESH_OUTCOME_ABSENT
        from proxy.residency import RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS

        current = time.monotonic() if now is None else float(now)
        age = max(0.0, current - stamp)
        if age <= RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS:
            return RESIDENCY_REFRESH_OUTCOME_FRESH
        return RESIDENCY_REFRESH_OUTCOME_AGED
    except Exception:
        return RESIDENCY_REFRESH_OUTCOME_ABSENT


# ---------------------------------------------------------------------------
# Request ↔ llama task association (LP-0MW959RRO008AAH9, parent AC10)
#
# A dispatched local request must be attributable to the backend task it used:
# the 2026-11-03 eviction evidence carried ``slot_id=unknown
# llama_task_id=unknown``, so progress, cancellation and eviction could not be
# mapped onto a llama slot/task. The task id is read from the cached snapshot
# above — never from a new upstream call: llama-server holds ``/slots`` for
# >15 s while processing a prompt batch (LP-0MUXTW4MD003TVIC).
# ---------------------------------------------------------------------------

#: No slot id was available to associate against (the record has no slot).
SLOT_TASK_REASON_NO_SLOT = "no_slot"
#: No successful ``/slots`` sample has been taken yet (cache empty).
SLOT_TASK_REASON_NO_SNAPSHOT = "snapshot_unavailable"
#: The snapshot has no entry for this slot (the slot was never sampled).
SLOT_TASK_REASON_NOT_SAMPLED = "slot_not_sampled"
#: The build publishes no ``id_task`` at all (older llama.cpp builds).
SLOT_TASK_REASON_UNPUBLISHED = "task_id_unpublished"
#: The slot is not running a task (``id_task`` sentinel, or ``is_processing``
#: false). An idle slot keeps the id of the *previous* task it ran, so its id
#: is never attributed to a new dispatch (measured 2026-10-31, the same fact
#: ``proxy.metrics.summarise_slot_occupancy`` documents).
SLOT_TASK_REASON_NOT_STARTED = "task_id_not_started"

#: The closed vocabulary of ``llama_task_id_reason=`` values (AC10c).
SLOT_TASK_UNAVAILABLE_REASONS: tuple[str, ...] = (
    SLOT_TASK_REASON_NO_SLOT,
    SLOT_TASK_REASON_NO_SNAPSHOT,
    SLOT_TASK_REASON_NOT_SAMPLED,
    SLOT_TASK_REASON_UNPUBLISHED,
    SLOT_TASK_REASON_NOT_STARTED,
)


def slot_task_id_from_cache(slot_id: int | None) -> tuple[int | None, str | None]:
    """Return ``(llama_task_id, unavailable_reason)`` for *slot_id*.

    Reads the **already-cached** ``/slots`` snapshot only (AC10b): no HTTP, no
    new poller, no lock held across an ``await``. Exactly one of the two
    elements is set — a resolved task id carries ``None`` as its reason, and an
    unresolved one carries a value from
    :data:`SLOT_TASK_UNAVAILABLE_REASONS` so a log line can say *why* it is
    unknown on a record whose slot is known (AC10c).

    The task id is only trusted for a slot that is actually processing: an idle
    slot keeps the ``id_task`` of the last task it ran, so attributing that id
    to a new dispatch would map the request onto the wrong backend task.

    Never raises: association is observability, so a malformed snapshot reads
    as *unavailable* rather than failing the dispatch path.
    """
    if not _slot_id_is_real(slot_id):
        return None, SLOT_TASK_REASON_NO_SLOT
    try:
        snapshot = _last_slot_details_cache
        if not snapshot:
            return None, SLOT_TASK_REASON_NO_SNAPSHOT
        entry = next(
            (
                item
                for item in snapshot
                if isinstance(item, dict) and item.get("slot_id") == slot_id
            ),
            None,
        )
        if entry is None:
            return None, SLOT_TASK_REASON_NOT_SAMPLED
        id_task = entry.get("id_task")
        if id_task is None:
            return None, SLOT_TASK_REASON_UNPUBLISHED
        if (
            not isinstance(id_task, int)
            or isinstance(id_task, bool)
            or id_task < 0
            or not bool(entry.get("is_processing"))
        ):
            return None, SLOT_TASK_REASON_NOT_STARTED
        return int(id_task), None
    except Exception:  # pragma: no cover - defensive: never break dispatch
        return None, SLOT_TASK_REASON_NO_SNAPSHOT


def _slot_id_is_real(slot_id: object) -> bool:
    """Return True when *slot_id* can name a real llama-server slot."""
    return (
        isinstance(slot_id, int)
        and not isinstance(slot_id, bool)
        and slot_id >= 0
    )


#: Reason returned by :func:`resolve_eviction_slot` when the live
#: session→slot registry holds no readable assignment for the evicted
#: session. A malformed or unreadable registry reads as the same miss — the
#: resolver never raises, and "not registered as far as the registry shows"
#: is the honest label for both. The value matches the ``session_not_registered``
#: entry of the closed ``slot_id_unavailable_reason=`` vocabulary pinned by
#: ``proxy/tests/test_eviction_slot_attribution.py``. Reached by the
#: snapshot fallback when there is no session id to attribute at all
#: (LP-0MXAZM94X00507Z2).
EVICTION_SLOT_REASON_NOT_REGISTERED = "session_not_registered"
#: No successful ``/slots`` sample is cached to fall back on.
EVICTION_SLOT_REASON_SNAPSHOT_UNAVAILABLE = "snapshot_unavailable"
#: The cached ``/slots`` snapshot has no slot flagged ``is_processing``.
EVICTION_SLOT_REASON_NO_PROCESSING_SLOT = "no_processing_slot"
#: The cached ``/slots`` snapshot has more than one ``is_processing`` slot —
#: ambiguous, so no guess is made.
EVICTION_SLOT_REASON_AMBIGUOUS_PROCESSING_SLOTS = "ambiguous_processing_slots"

#: The closed vocabulary of ``slot_id_unavailable_reason=`` values
#: (LP-0MXAZM94X00507Z2 AC): every reason the eviction line may emit for an
#: unresolved ``slot_id=unknown`` is one of these four, so the residual
#: unattributable population is countable and diagnosable.
SLOT_ID_UNAVAILABLE_REASONS: tuple[str, ...] = (
    EVICTION_SLOT_REASON_NOT_REGISTERED,
    EVICTION_SLOT_REASON_SNAPSHOT_UNAVAILABLE,
    EVICTION_SLOT_REASON_NO_PROCESSING_SLOT,
    EVICTION_SLOT_REASON_AMBIGUOUS_PROCESSING_SLOTS,
)


def resolve_eviction_slot_from_snapshot(
    session_id: str | None,
) -> tuple[int | None, str | None]:
    """Resolve the evicted session's slot from the **cached** ``/slots`` snapshot.

    LP-0MXAZM94X00507Z2 (epic LP-0MX92P9SU004RBO7 slice C3): step 2 of the
    eviction-line attribution cascade, consulted when
    :func:`resolve_eviction_slot` finds no live registry assignment. Only the
    unambiguous single-processing-slot case resolves: exactly one slot in the
    cached snapshot flagged ``is_processing`` names that slot's integer id.
    Idle slots keep a stale ``id_task`` fossil and are never a resolution.

    Cached/in-process state only — never an upstream ``/slots`` call (the
    same no-upstream-call invariant as the registry step). Never raises: a
    malformed snapshot reads as a countable reason, not an exception.

    Returns:
        ``(slot_id, None)`` when exactly one processing slot is cached;
        otherwise ``(None, reason)`` with *reason* a member of
        :data:`SLOT_ID_UNAVAILABLE_REASONS`:

        - ``session_not_registered`` — no session id to attribute;
        - ``snapshot_unavailable`` — the cached snapshot is empty/unreadable;
        - ``no_processing_slot`` — the snapshot has no processing slot;
        - ``ambiguous_processing_slots`` — more than one processing slot.
    """
    try:
        if not session_id or not isinstance(session_id, str):
            return None, EVICTION_SLOT_REASON_NOT_REGISTERED
        snapshot = _last_slot_details_cache
        if not snapshot:
            return None, EVICTION_SLOT_REASON_SNAPSHOT_UNAVAILABLE
        processing: list[int] = []
        for item in snapshot:
            if not isinstance(item, dict):
                continue
            if not bool(item.get("is_processing")):
                continue
            slot_id = item.get("slot_id")
            if not _slot_id_is_real(slot_id):
                continue
            if int(slot_id) not in processing:
                processing.append(int(slot_id))
        if not processing:
            return None, EVICTION_SLOT_REASON_NO_PROCESSING_SLOT
        if len(processing) > 1:
            return None, EVICTION_SLOT_REASON_AMBIGUOUS_PROCESSING_SLOTS
        return processing[0], None
    except Exception:  # pragma: no cover - defensive: never break eviction
        return None, EVICTION_SLOT_REASON_SNAPSHOT_UNAVAILABLE


def resolve_eviction_slot(
    session_id: str | None,
    endpoint: str | None,
    *,
    snapshot: dict | None = None,
) -> tuple[int | None, str | None]:
    """Resolve the llama-server slot the evicted *session_id* holds in the live registry.

    LP-0MXAZM61U009P655 (epic LP-0MX92P9SU004RBO7 slice C2): the record-time
    pin (``router_helpers._pin_dispatch_slot``) runs immediately before the
    request is sent, so the dispatch record usually carries ``slot_id=None``;
    by release time (tens to hundreds of seconds later) the request has
    reached llama-server and the in-process registry (``proxy.session._slot_owners``,
    keyed ``(endpoint, slot_id)``) does know the assignment. This resolver is
    step 1 of the eviction-line attribution cascade; step 2 is
    :func:`resolve_eviction_slot_from_snapshot` (the cached ``/slots``
    snapshot fallback, LP-0MXAZM94X00507Z2), consulted by the eviction sink
    when this resolver misses.

    Cached/in-process state only — never an upstream call: llama-server holds
    ``/slots`` for >15 s during a prefill, so the eviction path must not wait
    on it (the no-upstream-call invariant pinned by
    ``proxy/tests/test_eviction_slot_attribution.py`` AC4).

    Args:
        session_id: The evicted session.
        endpoint: The eviction's endpoint scope. The legacy literal ``"local"``
            normalises to the registry's empty endpoint label (the same
            normalisation ``router_helpers._abandoned_slot_lookup`` applies),
            so both key shapes resolve; the exact label is preferred when a
            session holds assignments under several.
        snapshot: Optional ``{(endpoint, slot_id): session_id}`` mapping
            overriding the live registry (test seam; the C3 snapshot fallback
            passes cached state here).

    Returns:
        ``(slot_id, None)`` when the registry assigns *session_id* a real
        slot; ``(None, reason)`` otherwise, with *reason* the
        :data:`EVICTION_SLOT_REASON_NOT_REGISTERED`. Never raises: a malformed
        registry, a non-integer slot id or a missing assignment all read as a
        miss rather than propagating into the eviction path.
    """
    reason = EVICTION_SLOT_REASON_NOT_REGISTERED
    try:
        if not session_id or not isinstance(session_id, str):
            return None, reason
        registry = snapshot
        if registry is None:
            # Lazy import: ``proxy.session`` imports nothing from this module,
            # but keeping the coupling lazy mirrors the convention
            # ``admission_events`` uses for the reverse direction.
            from proxy import session as _session

            registry = _session._slot_owners
        if not registry:
            return None, reason
        # Candidate endpoint labels, most specific first: the caller's exact
        # label, then the registry's empty (legacy/single-pool) label when the
        # caller used the ``"local"`` literal.
        if endpoint:
            candidates: list[str] = [endpoint]
            if endpoint == "local":
                candidates.append("")
        else:
            candidates = [""]
        for want_ep in candidates:
            for key, owner in list(registry.items()):
                if owner != session_id:
                    continue
                if isinstance(key, tuple) and len(key) == 2:
                    key_ep, key_slot = key
                    if key_ep != want_ep:
                        continue
                else:
                    # Legacy integer keys are the empty endpoint.
                    key_slot = key
                    if want_ep != "":
                        continue
                if _slot_id_is_real(key_slot):
                    return int(key_slot), None
        return None, reason
    except Exception:  # pragma: no cover - defensive: never break the eviction path
        return None, reason



_slot_progress_cache: dict[int, dict] = {}
"""Per-slot progress data parsed from llama-server log lines.

Maps ``slot_id`` to ``{"n_tokens": int, "progress": float,"timestamp": float}``.
Used as a supplemental source of token counts when the ``/slots`` HTTP
endpoint is unresponsive during busy token generation.

``timestamp`` is the *source* time of the data — the log file's mtime at the
read that produced the entry — not the read time.  A frozen log therefore
ages out of the cache instead of being re-stamped fresh on every cycle
(LP-0MVECWYWK000U3E1).

Populated by ``_update_slot_progress_from_log()`` which is called by
``_periodic_broadcast_loop()`` on each iteration.
"""


SLOT_PROGRESS_MAX_AGE_SECONDS: float = 60.0
"""Maximum age (seconds) for log-derived progress data to be trusted.

Entries older than this are pruned from ``_slot_progress_cache`` and
rejected by ``_enrich_slot_details_with_progress()`` / ``_slot_progress_is_fresh()``.
The window is measured against the log's real mtime, so a frozen
``llama-server.log`` self-expires (LP-0MVECWYWK000U3E1).
"""


_slot_stable_tracker: dict[int, dict] = {}
"""Tracks n_tokens stability to detect when generation is complete.

Maps ``slot_id`` to ``{"n_tokens": int, "stable_since": float}``.
When ``n_tokens`` stops increasing for > 3 seconds, generation is
considered complete (streaming response to client).  Used to set
``generation_done`` in enriched slot details.
"""


GENERATION_COMPLETE_TOKEN_MARGIN: int = 20
"""Tokens within ``total_tokens`` that count as prefill-complete.

A stable ``n_tokens`` value is not sufficient evidence that generation
has finished: during prompt prefill a batch can pause for more than the
stability window, which previously flipped the Web UI to its 'Working'
badge and back to 'Processed x of y...' on the next increment
(WL-0MSZVB902004AZZN).  Only treat stability as completion when prefill
is also essentially done, i.e. ``n_tokens`` is within this margin of
``total_tokens``.
"""


_processing_slot_assignments: dict[int, str] = {}
"""Mapping from llama-server processing slot_id to session_id.

Populated by ``_update_processing_slot_assignments()`` which matches
progress data (llama-server slot_id) against active dispatch leases
(session_id).  This is a separate namespace from ``_slot_owners`` in
``proxy.session``, which tracks *persistence* slot numbers for session
state save/restore.

The value is always the bare session-id **string**.  Per-endpoint dispatch
leases are keyed by ``(endpoint, session_id)`` tuples; the tuple key is
normalised through ``_dispatch_key_session_id()`` before it is stored here,
so the SSE/status payload never exposes a composite array as a session id
(WL-0MUKY4MAX0008I0L).

Cleaned up when dispatch leases expire.
"""


# ===================================================================
# Counters, tokens, status broadcast and persistence
# ===================================================================

async def broadcast_status(event_type: str, data: dict):
    """Broadcast a status event to all connected SSE clients.

    All events include a ``type`` field, an ISO8601 ``timestamp``,
    and any additional fields provided in *data*.
    """
    now = datetime.now(UTC).isoformat(timespec="seconds")
    event_data = json.dumps({"type": event_type, "timestamp": now, **data})
    message = f"data: {event_data}\n\n"

    # Send to all connected clients
    dead_clients = set()
    for queue in sse_clients:
        try:
            queue.put_nowait(message)
        except asyncio.QueueFull:
            dead_clients.add(queue)

    # Clean up dead clients
    for client in dead_clients:
        sse_clients.discard(client)



def broadcast_status_sync(event_type: str, data: dict):
    """Synchronous wrapper to broadcast status (for use in sync code)."""
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(broadcast_status(event_type, data))
    except RuntimeError:
        # No running loop, skip broadcast
        pass


async def broadcast_session_event(
    session_id: str,
    event: str,
    model: str = "",
    details: str = "",
) -> None:
    """Broadcast a session lifecycle event (created, ended, restored).

    Args:
        session_id: The session identifier.
        event: The event type (e.g. ``"session_created"``, ``"session_ended"``).
        model: Optional model name associated with the session.
        details: Optional human-readable detail message.
    """
    await broadcast_status(
        "session_activity",
        {
            "session_id": session_id,
            "event": event,
            "message": f"Session {event}: {session_id[:16] if session_id else 'unknown'}",
        },
    )
    # Increment session activity counter
    try:
        srv = _srv()
        srv.session_observability["session_activity_total"] = (
            int(srv.session_observability.get("session_activity_total", 0)) + 1
        )
    except Exception:
        pass


async def broadcast_provider_event(
    provider_name: str,
    event: str,
    model: str = "",
    details: str = "",
) -> None:
    """Broadcast a provider lifecycle event (fallback, cooldown, recovery).

    Args:
        provider_name: The provider identifier.
        event: The event type (e.g. ``"provider_fallback"``, ``"provider_cooldown"``).
        model: Optional model name associated with the event.
        details: Optional human-readable detail message.
    """
    data = {
        "provider": provider_name,
        "event": event,
        "message": f"Provider {event}: {provider_name}",
    }
    if model:
        data["model"] = model
    if details:
        data["details"] = details
    await broadcast_status("provider_fallback", data)
    # Increment provider fallback counter
    try:
        srv = _srv()
        if event in ("provider_fallback", "provider_cooldown"):
            bucket = srv.provider_fallback_count.get(provider_name, 0)
            srv.provider_fallback_count[provider_name] = bucket + 1
    except Exception:
        pass



def _counts_file_path() -> Path:
    """Return path to the persisted counts file inside log_dir (or local logs)."""
    srv = _srv()
    if srv.log_dir:
        return srv.log_dir / srv.counts_filename
    return Path(__file__).parent / "logs" / srv.counts_filename



def load_counts():
    srv = _srv()
    try:
        path = _counts_file_path()
        if path.exists():
            with open(path, encoding="utf-8") as f:
                srv.request_counts = json.load(f)
        else:
            srv.request_counts = {}
    except Exception:
        srv.request_counts = {}



def save_counts_sync():
    srv = _srv()
    try:
        path = _counts_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(srv.request_counts, f, indent=2)
        tmp.replace(path)
    except Exception as e:
        srv.logger.error(f"Failed to persist request counts: {e}")



def _token_file_path() -> Path:
    srv = _srv()
    if srv.log_dir:
        return srv.log_dir / srv.token_counts_filename
    return Path(__file__).parent / "logs" / srv.token_counts_filename



def load_token_counts():
    srv = _srv()
    try:
        path = _token_file_path()
        if path.exists():
            with open(path, encoding="utf-8") as f:
                srv.token_counts = json.load(f)
        else:
            srv.token_counts = {}
    except Exception:
        srv.token_counts = {}



def save_token_counts_sync():
    srv = _srv()
    try:
        path = _token_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(srv.token_counts, f, indent=2)
        tmp.replace(path)
    except Exception as e:
        srv.logger.error(f"Failed to persist token counts: {e}")



async def save_token_counts():
    await asyncio.to_thread(save_token_counts_sync)



async def save_counts():
    await asyncio.to_thread(save_counts_sync)



async def _counts_persist_loop():
    srv = _srv()
    try:
        while True:
            await asyncio.sleep(2.0)
            if srv.counts_dirty:
                try:
                    await save_counts()
                    srv.counts_dirty = False
                except Exception:
                    pass
    finally:
        srv.counts_persist_task = None



async def _tokens_persist_loop():
    srv = _srv()
    try:
        while True:
            await asyncio.sleep(2.0)
            if srv.tokens_dirty:
                try:
                    await save_token_counts()
                    srv.tokens_dirty = False
                except Exception:
                    pass
    finally:
        srv.tokens_persist_task = None



async def query_llama_status() -> dict:
    """
    Query llama-server HTTP endpoints for model metadata.

    Attempts HTTP GET to /model then /status and returns parsed JSON if successful.
    If those endpoints are not present or do not include n_ctx / KV cache values,
    returns null for those fields.

    Returns dict with:
      - n_ctx: max context size (int) or None
      - kv_cache_tokens: KV cache token count (int) or None
      - llama_server_running: bool
      - router_mode: bool
    """
    # allow updating/reading endpoint cache/failures
    srv = _srv()

    server_config = srv.config.get("server", {}) if isinstance(srv.config, dict) else {}
    llama_port = server_config.get("llama_server_port", 8080)

    running = srv.llama_process is not None and srv.llama_process.poll() is None
    # LP-0MW3MOMD9007DC26 AC2: an adopted sentinel (pid=0, poll() always
    # None) is not a live process handle — its poll() can never observe
    # death, so it must be probed for reachability instead of being trusted
    # as "running", in router mode and in single-model mode alike.
    adopted_handle = getattr(srv.llama_process, "adopted", False) is True
    if (not running or adopted_handle) and (
        adopted_handle or bool(server_config.get("llama_router_mode", False))
    ):
        # LP-0MVZT9L3N001XABB AC2/AC3: a reachable router-mode backend is
        # running even when this proxy holds no process handle for it (an
        # unadopted self-heal spawn, or a host-first server started outside
        # the proxy). Without this, /health and /llama/local/status reported
        # ``llama_server_running: false`` and ``total_slots: 0`` while the
        # local route was fully functional.
        try:
            running = bool(await srv._probe_backend_reachable(llama_port))
        except Exception:
            running = False

    result = {
        "n_ctx": None,
        "kv_cache_tokens": None,
        "llama_server_running": running,
        "router_mode": False
    }

    if not running:
        return result

    # One-time discovery: probe metadata endpoints once per llama-server process
    client = srv._http_client if srv._http_client else httpx.AsyncClient(timeout=5.0)
    try:
        async def _do_discovery_if_needed():
            """Discover a working metadata endpoint once per process.

            Returns a (n_ctx, kv_cache_tokens) tuple discovered during probing
            so callers can use the data without re-requesting mocked responses
            (important for tests that provide a sequence of responses).
            """
            # If discovery was already done for this pid, skip.
            try:
                current_pid = getattr(srv.llama_process, 'pid', None)
            except Exception:
                current_pid = None
            if srv._llama_status_discovered and srv._llama_status_discovered_pid == current_pid:
                return None, None

            endpoints = ["/model", "/status", "/models", "/v1/models"]
            found_n = None
            found_kv = None
            for endpoint in endpoints:
                try:
                    url = _build_llama_url(llama_port, endpoint)
                    resp = await client.get(url, timeout=5.0)
                    if getattr(resp, 'status_code', None) == 200:
                        # remember endpoint
                        if not srv._llama_status_endpoint_cache:
                            srv._llama_status_endpoint_cache = endpoint
                        srv._llama_status_endpoint_failures.pop(endpoint, None)

                        # attempt to parse JSON/text for n_ctx / kv fields
                        data = await _safe_parse_json_response(resp)

                        if isinstance(data, dict):
                            if found_n is None:
                                found_n = data.get("n_ctx") or data.get("n_ctx_total")
                            if found_kv is None:
                                found_kv = data.get("kv_cache_tokens") or data.get("kv_cache_token_count")

                        # If we've discovered both values, stop probing
                        if found_n is not None and found_kv is not None:
                            break
                except Exception:
                    # ignore and try next
                    continue

            # Mark discovery done for this pid even if none found
            srv._llama_status_discovered = True
            try:
                srv._llama_status_discovered_pid = getattr(srv.llama_process, 'pid', None)
            except Exception:
                srv._llama_status_discovered_pid = None

            return found_n, found_kv

        # Run discovery and capture any discovered metadata so we can
        # return parsed values immediately (important for tests that
        # provide a sequence of mocked responses consumed during discovery).
        found_n, found_kv = await _do_discovery_if_needed()
        if found_n is not None:
            result["n_ctx"] = found_n
        if found_kv is not None:
            result["kv_cache_tokens"] = found_kv

        # If we have a cached endpoint, try it first
        if srv._llama_status_endpoint_cache:
            try:
                url = _build_llama_url(llama_port, srv._llama_status_endpoint_cache)
                response = await client.get(url, timeout=5.0)
                if getattr(response, 'status_code', None) == 200:
                    data = await _safe_parse_json_response(response)

                    if isinstance(data, dict):
                        if result["n_ctx"] is None:
                            result["n_ctx"] = data.get("n_ctx") or data.get("n_ctx_total")
                        if result["kv_cache_tokens"] is None:
                            result["kv_cache_tokens"] = (
                                data.get("kv_cache_tokens") or data.get("kv_cache_token_count")
                            )
                else:
                    # cache no longer valid; clear and allow future rediscovery
                    srv._llama_status_endpoint_failures[srv._llama_status_endpoint_cache] = time.time()
                    srv._llama_status_endpoint_cache = None
                    srv._llama_status_discovered = False
                    srv._llama_status_discovered_pid = None
            except Exception:
                # ignore and fallthrough to props check
                pass

        # As a fallback, check /props to detect router mode
        try:
            props_url = _build_llama_url(llama_port, "/props")
            response = await client.get(props_url, timeout=5.0)
            if getattr(response, "status_code", None) == 200:
                props = await _safe_parse_json_response(response)
                if isinstance(props, dict):
                    result["router_mode"] = True
        except Exception:
            pass
    finally:
        if not srv._http_client:
            try:
                await client.aclose()
            except Exception:
                pass

    return result


# ===================================================================
# Slot progress cache – supplemental token counts from llama-server log
# ===================================================================


def _update_slot_progress_from_log() -> None:
    """Read the tail of llama-server.log and extract per-slot progress data.

    llama-server writes progress lines like::

        slot update_slots: id=5 n_tokens=4096 progress=0.17

    These are parsed by ``extract_progress_data()`` (from ``handlers``)
    and stored in the module-level ``_slot_progress_cache`` keyed by
    ``slot_id``.

    When the log file cannot be read (e.g. not yet created, missing
    permissions) the cache is simply not updated — no exception is raised.
    """
    srv = _srv()
    try:
        log_dir = getattr(srv, "log_dir", None)
        if log_dir is None:
            log_path = Path(__file__).parent / "logs" / "llama-server.log"
        else:
            log_path = Path(log_dir) / "llama-server.log"

        if not log_path.exists():
            return

        # Read the last 64KB to find progress lines
        stat = log_path.stat()
        read_size = min(65536, stat.st_size)
        with open(log_path, "rb") as f:
            if read_size < stat.st_size:
                f.seek(stat.st_size - read_size)
            # Skip to first newline to avoid partial-line reads
            if read_size < stat.st_size:
                f.readline()
            tail = f.read().decode("utf-8", errors="replace")

        now = time.time()
        # Stamp each parsed entry with the log's real modification time, not
        # the read time (LP-0MVECWYWK000U3E1).  A frozen log (e.g. an adopted
        # llama-server whose stdout pipe was never re-attached) is otherwise
        # re-parsed every cycle and re-stamped as "now", pinning the UI at
        # stale token counts forever.  Clamp a future mtime (clock skew) to
        # now so it cannot keep entries alive indefinitely either.
        source_time = stat.st_mtime
        if source_time > now:
            source_time = now
        for line in tail.splitlines():
            result = _extract_progress_data_from_log(line)
            if result is not None:
                slot_id, n_tokens, progress = result
                _slot_progress_cache[slot_id] = {
                    "n_tokens": n_tokens,
                    "progress": progress,
                    "timestamp": source_time,
                }

        # Prune entries older than the trust window (generations don't last
        # that long, and stale entries would show bogus token counts).
        stale = [sid for sid, data in _slot_progress_cache.items()
                 if not _slot_progress_is_fresh(data, now)]
        for sid in stale:
            _slot_progress_cache.pop(sid, None)
    except Exception:
        pass


def _extract_progress_data_from_log(line: str) -> tuple | None:
    """Lightweight inline parser for llama-server progress log lines.

    Extracts ``(slot_id, n_tokens, progress)`` from lines like::

        slot update_slots: id=5 n_tokens=4096 progress=0.17

    The deployed llama.cpp build logs the same prompt-progress fields on the
    ``print_timing`` line instead (``slot print_timing: id  0 | task 76519 |
    prompt processing, n_tokens = 8192, progress = 0.90, ...``); both shapes
    are parsed so the log-derived progress cache carries the real slot id for
    either build.

    Returns ``None`` if the line does not contain valid progress data.
    """
    if not isinstance(line, str):
        return None
    text = line.strip()
    if not text or "n_tokens" not in text or "progress" not in text:
        return None
    try:
        m_slot = re.search(
            r'slot\s+(?:update_slots|print_timing):.*?id\s+(\d+)|slot\s+(\d+)',
            text, flags=re.IGNORECASE,
        )
        m_tokens = re.search(r'\bn_tokens\s*=\s*(\d+)\b', text, flags=re.IGNORECASE)
        m_progress = re.search(
            r'\bprogress\s*=\s*([0-9]+(?:\.[0-9]+)?)\b',
            text, flags=re.IGNORECASE,
        )
        if not m_tokens or not m_progress:
            return None
        slot_id = int(m_slot.group(1)) if m_slot and m_slot.group(1) is not None else (
            int(m_slot.group(2)) if m_slot else 0
        )
        return (slot_id, int(m_tokens.group(1)), float(m_progress.group(1)))
    except Exception:
        return None


def _slot_progress_is_fresh(prog: dict | None, now: float | None = None) -> bool:
    """Return True when *prog* is within the log-progress trust window.

    ``prog`` is an entry from ``_slot_progress_cache`` whose ``timestamp``
    is the source log's mtime at read time (LP-0MVECWYWK000U3E1).  Missing
    or non-numeric timestamps are treated as stale so malformed data can
    never be served as live.
    """
    if not isinstance(prog, dict):
        return False
    ts = prog.get("timestamp")
    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
        return False
    if now is None:
        now = time.time()
    return (now - ts) <= SLOT_PROGRESS_MAX_AGE_SECONDS


def get_slot_prefill_progress(slot_id: int | None) -> dict | None:
    """Return the freshest log-derived prefill progress for *slot_id*.

    This is the measured progress source used by the dispatch lease
    extension when ``/slots`` exposes no numeric prefill field
    (llama.cpp b8782 removes ``n_past`` / ``n_prompt_tokens_processed`` /
    ``context_tokens``; LP-0MW8VO2HT007Y1VQ, LP-0MW8VPXNZ007T0J2).

    llama-server always writes ``slot update_slots: id S | task T | prompt
    processing progress, n_tokens = N, … progress = P`` to stderr, which is
    redirected into ``llama-server.log`` and parsed by
    :func:`_update_slot_progress_from_log` into ``_slot_progress_cache``.
    The cache is refreshed here (throttled by the caller's poll cadence) so a
    caller does not depend on the UI broadcast loop having run.

    Returns the cache entry (``{"n_tokens": int, "progress": float,
    "timestamp": float}``) when fresh, else ``None``.

    ``slot_id`` of ``None`` (slot unknown) returns ``None``: progress cannot
    be attributed to a slot without the slot id, and fabricating an aggregate
    would misattribute one slot's tokens to another.
    """
    if not isinstance(slot_id, int) or isinstance(slot_id, bool):
        return None
    try:
        _update_slot_progress_from_log()
    except Exception:
        pass
    entry = _slot_progress_cache.get(slot_id)
    if not _slot_progress_is_fresh(entry):
        return None
    return dict(entry)



def _update_processing_slot_assignments(srv, slot_details=None) -> None:
    """Update ``_processing_slot_assignments`` by matching active dispatch
    leases against slots that are processing (from progress cache OR
    ``/slots`` API).

    Each active dispatch session is paired with a processing slot that
    has recent progress data or is reported as processing by the
    ``/slots`` endpoint, in order of dispatch start time.  This gives
    us a working ``{llama_server_slot_id: session_id}`` mapping for the
    UI without relying on the persistence slot registry.

    Args:
        srv: The server module (from ``_srv()``).
        slot_details: Current slot details from ``_query_slots_detail()``
            or ``_last_slot_details_cache``.  When provided, slots that
            are ``is_processing == True`` but lack progress cache entries
            are included as candidates for pairing.
    """
    global _processing_slot_assignments
    try:
        now = time.time()
        # Get active dispatch sessions sorted by start time
        records = getattr(srv, "local_dispatch_records", {})

        # Normalise every dispatch-lease key to its bare session-id string
        # before it is exposed as a session id (WL-0MUKY4MAX0008I0L).
        # Per-endpoint leases are keyed by ``(endpoint, session_id)`` tuples;
        # storing the raw key leaked the tuple into the SSE payload as a JSON
        # array, which the Web UI could not treat as a string. The records
        # themselves stay tuple-keyed — only the emitted value changes.
        from proxy.router_helpers import _dispatch_key_session_id

        active_sessions: list[tuple] = []
        for sid_key, info in list(records.items()):
            if info.get("active"):
                session_id = _dispatch_key_session_id(sid_key)
                if not isinstance(session_id, str):
                    continue
                active_sessions.append((info.get("started_at", 0), session_id))
        active_sessions.sort(key=lambda x: x[0])  # oldest first

        # Collect candidate slots from TWO sources:
        # 1. Slots with recent progress data in the cache
        # 2. Slots that /slots reports as processing (may not have progress yet)
        candidate_slots: set[int] = set()

        # Source 1: progress cache (recent, within the trust window)
        for sid, data in _slot_progress_cache.items():
            if _slot_progress_is_fresh(data, now):
                candidate_slots.add(sid)

        # Source 2: /slots API reports as processing
        if slot_details:
            for sd in slot_details:
                if sd.get("is_processing"):
                    sid = sd.get("slot_id")
                    if sid is not None:
                        candidate_slots.add(sid)

        candidate_sorted = sorted(candidate_slots)

        # Build reverse: session_id -> slot_id for already-mapped entries
        session_to_slot: dict[str, int] = {
            s: p for p, s in _processing_slot_assignments.items()
        }

        # Assign unmatched sessions to unmatched candidate slots
        i = 0
        for _, session_id in active_sessions:
            if session_id in session_to_slot:
                continue  # already mapped
            # Find next candidate slot not yet assigned
            while i < len(candidate_sorted):
                ps = candidate_sorted[i]
                i += 1
                if ps not in _processing_slot_assignments:
                    _processing_slot_assignments[ps] = session_id
                    session_to_slot[session_id] = ps
                    break

        # Clean up: remove assignments for sessions no longer active
        session_ids = {s for _, s in active_sessions}
        stale = [
            ps for ps, s in _processing_slot_assignments.items()
            if s not in session_ids
        ]
        for ps in stale:
            _processing_slot_assignments.pop(ps, None)

        # Clean up: remove assignments for slots no longer in candidate set
        stale_candidates = [
            ps for ps in _processing_slot_assignments
            if ps not in candidate_sorted
        ]
        for ps in stale_candidates:
            _processing_slot_assignments.pop(ps, None)
    except Exception:
        pass


def _build_slot_to_session_map(srv, slot_details=None) -> dict:
    """Return the current ``_processing_slot_assignments`` mapping from
    llama-server processing slot_id to session_id.

    This is populated by ``_update_processing_slot_assignments()`` which
    matches progress data (llama-server slot) against active dispatch
    leases (session_id).  It is separate from ``_slot_owners`` in
    ``proxy.session``, which tracks *persistence* slot numbers for
    session state save/restore.

    Args:
        srv: The server module (from ``_srv()``).
        slot_details: Optional list of slot dicts from ``/slots`` API.
            Passed through to ``_update_processing_slot_assignments``.
    """
    _update_processing_slot_assignments(srv, slot_details=slot_details)
    return dict(_processing_slot_assignments)


def _build_slot_to_lease_map(srv) -> dict[int, dict]:
    """Map each llama-server slot to the dispatch lease holding it.

    Slot persistence registry (``proxy.session._slot_owners``) binds a
    llama-server slot id to the session that owns it; each owning session's
    dispatch record (``srv.local_dispatch_records``) carries the lease
    ``active`` flag and ``expires_at`` (monotonic). This merges the two so
    the WebUI can show, per slot, which work item/session holds the lease
    and how long it remains (LP-0MTCZ35X7009IZKE AC2).

    A slot is included only when its owning session has a dispatch record
    (active or inactive/unexpired) — i.e. when a lease actually reserves it.

    Args:
        srv: The server module (from ``_srv()``).

    Returns:
        ``{slot_id: {"session_id": str, "active": bool,
        "remaining_seconds": float}}``.
    """
    try:
        from proxy.session import _slot_owners
    except Exception:
        _slot_owners = {}
    records = getattr(srv, "local_dispatch_records", {}) or {}
    result: dict[int, dict] = {}
    now = time.monotonic()
    for slot_id, session_id in list(_slot_owners.items()):
        rec = records.get(session_id)
        if not rec:
            continue
        expires_at = rec.get("expires_at", 0) or 0
        remaining = max(0.0, expires_at - now)
        result[slot_id] = {
            "session_id": session_id,
            "active": bool(rec.get("active")),
            "remaining_seconds": round(remaining, 1),
        }
    return result


# ===================================================================
# Truthful local capacity (LP-0MVGDUVGE0024YAI)
#
# ``/llama/local/status`` publishes a per-slot ``lease_state`` and ``phase``
# plus a top-level ``capacity_hint`` so a dispatcher can distinguish a slot
# that is *generating* from one that is merely *leased but idle* (the
# "reserved-but-idle GPU" false-busy case: 2,633 of 2,641 local dispatch
# denials had ``active=2`` lease records while local decoded only 29.3 % of
# wall clock). The helpers here are pure so they can be unit-tested against
# the decision tables without an HTTP request; the annotation below wires
# them to live dispatch-lease state.
# ===================================================================


LEASE_STATE_GENERATING = "generating"
LEASE_STATE_IDLE_LEASED = "idle_leased"
LEASE_STATE_FREE = "free"

PHASE_PREFILL = "prefill"
PHASE_DECODE = "decode"

CAPACITY_IDLE = "idle"
CAPACITY_PREFILL_BOUND = "prefill_bound"
CAPACITY_SATURATED = "saturated"
CAPACITY_ABANDONED_BUSY = "abandoned_busy"
"""Pool occupied only by work the proxy has abandoned (LP-0MVRMI5HK00558TB).

Additive extension of the ``capacity_hint`` decision table. Measured defect it
fixes (LP-0MVOG7IP80003MLV, 2026-10-24 20:00 -> 2026-10-25 07:00): 332
abandoned local dispatches left llama-server computing prompts nobody was
waiting for, and 247 fresh ``/slots`` polls reported ``saturated`` while
``local_in_flight_requests`` was 0. ``saturated`` must keep meaning *live,
proxy-owned decode work*, and abandoned work must never be folded into
``idle`` either (that would admit a newcomer behind a ghost and make the tail
worse), so it gets its own value.

Consumer rule: any hint value a consumer does not recognise — including this
one, and any future one — must be treated as **busy**, never as idle.
"""

CAPACITY_UNKNOWN = "unknown"
"""Capacity cannot be asserted from the served evidence (LP-0MW1VDZIX0011D8M).

Published when the only evidence is a stale ``/slots`` snapshot and the proxy
has no live in-flight local work of its own: the fossil cannot prove the pool
is available, and it cannot prove it is busy either. Reporting ``idle`` there
was the defect the item fixes — it asserted availability from a stale list
(``available_slots: 2`` while ``slots[]`` showed both slots
``is_processing: true``). ``unknown`` asserts neither direction; per the
consumer rule above it is treated as **busy** by any consumer that does not
recognise it, so the failure mode is fail-closed (a refused newcomer) rather
than over-dispatch behind a ghost.
"""

STALE_DECODE_EVIDENCE_MAX_IDLE_SECONDS = 15.0
"""Maximum proxy-observed idle age that still counts as fresh decode evidence.

When the served ``/slots`` detail is stale, a cached ``is_processing`` /
``n_decoded`` snapshot cannot prove the pool is still saturated
(LP-0MVKSXR4P001V0CM AC3). A decoding stream forwards SSE chunks continuously,
so a local-activity idle age within this window (source ``chunk``) is live
evidence that decode is happening now; anything older is a fossil snapshot and
must not keep a dispatcher waiting.
"""


def slot_lease_state(is_processing: bool, owner_session_id: str | None) -> str:
    """Classify a slot's lease state (LP-0MVGDUVGE0024YAI AC2).

    - ``generating`` — the slot is processing (prefill or decode in flight).
      This takes precedence so a working slot is NEVER reported ``free``.
    - ``idle_leased`` — not processing, but a session still holds a live
      (active or post-stream cooldown) lease on the slot: the reserved-but-idle
      case a dispatcher must not confuse with genuine GPU work.
    - ``free`` — not processing and no lease holder.
    """
    if is_processing:
        return LEASE_STATE_GENERATING
    if owner_session_id:
        return LEASE_STATE_IDLE_LEASED
    return LEASE_STATE_FREE


def infer_slot_phase(
    is_processing: bool,
    n_decoded: int | None,
    context_tokens: int | None = None,
) -> str | None:
    """Infer a slot's generation phase from ``/slots`` signals (AC5).

    llama-server exposes no phase field, so it is derived proxy-side from
    ``is_processing`` and ``next_token.n_decoded`` (with prompt progress —
    ``context_tokens`` — as corroboration on builds that still report it):

    - ``None`` when the slot is not processing.
    - ``prefill`` while processing has not produced any decoded token
      (``n_decoded`` is ``None`` or ``0``) — the prompt is still being
      consumed, including the transition where prompt progress advances while
      ``n_decoded`` stays at zero.
    - ``decode`` once tokens are being generated (``n_decoded > 0``).

    The heuristic is deliberately conservative for very short prefills: a
    processing slot with no decode signal at all is reported ``prefill``
    rather than guessed as ``decode``.
    """
    if not is_processing:
        return None
    try:
        decoded = int(n_decoded) if n_decoded is not None else 0
    except (TypeError, ValueError):
        decoded = 0
    if decoded > 0:
        return PHASE_DECODE
    return PHASE_PREFILL


def compute_capacity_hint(slots: list[dict]) -> str:
    """Summarise whether the local slot pool is genuinely working (AC4).

    Decision table, evaluated **in order**:

    0. ``abandoned_busy`` — no slot is free, nothing occupied is live
       (proxy-owned) work, and at least one occupied slot is processing work
       the proxy has abandoned (LP-0MVRMI5HK00558TB AC1). Busy, but not ours:
       never ``saturated`` (that must mean live work) and never ``idle``
       (folding a ghost into ``idle`` admits a newcomer behind it).
    1. ``idle`` — at least one slot is ``free`` **or** every occupied slot is
       ``idle_leased`` (nothing is actually being generated).
    2. ``prefill_bound`` — no slot is free and at least one occupied slot is
       in ``prefill``.
    3. ``saturated`` — no slot is free and every occupied slot is in
       ``decode``.

    Two documented extensions cover states the table leaves open: an empty
    ``slots`` array (server down / no model / no cached detail) is ``idle``
    (fail-open — never claim saturation with no evidence), and a pool with no
    free slot, no prefill and mixed ``decode``/``idle_leased`` occupancy is
    ``saturated`` (genuine decode work with nothing available to a newcomer).

    Rule 0 is additive and conservative: it requires that **no** generating
    slot is live, so a pool with any live proxy-owned work alongside an
    abandoned slot keeps its previous verdict — an abandonment never
    discounts real work (the truthful-status rules of LP-0MVKSXR4P001V0CM).
    Slots without an ``abandoned`` annotation behave exactly as before.
    """
    if not slots:
        return CAPACITY_IDLE
    states = [str(s.get("lease_state") or LEASE_STATE_FREE) for s in slots]
    if LEASE_STATE_FREE in states:
        return CAPACITY_IDLE
    occupied = [
        s
        for s in slots
        if str(s.get("lease_state") or LEASE_STATE_FREE) != LEASE_STATE_FREE
    ]
    if not occupied:
        return CAPACITY_IDLE
    if all(str(s.get("lease_state")) == LEASE_STATE_IDLE_LEASED for s in occupied):
        return CAPACITY_IDLE
    generating = [
        s for s in occupied if str(s.get("lease_state")) == LEASE_STATE_GENERATING
    ]
    live_generating = [s for s in generating if not s.get("abandoned")]
    if generating and not live_generating:
        # Every working slot is one the proxy has given up on.
        return CAPACITY_ABANDONED_BUSY
    if any(s.get("phase") == PHASE_PREFILL for s in occupied):
        return CAPACITY_PREFILL_BOUND
    if all(s.get("phase") == PHASE_DECODE for s in occupied):
        return CAPACITY_SATURATED
    # No free slot, no prefill: either every occupied slot is decoding or the
    # remaining holders are idle leases alongside a decoding slot. Both mean
    # the pool is genuinely working with no capacity for a newcomer.
    if any(str(s.get("lease_state")) == LEASE_STATE_GENERATING for s in occupied):
        return CAPACITY_SATURATED
    return CAPACITY_IDLE


def measured_occupied_slot_ids(slots: list[dict] | None = None) -> set[int]:
    """Return the slot ids the measured signals report as occupied.

    LP-0MW8VP0XR007UGQF AC1/AC3 (parent AC3): the second slot's occupancy
    must be derivable from the *same* measured progress path that drives the
    dispatch lease, not from a ``/slots`` read that times out under a long
    prefill. The union of two measured sources is used:

    - ``slots`` — the served (possibly cached) per-slot detail; a slot with
      ``is_processing`` True is occupied.
    - ``_slot_progress_cache`` — the log-derived per-slot progress parsed from
      llama-server's ``slot update_slots`` lines; a slot with a fresh entry is
      occupied even when ``/slots`` could not answer.

    Union, not max: the two sources can each miss a slot the other sees (a
    slot whose last ``/slots`` detail is stale but whose log line is fresh, or
    vice-versa), so the union is the honest count. A slot id of ``None`` from
    a malformed detail entry is ignored.
    """
    occupied: set[int] = set()
    for slot in slots or []:
        if not isinstance(slot, dict):
            continue
        sid = slot.get("slot_id", slot.get("id"))
        if (
            isinstance(sid, int)
            and not isinstance(sid, bool)
            and slot.get("is_processing")
        ):
            occupied.add(sid)
    now = time.time()
    for sid, entry in _slot_progress_cache.items():
        if isinstance(sid, int) and _slot_progress_is_fresh(entry, now):
            occupied.add(sid)
    return occupied


def count_measured_occupancy(slots: list[dict] | None = None) -> int:
    """Number of slots the measured signals report as occupied.

    Single derivation behind ``measured_in_flight_requests`` so the status
    surface and the residual analyser cannot drift on how many backend slots
    are busy (LP-0MW8VP0XR007UGQF AC2/AC3).
    """
    return len(measured_occupied_slot_ids(slots))


def count_available_slots(slots: list[dict]) -> int:
    """Number of slots the served detail reports as *not* processing.

    This is the single derivation behind ``available_slots``
    (LP-0MW1VDZIX0011D8M AC1): the summary is computed from ``slots[]`` by
    construction, never from a separate counter, so the two can never
    contradict each other. A slot the proxy abandoned but llama-server still
    reports processing counts as **not available** — abandonment reduces
    availability rather than sitting beside it (AC4).
    """
    count = 0
    for slot in slots:
        if not isinstance(slot, dict):
            continue
        if not bool(slot.get("is_processing", False)):
            count += 1
    return count


def downgrade_stale_capacity_hint(
    hint: str,
    *,
    stale: bool,
    live_local_requests: int,
    activity_source: str | None = None,
    idle_seconds: float | None = None,
) -> str:
    """Reconcile a capacity hint computed from possibly-stale slot detail.

    ``compute_capacity_hint`` reads ``is_processing`` / ``phase``, which are
    only as fresh as the served ``/slots`` snapshot. When that snapshot came
    from the last-known cache (``stale``), the cached fields describe a past
    request, so a ``saturated`` verdict can starve a dispatcher through an
    entire idle window (LP-0MVKSXR4P001V0CM: 66 consecutive ``freeSlots: 0``
    refusals overnight while the GPU was idle).

    Reconciliation rules (AC1/AC3):

    1. Fresh detail → return ``hint`` unchanged (the decision table is
       authoritative).
    2. Stale detail and **no** live in-flight local requests → ``unknown``.
       The cached occupancy is contradicted by the proxy's own dispatch state
       (retained leases and a leaked ``local_active_queries`` counter are not
       work), so neither availability nor saturation can be asserted from it
       (LP-0MW1VDZIX0011D8M AC3). This was ``idle`` before that item: folding
       a fossil into ``idle`` asserted availability from a stale list, which
       is exactly the contradiction (``available_slots: 2`` beside two
       ``is_processing: true`` slots) the item removes. ``unknown`` is
       fail-closed for consumers that treat unrecognised hints as busy.
    3. Stale detail with live in-flight work and fresh decode evidence
       (``activity_source == "chunk"`` within
       ``STALE_DECODE_EVIDENCE_MAX_IDLE_SECONDS``) → ``saturated``.
    4. Stale detail with live in-flight work but no decode evidence →
       ``prefill_bound`` (busy, but never claimed as saturated on stale data).

    Measured on the first post-fix night (2026-10-24 20:00 → 2026-10-25
    07:00, LP-0MVOG7IP80003MLV): of 9,012 detail-stale polls the 2,927 with no
    live local work all read ``idle`` and **none** read ``saturated``, so rules
    1-4 held (figures and attribution in
    ``docs/per-slot-status-verification.md``). The 247 fresh-detail
    ``saturated``-without-live-work polls in that window were dispatches the
    proxy had abandoned while llama-server kept finishing them — fresh
    evidence, so outside these rules by construction.
    """
    if not stale:
        return hint
    if live_local_requests <= 0:
        return CAPACITY_UNKNOWN
    recent_decode = (
        activity_source == "chunk"
        and idle_seconds is not None
        and idle_seconds <= STALE_DECODE_EVIDENCE_MAX_IDLE_SECONDS
    )
    if recent_decode:
        return CAPACITY_SATURATED
    return CAPACITY_PREFILL_BOUND


# ---------------------------------------------------------------------------
# Local-route availability (LP-0MVWFKIKJ005XHAY — parent LP-0MVWEZCB0006WPBQ AC10)
#
# ``capacity_hint`` above answers "is the ENGINE busy?". A consumer also needs
# "is the ROUTE armed?" — the two are independent: on 2026-10-31 the local
# entry was quarantined for 60 s at a time (217 arms / 5.5 h, 100 % of local
# attempts refused) while ``/llama/local/status`` kept serving
# ``available_slots: 2, capacity_hint: idle``. The herdr downtime dispatcher
# reads only slot counts, so it dispatched an audit into a poisoned route.
#
# The tokens below are canonical members of
# ``admission_reserve.LOCAL_FALLBACK_REASON_TOKENS`` — the single vocabulary
# shared with the ``X-Local-Fallback-Reason`` header and the routing log lines
# — so a consumer sees the same spelling on the status payload as on the
# response header (LP-0MVRMC1W6003MV3Y AC1).
# ---------------------------------------------------------------------------

#: The local provider entry is inside a cooldown window (chain-resolution skip).
LOCAL_ROUTE_REASON_PROVIDER_COOLDOWN = "local_provider_cooldown"

#: The local provider entry is outside its configured ``available_times``.
LOCAL_ROUTE_REASON_OUTSIDE_WINDOW = "outside_available_window"


def local_provider_entries(config: dict | None) -> list[dict]:
    """Every ``type: local`` provider entry declared by *config*, deduplicated.

    ``/llama/local/status`` is model-agnostic while local entries live inside
    each model's ``providers`` list (``local-qwen`` is referenced by several
    models), so the distinct entry names are collected across every model in
    declaration order. A missing/unreadable config yields ``[]`` — the caller's
    payload then stays well-formed and absent-safe (AC10b).
    """
    entries: list[dict] = []
    seen: set[str] = set()
    models = config.get("models") if isinstance(config, dict) else None
    if not isinstance(models, dict):
        return entries
    for model_cfg in models.values():
        providers = model_cfg.get("providers") if isinstance(model_cfg, dict) else None
        if not isinstance(providers, (list, tuple)):
            continue
        for entry in providers:
            if not isinstance(entry, dict) or entry.get("type") != "local":
                continue
            name = entry.get("name")
            if not isinstance(name, str) or not name or name in seen:
                continue
            seen.add(name)
            entries.append(entry)
    return entries


def _local_entry_serves_model(entry: dict, model: str) -> bool:
    """True when *entry* serves the local model id *model*.

    ``llama_model`` is matched case-insensitively, tolerating the preset/alias
    mismatch the child-port resolver already tolerates (``Qwen3-32B`` vs the
    log's ``Qwen``): equal, or one a prefix of the other on a ``-`` boundary.
    Without this filter the embed entry (``mxbai-embed``) would decide the chat
    route's availability — and vice versa.
    """
    llama_model = entry.get("llama_model")
    if not isinstance(llama_model, str) or not llama_model:
        return False
    candidate = llama_model.strip().lower()
    target = model.strip().lower()
    if not candidate or not target:
        return False
    return (
        candidate == target
        or candidate.startswith(target + "-")
        or target.startswith(candidate + "-")
    )


def local_route_availability(config: dict | None, model: str | None = None) -> dict:
    """Read-only snapshot of the local route's *routing* availability (AC10).

    Answers the question a slot count cannot: would the routing chain accept
    the local route right now, and if not, why? The values are read from the
    existing armed-state helpers — ``_entry_cooldown_key`` /
    ``_provider_cooldown_remaining`` (the exact predicate the chain-resolution
    skip uses) and ``_provider_failure_count`` — at request time. Nothing here
    is a gate: the proxy's own routing decision never reads this function
    (AC10c), and no new timer or poll is introduced.

    *model* is the local model id the status payload is reporting on
    (``current_model``). When it matches at least one declared local entry,
    only those entries are judged, so the embed route and the chat route never
    decide each other's availability. With no resolvable model the whole local
    entry set is judged (fail-open, still truthful about arms that are known).

    Returns::

        {"local_route_available": bool,
         "local_route_reason": str | None,   # canonical fallback token
         "local_route_cooldown_remaining_s": int | None,
         "local_route_failure_count": int}   # log-only evidence

    Semantics (judged over the selected entries):

    * **Any** eligible entry → ``True`` / ``None`` / ``None``. A multi-backend
      model with one armed entry still has a usable local route, so this never
      reports a false "unavailable".
    * No eligible entry, at least one armed → ``False`` /
      ``local_provider_cooldown`` / the **shortest** remaining arm, i.e. how
      long until the route becomes usable again. A cooldown takes precedence
      over a window because it is the actionable (waitable) reason.
    * No eligible entry, none armed, at least one outside its
      ``available_times`` → ``False`` / ``outside_available_window`` /
      ``None`` (a window is not a cooldown, so no fabricated ``0``).
    * No local entry at all (or unresolvable config) → ``True`` / ``None`` /
      ``None``: absent-safe, never a fabricated cooldown.

    Engine health (``llama_server_running``, ``capacity_hint``) is deliberately
    *not* folded in: the whole point is to distinguish "engine busy" from
    "route armed".
    """
    snapshot = {
        "local_route_available": True,
        "local_route_reason": None,
        "local_route_cooldown_remaining_s": None,
        "local_route_failure_count": 0,
    }
    try:
        from proxy import provider as _provider

        entries = local_provider_entries(config)
    except Exception:  # pragma: no cover - defensive: payload stays well-formed
        return snapshot
    if not entries:
        return snapshot

    if isinstance(model, str) and model.strip():
        serving = [e for e in entries if _local_entry_serves_model(e, model)]
        if serving:
            entries = serving

    eligible = 0
    armed_remaining: list[int] = []
    outside_window = False
    failure_count = 0
    for entry in entries:
        try:
            name = entry.get("name")
            failures = _provider._provider_failure_count.get(name, 0)
            if isinstance(failures, int) and not isinstance(failures, bool):
                failure_count = max(failure_count, failures)
            cooldown_key = _provider._entry_cooldown_key(entry)
            if cooldown_key is not None:
                remaining = _provider._provider_cooldown_remaining(cooldown_key)
                if remaining > 0:
                    armed_remaining.append(remaining)
                    continue
            if not _provider._provider_in_allowed_window(entry, config):
                outside_window = True
                continue
            eligible += 1
        except Exception:
            # One unreadable entry must never break the whole payload: the
            # remaining entries still contribute their evidence.
            continue

    snapshot["local_route_failure_count"] = failure_count
    if eligible:
        return snapshot
    if armed_remaining:
        snapshot["local_route_available"] = False
        snapshot["local_route_reason"] = LOCAL_ROUTE_REASON_PROVIDER_COOLDOWN
        snapshot["local_route_cooldown_remaining_s"] = min(armed_remaining)
    elif outside_window:
        snapshot["local_route_available"] = False
        snapshot["local_route_reason"] = LOCAL_ROUTE_REASON_OUTSIDE_WINDOW
    return snapshot


def _build_status_slot_owners(srv) -> dict[int, dict]:
    """Map llama-server slot_id -> the dispatch lease reserving it.

    Used by ``/llama/local/status`` to publish a truthful per-slot
    ``owner_session_id`` / ``lease_state`` (LP-0MVGDUVGE0024YAI AC2). The
    slot registry (``proxy.session._slot_owners``) binds a session to a
    llama-server slot id; each owning session's dispatch record carries the
    lease ``active`` flag and ``expires_at``. Records are normalised through
    ``_dispatch_key_session_id`` so both legacy bare string keys and
    per-endpoint ``(endpoint, session_id)`` tuple keys resolve
    (WL-0MUKY4MAX0008I0L).

    A slot is included only while its lease is live: active, or inactive but
    still inside its post-stream cooldown (``expires_at`` in the future) — the
    exact window in which an idle lease holder looks busy to a naive consumer.

    Returns ``{slot_id: {"session_id", "active", "remaining_seconds"}}``;
    best-effort (never raises), empty when nothing is leased.
    """
    try:
        from proxy.router_helpers import _dispatch_key_session_id
        from proxy.session import (
            _dispatch_record_is_live,
            _slot_key_endpoint,
            _slot_key_slot_id,
            _slot_owners,
        )

        records = dict(getattr(srv, "local_dispatch_records", {}) or {})
        now = time.monotonic()

        # Normalise the dispatch records to ``session_id -> record``. A
        # session may carry both a bare and a tuple-keyed record; an active
        # record wins over an inactive one for the same session.
        by_session: dict[str, dict] = {}
        for key, rec in records.items():
            if not isinstance(rec, dict):
                continue
            session_id = _dispatch_key_session_id(key)
            if not isinstance(session_id, str) or not session_id:
                continue
            previous = by_session.get(session_id)
            if previous is None or (not previous.get("active") and rec.get("active")):
                by_session[session_id] = rec

        result: dict[int, dict] = {}
        for key, session_id in list(_slot_owners.items()):
            if not isinstance(session_id, str) or not session_id:
                continue
            slot_id = _slot_key_slot_id(key)
            if not isinstance(slot_id, int):
                continue
            rec = by_session.get(session_id)
            if not rec:
                # A slot binding without a dispatch record is a stale
                # registry entry, not a lease: do not report it as leased.
                continue
            # The same liveness predicate the idle-holder reaper uses
            # (LP-0MXHNBSR0001E88G AC3), so the reported lease state and the
            # reap decision cannot disagree.
            if not _dispatch_record_is_live(rec, now):
                continue  # expired lease: the slot is genuinely free
            active = bool(rec.get("active"))
            remaining = max(0.0, float(rec.get("expires_at", 0) or 0) - now)
            endpoint = _slot_key_endpoint(key)
            # A slot id can be registered on several backends; prefer the
            # local (empty-endpoint) registry entry for the local status.
            if slot_id in result and endpoint:
                continue
            result[slot_id] = {
                "session_id": session_id,
                "active": active,
                "remaining_seconds": round(remaining, 1),
            }
        return result
    except Exception:
        return {}


def annotate_slots_for_status(
    slot_details: list[dict],
    srv,
    model: str | None,
    config: dict | None = None,
    stale: bool = False,
) -> list[dict]:
    """Annotate compact ``/slots`` dicts with capacity fields (AC2/AC3/AC5).

    Adds, per slot: ``owner_session_id``, ``lease_state``, ``phase``,
    ``context_tokens``, ``prefill_eta_seconds``, and its labelling
    (``prefill_eta_kind`` / ``prefill_eta_assumed_cached_ratio``) plus the
    abandonment annotation
    (``abandoned`` / ``abandonment_reason`` / ``abandoned_session_id`` /
    ``abandoned_at_seconds_ago`` / ``abandoned_scope``,
    LP-0MVRMI5HK00558TB AC1). Never mutates the
    input dicts (the per-slot detail cache must stay pristine) and never raises
    — a failure leaves the base fields intact. Per-slot ETAs are ``None`` when
    the underlying ``/slots`` poll is stale (AC7) rather than echoing a stale
    number, and the estimate comes from the shared ``prefill_eta`` calibration
    (AC3), never a second estimator.

    The abandonment annotation is matched in order
    (LP-0MVUVHB1V006HA5I AC2/AC3):

    1. the **exact** ``(endpoint, slot)`` registry entry — ``abandoned_scope``
       is ``"slot"``;
    2. the **endpoint-wide** entry (:func:`_abandoned_slot_endpoint_wide`),
       which names no slot and is therefore applied **only** to a processing
       slot with **no active dispatch lease** — unowned
       (``owner_session_id is None``) or owned by a dispatch the proxy has
       already released (LP-0MW3ED60P009GXR9) — ``abandoned_scope`` is
       ``"endpoint"``;
    3. otherwise no annotation (``abandoned_scope`` is ``None``).

    Step 2 closes the shapes the exact match cannot: an abandonment whose
    resolved slot id no longer matches the slot llama-server is still draining,
    and one recorded with no slot identity at all (the measured cache-deficit
    abort). The ``active`` flag of the slot's dispatch lease is the
    **release-time** evidence that decides it (LP-0MW3ED60P009GXR9): a stale
    persistence binding keeps ``owner_session_id`` non-null after a release,
    and that non-null owner used to block the guard, publishing the released
    dispatch as live ``decode``. A pool occupied only by such ghosts then reads
    ``abandoned_busy`` from rule 0 of :func:`compute_capacity_hint`, never
    ``saturated`` — while any live proxy-owned work keeps its verdict.

    When no registry entry is left to attribute a released dispatch's draining
    slot (its entry expired, or the release path recorded none) the slot's
    **stale citation is dropped from the payload** rather than relabelled live:
    with no entry there is no ``abandonment_reason`` / ``abandoned_session_id``
    to publish, and the dropped shape is the only honest one for work nobody
    is waiting for.

    On a **fresh** snapshot (``stale=False``) the annotation also clears the
    registry entries the backend has disproved: a slot reported not processing
    drops its exact entry, and a snapshot with nothing processing drops the
    endpoint-wide entry (:func:`proxy.router_helpers._clear_abandoned_slot`).
    A *stale* snapshot is a fossil of a past request and never clears
    anything. Clearing is registry hygiene only — no lease is released and no
    capacity counter changes. A snapshot that reports **no slots at all** (no
    model loaded, server down) annotates and clears nothing: omitting a slot id
    is not evidence about that slot.

    The per-slot ETA carries the same labelling as the top-level field
    (LP-0MVSD5RJW008F1IB AC2): ``per_slot_prefill_eta_seconds`` always prices
    the slot's prompt with ``cached_ratio = 0.0``, so each slot publishes
    ``prefill_eta_kind`` (``reference_cold_bound``) and
    ``prefill_eta_assumed_cached_ratio`` (``0.0``). A slot consumer therefore
    sees the same cache-cold semantics as a top-level payload reader.
    """
    if not slot_details:
        return []
    # Fail-open labelling vocabulary: if the shared calibration cannot be
    # imported the literal values are still emitted (and the ETA is ``None``).
    eta_kind = "reference_cold_bound"
    eta_assumed_ratio = 0.0
    try:
        from proxy.prefill_eta import (
            PREFILL_ETA_ASSUMED_CACHED_RATIO,
            PREFILL_ETA_KIND,
            per_slot_prefill_eta_seconds,
        )
    except Exception:  # pragma: no cover - defensive
        per_slot_prefill_eta_seconds = None
    else:
        eta_kind = PREFILL_ETA_KIND
        eta_assumed_ratio = PREFILL_ETA_ASSUMED_CACHED_RATIO

    try:
        owners = _build_status_slot_owners(srv)
    except Exception:
        owners = {}
    try:
        # Secondary binding: dispatch leases matched to processing slots
        # (covers a processing slot whose persistence binding is absent).
        processing_map = _build_slot_to_session_map(srv, slot_details=slot_details)
    except Exception:
        processing_map = {}
    try:
        from proxy.router_helpers import _abandoned_slot_endpoint_wide, _abandoned_slot_for
    except Exception:  # pragma: no cover - defensive
        _abandoned_slot_for = None
        _abandoned_slot_endpoint_wide = None
    try:
        from proxy.router_helpers import _clear_abandoned_slot
    except Exception:  # pragma: no cover - defensive
        _clear_abandoned_slot = None

    # Fresh evidence of freedom drops what the backend has disproved
    # (LP-0MVUVHB1V006HA5I). Ordering matters: clear *before* annotating so a
    # slot llama-server reports free cannot be labelled from an entry this very
    # call has just removed. A stale snapshot never clears anything — a cached
    # ``is_processing`` is a fossil, not proof of release.
    if not stale and _clear_abandoned_slot is not None:
        try:
            any_processing = False
            for slot in slot_details:
                if not isinstance(slot, dict):
                    continue
                if bool(slot.get("is_processing", False)):
                    any_processing = True
                    continue
                _clear_abandoned_slot(slot.get("slot_id"), scope="slot")
            if not any_processing:
                # Nothing is processing on this endpoint, so no slot-less
                # abandonment can still describe a draining ghost.
                _clear_abandoned_slot(scope="endpoint")
        except Exception:
            pass

    annotated: list[dict] = []
    for slot in slot_details:
        entry = dict(slot) if isinstance(slot, dict) else {}
        slot_id = entry.get("slot_id")
        is_processing = bool(entry.get("is_processing", False))

        owner_session_id = None
        lease = owners.get(slot_id) if slot_id is not None else None
        if lease:
            owner_session_id = lease.get("session_id")
        elif slot_id in processing_map:
            owner_session_id = processing_map.get(slot_id)
        # Release-time evidence (LP-0MW3ED60P009GXR9): whether the dispatch
        # reserving this slot is *still active*, not whether a snapshot says
        # the slot is busy. ``_build_status_slot_owners`` keeps an inactive
        # lease resolvable through its post-stream cooldown, so a non-null
        # ``owner_session_id`` alone cannot prove live work — the measured
        # fossil's dispatch had been released minutes earlier. A slot paired
        # by ``_build_slot_to_session_map`` has an ACTIVE dispatch record (the
        # helper drops inactive assignments), so it stays live.
        slot_has_active_dispatch = False
        if lease and lease.get("active"):
            slot_has_active_dispatch = True
        if slot_id is not None and slot_id in processing_map:
            slot_has_active_dispatch = True

        phase = infer_slot_phase(
            is_processing, entry.get("n_decoded"), entry.get("context_tokens")
        )

        prefill_eta = None
        if (
            not stale
            and per_slot_prefill_eta_seconds is not None
            and phase == PHASE_PREFILL
        ):
            prefill_eta = per_slot_prefill_eta_seconds(
                model, entry.get("context_tokens"), config
            )

        entry["owner_session_id"] = owner_session_id
        entry["lease_state"] = slot_lease_state(is_processing, owner_session_id)
        entry["phase"] = phase
        # Always present (defaults to None for pre-change cache entries / builds
        # that no longer report prompt progress) so the payload contract is stable.
        entry["context_tokens"] = entry.get("context_tokens")
        entry["prefill_eta_seconds"] = prefill_eta
        # LP-0MVSD5RJW008F1IB AC2: the per-slot ETA is a cache-cold estimate of
        # this slot's loaded context, labelled so a slot consumer cannot read
        # it as a cache-warm expectation.
        entry["prefill_eta_kind"] = eta_kind
        entry["prefill_eta_assumed_cached_ratio"] = eta_assumed_ratio
        # AC1 (LP-0MVRMI5HK00558TB): "busy, not ours". A slot the proxy has
        # abandoned (registry match on the slot identity) is annotated so a
        # consumer can tell a ghost from live proxy-owned work. Always present
        # and always attributable — ``abandoned`` is paired with the reason and
        # the abandoning session, never emitted as a bare boolean.
        #
        # LP-0MVUVHB1V006HA5I AC2/AC3: an exact match wins; failing that, an
        # endpoint-wide entry annotates a *processing* slot that has **no
        # active dispatch lease** — either unowned (``owner_session_id is
        # None``) or owned by a dispatch the proxy already released
        # (LP-0MW3ED60P009GXR9: a stale persistence binding keeps the owner
        # non-null). Release-time evidence, not the snapshot's
        # ``is_processing``, decides: a slot with a *live* lease, or one
        # paired to an active dispatch record, is never annotated.
        # ``abandoned_scope`` publishes which of the two produced the
        # annotation (additive field, ``None`` when the slot is not abandoned).
        abandonment = None
        abandoned_scope = None
        if _abandoned_slot_for is not None and slot_id is not None:
            try:
                abandonment = _abandoned_slot_for(slot_id)
            except Exception:
                abandonment = None
            if abandonment is not None:
                abandoned_scope = "slot"
        if (
            abandonment is None
            and is_processing
            and not slot_has_active_dispatch
            and _abandoned_slot_endpoint_wide is not None
        ):
            try:
                abandonment = _abandoned_slot_endpoint_wide()
            except Exception:
                abandonment = None
            if abandonment is not None:
                abandoned_scope = "endpoint"
        if (
            is_processing
            and abandonment is None
            and owner_session_id is not None
            and not slot_has_active_dispatch
        ):
            # No registry entry is left to attribute (expired TTL, or the
            # release path recorded none). The slot is bound to a dispatch the
            # proxy has released, so publishing the stale citation would still
            # read as live decode work for nobody. Drop it: the existing
            # vocabulary has no way to name an abandonment without an entry,
            # and relabelling it live is the fossil LP-0MW3ED60P009GXR9 fixes.
            continue
        entry["abandoned"] = abandonment is not None
        entry["abandonment_reason"] = (
            abandonment.get("reason") if abandonment else None
        )
        entry["abandoned_session_id"] = (
            abandonment.get("session_id") if abandonment else None
        )
        entry["abandoned_at_seconds_ago"] = (
            round(max(0.0, time.monotonic() - float(abandonment.get("abandoned_at", 0.0))), 1)
            if abandonment
            else None
        )
        entry["abandoned_scope"] = abandoned_scope
        annotated.append(entry)
    return annotated


def _resolve_slot_details_for_enrichment(slot_details: list[dict] | None) -> list[dict]:
    """Return a detached working copy of slot details, updating the cache.

    On a successful fresh ``/slots`` query (*slot_details* truthy) a pristine
    copy of the raw values is stored in the module-level
    ``_last_slot_details_cache``; on a failed query the last-known cache is
    used.  Either way, a *copy* is returned so that
    ``_enrich_slot_details_with_progress()`` mutating the working list can
    never bake log-derived fields into the fallback cache
    (LP-0MVECWYWK000U3E1, AC2).

    The cache list object is preserved (slice assignment) so any module
    holding a reference to it keeps observing updates.

    The snapshot's freshness stamp (``_last_slot_details_at``) is refreshed
    only on a successful fresh query, so a stale cache keeps ageing and
    ``proxy.residency`` can fail open instead of denying local on old data
    (LP-0MVN1IQTF0037WTG AC1).
    """
    if slot_details:
        global _last_slot_details_at
        _last_slot_details_cache[:] = [dict(s) for s in slot_details]
        _last_slot_details_at = time.monotonic()
        # Fresh per-slot detail clears any previously recorded staleness
        # reason (LP-0MW1VVIPG008896N): the surface is live again, so the
        # published reason must not linger from an earlier failed poll.
        reset_slots_stale_reason()
    return [dict(s) for s in _last_slot_details_cache]


def _enrich_slot_details_with_progress(slot_details: list[dict],
                                        srv=None) -> list[dict]:
    """Merge log-parsed progress n_tokens into slot_details.

    For each slot in *slot_details*, if the progress cache has a
    fresher *n_tokens* value than the API's *n_decoded*, override
    *n_decoded* with the progress value (and mark *is_processing* if
    progress is > 0).

    Also injects ``n_tokens``, ``progress``, ``total_tokens``, and
    ``session_id`` into each slot dict so the frontend can display
    "Processed x of y (z%)" with the owning session.

    Args:
        slot_details: List of slot dicts from ``_query_slots_detail()``
            or ``_last_slot_details_cache``.
        srv: Optional server module. If provided, ``session_id`` is
            resolved from dispatch records.

    Returns:
        The same list (modified in-place) with enriched token counts.

    Note:
        Enrichment mutates the list it is given.  Callers serving the
        fallback cache must pass a copy from
        ``_resolve_slot_details_for_enrichment()`` so the pristine
        ``/slots`` values in ``_last_slot_details_cache`` are never poisoned
        by log-derived fields (LP-0MVECWYWK000U3E1, AC2).
    """
    if not slot_details:
        return slot_details

    # Build slot→session mapping once for this batch
    slot_to_session: dict = {}
    if srv is not None:
        try:
            slot_to_session = _build_slot_to_session_map(srv, slot_details=slot_details)
        except Exception:
            pass

    now = time.time()
    # Resolve dispatch-lease metadata once for this batch (LP-0MTCZ35X7009IZKE
    # AC2): maps each llama-server slot to the session holding an active or
    # inactive (post-request cooldown) dispatch lease, plus its remaining time.
    slot_to_lease: dict = {}
    if srv is not None:
        try:
            slot_to_lease = _build_slot_to_lease_map(srv)
        except Exception:
            pass
    for slot in slot_details:
        sid = slot.get("slot_id")
        if sid is None:
            continue

        # Attach session_id if we found an active dispatch for this slot
        if sid in slot_to_session:
            slot["session_id"] = slot_to_session[sid]

        # Attach lease metadata (owner session + remaining seconds + active flag)
        lease = slot_to_lease.get(sid)
        if lease:
            slot["lease_session_id"] = lease["session_id"]
            slot["lease_active"] = lease["active"]
            slot["lease_remaining_seconds"] = lease["remaining_seconds"]

        prog = _slot_progress_cache.get(sid)
        if prog is None:
            continue
        # Only use progress data whose *source* is still fresh.  The
        # timestamp is the log's mtime, so a frozen log is rejected here even
        # if a caller injected it directly (LP-0MVECWYWK000U3E1, AC3).
        if not _slot_progress_is_fresh(prog, now):
            continue
        n_tokens = prog["n_tokens"]
        pct = prog["progress"]

        # Inject progress fields for frontend display
        slot["n_tokens"] = n_tokens
        slot["progress"] = round(pct, 3)
        if pct > 0:
            slot["total_tokens"] = int(round(n_tokens / pct))
        else:
            slot["total_tokens"] = None

        # Use the larger of API n_decoded and log n_tokens
        api_n_decoded = slot.get("n_decoded")
        if n_tokens is not None and (
            api_n_decoded is None or n_tokens > api_n_decoded
        ):
            slot["n_decoded"] = n_tokens

        # --- Generation-complete detection via n_tokens stability ---
        # When n_tokens stops increasing for > 3s *and* prefill is complete,
        # generation is done and the session is streaming the response to
        # the client.  Requiring prefill completion prevents a prefill-phase
        # pause from being mistaken for completion, which made the Web UI
        # flip to 'Working' and back to a prefill increment
        # (WL-0MSZVB902004AZZN).
        total_tokens = slot.get("total_tokens")
        prefill_complete = (
            total_tokens is not None
            and n_tokens >= total_tokens - GENERATION_COMPLETE_TOKEN_MARGIN
        )
        stable = _slot_stable_tracker.get(sid)
        if stable and stable["n_tokens"] == n_tokens:
            # n_tokens hasn't changed — check how long it's been stable
            if now - stable["stable_since"] > 3.0 and prefill_complete:
                slot["generation_done"] = True
                slot["is_processing"] = False
            else:
                # Still prefilling (or within the stability window): keep
                # reporting progress instead of the 'Working' state.
                slot["generation_done"] = False
                slot["is_processing"] = True
        else:
            # n_tokens increased (or first sighting) — reset tracker
            _slot_stable_tracker[sid] = {"n_tokens": n_tokens, "stable_since": now}
            slot["generation_done"] = False
            # Mark as processing if progress > 0
            if pct > 0:
                slot["is_processing"] = True
    return slot_details



async def _periodic_broadcast_loop():
    """Periodically broadcast current counts/tokens to connected log-tail clients.

    This ensures UI updates even if no direct increment message races occur.
    Also queries llama-server for status and broadcasts stats.
    """
    srv = _srv()
    # Cache the last successful slot query result so that transient
    # timeouts (e.g. during busy token generation) don't blank the UI.
    # Use the module-level cache so that ``status_events()`` in ``proxy.ui``
    # can also survive timeouts on initial SSE connection.  The cache is
    # updated by ``_resolve_slot_details_for_enrichment()``.
    try:
        while True:
            try:
                await asyncio.sleep(1.0)
                snap_c = {}
                snap_t = {}
                async with srv.counts_lock:
                    snap_c = dict(srv.request_counts)
                async with srv.token_lock:
                    snap_t = dict(srv.token_counts)

                llama_status = await query_llama_status()

                total_sent = srv.token_counts.get("total_sent", 0)
                total_recv = srv.token_counts.get("total_recv", 0)

                if log_tail_clients:
                    for q in list(log_tail_clients):
                        try:
                            q.put_nowait({
                                "counts": snap_c,
                                "tokens": snap_t,
                                "llama_status": llama_status,
                                "total_sent": total_sent,
                                "total_recv": total_recv
                            })
                        except asyncio.QueueFull:
                            continue

                # --- Per-slot data query (best-effort) ---
                slot_details: list[dict] = []
                server_running = llama_status.get("llama_server_running")
                if server_running:
                    # LP-0MXBECMTA006JU7R: the refresh attempt's outcome is
                    # recorded (timeout vs empty response vs skip sentinel vs
                    # success) so a decision line can report why its snapshot
                    # was not refreshed. Fail-open: the recorder never raises.
                    detail_status: dict = {}
                    refresh_skipped = False
                    try:
                        server_cfg = srv.config.get("server", {})
                        llama_port = int(server_cfg.get("llama_server_port", 8080) or 8080)
                        # Prefer the discovered local child port: the router
                        # serializes /slots?model=... behind the busy child
                        # (LP-0MTDGBRPU003Z7KU, 5-7s vs 0.17s direct), so the
                        # broadcast SSE loop must query the model instance
                        # directly to avoid the router 500 storm
                        # (LP-0MTIHZ8M5005ZAU8 / F3 triage rank 1).
                        # LP-0MVP7525P008RXMF AC2: use the single shared resolver
                        # so this path can never silently fall back to the router
                        # again (the previous inline `except Exception: pass`
                        # lookup did exactly that for weeks).
                        model_name = srv.current_model or None
                        try:
                            from proxy.router_helpers import (
                                _resolve_local_slots_target,
                            )
                            # LP-0MTP1FQXH004JYEF: filter to the current model
                            # so the SSE broadcast does not query the embed
                            # child (idle 256-ctx slots) when Qwen is busy.
                            _, llama_port = _resolve_local_slots_target(
                                srv, model=model_name, router_port=llama_port
                            )
                        except Exception:
                            pass
                        # LP-0MVWBXEAI008YZ7B AC: the resolver's (None, None)
                        # skip sentinel — the model is definitively not loaded,
                        # so this broadcast issues **no** /slots request and
                        # the payload degrades to the empty slot list. A 5s
                        # timeout: llama-server may be slow to respond
                        # to /slots when busy generating tokens. The single-flight
                        # helper bounds a follower's wait too, so a cancelled leader
                        # can no longer stall this loop for every SSE client
                        # (LP-0MVJML600003CQ6Y, AC5).
                        if llama_port is None:
                            slot_details = []
                            refresh_skipped = True
                        else:
                            # LP-0MXBECO6U003HK6O: the attempt's timeout is
                            # bounded to the remaining freshness budget so a
                            # failed or slow poll cannot leave the snapshot
                            # unadvanced past the residency ceiling while a
                            # successful fetch is still obtainable.
                            slot_details = await _query_slots_detail(
                                llama_port,
                                timeout=_slots_poll_attempt_timeout(),
                                model=model_name,
                                status_out=detail_status,
                            )
                    except Exception:
                        slot_details = []
                    _record_slots_refresh_result(
                        slot_details,
                        status_out=detail_status,
                        skipped=refresh_skipped,
                    )

                # Read llama-server log for supplemental progress data
                _update_slot_progress_from_log()

                # Preserve last known slot data when query fails or llama-server
                # is too busy to respond (ReadTimeout during token generation).
                # Enrich a *copy* so the fallback cache keeps the pristine
                # /slots values instead of the log-derived ones
                # (LP-0MVECWYWK000U3E1, AC2).
                slot_details = _resolve_slot_details_for_enrichment(slot_details)

                # Merge log-parsed progress token counts and session IDs into
                # slot details. This ensures the web UI shows real token counts
                # even when the /slots endpoint is unresponsive during busy
                # generation, and identifies the owning session.
                _enrich_slot_details_with_progress(slot_details, srv=srv)

                if sse_clients:
                    # Snapshot per-model and per-provider queries for SSE broadcast
                    try:
                        async with srv.per_model_queries_lock:
                            per_model_snapshot = dict(srv.per_model_queries)
                    except Exception:
                        per_model_snapshot = {}
                    status_data = {
                        "type": "status",
                        "current_model": srv.current_model,
                        "llama_server_running": llama_status["llama_server_running"],
                        "n_ctx": llama_status["n_ctx"],
                        "kv_cache_tokens": llama_status["kv_cache_tokens"],
                        "total_sent": total_sent,
                        "total_recv": total_recv,
                        "per_model_queries": per_model_snapshot,
                        "slots": slot_details,
                    }
                    event_data = json.dumps(status_data)
                    message = f"data: {event_data}\n\n"
                    dead_clients = set()
                    for q in sse_clients:
                        try:
                            q.put_nowait(message)
                        except asyncio.QueueFull:
                            dead_clients.add(q)
                    for client in dead_clients:
                        sse_clients.discard(client)

            except asyncio.CancelledError:
                break
            except Exception:
                # ignore transient errors
                pass
    finally:
        srv.periodic_broadcast_task = None



async def _increment_count(key: str):
    """Increment the in-memory counter for a request key and persist."""
    srv = _srv()
    try:
        async with srv.counts_lock:
            prev = srv.request_counts.get(key, 0)
            srv.request_counts[key] = prev + 1
            # mark dirty but don't persist immediately; background task will persist
            srv.counts_dirty = True
            srv.logger.debug(f"_increment_count: key={key} prev={prev} new={srv.request_counts[key]}")
    except Exception as e:
        srv.logger.error(f"Error incrementing request count: {e}")
    # Broadcast updated counts to connected log tail clients
    try:
        snapshot = None
        async with srv.counts_lock:
            snapshot = dict(srv.request_counts)

        # Send to all connected log-tail queues
        for q in list(log_tail_clients):
            try:
                q.put_nowait({"counts": snapshot})
            except asyncio.QueueFull:
                # skip slow listeners
                continue
    except Exception:
        pass



async def _increment_count_multi(keys: list[str]):
    """Increment multiple request count keys in one go and broadcast snapshot."""
    srv = _srv()
    try:
        async with srv.counts_lock:
            # log previous values for debugging
            prevs = {k: srv.request_counts.get(k, 0) for k in keys}
            for key in keys:
                srv.request_counts[key] = prevs.get(key, 0) + 1
            srv.counts_dirty = True
            srv.logger.debug(f"_increment_count_multi: keys={keys} prevs={prevs} new_vals={{k: srv.request_counts[k] for k in keys}}")
    except Exception as e:
        srv.logger.error(f"Error incrementing request counts: {e}")

    # Broadcast snapshot
    try:
        snapshot = None
        async with srv.counts_lock:
            snapshot = dict(srv.request_counts)

        for q in list(log_tail_clients):
            try:
                q.put_nowait({"counts": snapshot})
            except asyncio.QueueFull:
                continue
    except Exception:
        pass



async def _increment_tokens(key_prefix: str, key: str, n: int):
    """Increment token counts and persist; key_prefix is 'sent' or 'recv'."""
    srv = _srv()
    try:
        async with srv.token_lock:
            pk = key_prefix + ':' + key
            prev = srv.token_counts.get(pk, 0)
            srv.token_counts[pk] = prev + n
            total_key = 'total_sent' if key_prefix == 'sent' else 'total_recv'
            prev_total = srv.token_counts.get(total_key, 0)
            srv.token_counts[total_key] = prev_total + n
            srv.tokens_dirty = True
            srv.logger.debug(f"_increment_tokens: prefix={key_prefix} key={key} n={n} prev={prev} new={srv.token_counts[pk]} total_prev={prev_total} total_new={srv.token_counts[total_key]}")
    except Exception as e:
        srv.logger.error(f"Error incrementing token counts: {e}")
    # Broadcast token snapshot
    try:
        snap = None
        async with srv.token_lock:
            snap = dict(srv.token_counts)
        for q in list(log_tail_clients):
            try:
                q.put_nowait({"tokens": snap})
            except asyncio.QueueFull:
                continue
    except Exception:
        pass



