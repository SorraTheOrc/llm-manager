"""
HTTP request handlers for the proxy server, extracted from the monolithic
server.py module.

Each handler is a plain async function that receives a FastAPI ``Request``
object (and optional path/query parameters) and returns a Response.

Module-level access to server globals (config, current_model, etc.) is
performed via lazy import of ``proxy.proxy.server`` at function-call time
to avoid circular-import problems during the transitional refactor period.
"""

import asyncio
import json
import logging
import os
import re
import threading
import time

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from proxy.observability import (
    SLOTS_STALE_REASON_CHILD_PORT_UNDISCOVERED,
    SLOTS_STALE_REASON_ROUTER_MODEL_MISSING,
    STATUS_QUERY_TIMEOUT_DEFAULT_SECONDS,
    slots_read_scope,
    slots_snapshot_stale,
)
from proxy.provider import clear_usage_limit_quarantine, get_model_type

logger = logging.getLogger("llama-proxy")


def _snapshot_age_seconds(fetched_at: float | None) -> float | None:
    """Age (seconds) of a snapshot stamped at monotonic *fetched_at*.

    ``None`` in (never a fabricated 0): the snapshot has no known fetch
    stamp, so its age cannot be reported truthfully. Never negative — a
    clock that appears to move backwards yields ``0.0`` rather than a
    negative age (LP-0MVVXGHT1001I5YX AC1).

    A **non-positive** stamp is also ``None``, not "infinitely old": the
    module-level caches initialise their stamp to ``0.0``/"never fetched", and
    reading that as an enormous age would make the snapshot-age ceiling
    (LP-0MW1VVKPF001ZAV5) withhold a list whose age is simply unknown.
    """
    if fetched_at is None:
        return None
    try:
        stamp = float(fetched_at)
    except (TypeError, ValueError):
        return None
    if stamp <= 0.0 or stamp != stamp:  # unset or NaN
        return None
    return max(0.0, time.monotonic() - stamp)


def _provenance_fetched_at(*provenance: dict) -> float | None:
    """First known fetch stamp across the given phase provenance dicts.

    Used to age the snapshot a poll was served from: the counts phase and
    the detail phase share the coalesced ``/slots`` payload, so either one's
    fetch stamp is the snapshot's age (LP-0MVVXGHT1001I5YX AC2).
    """
    for prov in provenance:
        fetched = prov.get("fetched_at")
        if fetched is not None:
            return fetched
    return None


def _resolve_client_ip(request: Request) -> tuple[str, str]:
    """Resolve the client IP from the request.

    Prefers reverse-proxy headers (X-Forwarded-For, X-Real-IP) when present
    (reverse-proxy safe), falling back to the direct connection address.
    Returns a ``(ip, source)`` tuple where source is ``"header"`` or
    ``"direct"``.
    """
    # X-Forwarded-For: may contain "client, proxy1, proxy2" — take the first
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip(), "header"

    # X-Real-IP: single address set by reverse proxy
    xri = request.headers.get("x-real-ip")
    if xri:
        return xri.strip(), "header"

    # Direct connection
    if request.client:
        return request.client.host, "direct"

    return "unknown", "direct"


def _resolve_client_port(request: Request) -> int | str:
    """Resolve the client source port for structured logging.

    Returns ``request.client.port`` for direct connections, or the string
    ``"unknown"`` when the client identity came from a reverse-proxy header
    (X-Forwarded-For / X-Real-IP — these carry no source port) or when no
    client address/port is present (LP-0MSKV3IEQ004ZV88).

    The header check mirrors ``_resolve_client_ip`` precedence: when a header
    is present the effective client identity is the header value, so the
    direct connection's port must not be attributed to it.
    """
    if request.headers.get("x-forwarded-for") or request.headers.get("x-real-ip"):
        return "unknown"
    if request.client and request.client.port is not None:
        return request.client.port
    return "unknown"


def _resolve_client_id(request: Request) -> str | None:
    """Resolve a stable client identifier from the session headers.

    Returns the first present of ``x-session-id`` / ``session_id`` /
    ``x-client-request-id`` (matching the session-header convention in
    ``proxy/proxy/session.py``), or ``None`` when none are present so the
    field can be omitted — not rendered as ``unknown`` — from the structured
    log (LP-0MSKV3IEQ004ZV88).
    """
    for header_name in ("x-session-id", "session_id", "x-client-request-id"):
        value = request.headers.get(header_name)
        if value:
            return value
    return None

# APIRouter for use by the main server app
router = APIRouter()


# ---------------------------------------------------------------------------
# Last-measured prefill/queue ETA (LP-0MW3ED6K5000RT5R)
# ---------------------------------------------------------------------------
# The ETA fields are a *routing* signal, so they must not silently vanish for
# the whole duration of a generation. Before this policy a poll whose `/slots`
# detail was stale nulled both fields unconditionally — exactly when the engine
# was busy and a dispatcher needed to pace. The contract now is:
#
#   * fresh detail      → publish the poll-derived estimate (``*_stale=false``);
#   * stale detail      → republish the **last measured** estimate with an
#                         explicit ``*_stale=true`` marker and its
#                         ``*_age_seconds``;
#   * never measured    → stay ``null`` (never a fabricated ``0``).
#
# A measurement is keyed by ``(model, reference prompt tokens)`` because the
# estimate is a *bound for that reference prompt* (`prefill_eta_kind =
# "reference_cold_bound"`): republishing a bound priced for a differently-sized
# prompt would mislabel the number. The dict is process-local and bounded — one
# entry per (model, reference size), oldest evicted past a small cap.
_LAST_MEASURED_ETA_CACHE: dict[tuple, dict] = {}
_LAST_MEASURED_ETA_MAX_ENTRIES = 16


def _last_measured_eta_key(model, estimate: dict) -> tuple:
    """Identity of a measurement: model + the reference prompt it costed."""
    return (
        str(model or ""),
        estimate.get("prefill_eta_reference_tokens")
        if isinstance(estimate, dict)
        else None,
    )


def record_last_measured_eta(model, estimate: dict) -> None:
    """Remember a live ETA measurement so a stale poll can republish it."""
    if not isinstance(estimate, dict):
        return
    if estimate.get("prefill_eta_seconds") is None and estimate.get(
        "queue_eta_seconds"
    ) is None:
        return
    key = _last_measured_eta_key(model, estimate)
    _LAST_MEASURED_ETA_CACHE[key] = {
        "prefill_eta_seconds": estimate.get("prefill_eta_seconds"),
        "queue_eta_seconds": estimate.get("queue_eta_seconds"),
        "measured_at": time.monotonic(),
    }
    while len(_LAST_MEASURED_ETA_CACHE) > _LAST_MEASURED_ETA_MAX_ENTRIES:
        _LAST_MEASURED_ETA_CACHE.pop(next(iter(_LAST_MEASURED_ETA_CACHE)))


def last_measured_eta(model, estimate: dict) -> dict | None:
    """Return the remembered measurement for this model/reference, else None."""
    return _LAST_MEASURED_ETA_CACHE.get(_last_measured_eta_key(model, estimate))


def reset_last_measured_eta() -> None:
    """Forget every remembered ETA measurement (test isolation)."""
    _LAST_MEASURED_ETA_CACHE.clear()


# ---------------------------------------------------------------------------
# Voice validation — cache of valid TTS voices
# ---------------------------------------------------------------------------

_valid_voices: list[str] | None = None
"""Cached list of valid TTS voice names from the TTS server. ``None`` means
not yet fetched."""

_voice_cache_time: float = 0.0
"""Timestamp (``time.monotonic()``) when ``_valid_voices`` was last fetched."""

_VOICE_CACHE_TTL: float = 300.0
"""How long (seconds) the voice list is considered fresh."""

_DEFAULT_VOICE = "vivian"
"""Default voice name used when an unrecognized voice is provided."""


async def _ensure_voices_cached() -> list[str] | None:
    """Fetch and cache the valid TTS voice list from ``/v1/voices``.

    Returns the list of valid voice names (strings), or ``None`` if the TTS
    server could not be reached.  The cache has a TTL of ``_VOICE_CACHE_TTL``
    seconds (default 5 minutes).
    """
    global _valid_voices, _voice_cache_time

    now = time.monotonic()
    if _valid_voices is not None and (now - _voice_cache_time) < _VOICE_CACHE_TTL:
        return _valid_voices

    srv = _srv()
    server_cfg = srv.config.get("server", {}) if isinstance(srv.config, dict) else {}
    tts_host = server_cfg.get("tts_server_host", "localhost")
    tts_port = server_cfg.get("tts_server_port", 8081)
    voices_url = f"http://{tts_host}:{tts_port}/v1/voices"

    try:
        client = srv._http_client if srv._http_client else None
        if client is None:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as c:
                resp = await c.get(voices_url, timeout=10.0)
        else:
            try:
                resp = await client.get(voices_url, timeout=10.0)
            except RuntimeError:
                async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as c:
                    resp = await c.get(voices_url, timeout=10.0)
    except Exception:
        logger.warning("Failed to fetch voices from %s, using cached list", voices_url)
        # Return stale cache if available, otherwise None
        return _valid_voices

    if resp.status_code != 200:
        logger.warning("TTS server returned %d fetching voices, using cached list", resp.status_code)
        return _valid_voices

    try:
        data = resp.json()
    except Exception:
        logger.warning("Invalid JSON from TTS /v1/voices, using cached list")
        return _valid_voices

    # Support both {"voices": [...]} and plain [...] response formats
    voices_raw = data.get("voices", data) if isinstance(data, dict) else data

    voice_names: list[str] = []
    for entry in voices_raw if isinstance(voices_raw, list) else []:
        if isinstance(entry, str):
            voice_names.append(entry)
        elif isinstance(entry, dict):
            name = entry.get("name", "")
            if name:
                voice_names.append(name)

    if not voice_names:
        logger.warning("No voice names found in TTS /v1/voices response")
        return _valid_voices

    _valid_voices = voice_names
    _voice_cache_time = now
    return _valid_voices


# ---------------------------------------------------------------------------
# Internal helpers  (lazy server import)
# ---------------------------------------------------------------------------

# The slot-pool size llama-server is actually launched with. ``--parallel`` is
# exported from ``server.session_slot_pool_size`` with a launch fallback of 1
# (``proxy/lifecycle.py``), so the SAME fallback is the only truthful answer
# for the status endpoint: advertising a larger pool would claim capacity the
# engine does not serve (WL-0MX4TH1IZ002M5DU AC4). Historically this path
# failed open to a literal 3, which advertised three slots on a two-slot
# server and let a dispatcher believe spare capacity existed.
DEFAULT_SESSION_SLOT_POOL = 1


def _configured_session_slot_pool(server_cfg: dict) -> int:
    """Resolve the pool size llama-server serves for this config.

    Mirrors ``lifecycle.py``'s ``--parallel`` export exactly: the configured
    ``session_slot_pool_size`` when it is a positive integer, otherwise the
    launch fallback ({@link DEFAULT_SESSION_SLOT_POOL}). Never returns 0, so
    the no-model-loaded fail-open branch still reports usable capacity
    (LP-0MSI06HPB0043MV1) — just never more than the engine serves.
    """
    raw = server_cfg.get("session_slot_pool_size", DEFAULT_SESSION_SLOT_POOL)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_SESSION_SLOT_POOL
    return value if value > 0 else DEFAULT_SESSION_SLOT_POOL


def _srv():
    """Lazy import of the server module to avoid circular imports."""
    import proxy.server as _m
    return _m


# ---------------------------------------------------------------------------
# Progress parsing helpers
# ---------------------------------------------------------------------------

def extract_progress_data(line: str | None) -> tuple[int, int, float] | None:
    """Extract ``slot_id``, ``n_tokens`` and ``progress`` from llama-server stdout progress lines.

    Returns a tuple (slot_id: int, n_tokens: int, progress: float) or None if the line does
    not contain valid progress data. When slot ID is not found, defaults to 0.
    """
    if not isinstance(line, str):
        return None
    text = line.strip()
    if not text:
        return None
    if 'n_tokens' not in text or 'progress' not in text:
        return None
    if ',' not in text:
        return None
    try:
        m_slot = re.search(
            r'slot\s+update_slots:.*?id\s+(\d+)|slot\s+(\d+)',
            text, flags=re.IGNORECASE
        )
        m_tokens = re.search(r'\bn_tokens\s*=\s*(\d+)\b', text, flags=re.IGNORECASE)
        m_progress = re.search(r'\bprogress\s*=\s*([0-9]+(?:\.[0-9]+)?)\b', text, flags=re.IGNORECASE)
        if not m_tokens or not m_progress:
            return None
        slot_id = int(m_slot.group(1)) if m_slot and m_slot.group(1) is not None else (
            int(m_slot.group(2)) if m_slot else 0
        )
        n_tokens = int(m_tokens.group(1))
        progress = float(m_progress.group(1))
        return (slot_id, n_tokens, progress)
    except Exception:
        return None


# NOTE: slot_polling_state and _slot_polling_tasks remain defined in server.py
# because tests access them via the server module. Handlers access them
# through the lazy _srv() helper.


async def poll_slots_for_model(
    model: str,
    llama_port: int = 0,
    interval: float = 0.5,
    max_polls: int | None = None,
) -> None:
    """Poll the llama-server `/slots` endpoint for a given model and update
    ``slot_polling_state[model]``.
    """
    polls = 0
    if not model:
        return None
    # LP-0MVP7525P008RXMF AC2: the per-model slot poller must target the
    # discovered child port when it polls the local router, so a page-load
    # that triggers slot polling cannot generate router-proxied /slots 500s
    # during a giant prefill.
    try:
        srv0 = _srv()
        cfg0 = getattr(srv0, "config", None)
        server_cfg0 = cfg0.get("server", {}) if isinstance(cfg0, dict) else {}
        router_port0 = int(server_cfg0.get("llama_server_port", 8080) or 8080)
        if not llama_port or int(llama_port) == router_port0:
            from proxy.router_helpers import _resolve_local_slots_target

            _ep, _port = _resolve_local_slots_target(
                srv0, model=model, router_port=llama_port
            )
            if _port is None:
                # LP-0MVWBXEAI008YZ7B AC1: the resolver's (None, None) skip
                # sentinel — the router definitively reports the model as not
                # loaded, so a poll would only reproduce the definitive-400
                # noise. Issue **no** /slots request (no router traversal, no
                # fallback counter, no warning) and leave the polling state
                # untouched.
                return None
            if _port:
                llama_port = _port
    except Exception:
        pass
    slots_url = f"http://localhost:{llama_port}/slots?model={model}"
    while True:
        try:
            srv = _srv()
            client = srv._http_client if srv._http_client else httpx.AsyncClient(timeout=httpx.Timeout(5.0))
            if getattr(client, '__aenter__', None):
                async with client as c:
                    resp = await c.get(slots_url, timeout=5.0)
            else:
                resp = await client.get(slots_url, timeout=5.0)

            n_decoded = None
            is_processing = False
            if resp is not None and getattr(resp, 'status_code', None) == 200:
                try:
                    data = resp.json()
                except Exception:
                    data = None
                if isinstance(data, list):
                    if data:
                        # Aggregate across ALL slots, not just data[0]
                        is_processing = any(
                            bool(slot.get('is_processing', False)) for slot in data
                        )
                        n_decoded = None
                        for slot in data:
                            next_token = slot.get('next_token') if isinstance(slot.get('next_token'), dict) else None
                            if next_token is not None and 'n_decoded' in next_token:
                                slot_n = next_token.get('n_decoded')
                            else:
                                slot_n = slot.get('n_decoded')
                            if slot_n is not None:
                                if n_decoded is None or slot_n > n_decoded:
                                    n_decoded = slot_n
                elif isinstance(data, dict):
                    is_processing = bool(data.get('is_processing', False))
                    next_token = data.get('next_token')
                    if isinstance(next_token, dict) and 'n_decoded' in next_token:
                        n_decoded = next_token.get('n_decoded')
                    else:
                        n_decoded = data.get('n_decoded')
                # Access server's slot_polling_state
                srv.slot_polling_state[model] = {'is_processing': is_processing, 'n_decoded': n_decoded}
            else:
                srv.slot_polling_state[model] = {'is_processing': False, 'n_decoded': None}
        except Exception:
            try:
                _srv().slot_polling_state[model] = {'is_processing': False, 'n_decoded': None}
            except Exception:
                pass

        polls += 1
        if max_polls is not None and polls >= max_polls:
            break
        try:
            await asyncio.sleep(interval)
        except asyncio.CancelledError:
            break


def start_slot_polling(model: str, llama_port: int, interval: float = 0.5) -> None:
    """Start an asyncio task to poll the slots endpoint for ``model``."""
    srv = _srv()
    if not model:
        return None
    if model in srv._slot_polling_tasks and not srv._slot_polling_tasks[model].done():
        return None
    try:
        loop = asyncio.get_running_loop()
        task = loop.create_task(poll_slots_for_model(model, llama_port, interval, None))
        srv._slot_polling_tasks[model] = task
    except RuntimeError:
        def _run():
            try:
                asyncio.run(poll_slots_for_model(model, llama_port, interval, None))
            except Exception:
                pass
        t = threading.Thread(target=_run, daemon=True)
        t.start()


def format_progress(
    n_tokens: int,
    total_tokens: int,
    progress: float,
    model_name: str = "unknown",
    slot_id: int = 0,
    tokens_per_sec: float | None = None,
) -> str:
    """Return a clean, log-friendly progress string without terminal control characters.

    Includes model/slot prefix and tokens-per-second rate when available.
    Output is suitable for logging via the Python logging system (no ANSI
    escape codes, no carriage returns).
    """
    try:
        pct = int(max(0, min(100, int(progress * 100))))
    except Exception:
        pct = 0

    # Build TPS suffix
    if tokens_per_sec is not None:
        tps_str = f" @ {tokens_per_sec:.1f} tok/s"
    else:
        tps_str = " @ --.- tok/s"

    return f"[slot:{slot_id} {model_name}] Processing {n_tokens}/{total_tokens} tokens ({pct}%){tps_str}"


# ---------------------------------------------------------------------------
# /llama/local/status
# ---------------------------------------------------------------------------

@router.get("/llama/local/status")
async def get_llama_local_status(request: Request):
    """Return a small JSON object describing local llama-server status.

    The endpoint is designed to be non-blocking even when the underlying
    llama-server is busy. ``query_llama_status()`` is wrapped with a short
    timeout so the endpoint itself remains responsive under load (target
    response time < 5 s).

    Fields returned::

        {"active_query": bool,
         "local_active_query": bool,
         "model_switch_in_progress": bool,
         "current_model": str | None,
         "llama_server_running": bool,
         "available_slots": int,
         "availability_unknown": bool,
         "total_slots": int,
         "slots": [{"slot_id": int, "is_processing": bool, "n_decoded": int | None,
                    "context_tokens": int | None, "owner_session_id": str | None,
                    "lease_state": str, "phase": str | None,
                    "prefill_eta_seconds": float | None}],
         "local_owner_session_id": str | None,
         "local_lease_hosts": dict[str, dict],
         "local_owner_lease_remaining_seconds": float | None,
         "local_idle_seconds": float | None,
         "local_last_activity_at": str | None,
         "local_last_activity_source": str | None,
         "prefill_eta_seconds": float | None,
         "prefill_eta_kind": str,
         "prefill_eta_assumed_cached_ratio": float,
         "prefill_eta_reference_tokens": int | None,
         "queue_eta_seconds": float | None,
         "prefill_budget_seconds": float | None,
         "prefill_queue_wait_budget_seconds": float | None,
         "prefill_admission_budget_seconds": float | None,
         "budget_priority": str | None,
         "deadline_capacity_tokens": int | None,
         "deadline_capacity_calibrated": bool,
         "capacity_hint": str,
         "local_route_available": bool,
         "local_route_reason": str | None,
         "local_route_cooldown_remaining_s": int | None,
         "slots_snapshot_source": str,
         "slots_snapshot_age_seconds": float | None,
         "slots_field_sources": dict,
         "slots_metrics_available": bool | None,
         "prefill_eta_stale": bool,
         "prefill_eta_age_seconds": float | None,
         "queue_eta_stale": bool,
         "queue_eta_age_seconds": float | None,
         "status_schema_version": int}

    ``local_lease_hosts`` (``status_schema_version: 10``,
    LP-0MX3VNP2G0011N3Z) is the additive **per-host lease map**: keyed by the
    resolved client IP (the explicit ``unknown`` bucket is a normal key) and
    covering the union of the local-dispatch and audit lease registries, so a
    host known to only one of them still appears. Each entry carries:

    * ``live_local_leases`` — a **live gauge**, never cumulative: the number
      of local dispatch leases that host holds *right now*, keyed per host on
      the dispatch record (not the credit);
    * ``leases_opened`` / ``leases_closed`` — process-lifetime cumulatives
      that only ever increase;
    * ``slot_seconds`` — cumulative local slot-seconds attributed to the host:
      the **lease wall-clock duration** (acquire → release / reap / teardown),
      the proxy's own occupancy accounting, not measured GPU time and not a
      prefill/decode split;
    * ``live_audit_leases`` — that host's live audit-tier leases.

    The cumulatives are **process-lifetime** and reset on proxy restart: the
    field is a live counter snapshot, never a durable time series (log-derived
    figures remain the durable record). The per-host identity holds at every
    instant: ``leases_opened == live_local_leases + leases_closed`` (every
    acquire counts once in ``leases_opened`` and resolves to either still-live
    or closed), so ``live_local_leases == 0`` means no dispatch is in flight
    for that host right now — not that the host has never served work. The
    cumulatives reconcile with the log: one ``lease_acquired`` line per
    ``lease_hosts.observe_start`` and one ``lease_released reason=<path>``
    line per ``lease_hosts.observe_release``, so per-host opened/closed can
    be recounted from the log and compared with this payload. Identity is
    header-first — the
    ``X-Forwarded-For`` / ``X-Real-IP`` value when a reverse proxy sets it,
    else the direct peer address — so attribution is trustworthy only behind a
    reverse proxy; that is the pre-existing ``_resolve_client_ip`` property,
    not a new trust boundary. An unresolvable identity, and any *new* host
    beyond ``server.local_lease_hosts_max`` (default 256), is attributed to the
    explicit ``unknown`` bucket, so cardinality stays bounded. The
    ``status_request`` log line carries ``local_lease_hosts_tracked`` (the
    number of hosts in the map) so an existing ``key=value`` parser keeps
    working without parsing the nested map.

    The read is in-process and non-awaiting (both registries are in memory), so
    it costs no extra upstream call. It is fail-open: an internal error in
    either source publishes an empty map (or the surviving half) rather than a
    5xx. Additive — no existing field is renamed, removed or re-typed, so a
    client that ignores it behaves exactly as before.

    ``slots_snapshot_source`` (``upstream`` | ``snapshot`` | ``ttl_cache`` |
    ``failure_backoff`` | ``none``) and ``slots_snapshot_age_seconds`` publish
    the provenance of the served ``/slots`` data — which read path produced it
    and how old the snapshot is — so a degraded poll's authoritative-path
    choice is visible in the payload itself (LP-0MW3ED73W007JYGI). They mirror
    the same-named ``status_request`` log fields and are additive.

    ``slots_field_sources`` (``status_schema_version: 9``,
    LP-0MW3ED6K5000RT5R) names the **authoritative path per occupancy field**
    and its age: one entry per field (``total_slots``, ``available_slots``,
    ``slots``) with ``source`` and ``age_seconds``. The policy is measured by
    LP-0MW3ED5IC000L82Z (`docs/dev/slots-busy-engine-measurement.md` §4.1):
    ``/props`` for slot geometry (sub-millisecond on the HTTP thread even while
    a long prefill blocks ``/slots`` for seconds), ``/health`` for liveness,
    ``/v1/models`` for cheap model state, and a bounded ``/slots`` read for the
    rich per-slot fields. ``total_slots`` therefore comes from the fresh
    ``/props`` read whenever ``/slots`` cannot answer (or served a fossil
    counts pair); ``available_slots`` and ``slots[]`` always come from the
    ``/slots`` read or the last-known detail snapshot. The same read publishes
    ``slots_metrics_available`` — the engine's ``endpoint_metrics`` capability.
    The measurement **rejected** ``/metrics`` (HTTP 501 on the deployed engine,
    aggregate-only on the scratch instance), so the proxy never queries it;
    ``None`` means the capability could not be read (never a fabricated
    ``false``).

    ``local_idle_seconds`` reports how long the local backend has been idle
    (LP-0MVGD9Z8Z0055Y5J) — the same monotonic signal the idle-aware routing
    override reads — with ``local_last_activity_at`` (wall clock) and
    ``local_last_activity_source`` (dispatch/chunk/finish/...).

    ``prefill_eta_seconds`` and ``queue_eta_seconds`` publish the calibrated
    prefill-ETA estimate (LP-0MVGDUV5E005UWBQ): the projected prefill cost of
    the reference prompt (the median recent dispatch size for the current
    model, else ``server.local_admission_guard_reference_tokens``) and the wait
    a *newcomer* would face (the prefills of the currently occupied slots plus
    its own). Dispatchers can pace themselves from these instead of
    discovering a contended 120 s wait. ``prefill_eta_calibrated`` reports
    whether the rolling calibration has enough samples; with too few samples
    the guard is inert and the wait behaviour is unchanged.

    **The ETAs are a routing signal, so a stale poll must not silently null
    them** (LP-0MW3ED6K5000RT5R AC5, ``status_schema_version: 9``). A fresh
    poll publishes the live estimate and remembers it; a poll whose served
    detail is stale republishes the *last measured* value with an explicit
    ``prefill_eta_stale`` / ``queue_eta_stale`` marker and its
    ``prefill_eta_age_seconds`` / ``queue_eta_age_seconds``. With no
    measurement ever recorded both stay ``null`` — never a fabricated ``0``
    and never a stale number without its marker. The measurement is keyed by
    model and reference prompt size because the value is a cache-cold bound for
    that reference prompt; ``prefill_budget_seconds`` (with its explicit alias
    ``prefill_queue_wait_budget_seconds``), ``prefill_admission_budget_seconds``
    and the deadline capacity are configuration/calibration constants and stay
    truthful either way.

    **Two budgets, not one** (``status_schema_version: 11``,
    LP-0MXAH59SM005A8LL). ``prefill_budget_seconds``
    — repeated by the alias ``prefill_queue_wait_budget_seconds`` — is the
    *queue-wait* budget a **default-priority** caller is paced against
    (``contention_queue_max_wait_seconds``); ``budget_priority`` names that
    priority (``default``), and a ``high`` priority session never queues, so
    its queue budget is ``0``. ``prefill_admission_budget_seconds`` is the
    *admission bound*: the projected wait at or above which the guard itself
    refuses (the prefill deadline, ``local_prefill_deadline_seconds``). It is
    priority-independent and is the number that governs a caller whose
    queue-wait comparison is inapplicable; for a queuing caller the tighter of
    the two is the effective bound. Both come from the same resolver the guard
    reads, so a config change moves the published numbers and the enforced
    thresholds together, and both are ``null`` (never a fabricated ``0``) when
    unresolvable.

    **``prefill_eta_seconds`` is a cache-cold reference-prompt bound, not a
    per-request estimate** (LP-0MVSD5RJW008F1IB AC2): it assumes *nothing* is
    served from the prompt cache. The semantics are published beside the value
    so no consumer has to infer them — ``prefill_eta_kind`` is
    ``"reference_cold_bound"``, ``prefill_eta_assumed_cached_ratio`` is
    ``0.0`` and ``prefill_eta_reference_tokens`` is the prompt size that was
    costed. A dispatcher that knows its own prompt size and cache state should
    price *that* request (the same per-request path the admission guard
    enforces) rather than read the reference bound as its own cost.

    ``available_slots`` and ``total_slots`` reflect the model-serving slot
    state reported by llama-server's ``/slots`` endpoint. When the server is
    not running or the query fails both default to 0. When the server is
    running but no model is loaded yet, the configured
    ``session_slot_pool_size`` is reported instead (fail-open, so
    orchestrators see available capacity during idle windows —
    LP-0MSI06HPB0043MV1), resolved through
    ``_configured_session_slot_pool`` so the fallback matches the
    ``--parallel`` launch value instead of advertising a larger pool than
    the engine serves (WL-0MX4TH1IZ002M5DU AC4).

    **``available_slots`` is derived from ``slots[]`` by construction**
    (LP-0MW1VDZIX0011D8M, ``status_schema_version: 6``): whenever a per-slot
    detail list is served it is ``count(slots[] where is_processing ==
    false)`` — never a separately counted field — so the summary can never
    contradict its own detail. An abandoned-but-processing slot therefore
    counts as *not available* (AC4). When no detail list is served the
    counts/pool fallback above applies (there is nothing to contradict).
    When the served detail came from the last-known cache (a fossil),
    ``available_slots`` is published as ``0`` and the additive
    ``availability_unknown: true`` flag says why: availability is **not**
    asserted from a stale list (AC3). ``total_slots`` is never smaller than
    the served ``slots[]`` length, so ``0 <= available_slots <= total_slots``.
    When only the *counts* pair came from the last-known cache while the
    detail snapshot is fresh (``slot_counts_stale: true`` with
    ``slots_detail_stale: false``), the cached counts are likewise never
    published as a positive ``available_slots``: they are withheld (``0`` plus
    ``availability_unknown: true``) so the payload cannot pair a fossil
    ``available_slots>0`` with a fresh-detail ``saturated`` /
    ``abandoned_busy`` hint (LP-0MVXSX0TZ00798KA; the 2026-10-30 06:01:20
    shape, where the cached counts said 1 of 2 free while the fresh detail
    showed both slots decoding). The fresh detail still drives
    ``capacity_hint`` and the served ``slots[]``.

    When llama-server is running with a model loaded but the ``/slots``
    query fails (e.g. HTTP 500 while the model reloads after a cheap-mode
    restart), the last known slot counts are served instead of 0/0
    (graceful degradation, LP-0MSVP7XJ6008QPKX), bounded by
    ``SLOT_COUNTS_STALE_AFTER_SECONDS`` (default 1h). ``slots_stale`` reports
    the **freshness of the snapshot the poll was served from**
    (LP-0MVVXGM54009TOXD, ``status_schema_version: 8``): it is ``true`` iff the
    published ``slots_snapshot_age_seconds`` exceeds the delivered ceiling
    ``slots_max_snapshot_age_seconds`` (``local_slots_max_snapshot_age_seconds``
    / ``LOCAL_SLOTS_MAX_SNAPSHOT_AGE_SECONDS``), and ``true`` whenever the
    poll cannot date a snapshot at all (nothing served, or no fetch stamp).
    It is no longer "served from cache": once the shared snapshot is served
    by design that condition held for almost every poll and said nothing
    about freshness. The two cache paths are still published separately:
    ``slot_counts_stale`` and ``slots_detail_stale`` (a phase was served from
    the last-known cache). Only the detail matters for the capacity *hint*: a
    cached ``is_processing``/``phase`` is a fossil of a past request, so a
    hint derived from it is reconciled with live proxy state (see
    ``capacity_hint`` below, LP-0MVKSXR4P001V0CM AC3). The counts pair feeds
    ``available_slots`` only when both reads are fresh; a cache-served counts
    pair is withheld (see above).

    ``slots`` carries the per-slot details (``slot_id``, ``is_processing``,
    ``n_decoded``) from llama-server's ``/slots`` endpoint so consumers such
    as herdr's downtime worker can track the SAME slots staying free across
    polls (LP-0MSORPUMX002LLIA). When the fresh per-slot query fails or
    returns nothing, the last-known per-slot detail cache is served instead
    so slot identity survives transient failures (LP-0MUFSVXID0039ZAQ); when
    that cache is also empty the field is an empty array. It is an empty
    array when llama-server is not running or no model is loaded yet — never
    a malformed payload. ``slots`` and the counts pair are derived from ONE
    shared ``/slots`` snapshot per poll (LP-0MVVXGLTM008ROJ9): the poll
    performs at most one bounded upstream fetch, bounded by the
    ``STATUS_QUERY_TIMEOUT`` window, and reuses the shared snapshot while it
    is within its freshness window. A fetch that outlives the budget keeps
    running in the background instead of extending the poll; the payload then
    serves the last-known snapshot (with its stale flags) and later polls pick
    the fetch's result up from the coalesced cache.

    Abandoned work (LP-0MVRMI5HK00558TB AC1, ``status_schema_version: 4``):
    a local dispatch the proxy has given up on (prefill deadline, session
    eviction, no-progress watchdog, client disconnect) is recorded in-process
    with its slot identity, so a slot llama-server has not released yet is
    annotated instead of counted as live work. Each slot carries ``abandoned``
    (bool), ``abandonment_reason`` and ``abandoned_session_id`` (both ``None``
    when the slot is not abandoned), ``abandoned_at_seconds_ago`` and
    ``abandoned_scope`` (``"slot"`` | ``"endpoint"`` | ``None`` — which
    registry entry produced the annotation: LP-0MVUVHB1V006HA5I); the
    top-level payload carries ``local_abandoned_slots`` (count of annotated
    slots). ``capacity_hint`` gains the additive value ``abandoned_busy`` —
    occupied only by abandoned work — so ``saturated`` keeps meaning live,
    proxy-owned decode work; a genuinely busy GPU is never reported ``idle``.
    A draining slot the proxy abandoned without a usable slot identity is
    annotated from the endpoint-wide entry (``abandoned_scope="endpoint"``)
    only while no lease or live dispatch record owns it, and the entry is
    dropped as soon as a fresh ``/slots`` snapshot reports the slot (or the
    whole endpoint) free. Consumers must treat any unrecognised hint value
    (this one included) as busy, never as idle.

    Local-route availability (LP-0MVWFKIKJ005XHAY, ``status_schema_version: 5``):
    every capacity field above describes the *engine*; ``local_route_available``
    describes the *route*. It is ``false`` when the local provider entry would
    currently be refused by chain resolution — ``local_route_reason`` names why
    with a canonical ``LOCAL_FALLBACK_REASON_TOKENS`` member
    (``local_provider_cooldown`` | ``outside_available_window``) and
    ``local_route_cooldown_remaining_s`` gives the seconds until the route is
    usable again (the shortest active arm). The local entries considered are
    the ones serving the reported local model (``current_model``), so the
    embed route and the chat route never decide each other's availability; one
    eligible entry is enough (a multi-backend model with an armed sibling is
    still available). With nothing armed the three fields read ``true`` /
    ``null`` / ``null`` (never a fabricated ``0``), and the payload stays
    well-formed when no local entry is configured or llama-server state is
    unavailable. The split matters because the two disagree exactly when it
    hurts: on 2026-10-31 the entry was quarantined (100 % of local attempts
    refused) while this endpoint still reported ``available_slots: 2`` and
    ``capacity_hint: idle``, and a dispatcher reading only slot counts launched
    work into the poisoned route. The fields are **read-only**: they are built
    from the in-process armed state at request time and the routing decision
    never reads them, so there is no behaviour change and no new poll.

    Per-slot capacity (LP-0MVGDUVGE0024YAI, ``status_schema_version: 3``):
    each slot also carries ``owner_session_id`` and ``lease_state``
    (``generating`` | ``idle_leased`` | ``free``) so a dispatcher can tell a
    slot that is actually working from one that is merely reserved-but-idle
    (the case behind 2,633 of 2,641 local dispatch denials while local decoded
    29.3 % of wall clock). ``phase`` (``prefill`` | ``decode`` | ``null``) is
    inferred proxy-side from ``is_processing``/``n_decoded`` (AC5);
    ``context_tokens`` is the slot's prompt progress when the build reports it
    and ``prefill_eta_seconds`` is the shared calibrated prefill cost for it
    (null when not computable). ``lease_state`` is never ``free`` while a
    prefill or decode is in flight.

    The top level publishes the same calibration's ``prefill_budget_seconds``
    (the queue-wait budget a default-priority caller is paced against, beside
    the guard's own ``prefill_admission_budget_seconds`` refusal bound) and a
    ``capacity_hint`` summarising
    the pool, evaluated in order: ``idle`` when a slot is free or every
    occupied slot is ``idle_leased``; ``prefill_bound`` when nothing is free
    and at least one slot is prefilling; ``saturated`` when nothing is free
    and every occupied slot is decoding. All new fields are additive — a
    client that ignores them behaves exactly as before (AC1), and the ETA
    fields are ``null`` (never stale numbers) when the slot detail is stale
    (AC7).

    When the served slot detail is stale, ``capacity_hint`` is reconciled
    with live state (LP-0MVKSXR4P001V0CM AC1/AC3, revised by
    LP-0MW1VDZIX0011D8M): with no in-flight local request (counted from
    active dispatch records in ``local_in_flight_requests``) the verdict is
    ``unknown`` — the fossil proves neither availability nor saturation, and
    the earlier ``idle`` reconciliation is what let ``available_slots: 2``
    sit beside two ``is_processing: true`` slots. ``available_slots`` is
    published as ``0`` with ``availability_unknown: true`` in that case.
    In-flight work with fresh chunk activity within
    ``STALE_DECODE_EVIDENCE_MAX_IDLE_SECONDS`` keeps ``saturated``; any other
    in-flight work is reported ``prefill_bound``, never ``saturated``.

    ``local_idle_seconds`` is held at ``0`` while any slot reports
    ``is_processing: true`` (LP-0MW1VDZIX0011D8M AC4): a processing slot
    means the backend is demonstrably not idle, so the published idle age
    must not climb beside it. The monotonic signal the routing override reads
    is unchanged — this clamp is read-only observability.

    ``local_active_query`` reports whether local model work is genuinely in
    flight, derived from active dispatch records rather than the
    ``local_active_queries`` counter, so retained post-stream leases and a
    leaked counter do not make it true (LP-0MVKSXR4P001V0CM AC1). Remote
    provider streams (e.g. opencode-go → deepseek-v4-flash) never make it
    true. Local activity is a subset of all activity, so
    ``local_active_query=true`` implies ``active_query=true``
    (LP-0MSL2ZLLS009RVKR).

    Timeout is configurable via the ``STATUS_QUERY_TIMEOUT`` env var
    (seconds, default 1.0). That budget is **justified by measurement**, not
    taste (LP-0MW3ED6K5000RT5R): ``/slots`` answers in ~31–124 ms under decode
    but blocks for the whole duration of a long prefill (10 of 11 reads > 1 s),
    so 1 s is ample for the healthy case and deliberately *not* raised to cover
    a prefill — a budget that long would serialise every 1 s status poller
    behind it. The counts pair and the per-slot detail share **one** bounded
    fetch per poll (TTL-cached, single-flight coalesced; a fetch that outlives
    the budget keeps running for later polls), and the cheap ``/props`` geometry
    read is bounded at 0.25 s (measured p95 0.6 ms) with a 5 s TTL, so the
    documented worst case is 1.25 s per poll. A prefill-blocked poll serves the
    last-known snapshot with explicit staleness instead of blocking.

    The three freshness fields are independent under this policy:
    ``slot_counts_stale`` means the counts pair was cache-served (geometry may
    still be truthful from ``/props``), ``slots_detail_stale`` means the served
    ``slots[]`` came from the last-known detail cache (the expected state
    during a long prefill), and ``slots_stale`` is **age-derived** — true only
    when the snapshot is undatable or past ``slots_max_snapshot_age_seconds``,
    never merely because a value was cache-served. The full degradation
    contract, with the authoritative source per payload field, is in
    ``proxy/docs/routing.md`` → *Occupancy read policy under a busy engine*.

    Each call is logged with a ``status_request`` structured message that
    includes the client IP (with source: header vs direct), the client source
    port (direct connections only; ``unknown`` for reverse-proxy header
    paths), a stable ``client_id`` from the session headers when present
    (``x-session-id`` → ``session_id`` → ``x-client-request-id``; omitted
    when none are sent), the response fields and request latency (ms). The
    client IP resolves via X-Forwarded-For / X-Real-IP headers when present
    (reverse-proxy safe), falling back to the direct connection address.
    """
    import os  # Local import for config access

    _start = time.monotonic()

    # -- query_llama_status with timeout (non-blocking guarantee) ---------
    srv = _srv()
    # ``STATUS_QUERY_TIMEOUT`` bounds the one shared ``/slots`` fetch per poll.
    # The 1.0 s default is measured, not arbitrary (LP-0MW3ED5IC000L82Z,
    # ``docs/dev/slots-busy-engine-measurement.md`` §4.2): ``/slots`` answers in
    # ~31-124 ms under decode, so 1 s is ample, while a long prefill blocks it
    # for seconds (10 of 11 reads > 1 s) — a budget raised to cover a prefill
    # would serialise every 1 s status poller behind it. Exceeding the budget
    # degrades to the last-known snapshot with explicit staleness, never a
    # block. Authoritative source per occupancy field (published per poll in
    # ``slots_field_sources``): ``/props`` for ``total_slots`` geometry,
    # ``/health`` for liveness, ``/v1/models`` for cheap model state, and this
    # bounded ``/slots`` read for ``available_slots`` / ``slots[]``;
    # ``/metrics`` is never queried (rejected by the measurement). Contract:
    # ``proxy/docs/routing.md`` → *Occupancy read policy under a busy engine*.
    timeout = float(
        os.environ.get(
            "STATUS_QUERY_TIMEOUT", str(STATUS_QUERY_TIMEOUT_DEFAULT_SECONDS)
        )
    )
    _status_query_t0 = time.monotonic()
    try:
        status = await asyncio.wait_for(srv.query_llama_status(), timeout=timeout)
    except (TimeoutError, Exception):
        status = {"llama_server_running": False, "n_ctx": None, "kv_cache_tokens": None, "router_mode": False}
    status_query_ms = int((time.monotonic() - _status_query_t0) * 1000)

    llama_running = bool(status.get("llama_server_running", False))

    # -- model_switch_in_progress (thread-safe read of refcount) ----------
    switch_in_progress = False
    try:
        if hasattr(srv, "model_switch_refcount"):
            with srv.model_switch_refcount_lock:  # type: ignore[arg-type]
                refcount = srv.model_switch_refcount
            switch_in_progress = refcount > 0
    except Exception:
        switch_in_progress = False

    # -- secondary indicators ---------------------------------------------
    if not switch_in_progress:
        try:
            switch_in_progress = srv.model_switch_lock.locked() if srv.model_switch_lock is not None else False
        except Exception:
            pass

    if not switch_in_progress:
        try:
            switch_in_progress = bool(srv.background_loads)
        except Exception:
            pass

    cm = srv.current_model if llama_running else None

    # -- active queries (non-blocking snapshot) ---------------------------
    active = False
    try:
        async with srv.active_queries_lock:
            active = srv.active_queries > 0
    except Exception:
        active = False

    # -- local active queries: sampled AFTER the /slots query --------------
    # The global counter above also counts remote provider streams, so herdr
    # dispatch needs a local-only signal. local_active_query=true implies
    # active_query=true (local activity is a subset of all activity).
    #
    # LP-0MVKSXR4P001V0CM AC1: derive the answer from the live dispatch
    # records (a request is in flight only while its record is ``active``),
    # not from ``local_active_queries``, whose retained post-stream leases no
    # longer correspond to work. The counter remains the legacy fallback when
    # the server has no dispatch-record registry at all.
    #
    # LP-0MVZ3V8UR003KCSZ: this record-registry read is taken *after* the
    # /slots query (see the consolidated live-work block below), never here,
    # so the payload cannot pair fresh busy slot detail with an attribution
    # snapshot taken before a dispatch admitted during a multi-second poll.

    # -- slots query (lightweight, short timeout) -------------------------
    available_slots = 0
    total_slots = 0
    slots: list[dict] = []
    # ``counts_stale`` / ``detail_stale`` track the two independent /slots
    # fallbacks separately: the counts cache (LP-0MSVP7XJ6008QPKX) and the
    # per-slot detail cache (LP-0MUFSVXID0039ZAQ). Only ``detail_stale``
    # matters for capacity: ``is_processing``/``phase`` from a cached
    # snapshot are a fossil of a past request, so a hint derived from them
    # must be reconciled with live proxy state (LP-0MVKSXR4P001V0CM AC3).
    counts_stale = False
    detail_stale = False
    # A definitive "the model is not loaded" answer from llama-server's router
    # (HTTP 400/404, or a resolver skip). That is fresh, live evidence — not a
    # missing snapshot — so it must never be reported stale
    # (LP-0MVVXGM54009TOXD AC1).
    model_absent = False
    # Per-phase read-path instrumentation (LP-0MVVXGHT1001I5YX): each phase's
    # elapsed time and provenance are published additively on the status_request
    # line so a stale (> budget) poll can be attributed to a phase instead of
    # inferred from an aggregate latency. ``None`` means the phase was never
    # attempted (llama-server down / no model / exception before it started),
    # 0 upstream calls means the poll was served from a cache.
    slots_counts_ms: int | None = None
    slots_detail_ms: int | None = None
    slots_upstream_calls = 0
    slots_snapshot_source = "none"
    slots_snapshot_age_seconds: float | None = None
    counts_provenance: dict = {}
    detail_provenance: dict = {}
    # Cheap geometry read (/props, LP-0MW3ED6K5000RT5R): the authoritative
    # slot **geometry** source when /slots cannot answer, and the capability
    # advertisement (`endpoint_metrics`) the rejected /metrics path would need.
    props_geometry = None
    props_used_for_geometry = False
    # Fresh-read outcomes (``{"status", "reason"}``), initialised here so the
    # snapshot-age derivation below can tell a read that produced a payload
    # (even an empty one) from one that produced nothing.
    counts_outcome: dict = {}
    detail_outcome: dict = {}
    # Enumerated reason contributed by the shared /slots target resolver
    # (LP-0MW1VVIPG008896N): ``child_port_undiscovered`` when router mode had
    # to fall back to the router port, ``router_model_missing`` when model-id
    # resolution fell through to its last resort. ``None`` when the resolver
    # found a usable target.
    slots_resolver_reason: str | None = None
    if llama_running:
        try:
            server_cfg = srv.config.get("server", {}) if isinstance(srv.config, dict) else {}
        except Exception:
            server_cfg = {}
        if cm:
            try:
                llama_port = int(server_cfg.get("llama_server_port", 8080) or 8080)
                # LP-0MVP7525P008RXMF AC2: route every proxy-initiated /slots
                # query through the single shared resolver, which prefers the
                # discovered model-child port over this router port (the
                # router serializes /slots?model=... behind the busy child —
                # 5-7s vs 0.17s direct — and converts a cancelled proxied poll
                # into an HTTP 500). LP-0MTP1FQXH004JYEF: pass current_model so
                # the lookup filters to the Qwen child, not the first spawn
                # line (mxbai-embed).
                # LP-0MVWBXEAI008YZ7B AC3: when the resolver reports a skip
                # ((None, None)) the model is definitively not loaded — /slots
                # would answer the same definitive 400 the ``model_absent``
                # path below already handles (fail-open on the configured
                # pool, no resurrected fossil counts), so the query is
                # skipped entirely (no router request, no counts/detail
                # fetch) and the response reports pool capacity truthfully.
                from proxy.router_helpers import _resolve_local_slots_target

                (
                    _resolved_endpoint,
                    llama_port,
                ) = _resolve_local_slots_target(
                    srv, model=cm, router_port=llama_port
                )
                # The resolver's router-port fallback in router mode is its own
                # diagnosable condition (the child port could not be
                # discovered), so it is published as an enumerated reason rather
                # than collapsing into a generic query error
                # (LP-0MW1VVIPG008896N).
                try:
                    _router_mode = bool(
                        (srv.config.get("server", {}) or {}).get(
                            "llama_router_mode", False
                        )
                    )
                except Exception:
                    _router_mode = False
                _configured_router_port = int(
                    (srv.config.get("server", {}) or {}).get(
                        "llama_server_port", 8080
                    )
                    or 8080
                )
                if (
                    llama_port is not None
                    and _router_mode
                    and not _resolved_endpoint
                    and llama_port == _configured_router_port
                ):
                    slots_resolver_reason = (
                        SLOTS_STALE_REASON_CHILD_PORT_UNDISCOVERED
                    )
                # A `last_resort` model id means the proxy could not determine
                # which model to ask about at all — the 2026-11-04 failure
                # mode. It cannot verify the slot surface from live evidence,
                # so the surface is stale whatever the fetch returns
                # (LP-0MW1VVIPG008896N).
                try:
                    from proxy.router_helpers import resolve_local_model_id

                    _, _model_source = resolve_local_model_id(srv, model=cm)
                except Exception:
                    _model_source = None
                if _model_source == "last_resort":
                    slots_resolver_reason = SLOTS_STALE_REASON_ROUTER_MODEL_MISSING
                # LP-0MVVXGLTM008ROJ9: one poll, one shared /slots snapshot.
                # The counts and detail reads below are grouped so the second
                # one reuses the first's payload instead of performing its own
                # fetch; ``budget_seconds`` bounds each wait by the poll's
                # ``STATUS_QUERY_TIMEOUT`` budget, and a fetch that outlives it
                # keeps running in the background rather than extending the
                # poll (the refresher's own fetch serves later polls).
                with slots_read_scope(budget_seconds=timeout):
                    if llama_port is None:
                        total_slots = 0
                        available_slots = 0
                        model_absent = True
                        detail = []
                        slots_counts_ms = 0
                        slots_detail_ms = 0
                        counts_provenance = {}
                        detail_provenance = {}
                    else:
                        client = srv._http_client if srv._http_client else httpx.AsyncClient(timeout=5.0)
                        from proxy.observability import (
                            _last_slot_details_cache,
                            _query_slots,
                            _query_slots_detail,
                            last_known_slot_counts,
                            slots_failure_is_definitive_model_absent,
                        )
                        # The outcome of the fresh counts query (status + reason) lets
                        # the handler tell a definitive "this model is not loaded"
                        # (HTTP 400/404 from llama-server's router) from a transient
                        # failure, so a fossil cache snapshot is never served as
                        # current capacity (LP-0MVKSXR4P001V0CM AC3).
                        counts_outcome: dict = {}
                        counts_provenance: dict = {}
                        _counts_t0 = time.monotonic()
                        available_slots, total_slots = await _query_slots(
                            client,
                            llama_port,
                            timeout=timeout,
                            model=cm,
                            status_out=counts_outcome,
                            provenance_out=counts_provenance,
                        )
                        slots_counts_ms = int((time.monotonic() - _counts_t0) * 1000)
                        model_absent = slots_failure_is_definitive_model_absent(
                            counts_outcome
                        )
                    # Graceful degradation (LP-0MSVP7XJ6008QPKX): a /slots failure
                    # (e.g. HTTP 500 during a model reload after cheap-mode restart)
                    # previously surfaced as total_slots=0, fail-closing the herdr
                    # downtime worker. Serve the last known counts when fresh, and
                    # flag the degraded state so monitoring sees it.
                    if total_slots == 0:
                        if model_absent:
                            # Definitive: the idle model instance is not loaded
                            # (llama-server's router unloads idle models). That is
                            # a fresh, truthful "no slots yet", not staleness:
                            # fail open on the configured pool — the first
                            # dispatched job loads the model (LP-0MSI06HPB0043MV1)
                            # — and do not resurrect cached occupancy.
                            total_slots = _configured_session_slot_pool(server_cfg)
                            available_slots = total_slots
                        else:
                            last_known = last_known_slot_counts()
                            if last_known is not None:
                                available_slots, total_slots = last_known
                                counts_stale = True
                    # Per-slot details (LP-0MSORPUMX002LLIA): best-effort, empty
                    # list on any failure (helper catches HTTP/connect/timeout
                    # errors internally; the handler guard keeps the response
                    # well-formed even on unexpected exceptions). LP-0MVVXGLTM008ROJ9:
                    # the read reuses the counts phase's shared snapshot, so it
                    # cannot issue a second upstream fetch; a shared fetch still
                    # in flight is left to complete for later polls.
                    detail_provenance: dict = {}
                    detail_outcome: dict = {}
                    _detail_t0 = time.monotonic()
                    try:
                        detail = await _query_slots_detail(
                            llama_port, timeout=timeout, model=cm,
                            provenance_out=detail_provenance,
                            status_out=detail_outcome,
                        )
                    except Exception:
                        detail = None
                    slots_detail_ms = int((time.monotonic() - _detail_t0) * 1000)
                    # LP-0MW3ED73W007JYGI: a detail-phase failure on the status
                    # path is recorded in ``llama_slots_query_failures_total`` with
                    # its reason (``timeout`` / ``http_<code>`` / …), so the
                    # measured ~36 % failure rate is visible in the metrics
                    # surface instead of only a debug log. Only the status path
                    # opts in (via ``status_out``); the counts phase records its
                    # own outcome in ``_query_slots`` and the general caller-tagged
                    # call-site instrumentation remains LP-0MVTDMXXH005D5D5's.
                    # LP-0MVVXGLTM008ROJ9: a shared read (``shared_read``) reused
                    # the counts phase's attempt, whose failure the counts phase
                    # already recorded — recording it again would double-count
                    # one upstream failure.
                    _detail_failure_reason = (
                        detail_outcome.get("reason")
                        if isinstance(detail_outcome, dict)
                        else None
                    )
                    if _detail_failure_reason and not (
                        isinstance(detail_outcome, dict)
                        and detail_outcome.get("shared_read")
                    ):
                        from proxy.observability import _record_slots_query_failure

                        _record_slots_query_failure(_detail_failure_reason)
                    if isinstance(detail, list) and detail:
                        slots = detail
                    else:
                        # Graceful degradation for per-slot detail
                        # (LP-0MUFSVXID0039ZAQ): the fresh query failed or
                        # returned nothing, so serve the last-known per-slot
                        # detail (updated by _periodic_broadcast_loop() and the
                        # SSE handlers) instead of blanking slot identity. Mirrors
                        # the counts fallback above; when the cache is empty the
                        # payload stays a well-formed empty array (AC3).
                        cached_detail = _last_slot_details_cache
                        if cached_detail and not model_absent:
                            slots = list(cached_detail)
                            detail_stale = True
                    # Cheap geometry (/props) — LP-0MW3ED6K5000RT5R AC2/AC3.
                    # The LP-0MW3ED5IC000L82Z measurement (verdict §4.1) chose
                    # `/props` as the authoritative geometry source: it answers
                    # on llama.cpp's HTTP thread in 0.2-0.9 ms even while a long
                    # prefill blocks `/slots` for seconds, and it advertises
                    # `endpoint_metrics` / `endpoint_slots` / `is_sleeping`.
                    # Read AFTER the bounded `/slots` wait so a healthy poll
                    # pays only the TTL-cached (5 s) sub-ms read; bounded at
                    # 0.25 s and single-flight coalesced, so the documented
                    # worst case is 1.0 s (`/slots`) + 0.25 s = 1.25 s. It is
                    # never allowed to raise: a failing engine degrades to the
                    # existing last-known-counts fallback (no new failure mode),
                    # and `/metrics` is never queried (the measurement rejected
                    # it — HTTP 501 on the deployed engine, aggregate-only).
                    try:
                        from proxy.observability import (
                            PROPS_GEOMETRY_TIMEOUT_SECONDS,
                            read_props_geometry,
                        )

                        props_geometry = await read_props_geometry(
                            llama_port,
                            client=client,
                            timeout=min(timeout, PROPS_GEOMETRY_TIMEOUT_SECONDS),
                        )
                    except Exception:
                        props_geometry = None
                    # Geometry precedence: a `/slots` answer is used as-is
                    # (same engine, and it keeps `total_slots >= len(slots[])`);
                    # when `/slots` could not answer — or the counts pair came
                    # from the last-known cache — the fresh `/props` geometry
                    # wins over the fossil pair and over the configured pool
                    # size (`session_slot_pool_size` is not this engine's
                    # geometry). No usable `/props` keeps the old fallback.
                    if (
                        props_geometry is not None
                        and isinstance(props_geometry.total_slots, int)
                        and props_geometry.total_slots > 0
                        and (total_slots == 0 or counts_stale or detail_stale)
                    ):
                        total_slots = int(props_geometry.total_slots)
                        props_used_for_geometry = True
            except Exception:
                # slots query is best-effort; default to 0 on failure
                pass
        else:
            # Fail-open (LP-0MSI06HPB0043MV1): server is up but no model is
            # loaded yet (e.g. right after restart while preload runs).
            # Querying /slots without ?model= yields HTTP 400 -> 0/0, which
            # wedges orchestrators (Herdr downtime worker) into "no capacity".
            # Report the configured pool size instead; all slots are idle.
            # The first dispatched job triggers ensure_model_loaded().
            total_slots = _configured_session_slot_pool(server_cfg)
            available_slots = total_slots

    # -- per-phase read-path attribution (LP-0MVVXGHT1001I5YX) ------------
    # Aggregate the per-phase provenance into the three additive fields on
    # the status_request line so a stale (> budget) poll can be attributed to
    # a phase and a cache path (parent AC1). ``slots_upstream_calls`` counts
    # every upstream ``/slots`` fetch this poll caused — **at most one** since
    # LP-0MVVXGLTM008ROJ9: the detail phase reuses the counts phase's shared
    # snapshot instead of fetching its own payload. ``slots_snapshot_source``
    # labels where the served snapshot came from and
    # ``slots_snapshot_age_seconds`` its age.
    slots_upstream_calls = int(
        counts_provenance.get("upstream_calls", 0)
        if isinstance(counts_provenance, dict)
        else 0
    ) + int(
        detail_provenance.get("upstream_calls", 0)
        if isinstance(detail_provenance, dict)
        else 0
    )
    # Read-path facts needed both by the derivation below and by the AC3 guard
    # that follows it: what each phase recorded (a failure sets ``reason``) and
    # whether this poll was served a payload at all.
    _counts_out = counts_outcome if isinstance(counts_outcome, dict) else {}
    _detail_out = detail_outcome if isinstance(detail_outcome, dict) else {}
    _counts_prov = counts_provenance if isinstance(counts_provenance, dict) else {}
    _detail_prov = detail_provenance if isinstance(detail_provenance, dict) else {}
    _read_failed = bool(_counts_out.get("reason") or _detail_out.get("reason"))
    _served_a_payload = (
        bool(slots)
        or counts_stale
        or detail_stale
        or model_absent
        # A cache hit serves a dated payload even when that payload is a
        # failure (``failure_backoff``) or an unexpired older result
        # (``ttl_cache``): the age is real, so it is not a missing snapshot.
        or _counts_prov.get("source") in ("ttl_cache", "failure_backoff")
        or _detail_prov.get("source") in ("ttl_cache", "failure_backoff")
    )
    if detail_stale or counts_stale:
        # Served the last-known snapshot (graceful degradation): label it a
        # snapshot, not a cache hit, and age it from the snapshot's own fetch
        # stamp (LP-0MVECWYWK000U3E1 — never re-stamped as fresh).
        slots_snapshot_source = "snapshot"
        if counts_stale:
            from proxy.observability import last_known_slot_counts_stamp

            slots_snapshot_age_seconds = _snapshot_age_seconds(
                last_known_slot_counts_stamp()
            )
        else:
            try:
                from proxy.observability import _last_slot_details_at

                slots_snapshot_age_seconds = _snapshot_age_seconds(
                    _last_slot_details_at
                )
            except Exception:
                slots_snapshot_age_seconds = None
    elif slots_upstream_calls:
        slots_snapshot_source = "upstream"
        slots_snapshot_age_seconds = _snapshot_age_seconds(
            _provenance_fetched_at(
                counts_provenance
                if isinstance(counts_provenance, dict)
                else {},
                detail_provenance
                if isinstance(detail_provenance, dict)
                else {},
            )
        )
    else:
        # No upstream fetch this poll: label the path that served the payload.
        for _prov, _out in (
            (_counts_prov, _counts_out),
            (_detail_prov, _detail_out),
        ):
            _src = _prov.get("source")
            if _src in ("failure_backoff", "ttl_cache"):
                slots_snapshot_source = _src
                slots_snapshot_age_seconds = _snapshot_age_seconds(
                    _prov.get("fetched_at")
                )
                break
            # LP-0MWSD6CEE0068T19 (parent LP-0MWRXFO0I005UBVM): this poll did
            # not fetch, but it JOINED a shared fetch that landed a payload —
            # ``source="upstream"`` with ``upstream_calls=0`` and the *leader's*
            # landing stamp. Its payload is that fetch's payload, so its age is
            # that stamp's age: leader and joiner publish one age for one
            # payload, and the age is never re-derived from this poll's own
            # receive time, so a fossil cannot be re-stamped fresh. A shared
            # fetch that landed a *failure* recorded a ``reason``: it served
            # nothing, so it stays unlabelled (``none`` / ``None``) for the AC3
            # guard below.
            if (
                _src == "upstream"
                and _prov.get("fetched_at") is not None
                and not _out.get("reason")
            ):
                slots_snapshot_source = "upstream"
                slots_snapshot_age_seconds = _snapshot_age_seconds(
                    _prov.get("fetched_at")
                )
                break

    # AC3 (LP-0MVVXGM54009TOXD): the published age describes the payload this
    # poll was served from, so it must come from a fetch that produced one (or
    # from the cache stamp of a snapshot that was actually served). A read that
    # failed and served nothing — no fresh payload, no cache, no definitive
    # model-absent answer — produced no snapshot at all: publishing its attempt
    # stamp as an age would make an empty surface look datable, and the
    # age-derived ``slots_stale`` would then call a poll with no evidence
    # fresh. Leaving the age ``None`` reports it as a missing snapshot instead.
    if _read_failed and not _served_a_payload:
        slots_snapshot_age_seconds = None

    # -- snapshot age ceiling (LP-0MW1VVKPF001ZAV5) --------------------------
    # The 2026-11-04 defect: ``slots_snapshot_age_seconds`` was published
    # (29825.67) but never enforced, so an 8 h 17 m-old snapshot was served
    # indefinitely *and* availability was claimed from it
    # (``available_slots=2 capacity_hint=idle``). Past the configured ceiling a
    # stale snapshot is no longer presented as a live slot list: the slots are
    # withheld, availability is not claimed from the fossil, and the reason is
    # the explicit ``snapshot_too_old``. Recovery is automatic — the next
    # successful ``/slots?model=…`` poll restores a fresh surface, with no
    # restart.
    slots_max_snapshot_age_seconds = None
    slots_snapshot_too_old = False
    slots_snapshot_age_exceeded = False
    try:
        from proxy.observability import (
            local_slots_max_snapshot_age_seconds,
        )
        from proxy.observability import (
            slots_snapshot_too_old as _snapshot_too_old,
        )

        slots_max_snapshot_age_seconds = local_slots_max_snapshot_age_seconds(
            srv.config if isinstance(getattr(srv, "config", None), dict) else {}
        )
        # ``slots_snapshot_age_exceeded`` is the age-only judgement, used for
        # the published ``slots_stale`` derivation and its reason. Withholding
        # the list stays gated on the cache-served path
        # (``slots_snapshot_too_old``, unchanged), so the availability
        # safeguards of LP-0MW1VVKPF001ZAV5 keep their exact scope.
        slots_snapshot_age_exceeded = _snapshot_too_old(
            slots_snapshot_age_seconds, slots_max_snapshot_age_seconds
        )
        if slots_snapshot_source == "snapshot":
            slots_snapshot_too_old = slots_snapshot_age_exceeded
    except Exception:
        # Fail-open: a ceiling-resolution fault must not break the endpoint,
        # and must not withhold a snapshot on a guess.
        slots_snapshot_too_old = False
    if slots_snapshot_too_old:
        slots = []
        detail_stale = True
        available_slots = 0
        total_slots = 0
        # Geometry is not the snapshot: the engine's configured slot count is
        # still a fact even when the over-age detail is withheld. Re-derive it
        # from the fresh `/props` read instead of publishing 0 (a pool with no
        # slots) for an engine that has them.
        if (
            props_geometry is not None
            and isinstance(props_geometry.total_slots, int)
            and props_geometry.total_slots > 0
        ):
            total_slots = int(props_geometry.total_slots)
            props_used_for_geometry = True

    # -- authoritative path per payload field (LP-0MW3ED6K5000RT5R AC2) -----
    # ``slots_snapshot_source`` / ``slots_snapshot_age_seconds`` keep describing
    # the served ``/slots`` snapshot itself — their meaning is unchanged (AC4).
    # This additive map names the authoritative read path behind each occupancy
    # field and how old that evidence is, so a degraded poll is self-explaining:
    # `total_slots` is `/props` geometry whenever `/slots` could not answer,
    # and `available_slots` / `slots[]` are always the bounded `/slots` read
    # (or the last-known detail snapshot, labelled `snapshot`).
    _counts_src = _counts_prov.get("source")
    _detail_src = _detail_prov.get("source")
    if props_used_for_geometry and props_geometry is not None:
        _total_source = "props"
        _total_age = _snapshot_age_seconds(props_geometry.fetched_at)
    elif model_absent:
        # The configured pool size is the fallback for an unloaded model, not
        # an engine measurement.
        _total_source, _total_age = "config", None
    elif counts_stale:
        # The counts pair came from the last-known cache even if this poll's
        # attempt reached upstream and failed; the cache is what served the
        # number (unless /props replaced it, handled above).
        from proxy.observability import last_known_slot_counts_stamp

        _total_source = "counts_cache"
        _total_age = _snapshot_age_seconds(last_known_slot_counts_stamp())
    elif _counts_src in ("upstream", "ttl_cache", "failure_backoff") and not (
        _counts_out.get("reason")
    ):
        # Only a read that actually produced the counts pair is authoritative
        # for geometry; a failed/backed-off attempt records ``source=upstream``
        # with a stamp but served nothing, so it must not be labelled.
        _total_source = _counts_src
        _total_age = _snapshot_age_seconds(_counts_prov.get("fetched_at"))
    elif total_slots > 0:
        _total_source, _total_age = "slots", None
    else:
        _total_source, _total_age = "none", None
    if detail_stale:
        _detail_field_source = "snapshot"
        _detail_field_age = slots_snapshot_age_seconds
    elif _detail_src in ("upstream", "ttl_cache", "failure_backoff"):
        _detail_field_source = _detail_src
        _detail_field_age = _snapshot_age_seconds(_detail_prov.get("fetched_at"))
    elif slots:
        _detail_field_source, _detail_field_age = "slots", None
    else:
        _detail_field_source, _detail_field_age = "none", None
    slots_field_sources = {
        "total_slots": {"source": _total_source, "age_seconds": _total_age},
        "available_slots": {
            "source": _detail_field_source,
            "age_seconds": _detail_field_age,
        },
        "slots": {
            "source": _detail_field_source,
            "age_seconds": _detail_field_age,
        },
    }
    # Capability advertisement from the same cheap read: `/metrics` is the path
    # the LP-0MW3ED5IC000L82Z measurement REJECTED (`endpoint_metrics=false` on
    # the deployed engine), so the proxy never queries it. Publishing the flag
    # makes that policy decision visible; ``None`` means the read failed, not
    # that the capability is absent (never a fabricated ``false``).
    slots_metrics_available = (
        props_geometry.endpoint_metrics if props_geometry is not None else None
    )

    # -- per-slot capacity annotation (LP-0MVGDUVGE0024YAI) -----------------
    # Add owner_session_id / lease_state / phase / context_tokens /
    # prefill_eta_seconds to each slot so a dispatcher can distinguish a slot
    # that is *generating* from one that is merely *leased but idle* (the
    # reserved-but-idle false-busy case) and can read the shared calibrated
    # prefill ETA. ``slots_stale`` nulls the per-slot ETA: a cached /slots
    # snapshot must never be presented with a fresh-looking number (AC7).
    try:
        from proxy.observability import (
            annotate_slots_for_status,
        )

        slots = annotate_slots_for_status(
            slots,
            srv,
            cm,
            srv.config if isinstance(getattr(srv, "config", None), dict) else {},
            stale=detail_stale,
        )
    except Exception:
        # Annotation is best-effort; the base slot fields remain valid.
        pass

    # -- derive availability from the served detail (LP-0MW1VDZIX0011D8M) ---
    # The summary must never contradict its own ``slots[]``. ``available_slots``
    # was historically read from a separate counts counter (a different
    # ``/slots`` read) and reconciled independently, which is how a payload
    # could assert ``available_slots: 2`` while both listed slots were
    # ``is_processing: true`` (2026-11-04 incident, 8 h frozen snapshot). From
    # this change the value is derived from ``slots[]`` by construction:
    # ``count(not is_processing)`` whenever a detail list is served (AC1), so
    # abandoned-but-processing slots reduce availability instead of sitting
    # beside it (AC4).
    #
    # A stale list cannot prove availability (AC3), so when ANY slot data
    # (counts or detail) came from the last-known cache the value is published
    # as ``0`` and the additive ``availability_unknown`` flag says why — never
    # a fabricated "free" count read off a fossil. ``total_slots`` is raised to
    # the served list length so ``0 <= available_slots <= total_slots`` holds.
    availability_unknown = False
    try:
        if slots and total_slots < len(slots):
            total_slots = len(slots)
        if detail_stale:
            # ``slots_stale`` (the union) is client-visible; whenever it is
            # true no summary field may assert availability (AC3). A cached
            # detail list is a stale list of slot states and serving it as
            # availability is the over-dispatch hazard.
            available_slots = 0
            availability_unknown = True
        elif counts_stale:
            # LP-0MVXSX0TZ00798KA: the counts pair is cache-served even when
            # the detail snapshot is fresh. Never publish the cached
            # ``available_slots`` as a positive count: the 2026-10-30
            # 06:01:20 shape paired a cached ``available_slots=1`` with a
            # fresh-detail ``saturated`` hint. Withhold it (``0`` +
            # ``availability_unknown``) so the pair cannot read as free
            # capacity; the fresh detail still drives ``capacity_hint`` and
            # ``slot_counts_stale`` discloses the cache path.
            available_slots = 0
            availability_unknown = True
        elif slots:
            from proxy.observability import count_available_slots

            available_slots = count_available_slots(slots)
    except Exception:
        # Derivation is best-effort; leave the counts-derived value.
        availability_unknown = bool(counts_stale or detail_stale)

    # -- live-work attribution (LP-0MR9G183O004SJLO, LP-0MVZ3V8UR003KCSZ) --
    # Sampled here — *after* the /slots query — so the payload is
    # self-consistent: a dispatch admitted during a multi-second status poll
    # cannot yield fresh busy slot detail paired with an empty attribution
    # snapshot taken before its admission (LP-0MVZ3V8UR003KCSZ AC1).
    #
    # One registry read derives both the in-flight count and the owner, so
    # ``local_in_flight_requests``, ``local_owner_session_id`` and
    # ``local_active_query`` can never disagree with each other. The owner id
    # is normalised to its bare session-id string: per-endpoint leases are
    # keyed by ``(endpoint, session_id)`` tuples and the raw key must never be
    # serialised into the status payload as an array (WL-0MUKY4MAX0008I0L).
    live_local_requests: int | None = None
    local_active_query = False
    local_owner_session_id = None
    local_owner_lease_remaining_seconds = None
    try:
        from proxy.router_helpers import _dispatch_key_session_id

        lock = getattr(srv, "local_dispatch_records_lock", None)
        records = getattr(srv, "local_dispatch_records", None)
        if records is None:
            # Legacy mode: no dispatch-record registry at all.
            live_local_requests = None
        elif lock is not None:
            async with lock:
                live_local_requests = 0
                for sid, rec in list(records.items()):
                    if not isinstance(rec, dict) or not rec.get("active"):
                        continue
                    live_local_requests += 1
                    if local_owner_session_id is not None:
                        continue
                    session_id = _dispatch_key_session_id(sid)
                    if not isinstance(session_id, str):
                        continue
                    local_owner_session_id = session_id
                    remaining = rec.get("expires_at", 0) - time.monotonic()
                    local_owner_lease_remaining_seconds = max(0.0, remaining)
        else:
            live_local_requests = None
    except Exception:
        live_local_requests = None
    if live_local_requests is not None:
        local_active_query = live_local_requests > 0
    else:
        try:
            async with srv.local_active_queries_lock:
                local_active_query = srv.local_active_queries > 0
        except Exception:
            local_active_query = False

    # -- prefill / queue ETA estimate (LP-0MVGDUV5E005UWBQ) -----------------
    # Published so a dispatcher can pace BEFORE launching a session instead of
    # discovering a 120 s contended wait. Both fields come from the calibrated
    # prefill cost of the reference prompt (a robust recent dispatch size for
    # the current model, else ``local_admission_guard_reference_tokens``); they
    # are ``None`` only if the estimate itself failed (fail-open payload).
    # LP-0MVSD5RJW008F1IB AC2: ``prefill_eta_seconds`` is a cache-cold
    # reference-prompt BOUND, labelled as such in the payload and in the poll
    # log (``prefill_eta_kind`` / ``prefill_eta_assumed_cached_ratio``).
    prefill_eta: dict = {}
    try:
        from proxy.prefill_eta import status_estimate

        prefill_eta = status_estimate(
            srv.config if isinstance(srv.config, dict) else {},
            cm,
            total_slots=total_slots,
            available_slots=available_slots,
            active_queries=int(getattr(srv, "local_active_queries", 0) or 0),
        )
    except Exception:
        prefill_eta = {}

    # -- prefill / queue ETA freshness contract (LP-0MW3ED6K5000RT5R AC5) ---
    # AC7 of LP-0MVGDUVGE0024YAI nulled both ETAs whenever the served slot data
    # came from the last-known cache — which, on a busy engine, meant they were
    # ``null`` for the whole generation, exactly when a dispatcher needed to
    # pace (`prefill_eta_seconds` / `queue_eta_seconds` are routing signals).
    # The contract now:
    #   * fresh detail  → the poll-derived estimate is a live measurement; it is
    #                     published (``*_stale=false``) and remembered;
    #   * stale detail  → republish the LAST MEASURED estimate with an explicit
    #                     ``*_stale=true`` marker and its age — never a silently
    #                     null routing signal;
    #   * never measured → stay ``null`` (never a fabricated ``0``).
    # The budget fields are configuration constants (not poll-derived), so they
    # stay truthful on a stale poll.
    prefill_eta_stale = False
    queue_eta_stale = False
    prefill_eta_age_seconds: float | None = None
    queue_eta_age_seconds: float | None = None
    if detail_stale:
        prefill_eta = dict(prefill_eta)
        _last_eta = last_measured_eta(cm, prefill_eta)
        prefill_eta["prefill_eta_seconds"] = None
        prefill_eta["queue_eta_seconds"] = None
        if _last_eta is not None:
            _eta_age = max(0.0, time.monotonic() - _last_eta["measured_at"])
            if _last_eta.get("prefill_eta_seconds") is not None:
                prefill_eta["prefill_eta_seconds"] = _last_eta["prefill_eta_seconds"]
                prefill_eta_stale = True
                prefill_eta_age_seconds = _eta_age
            if _last_eta.get("queue_eta_seconds") is not None:
                prefill_eta["queue_eta_seconds"] = _last_eta["queue_eta_seconds"]
                queue_eta_stale = True
                queue_eta_age_seconds = _eta_age
    else:
        record_last_measured_eta(cm, prefill_eta)

    # Idle-aware local admission (LP-0MVGD9Z8Z0055Y5J): idle age of the local
    # backend, the signal the routing override reads. Also feeds the stale
    # capacity reconciliation below (recent chunk activity is the only fresh
    # evidence that a cached ``decode`` phase is still true).
    try:
        from proxy.local_activity import activity_snapshot as _activity_snapshot

        _idle_snapshot = _activity_snapshot()
    except Exception:
        _idle_snapshot = {}

    # AC4 (LP-0MW1VDZIX0011D8M): a slot the detail reports as processing means
    # the backend is demonstrably not idle — the published idle age must not
    # keep climbing beside ``is_processing: true`` (the 2026-11-04 payload
    # showed ``local_idle_seconds`` growing while two slots were generating).
    # Clamp the *published* value to 0 while any slot reports work; the raw
    # monotonic signal the routing override reads is untouched.
    published_idle_seconds = _idle_snapshot.get("idle_seconds")
    try:
        if any(
            isinstance(_slot, dict) and bool(_slot.get("is_processing", False))
            for _slot in slots
        ):
            published_idle_seconds = 0.0
    except Exception:
        pass

    # AC4 (LP-0MVGDUVGE0024YAI): summarise whether the pool is genuinely
    # working — ``idle`` (a free slot, or only idle leases), ``prefill_bound``
    # (no free slot, at least one prefill) or ``saturated`` (no free slot, all
    # decode). Computed from the annotated slots by the pure decision table.
    try:
        from proxy.observability import (
            compute_capacity_hint as _capacity_hint,
        )
        from proxy.observability import (
            downgrade_stale_capacity_hint as _downgrade_stale_hint,
        )

        capacity_hint = _capacity_hint(slots)
        # LP-0MVKSXR4P001V0CM AC3: a hint derived from cached ``/slots``
        # detail must never claim the pool is saturated without fresh
        # evidence — and, since LP-0MW1VDZIX0011D8M, must never claim it is
        # *available* either. Reconcile it with the live dispatch/activity
        # state so a fossil snapshot is reported ``unknown`` (neither idle nor
        # saturated) when the proxy has no live work of its own.
        capacity_hint = _downgrade_stale_hint(
            capacity_hint,
            stale=detail_stale,
            live_local_requests=live_local_requests or 0,
            activity_source=_idle_snapshot.get("last_activity_source"),
            idle_seconds=_idle_snapshot.get("idle_seconds"),
        )
        if availability_unknown and capacity_hint == "idle":
            # The summary cannot assert availability from stale evidence, so a
            # detail-derived ``idle`` becomes ``unknown`` (consumers treat
            # unrecognised hints as busy — fail-closed, never over-dispatch).
            from proxy.observability import CAPACITY_UNKNOWN

            capacity_hint = CAPACITY_UNKNOWN
    except Exception:
        capacity_hint = "idle"

    if slots_snapshot_too_old:
        # An over-age snapshot proves nothing in either direction, so the hint
        # must not claim availability (LP-0MW1VVKPF001ZAV5 AC3). ``unknown``
        # is the documented "cannot assert" value; consumers treat an
        # unrecognised hint as busy, so the failure mode stays fail-closed.
        capacity_hint = "unknown"

    # AC1 (LP-0MVRMI5HK00558TB): count the slots annotated as abandoned so a
    # poll can see the ghost occupancy without re-deriving it from the array.
    abandoned_slots = 0
    for _slot in slots:
        if isinstance(_slot, dict) and _slot.get("abandoned") is True:
            abandoned_slots += 1

    # -- measured backend occupancy (LP-0MW8VP0XR007UGQF, parent AC3) ------
    # The second slot's occupancy must be visible from the SAME measured
    # progress path that drives the lease, even when /slots times out under a
    # long prefill (that is what made 51 of 60 deadline events read as
    # ``available_slots=0`` with no attribution). ``slots`` may be the fresh
    # detail or the last-known cache; the log-derived ``_slot_progress_cache``
    # supplies the per-slot occupancy the /slots read could not. Refreshing the
    # tail here (off the event loop) makes the status poll self-contained and
    # keeps the analyser and the availability checker on the same data.
    measured_in_flight_requests = None
    try:
        import asyncio as _asyncio

        from proxy.observability import (
            _update_slot_progress_from_log,
            count_measured_occupancy,
        )

        await _asyncio.to_thread(_update_slot_progress_from_log)
        measured_in_flight_requests = count_measured_occupancy(slots)
    except Exception:
        measured_in_flight_requests = None

    # -- local-route availability (LP-0MVWFKIKJ005XHAY, parent AC10) -------
    # READ-ONLY observability: the routing decision never reads these values
    # (AC10c). ``available_slots``/``capacity_hint`` say whether the ENGINE is
    # busy; these say whether the local ROUTE would be accepted by the
    # chain — the distinction whose absence dispatched a downtime audit into
    # a quarantined route on 2026-10-31 (``available_slots: 2`` while 100 % of
    # local attempts were refused). Sourced from the existing armed-state
    # helpers at request time: no new timer, no new poll.
    try:
        from proxy.observability import local_route_availability

        local_route = local_route_availability(
            srv.config if isinstance(srv.config, dict) else {},
            model=cm,
        )
    except Exception:
        local_route = {}

    # -- prefill gate state (LP-0MVGDUUV3001XFRJ AC4) ----------------------
    # Prefills are serialised by default (``local_max_concurrent_prefills``),
    # so a dispatcher needs to see how many prefills are in flight, what the
    # cap is, and how many requests are waiting behind the gate.
    try:
        from proxy.router_helpers import (
            _effective_prefill_cap,
            _get_live_prefill_in_flight_count,
        )

        _server_cfg_for_prefill = (
            srv.config.get("server", srv.config)
            if isinstance(getattr(srv, "config", None), dict)
            else {}
        )
        # LP-0MVKUKFSO008GI6O AC3: publish only in-flight prefills backed by
        # a live dispatch record. An orphaned marker (LP-0MVKSXR4P001V0CM
        # evidence: ``local_prefills_in_flight: 1`` while the GPU was idle)
        # must not make the pool look busy to a dispatcher.
        prefill_in_flight = _get_live_prefill_in_flight_count(srv)
        prefill_cap = _effective_prefill_cap(
            _server_cfg_for_prefill, int(total_slots or 1)
        )
    except Exception:
        prefill_in_flight = 0
        prefill_cap = 0
    try:
        from proxy.contention_queue import queue_depth as _queue_depth

        prefill_gate_waiters = _queue_depth()
    except Exception:
        prefill_gate_waiters = 0

    # -- structured log entry with latency --------------------------------
    _latency_ms = int((time.monotonic() - _start) * 1000)
    # ``slots_stale`` measures staleness, not cache use (LP-0MVVXGM54009TOXD,
    # producer decision 2026-11-05 option A). Once the status path serves a
    # warm shared snapshot by design, "served from cache" holds for almost
    # every poll and says nothing about freshness; the observable is instead
    # the age of the snapshot this poll was served from against the delivered
    # ceiling (``local_slots_max_snapshot_age_seconds``:
    # ``slots_max_snapshot_age_seconds`` here). A poll that cannot date its
    # snapshot (no snapshot at all, or a fetch stamp that was never recorded)
    # cannot prove freshness and is stale — never the reverse.
    # ``slot_counts_stale`` / ``slots_detail_stale`` keep their meaning and
    # are still published beside it (the latter alone drives the
    # ``capacity_hint`` reconciliation).
    slots_stale = slots_snapshot_stale(
        slots_snapshot_age_seconds, slots_max_snapshot_age_seconds
    )
    if model_absent and not counts_stale and not detail_stale:
        # llama-server definitively answered "this model is not loaded" (or
        # the resolver skipped it): the poll reports the configured pool from
        # a live answer, not from a snapshot, so there is nothing stale to
        # serve. Treating it as a missing snapshot would mark every ordinary
        # idle/unloaded window stale.
        slots_stale = False
    if slots_resolver_reason == SLOTS_STALE_REASON_ROUTER_MODEL_MISSING:
        # The proxy could not name the model it is observing, so it holds no
        # live evidence about the slot surface at all (2026-11-04 shape).
        # Retained under the age-derived definition: no live evidence can be
        # inside a freshness ceiling.
        slots_stale = True
    # Enumerated staleness reason (LP-0MW1VVIPG008896N): a bare boolean forced
    # an operator to decode /metrics counter labels to learn *why* the surface
    # was stale during the 2026-11-04 freeze. ``slots_stale_reason`` carries
    # the cause machine-readably; ``None`` when the surface is fresh.
    # Precedence (``snapshot_too_old`` > detail phase > counts phase) lives in
    # ``observability.select_slots_stale_reason``, not here. ``slots_resolver_reason``
    # is the failure the shared /slots target resolver observed this poll
    # (``child_port_undiscovered`` / ``router_model_missing``); the transport
    # reasons arrive through the recorder inside the fetch helpers.
    #
    # The reason is gated on ``slots_stale``: a fresh snapshot inside the
    # ceiling yields ``slots_stale=false`` AND ``slots_stale_reason=null`` even
    # when a phase served a cache entry (the behaviour this change fixes), so
    # the two fields can never contradict each other.
    slots_stale_reason = None
    if slots_stale:
        try:
            from proxy.observability import (
                last_slots_stale_reason,
                select_slots_stale_reason,
            )

            slots_stale_reason = select_slots_stale_reason(
                detail_reason=last_slots_stale_reason(),
                counts_reason=None,
                # An over-age snapshot dominates every transport reason: it is
                # the condition a consumer must act on regardless of why the
                # last fetch failed (LP-0MW1VVKPF001ZAV5).
                snapshot_too_old=slots_snapshot_age_exceeded,
            )
        except Exception:
            # Fail-open: a recorder/evaluator fault publishes ``None`` rather
            # than breaking the status endpoint.
            slots_stale_reason = None
        if slots_resolver_reason is not None:
            # The resolver's own failure (child port undiscovered, model id
            # unusable) is more specific than a generic transport error.
            slots_stale_reason = slots_resolver_reason
    # Publish the age-derived ``slots_stale`` flag as a gauge so an alert can
    # fire when the surface stays stale past the freshness ceiling
    # (LP-0MXVV1OMS007LDKR AC1). Best-effort: a metrics fault must not break
    # the status endpoint.
    try:
        from proxy.metrics import record_slots_stale

        record_slots_stale(bool(slots_stale))
    except Exception:
        pass
    # Publish the resolved reason into the shared recorder so ``/health``
    # reports exactly what this endpoint reports (LP-0MW1VVMI1005XU0J AC3:
    # one evaluation, one answer). A healthy poll clears it.
    try:
        from proxy.observability import record_slots_stale_reason

        record_slots_stale_reason(slots_stale_reason)
    except Exception:
        pass
    client_ip, client_ip_source = _resolve_client_ip(request)
    # LP-0MX3VNP2G0011N3Z: read the per-host lease registries once per poll so
    # the log line and the payload cannot disagree.
    per_host_leases = local_lease_hosts_stats()
    status_extra = {
        "client_ip": client_ip,
        "client_ip_source": client_ip_source,
        "client_port": _resolve_client_port(request),
        "latency_ms": _latency_ms,
        "llama_server_running": llama_running,
        "active_query": active,
        "local_active_query": local_active_query,
        "model_switch_in_progress": switch_in_progress,
        "current_model": cm,
        "available_slots": available_slots,
        "availability_unknown": bool(availability_unknown),
        "total_slots": total_slots,
        "slots_stale": slots_stale,
        # LP-0MVZ3V96D007A825: the counts-cache half of ``slots_stale`` is
        # published separately so the residual-attribution CSV can name which
        # cache served the poll (the counts-stale family is
        # LP-0MVXSX0TZ00798KA). Additive: older parsers ignore it.
        "slot_counts_stale": bool(counts_stale),
        "slots_stale_reason": slots_stale_reason,
        "slots_max_snapshot_age_seconds": slots_max_snapshot_age_seconds,
        # Per-phase read-path timing + provenance (LP-0MVVXGHT1001I5YX
        # AC1/AC2): additive fields that let a stale (> budget) poll be
        # attributed to the status query, the counts query, the detail query
        # or a cache path. ``null`` means the phase was never attempted
        # (llama-server down / no model / exception before it started).
        "status_query_ms": status_query_ms,
        "slots_counts_ms": slots_counts_ms,
        "slots_detail_ms": slots_detail_ms,
        "slots_upstream_calls": slots_upstream_calls,
        "slots_snapshot_age_seconds": slots_snapshot_age_seconds,
        "slots_snapshot_source": slots_snapshot_source,
        # LP-0MW3ED6K5000RT5R: which read path is authoritative for each
        # occupancy field and how old that evidence is. The nested map stays in
        # the payload; the log line carries the flat ``slots_geometry_source``
        # so the existing key=value analysers keep parsing it.
        "slots_geometry_source": _total_source,
        "slots_metrics_available": slots_metrics_available,
        "prefill_eta_seconds": prefill_eta.get("prefill_eta_seconds"),
        "queue_eta_seconds": prefill_eta.get("queue_eta_seconds"),
        "prefill_eta_stale": bool(prefill_eta_stale),
        "queue_eta_stale": bool(queue_eta_stale),
        # LP-0MVSD5RJW008F1IB AC6: the calibration context the metric needs is
        # appended to the poll line (never reordered), so the analysis can see
        # WHICH reference size and calibration state produced each published
        # bound. Pre-change parsers are unaffected: every new field is additive
        # and ``prefill_eta_seconds`` / ``queue_eta_seconds`` keep their names.
        "prefill_eta_kind": prefill_eta.get("prefill_eta_kind"),
        "prefill_eta_assumed_cached_ratio": prefill_eta.get(
            "prefill_eta_assumed_cached_ratio"
        ),
        "prefill_eta_reference_tokens": prefill_eta.get(
            "prefill_eta_reference_tokens"
        ),
        "prefill_eta_samples": prefill_eta.get("prefill_eta_samples", 0),
        "prefill_eta_calibrated": bool(
            prefill_eta.get("prefill_eta_calibrated", False)
        ),
        "prefill_eta_rate_bucket": prefill_eta.get(
            "prefill_eta_rate_bucket", "solitary"
        ),
        # Deadline token capacity (LP-0MW957RB3000ER79 AC1): the published
        # capacity is part of the poll line too, from the same derivation as
        # the payload so the two can never drift.
        "deadline_capacity_tokens": prefill_eta.get("deadline_capacity_tokens"),
        "deadline_capacity_calibrated": bool(
            prefill_eta.get("deadline_capacity_calibrated", False)
        ),
        "local_owner_session_id": local_owner_session_id,
        "local_owner_lease_remaining_seconds": local_owner_lease_remaining_seconds,
        "local_idle_seconds": published_idle_seconds,
        "capacity_hint": capacity_hint,
        "local_in_flight_requests": live_local_requests,
        # LP-0MW8VP0XR007UGQF AC2/AC3: backend slots the measured signals report
        # as occupied (union of /slots is_processing and fresh log progress).
        # Additive: an older analyser ignores it; the residual analyser takes
        # max(local_in_flight_requests, measured_in_flight_requests) so a busy
        # second slot is no longer under-counted.
        "measured_in_flight_requests": measured_in_flight_requests,
        "local_abandoned_slots": abandoned_slots,
        "slots_detail_stale": detail_stale,
        # LP-0MVWFKIKJ005XHAY AC10: the same route-availability evidence the
        # payload carries, so the poll line answers "armed?" and "busy?" on
        # its own (the failure count is log-only evidence of WHY it armed).
        "local_route_available": bool(
            local_route.get("local_route_available", True)
        ),
        "local_route_reason": local_route.get("local_route_reason"),
        "local_route_cooldown_remaining_s": local_route.get(
            "local_route_cooldown_remaining_s"
        ),
        "local_route_failure_count": local_route.get(
            "local_route_failure_count", 0
        ),
        # LP-0MX3VNP2G0011N3Z: the distinct hosts the per-host map covers (the
        # nested map itself stays in the payload; the poll line carries the
        # count so an existing key=value parser keeps working).
        "local_lease_hosts_tracked": len(per_host_leases),
        "status_schema_version": 11,
    }
    # Stable client identifier from session headers — omitted (not "unknown")
    # when absent so the log stays additive (LP-0MSKV3IEQ004ZV88).
    client_id = _resolve_client_id(request)
    if client_id:
        status_extra["client_id"] = client_id
    logger.info("status_request", extra=status_extra)

    return {
        "active_query": bool(active),
        "local_active_query": bool(local_active_query),
        "model_switch_in_progress": bool(switch_in_progress),
        "current_model": cm,
        "llama_server_running": bool(llama_running),
        # LP-0MW3EE9Y1001Q65O: launch-authority verdict from the last live
        # listener inspection (``absent`` | ``lifecycle`` | ``foreign``) and
        # the container name when a container holds the port.
        "llama_backend_source": getattr(srv, "llama_backend_source", None),
        "llama_backend_container": getattr(
            srv, "llama_backend_container", None
        ),
        "local_backend_foreign": bool(
            getattr(srv, "local_backend_foreign", False)
        ),
        # LP-0MW3EEAJ9002HQMQ: sticky verdict — the live backend's
        # ``--parallel`` disagreed with ``server.session_slot_pool_size``;
        # local dispatch is refused until the proxy is restarted.
        "local_backend_parallel_mismatch": bool(
            getattr(srv, "local_backend_parallel_mismatch", False)
        ),
        "available_slots": available_slots,
        "availability_unknown": bool(availability_unknown),
        "total_slots": total_slots,
        # Freshness of the snapshot this poll was served from
        # (LP-0MVVXGM54009TOXD): true iff ``slots_snapshot_age_seconds`` exceeds
        # ``slots_max_snapshot_age_seconds``, or no snapshot could be dated at
        # all. No longer "served from cache" — that condition holds for almost
        # every poll once the shared snapshot is served by design and says
        # nothing about freshness. Consumers that ignore unknown fields are
        # unaffected; consumers that compared pre-change rates must not (the
        # meaning tightened, the name did not change).
        "slots_stale": bool(slots_stale),
        # Per-source cache freshness (LP-0MVKSXR4P001V0CM AC3) — a *different*
        # question from ``slots_stale``: the phase was served from the
        # last-known cache. ``slots_detail_stale`` is the one that matters for
        # ``capacity_hint`` (cached ``is_processing``/``phase`` are not live
        # evidence) and ``slot_counts_stale`` only affects the counts.
        "slots_detail_stale": bool(detail_stale),
        "slot_counts_stale": bool(counts_stale),
        # Enumerated, machine-readable cause of ``slots_stale``
        # (LP-0MW1VVIPG008896N): one of ``SLOTS_STALE_REASONS``, or ``None``
        # when the surface is fresh — and now always ``None`` when
        # ``slots_stale`` is ``false``, so the pair cannot contradict itself.
        # Additive field; consumers that ignore it behave exactly as before.
        # Treat an unrecognised value as stale.
        "slots_stale_reason": slots_stale_reason,
        # The applied snapshot-age ceiling (LP-0MW1VVKPF001ZAV5): published so
        # a consumer can judge ``slots_snapshot_age_seconds`` against it
        # without knowing the config, and so ``snapshot_too_old`` is
        # self-explanatory.
        "slots_max_snapshot_age_seconds": slots_max_snapshot_age_seconds,
        # Provenance of the served snapshot (LP-0MW3ED73W007JYGI): which read
        # path produced the served slot data and how old that snapshot is, so a
        # degraded poll's authoritative-path choice is visible in the *payload*
        # and not only in the ``status_request`` log line. Additive — existing
        # field names and meanings are unchanged, so consumers that ignore
        # unknown fields are unaffected.
        "slots_snapshot_source": slots_snapshot_source,
        "slots_snapshot_age_seconds": slots_snapshot_age_seconds,
        # Authoritative path per occupancy field + its age (LP-0MW3ED6K5000RT5R,
        # ``status_schema_version: 9``): additive map, one entry per field with
        # ``source`` (``upstream`` | ``ttl_cache`` | ``failure_backoff`` |
        # ``snapshot`` | ``props`` | ``counts_cache`` | ``config`` | ``slots`` |
        # ``none``) and ``age_seconds``. ``slots_snapshot_source`` and
        # ``slots_snapshot_age_seconds`` keep their meaning: they describe the
        # served ``/slots`` snapshot, not this per-field view.
        "slots_field_sources": slots_field_sources,
        # Whether the engine advertises ``/metrics`` (from the cheap `/props`
        # read). The LP-0MW3ED5IC000L82Z measurement rejected that path, so the
        # proxy never queries it; ``None`` means the capability could not be
        # read (never a fabricated ``false``).
        "slots_metrics_available": slots_metrics_available,
        # Truthful in-flight local request count, derived from live dispatch
        # records (``None`` in legacy mode with no record registry).
        # ``local_active_query`` mirrors ``> 0``; ``Null`` is never emitted.
        "local_in_flight_requests": live_local_requests,
        # LP-0MW8VP0XR007UGQF: measured backend occupancy (same source as the
        # status_request log line) so the analyser and the availability check
        # cannot drift.
        "measured_in_flight_requests": measured_in_flight_requests,
        # Per-slot details (LP-0MSORPUMX002LLIA): compact slot dicts from
        # llama-server's /slots endpoint, falling back to the last-known
        # detail cache on a transient failure (LP-0MUFSVXID0039ZAQ); empty
        # when not running / no model / no cached data, so herdr can track
        # same-slot idleness.
        "slots": slots,
        # Prefill / queue ETA (LP-0MVGDUV5E005UWBQ): the projected prefill cost
        # of the reference prompt and the wait a newcomer would face (the
        # prefills of the occupied slots plus its own). Additive fields;
        # ``None`` when the estimate is unavailable.
        "prefill_eta_seconds": prefill_eta.get("prefill_eta_seconds"),
        "queue_eta_seconds": prefill_eta.get("queue_eta_seconds"),
        # Labelling (LP-0MVSD5RJW008F1IB AC2): the published ETA is a
        # cache-cold reference-prompt bound, stated in the payload itself.
        "prefill_eta_kind": prefill_eta.get("prefill_eta_kind"),
        "prefill_eta_assumed_cached_ratio": prefill_eta.get(
            "prefill_eta_assumed_cached_ratio"
        ),
        "prefill_eta_reference_tokens": prefill_eta.get(
            "prefill_eta_reference_tokens"
        ),
        "prefill_eta_samples": prefill_eta.get("prefill_eta_samples", 0),
        "prefill_eta_calibrated": bool(
            prefill_eta.get("prefill_eta_calibrated", False)
        ),
        # Admission-guard budget (LP-0MVGDUVGE0024YAI AC3), sourced from the
        # shared prefill_eta calibration: the wait a prefill must fit inside
        # (``None`` when unresolvable — never a fabricated 0).
        "prefill_budget_seconds": prefill_eta.get("prefill_budget_seconds"),
        # Two explicitly-named budgets (LP-0MXAH59SM005A8LL, ``status_schema_version:
        # 11``): ``prefill_queue_wait_budget_seconds`` is the same queue-wait
        # budget under a name that says what it is, and
        # ``prefill_admission_budget_seconds`` is the projected wait the guard
        # itself REFUSES at/above (its prefill deadline) — a different number
        # from the pacing budget, so a consumer can no longer mistake one for
        # the other. ``budget_priority`` names the priority the queue-wait
        # budget applies to (``default``; a ``high`` priority session never
        # queues, so its queue budget is 0). Additive: no established field is
        # renamed, removed or re-typed, and both new numbers are ``None``
        # rather than a fabricated 0 when unresolvable.
        "prefill_queue_wait_budget_seconds": prefill_eta.get(
            "prefill_queue_wait_budget_seconds"
        ),
        "prefill_admission_budget_seconds": prefill_eta.get(
            "prefill_admission_budget_seconds"
        ),
        "budget_priority": prefill_eta.get("budget_priority"),
        # ETA freshness (LP-0MW3ED6K5000RT5R AC5): ``prefill_eta_seconds`` /
        # ``queue_eta_seconds`` are either a live measurement or the last
        # measured value; when the latter, these additive markers say so and
        # give the measurement's age. Never a silent null for a generation.
        "prefill_eta_stale": bool(prefill_eta_stale),
        "prefill_eta_age_seconds": prefill_eta_age_seconds,
        "queue_eta_stale": bool(queue_eta_stale),
        "queue_eta_age_seconds": queue_eta_age_seconds,
        # Deadline token capacity (LP-0MW957RB3000ER79 AC1): the prefill
        # deadline expressed as an explicit number of cold tokens, derived
        # from the same cold calibration the admission guard prices with, so
        # a dispatcher can compare a prompt's size against it before
        # launching. ``deadline_capacity_calibrated`` says whether the cold
        # window has enough MEASURED samples; an uncalibrated number is
        # informational and the bound is not enforced.
        "deadline_capacity_tokens": prefill_eta.get("deadline_capacity_tokens"),
        "deadline_capacity_calibrated": bool(
            prefill_eta.get("deadline_capacity_calibrated", False)
        ),
        "deadline_capacity_cold_ms_per_token": prefill_eta.get(
            "deadline_capacity_cold_ms_per_token"
        ),
        # Whether the local pool is genuinely working (LP-0MVGDUVGE0024YAI
        # AC4): ``idle`` | ``prefill_bound`` | ``saturated`` | ``abandoned_busy``
        # (LP-0MVRMI5HK00558TB AC1 — occupied only by work the proxy abandoned).
        "capacity_hint": capacity_hint,
        # Abandoned local work (LP-0MVRMI5HK00558TB AC1): how many slots the
        # proxy has given up on and llama-server has not released yet. Additive
        # — a consumer that ignores it behaves exactly as before.
        "local_abandoned_slots": abandoned_slots,
        # Local-route availability (LP-0MVWFKIKJ005XHAY, parent
        # LP-0MVWEZCB0006WPBQ AC10): whether the local ENTRY would currently be
        # accepted by the routing chain, and why not. Additive and read-only —
        # the routing decision never reads it, so a consumer that ignores the
        # fields behaves exactly as before. ``local_route_reason`` is a
        # canonical ``LOCAL_FALLBACK_REASON_TOKENS`` member (never a new
        # spelling) and ``local_route_cooldown_remaining_s`` is ``None`` —
        # never a fabricated ``0`` — whenever the cooldown is not armed.
        "local_route_available": bool(
            local_route.get("local_route_available", True)
        ),
        "local_route_reason": local_route.get("local_route_reason"),
        "local_route_cooldown_remaining_s": local_route.get(
            "local_route_cooldown_remaining_s"
        ),
        # Additive per-host lease map (LP-0MX3VNP2G0011N3Z,
        # ``status_schema_version: 10``): keyed by resolved client IP, one entry
        # per host in the union of the local-dispatch and audit registries, each
        # carrying ``live_local_leases`` / ``leases_opened`` / ``leases_closed``
        # / ``slot_seconds`` (lease wall-clock duration, not GPU time) and
        # ``live_audit_leases``. Read in-process, non-awaiting and fail-open
        # (empty map on internal error, never a 5xx). Additive — a client that
        # ignores it behaves exactly as before.
        "local_lease_hosts": per_host_leases,
        # Additive payload version (AC1): bumped when per-slot/top-level
        # capacity fields change meaning. Consumers that ignore it behave
        # exactly as before. v3 (LP-0MVKSXR4P001V0CM): ``capacity_hint`` is
        # reconciled with live dispatch state when slot detail is stale, and
        # ``slots_detail_stale`` / ``local_in_flight_requests`` are added.
        # v4 (LP-0MVRMI5HK00558TB): per-slot abandonment annotation, the
        # additive ``abandoned_busy`` hint and ``local_abandoned_slots``.
        # v5 (LP-0MVWFKIKJ005XHAY): ``local_route_available`` /
        # ``local_route_reason`` / ``local_route_cooldown_remaining_s`` publish
        # the local entry's routing availability beside its capacity.
        # v6 (LP-0MW1VVIPG008896N): additive enumerated
        # ``slots_stale_reason`` states *why* the slot surface is degraded
        # (``router_model_missing`` / ``child_port_undiscovered`` /
        # ``query_timeout`` / ``query_error`` / ``snapshot_too_old``), so an
        # operator no longer has to decode ``/metrics`` counter labels.
        # v7 (LP-0MW1VDZIX0011D8M): ``available_slots`` is DERIVED from
        # ``slots[]`` (``count(not is_processing)``) rather than a separate
        # counts counter, so the summary can never contradict the detail; a
        # stale detail list publishes ``available_slots: 0`` with the additive
        # ``availability_unknown: true`` flag instead of asserting capacity,
        # ``capacity_hint`` gains the additive ``unknown`` value in that case,
        # and ``local_idle_seconds`` is held at ``0`` while any slot reports
        # ``is_processing: true``.
        # v8 (LP-0MVVXGM54009TOXD): ``slots_stale`` is DERIVED from the served
        # snapshot's age against ``slots_max_snapshot_age_seconds`` (missing
        # snapshot ⇒ stale) instead of "counts or detail came from cache", and
        # ``slots_stale_reason`` is ``null`` whenever ``slots_stale`` is
        # ``false``. No field is renamed or removed: the age, source, ceiling
        # and per-source flags keep their names and meanings.
        # v9 (LP-0MW3ED6K5000RT5R): the occupancy-source policy settled by the
        # LP-0MW3ED5IC000L82Z measurement — additive ``slots_field_sources``
        # (authoritative path + age per occupancy field),
        # ``slots_metrics_available`` (the rejected /metrics capability flag) and
        # the ETA freshness markers ``prefill_eta_stale`` /
        # ``prefill_eta_age_seconds`` / ``queue_eta_stale`` /
        # ``queue_eta_age_seconds``. A stale poll now republishes the last
        # measured ETA instead of silently nulling it.
        # v10 (LP-0MX3VNP2G0011N3Z): additive per-host ``local_lease_hosts`` map
        # — live local-dispatch leases, cumulative opened/closed and lease
        # wall-clock ``slot_seconds`` per resolved client IP, beside each
        # host's ``live_audit_leases``. No established field changes.
        # v11 (LP-0MXAH59SM005A8LL): additive
        # ``prefill_admission_budget_seconds`` (the projected wait the guard
        # refuses at/above — its prefill deadline) beside the queue-wait
        # budget, that budget's explicit alias
        # ``prefill_queue_wait_budget_seconds``, and ``budget_priority`` naming
        # the priority the queue-wait budget applies to. No established field
        # is renamed, removed or re-typed.
        "status_schema_version": 11,
        "local_owner_session_id": local_owner_session_id,
        "local_owner_lease_remaining_seconds": local_owner_lease_remaining_seconds,
        # Idle-aware local admission (LP-0MVGD9Z8Z0055Y5J): how long the local
        # backend has been idle (monotonic-derived) and when it last worked.
        # ``idle_seconds`` is the signal the routing override reads; the
        # timestamps are for operators.
        "local_idle_seconds": published_idle_seconds,
        "local_last_activity_at": _idle_snapshot.get("last_activity_at"),
        "local_last_activity_source": _idle_snapshot.get("last_activity_source"),
        # Prefill serialisation (LP-0MVGDUUV3001XFRJ AC4): in-flight prefills,
        # the effective cap (0 when the gate is disabled) and the requests
        # waiting for it (the contention queue depth).
        "local_prefills_in_flight": prefill_in_flight,
        "local_max_concurrent_prefills": prefill_cap,
        "prefill_gate_waiters": prefill_gate_waiters,
        # Local-admission reservations (LP-0MVIKPCSG002B0NL): outstanding /
        # issued / used / cancelled / expired tickets. ``reserved_issued -
        # reserved_used - reserved_cancelled - reserved_expired`` is the
        # reserved-but-unused signal the work item asks to monitor.
        **(admission_reserve_stats()),
        # Cross-host audit admission budget (LP-0MW95FYMH006XYNK): live /
        # issued / reclaimed / released audit leases + saturated/unavailable
        # refusal counters — the observable shadow of the lease-based gate
        # that serialises audits across hosts at the shared local GPU.
        **(audit_budget_stats()),
    }


# ---------------------------------------------------------------------------
# /llama/local/reserve — atomic local-admission reservations
# (LP-0MVIKPCSG002B0NL)
# ---------------------------------------------------------------------------

def admission_reserve_stats() -> dict:
    """Reservation counters for the status payload (fail-open)."""
    try:
        from proxy.admission_reserve import stats

        return stats()
    except Exception:
        return {}


@router.post("/llama/local/reserve")
async def reserve_local_slot(request: Request):
    """Claim a local-admission ticket for a specific request, atomically.

    The client sends the prompt size it is about to send and receives either a
    ticket (``200 {"admit": true, "reservation_id", ...}``) that a follow-up
    request honours via ``X-Local-Reservation: <id>``, or an immediate refusal
    (``429 {"admit": false, "reason", "queue_eta_s", "budget_s",
    "retry_after_s"}``) telling it to defer. The verdict shares the occupancy-
    aware estimator the admission guard uses, so the two are identical for
    identical inputs (AC7).

    ``dry_run=true`` returns the verdict without claiming a ticket (this is
    also the ``local-only`` preamble). Tickets are TTL-bound, single-use and
    cancellable via ``DELETE /llama/local/reserve/<id>``.

    A **dispatch-class probe** (LP-0MXAH58K7007QJD6) adds the optional body
    fields ``kind`` and ``min_free_slots``. A backlog dispatcher has no request
    body — it has a pane to spawn — so it asks "would you admit a dispatch of
    class *kind* needing *N* free slots?" without re-deriving capacity from
    ``/llama/local/status``. The proxy applies the configured per-kind floor
    (``server.local_dispatch_kind_min_free_slots``; an explicit
    ``min_free_slots`` wins) and echoes ``kind_applied``,
    ``min_free_slots_applied``, ``free_slots`` and ``admission_bound_s`` on
    every verdict. Fail open: an unknown/absent ``kind`` applies floor 0 and is
    never a ``400``, so a consumer can ship before the proxy learns its
    vocabulary; a floor that cannot be met is a retryable ``429`` with
    ``reason=min_free_slots_unmet`` (waiting can help). Combined with
    ``dry_run: true`` this is the pre-dispatch admission probe — no ticket is
    claimed.

    The probe resolves the same residency facts the in-loop admission guard
    prices from (``_resolve_eta_residency`` with the request's ``messages`` and
    the routing ratio) and passes them to ``admission_reserve.reserve``
    (LP-0MXN97TNG009A1KT AC2), so a probe cannot turn a warm prompt away that
    the guard would admit. Fail-open: absent facts keep the live-only rule.
    """
    from proxy import admission_reserve
    from proxy import provider as provider_mod

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    srv = _srv()
    config = getattr(srv, "config", {})
    if not isinstance(config, dict):
        config = {}
    server_cfg = config.get("server", config) if isinstance(config, dict) else {}

    # The current local model (the same one the admission guard would cost)
    # and the occupancy probe the guard uses. Sharing the probe is what keeps
    # ``/reserve`` and the in-flight guard identical (AC7).
    cm = getattr(srv, "current_model", None) or server_cfg.get("llama_model")
    current_concurrency = (0, 1)
    busy_slots = 0
    in_flight_prefills = 0
    try:
        current_concurrency = provider_mod._local_concurrency_info(
            config, endpoint=None
        )
        busy_slots, in_flight_prefills = provider_mod._local_gate_occupancy(
            config, current_concurrency[1] or 1, endpoint=None
        )
        occupant_prefill_seconds = provider_mod._local_occupant_prefill_seconds(
            endpoint=None, session_id=body.get("session_id")
        )
    except Exception:
        busy_slots, in_flight_prefills = 0, 0
        occupant_prefill_seconds = 0.0

    # Residency facts (LP-0MXN97TNG009A1KT AC2): resolve the same evidence the
    # in-loop admission guard prices from — ``_resolve_eta_residency`` with the
    # request's messages and the routing ratio — so a pre-dispatch probe cannot
    # turn a warm prompt away that the guard would admit. Fail-open: any error
    # leaves the facts absent and keeps today's live-only pricing rule.
    session_id = body.get("session_id") or None
    try:
        estimated_tokens = int(body.get("estimated_tokens") or 0)
    except (TypeError, ValueError):
        estimated_tokens = 0
    messages = body.get("messages")
    if not isinstance(messages, list):
        messages = None
    measured_n_past = None
    residency_measured = None
    routing_ratio = 0.0
    try:
        model_name = cm or ""
        routing_ratio = provider_mod.expected_cached_ratio(
            model_name,
            session_id,
            estimated_tokens,
            messages,
            server_config=server_cfg,
        )
        measured_n_past, _eta_facts = provider_mod._resolve_eta_residency(
            model_name,
            session_id,
            estimated_tokens,
            server_config=server_cfg,
            messages=messages,
            routing_cached_ratio=routing_ratio,
        )
        # Only a resident prefix resolved for this prompt is measured
        # evidence (LP-0MWM0CT2J006H0RX); a prior-turn ratio alone is a
        # prediction and the guard prices the prompt conservatively.
        residency_measured = measured_n_past is not None
    except Exception:
        measured_n_past, residency_measured = None, None

    # Pending-ticket idempotency (LP-0MXRHA6FE004T3X6): identify the calling
    # host so a retry of the same reserve request reuses its outstanding
    # ticket instead of minting another (the body's session_id still wins).
    client = getattr(request, "client", None)
    client_key = getattr(client, "host", None) or None
    status, payload = admission_reserve.reserve(
        body,
        config,
        model=cm,
        busy_slots=busy_slots,
        in_flight_prefills=in_flight_prefills,
        occupant_prefill_seconds=occupant_prefill_seconds,
        # Pool size from the same probe the guard uses, so a dispatch-class
        # probe can report free slots and apply its minimum floor
        # (LP-0MXAH58K7007QJD6). ``current_concurrency`` is ``(active, max)``.
        total_slots=current_concurrency[1],
        measured_n_past=measured_n_past,
        residency_measured=residency_measured,
        client_key=client_key,
        # The gate ratio/new-token price this probe resolved above
        # (LP-0MXUAJRHO005ROMN): forwarded so the probe reconciles exactly as
        # the in-loop admission guard does.
        gate_cached_ratio=routing_ratio,
        gate_new_tokens=int(estimated_tokens * (1 - float(routing_ratio or 0.0))),
    )
    headers: dict[str, str] = {
        "Cache-Control": "no-store",
    }
    if status == 429:
        headers.update(
            admission_reserve.headers_for_route(
                "refused", payload.get("reason")
            )
        )
        headers["Retry-After"] = str(payload.get("retry_after_s", 1))
        headers["X-Local-Admission"] = "reject"
        headers["X-Local-Admission-Eta"] = str(payload.get("queue_eta_s", 0))
        headers["X-Local-Admission-Budget"] = str(payload.get("budget_s", 0))
    return JSONResponse(status_code=status, content=payload, headers=headers)


@router.delete("/llama/local/reserve/{reservation_id}")
async def cancel_reservation(reservation_id: str):
    """Cancel an outstanding reservation, releasing its gate claim."""
    from proxy import admission_reserve

    status, payload = admission_reserve.cancel(reservation_id)
    return JSONResponse(status_code=status, content=payload)


# ---------------------------------------------------------------------------
# /llama/local/audit — cross-host audit admission budget
# (LP-0MW95FYMH006XYNK, parent LP-0MW0KZUJP0019SLS AC1)
#
# A long-TTL audit-tier lease serialises audits ACROSS client hosts at the
# shared local GPU: at most ``audit_admission.max_audits`` (default 1) live
# leases exist at once, and a second different audit session is refused with
# the stable token ``audit-budget-saturated`` plus a bounded retry hint. The
# availability read is the lease-derived signal the herdr dispatcher consumes
# (parent AC3) so dispatcher admission and proxy refusal can never disagree.
# ---------------------------------------------------------------------------

def local_lease_hosts_stats() -> dict:
    """Per-host lease attribution for the status payload (fail-open).

    Merges the bounded local-dispatch registry (``proxy.lease_hosts.snapshot()``
    — ``live_local_leases`` / ``leases_opened`` / ``leases_closed`` /
    ``slot_seconds``, where ``slot_seconds`` is the lease wall-clock duration)
    with each host's live audit-tier lease count
    (``proxy.audit_budget.per_host_live_leases()``). Every host in the union of
    the two registries gets an entry; a host known to only one of them is
    published with zeros for the other. Both reads are in-process and
    non-awaiting. Fail-open: a failing source contributes nothing (and both
    failing degrades to an empty map) — the status read must never break on the
    lease registries.
    """
    try:
        from proxy import lease_hosts

        local = lease_hosts.snapshot()
    except Exception:
        local = {}
    try:
        from proxy.audit_budget import per_host_live_leases

        audit = per_host_live_leases()
    except Exception:
        audit = {}
    try:
        merged: dict[str, dict] = {}
        for host in sorted(set(local) | set(audit)):
            entry = local.get(host) or {}
            merged[host] = {
                "live_local_leases": int(entry.get("live_local_leases", 0) or 0),
                "leases_opened": int(entry.get("leases_opened", 0) or 0),
                "leases_closed": int(entry.get("leases_closed", 0) or 0),
                "slot_seconds": float(entry.get("slot_seconds", 0.0) or 0.0),
                "live_audit_leases": int(audit.get(host, 0) or 0),
            }
        return merged
    except Exception:  # pragma: no cover - defensive, never crash the read
        return {}


def audit_budget_stats() -> dict:
    """Audit-budget counters for the status payload (fail-open)."""
    try:
        from proxy.audit_budget import stats

        return stats()
    except Exception:
        return {}


@router.get("/llama/local/audit/availability")
async def get_audit_budget_availability():
    """Publish the audit budget: ``{cap, live, available, leases}``.

    The read is the dispatcher's lease-derived availability signal: it never
    asserts capacity on an internal error (reports ``error:
    registry_unavailable`` instead) and compares on the proxy's clock only.
    """
    from proxy import audit_budget

    srv = _srv()
    config = getattr(srv, "config", {})
    if not isinstance(config, dict):
        config = {}
    return JSONResponse(audit_budget.availability(config))


@router.post("/llama/local/audit/lease")
async def acquire_audit_lease(request: Request):
    """Acquire (or idempotently renew) an audit-tier lease for a session.

    Body: ``{"session_id": "audit-...", "cap": <optional requested cap>}``.

    - ``200`` — lease acquired (or the session's existing lease renewed).
    - ``429`` — the budget is saturated by a different session
      (``reason: audit-budget-saturated`` + bounded ``retry_after_s``); the
      audit waits and retries instead of competing.
    - ``503`` — internal registry failure (fail-safe token
      ``audit-budget-unavailable``; the client falls back after a bounded
      wait, per the documented fallback).
    """
    from proxy import audit_budget

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    session_id = body.get("session_id")
    client_ip, client_ip_source = _resolve_client_ip(request)
    requested_cap = body.get("cap")
    srv = _srv()
    config = getattr(srv, "config", {})
    if not isinstance(config, dict):
        config = {}
    status, payload = audit_budget.acquire(
        config,
        session_id,
        client_ip,
        client_ip_source=client_ip_source,
        requested_cap=requested_cap,
    )
    headers: dict[str, str] = {"Cache-Control": "no-store"}
    if status == 429:
        headers["Retry-After"] = str(payload.get("retry_after_s", 1))
        headers["X-Audit-Admission"] = "reject"
        headers["X-Audit-Admission-Reason"] = str(payload.get("reason", ""))
    elif status == 200:
        headers["X-Audit-Admission"] = "admit"
    return JSONResponse(status_code=status, content=payload, headers=headers)


@router.post("/llama/local/audit/lease/renew")
async def renew_audit_lease(request: Request):
    """Extend the audit lease of *session_id* (body ``{"session_id": ...}``)."""
    from proxy import audit_budget

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    session_id = body.get("session_id")
    client_ip, client_ip_source = _resolve_client_ip(request)
    srv = _srv()
    config = getattr(srv, "config", {})
    if not isinstance(config, dict):
        config = {}
    status, payload = audit_budget.renew(
        config,
        session_id,
        client_ip=client_ip,
        client_ip_source=client_ip_source,
    )
    return JSONResponse(status_code=status, content=payload)


@router.delete("/llama/local/audit/lease/{session_id}")
async def release_audit_lease(request: Request, session_id: str):
    """Release the audit lease of *session_id* (clean run exit)."""
    from proxy import audit_budget

    client_ip, client_ip_source = _resolve_client_ip(request)
    status, payload = audit_budget.release(
        session_id, client_ip=client_ip, client_ip_source=client_ip_source
    )
    return JSONResponse(status_code=status, content=payload)


# ---------------------------------------------------------------------------
# TTS health probe helper
# ---------------------------------------------------------------------------

async def _probe_tts_health(tts_host: str, tts_port: int, timeout: float = 2.0) -> bool:
    """Probe the TTS server's /health endpoint.

    Performs a simple GET to ``http://<host>:<port>/health``.
    Returns True if the endpoint responds with HTTP 200 and
    ``{"status": "ok"}``.
    """
    if not tts_host or not tts_port or tts_port <= 0:
        return False
    try:
        url = f"http://{tts_host}:{tts_port}/health"
        async with httpx.AsyncClient(timeout=httpx.Timeout(max(timeout, 1.0))) as client:
            response = await client.get(url, timeout=timeout)
            if response.status_code == 200:
                try:
                    data = response.json()
                    if isinstance(data, dict) and data.get("status") == "ok":
                        return True
                except Exception:
                    pass
            return False
    except Exception:
        return False


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

@router.get("/health")
async def health_check():
    """Health check endpoint with readiness gating.

    Includes TTS server status fields:
    - ``tts_enabled``: Whether TTS is enabled in config.
    - ``tts_server_running``: Whether the TTS process is alive (poll() is None).
    - ``tts_server_healthy``: Whether the TTS server responds to its /health endpoint.
    """
    srv = _srv()
    server_cfg = srv.config.get("server", {}) if isinstance(srv.config, dict) else {}
    router_mode = bool(server_cfg.get("llama_router_mode", False))
    loaded_models = None
    if router_mode:
        router_models = await srv.router_list_models()
        loaded_models = srv._extract_router_model_ids(router_models)

    llama_port = int(server_cfg.get("llama_server_port", 8080) or 8080)
    llama_server_managed = (
        srv.llama_process is not None and srv.llama_process.poll() is None
    )
    # LP-0MW3MOMD9007DC26 AC2: an adopted sentinel (pid=0, poll() always
    # None) is owned by the proxy but is not a live process handle — the
    # proxy never spawned it, so poll() can never observe its death.
    # ``llama_server_running`` must follow reachability for such a handle,
    # never the sentinel's perpetual ``poll() is None``: the 2026-11-05
    # backends reported ``running: true`` while ``backend_reachable`` was
    # false for 35 minutes / 6.5 h.
    adopted_handle = getattr(srv.llama_process, "adopted", False) is True
    # LP-0MVZT9L3N001XABB AC2: in router mode a backend can serve the local
    # route while this proxy holds no process handle for it (a self-heal spawn
    # that outlived its readiness wait, or a host-first server started outside
    # the proxy). Deriving liveness from the handle alone left /health
    # reporting ``degraded`` / ``llama_server_running: false`` for ~20 minutes
    # on 2026-11-02 while an orphan answered every request on :8080, so every
    # health consumer (dashboards, slot_sweep_preflight.py, machine-hygiene)
    # took the wrong action. Reachability is now the signal in router mode and
    # ``llama_server_managed`` keeps an unmanaged backend distinguishable.
    backend_reachable = False
    probe_ran = False
    if llama_server_managed or router_mode:
        backend_reachable = bool(
            await srv._probe_backend_reachable(llama_port)
        )
        probe_ran = True
    # LP-0MW42T6IJ006EQA3 AC2/AC3: write the measured reachability through
    # to the routing skip state so /health's probe (already paid for) keeps
    # the pre-dispatch gate fresh without per-request probing at dispatch
    # time. ``backend_reachable=false`` arms a TTL-bounded skip; a healthy
    # probe clears it, so a recovered backend is re-tried immediately. Only
    # written when the probe actually ran (an unmanaged, non-router backend
    # is not probed — ``False`` there is "not measured", not "dead").
    if probe_ran:
        try:
            from proxy.observability import (
                _arm_local_backend_unreachable,
                _clear_local_backend_unreachable,
            )

            if backend_reachable:
                _clear_local_backend_unreachable()
            else:
                _arm_local_backend_unreachable(
                    {"server": server_cfg} if isinstance(server_cfg, dict) else None
                )
        except Exception:
            pass
    if adopted_handle:
        # The sentinel is never running on its own: reachability decides.
        llama_running = bool(backend_reachable)
    else:
        llama_running = bool(
            llama_server_managed or (router_mode and backend_reachable)
        )
    self_healing = srv._is_self_healing_active()
    gpu_wedge_detected = bool(getattr(srv, "gpu_wedge_detected", False))
    ready = bool(
        llama_running
        and srv.backend_ready
        and backend_reachable
        and not self_healing
        and not gpu_wedge_detected
    )

    # -- TTS health fields -------------------------------------------------
    tts_enabled = bool(server_cfg.get("tts_enabled", True))
    tts_host = str(server_cfg.get("tts_server_host", "localhost"))
    tts_port = int(server_cfg.get("tts_server_port", 8081) or 8081)

    tts_process_alive = (
        srv.tts_process is not None
        and callable(getattr(srv.tts_process, "poll", None))
        and srv.tts_process.poll() is None
    )

    tts_server_healthy = False
    if tts_enabled and tts_process_alive:
        tts_server_healthy = await _probe_tts_health(tts_host, tts_port, timeout=2.0)

    # -- slot-surface staleness (LP-0MW1VVMI1005XU0J) ----------------------
    # A stale slot surface was invisible to every health consumer during the
    # 2026-11-04 freeze: /health reported healthy while
    # /llama/local/status carried slots_stale=true and an 8 h 17 m-old
    # snapshot, so dashboards, slot_sweep_preflight.py and machine-hygiene all
    # saw a healthy proxy while the dispatcher was starved.
    #
    # ``ready`` and the top-level ``status`` are DELIBERATELY unchanged: ready
    # gates request admission, and an unobservable slot surface does not make
    # the proxy unable to serve a request. Flipping ready here would
    # fail-closed every consumer that reads it for liveness — the 2026-11-02
    # orphan-backend regression (LP-0MVZT9L3N001XABB AC2) is the cautionary
    # precedent. The non-OK signal is ``slots_surface_status``.
    try:
        from proxy.observability import evaluate_slots_surface

        slots_surface = evaluate_slots_surface(
            srv.config if isinstance(srv.config, dict) else {},
            backend_available=bool(llama_running and backend_reachable),
        )
    except Exception:
        # Fail-open: never break /health over a slot-staleness evaluation.
        slots_surface = {
            "status": "unknown",
            "slots_stale": False,
            "slots_stale_reason": None,
            "snapshot_age_seconds": None,
            "max_snapshot_age_seconds": None,
        }

    try:
        from proxy.metrics import record_slots_stale

        record_slots_stale(bool(slots_surface["slots_stale"]))
    except Exception:
        pass

    return {
        "status": "healthy" if ready else "degraded",
        "ready": ready,
        # Slot-surface condition (additive). ``ok`` when the surface is fresh,
        # ``stale`` when it is degraded (see ``slots_stale_reason`` for why),
        # ``unknown`` when the backend is unreachable so nothing can be
        # asserted. Consumers should treat any unrecognised value as non-ok.
        "slots_surface_status": slots_surface["status"],
        "slots_stale": bool(slots_surface["slots_stale"]),
        "slots_stale_reason": slots_surface["slots_stale_reason"],
        "slots_snapshot_age_seconds": slots_surface["snapshot_age_seconds"],
        "slots_max_snapshot_age_seconds": slots_surface[
            "max_snapshot_age_seconds"
        ],
        "current_model": srv.current_model,
        "loaded_models": loaded_models,
        "llama_server_running": llama_running,
        # LP-0MW3EE9Y1001Q65O: launch-authority verdict from the last live
        # listener inspection (``absent`` | ``lifecycle`` | ``foreign``) and
        # the container name when a container holds the port.
        "llama_backend_source": getattr(srv, "llama_backend_source", None),
        "llama_backend_container": getattr(
            srv, "llama_backend_container", None
        ),
        "local_backend_foreign": bool(
            getattr(srv, "local_backend_foreign", False)
        ),
        # LP-0MW3EEAJ9002HQMQ: sticky live-``--parallel`` vs
        # ``session_slot_pool_size`` disagreement; local dispatch refused.
        "local_backend_parallel_mismatch": bool(
            getattr(srv, "local_backend_parallel_mismatch", False)
        ),
        "backend_reachable": backend_reachable,
        # LP-0MVZT9L3N001XABB AC2 (additive): True when the running backend is
        # owned by this proxy (live process handle), False when it is reachable
        # but unmanaged. ``llama_server_running`` is True in both cases.
        "llama_server_managed": bool(llama_server_managed),
        "self_healing_in_progress": self_healing,
        "gpu_wedge_detected": gpu_wedge_detected,
        # LP-0MW5K8ZW3005SEA8: the PINNED auto-disable state was removed with
        # the busy counter, so no gpu_wedge_detection_disabled field exists.
        "gpu_wedge_signal_count": int(
            srv.backend_signal_counts.get("gpu_wedge", 0) or 0
        ),
        "backend_recovery": srv._backend_recovery_snapshot(),
        "backend_signals": dict(srv.backend_signal_counts),
        "tts_enabled": tts_enabled,
        "tts_server_running": tts_process_alive,
        "tts_server_healthy": tts_server_healthy,
        # LP-0MVECX47Z004LJAQ: llama-server.log freshness / relay health so
        # log staleness is observable without shell access (AC3).
        "llama_log_age_seconds": _llama_log_age_seconds_health(srv),
        "llama_log_source_healthy": _llama_log_source_healthy(srv),
        # LP-0MW3EEBX5008YA82: the liveness verdict's self-explaining error
        # string (empty when healthy) — names the watched path, the resolved
        # actual-writer path and the container; never the silent "no samples".
        "llama_log_source_error": str(
            getattr(srv, "llama_log_source_error", "") or ""
        ),
        # LP-0MW3K7YO1005C41X: process-group isolation between the GPU
        # backends. ``state`` is ``isolated`` / ``violation`` / ``unknown``; a
        # violation means a fault in one backend could signal the other (the
        # watchdogs also log it). Fail-open — a check failure reports unknown.
        "backend_isolation": _backend_isolation_health(srv),
        # LP-0MW3PLK5M002YPOA: the wider supervision boundary — own systemd
        # unit/cgroup and process group/session. ``state`` is ``isolated`` /
        # ``coupled`` / ``unknown``; ``coupled`` means a backend spawned inside
        # the proxy's own cgroup *and* process group, i.e. inside the proxy's
        # kill set. Advisory (fail-open), never an error.
        "supervision_boundary": _supervision_boundary_health(srv),
        # LP-0MXQ2SNLK007S65X: process-lifetime count of active local dispatch
        # records the cleanup sweep reconciled for holding no live streaming
        # token (``lease_released reason=active_no_streaming_token``). Resets
        # on restart; additive field.
        "local_dispatch_reconciliations": int(
            getattr(srv, "local_dispatch_reconciliations", 0) or 0
        ),
    }


def _supervision_boundary_health(srv) -> dict:
    """Report the backend supervision-boundary verdict (fail-open).

    LP-0MW3PLK5M002YPOA. Never raises: any failure reports ``unknown`` so a
    guard mis-step cannot break /health.
    """
    try:
        from proxy.backend_boundary import check_supervision_boundary

        return check_supervision_boundary(srv)
    except Exception:
        return {
            "guard": "supervision boundary (own systemd unit/cgroup + own PGID/SID)",
            "state": "unknown",
            "violation": False,
            "reason": "check_failed",
        }


def _backend_isolation_health(srv) -> dict:
    """Report the GPU-backend process-group isolation verdict (fail-open).

    LP-0MW3K7YO1005C41X. Never raises: any failure reports ``unknown`` so a
    guard mis-step cannot break /health.
    """
    try:
        from proxy.backend_isolation import check_backend_isolation

        return check_backend_isolation(srv)
    except Exception:
        return {
            "guard": "process-group isolation (start_new_session + disjoint PGIDs)",
            "state": "unknown",
            "violation": False,
            "reason": "check_failed",
        }


# ---------------------------------------------------------------------------
# llama-server.log freshness helpers (LP-0MVECX47Z004LJAQ, AC3)
# ---------------------------------------------------------------------------


def _llama_log_age_seconds_health(srv) -> float | None:
    """Age of llama-server.log in seconds, or None when absent/unreadable."""
    try:
        from proxy.lifecycle import _llama_log_age_seconds

        return _llama_log_age_seconds(srv)
    except Exception:
        return None


def _llama_log_source_healthy(srv) -> bool:
    """True when llama-server.log is expected to keep receiving lines.

    Combines the adoption-time relay verdict (``llama_log_source_unhealthy``)
    with a live-writer check: a fresh log file with no live writer would
    already be frozen, so it is reported unhealthy rather than silently stale.
    """
    try:
        if getattr(srv, "llama_log_source_unhealthy", False):
            return False
        from proxy.lifecycle import (
            _llama_log_age_seconds,
            _log_has_live_writer,
            _resolve_llama_log_path,
        )

        age = _llama_log_age_seconds(srv)
        if age is None:
            # No log yet (fresh startup before first backend write) — nothing
            # to flag.
            return True
        log_path = _resolve_llama_log_path(srv)
        if age <= 60.0:
            # Recently written — relay clearly alive.
            return True
        # Stale: healthy only if a live writer (other than this proxy's own
        # log handle) still holds the file.
        if not log_path.exists():
            return False
        return _log_has_live_writer(log_path, exclude_pid=os.getpid())
    except Exception:
        return True


# ---------------------------------------------------------------------------
# /v1/models
# ---------------------------------------------------------------------------

@router.get("/v1/models")
async def list_models():
    """List available models from proxy configuration."""
    srv = _srv()
    models_list = []
    for name, cfg in srv.config.get("models", {}).items():
        mtype = get_model_type(cfg)
        models_list.append({
            "id": name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "local" if mtype == "local" else ("remote" if mtype == "remote" else "unknown"),
            "type": mtype or "unknown",
            "aliases": cfg.get("aliases", []),
        })
    return {"object": "list", "data": models_list}


# ---------------------------------------------------------------------------
# /metrics  (Prometheus)
# ---------------------------------------------------------------------------

@router.get("/metrics")
async def prometheus_metrics():
    """Prometheus scrape endpoint (text/plain, exposition format).

    LP-0MVO9F877008ZCP7 AC1: the gauges are refreshed here, not only in
    ``/admin/metrics``, so a Prometheus 15 s scrape keeps
    ``llama_process_rss_bytes`` fresh without any poll of ``/admin/metrics``.
    The refresh is fail-soft: any resolution error is logged once and the
    endpoint still serves the previously published gauge values.
    """
    srv = _srv()
    try:
        from proxy import backend_rss

        models = await backend_rss.ensure_models(srv)
        # Resolution shells out to `podman` / walks /proc — keep it off the
        # event loop (bounded by backend_rss.PODMAN_TIMEOUT_SECONDS).
        await asyncio.to_thread(backend_rss.update_gauges, srv, models or None)
    except Exception:
        pass
    try:
        payload, content_type = srv.metrics.generate_metrics_payload()
        return Response(content=payload, media_type=content_type)
    except Exception:
        raise HTTPException(status_code=503, detail="Prometheus metrics unavailable")


# ---------------------------------------------------------------------------
# /admin/metrics
# ---------------------------------------------------------------------------

def _local_eviction_metrics() -> dict:
    """Post-acceptance eviction counters (LP-0MVN4LCED00661MX AC5).

    ``total`` plus a per-reason breakdown. Monotonic; reset only on process
    restart (matching the in-process Prometheus counter). Never raises: an
    observability endpoint must not fail because a counter is unavailable.
    """
    try:
        from proxy.admission_events import eviction_after_acceptance_counters

        return eviction_after_acceptance_counters()
    except Exception:
        return {"total": 0, "by_reason": {}}


@router.get("/admin/metrics")
async def admin_metrics():
    """Return router/memory/metrics for observability."""
    srv = _srv()
    server_config = srv.config.get("server", {})
    models_max = server_config.get("llama_models_max")
    router_mode = server_config.get("llama_router_mode", False)
    loaded_models = None
    if router_mode:
        router_models = await srv.router_list_models()
        loaded_models = srv._extract_router_model_ids(router_models)

    per_model = {}
    for m in loaded_models or []:
        per_model[m] = {"last_used": srv.model_last_used.get(m), "rss_bytes": None}

    # LP-0MVO9F877008ZCP7: RSS resolution no longer depends on a host
    # process handle. backend_rss resolves the container's process tree /
    # cgroup memory.current for podman-backed deployments, runs the
    # host process tree (router + model children) otherwise, and covers the
    # adopted-server case (pid = 0) via /proc port discovery. The same
    # TTL-cached value feeds the gauges so it matches /metrics exactly.
    process_rss = None
    rss_source = None
    try:
        from proxy import backend_rss

        # Off the event loop: resolution may shell out to `podman` or walk /proc.
        process_rss = await asyncio.to_thread(
            backend_rss.update_gauges, srv, loaded_models
        )
        rss_source = backend_rss.last_source()
    except Exception:
        process_rss = None
        rss_source = None

    if process_rss is not None and loaded_models:
        try:
            per = int(process_rss // len(loaded_models))
            for m in loaded_models:
                per_model[m]['rss_bytes'] = per
        except Exception:
            for m in loaded_models:
                per_model[m]['rss_bytes'] = None

    # (the gauges themselves are published by backend_rss.update_gauges above,
    #  so /metrics and /admin/metrics always agree)

    # Session-list index observability (LP-0MSNM9IAC000GVXT): index size,
    # index-hit vs cold-scan counts, last scan duration.
    index_obs = {}
    try:
        recorder = getattr(srv, "session_recorder", None)
        if recorder is None:
            from proxy.session_recorder import SessionRecorder
            recorder = SessionRecorder.from_config(srv.config)
            srv.session_recorder = recorder
        index_obs = recorder.get_index_observability()
    except Exception:
        index_obs = {}

    return {
        "models_max": models_max,
        "loaded_models": loaded_models,
        "per_model": per_model,
        "process_rss_bytes": process_rss,
        "process_rss_source": rss_source,
        "index_observability": index_obs,
        "session_metrics": srv.session_manager.get_metrics(),
        "restore_success_total": int(srv.session_restore_observability.get("restore_success_total", 0)),
        "restore_fallback_total": dict(srv.session_restore_observability.get("restore_fallback_total", {})),
        "delta_payload_bytes_total": int(srv.session_restore_observability.get("delta_payload_bytes_total", 0)),
        "single_flight_metrics": dict(srv.session_single_flight_observability),
        # LP-0MVN4LCED00661MX AC5: post-acceptance local evictions (an accepted
        # dispatch released before its first byte) with a per-reason
        # breakdown, beside the guardrail block. Alert on any non-zero count
        # for a within-budget prompt — that is a pricing/budget defect.
        "local_evictions_after_acceptance": _local_eviction_metrics(),
        "guardrail_metrics": {
            "guardrail_cutoff_total": int(srv.session_guardrail_observability.get("guardrail_cutoff_total", 0)),
            "guardrail_cutoff_reasons": dict(srv.session_guardrail_observability.get("guardrail_cutoff_reasons", {})),
            "session_invalidation_total": int(srv.session_guardrail_observability.get("session_invalidation_total", 0)),
            "session_invalidation_reasons": dict(srv.session_guardrail_observability.get("session_invalidation_reasons", {})),
        },
        "backend_ready": bool(srv.backend_ready),
        "backend_recovery": srv._backend_recovery_snapshot(),
        "backend_signals": dict(srv.backend_signal_counts),
    }


# ---------------------------------------------------------------------------
# /admin/dump-counts
# ---------------------------------------------------------------------------

@router.get("/admin/dump-counts")
async def admin_dump_counts():
    """Return in-memory request and token counts for debugging."""
    srv = _srv()
    snap_c = {}
    snap_t = {}
    async with srv.counts_lock:
        snap_c = dict(srv.request_counts)
    async with srv.token_lock:
        snap_t = dict(srv.token_counts)
    return {"counts": snap_c, "tokens": snap_t}


# ---------------------------------------------------------------------------
# /admin/stop-server
# ---------------------------------------------------------------------------

@router.post("/admin/stop-server")
async def admin_stop_server():
    """Stop the llama-server."""
    srv = _srv()
    srv.stop_llama_server()
    return {"status": "success", "message": "llama-server stopped"}


# ---------------------------------------------------------------------------
# /admin/reset-counts
# ---------------------------------------------------------------------------

@router.post("/admin/reset-counts")
async def admin_reset_counts():
    """Reset in-memory and persisted request/token counts to empty."""
    srv = _srv()
    async with srv.counts_lock:
        srv.request_counts = {}
        srv.counts_dirty = True
    async with srv.token_lock:
        srv.token_counts = {}
        srv.tokens_dirty = True
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(srv.save_counts())
        loop.create_task(srv.save_token_counts())
    except RuntimeError:
        await srv.save_counts()
        await srv.save_token_counts()
    for q in list(srv.log_tail_clients):
        try:
            q.put_nowait({"counts": {}, "tokens": {}})
        except Exception:
            continue
    return {"status": "success", "message": "Counts reset"}


# ---------------------------------------------------------------------------
# /admin/sessions — session DELETE only; GET is served by ui.py list_all_sessions
# ---------------------------------------------------------------------------

@router.delete("/admin/sessions/{session_id}")
async def admin_delete_session(session_id: str):
    """Delete a specific session by ID."""
    srv = _srv()
    removed = await srv.session_manager.remove(session_id)
    if removed:
        return {"status": "success", "message": f"Session {session_id} deleted"}
    raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


# ---------------------------------------------------------------------------
# /admin/reload-config
# ---------------------------------------------------------------------------

@router.post("/admin/reload-config")
async def reload_config():
    """Reload the configuration from disk."""
    srv = _srv()
    try:
        srv.config = srv.load_config()
        # Re-resolve the prompt log so an edited ``prompt_log:`` section takes
        # effect without a restart (LP-0MVP79OBP002G6Z1). Best-effort: a bad
        # section must not fail the whole reload.
        try:
            from proxy import prompt_log

            prompt_log.configure(srv.config, getattr(srv, "log_dir", None))
        except Exception:
            logger.warning("Prompt log reconfiguration failed", exc_info=True)
        logger.info("Configuration reloaded successfully via admin endpoint")
        return {"status": "success", "message": "Configuration reloaded"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# /admin/clear-usage-limit  —  runtime quarantine escape hatch
# ---------------------------------------------------------------------------

@router.post("/admin/clear-usage-limit")
async def admin_clear_usage_limit(request: Request):
    """Clear usage-limit quarantine entries at runtime (LP-0MUQTCMW2001VXH8).

    Body (optional JSON): ``{"account": "<account-key>"}``. When the body is
    empty or ``account`` is omitted, every pending quarantine entry is
    cleared. Returns the cleared account keys so an operator can reintroduce
    a recovered account without restarting the proxy.
    """
    account = None
    try:
        body = await request.json()
    except Exception:
        body = None
    if isinstance(body, dict):
        account = body.get("account")
    if account is not None and not isinstance(account, str):
        raise HTTPException(
            status_code=400,
            detail="'account' must be a string when provided",
        )
    cleared = clear_usage_limit_quarantine(account or None)
    logger.info(
        "admin: cleared %d usage-limit quarantine entr%s (account=%s)",
        len(cleared),
        "y" if len(cleared) == 1 else "ies",
        account or "<all>",
    )
    return {"status": "success", "cleared": cleared, "count": len(cleared)}


# ---------------------------------------------------------------------------
# /v1/leases/release  —  Proactive lease release (LP-0MRFOF7XO003T7CT)
# ---------------------------------------------------------------------------

@router.post("/v1/leases/release")
async def release_lease(request: Request):
    """Explicitly release the dispatch lease for the caller's session.

    Accepts a JSON body with a ``session_id`` field and removes the
    corresponding dispatch record from ``local_dispatch_records``,
    allowing other sessions to acquire the local backend immediately.

    The endpoint is idempotent: calling it with a session_id that has
    no matching lease returns ``200 OK`` with ``{"status": "ok"}``.

    Returns ``400 Bad Request`` when ``session_id`` is missing, empty,
    or ``null``.
    """
    srv = _srv()

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid JSON body",
        )

    session_id = body.get("session_id")
    if not session_id or not isinstance(session_id, str) or not session_id.strip():
        raise HTTPException(
            status_code=400,
            detail="session_id is required",
        )

    session_id = session_id.strip()

    try:
        from proxy.router_helpers import _release_local_dispatch
        await _release_local_dispatch(srv, session_id, request=request)
    except Exception as e:
        logger.exception(
            "Failed to release dispatch lease for session %s",
            session_id if session_id else "unknown",
        )
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )

    return {"status": "ok"}


# ---------------------------------------------------------------------------
# /v1/voices  —  List available TTS voices
# ---------------------------------------------------------------------------

@router.get("/v1/voices")
async def list_voices():
    """List available TTS voices from the tts-server.

    Forwards a GET request to the tts-server ``/v1/voices`` endpoint
    and returns the JSON response with available speaker voices.

    Returns ``200 OK`` with the voices list on success.
    Returns ``502 Bad Gateway`` when the tts-server is unreachable.
    """
    srv = _srv()
    server_cfg = srv.config.get("server", {}) if isinstance(srv.config, dict) else {}

    tts_host = server_cfg.get("tts_server_host", "localhost")
    tts_port = server_cfg.get("tts_server_port", 8081)
    tts_url = f"http://{tts_host}:{tts_port}/v1/voices"

    try:
        client = srv._http_client if srv._http_client else None
        if client is None:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as c:
                resp = await c.get(tts_url, timeout=10.0)
        else:
            try:
                resp = await client.get(tts_url, timeout=10.0)
            except RuntimeError:
                async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as c:
                    resp = await c.get(tts_url, timeout=10.0)
    except httpx.ConnectError as e:
        logger.error("TTS server unreachable at %s: %s", tts_url, e)
        raise HTTPException(status_code=502, detail=f"TTS server unreachable: {e}")
    except httpx.TimeoutException as e:
        logger.error("TTS server timeout at %s: %s", tts_url, e)
        raise HTTPException(status_code=502, detail=f"TTS server timeout: {e}")
    except Exception as e:
        logger.exception("Unexpected error forwarding TTS request to %s", tts_url)
        raise HTTPException(status_code=502, detail=f"TTS server error: {e}")

    return JSONResponse(content=resp.json(), status_code=resp.status_code)


# ---------------------------------------------------------------------------
# /v1/audio/speech  —  TTS (Speech Synthesis)
# ---------------------------------------------------------------------------

@router.post("/v1/audio/speech")
async def create_speech(request: Request):
    """Generate speech from text using the local TTS server backend.

    OpenAI-compatible endpoint that forwards requests to the qwentts.cpp
    ``tts-server`` (which should be running alongside the proxy).

    Request body (JSON)::

        {
            "model": "qwen3-tts",
            "input": "Text to convert to speech",
            "voice": "default",
            "response_format": "wav",
            "lang": "english"
        }

    Returns audio content with ``Content-Type: audio/wav`` on success.
    Returns ``400 Bad Request`` for invalid/missing parameters.
    Returns ``502 Bad Gateway`` when the tts-server is unreachable.
    """
    srv = _srv()
    server_cfg = srv.config.get("server", {}) if isinstance(srv.config, dict) else {}

    # Parse request body
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    # Validate required parameters
    model = body.get("model")
    input_text = body.get("input")

    if not model or not isinstance(model, str):
        raise HTTPException(status_code=400, detail="model is required and must be a string")

    if not isinstance(input_text, str) or not input_text.strip():
        raise HTTPException(status_code=400, detail="input is required and must be a non-empty string")

    # Optional parameters
    voice = body.get("voice", "")
    response_format = body.get("response_format", "wav")
    instructions = body.get("instructions", "")
    lang = body.get("lang", "")

    # -- Voice validation: ensure the voice name is recognised -----------
    voice_substituted = False
    original_voice = voice
    if voice:
        valid_voices = await _ensure_voices_cached()
        if valid_voices is not None and voice not in valid_voices:
            logger.warning(
                "Voice '%s' not recognized, using default '%s'",
                voice, _DEFAULT_VOICE,
            )
            voice = _DEFAULT_VOICE
            voice_substituted = True

    # Input length guard
    if len(input_text) > 10000:
        raise HTTPException(status_code=400, detail="input exceeds maximum length of 10000 characters")

    # Build tts-server URL from config
    tts_host = server_cfg.get("tts_server_host", "localhost")
    tts_port = server_cfg.get("tts_server_port", 8081)
    tts_url = f"http://{tts_host}:{tts_port}/v1/audio/speech"

    # Forward request to tts-server (omit empty optional fields)
    forward_body = {
        "model": model,
        "input": input_text,
        "response_format": response_format,
    }
    if voice:
        forward_body["voice"] = voice
    if instructions:
        forward_body["instructions"] = instructions
    if lang:
        forward_body["lang"] = lang

    try:
        client = srv._http_client if srv._http_client else None
        if client is None:
            # No shared client — create a temporary one
            async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as c:
                resp = await c.post(tts_url, json=forward_body, timeout=180.0)
        else:
            try:
                # Use shared client directly without entering/closing it
                resp = await client.post(tts_url, json=forward_body, timeout=180.0)
            except RuntimeError:
                # Shared client was closed by another handler — fall back to temp
                async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as c:
                    resp = await c.post(tts_url, json=forward_body, timeout=180.0)
    except httpx.ConnectError as e:
        logger.error("TTS server unreachable at %s: %s", tts_url, e)
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "type": "tts_error",
                    "code": "tts_server_unreachable",
                    "message": f"TTS server unreachable: {e}",
                },
                "status": 502,
                "path": "/v1/audio/speech",
            },
        )
    except httpx.TimeoutException as e:
        logger.error("TTS server timeout at %s: %s", tts_url, e)
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "type": "tts_error",
                    "code": "tts_server_timeout",
                    "message": f"TTS server timeout: {e}",
                },
                "status": 502,
                "path": "/v1/audio/speech",
            },
        )
    except Exception as e:
        logger.exception("Unexpected error forwarding TTS request to %s", tts_url)
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "type": "tts_error",
                    "code": "tts_server_error",
                    "message": f"TTS server error: {e}",
                },
                "status": 502,
                "path": "/v1/audio/speech",
            },
        )

    # Check for backend HTTP errors (>=400) and return structured 502
    if resp.status_code >= 400:
        try:
            root_body = json.loads(resp.content.decode("utf-8", errors="replace"))
        except Exception:
            root_body = resp.content.decode("utf-8", errors="replace")
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "type": "tts_error",
                    "code": "tts_server_error",
                    "message": f"TTS server returned HTTP {resp.status_code}",
                },
                "status": 502,
                "path": "/v1/audio/speech",
                "root_cause": {
                    "backend_status_code": resp.status_code,
                    "backend_body": root_body,
                },
            },
        )

    # Return the audio response from tts-server
    content_type = resp.headers.get("content-type", "audio/wav")
    headers = {}
    if voice_substituted:
        headers["Warning"] = (
            f'299 proxy "voice=\'{original_voice}\' not recognized, '
            f"using default '{_DEFAULT_VOICE}'"
        )
    return Response(
        content=resp.content,
        media_type=content_type,
        status_code=resp.status_code,
        headers=headers or None,
    )
