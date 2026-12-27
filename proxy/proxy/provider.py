
# <!-- REFACTOR-LP-0MXI7UXW9003EV0L
# smell: unused_import
# severity: critical
# description: Undefined name `pricing_tokens`
# -->

# <!-- REFACTOR-LP-0MSI4ZIF60064EOR
# smell: modernization
# severity: medium
# description: Use format specifiers instead of percent format
# -->
"""
Provider Module

Provider resolution and fallback logic for model requests.

Provides:
- `resolve_provider()`: Select the next available provider for a model config
- `proxy_with_remote_fallback()`: Remote provider fallback loop
- Cooldown tracking: Mark providers as temporarily unavailable after failures
- Timed access: Skip providers outside their configured `available_times` UTC
  windows (LP-0MS4ETBNO0022QAC)
- Availability persistence: provider cooldowns and usage-limit account
  quarantine survive proxy restarts via `proxy/provider-state.json`
  (LP-0MUI6KB67005X44B)
- Residency refusals: a `routing_resident_prefix` decision reports a closed
  `measurement=` vocabulary — `measured` or one of the enumerated
  `unavailable:` causes (`no_slot`, `no_prior_measurement`, `stale_view`,
  `capture_disabled`; see :data:`MEASUREMENT_VOCABULARY`) — and a
  `resident_prefix_insufficient` line additionally names its
  `residency_cause=` (`foreign_lease` / `not_resident` / `measured_zero`; see
  :data:`RESIDENCY_CAUSE_VOCABULARY`), so a refusal is self-explaining
  (LP-0MXB3EN05005IIVL)
"""

import asyncio
import inspect
import json
import logging
import math
import os
import re
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse

from proxy import (
    admission_reserve,
    cold_start,
    fingerprint_backoff,
    local_deferral,
    quota_pacing,
    quota_state,
)

#: The single source of truth for the ``X-Local-Preference`` vocabulary and its
#: parser (LP-0MVSHWYVE005MS16 AC4). ``PREF_LOCAL_ONLY`` is imported only as the
#: **observability** token the refusal log line keeps emitting (byte-identical
#: log contract); every routing comparison uses the canonical pin-local value
#: ``PREF_LOCAL_PREFERRED``, so an alias-normalised ``local-only`` request still
#: hits the same choke points (AC5).
from proxy.admission_reserve import (
    CAPACITY_TOO_LARGE,
    DEFAULT_PREFERENCE,
    LOCAL_FALLBACK_DEFERRAL_EXHAUSTED,
    LOCAL_FALLBACK_TOO_LARGE,
    PREF_LOCAL_ONLY,
    PREF_LOCAL_PREFERRED,
    PREF_REMOTE_OK,
    LocalPreferenceRetiredError,
    parse_preference,
    retired_preference_body,
)
from proxy.disconnect_reaper import mark_stream_internally_discarded
from proxy.local_route_starvation import (
    LOCAL_ROUTE_REASON_PROVIDER_COOLDOWN,
    record_local_route_arm,
)

# ``_coerce_enabled`` is reused deliberately (LP-0MW81DJZ60049X5W): it is the
# *single* enable-switch vocabulary (bool / 0-1 / "true"|"false"|"yes"|"no"|"on"|
# "off") shared by the operator-facing rollback switches, so a second copy in
# this module could drift from it.
from proxy.measured_cache_abort import MEASURED_CACHE_DEFICIT_REASON, _coerce_enabled
from proxy.observability import (
    RESIDENCY_REFRESH_OUTCOME_ABSENT,
    RESIDENCY_REFRESH_OUTCOME_VOCABULARY,
    _arm_local_backend_unreachable,
    _is_connection_refused,
    _local_backend_unreachable_remaining_seconds,
    _record_backend_signal,
    residency_refresh_outcome,
)
from proxy.priority import (
    PRIORITY_HIGH,
    PRIORITY_LOW,
    VALID_PRIORITIES,
    apply_local_preference,
    effective_chain_for_request,
    priority_routing_profile,
    request_priority,
)
from proxy.provider_budget import (
    RATE_LIMIT_WINDOW_SECONDS,
    acquire_provider_budget,
    affinity_ttl_seconds,
    record_provider_affinity,
)

# Per-turn correlation id stamped on every structured line this module emits
# (LP-0MVMBM467005BT4A).
from proxy.turn_id import bind_turn_id, turn_field
from proxy.utils import _is_empty_response

logger = logging.getLogger("llama-proxy.provider")


def _maybe_record_provider_affinity(
    provider_cfg: dict,
    session_id: str | None,
    response,
    config: dict | None = None,
    model_config: dict | None = None,
) -> None:
    """Record session -> gated-entry affinity after a successful dispatch.

    The free-tier budget gate (LP-0MVDQ1GMO00801PL) only lets a session *wait*
    for capacity if that session was already served by the entry, so the record
    must reflect a real success: a 4xx/5xx response (e.g. the upstream 429 that
    proves the allowance is spent) must never create affinity. Entries without
    ``rate_limit_rpm`` are not gated and record nothing.

    The TTL resolves through the same precedence as the gate itself
    (entry ``budget`` > ``models.<name>.budget`` > ``server.*`` > default,
    LP-0MVDVK5TM004TQQV), so the recorded affinity lifetime always matches the
    model whose request created it.
    """
    try:
        if int(getattr(response, "status_code", 0) or 0) >= 400:
            return
        if int(provider_cfg.get("rate_limit_rpm", 0) or 0) <= 0:
            return
        record_provider_affinity(
            session_id,
            str(provider_cfg.get("name") or ""),
            config,
            ttl_seconds=affinity_ttl_seconds(
                config, model_config=model_config, provider_cfg=provider_cfg
            ),
        )
    except Exception:  # pragma: no cover - affinity is best-effort telemetry
        pass


def _budget_diagnostics(decision) -> dict[str, str]:
    """Budget knob provenance for an attempt diagnostic entry.

    Returns ``{"budget_source": "reserve_ratio@model"}`` when a
    ``models.<name>.budget`` or entry ``budget`` block supplied any effective
    knob, and ``{}`` when the server config / built-in defaults decided — so a
    config without ``budget`` blocks records exactly the same diagnostics as
    before (LP-0MVDVK5TM004TQQV AC3/AC6).
    """
    label = getattr(decision, "source_label", "")
    return {"budget_source": label} if label else {}

# ---------------------------------------------------------------------------
# Cooldown / circuit-breaker state
# ---------------------------------------------------------------------------

# In-memory cooldown tracking: provider_name -> expiry_timestamp (seconds since epoch)
_provider_unavailable_until: dict[str, float] = {}

#: Clock seam (LP-0MWL58KAK003JZ41): tests override this to drive cooldown
#: expiry deterministically; production reads ``time.time`` via the wrapper.
def _cooldown_now() -> float:
    return time.time()


# Consecutive failure count for exponential backoff: provider_name -> count
# Incremented on each failure, reset to 0 on success.
_provider_failure_count: dict[str, int] = {}

# ---------------------------------------------------------------------------
# Sibling-fallback circuit breaker (LP-0MTPMF03P0046MFG)
#
# Tracks consecutive empty_response/stall failures per provider across
# retry cycles. When the count exceeds the configured threshold within
# the sliding window, the provider is marked unavailable for an extended
# cooldown so the retry cycle permanently skips it and tries siblings.
#
# State is in-memory (no persistence), consistent with the existing
# cooldown mechanism.
# ---------------------------------------------------------------------------

# Consecutive empty/stall failure count: provider_name -> count
_sibling_failure_count: dict[str, int] = {}

# Timestamp (monotonic) when the current consecutive-failure streak began
# for a provider. Reset when the streak clears.
_sibling_failure_streak_start: dict[str, float] = {}

# Exponential backoff constants (remote providers only)
_BACKOFF_BASE_SECONDS = 1.0
_BACKOFF_MAX_SECONDS = 45.0

# Empty-response cooldown cap (LP-0MTVPJBF0001SQF4): empty responses are
# typically transient gateway quirks, not hard endpoint failures, so cap
# their effective cooldown at a short bound (default 10s). Retry-After
# headers still override upward.
_EMPTY_RESPONSE_MAX_COOLDOWN_SECONDS = 10.0

# FreeUsageLimitError cooldown: 3 hours (10800 seconds) by default.
# Applied when upstream returns HTTP 429 with error.type = "FreeUsageLimitError"
# See LP-0MRGU0I91006ODFD for details. The per-provider overrides
# (LP-0MSMCM5UG00378G8) were retired when the last free-tier provider
# was removed from all chains (LP-0MT652JRM004ZLSI).
_FREE_USAGE_LIMIT_COOLDOWN_SECONDS = 10800

# Usage-limit reset tracking (LP-0MSLJPOCC0001ROJ): failure-domain key ->
# absolute epoch timestamp when the usage limit resets (including the
# 2-minute safety margin). Providers in a domain with a pending usage reset
# are skipped by every routing decision until the reset time passes.
_usage_reset_at: dict[str, float] = {}

# Accounts whose quarantine duration was GUESSED from ``metadata.limitName``
# alone — the upstream 429 carried no explicit "Resets in ..." duration. A
# period name is a weak signal (all observed opencode 429s are duration-less),
# so guessed quarantines are (a) capped to a short window and (b) never
# persisted: an account that recovered must not stay locked out for weeks
# after a restart (LP-0MUQTCMW2001VXH8).
_usage_reset_guessed: set[str] = set()

# Account key -> the quota window (``rolling`` / ``weekly`` / ``monthly``)
# whose own reset bounded the quarantine, or absent when the quarantine came
# from an explicit message duration, an x-ratelimit header, or legacy state.
# The window is what makes a quarantine revalidatable: as soon as a fresh
# ``/v1/usage`` poll shows that window lifted, the quarantine is cleared, so
# an account can never stay locked out past its own window
# (LP-0MVPAE77Z002VGIA AC7/AC11).
_usage_reset_window: dict[str, str] = {}

# 2-minute safety margin added to the computed usage-limit reset time so a
# clock-skewed upstream does not start re-serving 429s the moment the limit
# nominally resets.
_USAGE_LIMIT_RESET_MARGIN_SECONDS = 120

# Fallback durations per metadata.limitName when the upstream message carries
# no explicit "Resets in ..." duration (daily/weekly/monthly periods). These
# are the FALLBACK-ONLY guess for an ``opencode-*`` account whose fresh quota
# snapshot is unavailable (stale/absent/disabled): with a fresh snapshot the
# authoritative ``/v1/usage`` ``seconds_to_reset`` wins (LP-0MVF7MPZN009GOJB).
_PERIOD_DEFAULT_SECONDS = {
    "daily": 24 * 3600,
    "weekly": 7 * 24 * 3600,
    "monthly": 30 * 24 * 3600,
}

# Upper bound applied to a GUESSED (period-name-only) quarantine. The full
# period (up to 30 days) is never used without an explicit duration from the
# gateway; a guess is capped at this short window. Override with
# ``server.usage_limit_guess_cap_seconds`` or the env var below
# (LP-0MUQTCMW2001VXH8).
_USAGE_LIMIT_GUESS_MAX_SECONDS = 24 * 3600
_USAGE_LIMIT_GUESS_CAP_ENV = "LLAMA_PROXY_USAGE_LIMIT_GUESS_CAP_SECONDS"

# Self-healing probe: re-validate a guessed quarantine at most once per this
# interval per account, so a recovered account is reintroduced promptly
# without hammering the upstream on every request.
_USAGE_LIMIT_PROBE_INTERVAL_SECONDS = 300.0
_usage_limit_last_probe: dict[str, float] = {}

# Per-probe request timeout (seconds). A probe must never hang a request.
_USAGE_LIMIT_PROBE_TIMEOUT_SECONDS = 15.0

# Injectable probe transport: an async ``(provider_cfg) -> bool`` returning
# True when the account is usable again. Left ``None`` in production (the
# httpx default is used); tests replace it to avoid real network calls.
_usage_limit_probe_transport: Callable[[dict], Awaitable[bool]] | None = None

# ---------------------------------------------------------------------------
# Provider availability persistence (LP-0MUI6KB67005X44B)
#
# Provider availability is process state: upstream cooldowns
# (_provider_unavailable_until) and usage-limit account quarantine
# (_usage_reset_at) previously lived only in memory, so every proxy restart
# wiped them and re-exposed an already-exhausted upstream. Both maps are
# persisted to a small versioned JSON document beside proxy/.mode and
# restored on startup.
#
# Scope boundary: _provider_failure_count (the exponential-backoff counter)
# and the sibling-failure / local-400 streak state are deliberately NOT
# persisted — backoff restarts at its base interval after a restart and those
# counters are cheap to re-learn.
#
# The write path is atomic (temp file + os.replace) and runs only on the cold
# path (a provider failing / an upstream 429). The read path is
# corruption-tolerant: any error leaves the maps empty and never blocks
# startup.
# ---------------------------------------------------------------------------

# On-disk schema version for the persisted provider-availability document.
# Version 2 adds the optional ``usage_reset_window`` companion map; version-1
# documents are still read (their quarantine entries simply carry no window
# metadata, LP-0MVPAE77Z002VGIA AC11).
_PROVIDER_STATE_VERSION = 2

# Environment override for the state-file path (used by tests and non-default
# deployments). When unset, the file lives beside proxy/.mode.
_PROVIDER_STATE_FILE_ENV = "LLAMA_PROXY_PROVIDER_STATE_FILE"

# Top-level keys of the persisted document.
_PROVIDER_STATE_COOLDOWNS_KEY = "provider_unavailable_until"
_PROVIDER_STATE_QUARANTINE_KEY = "usage_reset_at"

# Optional companion map (version 2+): account key -> the quota window whose
# reset produced the quarantine. A version-1 payload has no such map, so its
# entries carry no window metadata and are revalidated as legacy entries
# (cleared by the first poll that shows no window exhausted).
_PROVIDER_STATE_QUARANTINE_WINDOWS_KEY = "usage_reset_window"


def default_provider_state_file() -> Path:
    """Return the persisted provider-availability state-file path.

    Defaults to ``proxy/provider-state.json`` (beside ``proxy/.mode`` and
    ``proxy/grandfathering-state.json``). Override with the
    ``LLAMA_PROXY_PROVIDER_STATE_FILE`` environment variable.
    """
    override = os.environ.get(_PROVIDER_STATE_FILE_ENV)
    if override:
        return Path(override)
    return Path(__file__).parent.parent / "provider-state.json"


def _prune_expired_expiries(
    mapping: dict[str, float], now: float
) -> dict[str, float]:
    """Return a copy of *mapping* without entries expired at *now*."""
    return {key: expiry for key, expiry in mapping.items() if expiry > now}


def save_provider_state(path: str | Path | None = None) -> None:
    """Persist provider cooldowns and usage-limit quarantine atomically.

    Serialises both availability maps to a versioned JSON document and writes
    it via a temp file in the target directory plus ``os.replace`` so a
    concurrent reader never observes a partial file. Already-expired entries
    are excluded from the payload so the file does not grow with stale keys.

    Version 2 additionally writes ``usage_reset_window`` — the quota window
    each persisted quarantine was derived from — for the accounts that are
    actually written, so a restarted proxy can still revalidate (and clear) a
    window-derived quarantine as soon as that window is reported lifted
    (LP-0MVPAE77Z002VGIA AC7/AC11).

    The write is synchronous: callers invoke it on the cold path (a provider
    failing or an upstream 429), where a small atomic write is inexpensive.
    A failure is raised to the caller, which is expected to persist
    best-effort without letting the error reach the routing path.

    Args:
        path: Target state-file path (defaults to
            :func:`default_provider_state_file`).
    """
    target = Path(path) if path else default_provider_state_file()
    now = time.time()
    # Guessed (period-name-only) quarantines are deliberately NOT persisted:
    # they are weak evidence and must not outlive a restart as a long-lived
    # lockout. Only explicit-duration quarantines are written
    # (LP-0MUQTCMW2001VXH8).
    persistable_quarantine = {
        key: expiry
        for key, expiry in _usage_reset_at.items()
        if key not in _usage_reset_guessed
    }
    payload = {
        "version": _PROVIDER_STATE_VERSION,
        _PROVIDER_STATE_COOLDOWNS_KEY: _prune_expired_expiries(
            _provider_unavailable_until, now
        ),
        _PROVIDER_STATE_QUARANTINE_KEY: _prune_expired_expiries(
            persistable_quarantine, now
        ),
        _PROVIDER_STATE_QUARANTINE_WINDOWS_KEY: {
            key: window
            for key, window in _usage_reset_window.items()
            if key in persistable_quarantine
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=target.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _coerce_expiry_map(raw: Any) -> dict[str, float]:
    """Coerce a persisted mapping to ``{str: float}``, dropping bad entries.

    A non-dict payload, a non-string key, or a non-numeric expiry is skipped
    rather than raising, so a single malformed entry never discards the rest
    of the map.
    """
    if not isinstance(raw, dict):
        return {}
    result: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        result[key] = float(value)
    return result


def _coerce_window_map(raw: Any) -> dict[str, str]:
    """Coerce persisted quarantine-window metadata to ``{account: window}``.

    Each value must identify one of the quota windows (case/whitespace
    normalised via :func:`proxy.quota_state.window_for_limit_name`); unknown
    or malformed values are dropped rather than raising, so a stale or foreign
    entry never resurrects a wrong-window lockout.
    """
    if not isinstance(raw, dict):
        return {}
    result: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            continue
        window = quota_state.window_for_limit_name(value)
        if window is None:
            continue
        result[key] = window
    return result


def load_provider_state(path: str | Path | None = None) -> tuple[int, int]:
    """Restore provider cooldowns and usage-limit quarantine from disk.

    Reads the state file written by :func:`save_provider_state`, drops any
    entry whose absolute epoch expiry is at or before ``time.time()``, and
    installs the remainder into the module-level maps. Both maps are replaced
    (not merged) so a reload is deterministic. The optional
    ``usage_reset_window`` map (schema version 2, LP-0MVPAE77Z002VGIA) is
    restored alongside the quarantine and pruned to the accounts that survived
    the expiry check; a version-1 payload simply restores no window metadata,
    leaving its entries revalidatable as legacy entries.

    Corruption tolerance: a missing, unreadable, malformed, non-dict, or
    foreign-version file restores whatever valid entries it contains and logs a
    warning; a malformed entry is skipped while valid siblings survive. This
    function never raises.

    Args:
        path: Source state-file path (defaults to
            :func:`default_provider_state_file`).

    Returns:
        ``(restored_cooldowns, restored_quarantine)`` — the number of entries
        restored into each map.
    """
    target = Path(path) if path else default_provider_state_file()
    now = time.time()
    cooldowns: dict[str, float] = {}
    quarantine: dict[str, float] = {}
    windows: dict[str, str] = {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning(
            "provider-state: no state file at %s; starting with empty "
            "cooldown/quarantine state",
            target,
        )
        raw = None
    except (OSError, ValueError) as exc:
        logger.warning(
            "provider-state: ignoring unreadable state file %s: %s",
            target,
            exc,
        )
        raw = None
    else:
        if not isinstance(raw, dict):
            logger.warning(
                "provider-state: ignoring malformed state file %s "
                "(top-level payload is not an object)",
                target,
            )
            raw = None

    if isinstance(raw, dict):
        cooldowns = _prune_expired_expiries(
            _coerce_expiry_map(raw.get(_PROVIDER_STATE_COOLDOWNS_KEY)), now
        )
        quarantine = _prune_expired_expiries(
            _coerce_expiry_map(raw.get(_PROVIDER_STATE_QUARANTINE_KEY)), now
        )
        # Window metadata is additive (schema v2): a version-1 payload has no
        # such key, and each value must name a real window. Entries that do
        # not survive the expiry prune are dropped from the window map too, so
        # the two maps never disagree about which accounts are quarantined.
        windows = _coerce_window_map(raw.get(_PROVIDER_STATE_QUARANTINE_WINDOWS_KEY))
        windows = {key: w for key, w in windows.items() if key in quarantine}

    _provider_unavailable_until.clear()
    _provider_unavailable_until.update(cooldowns)
    _usage_reset_at.clear()
    _usage_reset_at.update(quarantine)
    _usage_reset_window.clear()
    _usage_reset_window.update(windows)
    # Loaded entries are always explicit/hard (guessed quarantines are never
    # persisted), so no stale guessed markers survive a reload.
    _usage_reset_guessed.clear()
    _usage_limit_last_probe.clear()

    logger.info(
        "provider-state: restored %d cooldown entries and %d usage-limit "
        "quarantine entries from %s",
        len(cooldowns),
        len(quarantine),
        target,
    )
    return len(cooldowns), len(quarantine)


def _persist_provider_state_best_effort() -> None:
    """Persist the availability maps, swallowing (but logging) any failure.

    Called on the cold path — a provider failing or an upstream 429. The write
    must never raise into the routing/fallback path: a failed persist only
    means the cooldown/quarantine is lost on the next restart, which is no
    worse than the pre-persistence behaviour.
    """
    try:
        save_provider_state()
    except Exception:
        logger.warning(
            "provider-state: failed to persist availability state",
            exc_info=True,
        )


# ---------------------------------------------------------------------------
# Default sibling-fallback constants
# ---------------------------------------------------------------------------

# Default number of consecutive empty/stall failures before triggering
# an extended cooldown that forces the retry cycle to skip this provider.
_DEFAULT_SIBLING_FALLBACK_THRESHOLD = 2

# Default extended cooldown duration (seconds) applied when the sibling-
# fallback threshold is exceeded. This is much longer than the standard
# provider cooldown so the retry cycle permanently skips the failing
# provider and tries siblings instead of repeatedly hitting the same one.
_DEFAULT_SIBLING_FALLBACK_COOLDOWN_SECONDS = 600  # 10 minutes

# Sliding window (seconds) for the consecutive-failure streak. If a
# provider has no failures for longer than this window, the streak
# is considered stale and resets.
_DEFAULT_SIBLING_FALLBACK_WINDOW_SECONDS = 600  # 10 minutes

# ---------------------------------------------------------------------------
# Deterministic local HTTP 400 escalation (LP-0MTXEBQ4E001BMI2)
#
# A local 4xx is treated as a request-shape incompatibility: same-request
# fallback to the next provider WITHOUT local cooldown (transient one-off
# noise must stay cheap — AC4). But a 400 that repeats turn after turn for
# the SAME session on the SAME history is deterministic — compacted history
# that llama-server rejects every time — and would otherwise route remote
# silently forever. These streaks escalate to a visible WARNING + dedicated
# metric once they cross the threshold.
#
# State is in-memory (no persistence), consistent with the sibling-failure
# and cooldown mechanisms, and bounded by a stale-entry prune.
# ---------------------------------------------------------------------------

# Consecutive local-400 count per (session_id, provider): the number of
# consecutive same-session local 400s within the sliding window.
_local_http_400_streaks: dict[tuple[str, str], dict[str, float | int]] = {}

# Repeat threshold: the 2nd same-session local 400 within the window is
# already 'turn after turn' — escalate.
_DETERMINISTIC_LOCAL_400_THRESHOLD = 2

# Sliding window (seconds) for the local-400 streak before it resets.
_DETERMINISTIC_LOCAL_400_WINDOW_SECONDS = 600.0  # 10 minutes

# Upper bound on tracked (session, provider) streak entries before pruning
# stale ones (avoids unbounded growth on many short sessions).
_MAX_LOCAL_HTTP_400_STREAK_ENTRIES = 1000

# Per-prompt-fingerprint backoff ladder (LP-0MW95BCVV004LO0K): a local 400
# that repeats on a byte-identical history backs *that history* off
# exponentially (1 min -> 5 min -> 15 min cap) instead of being re-dispatched
# every turn. The ladder itself lives in ``proxy.fingerprint_backoff`` so there
# is one source of truth; these aliases are the names the 400 path reads.
# Deliberately NOT called ``_BACKOFF_MAX_SECONDS``: that name already caps
# *provider* cooldown at 45 s above, and reusing it would silently stretch
# cooldowns to 15 minutes.
_FINGERPRINT_BACKOFF_INITIAL_SECONDS = fingerprint_backoff.BACKOFF_INITIAL_SECONDS
_FINGERPRINT_BACKOFF_MAX_SECONDS = fingerprint_backoff.BACKOFF_MAX_SECONDS

# ---------------------------------------------------------------------------
# Timed access to models (LP-0MS4ETBNO0022QAC)
#
# Provider entries may carry an optional ``available_times`` list of
# "HH:MM-HH:MM" windows (interpreted in UTC, end exclusive, overnight ranges
# wrap past midnight). A provider whose current UTC time is outside all of its
# windows is skipped during fallback resolution exactly like a provider in
# cooldown. Providers without ``available_times`` remain unrestricted
# (backward compatible).
#
# Malformed window strings are logged and treated as unrestricted (fail-open)
# so a config typo never breaks proxy startup.
# ---------------------------------------------------------------------------

# Lazy parse cache: tuple(raw window strings) -> tuple((start_min, end_min), ...)
# or None when the provider is unrestricted. Keyed by the raw strings so the
# unhashable provider dict is never used as a key.
_NOT_CACHED = object()
_WINDOW_PARSE_CACHE: dict[tuple[str, ...], tuple[tuple[int, int], ...] | None] = {}

# ---------------------------------------------------------------------------
# Three-tier retry system (LP-0MRE8G94H005ZBLV, LP-0MRFEXXVC001RYKB)
#
# The proxy has three layers of retry for remote upstream requests:
#
# Tier 1 — Per-stream retries (proxy_remote.py:_handle_remote_streaming)
#   - Fires on upstream stall (idle timeout) or httpx ReadTimeout
#   - Bounded exponential backoff: base_delay * 2^attempt, capped at max_delay
#   - Configurable via server.upstream_retry_* config keys
#   - After max_attempts exhausted, yields finish_reason:error and the
#     caller (provider.py fallback chain) routes to the next provider
#   - Total max wait time approximates: sum of capped backoff delays
#
# Tier 2 — Provider-level cooldown (provider.py)
#   - Applied after a provider fails (Tier 1 exhausted or other failure)
#   - Provider is marked unavailable for cooldown_seconds
#   - Uses its own exponential backoff via _provider_failure_count
#   - Configurable via server.provider_cooldown_seconds
#
# Tier 3 — Cross-request stall circuit breaker
#           (stall_circuit_breaker.py:_check_stall_circuit_breaker)
#   - Tracks stall frequency per provider within a sliding time window
#   - When stall count exceeds threshold within window, marks provider
#     unavailable via the same Tier 2 cooldown mechanism
#   - Configurable via server.upstream_stall_window_seconds,
#     server.upstream_stall_threshold, server.upstream_stall_cooldown_seconds
#   - Default: 3 stalls within 300s window triggers 180s cooldown
#
# Interaction:
#   Tier 1 retries fire first for streaming connections that stall.
#   If Tier 1 exhausts (max retries reached), the stall circuit breaker
#   (Tier 3) records the stall. If the threshold is exceeded across
#   requests, the provider is marked unavailable via Tier 2 cooldown.
#   For non-streaming errors (e.g., HTTP 4xx/5xx), Tier 1 is bypassed
#   and Tier 2 cooldown applies directly.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Cached-tokens-based routing state for smart routing
# (LP-0MRP44W7I0085I6N)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Routing-hop counter (LP-0MVI2VRT2000V1AP AC5)
# ---------------------------------------------------------------------------
# Per-session count of provider *transitions* (local↔remote, remote↔remote).
# One routing-thrash case (LP-0MVI2VRT2000V1AP) alternated local↔remote seven
# times in twelve minutes; without a counter that is only visible by reading
# raw log lines by hand. ``note_routing_hop`` returns the session's new hop
# count (0 = same provider as last time) and emits a ``routing_hop`` log line
# only when the provider actually changes, so the count is a direct aggregate.
#
# ``_last_routing_hop``: (model, session) -> (last_provider, hops).
_last_routing_hop: dict[tuple[str, str], tuple[str, int]] = {}
_MAX_ROUTING_HOP_ENTRIES = 1000


def note_routing_hop(
    session_id: str | None,
    provider_name: str | None,
    *,
    model_name: str | None = None,
    **context,
) -> int:
    """Record the provider a request was served by; return its hop count.

    Returns the number of provider transitions observed for the session so
    far (0 for the first sighting). A ``routing_hop`` log line is emitted only
    when the provider changes, carrying ``from``/``to``/``hops`` plus any
    keyword *context* (e.g. ``reason=``), so the usage analysis can count
    thrash per session without re-deriving it from stream lines.
    """
    if not session_id or not provider_name:
        return 0
    key = (str(model_name or ""), session_id)
    previous, hops = _last_routing_hop.get(key, ("", 0))
    if previous == provider_name:
        return hops
    hops = hops + 1 if previous else 0
    if key not in _last_routing_hop and len(_last_routing_hop) >= _MAX_ROUTING_HOP_ENTRIES:
        try:
            _last_routing_hop.pop(next(iter(_last_routing_hop)), None)
        except StopIteration:
            pass
    _last_routing_hop[key] = (provider_name, hops)
    try:
        extra = " ".join(f"{k}={v}" for k, v in context.items() if v is not None)
        logger.info(
            "routing_hop session=%s from=%s to=%s hops=%d%s%s",
            session_id,
            previous or "none",
            provider_name,
            hops,
            f" {extra}" if extra else "",
            turn_field(),
        )
    except Exception:  # pragma: no cover - defensive
        pass
    return hops


# ---------------------------------------------------------------------------
# Per-session fallback-attempt counter (LP-0MVMBMSWR0036RES AC2)
# ---------------------------------------------------------------------------
# Every ``Fallback triggered`` line carries ``session=<uuid|unknown> attempt=N``
# so two fallbacks from the same session in the same second are distinguishable
# (the log timestamp only has millisecond resolution and two cycles can emit in
# the same millisecond). ``N`` is the session's 1-based fallback ordinal: it
# keeps increasing across requests, so it is unique per session.
#
# ``_fallback_attempts``: session key -> number of fallback lines emitted.
_fallback_attempts: dict[str, int] = {}
_MAX_FALLBACK_ATTEMPT_ENTRIES = 1000


def _next_fallback_attempt(session_id: str | None) -> int:
    """Return the next fallback ordinal for *session_id* (1-based).

    Sessions without a resolvable UUID share the ``"unknown"`` key, so even
    session-less fallbacks stay individually numbered.
    """
    key = session_id or "unknown"
    attempt = _fallback_attempts.get(key, 0) + 1
    if key not in _fallback_attempts and len(_fallback_attempts) >= _MAX_FALLBACK_ATTEMPT_ENTRIES:
        try:
            _fallback_attempts.pop(next(iter(_fallback_attempts)), None)
        except StopIteration:  # pragma: no cover - defensive
            pass
    _fallback_attempts[key] = attempt
    return attempt


def _fallback_budget_evidence(budget: Any) -> dict[str, Any] | None:
    """Snapshot the budget evidence of a refused/waiting budget decision.

    ``provider_budget.BudgetDecision`` already carries the numbers the budget
    gate used (``limit_rpm``/``remaining``/``waited_seconds``); the fallback
    line re-emits them so a ``provider_budget_exhausted`` fallback is auditable without
    replaying the gate (LP-0MVMBMSWR0036RES AC3).
    """
    if budget is None:
        return None
    try:
        return {
            "limit": int(getattr(budget, "limit_rpm", 0) or 0),
            "remaining": int(getattr(budget, "remaining", 0) or 0),
            "waited": round(float(getattr(budget, "waited_seconds", 0.0) or 0.0), 3),
        }
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


#: Request attribute holding the precise governing reason behind a local
#: refusal that the recorded fallback token names coarsely (``local_admission_guard``).
LOCAL_GOVERNING_REASON_ATTR = "_local_governing_reason"

#: Additive local-refusal evidence fields emitted on the per-request
#: ``local_preference_resolved`` line and the ``Fallback triggered`` line.
LOCAL_REFUSAL_LOG_FIELDS = (
    "governing_reason",
    "estimated_tokens",
    "new_tokens",
    "budget_tokens",
)


def _local_refusal_log_fields(
    request,
    *,
    reason: str | None = None,
    require_recorded_match: bool = False,
) -> dict[str, Any]:
    """Return the additive local-refusal fields for the log line being built.

    The coarse ``local_admission_guard`` token stays in ``reason=`` for existing
    consumers; ``governing_reason=`` names the precise token that actually
    refused (``prefill_budget_exceeded``, ``eta_exceeds_budget_direct``, ...),
    and the token counts the guard compared (``estimated_tokens`` /
    ``new_tokens`` / ``budget_tokens``) travel alongside it so one line is
    self-contained.

    With *require_recorded_match* the fields are returned only when *reason* is
    the reason recorded on the request — that keeps a remote-to-remote fallback
    (e.g. ``reason=HTTP 502``) from claiming a local refusal recorded earlier in
    the same turn. Best-effort: returns ``{}`` on any error.
    """
    try:
        if request is None:
            return {}
        recorded = getattr(request, "_local_fallback_reason", None)
        if require_recorded_match:
            if not recorded or recorded != reason:
                return {}
            governing = getattr(request, LOCAL_GOVERNING_REASON_ATTR, None) or recorded
        else:
            if not reason or reason == "none":
                return {}
            governing = (
                getattr(request, LOCAL_GOVERNING_REASON_ATTR, None)
                or recorded
                or reason
            )
        fields: dict[str, Any] = {"governing_reason": str(governing)}
        evidence = getattr(request, LOCAL_FALLBACK_TOKEN_EVIDENCE_ATTR, None)
        if isinstance(evidence, dict):
            for key in ("estimated_tokens", "new_tokens", "budget_tokens"):
                value = evidence.get(key)
                if value is not None:
                    try:
                        fields[key] = int(value)
                    except (TypeError, ValueError):
                        continue
        return fields
    except Exception:  # pragma: no cover - observability is best-effort
        return {}


def _fallback_evidence(
    session_id: str | None,
    reason: str | None,
    budget: dict[str, Any] | None = None,
    request=None,
) -> str:
    """Build the trailing ``key=value`` evidence for a ``Fallback triggered`` line.

    Always carries ``session=`` (``unknown`` when the request had no session
    UUID) and ``attempt=``. When *reason* is budget-driven (``provider_budget_exhausted*``)
    and *budget* holds the snapshot, it also carries the budget evidence
    (``limit=``/``remaining=``/``waited=``). When the fallback is a recorded
    local refusal, the additive local-refusal evidence
    (:func:`_local_refusal_log_fields`: ``governing_reason=`` plus the token
    counts the refusal compared) follows, before the trailing ``turn=``.
    Appended **after** ``reason=``, which is why every end-anchored consumer
    regex was updated in the same change (LP-0MVMBMSWR0036RES AC4).
    """
    parts = [
        f"session={session_id or 'unknown'}",
        f"attempt={_next_fallback_attempt(session_id)}",
    ]
    if budget and (reason or "").startswith("provider_budget_exhausted"):
        parts.append(f"limit={budget.get('limit', 0)}")
        parts.append(f"remaining={budget.get('remaining', 0)}")
        parts.append(f"waited={float(budget.get('waited', 0.0)):.3f}")
    local_fields = _local_refusal_log_fields(
        request, reason=reason, require_recorded_match=True
    )
    for key in LOCAL_REFUSAL_LOG_FIELDS:
        if key in local_fields:
            parts.append(f"{key}={local_fields[key]}")
    # Per-turn correlation id (LP-0MVMBM467005BT4A AC1): carried on every
    # ``Fallback triggered`` line so the hop is attributable to one turn without
    # FIFO/nearest-line heuristics. Appended last so every existing field — and
    # every end-anchored consumer regex — is unchanged.
    turn = turn_field()
    if turn:
        parts.append(turn.strip())
    return " " + " ".join(parts)


# Per-(model, session) cached-tokens ratio: (model_name, session_id) -> ratio.
# The ratio is cached_tokens / prompt_tokens from the last local response.
# A ratio of 1.0 means ALL tokens were cached (fully warm).
# A ratio < 1 means at least some tokens needed recomputation (cache partially
# or fully cold).
# When no entry exists, defaults to 0.0 (cold - conservative).
_last_cached_ratio: dict[tuple[str, str], float] = {}

# Maximum number of entries in _last_cached_ratio to prevent unbounded growth.
_MAX_CACHED_RATIO_ENTRIES = 1000

# Where each ratio came from — recorded alongside the ratio so the proxy can
# label restored-prefix wins separately from genuine prompt-cache hits
# (LP-0MVGD9YXH008O304 AC4).  Values: ``"usage"`` (measured on a previous local
# response), ``"save"`` (slot snapshot saved, no usage data), ``"restored"``
# (seeded from a persisted slot snapshot — see ``proxy/slot_cache_ratio.py``).
_CACHED_RATIO_SOURCE_USAGE = "usage"
_CACHED_RATIO_SOURCE_SAVE = "save"
_cached_ratio_source: dict[tuple[str, str], str] = {}


def set_cached_ratio(
    model_name: str,
    session_id: str | None,
    ratio: float,
    source: str = _CACHED_RATIO_SOURCE_USAGE,
) -> None:
    """Record a pre-computed cached-tokens ratio for a (model, session) pair.

    The ratio is clamped to ``[0.0, 1.0]``; the *source* label is stored so
    observability can distinguish a restored slot-prefix credit
    (``"restored"``) from a measured prompt-cache hit (``"usage"``).

    To prevent unbounded memory growth, both dicts are capped at
    ``_MAX_CACHED_RATIO_ENTRIES``. When the cap is reached, the oldest entry
    (first inserted) is evicted.
    """
    if not model_name or not session_id:
        return
    try:
        value = float(ratio)
    except (TypeError, ValueError):
        return
    if math.isnan(value):
        return
    value = min(1.0, max(0.0, value))
    key = (model_name, session_id)
    # Enforce cap: if adding a new entry would exceed the limit, evict oldest
    if key not in _last_cached_ratio and len(_last_cached_ratio) >= _MAX_CACHED_RATIO_ENTRIES:
        try:
            # Evict oldest entry (dict maintains insertion order in Python 3.7+)
            oldest = next(iter(_last_cached_ratio))
            _last_cached_ratio.pop(oldest)
            _cached_ratio_source.pop(oldest, None)
        except (StopIteration, KeyError):
            pass
    _last_cached_ratio[key] = value
    _cached_ratio_source[key] = source or _CACHED_RATIO_SOURCE_USAGE


def update_cached_ratio(
    model_name: str,
    session_id: str | None,
    cached_tokens: int,
    prompt_tokens: int,
    source: str = _CACHED_RATIO_SOURCE_USAGE,
) -> None:
    """Update the cached-tokens ratio for a (model, session) pair.

    The ratio is computed as cached_tokens / prompt_tokens, with safe
    handling for zero prompt_tokens (returns 0.0).

    To prevent unbounded memory growth, the dict is capped at
    ``_MAX_CACHED_RATIO_ENTRIES``. When the cap is reached, the oldest
    entry (first inserted) is evicted.
    """
    if not model_name or not session_id:
        return
    if prompt_tokens <= 0:
        ratio = 0.0
    else:
        ratio = min(1.0, cached_tokens / prompt_tokens)
    set_cached_ratio(model_name, session_id, ratio, source=source)


def _get_cached_ratio(model_name: str, session_id: str | None) -> float:
    """Get the cached-tokens ratio for a (model, session) pair.

    Returns 0.0 (the conservative price) when no entry exists. The value alone
    cannot tell "never measured" from "measured cold"; use
    :func:`_has_cached_ratio` when that distinction matters
    (LP-0MXHNAWEG000Y9OE).
    """
    if not model_name or not session_id:
        return 0.0
    return _last_cached_ratio.get((model_name, session_id), 0.0)


def _has_cached_ratio(model_name: str, session_id: str | None) -> bool:
    """Whether a routing cached-tokens ratio was recorded for this pair.

    Distinguishes an **absent** ratio (no evidence: the dispatch is
    ``cache_state=unknown``) from a genuinely recorded ``0.0`` (a measured or
    predicted cold cache), which the ``0.0`` default of
    :func:`_get_cached_ratio` cannot express (LP-0MXHNAWEG000Y9OE).
    """
    if not model_name or not session_id:
        return False
    return (model_name, session_id) in _last_cached_ratio


def _get_cached_ratio_source(model_name: str, session_id: str | None) -> str | None:
    """Return the provenance label for a (model, session) ratio.

    ``None`` when no ratio has been recorded yet (unknown → treated as cold).
    """
    if not model_name or not session_id:
        return None
    return _cached_ratio_source.get((model_name, session_id))


def _residency_is_measured(model_name: str | None, session_id: str | None) -> bool:
    """Whether a MEASURED residency record exists for this session.

    The deadline token capacity (LP-0MW957RB3000ER79 AC3) prices the whole
    prompt cold when residency is *unmeasured* (a predicted/credited ratio is
    not evidence) and the measured new tokens when a measured record exists.
    A measurement is either the ``prompt_progress`` capture
    (:mod:`proxy.measured_prefill`) or a cached ratio recorded from a previous
    local response's usage data (``_CACHED_RATIO_SOURCE_USAGE``). A
    slot-snapshot restore (``"restored"``/``"save"``) is a prediction, not a
    measurement, so it does not count. Fail-open: any error reads as
    unmeasured.
    """
    try:
        from proxy.measured_prefill import get_measured_prefill

        measured = get_measured_prefill(model_name, session_id)
        if measured is not None and measured.measured_new_tokens is not None:
            return True
    except Exception:
        pass
    try:
        return (
            _get_cached_ratio_source(model_name, session_id)
            == _CACHED_RATIO_SOURCE_USAGE
        )
    except Exception:  # pragma: no cover - defensive
        return False


def _has_measured_warm_local_cache(
    model_name: str | None, session_id: str | None
) -> bool:
    """Whether *session* has measured warm local-cache evidence (AC6).

    Reuses the existing measured-residency evidence (``_residency_is_measured``
    — a ``prompt_progress`` capture or a cached ratio recorded from a previous
    local response's usage data) and requires a **positive** reusable prefix:
    a measured cold zero (``cache=0`` / ratio ``0.0``) is not warm. Predicted
    or restored/save ratios are excluded by ``_residency_is_measured`` itself;
    no second estimator or re-pricing is introduced (LP-0MXW0AKJB000VA4E AC6).
    """
    if not model_name or not session_id:
        return False
    try:
        if not _residency_is_measured(model_name, session_id):
            return False
    except Exception:
        return False
    try:
        from proxy.measured_prefill import get_measured_prefill

        measured = get_measured_prefill(model_name, session_id)
        if measured is not None:
            ratio = measured.measured_cached_ratio
            if ratio is not None and float(ratio) > 0.0:
                return True
            # A measured record with cache>0 but unusable total is still
            # positive reuse evidence.
            if (
                getattr(measured, "cache", None) is not None
                and int(measured.cache) > 0
            ):
                return True
    except Exception:
        pass
    try:
        if _get_cached_ratio_source(model_name, session_id) == _CACHED_RATIO_SOURCE_USAGE:
            return _get_cached_ratio(model_name, session_id) > 0.0
    except Exception:
        return False
    return False


# ---------------------------------------------------------------------------
# Expected-reuse credit from the previous prompt (LP-0MVI2XOTY008Q4UV)
# ---------------------------------------------------------------------------
#
# The measured ratio above describes the *previous* prompt's hit fraction:
# a session's first local turn is genuinely cold (nothing cached), so it
# records ``cached_ratio=0.0`` and every later request inherits that zero
# until a later response happens to report a hit.  Turn 2 of a growing
# session was therefore always costed as fully cache-cold even though turn
# 1's tokens are resident in the KV slot.
#
# The prefix record closes that gap: after each successful local dispatch
# (measured prompt_tokens from usage), we store the prompt size together
# with a fingerprint of the message list.  At routing time, if the recorded
# message list is a strict prefix of the incoming one (proven by
# ``slot_cache_ratio.prefix_matches`` — the same check the persisted
# snapshot sidecar uses), the expected reusable prefix is the recorded
# prompt size, safety-margined so we never over-credit a restored prefix
# that llama.cpp may have had to erase (hybrid-arch checkpoint invalidation).
# The measured ratio remains a floor: a warm measured ratio always wins.

#: Per-(model, session) recorded prompt prefix: (prompt_tokens, fingerprints).
#: Only written when a local response reported real usage prompt_tokens, so
#: today's behaviour is unchanged when no usage data is present.
_last_prompt_prefix: dict[tuple[str, str], tuple[int, list[str]]] = {}

#: Per-(model, session) *sidecar* measurement: (measured_prompt_tokens,
#: fingerprints). Kept separately from ``_last_prompt_prefix`` because the
#: divergence ceiling (``_apply_divergence_ceiling``) deliberately caps the
#: *routing credit* at the tokens this dispatch proved reusable — which can be
#: zero after a full re-prefill — while the snapshot being saved still holds the
#: whole prompt. A snapshot sidecar describes what the KV now contains, so it
#: must pair the measured prompt size with the recorded fingerprints; reusing
#: the capped routing value would strand the snapshot as ``missing_sidecar``
#: (LP-0MXB3EIRL00627QL). Never written from an estimate.
_last_sidecar_prefix: dict[tuple[str, str], tuple[int, list[str]]] = {}

#: Fraction of the recorded prompt credited at routing time (matches the
#: sidecar's safety margin; llama.cpp may invalidate its own checkpoints).
_DEFAULT_PREFIX_CREDIT_MARGIN = 0.9

#: Large-append rule (LP-0MW81DLWY003XOZ2): when the content appended after
#: the recorded prompt prefix exceeds this many bytes, the pre-dispatch price
#: forces a full prefill (``cached_ratio = 0``) instead of trusting the
#: in-memory residency ratio. The ratio describes the *previous* response's hit
#: fraction and cannot see that a single new message added a large block of
#: genuinely new work: on 2026-11-03 08:41:54 a **51,945-byte** tool-role
#: message was appended, the price came out as ``cached_ratio=0.99
#: new_tokens=173``, and llama-server prefilled 13,002 tokens (53.2 s to first
#: byte, ``measured_cache_abort deficit_ratio=0.659``). Forcing the full-prefill
#: price holds the prompt to the cold threshold on its real prefill work.
LARGE_APPEND_BYTES_THRESHOLD_KEY: str = "local_large_append_bytes_threshold"

#: ``local_large_append_bytes_per_token`` (default 4): bytes of message content
#: per token, used to turn an append's byte size into the tokens it must
#: prefill (LP-0MXMI4S79001IMJP). Four is the ratio the existing 32 KiB append
#: threshold already implies (~8 k tokens) and it is calibrated against the
#: recorded 2026-11-03 incident: 51 945 appended bytes predicted 12 986 new
#: tokens against 13 002 actually prefilled (0.1 % error).
LARGE_APPEND_BYTES_PER_TOKEN_KEY: str = "local_large_append_bytes_per_token"
DEFAULT_LARGE_APPEND_BYTES_PER_TOKEN: int = 4

#: Shipped threshold for the large-append rule: 32 KiB (≈8k tokens) of
#: appended content. Above it the append alone is a material prefill, so the
#: measured ratio is not a safe basis for the price. The incident's 51,945-byte
#: append is caught; an ordinary turn's few-hundred-byte append is not.
DEFAULT_LARGE_APPEND_BYTES_THRESHOLD: int = 32768

#: Sentinel that disables the large-append rule (``0``, matching the other
#: threshold knobs in this module): the price is exactly today's.
DISABLED_LARGE_APPEND_BYTES_THRESHOLD: int = 0


def large_append_bytes_per_token(config: dict | None) -> int:
    """Resolve ``local_large_append_bytes_per_token`` (default 4).

    Values ``<= 0`` are rejected (they would price every token as cached) and
    fall back to the default, so a malformed knob can only make the price more
    conservative, never less.
    """
    candidates: list[Any] = []
    if isinstance(config, dict):
        server_cfg = config.get("server", config)
        if isinstance(server_cfg, dict):
            candidates.append(server_cfg.get(LARGE_APPEND_BYTES_PER_TOKEN_KEY))
        candidates.append(config.get(LARGE_APPEND_BYTES_PER_TOKEN_KEY))
    for raw in candidates:
        if raw is None:
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return DEFAULT_LARGE_APPEND_BYTES_PER_TOKEN


def large_append_bytes_threshold(config: dict | None) -> int:
    """Resolve ``local_large_append_bytes_threshold`` (default 32 768 bytes).

    ``0`` (or any non-positive value) is the disable sentinel
    (:data:`DISABLED_LARGE_APPEND_BYTES_THRESHOLD`): the large-append rule is
    off and the pre-dispatch price is byte-for-byte the previous behaviour.
    A missing value keeps the shipped default; an unusable (malformed) value
    also keeps the default — a typo must not silently disable the rule.
    Accepts both the nested (``server:``) and flat forms, like the other
    routing readers.
    """
    candidates: list[Any] = []
    if isinstance(config, dict):
        server_cfg = config.get("server", config)
        if isinstance(server_cfg, dict):
            candidates.append(server_cfg.get(LARGE_APPEND_BYTES_THRESHOLD_KEY))
        candidates.append(config.get(LARGE_APPEND_BYTES_THRESHOLD_KEY))
    for value in candidates:
        if value is None or isinstance(value, bool):
            continue
        try:
            threshold = int(float(value))
        except (TypeError, ValueError):
            continue
        if threshold <= 0:
            return DISABLED_LARGE_APPEND_BYTES_THRESHOLD
        return threshold
    return DEFAULT_LARGE_APPEND_BYTES_THRESHOLD


# ---------------------------------------------------------------------------
# Divergence feedback into the session pricing model (LP-0MW81DS4W008DKDV)
# ---------------------------------------------------------------------------
#
# The predicted ratio above is a *prediction*. When the measured dispatch
# proves it wrong — ``proxy.measured_cache_abort`` records ``deficit_ratio`` =
# ``(total - cache) / total`` from llama-server's ``prompt_progress`` — nothing
# wrote that truth back, so the next turn inherited the same under-estimate:
# on 2026-11-03 08:41:54 a 19,628-token prompt was priced
# ``cached_ratio=0.99 new_tokens=173`` and then prefilled 13,002 tokens
# (``measured_new_tokens=12936 priced_new_tokens=173 deficit_ratio=0.659``,
# 53.2 s to first byte); the following turn was priced optimistically again.
# The 2026-11-07 20:48:51 shape was the same at 55,492 tokens
# (``cached_ratio=1.00 new_tokens=172``, evicted at 180.1 s).
#
# The feedback is the minimum that makes the next price honest:
#
# 1. the measured reuse ratio ``cache / total`` becomes the session's measured
#    ratio — the authoritative reuse of the turn just measured, written ahead
#    of the usage block so an aborted (unmeasured-by-usage) dispatch is
#    corrected too;
# 2. the next turn's prefix credit is capped at the ``cache`` tokens proven
#    resident — both when ``expected_cached_ratio`` reads the credit (the next
#    routing decision happens before that dispatch completes) and when the
#    next dispatch records its own prompt prefix, so no later price can credit
#    more of that prefix than was actually reused (the slot-snapshot sidecar
#    records the same truthful lower bound).
#
# Bounded by construction: at most ``local_divergence_feedback_max_turns``
# recorded dispatches are corrected (default 1) and the correction expires
# after ``local_divergence_feedback_max_age_seconds`` (default 900 s), so a
# session can never be poisoned permanently — the following dispatch rewrites
# the basis and a genuinely warm turn restores the credit. It is cleared with
# the model state it corrects: session invalidation
# (``clear_cached_ratio_for_session``), slot reassignment and model switch
# (``clear_divergence_feedback`` call sites).

DIVERGENCE_FEEDBACK_ENABLED_KEY = "local_divergence_feedback_enabled"
DIVERGENCE_FEEDBACK_MIN_DEFICIT_RATIO_KEY = (
    "local_divergence_feedback_min_deficit_ratio"
)
DIVERGENCE_FEEDBACK_MAX_TURNS_KEY = "local_divergence_feedback_max_turns"
DIVERGENCE_FEEDBACK_MAX_AGE_SECONDS_KEY = (
    "local_divergence_feedback_max_age_seconds"
)

DEFAULT_DIVERGENCE_FEEDBACK_ENABLED: bool = True
DEFAULT_DIVERGENCE_FEEDBACK_MIN_DEFICIT_RATIO: float = 0.25
DEFAULT_DIVERGENCE_FEEDBACK_MAX_TURNS: int = 1
DEFAULT_DIVERGENCE_FEEDBACK_MAX_AGE_SECONDS: float = 900.0


@dataclass(frozen=True)
class DivergenceCorrection:
    """One session's post-measurement correction to its pricing model.

    ``reusable_tokens`` is the measured ``cache`` (absolute tokens proven
    resident by llama-server), which is what the next dispatch's recorded
    prefix credit is capped at. ``turns_remaining`` / ``expires_at`` make the
    correction bounded; ``deficit_ratio`` / ``priced_new_tokens`` keep it
    attributable in the log line.
    """

    reusable_tokens: int
    total_tokens: int
    deficit_ratio: float
    priced_new_tokens: float | None
    turns_remaining: int
    recorded_at: float
    expires_at: float


_divergence_feedback: dict[tuple[str, str], DivergenceCorrection] = {}


def _divergence_number(value: Any, default: float) -> float:
    """Coerce *value* to a finite float, falling back to *default*.

    A malformed numeric knob keeps its shipped default rather than
    silently disabling (or unbinding) the correction.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def divergence_feedback_settings(
    server_config: dict | None,
) -> tuple[bool, float, int, float]:
    """Resolve ``(enabled, min_deficit_ratio, max_turns, max_age_seconds)``.

    Reads the ``server`` section (a flat dict is accepted too, like the other
    routing readers). Fail-open: a missing config keeps the documented
    defaults; an *unreadable* config or an unusable ``enabled`` switch
    disables the feedback (pre-change pricing); a malformed numeric knob
    falls back to its shipped default, so a typo can neither silently disable
    the correction nor unbind it.
    """
    defaults = (
        DEFAULT_DIVERGENCE_FEEDBACK_MIN_DEFICIT_RATIO,
        DEFAULT_DIVERGENCE_FEEDBACK_MAX_TURNS,
        DEFAULT_DIVERGENCE_FEEDBACK_MAX_AGE_SECONDS,
    )
    if server_config is None:
        return (DEFAULT_DIVERGENCE_FEEDBACK_ENABLED, *defaults)
    if not isinstance(server_config, dict):
        return (False, *defaults)
    server_cfg = server_config.get("server", server_config)
    if not isinstance(server_cfg, dict):
        return (False, *defaults)
    enabled = _coerce_enabled(
        server_cfg.get(
            DIVERGENCE_FEEDBACK_ENABLED_KEY, DEFAULT_DIVERGENCE_FEEDBACK_ENABLED
        )
    )
    if not enabled:
        return (False, *defaults)

    ratio = _divergence_number(
        server_cfg.get(
            DIVERGENCE_FEEDBACK_MIN_DEFICIT_RATIO_KEY,
            DEFAULT_DIVERGENCE_FEEDBACK_MIN_DEFICIT_RATIO,
        ),
        DEFAULT_DIVERGENCE_FEEDBACK_MIN_DEFICIT_RATIO,
    )
    if not 0.0 <= ratio <= 1.0:
        ratio = DEFAULT_DIVERGENCE_FEEDBACK_MIN_DEFICIT_RATIO

    turns = int(
        _divergence_number(
            server_cfg.get(
                DIVERGENCE_FEEDBACK_MAX_TURNS_KEY,
                DEFAULT_DIVERGENCE_FEEDBACK_MAX_TURNS,
            ),
            float(DEFAULT_DIVERGENCE_FEEDBACK_MAX_TURNS),
        )
    )
    if turns < 1:
        turns = DEFAULT_DIVERGENCE_FEEDBACK_MAX_TURNS

    max_age = _divergence_number(
        server_cfg.get(
            DIVERGENCE_FEEDBACK_MAX_AGE_SECONDS_KEY,
            DEFAULT_DIVERGENCE_FEEDBACK_MAX_AGE_SECONDS,
        ),
        DEFAULT_DIVERGENCE_FEEDBACK_MAX_AGE_SECONDS,
    )
    if max_age <= 0.0:
        max_age = DEFAULT_DIVERGENCE_FEEDBACK_MAX_AGE_SECONDS

    return (True, ratio, turns, max_age)


def _divergence_token_count(value: Any) -> int | None:
    """Coerce a measured token count, or ``None`` when it is not usable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return int(number)


def record_measured_divergence(
    model_name: str | None,
    session_id: str | None,
    total: Any,
    cache: Any,
    server_config: dict | None = None,
    *,
    priced_new_tokens: float | None = None,
) -> DivergenceCorrection | None:
    """Feed a post-measurement divergence back into the session pricing model.

    Called from the local dispatch's measured ``prompt_progress`` capture
    (``router._observe_prompt_progress`` and the early-abort branch) with the
    dispatch's measured ``total`` / ``cache`` tokens. When the measured
    deficit ``(total - cache) / total`` is at or above
    ``local_divergence_feedback_min_deficit_ratio`` (default ``0.25``), the
    session's measured ratio becomes the measured ``cache / total`` and the
    next turn's prefix credit is capped at the ``cache`` tokens proven
    resident (both on the read path and in the prefix record the next
    dispatch writes), so the turn cannot be priced with an optimistic credit
    the measurement just disproved.

    Returns the stored :class:`DivergenceCorrection`, or ``None`` when nothing
    was recorded (a warm/at-or-below-threshold measurement, a disabled
    feature, an unusable measurement or a blank identity). Never raises: a
    metric path must not break a stream.
    """
    try:
        if not model_name or not session_id:
            return None
        enabled, min_ratio, max_turns, max_age = divergence_feedback_settings(
            server_config
        )
        if not enabled:
            return None
        total_tokens = _divergence_token_count(total)
        cache_tokens = _divergence_token_count(cache)
        if total_tokens is None or cache_tokens is None:
            return None
        if total_tokens <= 0 or cache_tokens > total_tokens:
            return None
        deficit_ratio = (total_tokens - cache_tokens) / total_tokens
        if deficit_ratio < min_ratio:
            return None

        # Only an *optimistic* admission can be disproved by the measurement.
        # A cold-priced turn (admission already charged almost the whole
        # prompt as new) has no predicted reuse to correct: the prompt it just
        # prefilled is now resident and must become the next turn's recorded
        # prefix. Treating that cold prefill as a divergence capped the fresh
        # record to ``cache=0`` and left returning local-history sessions
        # refused as ``measured`` ``n_past_actual=0`` even though their
        # snapshot was on disk (this item, AC2). The threshold is the same
        # ``min_deficit_ratio``: if the admission itself predicted less reuse
        # than the divergence threshold, there is nothing material to correct.
        if priced_new_tokens is not None:
            try:
                priced = float(priced_new_tokens)
            except (TypeError, ValueError):
                priced = None
            if priced is not None and math.isfinite(priced) and priced >= 0.0:
                predicted_cached_ratio = max(
                    0.0, (float(total_tokens) - priced) / float(total_tokens)
                )
                if predicted_cached_ratio < min_ratio:
                    return None

        now = time.monotonic()
        correction = DivergenceCorrection(
            reusable_tokens=cache_tokens,
            total_tokens=total_tokens,
            deficit_ratio=deficit_ratio,
            priced_new_tokens=_divergence_number(priced_new_tokens, 0.0)
            if priced_new_tokens is not None
            else None,
            turns_remaining=max_turns,
            recorded_at=now,
            expires_at=now + max_age,
        )
        key = (model_name, session_id)
        if (
            key not in _divergence_feedback
            and len(_divergence_feedback) >= _MAX_CACHED_RATIO_ENTRIES
        ):
            try:
                oldest = next(iter(_divergence_feedback))
                _divergence_feedback.pop(oldest, None)
            except (StopIteration, KeyError):
                pass
        # Measured truth first: the progress measurement is the authoritative
        # reuse of the turn being measured, so it replaces the (possibly
        # optimistic) predicted ratio even when the usage block never arrives
        # (an early-released dispatch).
        set_cached_ratio(model_name, session_id, cache_tokens / total_tokens)
        _divergence_feedback[key] = correction
        logger.info(
            "routing_divergence_feedback model=%s session=%s deficit_ratio=%.4f "
            "measured_reusable_tokens=%d measured_new_tokens=%d "
            "priced_new_tokens=%s turns=%d max_age_s=%.0f",
            model_name,
            session_id,
            deficit_ratio,
            cache_tokens,
            total_tokens - cache_tokens,
            "unknown"
            if correction.priced_new_tokens is None
            else f"{correction.priced_new_tokens:.0f}",
            max_turns,
            max_age,
        )
        return correction
    except Exception:
        logger.debug("record_measured_divergence failed", exc_info=True)
        return None


def _live_divergence_correction(
    model_name: str, session_id: str
) -> DivergenceCorrection | None:
    """The stored correction for a pair while it is still live.

    Drops (and reports ``None`` for) an expired correction, so a quiet session
    cannot carry a stale correction indefinitely.
    """
    key = (model_name, session_id)
    correction = _divergence_feedback.get(key)
    if correction is None:
        return None
    try:
        if time.monotonic() >= correction.expires_at:
            _divergence_feedback.pop(key, None)
            return None
    except Exception:
        return None
    return correction


def _divergence_credit_ceiling(
    model_name: str, session_id: str, tokens: int
) -> int:
    """Cap a prefix *credit* at the measured reusable tokens (read path).

    The routing decision happens *before* the next dispatch completes, so the
    ceiling must be applied to the credit read here, not only to the record
    the next dispatch will write. Never raises (this is the pricing hot path).
    """
    try:
        correction = _live_divergence_correction(model_name, session_id)
    except Exception:
        return tokens
    if correction is None:
        return tokens
    return min(int(tokens), correction.reusable_tokens)


def _apply_divergence_ceiling(
    model_name: str, session_id: str, tokens: int
) -> int:
    """Cap a recorded prompt prefix at the measured reusable tokens.

    Consumes one turn of the stored correction (the default bound is one
    dispatch) and drops it when spent or expired, so the model can never be
    poisoned permanently. Never raises: this runs inside the usage path.
    """
    key = (model_name, session_id)
    correction = _live_divergence_correction(model_name, session_id)
    if correction is None:
        return tokens
    try:
        corrected = min(int(tokens), correction.reusable_tokens)
        remaining = correction.turns_remaining - 1
        if remaining <= 0:
            _divergence_feedback.pop(key, None)
        else:
            _divergence_feedback[key] = replace(
                correction, turns_remaining=remaining
            )
        if corrected < tokens:
            logger.info(
                "routing_divergence_feedback_applied model=%s session=%s "
                "recorded_tokens=%d corrected_tokens=%d deficit_ratio=%.4f",
                model_name,
                session_id,
                tokens,
                corrected,
                correction.deficit_ratio,
            )
        return corrected
    except Exception:
        logger.debug("divergence feedback ceiling failed", exc_info=True)
        return tokens


def clear_divergence_feedback(
    model_name: str | None = None,
    session_id: str | None = None,
) -> None:
    """Forget divergence corrections matching the identity known.

    Dimensioned like ``proxy.measured_prefill.clear_measured_prefill`` because
    the invalidation call sites know different halves of the key:

    - ``(model, session)`` — forget exactly that pair;
    - ``(None, session)`` — forget **every** model for that session (session
      invalidation and slot reassignment know the session, not the routed
      model name);
    - ``(model, None)`` — forget **every** session for that model (model
      switch: the departing model's slots are torn down);
    - ``(None, None)`` / blank keys — a no-op.

    Never raises: every caller is an invalidation path.
    """
    try:
        if session_id:
            if model_name:
                _divergence_feedback.pop((model_name, session_id), None)
                return
            for key in [k for k in _divergence_feedback if k[1] == session_id]:
                _divergence_feedback.pop(key, None)
            return
        if model_name:
            for key in [k for k in _divergence_feedback if k[0] == model_name]:
                _divergence_feedback.pop(key, None)
    except Exception:
        pass


def clear_divergence_feedback_for_other_models(
    *keep_model_names: str | None,
) -> None:
    """Forget every correction except those recorded under a *keep* name.

    The model-switch path (``lifecycle._forget_switched_model_measurements``)
    observes a switch between local models. Enumerating a departing model's
    aliases is not possible (aliases may be wildcards), so the switch keeps
    only the names it can prove belong to the target model and forgets
    everything else — over-clearing is the safe direction (it degrades to the
    measured-ratio price, never to a fabricated credit). With no usable *keep*
    name nothing is cleared (no evidence of what the target is).
    Never raises.
    """
    try:
        keep = {name for name in keep_model_names if name}
        if not keep:
            return
        for key in [k for k in _divergence_feedback if k[0] not in keep]:
            _divergence_feedback.pop(key, None)
    except Exception:
        pass


def reset_divergence_feedback() -> None:
    """Clear the whole store (test isolation; also usable on model switch)."""
    _divergence_feedback.clear()


def record_prompt_prefix(
    model_name: str,
    session_id: str | None,
    prompt_tokens: int,
    messages: list | None,
) -> None:
    """Record the prompt size and message fingerprints of one local dispatch.

    Called from the local streaming loop alongside ``update_cached_ratio``
    (usage path).  *prompt_tokens* is the measured prompt size of the request
    the KV slot now holds, so a later request whose message list extends this
    one can be credited for them.  A post-measurement divergence caps that
    record at the tokens llama-server actually reused
    (``_apply_divergence_ceiling``), so the next turn cannot be credited for a
    prefix the measurement just disproved (LP-0MW81DS4W008DKDV).  Never
    raises: a metric path must not break a stream.  Also re-caps the dict like
    ``set_cached_ratio``.
    """
    if not model_name or not session_id:
        return
    try:
        tokens = int(prompt_tokens or 0)
        if tokens <= 0:
            return
        from proxy.slot_cache_ratio import message_fingerprints

        fingerprints = message_fingerprints(messages)
        if not fingerprints:
            return
    except Exception:
        logger.debug("record_prompt_prefix failed", exc_info=True)
        return
    key = (model_name, session_id)
    # Keep the *uncapped* measured prompt for sidecar pairing before the
    # routing-credit ceiling is applied. The ceiling answers "how much may the
    # next turn be credited?", not "how many tokens does the snapshot hold?"
    # (LP-0MXB3EIRL00627QL).
    record_sidecar_prefix_measurement(
        model_name, session_id, tokens, fingerprints=fingerprints
    )
    tokens = _apply_divergence_ceiling(model_name, session_id, tokens)
    if key not in _last_prompt_prefix and len(_last_prompt_prefix) >= _MAX_CACHED_RATIO_ENTRIES:
        try:
            oldest = next(iter(_last_prompt_prefix))
            _last_prompt_prefix.pop(oldest, None)
        except (StopIteration, KeyError):
            pass
    _last_prompt_prefix[key] = (tokens, fingerprints)


def record_sidecar_prefix_measurement(
    model_name: str | None,
    session_id: str | None,
    prompt_tokens: int,
    messages: list | None = None,
    *,
    fingerprints: list[str] | None = None,
) -> bool:
    """Record the measured prompt that a snapshot sidecar may claim.

    A sidecar's ``cached_tokens`` must describe what the saved KV cache
    actually holds, so it may only be written from a measurement. Unlike
    ``_last_prompt_prefix`` (whose value the divergence ceiling caps for
    routing credit), this store keeps the **measured** prompt size so an
    eviction or router save can pair a snapshot whose routing credit was
    corrected to zero after a full re-prefill. It is also written when a
    completed local turn carried no extractable usage block but llama-server's
    ``prompt_progress`` reported the exact prompt size (``n_tokens``).

    *fingerprints* lets a caller that already holds the message digests avoid
    recomputing them (the usage path). Never raises; a metric path must not
    break a stream. Returns ``True`` when a record was stored.
    """
    if not model_name or not session_id:
        return False
    try:
        tokens = int(prompt_tokens or 0)
    except (TypeError, ValueError):
        return False
    if tokens <= 0:
        return False
    try:
        if fingerprints is None:
            from proxy.slot_cache_ratio import message_fingerprints

            fingerprints = message_fingerprints(messages)
        stored = list(fingerprints or [])
        if not stored:
            return False
    except Exception:
        logger.debug("record_sidecar_prefix_measurement failed", exc_info=True)
        return False
    key = (model_name, session_id)
    if (
        key not in _last_sidecar_prefix
        and len(_last_sidecar_prefix) >= _MAX_CACHED_RATIO_ENTRIES
    ):
        try:
            oldest = next(iter(_last_sidecar_prefix))
            _last_sidecar_prefix.pop(oldest, None)
        except (StopIteration, KeyError):
            pass
    _last_sidecar_prefix[key] = (tokens, stored)
    return True


def get_sidecar_prefix_measurement(
    model_name: str | None, session_id: str | None
) -> tuple[int, list[str]] | None:
    """Return ``(measured_prompt_tokens, fingerprints)`` for a sidecar, or ``None``.

    This is the uncapped counterpart to :func:`get_recorded_prompt_prefix`: the
    token count is the measured prompt size (usage block or llama-server's
    ``prompt_progress`` total), never an estimate. An entry with no positive
    count or no fingerprints is treated as absent (nothing to pair).
    """
    if not model_name or not session_id:
        return None
    record = _last_sidecar_prefix.get((model_name, session_id))
    if record is None:
        return None
    try:
        tokens, fingerprints = record
        tokens = int(tokens or 0)
    except (TypeError, ValueError):
        return None
    if tokens <= 0 or not fingerprints:
        return None
    return tokens, list(fingerprints)


def expected_cached_ratio(
    model_name: str | None,
    session_id: str | None,
    estimated_tokens: int,
    messages: list | None,
    server_config: dict | None = None,
) -> float:
    """Routing ratio for *estimated_tokens* of the current prompt.

    Returns the measured ratio plus any prefix credit from the previous
    local dispatch:

    - no recorded prefix, no prefix match, or no estimate → measured ratio
      (today's behaviour — cold 0.0 for a fresh session);
    - a matching recorded prefix → ``max(measured, min(1.0, margin *
      prev_prompt / estimate))`` so the credit is proportionate to the
      incoming prompt and never over-credits;
    - a matching recorded prefix whose **appended** content (every message
      past the recorded prefix) exceeds ``server
      .local_large_append_bytes_threshold`` bytes → ``0.0``: the append is
      real prefill work the measured ratio knows nothing about, so the price
      is a full prefill (LP-0MW81DLWY003XOZ2). ``0`` disables the rule.
      With no recorded prefix the append boundary is unknown (a ratio restored
      from the slot-snapshot sidecar), so the measured ratio is returned
      unchanged rather than treating the whole prompt as an append.

    A post-measurement divergence (``record_measured_divergence``) caps the
    prefix credit at the tokens the measured dispatch proved resident, so the
    next turn is priced from the corrected model instead of the optimistic
    credit the measurement just disproved (LP-0MW81DS4W008DKDV). The cap is
    bounded (``local_divergence_feedback_max_turns`` /
    ``..._max_age_seconds``) and cleared with the session/model state it
    derives from.
    """
    measured = _get_cached_ratio(model_name, session_id)
    if not model_name or not session_id:
        return measured
    try:
        estimate = max(0, int(estimated_tokens or 0))
        if estimate <= 0:
            return measured
    except (TypeError, ValueError):
        return measured
    record = _last_prompt_prefix.get((model_name, session_id))
    if record is None:
        return measured
    prev_tokens, fingerprints = record
    try:
        margin = float(
            (server_config or {}).get("cached_prefix_credit_margin", _DEFAULT_PREFIX_CREDIT_MARGIN)
        )
        if not 0.0 <= margin <= 1.0:
            margin = _DEFAULT_PREFIX_CREDIT_MARGIN
    except (TypeError, ValueError):
        margin = _DEFAULT_PREFIX_CREDIT_MARGIN
    try:
        from proxy.slot_cache_ratio import message_fingerprints, prefix_matches

        incoming_fingerprints = message_fingerprints(messages)
        if not prefix_matches(fingerprints, incoming_fingerprints):
            return measured
    except Exception:
        logger.debug("prefix credit check failed", exc_info=True)
        return measured
    # Large-append rule (LP-0MW81DLWY003XOZ2, corrected by LP-0MXMI4S79001IMJP):
    # a single message can append a large block of genuinely new work, which the
    # previous response's measured ratio cannot see — it describes how much of
    # the *previous* prompt was cached. The rule's purpose is that **the append
    # is never credited as cached**; it is not that the whole conversation is
    # priced cold. Pricing the whole prompt cold throws away a resident prefix
    # llama-server will reuse: measured 2026-12-13/14, 1 086 force-colds on a
    # median 111 486-byte append (~27.9 k tokens) against a 32 768-byte
    # threshold, 886 of them within 10 s of a size refusal in the same session.
    #
    # So the append bounds the price instead of replacing it: at most
    # ``estimate - appended_tokens`` tokens can be served from the resident
    # prefix, which caps the ratio at ``1 - appended_tokens / estimate``. The
    # append itself still earns zero credit, and a prompt that is *entirely*
    # append still prices 0.0 exactly as before. ``0`` (threshold) disables the
    # rule (sentinel) and restores the previous price.
    append_cap: float | None = None
    appended_bytes = 0
    appended_tokens = 0
    try:
        from proxy.slot_cache_ratio import appended_content_bytes

        threshold = large_append_bytes_threshold(server_config)
        if threshold > 0:
            appended_bytes = appended_content_bytes(messages, fingerprints)
            if appended_bytes > threshold:
                per_token = large_append_bytes_per_token(server_config)
                appended_tokens = -(-appended_bytes // per_token)  # ceil
                append_cap = max(0.0, 1.0 - appended_tokens / float(estimate))
    except Exception:
        logger.debug("large-append check failed", exc_info=True)
    credit_tokens = min(prev_tokens, estimate)
    # A post-measurement divergence caps the credit at the tokens llama-server
    # actually reused, so the next turn cannot be priced with the same
    # under-estimate the measurement just disproved (LP-0MW81DS4W008DKDV).
    credit_tokens = _divergence_credit_ceiling(
        model_name, session_id, credit_tokens
    )
    credit = min(1.0, margin * credit_tokens / estimate)
    price = max(measured, credit)
    if append_cap is None:
        return price
    capped = min(price, append_cap)
    # Two stable lines, so a session that is suddenly priced cold stays
    # explainable and the two cases never share a name: ``full_prefill`` keeps
    # its deployed meaning (nothing can be credited — the append is the whole
    # prompt, or the resident prefix earns no credit), while ``capped`` says the
    # append, not the measurement, bounded the price.
    if capped <= 0.0:
        logger.info(
            "routing_large_append_full_prefill model=%s session=%s "
            "appended_bytes=%d threshold=%d estimated_tokens=%d "
            "appended_tokens=%d append_cap=%.4f ratio_after=%.4f",
            model_name,
            session_id or "unknown",
            appended_bytes,
            threshold,
            estimate,
            appended_tokens,
            append_cap,
            capped,
        )
    else:
        logger.info(
            "routing_large_append_capped model=%s session=%s "
            "appended_bytes=%d threshold=%d estimated_tokens=%d "
            "appended_tokens=%d append_cap=%.4f ratio_after=%.4f "
            "ratio_before=%.4f",
            model_name,
            session_id or "unknown",
            appended_bytes,
            threshold,
            estimate,
            appended_tokens,
            append_cap,
            capped,
            price,
        )
    return capped


def clear_cached_ratio_for_session(session_id: str | None) -> None:
    """Forget every ratio (and its source) recorded for *session_id*.

    Used by session invalidation: the slot snapshot and its sidecar are being
    discarded, so any restored credit for that session is no longer valid.
    """
    if not session_id:
        return
    keys = [k for k in _last_cached_ratio if k[1] == session_id]
    for key in keys:
        _last_cached_ratio.pop(key, None)
        _cached_ratio_source.pop(key, None)
    for key in [k for k in _cached_ratio_source if k[1] == session_id]:
        _cached_ratio_source.pop(key, None)
    # The recorded prompt prefix is equally invalid: the slot snapshot and
    # sidecar are being discarded, so no credit may survive (LP-0MVI2XOTY008Q4UV).
    for key in [k for k in _last_prompt_prefix if k[1] == session_id]:
        _last_prompt_prefix.pop(key, None)
    for key in [k for k in _last_sidecar_prefix if k[1] == session_id]:
        _last_sidecar_prefix.pop(key, None)
    # A divergence correction derived from that prefix's measurement is
    # invalid for the same reason (LP-0MW81DS4W008DKDV AC3).
    clear_divergence_feedback(None, session_id)
    # A discarded session starts a fresh hop count (LP-0MVI2VRT2000V1AP).
    for key in [k for k in _last_routing_hop if k[1] == session_id]:
        _last_routing_hop.pop(key, None)
    # A discarded session starts a fresh fallback ordinal too
    # (LP-0MVMBMSWR0036RES AC2).
    _fallback_attempts.pop(session_id, None)


def _extract_cached_tokens_from_usage(usage: dict | None) -> int:
    """Extract cached_tokens from a usage dict.

    Reads ``prompt_tokens_details.cached_tokens`` from the usage data
    returned by llama.cpp in the SSE response. Returns 0 when the field
    is missing or the dict is None.
    """
    if not isinstance(usage, dict):
        return 0
    try:
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            return int(details.get("cached_tokens", 0) or 0)
    except (ValueError, TypeError):
        pass
    return 0


def _extract_cached_tokens_from_sse_text(sse_text: str) -> int:
    """Extract cached_tokens from full SSE response text.

    Parses each ``data:`` line looking for a ``usage`` field with
    ``prompt_tokens_details.cached_tokens``. The usage event is typically
    carried in the final chunk of an SSE stream alongside ``finish_reason``.

    Returns 0 when no usage data is found.
    """
    usage = _extract_usage_from_sse_text(sse_text)
    return _extract_cached_tokens_from_usage(usage)


def _extract_usage_from_sse_text(sse_text: str) -> dict | None:
    """Extract the full usage dict from SSE response text.

    Parses each ``data:`` line looking for a ``usage`` field. The usage
    event is typically carried in the final chunk of an SSE stream
    alongside ``finish_reason``. Returns the LAST usage dict found (the
    final chunk is authoritative) or None when absent.

    (LP-0MS9GAN2P009KK6G: wire real cached_tokens from local responses)
    """
    if not sse_text:
        return None
    import json
    last_usage: dict | None = None
    for line in sse_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            continue
        try:
            data = json.loads(payload)
            if isinstance(data, dict) and isinstance(data.get("usage"), dict):
                last_usage = data["usage"]
        except (json.JSONDecodeError, Exception):
            continue
    return last_usage


def _estimate_prompt_tokens_for_routing(body_json: dict, tokenizer=None) -> int:
    """Estimate prompt token count for smart-routing decisions.

    Concatenates all message content (including reasoning_content
    and tool_calls) and counts tokens using the native tokenizer when one
    is supplied (LP-0MSEQ71IF0003FRT), otherwise tiktoken (via
    ``count_text_tokens``) for accurate token counting.  Falls back to a
    conservative byte-based heuristic (1 byte per token) when tiktoken is
    unavailable.

    Using tiktoken guarantees correct routing decisions regardless of
    content density — the previous byte heuristic with ``// 2`` could
    underestimate by 2× for very dense content (hex, compact JSON with
    bpt ~1.2), causing the cache-cold bypass to miss requests with 70K+
    actual tokens.

    Args:
        body_json: Parsed request body.
        tokenizer: Optional native tokenizer (e.g. from
            ``_get_tokenizer_for_model``). When provided, counts with it
            directly (exact Qwen-native counts); falls back to tiktoken
            on any encode error.
    """
    if not isinstance(body_json, dict):
        return 0
    messages = body_json.get("messages", [])
    if not messages:
        return 0

    parts: list[str] = []
    total_bytes = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        _role = msg.get("role", "")
        # Count content field (system messages included — LP-0MRGT35H1003D1PM)
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
            total_bytes += len(content.encode("utf-8"))
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    text = str(item["text"])
                    parts.append(text)
                    total_bytes += len(text.encode("utf-8"))
        # Count reasoning_content (assistant messages with long reasoning)
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str):
            parts.append(reasoning)
            total_bytes += len(reasoning.encode("utf-8"))
        # Count tool_calls (function names and arguments)
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_func = tc.get("function")
                if isinstance(tc_func, dict):
                    name = tc_func.get("name", "")
                    if isinstance(name, str):
                        parts.append(name)
                        total_bytes += len(name.encode("utf-8"))
                    args = tc_func.get("arguments", "")
                    if isinstance(args, str):
                        parts.append(args)
                        total_bytes += len(args.encode("utf-8"))

    if not parts:
        return 0

    # Primary path: native tokenizer when provided (exact Qwen counts).
    if tokenizer is not None:
        try:
            text = " ".join(parts)
            return len(tokenizer.encode(text).ids)
        except Exception:
            # Fall through to tiktoken on any native-encode error.
            pass

    # Primary path: use tiktoken for accurate token counting.
    # This correctly handles all content densities (code, JSON, text).
    try:
        from proxy.utils import count_text_tokens
        text = " ".join(parts)
        return count_text_tokens(text)
    except Exception:
        # Fallback: ultra-conservative byte-based heuristic (~1 byte per
        # token).  This overestimates for all content types (code bpt ~3,
        # JSON ~4, text ~4) guaranteeing the bypass always fires for large
        # requests even when tiktoken is unavailable.
        return max(1, total_bytes // 1)


def _get_tokenizer_for_model(
    model_config: dict | None,
    server_config: dict | None = None,
) -> tuple[object | None, float]:
    """Resolve the native tokenizer + effective multiplier for a model.

    Single ordered resolution chain (LP-0MSEQ71IF0003FRT):

    1. Model entry has ``tokenizer: <name>`` that loads -> use that
       tokenizer, **multiplier forced to 1.0** (a native tokenizer is
       exact; applying the ~1.69x cl100k multiplier on top would
       over-count ~69% and wrongly push requests remote).
    2. No tokenizer named -> ``cl100k_base`` **+ multiplier** (per-model
       override wins, else server-level, else 1.0) — today's behavior,
       unchanged.
    3. Named tokenizer exists but fails to load (missing file / import
       error) -> warn + fall back to step 2.

    Shared by BOTH the routing estimate (provider.py
    ``_estimate_prompt_tokens_for_routing``) and the persistence estimate
    (session.py ``_estimate_slot_prompt_tokens``) so the routing clamp and
    the persistence cap can never disagree (AC3).

    Returns:
        ``(tokenizer_or_None, multiplier)``.
    """
    multiplier = _get_token_estimate_multiplier(server_config or {}, model_config)
    if not isinstance(model_config, dict):
        return None, multiplier
    tokenizer_name = model_config.get("tokenizer")
    if not tokenizer_name:
        return None, multiplier
    try:
        from proxy.tokenizers import get_tokenizer

        tokenizer = get_tokenizer(tokenizer_name)
    except Exception:
        tokenizer = None
    if tokenizer is None:
        logger.warning(
            "tokenizer %r unavailable; falling back to tiktoken + multiplier %.3f",
            tokenizer_name,
            multiplier,
        )
        return None, multiplier
    return tokenizer, 1.0


def _get_token_estimate_multiplier(config: dict, model_config: dict | None = None) -> float:
    """Server-level ``token_estimate_multiplier`` with per-model override.

    Accounts for tokenizer mismatch between tiktoken (cl100k) and the local
    model's native tokenizer. The ctx-size evaluation (LP-0MSAOQTJS000FFVM)
    found cl100k undercounts Qwen native tokens ~1.69x for dense prose, so
    routing clamps and the persistence cap must compare Qwen-native token
    counts (LP-0MSEGPO77005CYCQ F2).

    Resolution order:
    1. Per-model ``token_estimate_multiplier`` on the model entry (wins).
    2. Server-level ``token_estimate_multiplier`` in the server config.
    3. 1.0 (no adjustment) when neither is set.
    """
    server_cfg = config.get("server", config) if isinstance(config, dict) else {}
    try:
        server_mult = float(server_cfg.get("token_estimate_multiplier", 1.0) or 1.0)
    except (ValueError, TypeError):
        server_mult = 1.0
    if model_config:
        try:
            model_mult = float(model_config.get("token_estimate_multiplier", 1.0) or 1.0)
        except (ValueError, TypeError):
            model_mult = 1.0
        if model_mult != 1.0:
            return model_mult
    return server_mult


def _get_large_context_threshold(config: dict) -> int:
    """Read the large-context fallback threshold from config.

    Supports both nested and flat config keys for production and test
    compatibility.  Also supports the legacy key name
    ``local_large_context_fallback_threshold`` for backward compatibility.

    Returns 0 when not configured (disabled).
    """
    # New key first (preferred)
    val = config.get("local_large_context_cold_cache_threshold")
    if val is None:
        val = config.get("server", {}).get("local_large_context_cold_cache_threshold")
    # Fall back to legacy key
    if val is None:
        val = config.get("local_large_context_fallback_threshold")
    if val is None:
        val = config.get("server", {}).get("local_large_context_fallback_threshold", 0)
    try:
        return max(0, int(val or 0))
    except (ValueError, TypeError):
        return 0


def _get_warm_cache_threshold(config: dict) -> int:
    """Read the context-too-large (warm-cache) total-context threshold.

    When ``estimated_tokens`` exceeds this value, local is bypassed with
    skip reason ``context_too_large`` (LP-0MSF8XDG7000PERM) regardless of
    cache state — total context is too large for the local model slot.

    Supports both nested and flat config keys for production and test
    compatibility.  Config default: 100000.

    Returns 0 when not configured (disabled).
    """
    val = config.get("local_large_context_warm_cache_threshold")
    if val is None:
        val = config.get("server", {}).get(
            "local_large_context_warm_cache_threshold", 0
        )
    try:
        return max(0, int(val or 0))
    except (ValueError, TypeError):
        return 0


def _economic_bypass_serves_local(config: dict, priority: str | None = None) -> bool:
    """Whether the economic cold-cache bypass should be recovered locally.

    Priority-gated (AC3, LP-0MVDT94F0003VHUA): the flag replaces the retired
    mode-profile gate (``config-cheap.yaml`` set
    ``local_large_context_economic_bypass_serves_local: true``):

    - ``low``: always True — economic bypasses are served locally (entering
      the contention queue when all slots are busy) instead of falling back
      to a paid remote (cheap-mode semantics in both windows).
    - ``high``: always False — economic bypass routes remote (fast-mode
      semantics).
    - ``medium``: the merged base config flag
      (``server.local_large_context_economic_bypass_serves_local``; the
      merged base omits it, preserving today's remote-fallback behaviour).

    Supports both nested (``server:``) and flat config keys for test
    compatibility.  Default: false.
    """
    profile = (
        priority_routing_profile(
            priority,
            config.get("server", config) if isinstance(config, dict) else None,
        )
        if priority is not None
        else None
    )
    if profile is not None:
        return bool(profile.get("economic_bypass_serves_local"))
    val = config.get("local_large_context_economic_bypass_serves_local")
    if val is None:
        val = config.get("server", {}).get(
            "local_large_context_economic_bypass_serves_local", False
        )
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def _get_local_model_ctx_size(config: dict) -> int:
    """Read the local model's total context size (across all slots).

    Mirrors the per-model ``ctx-size`` in models.ini for the local model
    (LP-0MSAZXXDY005AWA1). Used to compute the actual per-slot context
    (ctx_size / active_slots) which clamps the large-context routing
    thresholds. 0 disables the clamp.
    """
    val = config.get("local_model_ctx_size")
    if val is None:
        val = config.get("server", {}).get("local_model_ctx_size", 0)
    try:
        return max(0, int(val or 0))
    except (ValueError, TypeError):
        return 0


def _get_active_local_slots(config: dict) -> int:
    """Return the number of currently active local slots.

    The slot count is a single definition: the ``server`` block's
    ``session_slot_pool_size`` (shipped value 4 since LP-0MXXWGOKK004NA6U). The per-mode profiles are
    retired (LP-0MVDT94F0003VHUA), so there is no fast/cheap distinction left;
    the historical "default/fast: 3, cheap: 2" pairs described profiles that no
    longer exist. The time-based slot scheduler was removed (operator-directed
    simplification LP-0MTZRM5HV0007S0V) — there is no schedule-aware live slot
    count. Returns 1 as a safe default when nothing is configured.

    A single-slot switch changes exactly this value; see
    ``docs/dev/single-slot-impact.md`` for what follows it and what does not.
    """
    server_cfg = config.get("server", config)
    try:
        val = server_cfg.get("session_slot_pool_size")
        if val is not None and int(val) > 0:
            return int(val)
    except (ValueError, TypeError):
        pass
    return 1


def _get_active_local_ctx_size(config: dict) -> int:
    """Return the currently active local context size.

    Static ``local_model_ctx_size`` from the active mode-profile config; the
    time-based slot scheduler was removed (operator-directed simplification
    LP-0MTZRM5HV0007S0V) so there is no per-period override.
    """
    return _get_local_model_ctx_size(config)


def _get_context_pressure_warn_ratio(config: dict) -> float:
    """Return the unified session-detection ratio.

    LP-0MTVXP7DG00613ZB AC3: ``context_pressure_warn_ratio`` is no longer a
    separate operator knob — the advisory warning fires at the single
    ``compaction_trigger_ratio`` detection threshold. The legacy key is
    ignored; this function remains the single read point for the routing-time
    advisory log.
    """
    try:
        ratio = float(compaction_config(config)["trigger_ratio"])
    except Exception:
        ratio = _DEFAULT_COMPACTION_TRIGGER_RATIO
    return max(0.0, ratio)


def context_pressure_ratio(estimated_tokens: int, ctx_size: int, slots: int) -> float:
    """Fraction of the effective per-slot context consumed by a session.

    Uses the same per-slot computation as the routing clamp
    (``ctx_size // slots - _LOCAL_ROUTING_OUTPUT_HEADROOM``); returns 0.0
    when the computation is not meaningful (ctx_size <= 0 or per-slot leaves
    no room for output tokens).

    Args:
        estimated_tokens: Session estimated prompt/context tokens.
        ctx_size: Total local model context (``local_model_ctx_size``).
        slots: Active local slot count.

    Returns:
        A float ratio (0.0 when disabled; > 1.0 when the session exceeds
        the effective per-slot context).
    """
    cap = effective_per_slot_threshold(ctx_size, slots)
    if cap <= 0 or estimated_tokens <= 0:
        return 0.0
    return estimated_tokens / cap


def should_warn_context_pressure(estimated_tokens: int, config: dict) -> bool:
    """Whether a session at ``estimated_tokens`` should trigger the
    context-pressure compaction advisory.

    LP-0MTVXP7DG00613ZB AC3: the advisory fires at the SAME threshold as
    prompt-assembly compaction (``compaction_trigger_ratio`` × effective
    per-slot clamp, strict ``>``) — one detection knob drives both the
    advisory log and the live compaction path. Returns False when compaction
    is disabled (trigger 0) or the session is at/below the trigger.

    Args:
        estimated_tokens: Session estimated prompt/context tokens.
        config: Proxy configuration (flat or nested ``server`` dict).

    Returns:
        True when the session should be flagged for compaction.
    """
    if estimated_tokens <= 0:
        return False
    try:
        from proxy.compaction import compaction_trigger_tokens

        trigger = compaction_trigger_tokens("fast", config)
    except Exception:
        return False
    if trigger <= 0:
        return False
    return int(estimated_tokens) > trigger


# ===================================================================
# Compaction config — LP-0MTG6RW3L003X122
# ===================================================================

# Default compaction trigger ratio (0.70 × effective per-slot context).
# LP-0MTVXP7DG00613ZB AC3: this is the SINGLE detection knob — the
# context_pressure advisory, the live compaction path and the 429 gate all
# fire from it (the legacy 0.8 context_pressure_warn_ratio is retired).
_DEFAULT_COMPACTION_TRIGGER_RATIO = 0.70

# Local→remote boundary compaction (LP-0MVTDU6Y1004ZCGX, parent
# LP-0MVRBQBDF0037OZ5): an INDEPENDENT, default-off knob. It is deliberately
# not derived from ``compaction_trigger_ratio`` so the operator's 2026-09-17
# decision to keep assembly-time compaction disabled cannot be undone by
# enabling the boundary trigger.
_DEFAULT_REMOTE_BOUNDARY_COMPACTION = False

# Minimum-size guard for boundary compaction (estimated tokens). A reasoned
# starting point, not a measured one: above trivial sessions and well below
# the ~180K assembly-time trigger, so only sessions whose remote prompt cost
# justifies the added summarisation latency are compacted. Operator-tunable
# via ``server.remote_boundary_compaction_min_tokens``.
_DEFAULT_REMOTE_BOUNDARY_COMPACTION_MIN_TOKENS = 20000

# Default summarizer context size (tokens). 8192 is enough for a short
# summarisation prompt + middle turns; avoids unnecessary KV cache footprint.
_DEFAULT_SUMMARIZER_CTX_SIZE = 8192

# Default summariser output budget (tokens). 512 tokens of summary text
# is enough for a concise middle-turn condensation without wasting GPU.
_DEFAULT_SUMMARIZER_MAX_TOKENS = 512

# Default HTTP timeout for the local summarizer call to llama-server.
# 600 seconds (10 minutes) — allows the summariser to wait for the local
# slot to become free when it is occupied by a long generating stream.
# This is critical for 1-slot deployments where a single generating request
# can hold the slot for many minutes (observed max dispatch_first_byte_ms
# was 713 s; sessions blocked 17-18 min before the 900 s upstream timeout
# fired).  See LP-0MU1RXEY10075TUU.
# An operator may override via ``server.compaction_summarizer_timeout``.
_DEFAULT_SUMMARIZER_TIMEOUT_SECONDS = 600.0

# Retry policy for transient summarizer failures (R3, LP-0MTTPXIAB0031AC4).
# The summarizer retries connection errors / read timeouts / 5xx / 429 up to
# ``summarizer_retries`` times (default 2) with a fixed inter-attempt delay
# before failing open (returns ""). Other 4xx responses (auth, model-not-
# found, …) are permanent and never retried. Configurable via
# ``server.compaction_summarizer_retries`` and
# ``server.compaction_summarizer_retry_delay_seconds``; 0 disables retries.
_DEFAULT_SUMMARIZER_RETRIES = 2
_DEFAULT_SUMMARIZER_RETRY_DELAY_SECONDS = 0.5

# Reasoning suppression for the compaction summarizer (LP-0MU58PBRD004OV1I).
# Reasoning models (Muse via opencode-go, DeepSeek) share the
# ``summarizer_max_tokens`` output budget with their reasoning tokens. With
# the upstream default effort (Muse: "high") they can spend the entire budget
# on reasoning and return an empty completion — which fails compaction and
# forces remote-only dispatch. "minimal" leaves room for the summary text.
# Configurable via ``server.summarizer_reasoning_effort``; an explicit
# ``null`` disables the override (use the upstream default).
_DEFAULT_SUMMARIZER_REASONING_EFFORT = "minimal"

# Disable Qwen "thinking" for the local summarizer via the llama-server
# ``chat_template_kwargs.enable_thinking`` request flag (LP-0MU58PBRD004OV1I).
# Configurable via ``server.summarizer_disable_thinking``.
_DEFAULT_SUMMARIZER_DISABLE_THINKING = True

# Dedicated system prompt for the proxy-side compaction summariser.
#
# Rationale (LP-0MTTSL2AW000A5OG — R1 companion): Pi delivers summarization
# instructions through TWO separate messages — SUMMARIZATION_SYSTEM_PROMPT
# (role + guard rails, dist/core/compaction/utils.js) and SUMMARIZATION_PROMPT
# (the structured format template, dist/core/compaction/compaction.js).
# R1 (LP-0MTTPXHTI0081WIR) merged both into a single system-prompt constant;
# this companion restores Pi's exact split so the model treats the transcript
# as material to summarise, not a conversation to continue:
#   - _SUMMARIZER_SYSTEM_PROMPT — role + "Do NOT continue / Do NOT respond /
#     ONLY output" guard rails (verbatim Pi SUMMARIZATION_SYSTEM_PROMPT).
#   - _SUMMARIZATION_PROMPT — the structured format template (Goal,
#     Constraints, Progress, Decisions, Next Steps, Critical Context),
#     appended AFTER the serialised <conversation> in the summarizer's USER
#     message (see proxy/compaction_summarizer.py:build_local_summarizer).
# Keeping Pi's wording verbatim closes the prompt-quality gap from the
# compaction comparison (docs/session-compaction-pi-comparison.md §5.1) and
# avoids format drift across the local Qwen and future remote `compact`
# (Muse → DeepSeek, LP-0MTT0O74N009E7N2) paths. Operators may override this
# system prompt per-installation by dropping a file at
# .sorraAgents/prompts/compaction-summarizer.txt (see
# proxy/compaction_summarizer.py:_resolve_system_prompt_override).
_SUMMARIZER_SYSTEM_PROMPT = (
    "You are a context summarization assistant. Your task is to read a "
    "conversation between a user and an AI coding assistant, then produce "
    "a structured summary following the exact format specified.\n"
    "\n"
    "Do NOT continue the conversation. Do NOT respond to any questions in the "
    "conversation. ONLY output the structured summary."
)

# Structured summarization format template — verbatim Pi SUMMARIZATION_PROMPT
# (dist/core/compaction/compaction.js). Delivered in the summarizer's USER
# message directly after the serialised <conversation> so the model follows
# the exact checkpoint format below for the condensed middle turns. File
# operations (<read-files>/<modified-files>) are appended to the OUTPUT by
# the file-ops tracker (R2, LP-0MTTPXI1Y003YFOU), matching Pi's
# utils.js:formatFileOperations — they are not part of the template.
_SUMMARIZATION_PROMPT = (
    "The messages above are a conversation to summarize. Create a structured "
    "context checkpoint summary that another LLM will use to continue the work.\n"
    "\n"
    "Use this EXACT format:\n"
    "\n"
    "## Goal\n"
    "[What is the user trying to accomplish? Can be multiple items if the "
    "session covers different tasks.]\n"
    "\n"
    "## Constraints & Preferences\n"
    "- [Any constraints, preferences, or requirements mentioned by user]\n"
    "- [Or \"(none)\" if none were mentioned]\n"
    "\n"
    "## Progress\n"
    "### Done\n"
    "- [x] [Completed tasks/changes]\n"
    "\n"
    "### In Progress\n"
    "- [ ] [Current work]\n"
    "\n"
    "### Blocked\n"
    "- [Issues preventing progress, if any]\n"
    "\n"
    "## Key Decisions\n"
    "- **[Decision]**: [Brief rationale]\n"
    "\n"
    "## Next Steps\n"
    "1. [Ordered list of what should happen next]\n"
    "\n"
    "## Critical Context\n"
    "- [Any data, examples, or references needed to continue]\n"
    "- [Or \"(none)\" if not applicable]\n"
    "\n"
    "Keep each section concise. Preserve exact file paths, function names, "
    "and error messages."
)

# Incremental summarization template — verbatim Pi UPDATE_SUMMARIZATION_PROMPT
# (dist/core/compaction/compaction.js). Used (R5, LP-0MTTPXIIX005Y0Z9) when the
# session already carries a compaction summary: the summarizer merges the NEW
# middle turns into the existing summary rather than regenerating from scratch,
# preserving all prior sections and updating only what changed. The existing
# summary is passed in the ``<previous-summary>`` block that precedes this
# template in the USER message (see proxy/compaction_summarizer.py).
_UPDATE_SUMMARIZATION_PROMPT = (
    "The messages above are NEW conversation messages to incorporate into the "
    "existing summary provided in <previous-summary> tags.\n"
    "\n"
    "Update the existing structured summary with new information. RULES:\n"
    "- PRESERVE all existing information from the previous summary\n"
    "- ADD new progress, decisions, and context from the new messages\n"
    "- UPDATE the Progress section: move items from \"In Progress\" to \"Done\" "
    "when completed\n"
    "- UPDATE \"Next Steps\" based on what was accomplished\n"
    "- PRESERVE exact file paths, function names, and error messages\n"
    "- If something is no longer relevant, you may remove it\n"
    "\n"
    "Use this EXACT format:\n"
    "\n"
    "## Goal\n"
    "[Preserve existing goals, add new ones if the task expanded]\n"
    "\n"
    "## Constraints & Preferences\n"
    "- [Preserve existing, add new ones discovered]\n"
    "\n"
    "## Progress\n"
    "### Done\n"
    "- [x] [Include previously done items AND newly completed items]\n"
    "\n"
    "### In Progress\n"
    "- [ ] [Current work - update based on progress]\n"
    "\n"
    "### Blocked\n"
    "- [Current blockers - remove if resolved]\n"
    "\n"
    "## Key Decisions\n"
    "- **[Decision]**: [Brief rationale] (preserve all previous, add new)\n"
    "\n"
    "## Next Steps\n"
    "1. [Update based on current state]\n"
    "\n"
    "## Critical Context\n"
    "- [Preserve important context, add new if needed]\n"
    "\n"
    "Keep each section concise. Preserve exact file paths, function names, "
    "and error messages."
)


def compaction_config(config: dict) -> dict:
    """Resolve the compaction configuration from the proxy config.

    Reads from the nested ``server.compaction_*`` keys (or flat keys for
    backward compatibility) and applies defaults where absent.

    Args:
        config: Proxy configuration (flat or nested ``server`` dict).

    Returns:
        A dict with keys:
            - trigger_ratio (float): Compaction trigger ratio.
            - summarizer_model_type (str): "local" or "remote".
            - summarizer_model_name (str): Model identifier (e.g. "Qwen").
            - summarizer_ctx_size (int): Context size for the summariser.
            - summarizer_max_tokens (int): Max output tokens for summary.
            - summarizer_system_prompt (str): Dedicated system prompt.
            - summarizer_retries (int): Retries on transient failures
              (0 disables).
            - summarizer_retry_delay_seconds (float): Inter-attempt delay.
            - remote_boundary_compaction (bool): Independent, default-off
              local→remote boundary compaction knob
              (LP-0MVTDU6Y1004ZCGX). Never reads
              ``compaction_trigger_ratio``.
            - remote_boundary_compaction_min_tokens (int): Minimum-size
              guard for boundary compaction (default 20 000).
    """
    server = config.get("server", {})

    # Trigger ratio
    trigger_ratio = server.get("compaction_trigger_ratio")
    if trigger_ratio is None:
        trigger_ratio = config.get("compaction_trigger_ratio")
    if trigger_ratio is None:
        trigger_ratio = _DEFAULT_COMPACTION_TRIGGER_RATIO
    try:
        trigger_ratio = float(trigger_ratio)
    except (ValueError, TypeError):
        trigger_ratio = _DEFAULT_COMPACTION_TRIGGER_RATIO

    # Summariser model
    model_cfg = server.get("summarizer_model", {})
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    summarizer_model_type = model_cfg.get("type", "local")
    summarizer_model_name = model_cfg.get("llama_model", "Qwen")

    # Summariser context size
    ctx_size = server.get("summarizer_ctx_size")
    if ctx_size is None:
        ctx_size = _DEFAULT_SUMMARIZER_CTX_SIZE
    try:
        ctx_size = int(ctx_size)
    except (ValueError, TypeError):
        ctx_size = _DEFAULT_SUMMARIZER_CTX_SIZE

    # Summariser max output tokens
    max_tokens = server.get("summarizer_max_tokens")
    if max_tokens is None:
        max_tokens = _DEFAULT_SUMMARIZER_MAX_TOKENS
    try:
        max_tokens = int(max_tokens)
    except (ValueError, TypeError):
        max_tokens = _DEFAULT_SUMMARIZER_MAX_TOKENS

    # Summariser reasoning effort (reasoning models only; explicit null disables)
    if "summarizer_reasoning_effort" in server:
        reasoning_effort = server.get("summarizer_reasoning_effort")
    elif "summarizer_reasoning_effort" in config:
        reasoning_effort = config.get("summarizer_reasoning_effort")
    else:
        reasoning_effort = _DEFAULT_SUMMARIZER_REASONING_EFFORT
    if isinstance(reasoning_effort, str):
        reasoning_effort = reasoning_effort.strip() or None

    # Disable local Qwen thinking for the summarizer (chat-template flag)
    disable_thinking = server.get("summarizer_disable_thinking")
    if disable_thinking is None:
        disable_thinking = config.get("summarizer_disable_thinking")
    if not isinstance(disable_thinking, bool):
        disable_thinking = _DEFAULT_SUMMARIZER_DISABLE_THINKING

    # Summarizer retries (transient failures only; 0 disables)
    retries = server.get("compaction_summarizer_retries")
    if retries is None:
        retries = config.get("compaction_summarizer_retries")
    try:
        retries = int(retries)
        retries = max(0, retries)
    except (ValueError, TypeError):
        retries = _DEFAULT_SUMMARIZER_RETRIES

    # Summarizer retry inter-attempt delay (seconds; 0 = no wait)
    retry_delay = server.get("compaction_summarizer_retry_delay_seconds")
    if retry_delay is None:
        retry_delay = config.get("compaction_summarizer_retry_delay_seconds")
    try:
        retry_delay = float(retry_delay)
        retry_delay = max(0.0, retry_delay)
    except (ValueError, TypeError):
        retry_delay = _DEFAULT_SUMMARIZER_RETRY_DELAY_SECONDS

    # Summarizer HTTP timeout (seconds; allows waiting for slot to free)
    timeout = server.get("compaction_summarizer_timeout")
    if timeout is None:
        timeout = config.get("compaction_summarizer_timeout")
    try:
        timeout = float(timeout)
        timeout = max(1.0, timeout)
    except (ValueError, TypeError):
        timeout = _DEFAULT_SUMMARIZER_TIMEOUT_SECONDS

    # Local→remote boundary compaction (LP-0MVTDU6Y1004ZCGX). Independent of
    # ``compaction_trigger_ratio``: this block must never read or write it.
    boundary_enabled = server.get("remote_boundary_compaction")
    if boundary_enabled is None:
        boundary_enabled = config.get("remote_boundary_compaction")
    if not isinstance(boundary_enabled, bool):
        boundary_enabled = _DEFAULT_REMOTE_BOUNDARY_COMPACTION

    boundary_min_tokens = server.get("remote_boundary_compaction_min_tokens")
    if boundary_min_tokens is None:
        boundary_min_tokens = config.get("remote_boundary_compaction_min_tokens")
    try:
        boundary_min_tokens = int(boundary_min_tokens)
    except (ValueError, TypeError):
        boundary_min_tokens = _DEFAULT_REMOTE_BOUNDARY_COMPACTION_MIN_TOKENS
    if boundary_min_tokens <= 0:
        # A non-positive guard would compact every session; fall back to the
        # agreed default (validate_compaction_config flags the raw value).
        boundary_min_tokens = _DEFAULT_REMOTE_BOUNDARY_COMPACTION_MIN_TOKENS

    return {
        "trigger_ratio": trigger_ratio,
        "summarizer_model_type": summarizer_model_type,
        "summarizer_model_name": summarizer_model_name,
        "summarizer_ctx_size": ctx_size,
        "summarizer_max_tokens": max_tokens,
        "summarizer_reasoning_effort": reasoning_effort,
        "summarizer_disable_thinking": disable_thinking,
        "summarizer_system_prompt": _SUMMARIZER_SYSTEM_PROMPT,
        "summarizer_retries": retries,
        "summarizer_retry_delay_seconds": retry_delay,
        "summarizer_timeout_seconds": timeout,
        "remote_boundary_compaction": boundary_enabled,
        "remote_boundary_compaction_min_tokens": boundary_min_tokens,
    }


def validate_compaction_config(config: dict) -> list[str]:
    """Validate the compaction configuration at startup.

    Checks that all required fields are present and within valid ranges.
    Returns a list of problem strings (empty when config is valid).

    Problem strings are prefixed with ``FATAL: `` when the server must not
    start, or ``WARNING: `` when the config is questionable but salvageable.

    Args:
        config: Proxy configuration (flat or nested ``server`` dict).

    Returns:
        List of problem strings (empty when config is valid).
    """
    problems: list[str] = []
    cfg = compaction_config(config)

    # trigger_ratio must be in [0, 1]
    tr = cfg["trigger_ratio"]
    if tr < 0 or tr > 1:
        problems.append(
            f"FATAL: compaction_trigger_ratio={tr!r} is outside "
            "valid range [0.0, 1.0]"
        )

    # summarizer_model must have a llama_model name
    model_name = cfg["summarizer_model_name"]
    if not model_name or not isinstance(model_name, str):
        problems.append(
            "FATAL: summarizer_model.llama_model must be a non-empty string"
        )

    # summarizer_ctx_size must be positive
    ctx_size = cfg["summarizer_ctx_size"]
    if ctx_size <= 0:
        problems.append(
            f"FATAL: summarizer_ctx_size={ctx_size} must be positive"
        )

    # summarizer_max_tokens must be positive
    max_tokens = cfg["summarizer_max_tokens"]
    if max_tokens <= 0:
        problems.append(
            f"FATAL: summarizer_max_tokens={max_tokens} must be positive"
        )

    # Local→remote boundary compaction (LP-0MVTDU6Y1004ZCGX) is validated on
    # the RAW configured values: ``compaction_config`` coerces bad values to
    # defaults, which would hide an operator typo behind a silent fallback.
    server_cfg = config.get("server", {}) if isinstance(config, dict) else {}
    if not isinstance(server_cfg, dict):
        server_cfg = {}
    flat = config if isinstance(config, dict) else {}

    raw_enabled = server_cfg.get("remote_boundary_compaction")
    if raw_enabled is None:
        raw_enabled = flat.get("remote_boundary_compaction")
    if raw_enabled is not None and not isinstance(raw_enabled, bool):
        problems.append(
            f"FATAL: remote_boundary_compaction={raw_enabled!r} must be a boolean"
        )

    raw_guard = server_cfg.get("remote_boundary_compaction_min_tokens")
    if raw_guard is None:
        raw_guard = flat.get("remote_boundary_compaction_min_tokens")
    if raw_guard is not None:
        # ``bool`` is an ``int`` subclass: True/False is not a token count.
        if isinstance(raw_guard, bool) or not isinstance(raw_guard, int):
            problems.append(
                f"FATAL: remote_boundary_compaction_min_tokens={raw_guard!r} "
                "must be a positive integer"
            )
        elif raw_guard <= 0:
            problems.append(
                f"FATAL: remote_boundary_compaction_min_tokens={raw_guard} "
                "must be positive"
            )

    return problems


# Output-token headroom reserved below the per-slot context when clamping
# routing thresholds (LP-0MSAZXXDY005AWA1). Ensures prompts routed local
# leave room for the model's completion tokens in the KV slot.
_LOCAL_ROUTING_OUTPUT_HEADROOM = 4096

# Default minimum effective per-slot large-context routing threshold.
# Below this, every realistic agent session exceeds the clamp and ALL local
# traffic silently bypasses to remote (LP-0MSAOQTJS000FFVM failure mode).
# Configurable via ``min_local_routing_threshold`` on the server config.
_DEFAULT_MIN_LOCAL_ROUTING_THRESHOLD = 10000


def effective_per_slot_threshold(ctx_size: int, slots: int) -> int:
    """Compute the effective per-slot large-context routing threshold.

    Mirrors the clamp applied by ``_effective_large_context_thresholds``:
    ``ctx_size // slots - _LOCAL_ROUTING_OUTPUT_HEADROOM`` (LP-0MSAZXXDY005AWA1).

    Returns 0 when the computation is not meaningful:
    - ``ctx_size`` <= 0 (clamp disabled)
    - ``slots`` <= 0
    - per-slot context does not leave room for output tokens
      (per_slot <= headroom)
    """
    if ctx_size <= 0 or slots <= 0:
        return 0
    per_slot = ctx_size // slots
    if per_slot <= _LOCAL_ROUTING_OUTPUT_HEADROOM:
        return 0
    return per_slot - _LOCAL_ROUTING_OUTPUT_HEADROOM


# Default large-context warm economic-ceiling ratio
# (LP-0MU466L1X003RTHN). The ratio scales the warm routing threshold
# linearly with the local model's total context size so a profile change
# (smaller model, different slot count) needs no manual threshold
# recalculation. 0 disables the ratio — the absolute
# ``local_large_context_warm_cache_threshold`` is then the only upper bound.
# The shipped ``config.yaml`` sets 0.3815 (= 100000 / 262144), the
# latency-derived ceiling calibrated to the ~37 tok/s @100K prefill floor.
_DEFAULT_ECONOMIC_CEILING_RATIO = 0.0


def _get_economic_ceiling_ratio(config: dict) -> float:
    """Read the large-context warm economic-ceiling ratio.

    Supports both nested (``server.local_large_context_economic_ceiling_ratio``)
    and flat config keys for production/test compatibility.

    Returns 0.0 when unset/disabled (the absolute
    ``local_large_context_warm_cache_threshold`` is then the only upper
    bound). Negative or non-numeric values are treated as 0.0.
    """
    val = config.get("local_large_context_economic_ceiling_ratio")
    if val is None:
        val = config.get("server", {}).get(
            "local_large_context_economic_ceiling_ratio",
            _DEFAULT_ECONOMIC_CEILING_RATIO,
        )
    try:
        return max(0.0, float(val or 0))
    except (ValueError, TypeError):
        return 0.0


def effective_large_context_economic_ceiling(config: dict) -> int:
    """Compute the latency-derived economic ceiling for the warm threshold.

    The ceiling is ``round(ratio × local_model_ctx_size)`` capped by the
    absolute ``local_large_context_warm_cache_threshold`` when that is > 0.
    It scales with the **model** context size (not the slot count): the
    physical per-slot clamp is the capacity term, this is the economic term
    (LP-0MU466L1X003RTHN).

    Returns 0 (warm cap disabled) when both the ratio and the absolute warm
    override are 0. When the ratio is 0 the absolute value is used verbatim
    (legacy behaviour). When ``local_model_ctx_size`` is 0 (scaling disabled)
    the absolute value is also returned.
    """
    ratio = _get_economic_ceiling_ratio(config)
    warm_override = _get_warm_cache_threshold(config)

    # Both inputs 0 -> warm cap explicitly disabled.
    if ratio <= 0 and warm_override <= 0:
        return 0
    # Ratio disabled or no ctx to scale with -> fall back to the absolute
    # (legacy) warm override.
    if ratio <= 0:
        return warm_override
    ctx_size = _get_local_model_ctx_size(config)
    if ctx_size <= 0:
        return warm_override
    ceiling = round(ratio * ctx_size)
    if warm_override > 0:
        ceiling = min(ceiling, warm_override)
    return ceiling


def warm_cap_ceiling_shortfall(config: dict) -> int:
    """Tokens of a configured warm cap that the economic ceiling shadows.

    ``local_large_context_warm_cache_threshold`` only supplies an UPPER
    bound on the economic ceiling (``round(ratio x local_model_ctx_size)``),
    so raising the absolute value above that ceiling does not move the
    effective warm cap at all — the economic term still binds. That silent
    no-op is what makes the two knobs a co-change (LP-0MVHSET0A008VU95).

    Returns:
        ``configured_absolute - economic_ceiling`` when the economic term is
        the smaller of the two, else 0. Also 0 when either knob is disabled
        (a ratio of 0 uses the absolute verbatim) or when there is no model
        ctx size to scale with — in both cases nothing is shadowed.
    """
    ratio = _get_economic_ceiling_ratio(config)
    warm_override = _get_warm_cache_threshold(config)
    if ratio <= 0 or warm_override <= 0:
        return 0
    ctx_size = _get_local_model_ctx_size(config)
    if ctx_size <= 0:
        return 0
    ceiling = round(ratio * ctx_size)
    return max(0, warm_override - ceiling)


def _effective_large_context_thresholds(config: dict) -> tuple[int, int]:
    """Return (cold, warm) thresholds under the 3-term warm model.

    WARM resolves through the 3-term model (LP-0MU466L1X003RTHN):

        warm = min(physical per-slot clamp, latency-derived economic ceiling)

    - **Physical term** — ``effective_per_slot_threshold(ctx_size, slots)``
      (= ``ctx_size // slots - _LOCAL_ROUTING_OUTPUT_HEADROOM``): a hard
      capacity limit. Prompts above it cannot fit the KV slot and must be
      routed remote to prevent context exhaustion (``finish_reason=length``,
      surfaced by pi as the misleading "maximum output token limit" error,
      LP-0MSAZXXDY005AWA1).
    - **Economic term** — ``effective_large_context_economic_ceiling(config)``:
      ``round(ratio × local_model_ctx_size)`` capped by the absolute
      ``local_large_context_warm_cache_threshold``. A latency/utilisation
      limit that scales with the model context size, so a profile change
      needs no manual threshold recalculation.

    The per-slot clamp dominates when ``slots >= 3``; the economic ceiling
    dominates when ``slots == 1``. The absolute warm config, when set, is
    retained as an upper bound inside the ceiling helper; a ratio of 0 falls
    back to the absolute value, and both 0 disables the warm cap.

    COLD is an **economic new-token threshold** and is NOT clamped or scaled:
    it defines the band (cold, warm] where the cached_ratio routing check
    (Check 2 in ``_should_skip_local``) operates. Clamping cold to the same
    cap as warm collapses the band to zero width, making the ratio check
    unreachable dead code (LP-0MSI2M5BT004BCDP).

    Returns the configured thresholds unchanged when ``local_model_ctx_size``
    is 0 (clamp disabled) or per-slot context cannot be computed: the
    economic ceiling then falls back to the absolute warm override.
    """
    cold = _get_large_context_threshold(config)
    ctx_size = _get_active_local_ctx_size(config)
    slots = _get_active_local_slots(config)

    # WARM: 3-term model (LP-0MU466L1X003RTHN). The economic ceiling replaces
    # the raw warm config as the economic term and already folds in the
    # absolute ``local_large_context_warm_cache_threshold`` as an upper bound.
    warm = effective_large_context_economic_ceiling(config)

    cap = effective_per_slot_threshold(ctx_size, slots)
    if cap <= 0:
        return cold, warm

    # The physical per-slot clamp is a hard capacity limit: warm is capped by
    # it, but only when the warm cap is enabled (> 0). COLD stays as the
    # economic new-token threshold so the (cold, warm] band remains non-empty
    # for Check 2 (cached_ratio routing) to operate in.
    if warm > 0:
        warm = min(warm, cap)
        # LP-0MTBOX45O005LD1S AC4: also clamp warm to the hard-routing cap
        # (the ratio keys were mode-aware; with the mode axis removed
        # LP-0MVDT94F0003VHUA the cap is a single unified ratio) so
        # ``context_too_large`` fires exactly at the hard cap — the SAME
        # single source as ``session_slot_max_prompt_tokens`` persistence.
        # No circularity: ``compute_hard_routing_cap`` derives its denominator
        # from the RAW warm config + per-slot threshold, not this clamped warm.
        # The per-mode ratios are retired (0 → disabled) and the mode axis is
        # gone (LP-0MVDT94F0003VHUA), so one unified ratio profile applies at
        # ANY slot count — the pool size (``session_slot_pool_size``, currently
        # 4) does not select a ratio set.
        try:
            _hard_cap = compute_hard_routing_cap("fast", config)
        except Exception:
            _hard_cap = 0
        if _hard_cap > 0:
            warm = min(warm, _hard_cap)
    return cold, warm


def _collect_local_ctx_pairs(config: dict) -> list[tuple[int, int]]:
    """The single (ctx_size, slots) pair the active mode profile runs with.

    Derived from the static ``local_model_ctx_size`` and
    ``session_slot_pool_size`` of the active profile. The time-based slot
    scheduler (whose entries could add per-period pairs) was removed
    (operator-directed simplification LP-0MTZRM5HV0007S0V), so there is
    exactly one pair.
    """
    server_cfg = config.get("server", config)
    ctx_size = _get_local_model_ctx_size(config)
    pairs: list[tuple[int, int]] = []
    try:
        pool = int(server_cfg.get("session_slot_pool_size", 0) or 0)
    except (ValueError, TypeError):
        pool = 0
    if pool > 0:
        pairs.append((ctx_size, pool))
    return pairs


def _get_min_local_routing_threshold(config: dict) -> int:
    """Read the minimum effective per-slot routing threshold from config.

    Supports both nested and flat config keys. Defaults to
    ``_DEFAULT_MIN_LOCAL_ROUTING_THRESHOLD`` (10000). An explicit 0 disables
    the minimum check (consistent with ``local_model_ctx_size: 0`` disabling
    the clamp).
    """
    val = config.get("min_local_routing_threshold")
    if val is None:
        val = config.get("server", {}).get(
            "min_local_routing_threshold", _DEFAULT_MIN_LOCAL_ROUTING_THRESHOLD
        )
    try:
        return max(0, int(val or 0))
    except (ValueError, TypeError):
        return _DEFAULT_MIN_LOCAL_ROUTING_THRESHOLD


# ---------------------------------------------------------------------------
# Hard local-routing caps (LP-0MTBOX45O005LD1S)
# ---------------------------------------------------------------------------
# Per-mode ratio of the effective per-slot context below which local routing
# is allowed.  Ratios are applied against the *effective per-slot threshold*
# (``ctx_size // slots - _LOCAL_ROUTING_OUTPUT_HEADROOM``) so they
# automatically rescale when the mode profile's slot count changes.
#
# Resolved caps (operator-approved 2026-08-27):
#   fast:  70 000 tokens  → ratio 70000/83285 ≈ 0.84049
#   cheap: 61 440 tokens  → ratio 61440/100000 = 0.6144
#
# Denominators are the effective warm/routing clamp (decision #4):
# ``min(warm_config, effective_per_slot_threshold)`` — the SAME value the
# warm-context routing check is clamped to (see
# ``_effective_large_context_thresholds``):
#   fast  schedule (3 slots x 262144 ctx):
#       per_slot = 262144//3 - 4096 = 83285; min(100000, 83285) = 83285
#       → 0.84049 x 83285 = 70000 EXACT
#   cheap schedule (2 slots x 262144 ctx):
#       per_slot = 262144//2 - 4096 = 126976; min(100000, 126976) = 100000
#       → 0.6144 x 100000 = 61440 EXACT
#
# A ratio of 0 (or absent) disables the hard cap.
_DEFAULT_HARD_ROUTING_CAP_RATIO_FAST = 0.0
_DEFAULT_HARD_ROUTING_CAP_RATIO_CHEAP = 0.0


def _get_hard_routing_cap_ratio(config: dict, mode: str) -> float:
    """Read the per-mode hard-routing-cap ratio from config.

    Supports both nested (``server.local_hard_routing_cap_ratio_<mode>``) and
    flat keys.  Mode must be ``"fast"`` or ``"cheap"``.
    A ratio of 0 (or absent) disables the hard cap.

    Args:
        config: Proxy configuration dict.
        mode: Operating mode ("fast" or "cheap").

    Returns:
        The ratio to apply (0.0 = disabled).
    """
    key = f"local_hard_routing_cap_ratio_{mode}"
    val = config.get(key)
    if val is None:
        val = config.get("server", {}).get(key, 0)
    try:
        ratio = float(val or 0)
    except (ValueError, TypeError):
        ratio = 0.0
    return max(0.0, ratio)


def compute_hard_routing_cap(mode: str, config: dict) -> int:
    """Resolve the hard-routing cap for *mode* against the active per-slot context.

    Returns the absolute token count at which local is hard-skipped (fast) or
    gated with a compaction response (cheap).  Computed as:
        ``ratio × effective_warm_clamp``
    rounded to the nearest integer, where ``effective_warm_clamp`` is
    ``min(warm_cache_threshold, effective_per_slot_threshold(ctx_size, slots))``
    — the SAME clamp the warm-context routing threshold resolves to
    (LP-0MTBOX45O005LD1S decision #4): the approved ratios are expressed
    against this clamp so the caps reproduce the approved absolutes (~70000 /
    61440) under the current fast/cheap schedules.  Falls back to the raw
    per-slot threshold when no warm threshold is configured (warm=0 disables
    the clamp).

    Rounding uses ``round()`` (not floor) to absorb float representation error
    (0.6144 × 100000 = 61439.999… in IEEE-754; floor would yield 61439).

    When the slot scheduler is available, the function uses the schedule-aware
    slot count and ctx_size so the cap rescales automatically on schedule
    transitions.  NOTE (cheap boot-static): when the slot scheduler is NOT
    available, the cheap profile falls back to its static pair
    (local_model_ctx_size=131072, 2 slots) → per-slot clamp
    min(100000, 61440)=61440 → 0.6144 × 61440 ≈ 37749, NOT the approved
    61440.  Production always runs the active mode profile's static pair
    (session_slot_pool_size set in the profile, per-slot ctx derived from
    local_model_ctx_size), so the approved absolute holds; the transient
    boot-static value is strictly more conservative and is accepted per the
    item's "caps rescale automatically when the profile's slot count
    changes" caveat.

    Args:
        mode: Operating mode ("fast" or "cheap").
        config: Proxy configuration dict.

    Returns:
        Absolute token cap (0 = disabled).
    """
    ratio = _get_hard_routing_cap_ratio(config, mode)
    if ratio <= 0:
        return 0
    ctx_size = _get_active_local_ctx_size(config)
    slots = _get_active_local_slots(config)
    per_slot = effective_per_slot_threshold(ctx_size, slots)
    if per_slot <= 0:
        return 0
    warm = _get_warm_cache_threshold(config)
    if warm > 0:
        per_slot = min(per_slot, warm)
    if per_slot <= 0:
        return 0
    return round(ratio * per_slot)


def check_hard_routing_cap(
    estimated_tokens: int, mode: str, config: dict
) -> bool:
    """Whether ``estimated_tokens`` exceeds the hard-routing cap for *mode*.

    Args:
        estimated_tokens: Estimated prompt/context tokens for the request.
        mode: Operating mode ("fast" or "cheap").
        config: Proxy configuration dict.

    Returns:
        ``True`` when the estimate is above the cap (local must be skipped).
    """
    cap = compute_hard_routing_cap(mode, config)
    if cap <= 0:
        return False  # cap disabled
    return estimated_tokens > cap


def _build_compaction_gate_response(
    estimated_tokens: int, cap: int, priority: str, session_id: str | None,
    model_name: str | None,
) -> Response:
    """Build a 429 response that gates the request for client-side compaction.

    Used when the hard-routing cap is exceeded by a low-priority request
    (cheap semantics, AC3 — the client compacts instead of spending on a
    paid remote).  The response includes:
    - HTTP 429 status code
    - ``X-Compaction-Gate: true`` header
    - ``X-Compaction-Estimated-Tokens`` header
    - ``X-Compaction-Cap`` header
    - JSON body with ``error`` and compaction guidance

    This is NOT a remote fallback — it tells the client to compact its
    session before retrying.

    Args:
        estimated_tokens: The estimated token count that triggered the gate.
        cap: The hard-routing cap that was exceeded.
        priority: Effective priority ("low") that triggered the gate.
        session_id: Session ID for the request (may be None).
        model_name: Model name for the request.

    Returns:
        A FastAPI ``Response`` to return to the client.
    """
    headers = {
        "Content-Type": "application/json",
        "X-Compaction-Gate": "true",
        "X-Compaction-Estimated-Tokens": str(estimated_tokens),
        "X-Compaction-Cap": str(cap),
        "X-Compaction-Priority": priority,
    }
    if session_id:
        headers["X-Session-Id"] = session_id
    headers["X-Resolved-Model"] = f"local/{model_name}" if model_name else "local/unknown"
    payload = {
        "error": {
            "type": "compaction_gate",
            "code": "context_too_large_for_local",
            "message": (
                f"Context ({estimated_tokens} tokens) exceeds the local "
                f"routing cap ({cap} tokens) at priority {priority!r}. "
                "Compact the session before retrying (see the "
                "context_pressure guidance signal)."
            ),
        },
        "status": 429,
        "estimated_tokens": estimated_tokens,
        "cap": cap,
        "priority": priority,
    }
    return JSONResponse(status_code=429, content=payload, headers=headers)


def _is_compaction_gate_response(response) -> bool:
    """Whether *response* is the low-priority compaction gate (429).

    The gate is a TERMINAL response (LP-0MTBOX45O005LD1S AC2): it must
    reach the client as-is and must never trigger the fallback cycle's
    local-4xx branch, which would silently re-route to the next remote
    provider.  Detected via the ``X-Compaction-Gate`` header emitted by
    :func:`_build_compaction_gate_response`.
    """
    try:
        headers = getattr(response, "headers", {}) or {}
        return str(headers.get("X-Compaction-Gate", "")).lower() == "true"
    except Exception:
        return False


def validate_local_routing_config(config: dict) -> list[str]:
    """Validate the ctx-size / slot-count routing clamp configuration.

    Computes the effective per-slot large-context routing threshold
    (``ctx_size // slots - _LOCAL_ROUTING_OUTPUT_HEADROOM``, mirroring
    ``_effective_large_context_thresholds``) for the (ctx_size, slots) pair
    the active mode profile runs with — the static
    ``local_model_ctx_size``/``session_slot_pool_size`` — and reports a
    problem when the threshold falls below the configured minimum (default
    10000 tokens).

    A threshold this small means every realistic agent session exceeds the
    clamp, silently bypassing ALL local traffic to remote providers (the
    2026-08-02 failure mode, LP-0MSAOQTJS000FFVM).

    Returns a list of human-readable problem descriptions (empty when the
    config is consistent). When ``min_local_routing_threshold_fatal`` is
    set, each problem is prefixed with ``FATAL: `` so callers can fail
    startup; otherwise callers log a WARNING.
    """
    min_threshold = _get_min_local_routing_threshold(config)
    fatal = bool(
        config.get("server", {}).get("min_local_routing_threshold_fatal", False)
        or config.get("min_local_routing_threshold_fatal", False)
    )

    problems: list[str] = []

    # --- session_slot_pool_size is REQUIRED (LP-0MTCZ35X7009IZKE) ---------
    # The legacy ``local_max_concurrent_queries`` fallback was removed; the
    # slot pool is the single source of truth for both llama-server's
    # --parallel and the local dispatch lease pool. Refuse to start when it
    # is missing or invalid so a stale config cannot silently drop to a
    # 1-slot pool (the original single-slot regression). Unconditional FATAL
    # — independent of min_local_routing_threshold_fatal.
    server_cfg = config.get("server", config)
    raw_pool = server_cfg.get("session_slot_pool_size", None)
    try:
        pool_val = int(raw_pool or 0)
    except (ValueError, TypeError):
        pool_val = 0
    if pool_val <= 0:
        problems.append(
            "FATAL: session_slot_pool_size is required in the server config "
            "(controls llama-server --parallel and the local dispatch lease "
            f"pool); found {raw_pool!r}. Add session_slot_pool_size to the "
            "server section (LP-0MTCZ35X7009IZKE)."
        )

    # --- warm cap shadowed by the economic ceiling (LP-0MVHSET0A008VU95) ---
    # effective_warm = min(physical clamp, economic ceiling, absolute), where
    # the economic ceiling is round(ratio x local_model_ctx_size). An absolute
    # value ABOVE that ceiling never binds, so raising it alone is a silent
    # no-op. Reported independently of min_local_routing_threshold so the two
    # knobs stay a co-change.
    shortfall = warm_cap_ceiling_shortfall(config)
    if shortfall > 0:
        warm_abs = _get_warm_cache_threshold(config)
        ratio = _get_economic_ceiling_ratio(config)
        ctx = _get_local_model_ctx_size(config)
        problems.append(
            f"local_large_context_warm_cache_threshold={warm_abs} is shadowed "
            f"by the economic ceiling round({ratio} x {ctx}) = {warm_abs - shortfall}"
            f": the effective warm cap will be {warm_abs - shortfall}, not "
            f"{warm_abs} ({shortfall} tokens lost). Raise "
            "local_large_context_economic_ceiling_ratio to at least "
            f"{warm_abs}/{ctx} (the two knobs must move together, "
            "LP-0MVHSET0A008VU95)."
        )

    if min_threshold <= 0:
        return problems  # minimum check disabled (min_local_routing_threshold: 0)

    for ctx, slots in _collect_local_ctx_pairs(config):
        if ctx <= 0:
            continue  # clamp disabled for this pair
        threshold = effective_per_slot_threshold(ctx, slots)
        if threshold <= 0:
            # Per-slot context leaves no room for output tokens; the clamp
            # leaves thresholds unchanged rather than clamping, so nothing
            # below the minimum can be derived here.
            continue
        if threshold < min_threshold:
            msg = (
                f"local_model_ctx_size={ctx} with {slots} slots yields "
                f"effective per-slot large-context routing threshold "
                f"{threshold} ({ctx}//{slots} - "
                f"{_LOCAL_ROUTING_OUTPUT_HEADROOM} headroom), below the "
                f"minimum of {min_threshold}. Every prompt above {threshold} "
                f"tokens bypasses local to remote, silently disabling local "
                f"routing (LP-0MSAOQTJS000FFVM). Increase ctx-size or reduce "
                f"slots."
            )
            problems.append(f"FATAL: {msg}" if fatal else msg)
    return problems


async def _estimate_effective_prompt_tokens_for_routing(
    request,
    body_json: dict,
    tokenizer=None,
) -> int:
    """Estimate prompt tokens for routing, including active session history.

    ``proxy_with_fallback`` runs before local session handling has a chance to
    compute/forward deltas. For long-running sessions, the incoming request
    body may be small while the active session history is very large.

    To avoid missing cache-cold large-context bypass in that case, this helper
    takes the max of:

    - incoming request token estimate
    - existing session history token estimate (if a session header resolves)

    ``tokenizer`` (optional native tokenizer, LP-0MSEQ71IF0003FRT) is passed
    through to both estimates so routing clamps compare Qwen-native counts
    consistently with the persistence cap.
    """
    estimated_tokens = _estimate_prompt_tokens_for_routing(body_json, tokenizer=tokenizer)

    try:
        from proxy.session import _resolve_session_id_header

        session_id, _ = _resolve_session_id_header(getattr(request, "headers", {}))
        if not session_id:
            return estimated_tokens

        import proxy.server as _srv

        session_manager = getattr(_srv, "session_manager", None)
        if session_manager is None:
            return estimated_tokens

        session = await session_manager.get(session_id)
        if session is None:
            return estimated_tokens

        session_messages = getattr(session, "messages", None)
        if not isinstance(session_messages, list) or not session_messages:
            return estimated_tokens

        session_tokens = _estimate_prompt_tokens_for_routing(
            {"messages": session_messages}, tokenizer=tokenizer
        )
        if session_tokens > estimated_tokens:
            logger.info(
                "routing_estimate_session session=%s request_tokens=%d session_tokens=%d",
                session_id[:8],
                estimated_tokens,
                session_tokens,
            )

        return max(estimated_tokens, session_tokens)
    except Exception:
        return estimated_tokens


async def _projected_dispatch_tokens(
    request,
    body_json: dict,
    estimated_tokens: int,
    tokenizer=None,
) -> int | None:
    """Project the token size of the body the dispatcher will actually send.

    A returning session does **not** resend its conversation: ``_handle_session``
    forwards only the delta (``delta_messages``) once the stored history matches.
    The residency ladder can only price what is sent, so this projects that
    body's size from the same session store and the same ``compute_delta`` the
    dispatcher itself uses.

    Returns ``None`` — keeping the pre-change full-prompt pricing — whenever a
    projection is not justified: no request/session header, no store, no stored
    history, a history mismatch, an empty delta, or a projection that is not
    smaller than the conversation. Fail-open by contract: any exception reads
    as "cannot project", never as an error and never as a fabricated delta.
    """
    try:
        from proxy.session import _resolve_session_id_header

        session_id, _ = _resolve_session_id_header(getattr(request, "headers", {}))
        if not session_id:
            return None

        import proxy.server as _srv

        session_manager = getattr(_srv, "session_manager", None)
        if session_manager is None:
            return None

        session = await session_manager.get(session_id)
        if session is None:
            return None

        stored = getattr(session, "messages", None)
        incoming = body_json.get("messages") if isinstance(body_json, dict) else None
        if not isinstance(stored, list) or not stored:
            return None
        if not isinstance(incoming, list) or not incoming:
            return None

        delta, history_matches = session_manager.compute_delta(stored, incoming)
        if not history_matches or not delta:
            return None

        dispatch_tokens = _estimate_prompt_tokens_for_routing(
            {"messages": delta}, tokenizer=tokenizer
        )
        if dispatch_tokens <= 0 or dispatch_tokens >= int(estimated_tokens):
            return None
        return int(dispatch_tokens)
    except Exception:
        return None


class _RoutingEstimateCache:
    """Lazily-computed, per-cycle routing token estimate.

    The authoritative routing estimate (``_get_tokenizer_for_model`` +
    ``_estimate_effective_prompt_tokens_for_routing`` +
    ``token_estimate_multiplier``) is **model-scoped**, not provider-scoped, so
    every per-entry consumer in a fallback cycle — the local
    ``_should_skip_local`` gate and the per-entry ``max_context_tokens``
    ceiling — must share ONE computation (LP-0MVF9N2QL001CDA7 AC4).

    Lazy: a cycle that never consults the estimate (e.g. an ungated remote
    chain) pays no tokenizer pass at all. ``recompute()`` refreshes it after
    the request body has been rewritten in place (compaction).
    """

    def __init__(self, request, body_json: dict, model_config: dict, config: dict):
        self._request = request
        self._body_json = body_json
        self._model_config = model_config
        self._config = config
        self._value: int | None = None
        self.tokenizer = None
        self.multiplier = 1.0

    async def get(self) -> int:
        """Return the cached estimate, computing it on first use."""
        if self._value is None:
            await self.recompute()
        return int(self._value or 0)

    async def recompute(self) -> int:
        """Re-estimate from the current body (after in-place compaction)."""
        self.tokenizer, self.multiplier = _get_tokenizer_for_model(
            self._model_config, self._config
        )
        tokens = await _estimate_effective_prompt_tokens_for_routing(
            self._request, self._body_json, tokenizer=self.tokenizer
        )
        if self.multiplier != 1.0:
            tokens = int(tokens * self.multiplier)
        self._value = int(tokens or 0)
        return self._value


# ---------------------------------------------------------------------------
# Residency-aware admission (LP-0MVN1IQTF0037WTG AC1/AC3)
#
# Local admission used to be priced purely from a *prediction*
# (`expected_cached_ratio` / the `slot_cache_ratio` sidecar). Under contention
# that prediction is structurally wrong: 27 sessions cycled through 2 slots in
# 5.4 h on 2026-10-24, aggregate prefix reuse was 26.1 % (median 15.6 % for
# prompts >20k), and the same 49,103-token prompt scored `n_past=738` on one
# attempt and 100 % reuse on the immediate retry. The router therefore prices
# and gates on the *measured* resident prefix read from the cached `/slots`
# snapshot (see `proxy.residency`), falling back one rung at a time when the
# measurement is unavailable.
# ---------------------------------------------------------------------------

#: Default threshold for `server.local_resident_prefix_min_ratio`: a large
#: prompt is admitted locally only when at least this fraction of it is already
#: resident in the session's slot. ``0`` disables the gate entirely.
RESIDENT_PREFIX_MIN_RATIO_DEFAULT: float = 0.5

#: Single rollback switch for the unmeasured-cold enforcement
#: (LP-0MW81DFML006O5KL → rollback added by LP-0MW81DJZ60049X5W):
#: ``server.local_unmeasured_residency_cold_enabled``. Unset/``true`` (the
#: shipped default, matching the intended post-rollout behaviour) keeps an
#: *unmeasured* prefix residency cold, so a prompt above the cold threshold
#: falls through to the remote chain. ``false`` (or ``0``) restores the
#: pre-change behaviour byte-for-byte: an unmeasured basis degrades to the
#: predicted sidecar ratio, logging ``admit_predicted`` / ``skip_predicted``,
#: exactly as before LP-0MW81DFML006O5KL. One value, no code revert.
UNMEASURED_RESIDENCY_COLD_ENABLED_KEY: str = (
    "local_unmeasured_residency_cold_enabled"
)
UNMEASURED_RESIDENCY_COLD_ENABLED_DEFAULT: bool = True

#: Skip reason emitted when a large prompt's measured reusable prefix is below
#: `local_resident_prefix_min_ratio`.
SKIP_REASON_RESIDENT_PREFIX: str = "resident_prefix_insufficient"

#: Skip reason emitted when a prompt above the cold threshold has **no**
#: measurement of the session's resident prefix at all
#: (``residency_source=unknown``: no fresh ``/slots`` snapshot, no slot
#: ownership, or a probe that raised). Unmeasured is *cold*
#: (LP-0MW81DFML006O5KL): without a measurement the warm threshold has no
#: basis, so the cold threshold governs and the prompt falls through to the
#: remote chain instead of being admitted on the predicted cache ratio.
#: Deliberately distinct from the *measured zero* denial
#: (``SKIP_REASON_RESIDENT_PREFIX``) so "nothing was measured" and "measured
#: as not resident" stay separable in the log and the usage report.
SKIP_REASON_UNMEASURED_COLD: str = "unmeasured_residency_cold"

#: Admission-decision values that were logged while the ladder still
#: **fail-open** on an unmeasured basis (LP-0MVN4LANP0069QQM AC5): no fresh
#: snapshot and no ownership degraded to the predicted sidecar ratio, logged as
#: ``admit_predicted`` / ``skip_predicted`` with ``n_past_actual=none``.
#: Retired by LP-0MW81DFML006O5KL — an unmeasured prompt above the cold
#: threshold is now denied with :data:`SKIP_REASON_UNMEASURED_COLD` — but kept
#: in the vocabulary so historical log lines (and the parsers that read them)
#: keep their meaning.
DECISION_ADMIT_PREDICTED: str = "admit_predicted"
DECISION_SKIP_PREDICTED: str = "skip_predicted"

#: Skip reasons an idle local backend may override (LP-0MVGD9Z8Z0055Y5J). The
#: idle-exempt override is the last *economic* rung of the admission ladder (the
#: last-resort rung below it only fires when no remote can serve the request),
#: so the residency gate must not silently disable it: an idle GPU still serves
#: cold work. The physical `context_too_large` cap is never overridable, and
#: neither is the unmeasured-cold denial: it reports a *missing measurement*,
#: not a price an idle GPU can beat — the 2026-11-07 incident admitted 55k
#: prompts precisely because nothing had been measured
#: (LP-0MW81DFML006O5KL). The last-resort rung stays the final local override
#: once no remote provider can serve the request.
IDLE_OVERRIDABLE_SKIP_REASONS: tuple[str, ...] = (
    "large_context_bypass",
    SKIP_REASON_RESIDENT_PREFIX,
)

#: Provenance of a residency measurement, reported in the admission log line.
RESIDENCY_SOURCE_MEASURED = "measured"       # live cached prefix from /slots
RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH = "measured_last_dispatch"
#: A live slot measured exactly 0 but the session has a **recorded prefix**
#: whose message fingerprints still prefix-match the incoming conversation, so
#: the restored snapshot the dispatcher is about to load is priced from that
#: record instead of the empty slot (LP-0MXI6I52V0027124 D2).
RESIDENCY_SOURCE_RECORDED_PREFIX = "recorded_prefix"
#: The router's own routing credit (:func:`expected_cached_ratio`) — the ratio
#: it already trusts and logs as ``routing_check cached_ratio=``. Covers the
#: case the in-memory record cannot: a prefix restored from the **disk
#: sidecar** by :func:`proxy.slot_cache_ratio.seed_cached_ratio`, which is how
#: 82 % of restores are found (LP-0MXI6I52V0027124).
RESIDENCY_SOURCE_ROUTING_CREDIT = "routing_credit"
#: A prefix measured by *another* session whose message fingerprints still cover
#: this conversation (LP-0MXLSILDX006NBWU). llama-server's prompt cache is global,
#: so this warmth is real even when this session's own slot is empty — which is
#: exactly when the per-session rungs above cannot help.
RESIDENCY_SOURCE_CROSS_SESSION = "cross_session"

#: Why a cross-session warmth credit did not decide the verdict
#: (LP-0MXM4UGM6004UVXZ). Closed on purpose: a free-text reason would recreate the
#: ambiguity these fields remove.
WARMTH_DECLINE_OWN_SUFFICIENT = "own_ratio_sufficient"
WARMTH_DECLINE_NOT_BETTER = "credit_not_better"
WARMTH_DECLINE_BELOW_MIN = "below_min_ratio"
WARMTH_DECLINE_NOT_REACHED = "not_reached"

WARMTH_DECLINE_REASONS = (
    WARMTH_DECLINE_OWN_SUFFICIENT,
    WARMTH_DECLINE_NOT_BETTER,
    WARMTH_DECLINE_BELOW_MIN,
    WARMTH_DECLINE_NOT_REACHED,
)
#: ``measured_last_dispatch``: the last local dispatch's measured ``total``
#: (``proxy.measured_prefill``) for the ``(model, session)`` pair. The next
#: *measurement* rung when the deployed llama.cpp build reports no per-slot
#: cached-prefix field (LP-0MVT2PY3J00077W6).
RESIDENCY_SOURCE_SESSION_SLOT = "session_slot"  # owns the slot, size unknown
RESIDENCY_SOURCE_NON_RESIDENT = "non_resident"  # owns no slot (view is fresh)
RESIDENCY_SOURCE_UNKNOWN = "unknown"            # no fresh view and no ownership

#: ``measurement=`` provenance value for a decision that *is* measured.
MEASUREMENT_MEASURED = "measured"
#: Closed vocabulary for a decision that *cannot* be measured
#: (LP-0MVT2Q1SD009JLKD). Each value names a different cause, so an
#: unmeasured decision is attributable instead of a bare ``none``:
#:
#: - ``no_slot`` — the session owns no slot in a *fresh* view, so there is
#:   nothing to measure (a measured zero, never a fabricated ratio);
#: - ``no_prior_measurement`` — the session owns its slot but no local
#:   dispatch has been measured for the ``(model, session)`` pair yet;
#: - ``capture_disabled`` — the ``local_measured_cache_abort_enabled``
#:   rollback is off, so capture cannot happen at all;
#: - ``stale_view`` — the residency view is absent or stale (no fresh
#:   ``/slots`` snapshot), so the pool state is genuinely unknown.
MEASUREMENT_UNAVAILABLE_NO_SLOT = "unavailable:no_slot"
MEASUREMENT_UNAVAILABLE_NO_PRIOR = "unavailable:no_prior_measurement"
MEASUREMENT_UNAVAILABLE_STALE_VIEW = "unavailable:stale_view"
MEASUREMENT_UNAVAILABLE_CAPTURE_DISABLED = "unavailable:capture_disabled"

#: The whole closed vocabulary, in precedence order (first match wins).
#: ``measurement=`` on a decision line is always exactly one of these.
MEASUREMENT_VOCABULARY: tuple[str, ...] = (
    MEASUREMENT_MEASURED,
    MEASUREMENT_UNAVAILABLE_CAPTURE_DISABLED,
    MEASUREMENT_UNAVAILABLE_NO_PRIOR,
    MEASUREMENT_UNAVAILABLE_NO_SLOT,
    MEASUREMENT_UNAVAILABLE_STALE_VIEW,
)

#: ``threshold_applied=`` vocabulary (LP-0MW81DHPH00650NY AC1): which token
#: threshold governed one admission decision. Recorded together with the
#: residency basis (``residency_source`` / ``measurement``), so a local
#: admission of a prompt above the cold threshold is explainable from the line
#: alone instead of needing the ladder reconstructed by hand:
#:
#: - ``cold`` — the cold-cache threshold (38 000) governs, because **no**
#:   measured residency backs the prompt: the unmeasured-cold denial
#:   (``unmeasured_residency_cold``) and the measured-zero denial
#:   (``non_resident``) both fall here;
#: - ``warm`` — the warm hard cap (120 000) governs, because the session's
#:   reusable prefix *is* measured-resident (``measured`` /
#:   ``measured_last_dispatch`` / ``session_slot``);
#: - ``none`` — the decision has no residency basis at all (the ladder is
#:   disabled: ``facts`` is ``None``), so no token threshold is attributed.
THRESHOLD_APPLIED_COLD: str = "cold"
THRESHOLD_APPLIED_WARM: str = "warm"
THRESHOLD_APPLIED_NONE: str = "none"

#: The whole closed vocabulary: ``threshold_applied=`` is exactly one of these.
THRESHOLD_APPLIED_VOCABULARY: tuple[str, ...] = (
    THRESHOLD_APPLIED_COLD,
    THRESHOLD_APPLIED_WARM,
    THRESHOLD_APPLIED_NONE,
)


def applied_threshold(
    facts,
    *,
    cold_cache_threshold: int | None,
    warm_cache_threshold: int | None,
) -> tuple[str, int | None]:
    """Return ``(threshold_applied, threshold_value)`` for one decision.

    The *basis* selects the threshold, never the predicted cache ratio
    (LP-0MW81DHPH00650NY AC1):

    - measured-resident facts (``measured`` / ``measured_last_dispatch`` /
      ``session_slot``) keep the warm hard cap — the prompt may be served
      locally above the cold threshold precisely because its prefix is known
      to be resident;
    - a facts object that is *not* resident (the unmeasured ``unknown`` basis
      and the measured-zero ``non_resident`` basis) falls to the cold
      threshold, because the warm threshold has no measurement to stand on;
    - no facts at all (residency ladder disabled) records ``none``: the
      decision was not made against a token threshold, so attributing one
      would fabricate a basis.

    ``threshold_value`` is the configured value of that threshold, read from
    the caller's arguments so a retune is visible on the line; ``None`` (logged
    as ``none``) when no value was supplied or the threshold is ``0``
    (disabled).
    """
    if facts is None:
        return THRESHOLD_APPLIED_NONE, None
    if getattr(facts, "resident", False):
        return THRESHOLD_APPLIED_WARM, warm_cache_threshold or None
    return THRESHOLD_APPLIED_COLD, cold_cache_threshold or None


@dataclass(frozen=True)
class ResidentPrefixFacts:
    """What the live slot state says about one session's reusable prefix."""

    n_past_actual: int | None
    reuse_ratio: float
    slot_owner_session: str | None
    source: str
    view_known: bool = False
    #: ``residency_snapshot_age_s=`` provenance (LP-0MXBECMTA006JU7R): the age
    #: of the residency view this decision was actually measured against, from
    #: the same :attr:`proxy.residency.ResidencyView.snapshot_age` the ladder
    #: read. ``None`` when no snapshot exists (never ``0.0``, which would read
    #: as a snapshot taken at decision time).
    snapshot_age: float | None = None
    #: ``measurement=`` provenance: ``MEASUREMENT_MEASURED`` when the ratio
    #: came from a real measurement, otherwise one of the closed
    #: ``unavailable:<reason>`` values (see :func:`measurement_reason`).
    measurement: str | None = None

    @property
    def resident(self) -> bool:
        """True when the session has a reusable prefix (measured or restore path).

        This is a *closed whitelist*, and a source missing from it can never
        admit: the ladder refuses at ``elif not facts.resident`` **before** it
        ever compares ``reuse_ratio`` to ``min_ratio``. Adding a rung therefore
        means adding its source here — the recorded-prefix and routing-credit
        rungs shipped without doing so and refused 19 decisions carrying
        ``reuse_ratio`` up to 0.73 (2011-12-11, LP-0MXI6I52V0027124), which is
        what this membership and its test exist to prevent.
        """
        return self.source in (
            RESIDENCY_SOURCE_MEASURED,
            RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH,
            # Restore-path bases (LP-0MXI6I52V0027124). Both describe a prefix
            # the dispatcher restores for this session: the recorded one is
            # fingerprint-checked against the incoming conversation, and the
            # routing credit was validated the same way when it was seeded.
            # ``session_slot`` above is weaker than either — pure ownership with
            # no measurement at all — so excluding these two while admitting
            # that one would be incoherent.
            RESIDENCY_SOURCE_RECORDED_PREFIX,
            RESIDENCY_SOURCE_ROUTING_CREDIT,
            RESIDENCY_SOURCE_CROSS_SESSION,
            RESIDENCY_SOURCE_SESSION_SLOT,
        )


def measurement_reason(
    source: str | None = None,
    *,
    view_known: bool = False,
    capture_enabled: bool = True,
) -> str:
    """The single closed-vocabulary ``measurement=`` value for a decision.

    Deterministic precedence (LP-0MVT2Q1SD009JLKD), first match wins:

    1. a **measured** source (live cached prefix or the last measured
       dispatch) ⇒ ``measured`` — a real measurement needs no reason, and the
       capture rollback never re-labels one;
    2. a **slot-owning** session (``session_slot``) ⇒
       ``unavailable:capture_disabled`` when the capture rollback is off (this
       wins over ``no_prior_measurement``: the operator must be able to tell
       "the feature is off" from "nothing was measured"), else
       ``unavailable:no_prior_measurement``;
    3. a **fresh view** with no slot of this session's ⇒ ``unavailable:no_slot``
       — the zero is a measured fact, not an absence of data;
    4. anything else — an ``unknown`` source, or no residency facts at all
       (``source=None``: the gate is disabled, or the caller logged without
       resolving one) ⇒ ``unavailable:stale_view``, because no fresh residency
       view informed the decision.

    Never raises: a metric derivation must not become an admission failure
    mode.
    """
    if source in (RESIDENCY_SOURCE_MEASURED, RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH):
        return MEASUREMENT_MEASURED
    if source == RESIDENCY_SOURCE_SESSION_SLOT:
        return (
            MEASUREMENT_UNAVAILABLE_NO_PRIOR
            if capture_enabled
            else MEASUREMENT_UNAVAILABLE_CAPTURE_DISABLED
        )
    if view_known:
        return MEASUREMENT_UNAVAILABLE_NO_SLOT
    return MEASUREMENT_UNAVAILABLE_STALE_VIEW


def _closed_measurement_value(measurement: str | None) -> str:
    """Normalise *measurement* into the closed vocabulary — never absent.

    Every ``routing_resident_prefix`` line carries exactly one ``measurement=``
    value (AC2). ``facts`` is ``None`` when the residency gate is disabled
    (``local_resident_prefix_min_ratio: 0``) or when a caller logs a decision
    without resolving one, and a future producer could set a value outside the
    vocabulary: both report ``unavailable:stale_view`` (no fresh residency view
    informed the decision), so a line can carry neither zero nor two reasons and
    the vocabulary cannot widen silently.
    """
    if isinstance(measurement, str) and measurement in MEASUREMENT_VOCABULARY:
        return measurement
    return MEASUREMENT_UNAVAILABLE_STALE_VIEW


#: ``residency_cause=`` vocabulary (LP-0MXB3EN05005IIVL AC1). A
#: ``resident_prefix_insufficient`` line carries exactly one of these, so the
#: two causes that were previously separable only by joining
#: ``slot_owner_session`` against ``session=`` are readable from the line
#: alone. The 48 h baseline had 5,916 such decisions, 5,881 of them
#: foreign-lease (99.4 %):
#:
#: - ``foreign_lease`` — the session owns no slot and the pool's occupant is a
#:   *different* session, named by ``slot_owner_session=``. The candidate slot
#:   was leased to another session, so this is not a genuinely cold prompt.
#: - ``not_resident`` — the session owns no slot and no foreign owner is known
#:   (a fresh view with an empty/unowned pool): the refusal is a genuine
#:   measured zero of this session's reusable prefix.
#: - ``measured_zero`` — the session owns its own slot but the *measured*
#:   reusable ratio is below ``min_ratio=`` (the measured-insufficiency
#:   refusal), including a genuine measured zero.
RESIDENCY_CAUSE_FOREIGN_LEASE: str = "foreign_lease"
RESIDENCY_CAUSE_NOT_RESIDENT: str = "not_resident"
RESIDENCY_CAUSE_MEASURED_ZERO: str = "measured_zero"

#: The whole closed vocabulary: ``residency_cause=`` is exactly one of these
#: when it appears on a ``resident_prefix_insufficient`` line.
RESIDENCY_CAUSE_VOCABULARY: tuple[str, ...] = (
    RESIDENCY_CAUSE_FOREIGN_LEASE,
    RESIDENCY_CAUSE_NOT_RESIDENT,
    RESIDENCY_CAUSE_MEASURED_ZERO,
)


def residency_cause(facts, session_id: str | None = None) -> str | None:
    """The ``residency_cause=`` token that explains one residency refusal.

    The attribution is *derived from the same facts the verdict used* — never a
    re-measurement and never a routing input (behaviour-neutral: the refusal
    and the chosen provider are unchanged; only the line gains a field):

    - a session that owns its slot and still fails the gate is a **measured**
      insufficiency (``measured_zero``) — the reusable ratio is zero or below
      ``min_ratio=``;
    - a session that owns no slot is a **foreign lease** (``foreign_lease``)
      when a different session is named as the pool's occupant, and otherwise
      **genuinely non-resident** (``not_resident``).

    ``None`` (no residency facts at all) reports no cause: there is nothing to
    attribute. Never raises: a metric derivation must not become an admission
    failure mode.
    """
    if facts is None:
        return None
    try:
        if getattr(facts, "resident", False):
            return RESIDENCY_CAUSE_MEASURED_ZERO
        owner = getattr(facts, "slot_owner_session", None)
        if owner and owner != session_id:
            return RESIDENCY_CAUSE_FOREIGN_LEASE
        return RESIDENCY_CAUSE_NOT_RESIDENT
    except Exception:  # pragma: no cover - defensive
        return None


def _closed_residency_cause(cause: str | None) -> str | None:
    """Normalise *cause* into the closed vocabulary (``None`` stays ``None``).

    A future producer that sets an unrecognised value must not widen the
    vocabulary or masquerade as a documented cause: an out-of-vocabulary string
    is reported as ``not_resident`` (the refusal happened without a known
    foreign owner), never logged as free text. ``None`` (no residency facts)
    remains absent.
    """
    if cause is None:
        return None
    if isinstance(cause, str) and cause in RESIDENCY_CAUSE_VOCABULARY:
        return cause
    return RESIDENCY_CAUSE_NOT_RESIDENT


#: ``no_slot_cause=`` vocabulary (LP-0MXHNB0N2002WBOT AC2). A
#: ``measurement=unavailable:no_slot`` line carries exactly one of these,
#: derived from the admission's **acquisition outcome** — never from the
#: decision ordering, which the adjudication item LP-0MXHNBAPZ002Y9HP refuted
#: (candidate-first admission is exercised on every decision):
#:
#: - ``first_dispatch`` — the session holds no slot and the configured pool was
#:   not full: this admission's session simply had no slot yet (the first
#:   dispatch of a turn, or a deployment without slot bookkeeping);
#: - ``pool_exhausted`` — every slot of the configured pool is registered as
#:   held by another session, so the candidate acquisition could not assign
#:   one. The line also names the holders and their ages
#:   (``no_slot_holders=<session>@slot<id>:<age>s,…``), which is the
#:   starvation/leak evidence H2's reframing needs;
#: - ``reassigned_in_turn`` — a candidate was acquired before the verdict and
#:   the registry no longer held it when the residency facts were resolved
#:   (released or re-assigned within the same admission).
NO_SLOT_CAUSE_FIRST_DISPATCH: str = "first_dispatch"
NO_SLOT_CAUSE_POOL_EXHAUSTED: str = "pool_exhausted"
NO_SLOT_CAUSE_REASSIGNED_IN_TURN: str = "reassigned_in_turn"

#: The whole closed vocabulary, in report order.
NO_SLOT_CAUSE_VOCABULARY: tuple[str, ...] = (
    NO_SLOT_CAUSE_FIRST_DISPATCH,
    NO_SLOT_CAUSE_POOL_EXHAUSTED,
    NO_SLOT_CAUSE_REASSIGNED_IN_TURN,
)


def no_slot_cause(
    *,
    candidate_acquired: bool,
    pool_size: int,
    holder_count: int,
) -> str:
    """Return the ``no_slot_cause=`` token for one unmeasurable admission.

    The three causes are exactly the acquisition outcomes the admission
    already holds:

    - a candidate handed back by the acquisition is
      ``reassigned_in_turn`` — the registry lost it between acquisition and
      resolution (a release or a change of hands inside the same admission), so
      this is the re-assignment race, not a cold pool;
    - no candidate and every slot of the configured pool registered as held is
      ``pool_exhausted`` (starvation/leak — see ``no_slot_holders=``);
    - anything else — no candidate while a slot was free, or no slot
      bookkeeping at all — is ``first_dispatch``: the session simply had no
      slot at decision time.

    Never raises: a metric derivation must not become an admission failure
    mode.
    """
    try:
        if candidate_acquired:
            return NO_SLOT_CAUSE_REASSIGNED_IN_TURN
        if pool_size > 0 and holder_count >= pool_size:
            return NO_SLOT_CAUSE_POOL_EXHAUSTED
    except Exception:  # pragma: no cover - defensive
        pass
    return NO_SLOT_CAUSE_FIRST_DISPATCH


def _closed_no_slot_cause(cause: str | None) -> str | None:
    """Normalise *cause* into the closed vocabulary (``None`` stays ``None``).

    A future producer that sets an unrecognised value must not widen the
    vocabulary or masquerade as a documented cause: an out-of-vocabulary string
    is reported as ``first_dispatch`` (no slot was held, nothing named the
    cause), never logged as free text. ``None`` (no residency facts at all —
    the ladder is disabled) remains absent, so a disabled ladder logs no
    ``no_slot_cause=`` at all.
    """
    if cause is None:
        return None
    if isinstance(cause, str) and cause in NO_SLOT_CAUSE_VOCABULARY:
        return cause
    return NO_SLOT_CAUSE_FIRST_DISPATCH


def _closed_refresh_outcome(outcome: str | None) -> str:
    """Normalise *outcome* into the closed ``residency_refresh_outcome=`` set.

    The published field is always exactly one value from
    :data:`RESIDENCY_REFRESH_OUTCOME_VOCABULARY` (imported from
    ``proxy.observability``, the record's owner). A future producer's
    unrecognised or missing value reports ``absent`` — no refresh evidence —
    so the vocabulary cannot widen silently.
    """
    if isinstance(outcome, str) and outcome in RESIDENCY_REFRESH_OUTCOME_VOCABULARY:
        return outcome
    return RESIDENCY_REFRESH_OUTCOME_ABSENT


def _closed_residency_snapshot_age(age) -> str:
    """Render the decision-time snapshot age as ``<seconds 3dp>`` or ``none``.

    Derived from the same :attr:`proxy.residency.ResidencyView.snapshot_age`
    the ladder read (carried on ``ResidentPrefixFacts.snapshot_age``). A
    missing/None age — no snapshot exists, or the residency gate is disabled —
    reports ``none`` and never ``0.000``, which would read as a snapshot taken
    at decision time (the opposite of "never sampled").
    """
    if isinstance(age, bool) or not isinstance(age, (int, float)):
        return "none"
    value = float(age)
    if not math.isfinite(value) or value < 0.0:
        return "none"
    return f"{value:.3f}"


def _no_slot_attribution(
    candidate_slot,
    *,
    endpoint: str | None = None,
    server_config: dict | None = None,
) -> tuple[str, str]:
    """Return ``(cause, holders)`` for a ``measurement=unavailable:no_slot`` line.

    Derived only from state the admission already holds — the candidate
    acquisition outcome (``candidate_slot`` is ``None`` when none was
    assigned), the configured pool size and the live ownership registry — so
    the attribution is a pure reading of the same evidence the verdict used,
    never a re-measurement and never a routing input. ``holders`` is the
    ``<session>@slot<id>:<age>s,…`` list (or ``none``) named on a
    ``pool_exhausted`` line only.

    Never raises and never refuses local work: any failure reads as
    ``first_dispatch`` with no holders, the least-specific honest explanation.
    """
    try:
        candidate_acquired = candidate_slot is not None
        pool_size = 0
        holders: tuple[tuple[int, str, float], ...] = ()
        if not candidate_acquired:
            from proxy.session import candidate_pool_size, slot_pool_holders

            pool_size = candidate_pool_size(server_config)
            holders = slot_pool_holders(endpoint)
        in_pool = [
            (slot_id, owner, age)
            for slot_id, owner, age in holders
            if pool_size > 0 and 0 <= slot_id < pool_size
        ]
        cause = no_slot_cause(
            candidate_acquired=candidate_acquired,
            pool_size=pool_size,
            holder_count=len({slot_id for slot_id, _owner, _age in in_pool}),
        )
        holders_text = (
            ",".join(
                f"{owner}@slot{slot_id}:{age:.1f}s"
                for slot_id, owner, age in in_pool
            )
            if cause == NO_SLOT_CAUSE_POOL_EXHAUSTED
            else "none"
        )
        return cause, holders_text or "none"
    except Exception:  # pragma: no cover - defensive
        return NO_SLOT_CAUSE_FIRST_DISPATCH, "none"


def _server_section(config: dict | None) -> dict | None:
    """Return the ``server:`` mapping of *config* (flat configs pass through).

    The pricing helpers (:func:`expected_cached_ratio`,
    :func:`large_append_bytes_threshold`) read the ``server`` keys, so the
    routing pipeline threads this mapping down to them (LP-0MW81DLWY003XOZ2).
    """
    if not isinstance(config, dict):
        return None
    section = config.get("server", config)
    return section if isinstance(section, dict) else None


def _effective_resident_prefix_min_ratio(config: dict | None) -> float:
    """Resolve `server.local_resident_prefix_min_ratio` (default 0.5).

    ``0`` (or a non-positive / malformed value) disables the residency gate,
    restoring the predicted-ratio decision this change replaces.
    """
    raw = None
    if isinstance(config, dict):
        raw = (config.get("server") or {}).get("local_resident_prefix_min_ratio")
    if raw is None:
        return RESIDENT_PREFIX_MIN_RATIO_DEFAULT
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return RESIDENT_PREFIX_MIN_RATIO_DEFAULT
    if value <= 0.0:
        return 0.0
    return min(1.0, value)


def _unmeasured_residency_cold_enabled(config: dict | None) -> bool:
    """Resolve ``local_unmeasured_residency_cold_enabled`` (default ``True``).

    The single rollback for the *unmeasured is cold* enforcement
    (LP-0MW81DFML006O5KL, rollback LP-0MW81DJZ60049X5W). ``True`` (the shipped
    default, i.e. the intended post-rollout behaviour) denies local admission
    to a prompt above the cold threshold whose prefix residency could not be
    measured; ``False`` restores the pre-change behaviour byte-for-byte — the
    predicted sidecar ratio decides, and the decision logs
    ``admit_predicted`` / ``skip_predicted`` again.

    Accepts both the nested (``server:``) and flat forms, like the other
    routing readers, and shares the enable-switch vocabulary with the other
    operator rollbacks (``_coerce_enabled``). A missing value keeps the
    default; an unusable (malformed) value also keeps the default — the
    enforcement is the intended behaviour, so a typo must not silently
    disable it.
    """
    candidates: list[Any] = []
    if isinstance(config, dict):
        server_cfg = config.get("server", config)
        if isinstance(server_cfg, dict):
            candidates.append(server_cfg.get(UNMEASURED_RESIDENCY_COLD_ENABLED_KEY))
        candidates.append(config.get(UNMEASURED_RESIDENCY_COLD_ENABLED_KEY))
    for value in candidates:
        if value is None:
            continue
        coerced = _coerce_enabled(value)
        if coerced is not None:
            return coerced
    return UNMEASURED_RESIDENCY_COLD_ENABLED_DEFAULT


def _session_owns_slot(session_id: str | None, endpoint: str | None = None) -> int | None:
    """Return the slot id *session_id* currently owns, if any.

    Reads the in-process ownership registry (``session._slot_owners``), which
    is authoritative even when the `/slots` snapshot is stale or missing — the
    restore path of the AC1 fallback ladder. Fail-open: any error reads as "no
    ownership".
    """
    if not session_id:
        return None
    try:
        from proxy.session import _assigned_slot_for_session
    except Exception:
        return None
    # Prefer the request's endpoint scope, then fall back to any endpoint: the
    # registry may key ownership with the empty endpoint (legacy single-server
    # mode) while the router resolves a concrete URL, and vice versa.
    for scope in ((endpoint,) if endpoint else ()) + (None,):
        try:
            slot_id = _assigned_slot_for_session(session_id, endpoint=scope)
        except Exception:
            slot_id = None
        if slot_id is not None:
            return slot_id
    return None


def _acquire_admission_candidate(
    session_id: str | None,
    *,
    endpoint: str | None = None,
    server_config: dict | None = None,
):
    """Assign this admission's slot candidate, or ``None`` (fail-open).

    Thin, never-raising wrapper around :func:`proxy.session.acquire_slot_candidate`
    (LP-0MW959P9S005DJY7 AC1a). The pool size comes from
    :func:`proxy.session.candidate_pool_size`, the same config gate
    ``_build_slot_context`` uses, so a deployment with slot bookkeeping off
    keeps the pre-change residency behaviour instead of registering ownership
    nobody will ever use.

    A missing/unreadable session module, an empty session id, a disabled pool
    or any unexpected error reads as *no candidate*: the ladder then degrades
    one rung (``unavailable:no_slot`` / ``unavailable:stale_view``), which is
    exactly the pre-change behaviour. It never refuses local on absent data.
    """
    if not session_id:
        return None
    try:
        from proxy.session import (
            acquire_slot_candidate,
            candidate_pool_size,
            reap_idle_slot_owners,
        )

        pool_size = candidate_pool_size(server_config)
        if pool_size <= 0:
            return None
        # Liveness before admission (LP-0MXHNBSR0001E88G AC3/AC5): a binding
        # whose holder is no longer live and whose age exceeds
        # ``server.slot_owner_ttl_s`` is a stale registry entry, not a lease.
        # Reaping here — never raising, and never before the TTL — is what lets
        # a starved pool recover on its own instead of waiting for a restart.
        reap_idle_slot_owners(server_config)
        return acquire_slot_candidate(
            session_id, endpoint=endpoint, pool_size=pool_size
        )
    except Exception:
        return None


def _release_admission_candidate(candidate, *, reason: str | None = None) -> bool:
    """Release a **refused** admission's slot candidate (never raises).

    Thin wrapper around :func:`proxy.session.release_slot_candidate`, the single
    release seam (LP-0MW959PWL001WYSM AC2a): every refusal path returns its
    candidate through it instead of inventing its own release. Idempotent — a
    second release of the same candidate is a no-op, never a double-free
    (AC2e). Fail-open: bookkeeping never changes a routing decision.
    """
    if candidate is None:
        return False
    try:
        from proxy.session import release_slot_candidate

        return bool(release_slot_candidate(candidate, reason=reason))
    except Exception:
        return False


def _release_session_admission_candidate(
    session_id: str | None,
    *,
    endpoint: str | None = None,
    reason: str | None = None,
) -> bool:
    """Release a candidate held by *session_id* on *endpoint* (never raises).

    Session-scoped form of :func:`_release_admission_candidate` for a refusal
    whose candidate was acquired deeper than the caller's own variable — the
    contention-queue refusal, where the ladder ran inside the queue's bypass
    mirror (LP-0MW959PWL001WYSM AC2c). Idempotent and fail-open.
    """
    if not session_id:
        return False
    try:
        from proxy.session import release_session_candidate

        return bool(
            release_session_candidate(session_id, endpoint=endpoint, reason=reason)
        )
    except Exception:
        return False


class _AdmissionCandidateLease:
    """Owns one local admission's slot candidate until it is kept or released.

    Candidate-first admission acquires a slot **before** the residency verdict
    (LP-0MW959P9S005DJY7), which makes an acquired-but-refused candidate a
    fabricated occupancy that would deny the pool to real work. This lease is
    the single owner of that lifecycle (LP-0MW959PWL001WYSM AC2d):

    - a refusal records its reason (:meth:`note_refusal`) and the release
      happens once, on the way out, naming that reason on the
      ``candidate_released reason=<skip_reason>`` line (AC2b);
    - an admission calls :meth:`keep`, after which :meth:`release` is a no-op —
      ownership passes to the existing slot bookkeeping unchanged, with no
      second assignment and no release at admission time (AC2d);
    - :meth:`release` is idempotent, so the end-of-attempt safety release and
      an explicit refusal release can never double-free (AC2e).

    A lease with no candidate (no pool configured, no session, or a full pool)
    is an inert no-op: nothing was acquired, so nothing can leak.
    """

    __slots__ = ("candidate", "reason", "_kept", "_released")

    def __init__(self, candidate=None) -> None:
        self.candidate = candidate
        self.reason: str | None = None
        self._kept = False
        self._released = False

    def note_refusal(self, reason: str | None) -> None:
        """Record the refusing reason a pending release must name."""
        if reason:
            self.reason = reason

    def keep(self) -> None:
        """Hand the candidate to the dispatch bookkeeping (never released)."""
        self._kept = True

    def release(self) -> bool:
        """Release unless the admission was kept; idempotent, never raises."""
        if self._kept or self._released:
            return False
        self._released = True
        return _release_admission_candidate(self.candidate, reason=self.reason)


def _measured_capture_enabled(server_config=None) -> bool:
    """Whether measured-prefill capture is enabled (fail-open to today's rung).

    Reads the ``local_measured_cache_abort_enabled`` rollback switch through
    :func:`proxy.measured_prefill.capture_enabled`, lazily and fail-open: an
    unreadable config, an unreadable server module or any other error treats
    the measurement as unavailable (pre-change behaviour) rather than
    fabricating one. The config is read per call (never cached) so a
    ``/config/reload`` takes effect immediately.
    """
    try:
        from proxy.measured_prefill import capture_enabled

        if server_config is None:
            from proxy.server import config as proxy_config

            server_config = proxy_config if isinstance(proxy_config, dict) else None
        return bool(capture_enabled(server_config))
    except Exception:
        return False


def _recorded_prompt_prefix_facts(
    model_name: str | None,
    session_id: str | None,
    messages: Sequence | None,
    estimated_tokens: int,
    *,
    server_config: dict | None = None,
    endpoint: str | None = None,
) -> int | None:
    """The recorded prefix token count, only when it can still be delivered.

    LP-0MXI6I52V0027124, bounded by LP-0MXNCZJF3004O8VE. The recorded prefix is
    what the slot snapshot holds for this session; it can price a restored
    dispatch only while its message fingerprints still prefix-match the incoming
    conversation. Any mismatch, a missing record, or any exception reads as *no
    measurement* — never as a fabricated prefix.

    Two further bounds make the credit evidence about the **present** rather than
    the past, because a record alone proved insufficient: measured 2026-12-14,
    6 of 18 `measured_cache_abort` events followed a `recorded_prefix` credit,
    with deficits 0.40–0.86 — the engine reused far less than the record
    promised.

    1. **Message coverage.** The record describes ``len(fingerprints)`` messages;
       a snapshot holding 9 of 66 can serve at most 9/66 of the prompt, so the
       credit is capped at ``coverage × estimated_tokens``. This is the same
       bound the sidecar credit uses (LP-0MXN6C33G006WO59).
    2. **Restorability.** When the slot path is configured, a record whose
       snapshot file is absent earns nothing (the dispatcher would restore
       nothing), and one older than ``session_slot_ratio_ttl_seconds`` earns
       nothing. When the path is *not* configured the check is skipped (fail
       open) — the bound is never invented from absent data.
    """
    if not model_name or not session_id or not messages:
        return None
    try:
        from proxy.slot_cache_ratio import (
            message_fingerprints,
            prefix_matches,
            ttl_seconds,
        )

        recorded = get_recorded_prompt_prefix(model_name, session_id)
        if not recorded:
            return None
        tokens, fingerprints = recorded
        if int(tokens) <= 0:
            return None
        incoming = list(messages)
        if not prefix_matches(fingerprints, message_fingerprints(incoming)):
            return None

        # (1) Message coverage — the record's promise cannot exceed its reach.
        stored_messages = len(fingerprints) if isinstance(fingerprints, (list, tuple)) else 0
        credit = int(tokens)
        coverage = None
        if stored_messages > 0 and incoming:
            coverage = min(1.0, stored_messages / float(len(incoming)))
            bounded = int(min(credit, round(coverage * float(estimated_tokens))))
            if bounded != credit:
                # The applied coverage bound is logged on the rung itself
                # (LP-0MXNCZJF3004O8VE AC2) so an over-credit is provable.
                try:
                    logger.info(
                        "recorded_prefix_coverage_bound session=%s stored_messages=%d "
                        "incoming_messages=%d coverage=%.4f uncapped_tokens=%d "
                        "bounded_tokens=%d",
                        session_id or "unknown",
                        stored_messages,
                        len(incoming),
                        coverage,
                        credit,
                        bounded,
                    )
                except Exception:
                    pass
            credit = bounded
        if credit <= 0:
            return None

        # (2) Restorability — a record with no snapshot restores nothing.
        if not _recorded_snapshot_is_restorable(
            session_id, server_config=server_config, endpoint=endpoint, ttl=ttl_seconds
        ):
            return None
        return credit
    except Exception:
        return None


def _recorded_snapshot_is_restorable(
    session_id: str | None,
    *,
    server_config: dict | None = None,
    endpoint: str | None = None,
    ttl=None,
) -> bool:
    """Whether the session's snapshot still exists and is not past its TTL.

    Fail **open** when the slot path is unconfigured or the check errors: this is
    a bound on an existing credit, not a new gate, so an environment without
    persistence keeps today's behaviour (the record is then the only evidence
    available). Fail **closed** only on a determined absence — a snapshot that is
    not there cannot be restored.
    """
    try:
        if not isinstance(server_config, dict):
            return True
        slot_path = server_config.get("session_slot_save_path")
        if not slot_path or not session_id:
            return True
        import time as _time
        from pathlib import Path as _Path

        from proxy.session import _slot_filename_for_session
        from proxy.slot_cache_ratio import ttl_seconds as _ttl_seconds

        path = _Path(_slot_filename_for_session(session_id, _Path(str(slot_path))))
        if not path.exists():
            return False
        resolved_ttl = (
            ttl(server_config) if ttl is not None else _ttl_seconds(server_config)
        )
        if resolved_ttl and resolved_ttl > 0:
            age = _time.time() - path.stat().st_mtime
            if age > float(resolved_ttl):
                return False
        return True
    except Exception:
        return True


def _measured_last_dispatch_total(
    model_name: str | None, session_id: str | None
) -> int | None:
    """The last local dispatch's measured ``total`` for ``(model, session)``.

    llama-server's own ``prompt_progress`` ``total`` is the only measurement of
    the session's prefix available on a build that reports no per-slot
    cached-prefix field. Purely in-process (no ``/slots`` query, so the >15 s
    ``/slots`` hold cannot stall admission — ``LP-0MUXTW4MD003TVIC``).

    Fail-open by contract: a missing model/session, a missing store entry, a
    ``None``/``0``/negative/non-finite ``total``, or any exception reads as
    *no measurement* (``None``) — never as a zero-size or fabricated prefix.
    """
    if not model_name or not session_id:
        return None
    try:
        from proxy.measured_prefill import get_measured_prefill

        measured = get_measured_prefill(model_name, session_id)
    except Exception:
        return None
    total = getattr(measured, "total", None)
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        return None
    if not math.isfinite(float(total)) or total <= 0:
        return None
    return int(total)


def resolve_resident_prefix(
    session_id: str | None,
    estimated_tokens: int,
    *,
    view=None,
    endpoint: str | None = None,
    model_name: str | None = None,
    server_config: dict | None = None,
    messages: Sequence | None = None,
    routing_cached_ratio: float | None = None,
    cross_session_ratio: float | None = None,
    warmth_trigger_min_ratio: float = 0.5,
) -> ResidentPrefixFacts:
    """Measure the session's reusable prefix and classify its residency.

    The fallback ladder (never a hard local outage):

    1. the slot's **cached prefix** (``cached_prefix_tokens`` —
       ``n_prompt_tokens_cache``, else ``n_past``; never
       ``n_prompt_tokens_processed``, LP-0MXUAJQS60060IO4) known ⇒ measured
       ratio ``min(cached_prefix, estimated_tokens) / estimated_tokens``;
    2. cached prefix unknown but the session owns a live slot *and* a
       prior local dispatch was measured ⇒ measured ratio from that dispatch's
       ``total`` (``measured_last_dispatch``: the deployed llama.cpp b8782
       build reports no per-slot cached-prefix field, so rung 1 is unreachable
       there — LP-0MVT2PY3J00077W6);
    3. cached prefix and the store unknown but the session owns the slot ⇒
       treat as resident (the restore path: the slot holds this session's
       prefix but nothing measures its size);
    4. neither ⇒ non-resident (the caller then falls back to today's
       predicted-ratio decision).

    Only already-captured sources are consulted — the cached `/slots`
    snapshot, the in-process ``proxy.measured_prefill`` store and the
    ownership registry. There is deliberately no synchronous `/slots` call
    here: llama-server holds `/slots` for >15 s while processing a prompt
    batch (LP-0MUXTW4MD003TVIC).

    A stored measurement is only valid while its session still owns the slot
    it was captured against: rung 2 is gated on live ownership, and the
    invalidation paths clear the entry when that ownership ends — eviction
    (``router_helpers._record_local_eviction``), a different session taking the
    slot (``session._slot_id_for_session``), an invalidation
    (``session._invalidate_session_and_slot``) and a model switch
    (``lifecycle.ensure_model_loaded``, LP-0MVT2QFAP0082BKR). A same-session
    release keeps the measurement, so a returning session is priced from its
    last measured dispatch instead of ``unavailable:no_slot``
    (LP-0MW959P9S005DJY7 AC1d); the ownership gate is the backstop for any
    clear that was missed.

    When the supplied (or first-read) residency view is not fresh, the view is
    re-read **once** before the ladder gives up on it, so a just-missed ~1 s
    snapshot refresh is not reported as an unmeasurable pool
    (LP-0MW959P9S005DJY7, F1 scenario 5). The re-read is bounded: never more
    than one extra read, and still never an upstream ``/slots`` query.

    Each rung also sets exactly one ``measurement=`` reason via
    :func:`measurement_reason`: ``measured`` for rungs 1–2,
    ``unavailable:capture_disabled`` / ``unavailable:no_prior_measurement`` for
    rung 3, and ``unavailable:no_slot`` / ``unavailable:stale_view`` for rung 4
    (LP-0MVT2Q1SD009JLKD).

    Args:
        session_id: Session whose prefix is being priced.
        estimated_tokens: The request's estimated prompt size (tokens).
        view: Pre-built :class:`proxy.residency.ResidencyView`; built on demand
            when omitted (fail-open: an unknown view is not an error).
        endpoint: Local llama-server endpoint scope when several are in play.
        model_name: Model the prompt is priced for; scopes the measurement
            store key (``(model, session)``). ``None`` disables rung 2, so a
            call site without a model name keeps its pre-change behaviour.
        server_config: ``server`` config used to read the capture rollback
            switch; read lazily from the running proxy when omitted.
    """
    if view is None:
        try:
            from proxy.residency import get_residency_view

            view = get_residency_view(endpoint=endpoint)
        except Exception:
            view = None
    if view is None or not bool(getattr(view, "known", False)):
        # A stale or absent view is re-read **exactly once** before the ladder
        # gives up on measuring it (LP-0MW959P9S005DJY7 / F1 scenario 5): the
        # snapshot is refreshed ~1/s by the broadcast loop, so an unknown view
        # is usually a just-missed refresh rather than a pool that cannot be
        # measured. Never more than one re-read — the hot path stays bounded
        # and `/slots` is still never queried (>15 s holds,
        # LP-0MUXTW4MD003TVIC). A refresh that is itself unknown leaves the
        # honest ``unavailable:stale_view`` basis in place.
        try:
            from proxy.residency import get_residency_view

            refreshed = get_residency_view(endpoint=endpoint)
        except Exception:
            refreshed = None
        if refreshed is not None:
            view = refreshed

    # LP-0MXBECMTA006JU7R: the snapshot age the decision actually used —
    # derived from the same ``ResidencyView.snapshot_age`` the ladder read
    # (after at most one re-read). ``None`` when no snapshot exists; never a
    # fabricated ``0.0``.
    snapshot_age: float | None = None
    try:
        raw_snapshot_age = getattr(view, "snapshot_age", None)
        if (
            not isinstance(raw_snapshot_age, bool)
            and isinstance(raw_snapshot_age, (int, float))
            and math.isfinite(float(raw_snapshot_age))
            and float(raw_snapshot_age) >= 0.0
        ):
            snapshot_age = float(raw_snapshot_age)
    except Exception:
        snapshot_age = None

    known = bool(getattr(view, "known", False))
    slot = None
    if view is not None and known:
        try:
            slot = view.slot_for_session(session_id, endpoint=endpoint)
        except Exception:
            slot = None

    # LP-0MXUAJQS60060IO4: the residency measurement is the slot's **cached
    # prefix** (``n_prompt_tokens_cache``, else ``n_past``), never
    # ``n_prompt_tokens_processed`` — on the deployed build that field is the
    # count of *newly prefilled* tokens (4 on a 34 219-token prompt), which
    # priced a warm prompt as a cold stranger. Unknown stays unknown.
    cached_prefix = (
        getattr(slot, "cached_prefix_tokens", None) if slot is not None else None
    )
    owner = getattr(slot, "owner_session", None) if slot is not None else None
    if slot is not None and owner is None:
        owner = _session_owns_slot(session_id, endpoint)

    # D2 (LP-0MXI6I52V0027124): a live slot reporting exactly **0** is not
    # the end of the ladder. The snapshot path saves the session's context
    # after every served turn and restores it during dispatch, so at decision
    # time an empty slot usually means "the prefix has not been restored yet",
    # not "the session has no prefix". Returning here on 0 shadowed every
    # recorded rung — measured 2026-12-10 as ``residency_source=measured`` 607
    # against ``measured_last_dispatch`` 0 — so admission could never see a
    # restorable prefix. The zero is remembered and returned unchanged if no
    # recorded rung can answer, which keeps ``residency_cause=measured_zero``
    # honest for a genuinely cold session.
    zero_measured_context = cached_prefix is not None and int(cached_prefix) == 0

    _own_ratio_measured = None
    if cached_prefix is not None and not zero_measured_context and estimated_tokens > 0:
        reusable = min(int(cached_prefix), int(estimated_tokens))
        _own_ratio_measured = min(1.0, max(0.0, reusable / float(estimated_tokens)))
        # Rung 1 normally answers immediately. It defers only when the shared
        # prompt cache is measurably BETTER for this prompt than the session's own
        # slot and the own measurement is below the ladder's threshold — the case
        # rung 2d exists for (LP-0MXM1R2C70041LXK). Without this deferral rung 2d
        # could never see an "insufficient" measurement, which is the volume.
        _warm_better = False
        try:
            _warm_better = bool(
                cross_session_ratio
                and float(cross_session_ratio) > _own_ratio_measured
                and _own_ratio_measured < float(warmth_trigger_min_ratio or 0.0)
            )
        except (TypeError, ValueError):
            _warm_better = False
        if not _warm_better:
            return ResidentPrefixFacts(
                n_past_actual=int(cached_prefix),
                reuse_ratio=min(1.0, max(0.0, reusable / float(estimated_tokens))),
                slot_owner_session=owner or session_id,
                source=RESIDENCY_SOURCE_MEASURED,
                view_known=known,
                snapshot_age=snapshot_age,
                measurement=MEASUREMENT_MEASURED,
            )

    owned_slot = _session_owns_slot(session_id, endpoint)
    # Read the capture rollback switch once, and only when a measurement could
    # possibly be used: it decides both whether rung 2 fires and which
    # unmeasured reason a slot-owning session reports
    # (``capture_disabled`` vs ``no_prior_measurement``).
    capture_enabled = (
        _measured_capture_enabled(server_config) if owned_slot is not None else True
    )

    # Rung 2 — the last measured dispatch for this (model, session). Consulted
    # only while the session still owns a live slot (a measurement whose slot
    # has been reclaimed is exactly the stale ratio this ladder must not
    # fabricate) and only while capture is enabled, so the feature rollback
    # restores the pre-change ``session_slot`` behaviour end to end. Every
    # failure mode degrades to rung 3 (ownership-only), never to an error.
    if (
        owned_slot is not None
        and estimated_tokens > 0
        and capture_enabled
    ):
        measured_total = _measured_last_dispatch_total(model_name, session_id)
        if measured_total is not None:
            reusable = min(measured_total, int(estimated_tokens))
            return ResidentPrefixFacts(
                n_past_actual=measured_total,
                reuse_ratio=min(1.0, max(0.0, reusable / float(estimated_tokens))),
                slot_owner_session=owner or session_id,
                source=RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH,
                view_known=known,
                snapshot_age=snapshot_age,
                measurement=MEASUREMENT_MEASURED,
            )

    # Rung 2b — the **recorded prefix** (LP-0MXI6I52V0027124 D2). The
    # dispatcher is about to restore the session's snapshot; the recorded
    # prompt prefix describes exactly what that snapshot will contain, and the
    # fingerprint check proves it still covers the incoming conversation's
    # head (a changed system prompt or a truncated history earns nothing).
    # Only consulted for a live *zero*, so the pre-change behaviour of every
    # other rung is untouched.
    if (
        zero_measured_context
        # Ownership evidence comes from either source: the registry binding
        # (``owned_slot``) or the snapshot's own ``owner_session`` — both are
        # the same registry joined differently, and the record is only trusted
        # while the session still owns a slot.
        and (owned_slot is not None or owner is not None)
        and estimated_tokens > 0
        and capture_enabled
        and isinstance(messages, (list, tuple))
    ):
        recorded = _recorded_prompt_prefix_facts(
            model_name,
            session_id,
            messages,
            estimated_tokens,
            server_config=server_config,
            endpoint=endpoint,
        )
        if recorded is not None:
            recorded_tokens = recorded
            reusable = min(recorded_tokens, int(estimated_tokens))
            return ResidentPrefixFacts(
                n_past_actual=recorded_tokens,
                reuse_ratio=min(1.0, max(0.0, reusable / float(estimated_tokens))),
                slot_owner_session=owner or session_id,
                source=RESIDENCY_SOURCE_RECORDED_PREFIX,
                view_known=known,
                snapshot_age=snapshot_age,
                measurement=MEASUREMENT_MEASURED,
            )

    # Rung 2d — cross-session warmth (LP-0MXLSILDX006NBWU). llama-server's prompt
    # cache is global: a prefix another session measured is still warm for this
    # one, even when this session's own slot holds nothing. Without this rung the
    # gate answers `resident_prefix_insufficient` on `n_past_actual=0` while the
    # engine is about to reuse most of the prompt — measured 2026-12-13: 13 warmth
    # credits at 0.70-0.81 fired and not one converted into an admit.
    #
    # The credit is the *same* one the pricing path uses, so the two cannot
    # disagree; `min_ratio` is still applied below, so a weak credit still refuses.
    #
    # Widened trigger (LP-0MXM1R2C70041LXK): the rung used to require an *exactly
    # empty* slot, but the volume that needs it is the **insufficient** case — a
    # session holding some of the prompt, not none. Measured 2026-12-13 over 3.2 h:
    # 453 cross-session credits computed, only **2** decisions reached this rung,
    # while ~1,200 requests resolved remote with `resident_prefix_insufficient` as
    # the dominant refusal. A slot that is strictly *better* served by the shared
    # cache than by its own contents must be able to say so.
    #
    # The comparison below is what keeps this safe: the rung can only improve the
    # outcome. It never admits on a credit weaker than the session's own
    # measurement, and `min_ratio` is still applied by the ladder.
    # The session's own measured ratio, computed here because this function *is*
    # the ladder — there is no upstream `facts` to consult.
    _warmth_trigger_ratio = float(warmth_trigger_min_ratio or 0.0)
    _own_ratio_for_warmth = 0.0
    if cached_prefix is not None and estimated_tokens > 0:
        try:
            _own_ratio_for_warmth = min(
                1.0, max(0.0, min(int(cached_prefix), int(estimated_tokens))
                         / float(estimated_tokens))
            )
        except (TypeError, ValueError):
            _own_ratio_for_warmth = 0.0
    if (
        estimated_tokens > 0
        and cross_session_ratio
        and _own_ratio_for_warmth < _warmth_trigger_ratio
    ):
        try:
            credit = min(1.0, max(0.0, float(cross_session_ratio)))
        except (TypeError, ValueError):
            credit = 0.0
        # A credit weaker than (or equal to) the session's own measurement would
        # make the outcome worse or identical: never fire on it.
        if credit > 0.0 and credit > _own_ratio_for_warmth:
            return ResidentPrefixFacts(
                n_past_actual=int(round(credit * int(estimated_tokens))),
                reuse_ratio=credit,
                slot_owner_session=owner or session_id,
                source=RESIDENCY_SOURCE_CROSS_SESSION,
                view_known=known,
                snapshot_age=snapshot_age,
                measurement=MEASUREMENT_MEASURED,
            )

    # Rung 2c — the router's own routing credit (LP-0MXI6I52V0027124).
    # ``expected_cached_ratio`` is the ratio the routing decision already
    # trusts and logs as ``routing_check cached_ratio=``; when it is non-zero
    # the router has *already established* that this request's prefix is
    # resident — usually from a snapshot restored off the on-disk sidecar by
    # ``seed_cached_ratio``, which the in-memory record above cannot see. In
    # the 2026-12-10 window that store answered 82 % of restores at ratio
    # 0.90 while this ladder reported zero on every one of them.
    #
    # The ratio is *priced back into tokens* so the facts stay in the shape
    # every other rung returns; ``reuse_ratio`` is the credit verbatim, so the
    # gate admits exactly when the router already believed the prefix was
    # resident and never a token more.
    if (
        zero_measured_context
        and estimated_tokens > 0
        and routing_cached_ratio
        and float(routing_cached_ratio) > 0.0
    ):
        credit = min(1.0, max(0.0, float(routing_cached_ratio)))
        credited_tokens = int(round(credit * int(estimated_tokens)))
        return ResidentPrefixFacts(
            n_past_actual=credited_tokens,
            reuse_ratio=credit,
            slot_owner_session=owner or session_id,
            source=RESIDENCY_SOURCE_ROUTING_CREDIT,
            view_known=known,
            snapshot_age=snapshot_age,
            measurement=MEASUREMENT_MEASURED,
        )

    # A live zero that no recorded rung could answer stays a measured zero:
    # the slot is genuinely empty and the session has no usable record, which
    # is the honest refusal (``residency_cause=measured_zero``). Returning it
    # here — before the ownership-only rung — keeps the verbatim zero the
    # ladder has always reported.
    if zero_measured_context:
        return ResidentPrefixFacts(
            n_past_actual=0,
            reuse_ratio=0.0,
            slot_owner_session=owner or session_id,
            source=RESIDENCY_SOURCE_MEASURED,
            view_known=known,
            snapshot_age=snapshot_age,
            measurement=MEASUREMENT_MEASURED,
        )

    # Unknown size: ownership is the authoritative signal (restore path).
    if owned_slot is not None:
        return ResidentPrefixFacts(
            n_past_actual=None,
            reuse_ratio=1.0,
            slot_owner_session=owner or session_id,
            source=RESIDENCY_SOURCE_SESSION_SLOT,
            view_known=known,
            snapshot_age=snapshot_age,
            measurement=measurement_reason(
                RESIDENCY_SOURCE_SESSION_SLOT,
                view_known=known,
                capture_enabled=capture_enabled,
            ),
        )

    # No ownership. With a *fresh* view that is a measured fact (the pool holds
    # another session's prefix, so this session's reusable prefix is zero);
    # with no fresh view the state is genuinely unknown and admission must
    # fail open to the predicted-ratio decision rather than denying local on
    # absent data.
    if owner is None and view is not None and known:
        # Name the session whose prefix is occupying the pool, so the denial is
        # attributable in the admission log (AC5 ``slot_owner_session``).
        try:
            occupants = view.processing_sessions(endpoint=endpoint) or (
                view.occupied_sessions(endpoint=endpoint)
            )
        except Exception:
            occupants = ()
        owner = occupants[0] if occupants else None
    source = (
        RESIDENCY_SOURCE_NON_RESIDENT if known else RESIDENCY_SOURCE_UNKNOWN
    )
    return ResidentPrefixFacts(
        n_past_actual=None,
        reuse_ratio=0.0,
        slot_owner_session=owner,
        source=source,
        view_known=known,
        snapshot_age=snapshot_age,
        # A fresh view with no slot of this session's is a *measured* zero
        # (``no_slot``); an absent/stale view is genuinely unknown
        # (``stale_view``).
        measurement=measurement_reason(source, view_known=known),
    )


#: Residency sources whose ``n_past_actual`` the ETA may price from
#: (LP-0MWRQ6LSV009DVP4 AC1, widened by LP-0MXHMXRI0009E2QK).
#:
#: ``measured`` is a live cached-prefix reading; ``measured_last_dispatch``
#: is the ``(model, session)`` store. Both observe what is resident.
#:
#: ``routing_credit`` is included because it is the ratio the routing decision
#: already trusts — and, since LP-0MXN6C33G006WO59, one that can never exceed
#: the snapshot's message coverage.
#:
#: ``recorded_prefix`` is **excluded** (LP-0MXNT9QQE009RLFE, reverting the
#: widening in LP-0MXHMXRI0009E2QK): it proves the session *recorded* a prefix,
#: not that the snapshot is restorable now. Bounding it by coverage and
#: restorability (LP-0MXNCZJF3004O8VE) did not fix it — `scripts/validate_residency_chain.py`
#: found **13 of 44** `measured_cache_abort` events still following a
#: `recorded_prefix` credit. A rung that needs repeated tightening is not
#: evidence, so it is removed rather than tightened again; the routing ladder
#: keeps the rung, only the guard stops pricing from it.
#:
#: Why the widening happened at all: measured 2026-12-14, **215 of 240** guard
#: size-rejections (90 %) charged *zero* residency credit, and **58 of 58**
#: rejections of prompts ≥ 128k did — so the guard priced a whole prompt cold
#: while the ladder had already proven a prefix resident. `measured` and
#: `routing_credit` remain to close that gap.
#:
#: ``session_slot`` stays excluded — the slot is owned but its size is unknown
#: (``n_past_actual is None``), so there is nothing to price from.
_ETA_MEASURED_SOURCES = (
    RESIDENCY_SOURCE_MEASURED,
    RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH,
    RESIDENCY_SOURCE_ROUTING_CREDIT,
)


def _eta_measured_n_past(facts) -> int | None:
    """The measured ``n_past_actual`` the ETA may price from, or ``None``.

    Parent AC1 (LP-0MWRQ6LSV009DVP4): when a resident prefix the ladder has
    already proven exists — ``source`` in :data:`_ETA_MEASURED_SOURCES` — the
    ETA is priced from ``min(n_past_actual, estimated_tokens)``. Every other
    source (``session_slot`` with ``n_past_actual is None``, ``non_resident``,
    ``unknown``, a stale view) returns ``None`` so the guard keeps the predicted
    ratio: no measurement is inferred from absent data.

    ``routing_credit`` joined that set in LP-0MXHMXRI0009E2QK: it carries a
    token count derived from coverage-bounded evidence, and it is what the
    routing gate already admitted on. ``recorded_prefix`` joined it there too and
    was **removed** again by LP-0MXNT9QQE009RLFE: the chain validation found 13 of
    44 `measured_cache_abort` events still following that rung after it was
    bounded, so the guard no longer prices from it.
    """
    if facts is None:
        return None
    if getattr(facts, "source", None) in _ETA_MEASURED_SOURCES:
        return getattr(facts, "n_past_actual", None)
    return None


def _resolve_eta_residency(
    model_name: str | None,
    session_id: str | None,
    estimated_tokens: int,
    *,
    endpoint: str | None = None,
    server_config: dict | None = None,
    view=None,
    messages=None,
    routing_cached_ratio: float | None = None,
    cross_session_ratio: float | None = None,
) -> tuple[int | None, "ResidentPrefixFacts | None"]:
    """Resolve the measured resident prefix for ETA pricing **once**.

    Returns ``(measured_n_past, facts)``. Facts are read from the
    **already-cached** residency view (:func:`resolve_resident_prefix`) — never
    a synchronous ``/slots`` query (llama-server holds ``/slots`` >15 s while
    processing a prompt batch, LP-0MUXTW4MD003TVIC). Fail-open: any error
    returns ``(None, None)``, so the guard keeps the predicted-ratio price and
    never breaks routing on an observability path (LP-0MWRQ6LSV009DVP4 AC1).

    *messages*, *routing_cached_ratio* and *cross_session_ratio* are the same
    inputs the routing gate passes (LP-0MXHMXRI0009E2QK AC-R1.1). Without them
    the ladder's ``recorded_prefix`` rung cannot run and the ``routing_credit``
    rung has no credit, so the guard fell back to pricing the whole prompt cold
    while the gate had already proven a prefix resident.
    """
    try:
        facts = resolve_resident_prefix(
            session_id,
            estimated_tokens,
            view=view,
            endpoint=endpoint,
            model_name=model_name,
            server_config=server_config,
            # The same evidence the routing gate resolves from
            # (LP-0MXHMXRI0009E2QK AC-R1.1). Passing it here is what lets the
            # guard price a fingerprint-proven recorded prefix or a
            # coverage-bounded restored credit instead of the whole prompt.
            messages=messages,
            routing_cached_ratio=routing_cached_ratio,
            cross_session_ratio=cross_session_ratio,
        )
    except Exception:  # pragma: no cover - defensive
        return None, None
    return _eta_measured_n_past(facts), facts


#: Skip reason emitted when the tenancy bound refuses a new session (AC2).
#: Mirrors ``proxy.router_helpers.TENANCY_SKIP_REASON``; kept local so the
#: ladder does not need a module-level import of ``router_helpers`` (which
#: imports the server lazily to avoid a cycle).
SKIP_REASON_TENANT_LIMIT: str = "tenant_limit"


def _evaluate_local_tenancy(
    session_id: str | None,
    *,
    endpoint: str | None = None,
    tenants: int,
    idle_seconds: float | None = None,
):
    """Run the AC2 tenancy rung against the live dispatch registry.

    Fail-open by construction: a session that is empty, a missing/unreadable
    registry, or any unexpected error returns ``None`` ("no verdict"), which
    the ladder reads as "tenancy permits" — the bound must never become a hard
    local outage.
    """
    if not session_id:
        return None
    try:
        from proxy import router_helpers
    except Exception:
        return None
    try:
        import proxy.server as server_module

        return router_helpers.evaluate_session_tenancy(
            server_module,
            session_id,
            endpoint=endpoint,
            tenants=tenants,
            idle_seconds=idle_seconds,
        )
    except Exception:
        return None


#: Name of the additive per-admission latency field on the decision line
#: (LP-0MW959R5S009WDM8 AC4e). One figure per local admission decision, so a
#: later regression is visible from the log without a replay.
ADMISSION_OVERHEAD_FIELD: str = "admission_overhead_ms"

#: Budget for the work candidate-first admission adds to the hot path
#: (LP-0MW959R5S009WDM8 AC4): the p95 of ``ADMISSION_OVERHEAD_FIELD`` over a
#: replay must stay at or below this, or the slice is a regression. The added
#: work is one in-process registry lookup plus the residency resolution — no
#: upstream query, no poller, no task — so 50 ms is a generous ceiling.
ADMISSION_OVERHEAD_BUDGET_MS: float = 50.0


def _admission_overhead_start(enabled: bool) -> float | None:
    """Start the admission-overhead clock, or ``None`` when unmeasured.

    Candidate-first admission adds exactly two steps to the request hot path:
    the slot-candidate acquisition and the residency resolution that prices the
    verdict against that candidate (LP-0MW959R5S009WDM8 AC4a). The clock is
    started **before** the acquisition and stopped immediately after the
    resolution, so the figure covers the added work and not the rest of the
    ladder. ``None`` (ladder disabled) means *no measurement is taken* — never a
    fabricated zero.
    """
    if not enabled:
        return None
    try:
        return time.perf_counter()
    except Exception:  # pragma: no cover - perf_counter does not raise
        return None


def _admission_overhead_ms(start: float | None) -> float | None:
    """Milliseconds elapsed since *start*; ``None`` when unstarted (never raises).

    Measurement is observability only: any failure reads as *not measured*
    rather than becoming an admission error, exactly like every other field on
    the decision line.
    """
    if start is None:
        return None
    try:
        return max(0.0, (time.perf_counter() - start) * 1000.0)
    except Exception:  # pragma: no cover - perf_counter does not raise
        return None


def _log_residency_decision(
    *,
    session_id: str | None,
    estimated_tokens: int,
    decision: str,
    model_name: str | None = None,
    facts=None,
    min_ratio: float | None = None,
    tenancy=None,
    cold_cache_threshold: int | None = None,
    warm_cache_threshold: int | None = None,
    admission_overhead_ms: float | None = None,
    slot_candidate: int | None = None,
    new_tokens: int | None = None,
    candidate_slot=None,
    endpoint: str | None = None,
    server_config: dict | None = None,
    pricing_tokens: int | None = None,
    pricing_basis: str | None = None,
    warmth_credit: float | None = None,
    warmth_own_ratio: float | None = None,
    warmth_decline: str | None = None,
) -> None:
    """Emit the residency-aware admission decision (LP-0MVN1IQTF0037WTG AC5).

    One structured ``routing_resident_prefix`` line per admission decision, at
    the same INFO level as ``routing_skip_local`` / ``routing_hop`` so the
    operator can see, per decision, the *measured* reusable prefix and which
    session owned the slot — residency regressions become visible without
    forensics. Consumed by ``proxy-usage-analysis`` (resident-vs-evicted reuse
    split and per-session slot-owner churn).

    The line records the *basis* of the decision (``residency_source`` and the
    additive ``measurement``) and, since LP-0MW81DHPH00650NY, *which threshold*
    the verdict was held to: ``threshold_applied`` (``cold`` / ``warm`` /
    ``none``) with its configured ``threshold_value``. The two threshold fields
    are appended after ``session=`` so every pre-existing key keeps its
    relative order and deployed parsers are unaffected.

    The last field, ``admission_overhead_ms=`` (LP-0MW959R5S009WDM8 AC4e), is
    the measured cost of the *added* work this admission paid for — candidate
    acquisition plus residency resolution — in milliseconds, or ``none`` when
    the residency ladder is disabled and nothing is measured. Appended after
    every pre-existing key (additive suffix) so positional consumers keep
    working, and it is the operator-visible figure a latency regression shows
    up in without a replay.

    ``slot_candidate=`` (LP-0MW959RRO008AAH9 AC10a) is the slot
    candidate-first admission assigned **before** this verdict, i.e. the slot
    the decision was measured against and the key the dispatch record and
    eviction event use to attribute the request to a llama slot/task. ``none``
    when no candidate was assigned (pool unconfigured or exhausted), never a
    fabricated slot.

    ``new_tokens=`` (LP-0MW959SE30012HJJ AC6a) is the last additive field: the
    *priced* uncached-token count this verdict was held to — the number the
    cold cap compared — so a wrong price is traceable from the line alone
    instead of across the dispatch, eviction and measurement lines. It is the
    live-prefix price on the measured rungs
    (``estimated_tokens - min(n_past_actual, estimated_tokens)``) and the
    predicted-ratio price on the rollout path; on a rung that priced nothing
    (hard cap, unmeasured-cold, tenancy) it reports ``none`` — never a
    fabricated ``0``, which the usage report would read as "nothing to
    prefill". ``none`` is also never emitted for an unpriced *admission*,
    because every admitting rung prices the prompt.

    Never raises: logging must not become an admission failure mode.

    ``residency_cause=`` (LP-0MXB3EN05005IIVL AC1) is appended **after**
    ``new_tokens=`` (the deployed tail) on a ``resident_prefix_insufficient``
    line only, so every pre-existing key keeps its relative order. It names the
    refusal cause from :data:`RESIDENCY_CAUSE_VOCABULARY` (``foreign_lease`` /
    ``not_resident`` / ``measured_zero``), making the foreign-lease share of
    this refusal class recoverable from the one line instead of a
    ``slot_owner_session``-vs-``session=`` join. Every other decision keeps its
    pre-change grammar byte-for-byte.

    ``no_slot_cause=`` (LP-0MXHNB0N2002WBOT AC2) is appended on a
    ``measurement=unavailable:no_slot`` line only — the one place an operator
    could previously only guess *why* there was no slot. It names the
    acquisition outcome from :data:`NO_SLOT_CAUSE_VOCABULARY`
    (``first_dispatch`` / ``pool_exhausted`` / ``reassigned_in_turn``), and a
    ``pool_exhausted`` line also names ``no_slot_holders=``
    (``<session>@slot<id>:<age>s,…``). The attribution is derived here from the
    same evidence the verdict used (``candidate_slot``, ``server_config`` and
    the live registry), so a line cannot be logged without a cause; a disabled
    ladder has no residency facts (``measurement=unavailable:stale_view``) and
    logs neither field. Both fields are additive suffixes after the deployed
    grammar, so positional consumers keep working.

    ``residency_snapshot_age_s=`` and ``residency_refresh_outcome=``
    (LP-0MXBECMTA006JU7R) are the final additive suffix, after every existing
    suffix key (including ``warmth_decline=``). The first reports the age of
    the residency snapshot this decision actually used, from the same
    ``ResidencyView.snapshot_age`` the ladder read: a number in seconds (three
    decimals), or ``none`` when no snapshot exists or the gate is disabled
    (never ``0.000``, which would read as a snapshot taken at decision time).
    The second reports the outcome of the most recent snapshot refresh from
    the closed vocabulary :data:`RESIDENCY_REFRESH_OUTCOME_VOCABULARY`
    (``fresh`` / ``aged`` / ``absent`` / ``poll_failed`` / ``poll_timeout`` /
    ``poll_skipped``), so a stale or absent view is attributable from the line
    alone instead of correlated with an unrelated ``status_request`` sample.
    The decided policy (LP-0MXBECO6U003HK6O, documented in
    LP-0MXBECPK70033O2U) keeps the 5 s residency ceiling strict — an aged
    snapshot still yields ``unavailable:stale_view`` and never a measured
    ratio — and hardens the refresh path instead, so a ``poll_timeout`` /
    ``poll_failed`` / ``poll_skipped`` outcome explains why the snapshot aged.
    """
    try:
        n_past = getattr(facts, "n_past_actual", None)
        reuse = getattr(facts, "reuse_ratio", None)
        owner = getattr(facts, "slot_owner_session", None)
        source = getattr(facts, "source", "none")
        measurement = _closed_measurement_value(getattr(facts, "measurement", None))
        # No-slot attribution (LP-0MXHNB0N2002WBOT AC2): every
        # ``unavailable:no_slot`` line names its acquisition outcome, derived
        # from the same evidence the verdict used. A disabled ladder has no
        # residency facts, so the measurement is ``unavailable:stale_view`` and
        # neither additive field is emitted.
        no_slot_cause_value = None
        no_slot_holders = None
        if measurement == MEASUREMENT_UNAVAILABLE_NO_SLOT:
            no_slot_cause_value, no_slot_holders = _no_slot_attribution(
                candidate_slot,
                endpoint=endpoint,
                server_config=server_config,
            )
        occupants = len(getattr(tenancy, "occupants", ()) or ())
        tenant_limit = getattr(tenancy, "tenant_limit", None)
        # ``reuse_ratio`` is a *measurement*, so it must be reported as
        # unknown when there is no measurement. ``ResidentPrefixFacts`` keeps
        # 0.0 as an internal sentinel for the gate comparison, but logging that
        # sentinel would fabricate a 0 % measurement for a session that owns no
        # slot (``n_past_actual=none``) and make ``proxy-usage-analysis`` count
        # a non-measurement in its "measured ratio" denominator and in the
        # resident/evicted ratio rows (LP-0MVNPZY22008B536). A genuine
        # measured 0 (a slot reporting ``cached_prefix_tokens=0``) still logs
        # 0.0000.
        measured_ratio = n_past is not None and isinstance(reuse, (int, float))
        # Additive provenance field, immediately after ``residency_source=``
        # (LP-0MVT2PY3J00077W6): a measured decision says so; a decision that
        # cannot be measured says *why* in the closed vocabulary
        # (LP-0MVT2Q1SD009JLKD — ``unavailable:no_slot`` /
        # ``unavailable:no_prior_measurement`` /
        # ``unavailable:stale_view`` / ``unavailable:capture_disabled``).
        # Exactly one value per line: a line logged without residency facts
        # (the gate is disabled) still reports ``unavailable:stale_view``.
        # Existing keys keep their relative order so deployed parsers are
        # unaffected; ``measurement=`` was the only in-place addition.
        # Additive suffix, after ``session=`` (LP-0MW81DHPH00650NY AC1): the
        # basis above says *whether* residency was measured, these two say
        # *which threshold* the verdict was held to, so a >38k local admission
        # (cold-priced or measured-resident/warm) is attributable from the
        # line. Appended — never interleaved — so positional consumers keep
        # working (parent AC3).
        threshold_applied, threshold_value = applied_threshold(
            facts,
            cold_cache_threshold=cold_cache_threshold,
            warm_cache_threshold=warm_cache_threshold,
        )
        # ``admission_overhead_ms=`` is a *measurement*, so an unmeasured
        # admission reports ``none`` — never 0.000, which the usage report
        # would average in as a measured latency (same discipline as
        # ``reuse_ratio`` above).
        overhead_field = (
            f"{admission_overhead_ms:.3f}"
            if isinstance(admission_overhead_ms, (int, float))
            else "none"
        )
        # Additive tail (LP-0MXB3EN05005IIVL AC1): the cause only exists on a
        # ``resident_prefix_insufficient`` refusal, so admissions and every
        # other rung keep their deployed grammar untouched. ``None`` (no
        # residency facts) adds nothing at all.
        cause = (
            _closed_residency_cause(residency_cause(facts, session_id))
            if decision == SKIP_REASON_RESIDENT_PREFIX
            else None
        )
        cause_suffix = f" residency_cause={cause}" if cause is not None else ""
        # No-slot attribution suffix (LP-0MXHNB0N2002WBOT AC2): appended after
        # the deployed tail (and after ``residency_cause=``), so the grammar
        # only grows. A closed-vocabulary value is always emitted on a no-slot
        # line; ``None`` (ladder disabled) adds nothing.
        no_slot_suffix = ""
        if measurement == MEASUREMENT_UNAVAILABLE_NO_SLOT:
            closed_no_slot_cause = _closed_no_slot_cause(no_slot_cause_value)
            # The derivation never returns ``None`` for a no-slot measurement;
            # this guard keeps the contract (exactly one vocabulary value on
            # every no-slot line) if that ever changes.
            if closed_no_slot_cause is None:
                closed_no_slot_cause = NO_SLOT_CAUSE_FIRST_DISPATCH
            no_slot_suffix = f" no_slot_cause={closed_no_slot_cause}"
            if closed_no_slot_cause == NO_SLOT_CAUSE_POOL_EXHAUSTED:
                no_slot_suffix += f" no_slot_holders={no_slot_holders or 'none'}"
        # Slot affinity (LP-0MXHNBJYD008YTRO AC4): the additive final field says
        # whether this admission's dispatch will ask llama-server to serve the
        # slot the session **owns** (``session._slot_owners``) instead of
        # letting llama.cpp pick one. It is derived from the same read-only
        # registry lookup the dispatch itself uses, so the line and the
        # upstream body agree; ``false`` means the pre-change unpinned dispatch
        # (no ownership, or the single rollback key is off). Appended after the
        # deployed tail, so every pre-existing key keeps its relative position.
        try:
            from proxy import slot_pin as _slot_pin_module

            _pinned_slot = _slot_pin_module.pinned_slot_id(
                session_id, endpoint=endpoint, server_config=server_config
            )
        except Exception:
            _pinned_slot = None
        pin_suffix = (
            " id_slot_pinned=true" if _pinned_slot is not None
            else " id_slot_pinned=false"
        )
        # Pricing basis (LP-0MXI6I6WP007C1XD AC2): the size the gate actually
        # priced, and whether that basis was the dispatched delta or the full
        # conversation — so a refusal is traceable to the basis it was decided
        # on rather than reconstructed from a second log line.
        pricing_suffix = (
            f" dispatch_estimated_tokens={int(pricing_tokens)}"
            f" pricing_basis={pricing_basis}"
            if pricing_tokens is not None and pricing_basis is not None
            else ""
        )
        # Cross-session warmth attribution (LP-0MXM4UGM6004UVXZ): what a refusal
        # CONSIDERED, so "the guard declined it" and "the ladder was never
        # consulted" stop looking identical in the log. Emitted only when a credit
        # existed AND the verdict did not use it; a credit-free line is
        # byte-identical to the deployed grammar.
        warmth_suffix = (
            f" warmth_credit={float(warmth_credit):.4f}"
            f" warmth_own_ratio="
            f"{'none' if warmth_own_ratio is None else f'{float(warmth_own_ratio):.4f}'}"
            f" warmth_decline={warmth_decline}"
            if warmth_credit is not None and warmth_decline is not None
            else ""
        )
        # Decision-time provenance (LP-0MXBECMTA006JU7R): the age of the
        # residency snapshot the decision actually used (from the same
        # ``ResidencyView.snapshot_age`` the ladder read; ``none`` when no
        # snapshot exists or the ladder is disabled — never ``0.000``) and the
        # outcome of the most recent snapshot refresh from the closed
        # vocabulary in ``proxy.observability``. Both are appended after the
        # deployed tail and after the warmth suffix, so every pre-existing key
        # keeps its relative order and positional consumers keep working.
        snapshot_age_field = _closed_residency_snapshot_age(
            getattr(facts, "snapshot_age", None)
        )
        try:
            refresh_outcome = _closed_refresh_outcome(residency_refresh_outcome())
        except Exception:
            refresh_outcome = RESIDENCY_REFRESH_OUTCOME_ABSENT
        provenance_suffix = (
            f" residency_snapshot_age_s={snapshot_age_field}"
            f" residency_refresh_outcome={refresh_outcome}"
        )
        logger.info(
            "routing_resident_prefix provider=local model=%s decision=%s "
            "n_past_actual=%s estimated_tokens=%d reuse_ratio=%s "
            "slot_owner_session=%s residency_source=%s measurement=%s min_ratio=%s "
            "tenants=%s occupants=%d session=%s "
            "threshold_applied=%s threshold_value=%s admission_overhead_ms=%s "
            "slot_candidate=%s new_tokens=%s"
            + cause_suffix + no_slot_suffix + pin_suffix + pricing_suffix
            + warmth_suffix + provenance_suffix,
            model_name or "unknown",
            decision,
            n_past if n_past is not None else "none",
            int(estimated_tokens),
            f"{reuse:.6f}" if measured_ratio else "none",
            owner or "none",
            source or "none",
            measurement,
            f"{min_ratio:.2f}" if isinstance(min_ratio, (int, float)) else "none",
            tenant_limit if tenant_limit is not None else "none",
            occupants,
            session_id or "unknown",
            threshold_applied,
            threshold_value if threshold_value is not None else "none",
            overhead_field,
            slot_candidate if slot_candidate is not None else "none",
            int(new_tokens) if isinstance(new_tokens, int) else "none",
        )
    except Exception:
        pass


def _should_skip_local(
    model_name: str,
    session_id: str | None,
    body_json: dict,
    cold_cache_threshold: int,
    estimated_tokens: int | None = None,
    warm_cache_threshold: int = 0,
    economic_bypass_serves_local: bool = False,
    resident_prefix_min_ratio: float = 0.0,
    residency_view=None,
    endpoint: str | None = None,
    session_tenants: int | None = None,
    tenancy_idle_seconds: float | None = None,
    unmeasured_cold_enabled: bool = True,
    server_config: dict | None = None,
    candidate_slot=None,
    own_candidate: bool | None = None,
    overhead_start: float | None = None,
    dispatch_estimated_tokens: int | None = None,
    routing_cached_ratio: float | None = None,
    cross_session_ratio: float | None = None,
) -> tuple[bool, str | None]:
    """The local admission ladder, owning its slot candidate's lifecycle.

    The verdict itself lives in :func:`_should_skip_local_verdict` (which
    documents every rung). This wrapper adds the **release contract** of
    candidate-first admission (LP-0MW959PWL001WYSM):

    - when the caller owns the lifecycle (*own_candidate* ``False``, or a
      *candidate_slot* supplied) nothing is released here, because only the
      caller can tell a refusal from an override that re-admits the request
      (idle / capacity / last-resort);
    - otherwise the candidate is acquired here — before the verdict, so even
      the ``context_too_large`` rung has one — and is **released on every
      refusal rung and on any exception**, through the single release seam
      (AC2a/AC2c), naming the refusing reason (AC2b). An admitted admission
      keeps it: ownership passes to the dispatch bookkeeping unchanged (AC2d).

    *own_candidate* lets a caller that already tried to acquire say so:
    ``False`` forbids a second attempt here even when the first returned
    ``None``. Without it a caller holding a *failed* acquisition could have a
    candidate acquired behind its back, which its own lease would never release
    — a leak in the exact race (pool full at the call site, a slot freed a
    moment later) this contract exists to close.

    Acquisition is gated on the ladder being engaged
    (``resident_prefix_min_ratio`` > 0), the cold threshold being enabled and
    the pool being configured, so a deployment without slot bookkeeping keeps
    its pre-change behaviour with no registry side effect.

    *overhead_start* is the admission-overhead clock (LP-0MW959R5S009WDM8). A
    caller that already acquired the candidate itself (the router's lease) times
    that acquisition in its own scope and passes the start here, so the reported
    figure covers the added work from the caller's acquisition through this
    ladder's residency resolution. When omitted the clock starts here, before
    this function's own acquisition.
    """
    if own_candidate is None:
        own_candidate = candidate_slot is None
    ladder_engaged = resident_prefix_min_ratio > 0.0 and cold_cache_threshold > 0
    if overhead_start is None:
        overhead_start = _admission_overhead_start(ladder_engaged)
    if own_candidate and ladder_engaged:
        candidate_slot = _acquire_admission_candidate(
            session_id, endpoint=endpoint, server_config=server_config
        )
    try:
        verdict = _should_skip_local_verdict(
            model_name,
            session_id,
            body_json,
            cold_cache_threshold,
            estimated_tokens=estimated_tokens,
            warm_cache_threshold=warm_cache_threshold,
            economic_bypass_serves_local=economic_bypass_serves_local,
            resident_prefix_min_ratio=resident_prefix_min_ratio,
            residency_view=residency_view,
            endpoint=endpoint,
            session_tenants=session_tenants,
            tenancy_idle_seconds=tenancy_idle_seconds,
            unmeasured_cold_enabled=unmeasured_cold_enabled,
            server_config=server_config,
            candidate_slot=candidate_slot,
            overhead_start=overhead_start,
            dispatch_estimated_tokens=dispatch_estimated_tokens,
            routing_cached_ratio=routing_cached_ratio,
            cross_session_ratio=cross_session_ratio,
        )
    except BaseException:
        # An exception inside the decision never leaves the candidate behind
        # (AC2c). The caller's own handle is released too: it cannot act on a
        # verdict that never returned, and the release is idempotent (AC2e).
        _release_admission_candidate(candidate_slot, reason="exception")
        raise
    if own_candidate and verdict[0]:
        _release_admission_candidate(candidate_slot, reason=verdict[1])
    return verdict


def warmth_decline_reason(
    decision: str,
    facts,
    cross_session_ratio: float | None,
    resident_prefix_min_ratio: float,
) -> tuple[str | None, float | None]:
    """Why the cross-session credit did not decide this verdict (or None).

    Returns ``(reason, own_ratio)``. Only reported when a credit actually
    existed, so a credit-free decision keeps the deployed grammar exactly.
    Extracted to module level (LP-0MXM4UGM6004UVXZ AC4) so tests call the real
    derivation instead of re-implementing it.
    """
    if cross_session_ratio is None:
        return None, None
    try:
        credit = float(cross_session_ratio)
    except (TypeError, ValueError):
        return None, None
    own = getattr(facts, "reuse_ratio", None)
    if getattr(facts, "source", None) == RESIDENCY_SOURCE_CROSS_SESSION:
        # The credit DID decide it — nothing declined.
        return None, own
    if decision == SKIP_REASON_RESIDENT_PREFIX and own is not None:
        try:
            own_f = float(own)
        except (TypeError, ValueError):
            return WARMTH_DECLINE_NOT_REACHED, None
        if own_f >= resident_prefix_min_ratio:
            return WARMTH_DECLINE_OWN_SUFFICIENT, own_f
        if credit <= own_f:
            return WARMTH_DECLINE_NOT_BETTER, own_f
        return WARMTH_DECLINE_BELOW_MIN, own_f
    return WARMTH_DECLINE_NOT_REACHED, own


def _should_skip_local_verdict(
    model_name: str,
    session_id: str | None,
    body_json: dict,
    cold_cache_threshold: int,
    estimated_tokens: int | None = None,
    warm_cache_threshold: int = 0,
    economic_bypass_serves_local: bool = False,
    resident_prefix_min_ratio: float = 0.0,
    residency_view=None,
    endpoint: str | None = None,
    session_tenants: int | None = None,
    tenancy_idle_seconds: float | None = None,
    unmeasured_cold_enabled: bool = True,
    server_config: dict | None = None,
    candidate_slot=None,
    overhead_start: float | None = None,
    dispatch_estimated_tokens: int | None = None,
    routing_cached_ratio: float | None = None,
    cross_session_ratio: float | None = None,
) -> tuple[bool, str | None]:
    """Determine whether a local provider should be skipped due to large context.

    Implements a two-tier check:

    1. **Context-too-large threshold (hard cap):** If ``estimated_tokens``
       exceeds ``warm_cache_threshold``, bypass local regardless of cache
       state (skip reason ``context_too_large``). This prevents routing
       excessively large total contexts to local even when the cache is
       warm.

    2. **Cold-cache new-token check:** Calculates the number of uncached
       tokens: ``new_tokens = int(estimated_tokens * (1 - cached_ratio))``.
       If ``new_tokens > cold_cache_threshold``, the prefill is too
       expensive, so bypass local.  Otherwise route local.

    Config-driven mode behaviour (LP-0MU5A4QBR003YJM0):

    - **``economic_bypass_serves_local is True``** (set by the active mode
      config — ``config-cheap.yaml``): when the *only* trigger is the
      economic cold-cache check (``large_context_bypass``), the request is
      served locally instead of being skipped.  This preserves cheap mode's
      intent to avoid paid remote calls by waiting in the contention queue
      rather than falling back.  The physical-capacity check
      (``context_too_large``) still applies in both modes.
    - **``economic_bypass_serves_local is False``** (default; fast profile):
      behaviour is unchanged — the economic check still causes a skip
      (``large_context_bypass``).

    This replaces the old binary ``ratio < 1.0`` check which was effectively
    always true (there is always new content in a conversation), causing
    every request above the threshold to bypass local even when the actual
    prefill cost was trivial.

    A ratio of 0.0 (default for unknown sessions) means conservative
    behavior: bypass if new_tokens exceed threshold.

    A ratio of 1.0 means the cache was fully warm, so new_tokens = 0 and
    local is always used (unless warm_cache_threshold blocks it).

    A threshold of 0 disables the bypass entirely.

    Residency-aware ladder (LP-0MVN1IQTF0037WTG AC1/AC3), applied when
    *resident_prefix_min_ratio* > 0 for a prompt above *cold_cache_threshold*:

    0. **candidate-first assignment** (LP-0MW959P9S005DJY7 AC1a) — a slot
       candidate is assigned *before* the probe, so the residency rungs are
       evaluated against the candidate slot rather than a not-yet-existing
       assignment. Without it the probe reported
       ``measurement=unavailable:no_slot`` on ~75 % of local admissions
       (3 363 of ~4 500) and the predicted sidecar ratio decided instead.
       ``None`` (no session, no slot bookkeeping, or the pool is full) keeps
       the pre-change behaviour and is the **only** way
       ``unavailable:no_slot`` is emitted;
    1. the hard ``context_too_large`` cap above (unchanged, still first);
    2. **unmeasured is cold** — when the probe cannot report a measured
       resident prefix at all (``residency_source=unknown``: no fresh
       snapshot and no ownership, or a probe that raised), the prediction may
       not make the prompt cheap: skip with
       :data:`SKIP_REASON_UNMEASURED_COLD` and let the remote chain serve it
       (LP-0MW81DFML006O5KL). The single rollback switch
       *unmeasured_cold_enabled* (``server
       .local_unmeasured_residency_cold_enabled``, default ``True``) restores
       the pre-change behaviour: an unmeasured basis degrades to the predicted
       sidecar ratio and logs ``admit_predicted`` / ``skip_predicted`` again
       (LP-0MW81DJZ60049X5W);
    3. **resident-prefix gate** — admit only when the session's *measured*
       reusable prefix (live `/slots` cached prefix — `n_prompt_tokens_cache`,
       else `n_past`; LP-0MXUAJQS60060IO4 — else the session's last
       measured dispatch — see `resolve_resident_prefix`) is at least
       `resident_prefix_min_ratio` of the prompt, else skip with
       `resident_prefix_insufficient`; a *measured zero* (fresh view, no slot
       of this session's) takes this same denial;
    4. **live-prefix pricing** — price `new_tokens` from that same live
       measurement (`min(n_past_actual, estimated_tokens)` reusable, never the
       predicted sidecar ratio and never the ownership rung's implicit "all
       tokens reused"), so the cold cap is evaluated against real prefill work.
       The price is taken **once**, where the measured basis is resolved, and
       logged as `new_tokens=` on the decision line — the refusal rungs it also
       informs report the same figure (LP-0MW959SE30012HJJ AC6a/AC6e);
    5. the idle-exempt override is applied by the *caller* after this
       function returns (``IDLE_OVERRIDABLE_SKIP_REASONS``), so an idle GPU
       still serves cold work. The *unmeasured-cold* denial is not
       idle-overridable (see :data:`IDLE_OVERRIDABLE_SKIP_REASONS`).

    Args:
        model_name: The llama_model name of the local provider.
        session_id: The session ID (for per-session ratio tracking).
        body_json: The parsed request body.
        cold_cache_threshold: Token threshold for bypass. 0 = disabled.
        estimated_tokens: Optional pre-computed estimate.
        warm_cache_threshold: Hard cap on total context. 0 = disabled.
        economic_bypass_serves_local: Config-driven flag (from the active
            mode profile) enabling cheap-mode economic-bypass recovery.
        resident_prefix_min_ratio: Threshold for the resident-prefix gate
            (``server.local_resident_prefix_min_ratio``). ``0`` disables the
            residency ladder and restores the predicted-ratio decision.
        residency_view: Pre-built residency view (``proxy.residency``); built
            on demand when omitted.
        endpoint: Local llama-server endpoint scope.
        unmeasured_cold_enabled: The single rollback for the *unmeasured is
            cold* enforcement (``server
            .local_unmeasured_residency_cold_enabled``, default ``True``).
            ``False`` restores the pre-change predicted-ratio decision and its
            ``admit_predicted`` / ``skip_predicted`` log lines, byte-for-byte
            (LP-0MW81DJZ60049X5W). Only consulted when
            ``resident_prefix_min_ratio`` > 0.
        server_config: The ``server:`` section of the config (flat configs
            pass through), threaded to :func:`expected_cached_ratio` so the
            predicted-ratio price honours the large-append rule
            (``local_large_append_bytes_threshold``, LP-0MW81DLWY003XOZ2) and
            the prefix-credit margin. ``None`` keeps both shipped defaults.
            It also supplies the candidate pool size
            (``session_slot_pool_size``) for the candidate-first assignment.
        candidate_slot: The candidate the verdict is measured against. The
            caller (:func:`_should_skip_local`) acquires it before the verdict
            and owns its release, so this function never acquires or releases
            one; ``None`` means no candidate could be assigned (no session, no
            slot bookkeeping, or an exhausted pool) and keeps the pre-change
            behaviour.
        overhead_start: The ``time.perf_counter()`` value the admission's added
            work started at (candidate acquisition), or ``None`` when the
            ladder is disabled. The duration between it and the end of the
            residency resolution is logged as ``admission_overhead_ms=`` on the
            decision line (LP-0MW959R5S009WDM8).

    Returns:
        A tuple ``(skip, reason)`` where:

        - ``skip`` is True if local should be skipped, False for normal
          local routing.
        - ``reason`` is the skip reason when ``skip`` is True
          (``"context_too_large"``, ``"large_context_bypass"``,
          ``"unmeasured_residency_cold"`` or
          ``"resident_prefix_insufficient"``), or None when ``skip`` is
          False.  When ``economic_bypass_serves_local`` is True and the
          economic check would normally trigger but physical capacity is
          available, ``(False, None)`` is returned so the request proceeds to
          local (with contention-queue wait if slots are busy).
    """
    if cold_cache_threshold <= 0:
        return (False, None)
    if estimated_tokens is None:
        estimated_tokens = _estimate_prompt_tokens_for_routing(body_json)

    # ── Pricing basis (LP-0MXI6I6WP007C1XD) ────────────────────────────────
    # ``estimated_tokens`` is the **client conversation**, and it stays the
    # capacity figure: it is what must fit the window (Checks 1 and 2).
    #
    # It is *not* what the residency ladder can price. A returning session
    # dispatches only its delta (``_handle_session`` → ``delta_messages``), so
    # pricing the conversation asked "is this 49 821-token prefix warm?" of a
    # 7 922-token body that will never be sent — unanswerable by construction,
    # and measured on 2026-12-10 as 672 of 674 refusals with 0 admissions while
    # the same requests were admitted locally on a restored ratio.
    #
    # ``dispatch_estimated_tokens`` is the projected size of the body the
    # dispatcher will send (``None`` when it cannot be projected, which keeps
    # the pre-change full-prompt pricing byte-for-byte). Every *cost* figure
    # below — the residency measurement, ``priced_new_tokens`` and the
    # predicted-ratio price — is computed from this basis, and the decision
    # line names which basis was used.
    pricing_tokens = (
        int(dispatch_estimated_tokens)
        if isinstance(dispatch_estimated_tokens, int)
        and 0 < int(dispatch_estimated_tokens) < int(estimated_tokens)
        else int(estimated_tokens)
    )
    pricing_basis = "delta" if pricing_tokens < int(estimated_tokens) else "full"

    # Check 1: Warm-cache threshold (hard cap on total context)
    if warm_cache_threshold > 0 and estimated_tokens > warm_cache_threshold:
        return (True, "context_too_large")

    # If estimated tokens are below cold cache threshold, always route local
    if estimated_tokens <= cold_cache_threshold:
        return (False, None)

    # Check 2: Residency-aware ladder (AC1 gate + AC2 tenancy + AC3 pricing).
    # ``facts`` is None when the residency gate is disabled (ratio 0) — the
    # tenancy rung then still applies with its own knob, since tenancy is an
    # independent bound on how many distinct sessions may hold the pool.
    facts = None
    # Set when the residency view could not measure anything (no fresh
    # snapshot and no ownership) *and* the unmeasured-cold enforcement has been
    # rolled back. The ladder then fails open to the predicted ratio, but the
    # *decision* must still be logged with an explicit ``n_past_actual=none``
    # so residency-blind admissions are visible in the usage report instead of
    # vanishing (AC5 — LP-0MVN4LANP0069QQM).
    unmeasured_facts = None

    # Measured cost of the *added* work (candidate acquisition, started by the
    # caller, plus the residency resolution below), in milliseconds. Stays
    # ``None`` while the ladder is disabled, so an unmeasured admission reports
    # ``admission_overhead_ms=none`` instead of fabricating a figure
    # (LP-0MW959R5S009WDM8 AC4e).
    overhead_ms: float | None = None

    # The *priced* uncached-token count this verdict is held to, logged as
    # ``new_tokens=`` on every decision line
    # (LP-0MW959SE30012HJJ AC6a/AC6b). Priced once, on the rung that prices
    # it — the measured live-prefix price below, or the predicted-ratio price
    # on the rollout path — so the logged figure is always the number the
    # verdict used, never a re-derivation in the logger. Stays ``None`` on the
    # rungs that refuse before pricing (hard cap, unmeasured-cold, tenancy):
    # an unpriced refusal reports ``none`` rather than a fabricated ``0``.
    priced_new_tokens: int | None = None

    # Every rung logs through the same decision line, carrying both token
    # thresholds so the *applied* one is auditable (LP-0MW81DHPH00650NY AC1):
    # a cold-priced admission, a measured-resident (warm) admission and an
    # unmeasured-cold denial are distinguishable from the line alone. One
    # helper here means a future rung cannot forget to pass them.
    def _warmth_decline(decision: str, facts) -> tuple[str | None, float | None]:
        return warmth_decline_reason(
            decision, facts, cross_session_ratio, resident_prefix_min_ratio
        )

    def _log_decision(decision: str, facts, min_ratio, tenancy=None) -> None:
        _log_residency_decision(
            session_id=session_id,
            estimated_tokens=estimated_tokens,
            decision=decision,
            model_name=model_name,
            facts=facts,
            min_ratio=min_ratio,
            tenancy=tenancy,
            cold_cache_threshold=cold_cache_threshold,
            warm_cache_threshold=warm_cache_threshold,
            admission_overhead_ms=overhead_ms,
            # LP-0MW959RRO008AAH9 AC10a: the candidate the verdict was measured
            # against, so the admission line names the slot the dispatch record
            # and the eviction event will attribute the request to.
            slot_candidate=getattr(candidate_slot, "slot_id", None),
            # LP-0MW959SE30012HJJ AC6a: the price this verdict was held to, so
            # a wrong price is traceable from the one line.
            new_tokens=priced_new_tokens,
            # LP-0MXHNB0N2002WBOT AC2: the acquisition evidence the no-slot
            # cause is derived from (the candidate handed back, the pool
            # geometry and the endpoint whose registry is read).
            candidate_slot=candidate_slot,
            endpoint=endpoint,
            server_config=server_config,
            # LP-0MXI6I6WP007C1XD AC2: the priced size and its basis travel
            # with the decision, so the line names what the gate actually
            # priced instead of leaving it to be reconstructed.
            pricing_tokens=pricing_tokens,
            pricing_basis=pricing_basis,
            warmth_credit=cross_session_ratio,
            warmth_own_ratio=_warmth_decline(decision, facts)[1],
            warmth_decline=_warmth_decline(decision, facts)[0],
        )

    if resident_prefix_min_ratio > 0.0:
        # Candidate-first admission (LP-0MW959P9S005DJY7 AC1a): the candidate is
        # assigned **before** the residency verdict, so the probe measures the
        # candidate slot instead of predicting from a not-yet-existing
        # assignment. Acquisition registers ownership in ``session._slot_owners``
        # — the registry every residency rung already reads — so the resolution
        # needs no extra input and the measurement is of the candidate. The
        # caller (:func:`_should_skip_local`) acquired it and owns its release
        # (LP-0MW959PWL001WYSM AC2d): a caller that already holds the handle
        # passes it in via *candidate_slot*, and an override that re-admits the
        # request must find it still owned. Fail-open: an unavailable candidate
        # degrades one rung, never refuses local.
        candidate = candidate_slot
        if candidate is not None:
            # Trace-level only: the decision line (AC6, LP-0MW959SE30012HJJ)
            # is the single INFO seam for the verdict; this one says which
            # slot the verdict was measured against when a decision is
            # reconstructed from logs.
            logger.debug(
                "admission_candidate session=%s slot=%s endpoint=%s",
                session_id or "unknown",
                getattr(candidate, "slot_id", None),
                getattr(candidate, "endpoint", "") or "",
            )
        facts = resolve_resident_prefix(
            session_id,
            pricing_tokens,
            view=residency_view,
            endpoint=endpoint,
            model_name=model_name,
            # The router's routing credit, when the caller already computed it
            # (LP-0MXI6I52V0027124 rung 2c): a zero measurement is then priced
            # from the ratio the routing decision already trusts.
            routing_cached_ratio=routing_cached_ratio,
            cross_session_ratio=cross_session_ratio,
            warmth_trigger_min_ratio=resident_prefix_min_ratio,
            # LP-0MXI6I52V0027124 D2: a live zero may be answered by the
            # session's recorded prefix, but only when its fingerprints still
            # cover this conversation's head.
            messages=(
                (body_json or {}).get("messages")
                if isinstance(body_json, dict)
                else None
            ),
        )
        # Stop the overhead clock the moment the added work is done: the figure
        # then covers candidate acquisition + residency resolution and *not* the
        # rest of the ladder or the upstream request
        # (LP-0MW959R5S009WDM8 AC4a).
        overhead_ms = _admission_overhead_ms(overhead_start)
        if facts.resident:
            # Live-prefix pricing (AC3) — computed once, here, so the *priced*
            # figure is the one Check 4 compares **and** the one every
            # decision informed by this measurement reports, including the
            # ratio refusal below (where it is the price the prompt was refused
            # *instead of*). A wrong admission or a wrong refusal is then
            # traceable from the line alone (LP-0MW959SE30012HJJ AC6a/AC6e).
            reusable = (
                min(facts.n_past_actual, pricing_tokens)
                if facts.n_past_actual is not None
                else pricing_tokens
            )
            priced_new_tokens = max(0, pricing_tokens - reusable)
        if facts.source == RESIDENCY_SOURCE_UNKNOWN:
            if unmeasured_cold_enabled:
                # Unmeasured is COLD (LP-0MW81DFML006O5KL). With no
                # measurement of the session's reusable prefix the predicted
                # sidecar ratio cannot make this prompt cheap: on 2026-11-07
                # 20:48:51 a 55 492-token prompt was priced ``cached_ratio=1.00
                # / new_tokens=172``, admitted at ``eta_prefill_s=130.8`` and
                # evicted at 180.1 s — immediately after the probe measured
                # nothing (``residency_source=non_resident``/``unknown``,
                # ``measurement=unavailable:*``). The cold threshold therefore
                # governs, so the prompt falls through to the remote chain with
                # an explicit reason rather than being admitted on a guess.
                # The denial is logged through the same decision line as every
                # other rung, so an unmeasured 55k skip is attributable.
                _log_decision(
                    SKIP_REASON_UNMEASURED_COLD, facts, resident_prefix_min_ratio
                )
                return (True, SKIP_REASON_UNMEASURED_COLD)
            # ROLLBACK (LP-0MW81DJZ60049X5W): one config value restores the
            # pre-change behaviour byte-for-byte — no fresh measurement and no
            # ownership degrade to the predicted-ratio decision, logged as
            # ``admit_predicted`` / ``skip_predicted`` below.
            unmeasured_facts = facts
            facts = None
        elif not facts.resident:
            # Fresh view, no slot of its own: the resident prefix is measured
            # at zero, so no prediction can make this prompt cheap.
            _log_decision(
                SKIP_REASON_RESIDENT_PREFIX, facts, resident_prefix_min_ratio
            )
            return (True, SKIP_REASON_RESIDENT_PREFIX)
        elif facts.reuse_ratio < resident_prefix_min_ratio:
            _log_decision(
                SKIP_REASON_RESIDENT_PREFIX, facts, resident_prefix_min_ratio
            )
            return (True, SKIP_REASON_RESIDENT_PREFIX)

    # Check 3: session tenancy bound (AC2). At most ``session_tenants``
    # distinct sessions hold a local reservation at once, so a further
    # session's large prompt falls through the normal chain instead of
    # evicting a resident's prefix. Same-session re-entry and idle-lapsed
    # tenancies are always admitted (see evaluate_session_tenancy).
    if session_id and session_tenants is not None and session_tenants > 0:
        tenancy = _evaluate_local_tenancy(
            session_id,
            endpoint=endpoint,
            tenants=session_tenants,
            idle_seconds=tenancy_idle_seconds,
        )
        if tenancy is not None and not tenancy.admitted:
            _log_decision(
                SKIP_REASON_TENANT_LIMIT,
                facts,
                resident_prefix_min_ratio or None,
                tenancy=tenancy,
            )
            return (True, SKIP_REASON_TENANT_LIMIT)

    # Check 4: live-prefix pricing (AC3) when a residency measurement exists.
    if facts is not None and facts.resident:
        # ``priced_new_tokens`` was priced from this measurement where the facts
        # were resolved above; the ``None`` guard is belt-and-braces so a future
        # rung cannot admit on an unpriced prompt.
        if (
            priced_new_tokens is not None
            and priced_new_tokens <= cold_cache_threshold
        ):
            _log_decision("admit", facts, resident_prefix_min_ratio)
            return (False, None)
        if economic_bypass_serves_local:
            # Cheap mode still recovers the *economic* miss locally; the
            # contention queue (if enabled) waits for a slot.
            _log_decision("admit", facts, resident_prefix_min_ratio)
            return (False, None)
        _log_decision("large_context_bypass", facts, resident_prefix_min_ratio)
        return (True, "large_context_bypass")

    # Check 5: Dynamic new-token calculation (predicted ratio).
    ratio = expected_cached_ratio(
        model_name,
        session_id,
        pricing_tokens,
        (body_json or {}).get("messages") if isinstance(body_json, dict) else None,
        server_config=server_config,
    )
    new_tokens = int(pricing_tokens * (1 - ratio))
    # The predicted price is the one this path's verdict uses, so it is the one
    # the decision line reports (AC6a) — same field, same meaning on whichever
    # rung priced the prompt.
    priced_new_tokens = new_tokens
    if new_tokens <= cold_cache_threshold:
        if unmeasured_facts is not None:
            _log_decision(
                DECISION_ADMIT_PREDICTED, unmeasured_facts, resident_prefix_min_ratio
            )
        return (False, None)

    # Economic cold-cache bypass (large_context_bypass)
    if economic_bypass_serves_local:
        # Active mode profile recovers economic bypasses locally. The
        # contention queue (if enabled) will wait for a slot when all are
        # busy.
        if unmeasured_facts is not None:
            _log_decision(
                DECISION_ADMIT_PREDICTED, unmeasured_facts, resident_prefix_min_ratio
            )
        return (False, None)

    if unmeasured_facts is not None:
        _log_decision(
            DECISION_SKIP_PREDICTED, unmeasured_facts, resident_prefix_min_ratio
        )
    return (True, "large_context_bypass")


# ---------------------------------------------------------------------------
# Idle-aware local admission (LP-0MVGD9Z8Z0055Y5J)
#
# Routing is size/economics-driven and ignores whether the backend is doing
# anything, so a large or cache-cold prompt is bypassed while both slots sit
# unused (measured: 187 ``local_dispatch_denied`` in an hour where local busy
# was 2.5 %). When the local model has demonstrably been idle, the economic
# cold-cache bypass is overridden and the request is served locally.
# ---------------------------------------------------------------------------

IDLE_ADMIT_REASON = "economic_bypass_idle"
"""Skip-admission reason recorded when the idle override admits a request."""

DEFAULT_IDLE_ADMIT_SECONDS = 60.0

def _idle_admit_config(server_config: dict | None) -> tuple[bool, float]:
    """Return ``(enabled, idle_seconds_threshold)`` for the idle override.

    Disabled by default (``local_idle_admit_enabled: false``). A missing,
    malformed, or non-positive ``local_idle_admit_seconds`` (default 60)
    disables the override rather than admitting on a guess — the guard must
    never widen admission because of a config typo.
    """
    if not isinstance(server_config, dict):
        return False, DEFAULT_IDLE_ADMIT_SECONDS
    raw_seconds = server_config.get(
        "local_idle_admit_seconds", DEFAULT_IDLE_ADMIT_SECONDS
    )
    try:
        seconds = float(raw_seconds)
    except (TypeError, ValueError):
        return False, DEFAULT_IDLE_ADMIT_SECONDS
    if seconds <= 0:
        return False, seconds
    return bool(server_config.get("local_idle_admit_enabled", False)), seconds


def _local_idle_blocker(endpoint: str | None) -> str | None:
    """Return why idle admission must not fire, or ``None`` when it may.

    Fail-safe checks (AC2/AC3): nothing may be admitted while the backend is
    unhealthy, self-healing, switching/loading a model, holding a lease, or
    prefilling — or while any request is queued for a slot.
    """
    try:
        import proxy.server as srv
    except Exception:
        return "server_unavailable"

    try:
        if srv.backend_recovery_state.get("in_progress"):
            return "self_healing"
    except Exception:
        pass

    # Model switch / background load in progress.
    try:
        if int(getattr(srv, "model_switch_refcount", 0) or 0) > 0:
            return "model_switch"
    except Exception:
        pass
    try:
        lock = getattr(srv, "model_switch_lock", None)
        if lock is not None and lock.locked():
            return "model_switch"
    except Exception:
        pass
    try:
        if bool(getattr(srv, "background_loads", None)):
            return "model_loading"
    except Exception:
        pass

    # Local backend health. An explicit provider ``endpoint`` points at an
    # externally managed llama-server, so the single-process ready gate does
    # not apply to it (LP-0MRPILSMW004T4H8).
    if not endpoint:
        if not bool(getattr(srv, "backend_ready", False)):
            return "backend_not_ready"
        if getattr(srv, "llama_process", None) is None:
            return "backend_not_running"

    # Lease / prefill / generation in flight: the GPU is not idle.
    try:
        if int(getattr(srv, "local_active_queries", 0) or 0) > 0:
            return "local_active"
    except Exception:
        pass
    try:
        if int(getattr(srv, "local_generating_queries", 0) or 0) > 0:
            return "generating"
    except Exception:
        pass
    try:
        if getattr(srv, "local_prefill_in_flight", None):
            return "prefill_in_flight"
    except Exception:
        pass

    # A queued request means the next slot must go to interactive traffic.
    try:
        from proxy import contention_queue

        if contention_queue.queue_depth() > 0:
            return "queue_not_empty"
    except Exception:
        pass

    return None


def _evaluate_idle_admission_override(
    config: dict,
    provider_cfg: dict,
    estimated_tokens: int,
    cached_ratio: float = 0.0,
    session_id: str | None = None,
    routing_new_tokens: int | None = None,
    cross_session_ratio: float | None = None,
) -> dict | None:
    """Decide whether idle local capacity should serve a bypassed request.

    Only the **economic** band (``large_context_bypass``) is eligible: the
    physical ``context_too_large`` cap is a capacity limit and is never
    overridden. When the local backend has been idle for at least
    ``local_idle_admit_seconds`` and :func:`_local_idle_blocker` reports no
    blocker, a decision dict is returned; otherwise ``None`` (today's
    behaviour, byte-for-byte).

    An idle GPU is NOT permission to start a doomed prefill
    (LP-0MVN4LBZ500281Z7 AC3c): the shared
    :func:`proxy.prefill_eta.evaluate_admission` cold-prefill budget is
    consulted through this one implementation (never a second copy of the
    budget maths). When it refuses, the returned dict carries
    ``admitted: False`` plus the refusal ``reason`` so the caller can keep
    skipping local and log the refusal as attributable — silent routing as if
    idle capacity were blocked would hide the budget doing its work.

    ``guard_decision`` is the :class:`proxy.prefill_eta.AdmissionDecision`
    that priced this request against the budget, carried on BOTH verdicts
    (LP-0MVODJ3P6000AIUM AC1): on an admit it lets the dispatch record thread
    the ETA the budget guard actually costed instead of re-pricing the prompt
    at record creation.

    Returns:
        ``{"admitted", "reason", "idle_seconds", "threshold_seconds",
        "guard_reason", "guard_decision"}`` when idle capacity applies, else
        ``None``.
    """
    try:
        server_config = config.get("server", config) if isinstance(config, dict) else {}
        enabled, threshold = _idle_admit_config(server_config)
        if not enabled:
            return None
        endpoint = _get_local_provider_endpoint(provider_cfg, config)
        blocker = _local_idle_blocker(endpoint)
        if blocker is not None:
            logger.debug(
                "idle_admit_blocked reason=%s endpoint=%s estimated_tokens=%d",
                blocker,
                endpoint or "default",
                max(0, int(estimated_tokens or 0)),
            )
            return None
        from proxy.local_activity import local_idle_seconds

        idle_seconds = local_idle_seconds()
        if idle_seconds < threshold:
            return None
        admission = _idle_admission_budget_verdict(
            config,
            provider_cfg,
            estimated_tokens,
            cached_ratio,
            session_id,
            routing_new_tokens=routing_new_tokens,
            cross_session_ratio=cross_session_ratio,
        )
        return {
            "admitted": admission is None or bool(admission.admit),
            "reason": IDLE_ADMIT_REASON,
            "idle_seconds": idle_seconds,
            "threshold_seconds": threshold,
            "guard_reason": admission.reason if admission is not None else None,
            "guard_decision": admission,
        }
    except Exception:
        logger.debug("idle admission evaluation failed", exc_info=True)
        return None


def _idle_admission_budget_verdict(
    config: dict,
    provider_cfg: dict,
    estimated_tokens: int,
    cached_ratio: float,
    session_id: str | None = None,
    *,
    routing_new_tokens: int | None = None,
    cross_session_ratio: float | None = None,
):
    """Run the shared cold-prefill admission guard for the idle bypass path.

    Returns the :class:`proxy.prefill_eta.AdmissionDecision` that priced this
    request against the cold-prefill budget, or ``None`` when the guard is
    inert (policy off / no budget / unmeasurable prompt). The decision is
    returned on BOTH verdicts (LP-0MVODJ3P6000AIUM AC1) so the idle-admit
    accept path can thread the costed ETA to the dispatch record; before that
    fix only refusals were observable and accepted dispatches were re-priced
    at record creation from drifted inputs.
    """
    try:
        from proxy import prefill_eta

        if estimated_tokens <= 0:
            return None
        server_cfg = config.get("server", config) if isinstance(config, dict) else {}
        guard_cfg = prefill_eta.resolve_config(server_cfg)
        if guard_cfg.policy == prefill_eta.POLICY_OFF:
            return None
        # Only the cold-prefill budget and its deadline-relative sibling gate
        # whether the idle bypass consults the guard at all: the idle bypass
        # exists precisely because the occupancy/queue bounds do not apply to
        # an idle GPU, and the documented "every knob disabled" rollback keeps
        # it inert. When the guard IS consulted (the shipped flat cap is
        # 25 000 > 0) the deadline token capacity applies here too
        # (LP-0MW957RB3000ER79).
        if (
            guard_cfg.cold_prefill_budget_tokens <= 0
            and guard_cfg.budget_safety_fraction <= 0.0
        ):
            return None
        model_name = provider_cfg.get("llama_model", "") if isinstance(
            provider_cfg, dict
        ) else ""
        # Measured-basis ETA pricing (LP-0MWRQ6LSV009DVP4 AC1): resolve the
        # measured resident prefix once so the idle-admit verdict prices the
        # same way the direct guard does.
        measured_n_past, _eta_facts = _resolve_eta_residency(
            model_name, session_id, estimated_tokens,
            server_config=server_cfg,
            routing_cached_ratio=cached_ratio,
            cross_session_ratio=cross_session_ratio,
        )
        try:
            gate_new_tokens = (
                max(0, int(routing_new_tokens))
                if routing_new_tokens is not None
                else max(0, int(estimated_tokens * (1.0 - float(cached_ratio or 0.0))))
            )
        except (TypeError, ValueError):
            gate_new_tokens = None
        decision = prefill_eta.evaluate_admission(
            config,
            model_name,
            estimated_tokens,
            cached_ratio,
            "medium",
            # Only a resident prefix actually resolved FOR THIS PROMPT is
            # measured evidence (LP-0MWM0CT2J006H0RX): a prior-turn usage ratio
            # (``_residency_is_measured``) is a prediction for the new prompt —
            # the group-2 43 319-token dispatch was priced 99.5 % warm from one
            # and stalled the full deadline. Without a resolved prefix the
            # guard prices conservatively (whole prompt cold).
            residency_measured=(measured_n_past is not None),
            measured_n_past=measured_n_past,
            # Same gate evidence the routing decision holds
            # (LP-0MXUAJRHO005ROMN): reconciles a gate-confirmed warm prompt
            # against an implausibly small guard measurement.
            gate_cached_ratio=cached_ratio,
            gate_new_tokens=gate_new_tokens,
        )
        # LP-0MVODJ3P6000AIUM AC1: return the decision for BOTH verdicts so
        # the idle-admit accept path can thread the ETA the guard actually
        # costed. An *active* decision is always returned (refusals must keep
        # refusing); an inert decision is returned only when it priced the
        # prompt (``insufficient_samples`` carries an ETA), so ``policy_off`` /
        # ``no_budget`` stay inert (``None``) and the documented byte-for-byte
        # fallback is preserved. ``record_guard_decision`` stays refusal-only —
        # on an admit there is no guard event to record.
        if not decision.active and decision.eta_prefill_seconds is None:
            return None
        if not decision.admit:
            prefill_eta.record_guard_decision(
                decision,
                provider=(
                    provider_cfg.get("name") if isinstance(provider_cfg, dict) else None
                ),
                # The session this verdict priced (LP-0MXNBG3AW009QDM6). Without
                # it the line says `session=unknown` and cannot be joined to the
                # ladder verdict, the dispatch or the fallback for the same turn
                # -- the refusal became unattributable even though the caller
                # named a session.
                session_id=session_id,
                model=model_name,
                priority="medium",
                free_slot=False,
            )
        return decision
    except Exception:
        logger.debug("idle admission budget verdict failed", exc_info=True)
        return None


async def _maybe_admit_idle_lease_reuse(
    config: dict,
    provider_cfg: dict,
    *,
    endpoint: str | None,
    session_id: str | None,
    cur_local: int,
    max_local: int,
    routing_estimate,
    body_json,
    server_config: dict | None,
    request=None,
    routing_cached_ratio: float | None = None,
    routing_new_tokens: int | None = None,
    cross_session_ratio: float | None = None,
) -> tuple[int, object] | None:
    """Price and admit a newcomer onto a verified-idle foreign lease.

    LP-0MXB3EO7T0073POF (parent LP-0MX4UR1ET006Q4XF AC3/AC6/AC7). The routing
    concurrency gate reads a pool as "full" when foreign dispatches are merely
    **leased** rather than generating (the 13.8 % ``local_concurrency_limit``
    class). This helper is the one reuse verdict the gate consults:

    - the one-value ``local_idle_lease_reuse_enabled`` rollback is resolved
      first, so ``false`` restores the pre-change occupancy semantics exactly;
    - occupancy is recounted with ``idle_reuse_admitted=True``; the difference
      between the two counts is the number of **verified-idle foreign leases**
      (``candidates``). Only when excluding them would free the pool is the
      request priced at all;
    - the shared :func:`_idle_admission_budget_verdict` — the single
      implementation of the cold-prefill budget and :mod:`proxy.prefill_eta`
      deadline maths — prices the prompt. A refusal (budget or deadline) keeps
      the request remote; there is no second copy of the budget maths here;
    - the counting is a pure read: no record, credit, counter or slot is
      mutated, so ``_try_acquire_local_dispatch`` stays the only capacity
      authority and ``release_slot_candidate`` / ``release_session_candidate``
      the only release seam.

    Returns ``(recounted_local, decision)`` when the guard admitted the reuse,
    else ``None`` (today's fall-through, attributed by the caller when a
    candidate pool was refused). The ``decision`` is threaded to the dispatch
    record by the caller so the ETA the guard actually costed is not re-priced.
    """
    if not _local_idle_lease_reuse_enabled(config):
        return None
    try:
        reuse_cur, _ = _local_concurrency_info(
            config,
            endpoint=endpoint,
            session_id=session_id,
            idle_reuse_admitted=True,
        )
    except Exception:
        return None
    try:
        candidates = max(0, int(cur_local or 0) - int(reuse_cur or 0))
        reuse_cur_int = int(reuse_cur or 0)
    except (TypeError, ValueError):
        return None
    if candidates <= 0 or reuse_cur_int >= max_local:
        return None
    try:
        estimated_tokens = int(await routing_estimate.get())
    except Exception:
        estimated_tokens = 0
    model_name = (
        provider_cfg.get("llama_model", "")
        if isinstance(provider_cfg, dict) else ""
    )
    try:
        if routing_cached_ratio is not None:
            cached_ratio = float(routing_cached_ratio)
        else:
            cached_ratio = expected_cached_ratio(
                model_name,
                session_id,
                estimated_tokens,
                body_json.get("messages") if isinstance(body_json, dict) else None,
                server_config=server_config,
            )
    except (TypeError, ValueError):
        cached_ratio = 0.0
    decision = _idle_admission_budget_verdict(
        config,
        provider_cfg,
        estimated_tokens,
        cached_ratio,
        session_id,
        routing_new_tokens=routing_new_tokens,
        cross_session_ratio=cross_session_ratio,
    )
    # ``None`` means the guard is inert because it could not price the prompt
    # at all (policy off, no budget knob, empty estimate): the conservative
    # outcome is to keep today's fall-through rather than reuse unpriced
    # capacity. A non-None decision is admitted unless it explicitly refuses.
    admitted = decision is not None and bool(getattr(decision, "admit", False))
    provider_name = (
        provider_cfg.get("name") if isinstance(provider_cfg, dict) else None
    ) or "unknown"
    if admitted:
        # Snapshot before lending (LP-0MXMI4T8N006NR8B AC1): the owner's KV is
        # still intact at the verified-idle reuse decision, so persist its
        # snapshot before the slot is lent. Never refuses local work.
        try:
            from proxy import session as _session_mod

            await _session_mod.save_idle_lease_owners_before_lend(
                server_config, endpoint=endpoint
            )
        except Exception:
            pass
        try:
            logger.info(
                "routing_idle_lease_reuse provider=%s model=%s session=%s "
                "candidates=%d outcome=admitted occupancy=%d max=%d%s",
                provider_name,
                model_name or "unknown",
                session_id or "unknown",
                candidates,
                reuse_cur_int,
                max_local,
                turn_field(request),
            )
        except Exception:
            pass
        return (reuse_cur_int, decision)
    try:
        logger.info(
            "routing_idle_lease_reuse provider=%s model=%s session=%s "
            "candidates=%d outcome=refused reason=%s occupancy=%d max=%d%s",
            provider_name,
            model_name or "unknown",
            session_id or "unknown",
            candidates,
            getattr(decision, "reason", None) or "unknown",
            reuse_cur_int,
            max_local,
            turn_field(request),
        )
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Last-resort local admission (LP-0MVWAMY8M001KE4W)
#
# The idle-admit rung above overrides the ECONOMIC bypass on an idle GPU, but
# it is still priced by the flat ``local_cold_prefill_budget_tokens`` cap
# (25,000). Measured 2026-10-30 (24 h window): the idle ladder fired 1,337
# times and refused 1,291 (96.6 %) on ``prefill_budget_exceeded``
# (``new_tokens`` p50 79,136, all inside the 120 k warm cap; ``idle_seconds``
# p50 197 s), while the remote chain was empty every time. 236 of the window's
# 686 ``All providers exhausted`` warnings landed inside idle gaps that
# carried 98 inbound requests and **zero** streams.
#
# The rung below is the LAST rung of the local admission ladder: when there is
# provably nowhere else to send the request, an idle GPU served slowly is
# better than a retryable 503. It is deliberately narrow — the remote chain
# must be measured empty at decision time, the GPU must have been idle for
# ``local_last_resort_idle_seconds``, and the prompt must fit the model's own
# routing warm cap (which is why raising the flat cold-prefill cap would have
# been the wrong fix) — and it awards a size-appropriate prefill deadline
# instead of the one it was admitted past.
# ---------------------------------------------------------------------------

LAST_RESORT_REASON = "remote_exhausted_idle_gpu"
"""Reason recorded when the last-resort rung admits a request."""

DEFAULT_LAST_RESORT_IDLE_SECONDS = 300.0
"""Idle age required before the rung may fire (the measured >5 min gap)."""

DEFAULT_LAST_RESORT_DEADLINE_SECONDS = 600.0
"""Prefill deadline a last-resort dispatch uses instead of the normal one."""

MAX_LAST_RESORT_DEADLINE_SECONDS = 900.0
"""Hard cap: the lifetime wedge bound (``local_dispatch_max_prefill_seconds``)."""

#: Request attribute carrying the accepted last-resort admission. Mirrors
#: ``proxy.router_helpers.LOCAL_LAST_RESORT_ATTR`` (kept as a literal in both
#: modules for the same reason as ``TENANCY_SKIP_REASON``: neither may take a
#: module-level import of the other). ``router_helpers`` reads it to widen the
#: first-byte ceiling; this module reads it to keep the dispatch-time admission
#: guards inert for a dispatch the rung already priced.
LOCAL_LAST_RESORT_ATTR = "_local_last_resort_admission"


def _last_resort_config(server_config: dict | None) -> tuple[float, float]:
    """Return ``(idle_seconds, deadline_seconds)`` for the last-resort rung.

    ``local_last_resort_idle_seconds`` (default 300 s, the >5 min idle-gap
    definition behind the measured window) is the kill switch: a missing,
    malformed, boolean or non-positive value disables the rung entirely, so
    ``0`` restores today's decision matrix byte-for-byte (AC7).

    ``local_last_resort_deadline_seconds`` (default 600 s) is the prefill
    deadline a last-resort dispatch uses instead of
    ``local_prefill_deadline_seconds``. A malformed or non-positive value
    falls back to the default — the rung must never admit a dispatch with no
    deadline — and every value is clamped to
    :data:`MAX_LAST_RESORT_DEADLINE_SECONDS` so a config typo cannot outlive
    the lifetime wedge ceiling.
    """
    if not isinstance(server_config, dict):
        return 0.0, DEFAULT_LAST_RESORT_DEADLINE_SECONDS

    def _positive_float(raw) -> float | None:
        """Parse a knob into a positive float; ``None`` means unusable."""
        if isinstance(raw, bool) or raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    raw_idle = server_config.get(
        "local_last_resort_idle_seconds", DEFAULT_LAST_RESORT_IDLE_SECONDS
    )
    idle_seconds = _positive_float(raw_idle)
    raw_deadline = server_config.get(
        "local_last_resort_deadline_seconds", DEFAULT_LAST_RESORT_DEADLINE_SECONDS
    )
    deadline_seconds = _positive_float(raw_deadline)
    if deadline_seconds is None:
        deadline_seconds = DEFAULT_LAST_RESORT_DEADLINE_SECONDS
    deadline_seconds = min(deadline_seconds, MAX_LAST_RESORT_DEADLINE_SECONDS)
    if idle_seconds is None:
        return 0.0, deadline_seconds
    return idle_seconds, deadline_seconds


def _remote_chain_exhausted(
    request,
    provider_cfg: dict,
    model_config: dict | None,
    config: dict,
) -> bool:
    """True when no remote provider could serve this request **now**.

    Delegates to :func:`_remote_chain_has_capacity` — the resolver's own
    eligibility vocabulary applied read-only (recorded chain-resolution skips,
    cooldown, pending usage-limit reset, quota hard stop, ``available_times``)
    — rather than re-deriving availability here, so the rung and the
    ``All providers exhausted`` verdict can never disagree about what "empty"
    means.

    Fail-safe: an exception (or a model config whose remote availability cannot
    be read) is *not* proof of exhaustion, so it returns ``False`` and the rung
    stays inert — today's behaviour. Over-admitting locally on an unreadable
    chain state is the worse error (AC6).
    """
    try:
        local_name = provider_cfg.get("name") if isinstance(provider_cfg, dict) else None
        available = _remote_chain_has_capacity(
            request, model_config, config, exclude_name=local_name
        )
    except Exception:
        logger.debug("last-resort remote availability check failed", exc_info=True)
        return False
    return not available


def _evaluate_last_resort_admission(
    config: dict,
    provider_cfg: dict,
    model_config: dict | None,
    request,
    estimated_tokens: int,
    cached_ratio: float = 0.0,
) -> dict | None:
    """Decide whether an idle local GPU should serve a request no remote can.

    Only reached when the normal ladder already declined local. All of the
    following must hold (any failure ⇒ ``None``, today's behaviour):

    1. the rung is enabled (``local_last_resort_idle_seconds`` > 0);
    2. the estimated prompt fits the model's own routing warm cap, honouring a
       per-entry ``max_context_tokens`` ceiling — this rung never overrides a
       capacity limit, only the economic ones (AC5);
    3. the remote chain is measured **empty at decision time** — the resolver's
       own availability predicate, not "we did not try yet" (AC2);
    4. nothing local is in flight, generating, prefilling, queued or loading
       (:func:`_local_idle_blocker`), which is what bounds last-resort
       concurrency at one dispatch (AC4);
    5. the local model has been idle for at least the configured threshold.

    Returns ``None`` when the rung does not apply, else the decision dict the
    caller stamps on the request (and logs) — carrying ``deadline_s``, the
    size-appropriate prefill deadline the dispatch must use instead of
    ``local_prefill_deadline_seconds`` (AC3).
    """
    try:
        server_config = (
            config.get("server", config) if isinstance(config, dict) else {}
        )
        idle_threshold, deadline_seconds = _last_resort_config(server_config)
        if idle_threshold <= 0:
            return None
        try:
            estimate = int(estimated_tokens or 0)
        except (TypeError, ValueError):
            return None
        if estimate <= 0:
            return None

        # (2) The prompt must fit the model's own routing warm cap.
        _, warm_cap = _effective_large_context_thresholds(config)
        entry_limit = _provider_context_limit(provider_cfg)
        if entry_limit > 0:
            warm_cap = min(warm_cap, entry_limit) if warm_cap > 0 else entry_limit
        if warm_cap <= 0 or estimate > warm_cap:
            logger.debug(
                "last_resort_blocked reason=warm_cap estimate=%d warm_cap=%d",
                estimate,
                warm_cap,
            )
            return None

        # (3) Nowhere else to go: the remote chain is measured empty NOW.
        if not _remote_chain_exhausted(request, provider_cfg, model_config, config):
            return None

        # (4) The GPU must be provably idle (this is also the concurrency
        # bound: an in-flight last-resort dispatch makes the blocker fire, so a
        # second request is refused exactly as today).
        endpoint = _get_local_provider_endpoint(provider_cfg, config)
        blocker = _local_idle_blocker(endpoint)
        if blocker is not None:
            logger.debug(
                "last_resort_blocked reason=%s endpoint=%s estimate=%d",
                blocker,
                endpoint or "default",
                estimate,
            )
            return None

        # (5) Long enough idle to be a genuine serving gap.
        from proxy.local_activity import local_idle_seconds

        idle_seconds = local_idle_seconds()
        if idle_seconds < idle_threshold:
            return None

        try:
            ratio = min(1.0, max(0.0, float(cached_ratio or 0.0)))
        except (TypeError, ValueError):
            ratio = 0.0
        return {
            "admitted": True,
            "reason": LAST_RESORT_REASON,
            "idle_seconds": idle_seconds,
            "threshold_seconds": idle_threshold,
            "deadline_s": deadline_seconds,
            "remote_exhausted": True,
            "estimated_tokens": estimate,
            "new_tokens": max(0, int(round(estimate * (1.0 - ratio)))),
            "warm_cap": warm_cap,
        }
    except Exception:
        logger.debug("last-resort admission evaluation failed", exc_info=True)
        return None


def _log_last_resort_admit(
    decision: dict,
    provider_name: str,
    model: str | None,
    session_id: str | None,
) -> None:
    """Emit the ``local_last_resort_admit`` line (AC9).

    The structured line is the measurement surface AC8 reads: it names the
    prompt size, the idle age and the deadline the dispatch was given, and it
    always reports ``remote_exhausted=true`` because that is a precondition of
    the rung. Never raises into the request path.
    """
    try:
        logger.info(
            "local_last_resort_admit provider=%s model=%s reason=%s "
            "estimated_tokens=%d new_tokens=%d idle_seconds=%.1f "
            "threshold_seconds=%.1f deadline_s=%.1f warm_cap=%d "
            "remote_exhausted=true session=%s%s",
            provider_name,
            model or "unknown",
            decision.get("reason") or LAST_RESORT_REASON,
            int(decision.get("estimated_tokens") or 0),
            int(decision.get("new_tokens") or 0),
            float(decision.get("idle_seconds") or 0.0),
            float(decision.get("threshold_seconds") or 0.0),
            float(decision.get("deadline_s") or 0.0),
            int(decision.get("warm_cap") or 0),
            session_id or "unknown",
            turn_field(),
        )
    except Exception:
        logger.debug("last-resort admit log line failed", exc_info=True)


def _provider_context_limit(provider_cfg: dict) -> int:
    """Read ``max_context_tokens`` from a provider entry (0 = ungated).

    LP-0MVF9N2QL001CDA7: the optional per-entry ceiling on the estimated prompt
    context the entry may serve. Parsing mirrors ``rate_limit_rpm``
    (``provider_budget._provider_rpm``): a malformed value fails open (the entry
    is ungated) rather than raising at dispatch time, and any non-positive
    value — ``0``, a negative number, ``None`` — disables the gate so an absent
    field is byte-for-byte today's behaviour.

    Args:
        provider_cfg: A single provider entry from the model's ``providers``.

    Returns:
        The positive integer limit, or ``0`` when the entry is ungated.
    """
    if not isinstance(provider_cfg, dict):
        return 0
    raw = provider_cfg.get("max_context_tokens", 0)
    # ``bool`` is an ``int`` subclass: ``True`` would silently mean a 1-token
    # ceiling, so treat it as malformed (ungated).
    if isinstance(raw, bool):
        return 0
    try:
        value = int(raw or 0)
    except (TypeError, ValueError):
        return 0
    return value if value > 0 else 0


def _should_skip_provider_context(
    provider_cfg: dict,
    estimated_tokens: int | None,
) -> tuple[bool, int]:
    """Decide whether an entry's ``max_context_tokens`` ceiling is exceeded.

    The ceiling is **inclusive**: an estimate at or below the limit is
    dispatched; only a strictly larger estimate is skipped. Fail-open in both
    directions — an ungated entry never skips, and a missing/non-positive
    estimate (nothing to compare) never skips either, mirroring the local
    gate's behaviour when it has no usable estimate.

    Args:
        provider_cfg: A single provider entry from the model's ``providers``.
        estimated_tokens: The authoritative per-request routing estimate.

    Returns:
        ``(skip, limit)``; ``limit`` is ``0`` when the entry is ungated.
    """
    limit = _provider_context_limit(provider_cfg)
    if limit <= 0:
        return (False, 0)
    try:
        estimate = int(estimated_tokens or 0)
    except (TypeError, ValueError):
        return (False, limit)
    if estimate <= 0:
        return (False, limit)
    return (estimate > limit, limit)


def _record_provider_context_skip(
    attempts: list[dict[str, Any]],
    provider_name: str,
    provider_type: str,
    estimated_tokens: int,
    limit: int,
    session_id: str | None = None,
    preference: str | None = None,
) -> None:
    """Record + log a per-entry context-ceiling skip (AC3).

    A context skip is a per-request size mismatch, NOT a provider failure
    (AC5): this helper deliberately records nothing beyond the diagnostic
    attempt and the cumulative ``provider_context_exceeded`` backend signal —
    no cooldown, no usage-limit reset, no failure-domain exclusion and no
    affinity — so the entry stays eligible for later, smaller requests. The
    counter mirrors ``context_too_large`` (LP-0MVF9N3BV00155RI) and is exposed
    as ``backend_signals`` on ``/health`` and ``/admin/metrics``.

    ``preference`` is the request's already-parsed ``X-Local-Preference``
    (``_request_local_preference`` — never a second parse of the header),
    logged as an additive `` preference=<parsed>`` suffix so every "not local"
    line names the intent that made the decision (LP-0MVTF2WLQ008BNYK, parent
    AC4). An absent value logs the parser's default rather than an empty or
    missing field, so the invariant holds for header-less clients too.
    """
    _record_attempt(
        attempts,
        provider=provider_name,
        type=provider_type,
        status="provider_context_exceeded",
        estimated_tokens=estimated_tokens,
        limit=limit,
        reason="provider_context_exceeded",
    )
    _record_backend_signal("provider_context_exceeded")
    logger.info(
        "routing_skip_provider_context provider=%s type=%s "
        "status=provider_context_exceeded estimated_tokens=%d limit=%d "
        "reason=provider_context_exceeded session=%s preference=%s%s",
        provider_name,
        provider_type,
        estimated_tokens,
        limit,
        str(session_id or "unknown"),
        preference or DEFAULT_PREFERENCE,
        turn_field(),
    )


# ---------------------------------------------------------------------------
# Headroom-aware quota ordering (LP-0MVF7KIKE002DZVD)
# ---------------------------------------------------------------------------


def _quota_ordering_active(config: dict | None) -> bool:
    """Whether headroom-aware ordering may re-order the provider chain.

    The config-level predicate guarding the whole quota-ordering feature
    (LP-0MVF7KIKE002DZVD): whenever it returns ``False`` every resolution path
    behaves exactly as it did before the feature existed. Ordering is active
    only while the quota-surge feature is enabled *and* not in dry-run.
    Dry-run still computes and logs the ranking
    (:func:`_quota_ranked_providers`) but never applies it.

    Delegates to :func:`_quota_surge_applies` for the config-level gate, and to
    :func:`_quota_behaviour` for the per-account / stale-state part of the
    decision (which also gates the final-week bypass,
    LP-0MVF7KPB9009U7CG).
    """
    return _quota_surge_applies(config)


def _quota_behaviour(
    config: dict | None, now: datetime | None = None
) -> quota_state.QuotaBehaviour:
    """The single central predicate every quota decision site consults.

    Returns :class:`proxy.quota_state.QuotaBehaviour` (enabled / dry-run /
    suspended-on-stale-state / disabled by the kill switch). Ordering, the
    ``available_times`` bypass and the quota-driven skip all branch on this
    one object, so a test can prove "all quota behaviour off" by construction
    (LP-0MVF7KPB9009U7CG). ``now`` defaults to the injectable quota clock.
    """
    return quota_state.quota_behaviour(config, now=now)


def _quota_provider_score(
    provider_cfg: dict, config: dict | None
) -> tuple[float, float, float] | None:
    """Return ``(score, effective_headroom, seconds_to_reset)`` or ``None``.

    A pure cache read through :func:`proxy.quota_state.get_quota_snapshot`:
    it never polls, never blocks and never raises. ``None`` means "no quota
    opinion" — the entry keeps its configured position with score 0.
    """
    snapshot = quota_state.get_quota_snapshot(provider_cfg, config)
    if snapshot is None:
        return None
    headroom = snapshot.effective_headroom
    seconds_to_reset = snapshot.seconds_to_reset
    score = quota_pacing.urgency_score(headroom, seconds_to_reset, config)
    return score, headroom, seconds_to_reset


def _quota_ranked_providers(
    model_config: dict, config: dict | None = None
) -> list[dict[str, Any]]:
    """Return the model's provider list with quota entries headroom-ordered.

    Only entries matched by :func:`proxy.quota_state.is_quota_provider`
    (``opencode-*``, or the ``server.quota_surge_accounts`` allow-list) are
    re-ordered: they are ranked by descending
    :func:`proxy.quota_pacing.urgency_score` (``effective_headroom /
    seconds_to_reset``) and spliced back into the *same positions* they
    occupy in config order, so every other provider keeps its configured
    position. The sort is stable, so equal scores tie-break on config order
    and repeated calls are deterministic.

    A copy is always returned — the caller's list is never mutated. An entry
    with no snapshot scores 0 and keeps config order among its peers; when no
    quota entry has been polled the configured order is preserved exactly.

    Ordering is gated by the central :func:`_quota_behaviour` predicate: it is
    suspended entirely when any snapshot is stale (older than
    ``server.quota_state_max_age_seconds``), so the chain reverts to config
    order and a stale reading can never re-rank or strand a candidate (child
    AC9). Disabled and suspended modes therefore both return the configured
    order unchanged.
    """
    providers = model_config.get("providers")
    if not isinstance(providers, list) or len(providers) < 2:
        return list(providers) if isinstance(providers, list) else []
    if not quota_pacing.surge_enabled(config):
        return list(providers)

    behaviour = _quota_behaviour(config)
    if not behaviour.computes:
        # Stale state: fail-safe — no ranking, no log, plain config order.
        return list(providers)

    active = _quota_ordering_active(config)
    quota_positions: list[int] = []
    ranked: list[dict[str, Any]] = []
    for index, provider_cfg in enumerate(providers):
        if not isinstance(provider_cfg, dict):
            continue
        if not quota_state.is_quota_provider(provider_cfg, config):
            continue
        quota_positions.append(index)
        scored = _quota_provider_score(provider_cfg, config)
        if scored is None:
            ranked.append(
                {
                    "score": 0.0,
                    "index": index,
                    "provider": provider_cfg,
                    "headroom": 0.0,
                    "seconds_to_reset": 0.0,
                    "polled": False,
                }
            )
            continue
        score, headroom, seconds_to_reset = scored
        ranked.append(
            {
                "score": score,
                "index": index,
                "provider": provider_cfg,
                "headroom": headroom,
                "seconds_to_reset": seconds_to_reset,
                "polled": True,
            }
        )

    if not quota_positions:
        return list(providers)

    # ``reverse=True`` keeps the sort stable, so equal scores retain config order.
    ranked.sort(key=lambda entry: entry["score"], reverse=True)

    if any(entry["polled"] for entry in ranked):
        for rank, entry in enumerate(ranked, start=1):
            logger.debug(
                "quota_ordering rank=%d provider=%s config_index=%d headroom=%.1f "
                "seconds_to_reset=%.0f score=%.6g applied=%s behaviour=%s reason=%s",
                rank,
                entry["provider"].get("name", "unknown"),
                entry["index"],
                entry["headroom"],
                entry["seconds_to_reset"],
                entry["score"],
                active,
                behaviour.mode,
                behaviour.log_reason(),
            )

    if not active:
        return list(providers)

    ordered = [entry["provider"] for entry in ranked]
    result = list(providers)
    for position, provider_cfg in zip(quota_positions, ordered):
        result[position] = provider_cfg
    return result


#: Account -> already-logged dedupe for the balance-dispatch decision
#: (LP-0MW46PBD200249WK AC4): the INFO line fires once per account per
#: process, mirroring the dry-run skip-logging discipline.
_DISPATCH_ON_BALANCE_LOGGED: set[str] = set()


def _dispatch_on_balance(
    provider_cfg: dict, snapshot: quota_state.QuotaSnapshot, config: dict | None
) -> bool:
    """True when the quota hard stop may be softened for *provider_cfg*.

    The hard stop (LP-0MVF7KO8C005NB59) exists so a spent account can never
    spend real pay-as-you-go money. One case is exempted by the operator: the
    monthly **plan** window is the only blocking signal (rolling and weekly
    still hold real headroom) and the entry declares ``use_balance: true``
    (LP-0MW46PAU4006SK7Z) — the account's console configuration allows
    billing the over-plan spend to prepaid credit, so the entry must keep
    dispatching instead of waiting out the whole monthly reset horizon
    (LP-0MW46PBD200249WK).

    Any other blocking signal keeps the current hard stop: a spent rolling or
    weekly window — including one whose headroom is at or below the threshold
    margin (``100 - threshold``), which is genuine exhaustion even when the
    upstream status is still ``ok`` (AC2) — is never overridden, and an entry
    without the opt-in behaves byte-identically to today (AC11). With quota
    behaviour disabled (kill switch) or stale-suspended the predicate refuses
    too (AC3): the money guard stays byte-identical in those regimes, so a
    stale "plan spent" reading can never bill balance after the plan reset.
    """
    if not get_use_balance(provider_cfg):
        return False
    behaviour = _quota_behaviour(config)
    if behaviour.disabled or behaviour.suspended:
        return False
    if snapshot.rolling.blocking or snapshot.weekly.blocking:
        return False
    threshold = quota_state.quota_exhaustion_percent(config)
    margin = 100.0 - threshold
    if snapshot.rolling.headroom <= margin or snapshot.weekly.headroom <= margin:
        return False
    return snapshot.monthly.blocking or snapshot.monthly.percent >= threshold


def _log_dispatch_on_balance(
    provider_cfg: dict, snapshot: quota_state.QuotaSnapshot
) -> None:
    """INFO once per account that the entry was dispatched onto balance.

    Distinct, greppable reason separating "plan spent, balance permitted"
    from the applied ``reason=quota_exhausted`` skips (AC4).
    """
    if snapshot.account in _DISPATCH_ON_BALANCE_LOGGED:
        return
    _DISPATCH_ON_BALANCE_LOGGED.add(snapshot.account)
    logger.info(
        "dispatch_on_balance (account=%s, plan_monthly=%.1f%%, use_balance=%s)",
        snapshot.account,
        snapshot.monthly.percent,
        str(get_use_balance(provider_cfg)).lower(),
    )


def _quota_unavailable_reason(
    provider_cfg: dict, config: dict | None
) -> str | None:
    """Return a log-friendly reason when quota state marks the entry spent.

    Ordering never drops a candidate that still has headroom (AC3c), but an
    entry whose snapshot is
    :attr:`~proxy.quota_state.QuotaSnapshot.exhausted` (any window blocking,
    or no effective headroom left) is treated as unavailable — the same
    conservative stance the snapshot itself takes. The one exception is the
    :func:`_dispatch_on_balance` override: when the monthly plan window is
    the **only** blocker and the entry opts into balance billing
    (``use_balance: true``), the account is not unavailable — it may keep
    serving on prepaid credit (LP-0MW46PBD200249WK). The hard stop below
    logs the ``dispatch_on_balance`` decision.

    The decision is gated on the central behaviour predicate
    (:func:`proxy.quota_state.quota_behaviour`): it returns ``None`` (fail
    open) when the feature is disabled, when the state is stale (suspended —
    a stale exhausted reading must not strand the account, child AC9b), when
    the entry is not quota-managed, or when no snapshot has been polled yet.
    In dry-run mode the would-be skip is logged once per account with
    ``reason=quota_surge_dry_run`` but ``None`` is returned, so eligibility is
    byte-identical to the pre-feature behaviour (child AC8b).
    """
    if not quota_state.is_quota_provider(provider_cfg, config):
        return None
    behaviour = _quota_behaviour(config)
    if behaviour.disabled or behaviour.suspended:
        return None
    snapshot = quota_state.get_quota_snapshot(provider_cfg, config)
    if snapshot is None or not snapshot.exhausted:
        return None
    if _dispatch_on_balance(provider_cfg, snapshot, config):
        # The monthly plan window is the only blocker and the account opted
        # into balance billing: not unavailable — the hard stop below
        # decides, logging dispatch_on_balance (LP-0MW46PBD200249WK).
        return None
    reason = (
        f"quota_exhausted (account={snapshot.account}, "
        f"effective_headroom={snapshot.effective_headroom:.1f}%, "
        f"resets_in={int(snapshot.seconds_to_reset)}s)"
    )
    if behaviour.dry_run:
        _log_quota_skip_decision(provider_cfg, snapshot)
        return None
    return reason


def _quota_exhausted(
    provider_cfg: dict, config: dict | None
) -> tuple[bool, str]:
    """Return ``(True, reason)`` when the quota hard stop skips *provider_cfg*.

    The cost guard (LP-0MVF7KO8C005NB59): an entry is skipped before any
    upstream request is attempted when its monthly consumption is at or above
    ``server.quota_exhaustion_percent`` (default 99.5) **or** its
    ``effective_headroom`` is at or below the equivalent headroom
    (``100 - threshold``) — so a spent rolling or weekly window blocks the
    entry even when the monthly percent is still low. The decision is a pure
    cache read: it never polls, never blocks and never raises.

    Unlike the ordering-gated :func:`_quota_unavailable_reason`, this guard is
    **not** conditional on the surge feature: an exhausted account is skipped
    whether or not surge is enabled, and the final-week surge bypass can
    never re-enable it (the skip runs before the ``available_times``/surge
    gate). It is also deliberately **not** suspended by stale state
    (``server.quota_state_max_age_seconds``): it is a money guard, so a stale
    "nearly spent" reading fails in the safe direction (keep blocking) rather
    than spending real pay-as-you-go money on an old observation. Returns
    ``(False, "")`` (fail open) when the entry is not
    quota-managed or no snapshot has been polled yet — the guard only acts on
    authoritative quota state.

    The one softening is the operator's explicit balance opt-in
    (:func:`_dispatch_on_balance`, LP-0MW46PBD200249WK): when the **only**
    blocking signal is the monthly plan window (rolling and weekly still hold
    real headroom) and the entry declares ``use_balance: true``, ``(False,
    "")`` is returned and the ``dispatch_on_balance`` decision is logged once
    per account — the over-plan spend is billed to prepaid credit instead of
    waiting out the monthly reset horizon. Any other blocker (a spent rolling
    or weekly window, or no opt-in) keeps the unchanged hard stop. The
    softening is itself honour-able only with fresh quota state and an
    enabled behaviour predicate — disabled/stale-suspended regimes keep the
    byte-identical hard stop (AC3), so a stale "plan spent" reading can never
    bill balance after the plan reset.
    """
    if not quota_state.is_quota_provider(provider_cfg, config):
        return False, ""
    snapshot = quota_state.get_quota_snapshot(provider_cfg, config)
    if snapshot is None:
        return False, ""
    threshold = quota_state.quota_exhaustion_percent(config)
    monthly_percent = snapshot.monthly.percent
    effective_headroom = snapshot.effective_headroom
    if (
        monthly_percent < threshold
        and effective_headroom > 100.0 - threshold
    ):
        return False, ""
    if _dispatch_on_balance(provider_cfg, snapshot, config):
        _log_dispatch_on_balance(provider_cfg, snapshot)
        return False, ""
    return True, (
        f"reason=quota_exhausted (account={snapshot.account}, "
        f"monthly_percent={monthly_percent:.1f}%, "
        f"effective_headroom={effective_headroom:.1f}%, "
        f"threshold={threshold:g}%)"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def resolve_provider(
    model_config: dict,
    failed_provider: str | None = None,
    *,
    config: dict | None = None,
) -> dict | None:
    """Get the next available provider for a model config.

    Iterates through the model's ordered `providers` list and returns the
    first provider that:
    - Is not the `failed_provider` (if specified)
    - Does not share the failed provider's failure domain (same endpoint /
      brand — LP-0MSG45I8Q0020N1F)
    - Is not in cooldown (entry name OR provider brand —
      LP-0MSG45LOO007K236)
    - Does not belong to a usage-limit ACCOUNT with a pending usage-limit
      reset (LP-0MSLJPOCC0001ROJ / LP-0MSMBWB23009XYPW)
    - Is not marked spent by proactive quota state (LP-0MVF7KIKE002DZVD) —
      lifted when the **only** spent signal is the monthly plan window and
      the entry opts into balance billing (``use_balance: true",
      LP-0MW46PBD200249WK)
    - Is not at or near its monthly quota cap (the cost-guard hard stop —
      ``server.quota_exhaustion_percent``, LP-0MVF7KO8C005NB59) — unless the
      account opted into balance billing, in which case a monthly-plan-only
      spend dispatches onto prepaid credit (``use_balance: true",
      LP-0MW46PBD200249WK)

    Quota-managed (``opencode-*``) entries are considered in descending
    headroom urgency instead of config order — see
    :func:`_quota_ranked_providers`.

    Args:
        model_config: Model configuration dict. Must contain a ``providers``
                      key whose value is an ordered list of provider configs.
        failed_provider: Optional name of a provider that just failed and
                         should be skipped.
        config: Optional proxy config, used for the quota-ordering gates
                (``server.quota_surge_*``). ``None`` falls back to the
                documented defaults.

    Returns:
        A provider config dict (with keys ``name``, ``type``, etc.), or
        ``None`` if no provider is available.
    """
    providers = _quota_ranked_providers(model_config, config)
    if not providers:
        return None

    # When a provider failed, also skip any OTHER entry sharing its failure
    # domain (normalized endpoint, or brand for local providers) so the chain
    # hops to a genuinely different gateway rather than retrying the same one
    # through a second API key (LP-0MSG45I8Q0020N1F).
    failed_domain: str | None = None
    if failed_provider:
        for candidate in providers:
            if isinstance(candidate, dict) and candidate.get("name") == failed_provider:
                failed_domain = _failure_domain_key(candidate)
                break

    for provider_cfg in providers:
        name = provider_cfg.get("name", "")
        if failed_provider and name == failed_provider:
            continue
        domain = _failure_domain_key(provider_cfg)
        if failed_domain is not None and domain == failed_domain:
            logger.info(
                "Skipping provider=%s: same failure domain as %s (%s)",
                name,
                failed_provider,
                domain,
            )
            continue
        # Usage-limit reset pending (LP-0MSLJPOCC0001ROJ). Quarantine is keyed
        # on the API-key ACCOUNT, not the endpoint: distinct api_key_env
        # entries on the same gateway have independent limits
        # (LP-0MSMBWB23009XYPW).
        usage_key = _usage_limit_account_key(provider_cfg)
        reset_remaining = _usage_reset_remaining(usage_key)
        if reset_remaining > 0:
            logger.info(
                "Skipping provider=%s: usage_limit_reset_pending "
                "(account=%s, window=%s, reset_at=%s, reset_in=%ds)",
                name,
                usage_key,
                _usage_reset_window.get(usage_key, "unknown"),
                datetime.fromtimestamp(_usage_reset_at[usage_key], tz=UTC).isoformat(),
                int(reset_remaining),
            )
            continue
        # Proactive quota state says this account has nothing left to spend
        # (LP-0MVF7KIKE002DZVD): treat it as unavailable instead of burning a
        # dispatch on a guaranteed limit error.
        quota_reason = _quota_unavailable_reason(provider_cfg, config)
        if quota_reason is not None:
            logger.info("Skipping provider=%s: %s", name, quota_reason)
            continue
        # Quota hard stop (LP-0MVF7KO8C005NB59): at-or-near the monthly cap the
        # entry is skipped before any upstream request is attempted. Runs after
        # the usage-limit-quarantine and cooldown checks so those reasons keep
        # their precedence, and before the available_times/surge gate so the
        # final-week surge can never re-enable an exhausted account. The
        # guard is independent of the surge kill switch/dry-run.
        quota_hard_stop, quota_stop_reason = _quota_exhausted(
            provider_cfg, config
        )
        if quota_hard_stop:
            logger.info("Skipping provider=%s: %s", name, quota_stop_reason)
            continue
        cooldown_key = _entry_cooldown_key(provider_cfg)
        if cooldown_key is not None:
            remaining = _provider_cooldown_remaining(cooldown_key)
            logger.info(
                "Skipping provider=%s: %s in cooldown (%ds remaining)",
                name,
                cooldown_key,
                remaining,
            )
            continue
        if not _provider_in_allowed_window(provider_cfg, config):
            logger.info(
                "Skipping provider=%s: outside its available_times window (UTC)",
                name,
            )
            continue
        return provider_cfg

    return None


def get_model_type(model_config: dict) -> str | None:
    """Determine the model type from the providers list.

    Returns ``"local"`` if the first provider is a local provider,
    ``"remote"`` if it is remote, or ``None`` if no providers are defined.

    This replaces the legacy ``model_config["type"]`` field.
    """
    providers: list[dict[str, Any]] | None = model_config.get("providers")
    if not providers:
        return None
    first = providers[0]
    ptype = first.get("type")
    if ptype in ("local", "remote"):
        return ptype
    return None


def get_local_model_name_from_providers(model_config: dict) -> str | None:
    """Extract the llama_model name from the providers list.

    Searches the ordered ``providers`` list for a local provider and
    returns its ``llama_model`` value.

    This replaces the legacy ``model_config["llama_model"]`` field.

    Returns ``None`` if no local provider is found.
    """
    providers: list[dict[str, Any]] | None = model_config.get("providers")
    if not providers:
        return None
    for p in providers:
        if isinstance(p, dict) and p.get("type") == "local":
            return p.get("llama_model")
    return None


def get_remote_endpoint(model_config: dict) -> str | None:
    """Extract the endpoint URL from the providers list.

    Searches the ordered ``providers`` list for a remote provider and
    returns its ``endpoint`` value.

    This replaces the legacy ``model_config["endpoint"]`` field.

    Returns ``None`` if no remote provider is found.
    """
    providers: list[dict[str, Any]] | None = model_config.get("providers")
    if not providers:
        return None
    for p in providers:
        if isinstance(p, dict) and p.get("type") == "remote":
            return p.get("endpoint")
    return None


def _get_local_provider_endpoint(provider_cfg: dict, config: dict) -> str:
    """Resolve the endpoint URL for a ``type: local`` provider entry.

    When the provider config declares an explicit ``endpoint`` field, that
    URL is returned unchanged (LP-0MRPILSMW004T4H8). Otherwise the legacy
    single-server default ``http://localhost:{llama_server_port}`` (default
    port 8080) is used for backward compatibility.

    Args:
        provider_cfg: The provider config dict (must be ``type: local``).
        config: Server configuration dict (for ``server.llama_server_port``).

    Returns:
        The resolved endpoint URL string (no trailing slash).
    """
    endpoint = provider_cfg.get("endpoint")
    if endpoint:
        return str(endpoint).rstrip("/")
    try:
        server_cfg = config.get("server", config) if isinstance(config, dict) else {}
        port = int(server_cfg.get("llama_server_port", 8080) or 8080)
    except (TypeError, ValueError):
        port = 8080
    return f"http://localhost:{port}"


def _check_local_backend_gpu_oom(endpoint: str, body_text: str) -> bool:
    """Detect GPU OOM / allocation-failure patterns in a local backend response.

    Scope of this helper is the 5GB/8GB-class single-GPU case: llama-server
    surfaces memory exhaustion as 500 responses whose body contains patterns
    like ``out of memory`` (LP-0MRPILSMW004T4H8 AC5b). When detected, the
    requesting code should mark the provider unhealthy so the fallback chain
    skips the wedged server instead of hammering it.

    Detection is best-effort: llama-server may return generic 500s without a
    distinguishable body. Slot-capacity probes (HTTP health + available-slot
    count) supplement this in ``probe_local_backend``.
    """
    try:
        from proxy.backend_health import _detect_gpu_oom_in_text

        return _detect_gpu_oom_in_text(body_text or "")
    except Exception:
        return False


def mark_provider_unavailable(
    provider_name: str,
    cooldown_seconds: float,
    use_exponential_backoff: bool = False,
) -> None:
    """Mark a provider as unavailable for the given cooldown duration.

    When *use_exponential_backoff* is ``True``, the actual cooldown is
    computed via exponential backoff based on consecutive failure count
    instead of using *cooldown_seconds* directly:

        cooldown = min(BACKOFF_BASE * 2^failure_count, BACKOFF_MAX)

    The failure count is incremented on each call and reset to 0 on
    successful provider response via ``_reset_provider_failure_count()``.

    Args:
        provider_name: Name of the provider to mark.
        cooldown_seconds: Number of seconds the provider should be
                          considered unavailable (used as max when
                          *use_exponential_backoff* is ``True``).
        use_exponential_backoff: If ``True``, apply exponential backoff.
                                 Default is ``False``.
    """
    if use_exponential_backoff:
        count = _provider_failure_count.get(provider_name, 0)
        backoff = min(
            _BACKOFF_BASE_SECONDS * (2 ** count),
            _BACKOFF_MAX_SECONDS,
        )
        cooldown_seconds = min(backoff, cooldown_seconds)
        _provider_failure_count[provider_name] = count + 1

    _provider_unavailable_until[provider_name] = _cooldown_now() + cooldown_seconds
    _persist_provider_state_best_effort()


def _reset_provider_failure_count(provider_name: str) -> None:
    """Reset the consecutive failure count for a provider on success.

    Removes the provider from the failure count dict so that the next
    failure starts with the base backoff interval.
    """
    _provider_failure_count.pop(provider_name, None)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _provider_cooldown_remaining(provider_name: str) -> int:
    """Return the remaining cooldown seconds for a provider key.

    Returns 0 when the provider is not in cooldown or its cooldown has
    expired.  Expired entries are cleaned up lazily.

    A cooldown with less than one second remaining still reports ``1`` so
    entries are not treated as expired early (the exponential-backoff base
    cooldown is 1.0s).

    This check is global — it reads from the shared module-level dict, so
    any session calling this function sees the same cooldown state. There is
    no per-session isolation of cooldown state.
    """
    expiry = _provider_unavailable_until.get(provider_name)
    if expiry is None:
        return 0
    remaining = expiry - _cooldown_now()
    if remaining <= 0:
        # Cooldown expired — clean up entry
        del _provider_unavailable_until[provider_name]
        return 0
    return int(remaining) if remaining >= 1 else 1


def _is_provider_unavailable(provider_name: str) -> bool:
    """Check if a provider is currently in cooldown.

    Returns ``True`` if the provider is marked unavailable and its cooldown
    has not yet expired.  Expired entries are cleaned up lazily.

    This check is global — it reads from the shared module-level dict, so
    any session calling this function sees the same cooldown state. There is
    no per-session isolation of cooldown state.
    """
    return _provider_cooldown_remaining(provider_name) > 0


def _entry_cooldown_key(provider_cfg: dict) -> str | None:
    """Return the cooldown key under which a provider entry is unavailable.

    Checks BOTH the entry name and the provider brand (LP-0MSG45LOO007K236):
    the Tier-3 stall circuit breaker marks the provider BRAND (e.g.
    ``opencode-go``) unavailable via ``mark_provider_unavailable()``, but the
    fallback resolvers previously only checked the ENTRY name
    (``opencode-go-2-deepseek``).  The brand key was never consulted, so the
    breaker cooldown never blocked the entries pointing at the broken gateway.

    Returns the cooldown key (entry name or brand) that is currently cooling
    down, or ``None`` if the entry is eligible.
    """
    name = provider_cfg.get("name", "")
    if _is_provider_unavailable(name):
        return name
    # Model-scoped failure-domain quarantine: the sibling-fallback circuit
    # breaker marks ``normalized_endpoint:model`` so same-model siblings on a
    # shared gateway are skipped WITHOUT over-quarantining other models on the
    # same gateway (LP-0MTVMB8DW0067H9A AC4).
    domain = _failure_domain_key(provider_cfg)
    if domain != name and _is_provider_unavailable(domain):
        return domain
    brand = provider_cfg.get("provider")
    if brand and _is_provider_unavailable(brand):
        return brand
    return None


def _parse_window(window_str: str) -> tuple[int, int] | None:
    """Parse a single ``"HH:MM-HH:MM"`` window string (UTC).

    Returns ``(start_minutes, end_minutes)`` since midnight, or ``None`` for
    malformed input. End times are exclusive; overnight ranges (``end < start``)
    wrap past midnight.
    """
    try:
        start_str, end_str = window_str.split("-", 1)
        start_h, start_m = start_str.split(":")
        end_h, end_m = end_str.split(":")
        start_h, start_m, end_h, end_m = int(start_h), int(start_m), int(end_h), int(end_m)
        if not (0 <= start_h <= 23 and 0 <= end_h <= 23):
            return None
        if not (0 <= start_m <= 59 and 0 <= end_m <= 59):
            return None
        return (start_h * 60 + start_m, end_h * 60 + end_m)
    except Exception:
        return None


def _parse_available_times(provider_cfg: dict) -> tuple[tuple[int, int], ...] | None:
    """Parse a provider's ``available_times`` into window tuples.

    Returns ``None`` when the provider has no usable windows (unrestricted),
    otherwise a tuple of ``(start_minutes, end_minutes)`` windows in config
    order. Malformed entries are logged and skipped; if *every* entry is
    malformed the provider is treated as unrestricted (fail-open). Parsed
    results are cached per unique list of raw strings.
    """
    raw = provider_cfg.get("available_times")
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        logger.warning(
            "available_times for provider %r must be a list of \"HH:MM-HH:MM\" "
            "windows; ignoring (fail-open)",
            provider_cfg.get("name", "?"),
        )
        return None

    key = tuple(str(w) for w in raw)
    cached = _WINDOW_PARSE_CACHE.get(key, _NOT_CACHED)
    if cached is not _NOT_CACHED:
        return cached

    windows: list[tuple[int, int]] = []
    for entry in raw:
        parsed = _parse_window(str(entry))
        if parsed is None:
            logger.warning(
                "Invalid available_times entry %r for provider %r; ignoring "
                "(fail-open)",
                entry, provider_cfg.get("name", "?"),
            )
            continue
        windows.append(parsed)

    result: tuple[tuple[int, int], ...] | None = tuple(windows) if windows else None
    _WINDOW_PARSE_CACHE[key] = result
    return result


def _is_within_allowed_window(provider_cfg: dict, now_utc: datetime | None = None) -> bool:
    """Return ``True`` when the provider may be used at the given UTC time.

    Providers without ``available_times`` are always allowed (backward
    compatible). Windows are ``"HH:MM-HH:MM"`` interpreted in **UTC**; window
    start is inclusive, end is exclusive, and overnight ranges
    (``"22:00-02:00"``) wrap past midnight. When *now_utc* is omitted the
    current UTC wall-clock time is used.
    """
    windows = _parse_available_times(provider_cfg)
    if windows is None:
        return True
    if now_utc is None:
        now_utc = datetime.now(UTC)
    current_min = now_utc.hour * 60 + now_utc.minute
    for start_min, end_min in windows:
        if start_min < end_min:
            if start_min <= current_min < end_min:
                return True
        else:
            # Overnight window wraps past midnight
            if current_min >= start_min or current_min < end_min:
                return True
    return False


# ---------------------------------------------------------------------------
# Final-week available_times surge bypass (LP-0MVF7KJN2000ASE8)
#
# During the final ``server.quota_surge_days`` (default 7) before an
# ``opencode-*`` account's monthly reset its remaining allowance is
# use-it-or-lose-it, so the ``available_times`` restriction (a pricing-only
# off-peak gate, LP-0MS4ETBNO0022QAC) is lifted for THAT account: the residual
# may be spent at any UTC hour. Nothing else is bypassed — cooldown,
# ``rate_limit_rpm`` budget, the sibling-failure circuit breaker, failure-domain
# grouping, usage-limit quarantine and stall gates all keep running unchanged
# (child AC6 / epic R7).
#
# The window is computed per account from its OWN ``resetsAt`` (reset dates are
# not calendar-aligned) and the bypass clears automatically when the account
# becomes exhausted or its reset passes (child AC5b).
# ---------------------------------------------------------------------------

#: account key -> last observed bypass state, for once-per-transition logging.
_SURGE_BYPASS_LOGGED: dict[str, bool] = {}

#: ``(decision, account)`` pairs already reported in dry-run, so a dry run
#: names each would-be decision once per account instead of on every request.
_QUOTA_DRY_RUN_LOGGED: set[tuple[str, str]] = set()


def reset_surge_bypass_state() -> None:
    """Forget per-account transition / dry-run decision log state (tests)."""
    _SURGE_BYPASS_LOGGED.clear()
    _QUOTA_DRY_RUN_LOGGED.clear()
    _DISPATCH_ON_BALANCE_LOGGED.clear()


def _log_quota_skip_decision(
    provider_cfg: dict, snapshot: quota_state.QuotaSnapshot
) -> None:
    """INFO once per account that a dry run *would* have skipped the entry.

    Dry-run must not change eligibility (child AC8b), so the decision is
    reported and the caller returns ``None`` (fail open) instead of skipping.
    The ``reason=quota_surge_dry_run`` code keeps these lines greppable apart
    from the applied ``reason=quota_exhausted`` skips.
    """
    key = ("skip", snapshot.account)
    if key in _QUOTA_DRY_RUN_LOGGED:
        return
    _QUOTA_DRY_RUN_LOGGED.add(key)
    logger.info(
        "quota_skip dry_run would_skip=true provider=%s account=%s "
        "effective_headroom=%.1f%% resets_in=%ds reason=quota_surge_dry_run",
        str(provider_cfg.get("name") or "unknown"),
        snapshot.account,
        snapshot.effective_headroom,
        int(snapshot.seconds_to_reset),
    )


def _log_surge_bypass_dry_run(
    provider_cfg: dict, snapshot: quota_state.QuotaSnapshot
) -> None:
    """INFO once per account that a dry run *would* have lifted the window.

    The would-be bypass is exactly the decision that differs from today's
    routing (the configured ``available_times`` window still applies in
    dry-run), so it is logged with ``reason=quota_surge_dry_run`` while the
    eligibility decision itself stays unchanged (child AC8b).
    """
    key = ("bypass", snapshot.account)
    if key in _QUOTA_DRY_RUN_LOGGED:
        return
    _QUOTA_DRY_RUN_LOGGED.add(key)
    resets_at = snapshot.monthly.resets_at
    resets_at_text = (
        resets_at.isoformat().replace("+00:00", "Z") if resets_at else "unknown"
    )
    logger.info(
        "quota_surge_bypass dry_run would_bypass=true provider=%s account=%s "
        "resets_at=%s seconds_to_reset=%ds reason=quota_surge_dry_run",
        str(provider_cfg.get("name") or "unknown"),
        snapshot.account,
        resets_at_text,
        int(snapshot.seconds_to_reset),
    )


def _quota_surge_applies(config: dict | None = None) -> bool:
    """Config-level gate: surge is enabled and not in dry-run.

    The single review point for the kill switch (``quota_surge_enabled``) and
    dry-run (``quota_surge_dry_run``). The per-account decision (including the
    stale-state suspension) is made by
    :func:`proxy.quota_state.quota_behaviour`; this helper only answers
    "would surge be allowed at all for this config?".
    """
    return quota_pacing.surge_enabled(config) and not quota_pacing.surge_dry_run(
        config
    )


def _log_surge_bypass_transition(
    provider_cfg: dict,
    snapshot: quota_state.QuotaSnapshot,
    active: bool,
) -> None:
    """Log one INFO line per account state change (enter / leave) only.

    Per-request logging would flood the log; the transition is remembered per
    quota account (``api_key_env``, so two entries on independent keys track
    independently). The line carries ``reason=quota_surge`` so operators can
    grep the bypass, plus the account and its ``resetsAt``.
    """
    account = quota_state.account_key(provider_cfg)
    previous = _SURGE_BYPASS_LOGGED.get(account, False)
    if previous is active:
        return
    _SURGE_BYPASS_LOGGED[account] = active
    resets_at = snapshot.monthly.resets_at
    resets_at_text = (
        resets_at.isoformat().replace("+00:00", "Z") if resets_at else "unknown"
    )
    logger.info(
        "quota_surge_bypass %s provider=%s account=%s resets_at=%s "
        "seconds_to_reset=%ds reason=quota_surge",
        "entered" if active else "left",
        str(provider_cfg.get("name") or "unknown"),
        account,
        resets_at_text,
        int(snapshot.seconds_to_reset),
    )


def _quota_surge_bypass_active(
    provider_cfg: dict, config: dict | None = None
) -> bool:
    """True when the final-week surge removes this entry's time restriction.

    Active only when **all** hold (child AC5 / epic R4):

    - the entry is quota-managed (:func:`proxy.quota_state.is_quota_provider`);
    - :func:`_quota_behaviour` reports ``enabled`` — the central predicate, so
      the kill switch, dry-run and stale-state suspension all switch the
      bypass off (children AC8 / AC8b / AC9);
    - a snapshot exists and is not
      :attr:`~proxy.quota_state.QuotaSnapshot.exhausted`;
    - ``0 < seconds_to_reset <= server.quota_surge_days * 86400``, measured
      from the account's own monthly ``resetsAt``.

    A missing snapshot fails closed (no bypass): without authoritative quota
    state the configured ``available_times`` gate stands. A **stale** snapshot
    suspends the bypass (fail-safe revert to the configured window), and the
    live transition state is dropped so a later recovery logs a fresh
    ``entered`` line. In dry-run the would-be bypass is logged once per
    account with ``reason=quota_surge_dry_run`` and ``False`` is returned, so
    eligibility, retry-after and next-window values stay unchanged.
    The module clock is injectable through
    :func:`proxy.quota_state.set_clock`, so the reset horizon is deterministic
    in tests.
    """
    if not quota_state.is_quota_provider(provider_cfg, config):
        return False
    behaviour = _quota_behaviour(config)
    if behaviour.disabled:
        return False
    if behaviour.suspended:
        # Fail-safe: stale state must not lift a configured restriction. Drop
        # the live transition flag so a later recovery re-logs ``entered``.
        _SURGE_BYPASS_LOGGED[quota_state.account_key(provider_cfg)] = False
        return False
    snapshot = quota_state.get_quota_snapshot(provider_cfg, config)
    if snapshot is None:
        return False
    active = not snapshot.exhausted and quota_pacing.surge_window_active(
        snapshot.seconds_to_reset, config
    )
    if behaviour.dry_run:
        if active:
            _log_surge_bypass_dry_run(provider_cfg, snapshot)
        return False
    _log_surge_bypass_transition(provider_cfg, snapshot, active)
    return active


def _provider_in_allowed_window(
    provider_cfg: dict,
    config: dict | None = None,
    now_utc: datetime | None = None,
) -> bool:
    """True when *provider_cfg* may be used now: window **or** surge bypass.

    The single eligibility predicate every resolution path (and the
    retry-after / diagnostics derivations) uses for ``available_times``, so
    they can never disagree: :func:`_is_within_allowed_window` is unchanged and
    the final-week bypass is layered on top of it (LP-0MVF7KJN2000ASE8).
    Nothing else is relaxed — callers keep checking cooldown, budget, circuit
    breaker, failure domains, quarantine and stall gates themselves.
    The bypass itself is off whenever surge is in dry-run, suspended (stale
    quota state) or disabled, so eligibility, ``retry_after`` and
    next-window values are byte-identical to the pre-feature behaviour in
    those modes (LP-0MVF7KPB9009U7CG).
    """
    if _is_within_allowed_window(provider_cfg, now_utc=now_utc):
        return True
    return _quota_surge_bypass_active(provider_cfg, config)


def _seconds_until_next_window(
    provider_cfg: dict,
    now_utc: datetime | None = None,
    config: dict | None = None,
) -> float | None:
    """Return seconds until the provider's next available_times window opens.

    Returns ``None`` when the provider is currently inside its window or has
    no ``available_times`` restriction. Otherwise returns the positive number
    of seconds until the next window start (UTC).

    A surged entry (LP-0MVF7KJN2000ASE8) is already usable, so it contributes
    no phantom "next window" delay: the surge bypass is part of the
    eligibility check via :func:`_provider_in_allowed_window` (child AC5b).
    """
    windows = _parse_available_times(provider_cfg)
    if windows is None:
        return None
    if _provider_in_allowed_window(provider_cfg, config, now_utc=now_utc):
        return None
    if now_utc is None:
        now_utc = datetime.now(UTC)
    current_min = now_utc.hour * 60 + now_utc.minute
    current_sec = now_utc.second
    # Find the soonest upcoming window start
    best: int | None = None
    for start_min, _end_min in windows:
        if start_min > current_min:
            delta_min = start_min - current_min
        elif start_min == current_min and current_sec == 0:
            delta_min = 0
        else:
            # Window is tomorrow
            delta_min = (24 * 60 - current_min) + start_min
        if best is None or delta_min < best:
            best = delta_min
    if best is None:
        return None
    # Subtract elapsed seconds within the current minute for sub-minute precision
    return float(best * 60 - current_sec)


def _compute_retry_after(
    unavailable_providers: dict | None = None,
    model_config: dict | None = None,
    now_utc: datetime | None = None,
    config: dict | None = None,
) -> int:
    """Compute an honest ``retry_after`` (seconds) from real availability data.

    Takes the maximum of:
    - cooldown durations (``unavailable_providers`` values)
    - available_times window edges (seconds until next window for providers
      currently outside their window)
    - usage-limit reset times (``_usage_reset_at`` remaining seconds)

    ``config`` enables the final-week surge bypass for the window edges: a
    surged entry is usable now, so it contributes no delay
    (LP-0MVF7KJN2000ASE8, child AC5b).

    Returns 0 when every provider is actually available (edge case).
    """
    candidates: list[float] = []

    if unavailable_providers:
        for v in unavailable_providers.values():
            try:
                candidates.append(float(v))
            except Exception:
                pass

    if model_config is not None:
        for p in (model_config.get("providers") or []):
            if not isinstance(p, dict):
                continue
            secs = _seconds_until_next_window(p, now_utc=now_utc, config=config)
            if secs is not None and secs > 0:
                candidates.append(secs)

    # Usage-limit resets: consider every account with a pending reset
    for _key, expiry in _usage_reset_at.items():
        remaining = expiry - time.time()
        if remaining > 0:
            candidates.append(remaining)

    if not candidates:
        return 0
    return int(max(candidates))


#: Attempt statuses recorded when the proactive free-tier request-budget gate
#: (``proxy.provider_budget.acquire_provider_budget``) denied a dispatch. A
#: budget skip applies NO cooldown and NO usage-limit quarantine, so the
#: generic exhaustion payload carries ``unavailable={}`` and
#: ``_compute_retry_after`` finds no candidate (returns 0) even though the
#: provider comes back as soon as its rolling window drains
#: (LP-0MVF0N9SA0071LWM).
_BUDGET_SKIP_STATUSES = frozenset({"provider_budget_exhausted"})


def _budget_window_retry_after(
    diagnostics: list[dict[str, Any]] | None = None,
) -> int:
    """Derive a ``retry_after`` from a free-tier budget window rollover.

    A budget skip is the one exhaustion cause that records no cooldown and no
    reset time: the provider is healthy and simply out of allowance for the
    rest of its sliding window. Without this derivation the exhaustion payload
    advertises ``retry_after: 0`` — which the chain-hold reads as "instant
    recovery" and retries immediately, replaying every cycle inside the same
    still-full window (the measured 13/11 ``munitoai-free`` failure,
    LP-0MVF0N9SA0071LWM).

    For every diagnostics entry that IS a budget skip (``status`` in
    :data:`_BUDGET_SKIP_STATUSES`, entry carrying a window cap), ask the rate
    limiter how long until that entry's window frees a slot and take the
    EARLIEST positive rollover: the next cycle can succeed as soon as ANY
    provider regains capacity. ``0`` is returned when no budget-skipped entry
    is waiting on its window (capacity is available now, or the blockers are
    not budget-related) so genuine instant recovery keeps zero added latency.

    The derived value can never exceed the limiter's window
    (:data:`RATE_LIMIT_WINDOW_SECONDS`), so it is inherently within the
    chain-hold budgets; the caller additionally caps the advertised value with
    ``max_retry_after_seconds`` and ``_bounded_hold_seconds`` bounds the hold
    by ``chain_hold_seconds`` / ``chain_hold_total_seconds``.
    """
    if not diagnostics:
        return 0
    try:
        from proxy.rate_limiter import get_rate_limiter

        limiter = get_rate_limiter()
    except Exception:  # pragma: no cover - defensive: limiter always importable
        return 0

    rollovers: list[float] = []
    for attempt in diagnostics:
        if not isinstance(attempt, dict):
            continue
        if attempt.get("status") not in _BUDGET_SKIP_STATUSES:
            continue
        entry_name = str(attempt.get("provider") or "")
        if not entry_name:
            continue
        # ``effective_limit`` is the per-window cap actually applied to this
        # request (``limit_rpm - reserve`` for a new session, ``limit_rpm``
        # for an affinity session); fall back to the entry's own limit.
        cap = 0
        for key in ("effective_limit", "limit_rpm"):
            try:
                cap = int(attempt.get(key) or 0)
            except (TypeError, ValueError):
                cap = 0
            if cap > 0:
                break
        if cap <= 0:
            continue
        try:
            seconds = limiter.seconds_until_capacity(
                entry_name, cap, RATE_LIMIT_WINDOW_SECONDS
            )
        except Exception:  # pragma: no cover - defensive: limiter is sync/cheap
            continue
        if seconds > 0:
            rollovers.append(seconds)

    if not rollovers:
        return 0
    return int(math.ceil(min(rollovers)))


# Client-facing exhaustion retry-timer cap (LP-0MV0MM5R60025XZE). The honest
# ``_compute_retry_after`` value can be hours away (the next ``available_times``
# window edge or a pending usage-limit reset). That is truthful, but parking a
# client for up to ~6 h for capacity that routinely returns sooner wastes time.
# The advertised wait (JSON ``retry_after`` + ``Retry-After`` header) is therefore
# bounded; the true reset remains visible in ``diagnostics`` /
# ``unavailable_providers`` for operators. Configurable via
# ``server.max_retry_after_seconds``; a missing, malformed or non-positive value
# falls back to the default so the cap can never be accidentally disabled.
_DEFAULT_MAX_RETRY_AFTER_SECONDS = 3600


def _max_retry_after_seconds(config: dict | None) -> int:
    """Return the client-facing exhaustion retry-timer cap in seconds.

    Reads ``max_retry_after_seconds`` from config, supporting both the
    production nested form (``server.max_retry_after_seconds``) and a flat
    key for backward compatibility with unit tests — matching
    ``_get_cooldown_seconds``. Returns
    :data:`_DEFAULT_MAX_RETRY_AFTER_SECONDS` (3600 s) when the key is absent
    or its value is not a positive number; a malformed value never disables
    the cap (LP-0MV0MM5R60025XZE AC4).
    """
    default = _DEFAULT_MAX_RETRY_AFTER_SECONDS
    if not isinstance(config, dict):
        return default
    raw = config.get("max_retry_after_seconds")
    if raw is None:
        server_cfg = config.get("server")
        if isinstance(server_cfg, dict):
            raw = server_cfg.get("max_retry_after_seconds")
    if isinstance(raw, bool):
        return default
    try:
        seconds = float(raw)
    except (ValueError, TypeError):
        return default
    if seconds <= 0:
        return default
    return int(seconds)


#: Reasons for which no amount of waiting can restore local service: the
#: cause is a property of the *request* (a prompt permanently over the flat
#: cold-prefill token cap, over the deadline token capacity, or one that cannot
#: fit a KV slot), so a timer would only invite futile retries — the
#: 2026-10-25 incident answered such a request with ``Retry-After: 1`` and the
#: client backed off seven times before reporting the 429 as terminal
#: (LP-0MVNTT4X8009IO2X AC1).
NOT_TIME_RETRYABLE_REFUSAL_REASONS = frozenset(
    {"prefill_budget_exceeded", "context_too_large", "prefill_eta_exceeds_capacity"}
)

#: Remedy advertised for a refusal waiting cannot fix.
_COMPACTION_GUIDANCE = (
    "Do not retry: waiting cannot make this request fit. Compact the session "
    "history (the refusal carries new_tokens/budget_tokens so the target size "
    "is explicit) and resend, or send X-Local-Preference: remote-ok to "
    "allow a remote fallback."
)

#: Remedy advertised for a refusal whose cause is a bounded wait.
_RETRY_GUIDANCE = (
    "Retry after the advertised delay (retry_at carries the same instant as an "
    "RFC 3339 UTC timestamp), reduce the prompt size (compact the session) so "
    "the prefill fits the local wait budget, or route the request to a remote "
    "provider."
)


@dataclass(frozen=True)
class RefusalRetryTiming:
    """The retry story of one local-admission refusal.

    ``retryable`` answers *whether* retrying can help; ``retry_after`` /
    ``retry_at`` answer *when* — and are both ``None`` when it cannot
    (LP-0MVNTT4X8009IO2X AC1/AC2).
    """

    retryable: bool
    retry_after: int | None = None
    retry_at: str | None = None


def _retry_at_isoformat(seconds: int) -> str:
    """Absolute instant *seconds* from now, RFC 3339 UTC.

    Clients acting on ``Retry-After`` are forced to trust their own clock;
    ``retry_at`` lets a scheduler compare against the proxy's (AC2).
    """
    return (datetime.now(UTC) + timedelta(seconds=int(seconds))).isoformat()


def _refusal_retry_timing(
    reason: str | None,
    *,
    eta_prefill_seconds: float | None = None,
    budget_seconds: float | None = None,
    projected_wait_seconds: float | None = None,
    advertised_retry_after: int | float | None = None,
    config: dict | None = None,
) -> RefusalRetryTiming:
    """Single reason→timing decision for every local-admission refusal.

    Both refusal builders (``_build_local_admission_reject_response`` and
    ``_build_local_only_refusal_response``) resolve their retry story here, so
    a reason can never ship with a different timer on the two paths
    (LP-0MVNTT4X8009IO2X AC1/AC2):

    - ``prefill_budget_exceeded`` / ``context_too_large`` → **not**
      time-retryable: no ``Retry-After``, no ``retry_at`` (AC1).
    - ETA/occupancy reasons → ``ceil(projected_wait - budget)``, at least 1 s
      and capped by ``server.max_retry_after_seconds``, plus ``retry_at``
      (AC2). The *projected wait* (own prefill plus the occupied gate ahead of
      it) is the wait the client actually faces, so it is preferred over the
      own-prefill ETA when the guard measured it.
    - *advertised_retry_after* lets a caller that already resolved a real
      expiry (a cooldown/lease/queue-expiry remainder) own the number; the
      1 s floor and the cap still apply (AC3).

    Unknown reasons keep the historical ETA-derived behaviour, so a new
    reason cannot silently lose its timer.
    """
    label = str(reason or "eta_exceeds_budget")
    if label in NOT_TIME_RETRYABLE_REFUSAL_REASONS:
        return RefusalRetryTiming(retryable=False)

    maximum = _max_retry_after_seconds(config)
    if advertised_retry_after is not None:
        try:
            seconds = int(advertised_retry_after)
        except (TypeError, ValueError):
            pass
        else:
            bounded = max(1, min(maximum, seconds))
            return RefusalRetryTiming(
                retryable=True,
                retry_after=bounded,
                retry_at=_retry_at_isoformat(bounded),
            )

    from proxy.prefill_eta import suggested_retry_after_seconds

    wait = (
        projected_wait_seconds
        if projected_wait_seconds is not None
        else eta_prefill_seconds
    )
    seconds = suggested_retry_after_seconds(wait, budget_seconds, maximum=maximum)
    return RefusalRetryTiming(
        retryable=True,
        retry_after=seconds,
        retry_at=_retry_at_isoformat(seconds),
    )


def _refusal_suggested_action(timing: RefusalRetryTiming) -> str:
    """Remedy matching the refusal's retry story (AC1/AC2)."""
    return _RETRY_GUIDANCE if timing.retryable else _COMPACTION_GUIDANCE


def _quarantined_providers(model_config: dict) -> list[dict[str, Any]]:
    """Return provider entries quarantined by a pending usage-limit reset.

    Usage-limit quarantine (``_usage_reset_at``, keyed by
    ``_usage_limit_account_key``) does not populate the cooldown map
    (``_provider_unavailable_until``), so it was previously invisible to
    exhaustion diagnostics. This helper exposes it with the remaining reset
    seconds and the true reason (quarantine before window/cooldown),
    (LP-0MU56ZFVD001LP0H).

    Each entry contains ``name``, ``type``, ``account``, ``window`` (the quota
    window that produced the quarantine, or ``"unknown"`` for
    message/header/legacy entries — LP-0MVPAE77Z002VGIA), ``reset_in`` (whole
    seconds) and ``reset_at`` (ISO-8601 UTC). Entries sharing a quarantined
    account are each returned; expired entries are pruned by
    ``_usage_reset_remaining``.
    """
    result: list[dict[str, Any]] = []
    for p in model_config.get("providers") or []:
        if not isinstance(p, dict):
            continue
        account = _usage_limit_account_key(p)
        remaining = _usage_reset_remaining(account)
        if remaining <= 0:
            continue
        result.append({
            "name": p.get("name", "unknown"),
            "type": p.get("type", "remote"),
            "account": account,
            "window": _usage_reset_window.get(account, "unknown"),
            "reset_in": int(remaining),
            "reset_at": datetime.fromtimestamp(
                _usage_reset_at[account], tz=UTC
            ).isoformat(),
        })
    return result


def _record_quarantine_attempts(
    attempts: list[dict[str, Any]], model_config: dict
) -> list[dict[str, Any]]:
    """Append ``usage_limit_reset`` diagnostics for quarantined providers.

    Called before window-skip diagnostics so a provider that is both
    quarantined and outside its window is represented once, as a quota reset
    (quarantine takes precedence over the window reason). Returns the
    quarantined entries for callers that want to log them
    (LP-0MU56ZFVD001LP0H).
    """
    quarantined = _quarantined_providers(model_config)
    for q in quarantined:
        _record_attempt(
            attempts,
            provider=q["name"],
            type=q["type"],
            status="usage_limit_reset",
            window=q["window"],
            reset_in=q["reset_in"],
            reset_at=q["reset_at"],
        )
    return quarantined


def _providers_outside_window(
    model_config: dict, config: dict | None = None
) -> list[dict[str, str]]:
    """Return ``{name, type}`` pairs for providers whose ``available_times``
    window excludes the current UTC time.

    Used to record ``outside_time_window`` diagnostics when a fallback chain is
    exhausted. Providers actually attempted this request cannot be outside
    their window (they were selected), so this set is (absent quarantine)
    exactly the providers skipped solely due to time windows. A provider that
    is also usage-limit quarantined is excluded: quarantine is the true reason
    and is reported once as ``usage_limit_reset`` by
    ``_record_quarantine_attempts`` (LP-0MU56ZFVD001LP0H).

    A surged entry (:func:`_provider_in_allowed_window`) is not restricted, so
    it is never reported as a window skip (LP-0MVF7KJN2000ASE8).
    """
    result: list[dict[str, str]] = []
    for p in model_config.get("providers") or []:
        if not isinstance(p, dict):
            continue
        if _provider_in_allowed_window(p, config):
            continue
        if _usage_reset_remaining(_usage_limit_account_key(p)) > 0:
            continue  # quarantine takes precedence over the window reason
        result.append({
            "name": p.get("name", "unknown"),
            "type": p.get("type", "remote"),
        })
    return result


def format_available_times(provider_cfg: dict) -> str:
    """Format a provider's ``available_times`` for display.

    Returns a human-readable string of ``"HH:MM-HH:MM"`` windows in config
    order with a ``(UTC)`` suffix, or ``"Always"`` when the provider is
    unrestricted (no ``available_times`` or all entries malformed).
    """
    windows = _parse_available_times(provider_cfg)
    if windows is None:
        return "Always"
    parts = []
    for start_min, end_min in windows:
        sh, sm = divmod(start_min, 60)
        eh, em = divmod(end_min, 60)
        parts.append(f"{sh:02d}:{sm:02d}-{eh:02d}:{em:02d}")
    return ", ".join(parts) + " (UTC)"


def format_budget_status(provider_cfg: dict) -> str:
    """Format a provider entry's remaining request budget for display.

    Returns ``"budget 7/10 per 60s"`` for an entry with ``rate_limit_rpm``
    (remaining/limit within the current rolling window), or an empty string
    when the entry is not budget-gated (LP-0MVDQ1GMO00801PL). Used by the
    provider diagnostics table so operators can see how much free-tier
    capacity is left instead of inferring it from skip logs.
    """
    try:
        rpm = int(provider_cfg.get("rate_limit_rpm", 0) or 0)
    except (TypeError, ValueError):
        return ""
    if rpm <= 0:
        return ""
    from proxy.rate_limiter import get_rate_limiter

    remaining = get_rate_limiter().remaining(
        str(provider_cfg.get("name") or ""), rpm, RATE_LIMIT_WINDOW_SECONDS
    )
    return f"budget {remaining}/{rpm} per {RATE_LIMIT_WINDOW_SECONDS}s"


def format_active_status(provider_cfg: dict, now_utc: datetime | None = None) -> str:
    """Format a provider's active status for display.

    Returns ``"Active"`` when the provider is within its allowed window (or
    unrestricted), ``"Inactive"`` otherwise. Uses the same UTC window
    semantics as routing (start-inclusive, end-exclusive, overnight wrap).
    """
    if _is_within_allowed_window(provider_cfg, now_utc=now_utc):
        return "Active"
    return "Inactive"


def _parse_retry_after(response: Response) -> float | None:
    """Parse Retry-After header from a response.

    Supports both integer seconds and HTTP-date formats.

    Returns:
        Number of seconds to wait, or ``None`` if no Retry-After header.
    """
    retry_after = response.headers.get("Retry-After")
    if not retry_after:
        return None
    # Try integer seconds first
    try:
        return float(retry_after)
    except ValueError:
        pass
    # Try HTTP-date format
    try:
        dt = parsedate_to_datetime(retry_after)
        now = time.time()
        dt_ts = dt.timestamp()
        if dt_ts > now:
            return dt_ts - now
        return 0.0
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Upstream x-ratelimit-* header support (LP-0MVBHDNLB007ALLJ)
#
# Some gateways (notably MunitoAI) answer HTTP 429 with custom
# ``x-ratelimit-*`` headers instead of the standard ``Retry-After``.  Those
# headers carry the upstream's own reset timing, so honouring them yields a
# truthful cooldown instead of a blind exponential-backoff guess that keeps
# probing an endpoint which is guaranteed to reject for the whole window.
#
# Support is opt-in: either a provider entry sets
# ``respect_ratelimit_headers: true`` or the behaviour is enabled globally
# under ``server.respect_ratelimit_headers``.  When neither is set the new
# code paths are never reached and every existing provider behaves exactly as
# before (backward compatibility).
# ---------------------------------------------------------------------------

# (label, reset header, remaining header) for each rate-limit dimension an
# upstream may report.  The label is only used in diagnostics.
_RATELIMIT_RESET_HEADERS: tuple[tuple[str, str, str], ...] = (
    ("requests", "x-ratelimit-reset-requests", "x-ratelimit-remaining-requests"),
    ("tokens", "x-ratelimit-reset-tokens", "x-ratelimit-remaining-tokens"),
    (
        "input_tokens",
        "x-ratelimit-reset-input-tokens",
        "x-ratelimit-remaining-input-tokens",
    ),
    (
        "output_tokens",
        "x-ratelimit-reset-output-tokens",
        "x-ratelimit-remaining-output-tokens",
    ),
)

# One ``<number><unit>`` segment.  ``ms`` is matched before ``m`` so the
# millisecond suffix is not misread as minutes.
_RATELIMIT_DURATION_SEGMENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h|d)")

_RATELIMIT_UNIT_SECONDS: dict[str, float] = {
    "ms": 0.001,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
}

# Extra seconds added on top of the upstream reset so a cooldown never expires
# exactly at the boundary the upstream reported (clock skew / queueing).
_RATELIMIT_COOLDOWN_MARGIN_SECONDS = 2.0


def _parse_ratelimit_duration(value: Any) -> float | None:
    """Parse a single ``x-ratelimit-reset-*`` value into seconds.

    Accepts a bare number (seconds), or one or more concatenated
    ``<number><unit>`` segments such as ``52s``, ``1m``, ``1h30m`` or
    ``250ms``.  Returns ``None`` for a missing, empty or unparseable value so
    the caller falls back to the existing backoff untouched.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    # Bare number -> seconds (the Retry-After convention).
    try:
        return float(text)
    except ValueError:
        pass
    total = 0.0
    position = 0
    matched = False
    for match in _RATELIMIT_DURATION_SEGMENT_RE.finditer(text):
        # Reject gaps between segments (e.g. ``1x2s``) so a malformed header
        # is not partially honoured.
        if text[position:match.start()].strip():
            return None
        total += float(match.group(1)) * _RATELIMIT_UNIT_SECONDS[match.group(2)]
        position = match.end()
        matched = True
    if not matched or text[position:].strip():
        return None
    return total


def _ratelimit_over_limit(headers) -> bool:
    """Return ``True`` when the upstream flags the account as over-limit.

    MunitoAI sends ``x-ratelimit-over-limit: yes`` alongside the reset headers.
    Parsing it keeps the flag available for diagnostics and lets callers
    distinguish a rate-limited 429 from an unrelated error.
    """
    value = headers.get("x-ratelimit-over-limit") if headers is not None else None
    if value is None:
        return False
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "on"}


def _parse_ratelimit_reset_seconds(headers) -> float | None:
    """Return the longest most-relevant ``x-ratelimit-reset-*`` duration.

    Preference order:

    1. When one or more dimensions report ``x-ratelimit-remaining-*`` at or
       below zero, use the longest reset among those exhausted dimensions —
       that is the wait the upstream actually demands before the next request
       can succeed.
    2. Otherwise use the longest parseable reset across all dimensions (a 429
       with reset headers is evidence of *a* limit, so the most conservative
       reported reset is honoured).

    Returns ``None`` when no dimension carries a parseable reset, preserving
    the caller's existing exponential-backoff behaviour.
    """
    if headers is None:
        return None
    exhausted: list[float] = []
    all_resets: list[float] = []
    for _label, reset_header, remaining_header in _RATELIMIT_RESET_HEADERS:
        reset = _parse_ratelimit_duration(headers.get(reset_header))
        if reset is None:
            continue
        all_resets.append(reset)
        remaining = _parse_ratelimit_duration(headers.get(remaining_header))
        if remaining is not None and remaining <= 0:
            exhausted.append(reset)
    if exhausted:
        return max(exhausted)
    if all_resets:
        return max(all_resets)
    return None


def _coerce_optional_bool(value: Any) -> bool:
    """Coerce a config value to a bool, tolerating YAML/env string forms."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _get_respect_ratelimit_headers(
    config: dict | None, provider_cfg: dict | None = None
) -> bool:
    """Return whether ``x-ratelimit-*`` headers should drive 429 cooldowns.

    The per-provider entry flag takes precedence over the global
    ``server.respect_ratelimit_headers`` setting (a flat top-level key is also
    accepted for unit-test convenience).  Defaults to ``False`` so existing
    providers are unaffected (LP-0MVBHDNLB007ALLJ AC6).
    """
    if isinstance(provider_cfg, dict):
        value = provider_cfg.get("respect_ratelimit_headers")
        if value is not None:
            return _coerce_optional_bool(value)
    if isinstance(config, dict):
        value = config.get("respect_ratelimit_headers")
        if value is not None:
            return _coerce_optional_bool(value)
        server_cfg = config.get("server")
        if isinstance(server_cfg, dict):
            value = server_cfg.get("respect_ratelimit_headers")
            if value is not None:
                return _coerce_optional_bool(value)
    return False


# ---------------------------------------------------------------------------
# Per-provider ``use_balance`` opt-in (LP-0MW46PAU4006SK7Z)
#
# An OpenCode Go account may be configured in the console to fall over onto
# prepaid credit once its monthly plan window is spent. The quota gate needs
# to know which accounts are allowed to do that, so ``use_balance`` is a
# per-entry ``true|false`` flag with a **false** default: entries that omit it
# behave exactly as before. Only a real YAML boolean is honoured (fail safe):
# a malformed value (e.g. ``"yes"``, ``2``, a mapping) is coerced to ``false``
# and logged **once** with a WARN naming the entry — it never raises at load.
# The flag is meaningful only for quota-managed (``opencode-*``) entries;
# elsewhere it is read faithfully but ignored (with a one-time debug note).
# ---------------------------------------------------------------------------

#: Entry-name -> already-warned dedupe so a malformed ``use_balance`` is
#: logged exactly once per entry instead of on every routed request.
_USE_BALANCE_MALFORMED_WARNED: set[str] = set()

#: Entry-name -> already-noted dedupe for the "ignored outside quota-managed
#: entries" debug note (same per-entry-once discipline as the WARN path).
_USE_BALANCE_NON_QUOTA_NOTED: set[str] = set()


def _warn_malformed_use_balance(provider_cfg: dict) -> None:
    """Log one WARN for a malformed ``use_balance``, deduplicated per entry."""
    name = provider_cfg.get("name", "<unnamed>")
    if name in _USE_BALANCE_MALFORMED_WARNED:
        return
    _USE_BALANCE_MALFORMED_WARNED.add(name)
    raw = provider_cfg.get("use_balance")
    logger.warning(
        "use_balance on provider entry %r is not a boolean (got %r); "
        "treating it as false — only true/false are honoured",
        name,
        raw,
    )


def get_use_balance(provider_cfg: dict) -> bool:
    """Return the per-provider ``use_balance`` opt-in (default ``False``).

    Only a real YAML boolean is honoured (fail safe, LP-0MW46PAU4006SK7Z
    AC2/AC3): an omitted key, an explicit ``null`` or any non-boolean value
    resolves to ``False``. A *declared but malformed* value additionally logs
    one WARN naming the entry (deduplicated) and never raises, so a
    misconfiguration is visible without changing routing.

    The flag is meaningful only for quota-managed (``opencode-*``) entries
    (the scope this child introduces); when set on any other entry its value
    is still returned faithfully but a one-time DEBUG note records that the
    flag is ignored there.
    """
    if not isinstance(provider_cfg, dict):
        return False
    raw = provider_cfg.get("use_balance")
    if raw is None:
        return False
    if not isinstance(raw, bool):
        _warn_malformed_use_balance(provider_cfg)
        return False
    if not quota_state.is_quota_provider(provider_cfg):
        name = provider_cfg.get("name", "<unnamed>")
        if name not in _USE_BALANCE_NON_QUOTA_NOTED:
            _USE_BALANCE_NON_QUOTA_NOTED.add(name)
            logger.debug(
                "use_balance=%r on provider entry %r is ignored: the flag is "
                "only meaningful for quota-managed (opencode-*) entries",
                raw,
                name,
            )
    return raw


def validate_use_balance_config(config: dict) -> list[str]:
    """Scan every provider entry's ``use_balance``; WARN once per malformed value.

    Non-raising by design (LP-0MW46PAU4006SK7Z AC3/AC5): a malformed value is
    coerced to ``False`` by :func:`get_use_balance`, so this hook only
    surfaces the misconfiguration as one WARN per entry at load time — never a
    startup failure. Returns an empty problem list (consistent with the
    validator convention, nothing here ever blocks a load).
    """
    if not isinstance(config, dict):
        return []
    models = config.get("models")
    if not isinstance(models, dict):
        return []
    for model_cfg in models.values():
        if not isinstance(model_cfg, dict):
            continue
        providers = model_cfg.get("providers")
        if not isinstance(providers, list):
            continue
        for entry in providers:
            if not isinstance(entry, dict):
                continue
            raw = entry.get("use_balance")
            if raw is not None and not isinstance(raw, bool):
                # Shares the runtime dedupe, so load + reads never double-WARN.
                _warn_malformed_use_balance(entry)
    return []


def _get_ratelimit_cooldown_margin_seconds(config: dict | None) -> float:
    """Read the safety margin added to a header-derived cooldown.

    Supports both the nested production form
    (``server.ratelimit_cooldown_margin_seconds``) and a flat key for unit
    tests.  Defaults to :data:`_RATELIMIT_COOLDOWN_MARGIN_SECONDS`; a missing,
    malformed or negative value falls back to the default.
    """
    default = _RATELIMIT_COOLDOWN_MARGIN_SECONDS
    if not isinstance(config, dict):
        return default
    raw = config.get("ratelimit_cooldown_margin_seconds")
    if raw is None:
        server_cfg = config.get("server")
        if isinstance(server_cfg, dict):
            raw = server_cfg.get("ratelimit_cooldown_margin_seconds")
    if raw is None or isinstance(raw, bool):
        return default
    try:
        margin = float(raw)
    except (TypeError, ValueError):
        return default
    if margin < 0:
        return default
    return margin


def _apply_ratelimit_account_quarantine(
    response: Response,
    body_text: str,
    provider_cfg: dict,
    ratelimit_reset: float | None,
) -> float | None:
    """Quarantine the failing API-key ACCOUNT for an upstream reset window.

    A quota 429 (a per-account rate-limit error — ``rate_limit_error`` /
    ``rate_limit_exceeded`` / ``insufficient_quota`` /
    ``free_daily_limit_exceeded`` — or an explicit
    ``x-ratelimit-over-limit`` flag) that also carries a parseable
    ``x-ratelimit-reset-*`` duration is evidence the upstream will not serve
    that ACCOUNT until the reported reset. The ENTRY-level cooldown applied by
    :func:`_handle_http_error_with_cooldown` (reset + the 2 s
    ``_RATELIMIT_COOLDOWN_MARGIN_SECONDS``) is only in-memory for that entry;
    recording the reset as an explicit ACCOUNT quarantine here makes the wait
    survive the request, feeds :func:`_compute_retry_after` and the chain-hold,
    and is persisted to ``provider-state.json`` (LP-0MVFA1VRT007T9HT).

    Note: a daily free-limit 429 (``insufficient_quota`` with an absolute reset
    instant) never reaches here — it takes the usage-limit reset path earlier
    in the fallback cycle, so the daily window always wins over the rolling
    ``x-ratelimit-*`` window (LP-0MVT8SAZE00570J5).

    The quarantine is keyed on :func:`_usage_limit_account_key`
    (``api_key_env@endpoint:model``), so a paid sibling on the same gateway
    with an independent quota is never poisoned. ``explicit=True`` keeps it
    exempt from the guessed-quarantine 24 h cap and the self-healing probe.

    Returns the applied quarantine duration (parsed reset plus the existing
    2-minute :data:`_USAGE_LIMIT_RESET_MARGIN_SECONDS`) when a quarantine was
    recorded, otherwise ``None`` (the caller then keeps the pre-existing
    behaviour untouched).
    """
    if ratelimit_reset is None:
        return None
    if int(getattr(response, "status_code", 0) or 0) != 429:
        return None
    if not (
        _is_account_rate_limit_error(response, body_text)
        or _ratelimit_over_limit(response.headers)
    ):
        return None
    quarantine_seconds = ratelimit_reset + _USAGE_LIMIT_RESET_MARGIN_SECONDS
    _set_usage_limit_quarantine(
        _usage_limit_account_key(provider_cfg),
        _UsageLimitReset(quarantine_seconds, True, "x-ratelimit-headers"),
    )
    return quarantine_seconds


def _get_cooldown_seconds(config: dict) -> float:
    """Read ``provider_cooldown_seconds`` from config, supporting both flat and nested formats.

    Checks ``config["provider_cooldown_seconds"]`` (flat) first for backward
    compatibility with unit tests, then falls back to
    ``config["server"]["provider_cooldown_seconds"]`` (nested) for production
    configs loaded from ``config.yaml``.  Defaults to 60.
    """
    val = config.get("provider_cooldown_seconds")
    if val is None:
        val = config.get("server", {}).get("provider_cooldown_seconds", 60)
    return float(val)


def _get_empty_response_max_cooldown_seconds(config: dict) -> float:
    """Read ``empty_response_max_cooldown_seconds`` from config.

    Checks ``config[\"empty_response_max_cooldown_seconds\"]`` (flat) first
    for backward compatibility with unit tests, then falls back to
    ``config[\"server\"][\"empty_response_max_cooldown_seconds\"]`` (nested)
    for production configs.  Defaults to 10.
    """
    val = config.get("empty_response_max_cooldown_seconds")
    if val is None:
        val = config.get("server", {}).get(
            "empty_response_max_cooldown_seconds",
            _EMPTY_RESPONSE_MAX_COOLDOWN_SECONDS,
        )
    return float(val)


def _get_sibling_fallback_threshold(config: dict) -> int:
    """Read the sibling-fallback failure threshold from config.

    After this many consecutive ``empty_response`` or ``stall_after_content``
    failures on the same provider, the provider is marked unavailable for an
    extended cooldown (``sibling_fallback_cooldown_seconds``) so the retry
    cycle permanently skips it and tries siblings.

    Supports both nested (``server.sibling_fallback_*``) and flat keys.
    Defaults: threshold=2.
    """
    server_cfg = config.get("server", {}) if isinstance(config, dict) else {}
    val = server_cfg.get("sibling_fallback_threshold")
    if val is None:
        val = config.get("sibling_fallback_threshold", _DEFAULT_SIBLING_FALLBACK_THRESHOLD)
    try:
        return max(1, int(val or _DEFAULT_SIBLING_FALLBACK_THRESHOLD))
    except (ValueError, TypeError):
        return _DEFAULT_SIBLING_FALLBACK_THRESHOLD


def _get_sibling_fallback_cooldown_seconds(config: dict) -> float:
    """Read the sibling-fallback extended cooldown from config.

    Applied when the consecutive-failure threshold is exceeded.
    Supports both nested (``server.sibling_fallback_cooldown_seconds``)
    and flat keys. Defaults to 600 (10 minutes).
    """
    server_cfg = config.get("server", {}) if isinstance(config, dict) else {}
    val = server_cfg.get("sibling_fallback_cooldown_seconds")
    if val is None:
        val = config.get(
            "sibling_fallback_cooldown_seconds",
            _DEFAULT_SIBLING_FALLBACK_COOLDOWN_SECONDS,
        )
    try:
        return max(60.0, float(val or _DEFAULT_SIBLING_FALLBACK_COOLDOWN_SECONDS))
    except (ValueError, TypeError):
        return _DEFAULT_SIBLING_FALLBACK_COOLDOWN_SECONDS


def _get_sibling_fallback_window_seconds(config: dict) -> int:
    """Read the sibling-fallback streak window from config.

    If a provider has no failures for longer than this window, the
    consecutive-failure streak resets.
    Supports both nested (``server.sibling_fallback_window_seconds``)
    and flat keys. Defaults to 600 (10 minutes).
    """
    server_cfg = config.get("server", {}) if isinstance(config, dict) else {}
    val = server_cfg.get("sibling_fallback_window_seconds")
    if val is None:
        val = config.get(
            "sibling_fallback_window_seconds",
            _DEFAULT_SIBLING_FALLBACK_WINDOW_SECONDS,
        )
    try:
        return max(60, int(val or _DEFAULT_SIBLING_FALLBACK_WINDOW_SECONDS))
    except (ValueError, TypeError):
        return _DEFAULT_SIBLING_FALLBACK_WINDOW_SECONDS


def _record_sibling_failure(
    provider_name: str,
    config: dict,
    brand: str | None = None,
    domain_key: str | None = None,
    provider_type: str | None = None,
) -> bool:
    """Record a consecutive empty_response/stall failure for *provider_name*.

    Increments the streak counter. If the streak exceeds the configured
    threshold within the sliding window, marks the provider unavailable
    for an extended cooldown and returns ``True``.  On any other case
    returns ``False``.

    The streak resets when a successful response occurs (via
    ``_reset_sibling_failure_count()``) or when the window expires
    without failures.

    When *domain_key* is provided (the entry's model-scoped failure domain,
    e.g. ``https://opencode.ai/zen/go:deepseek-v4-flash``), the extended
    cooldown is applied to the entry name AND that domain. ``_entry_cooldown_key``
    checks the domain of every entry, so quarantining the MODEL-scoped domain
    blocks same-model same-gateway siblings without over-quarantining other
    upstream models on the same gateway (LP-0MTVMB8DW0067H9A AC4).

    When *brand* is provided and no *domain_key* is available (entries with no
    endpoint/model), the extended cooldown is applied to BOTH the entry name
    and the brand (legacy behavior, LP-0MTPMF03P0046MFG).

    Args:
        provider_name: Provider entry name (e.g. ``"opencode-go"``).
        config: Server configuration (to read threshold/window).
        brand: Optional provider brand (``provider_cfg.get("provider")``)
            shared by same-gateway sibling entries.
        domain_key: Optional model-scoped failure-domain key
            (``_failure_domain_key(provider_cfg)``). When present, it is
            quarantined instead of *brand* so other models on the same
            gateway stay eligible (LP-0MTVMB8DW0067H9A AC4).
        provider_type: Optional provider type (``"local"`` / ``"remote"``).
            ``"local"`` exempts the provider from the sibling-fallback
            breaker entirely (no streak increment, no quarantine); ``None``
            and ``"remote"`` both keep the remote behaviour so existing
            callers are unchanged (LP-0MUNTOGLB005LUKY AC1/AC2).

    Returns:
        ``True`` if the extended cooldown threshold was exceeded.
    """
    # AC4 (LP-0MUNTOGLB005LUKY): local providers are exempt from the
    # sibling-fallback circuit breaker.  The 600s quarantine was designed
    # for remote siblings sharing a dead gateway — it has no meaning for
    # a local entry (no sibling keys), and when it fires it removes the
    # only healthy local capacity, forcing requests onto exhausted remote
    # providers.  Local providers keep their existing normal handling:
    # empty_response_max_cooldown_seconds cap (10s), slot-exhaustion
    # retry, no-progress watchdog, and dispatch lease.
    if provider_type == "local":
        return False

    now = time.monotonic()
    window = _get_sibling_fallback_window_seconds(config)

    # Get or initialize the streak count
    count = _sibling_failure_count.get(provider_name, 0)

    # Initialize streak start if this is the first failure
    if provider_name not in _sibling_failure_streak_start:
        _sibling_failure_streak_start[provider_name] = now

    # Check if the previous streak has expired (no failures for > window)
    streak_start = _sibling_failure_streak_start.get(provider_name, 0)
    if now - streak_start > window:
        # Streak expired — start fresh
        count = 0
        _sibling_failure_streak_start[provider_name] = now

    # Increment the count
    count += 1
    _sibling_failure_count[provider_name] = count

    # Check against threshold
    threshold = _get_sibling_fallback_threshold(config)
    if count >= threshold:
        cooldown = _get_sibling_fallback_cooldown_seconds(config)
        mark_provider_unavailable(provider_name, cooldown)
        # Also quarantine the shared failure domain so same-model siblings are
        # not retried via other API keys. Prefer the MODEL-scoped domain
        # (``endpoint:model``) over the whole brand so healthy models on the
        # same gateway are not over-quarantined (LP-0MTVMB8DW0067H9A AC4).
        # Entries without an endpoint/model fall back to the brand (legacy
        # behavior, LP-0MTPMF03P0046MFG).
        quarantine_key = domain_key or brand
        if quarantine_key and str(quarantine_key) != provider_name:
            mark_provider_unavailable(str(quarantine_key), cooldown)
        logger.warning(
            "Sibling-fallback circuit breaker triggered: "
            "provider=%s brand=%s consecutive_failures=%d "
            "threshold=%d extended_cooldown=%ds",
            provider_name,
            brand or provider_name,
            count,
            threshold,
            cooldown,
        )
        return True

    return False


def _reset_sibling_failure_count(provider_name: str) -> None:
    """Reset the consecutive sibling-failure count for a provider on success.

    Removes both the count and streak start from their dicts so that
    the next failure starts a fresh streak.

    Args:
        provider_name: Provider entry name.
    """
    _sibling_failure_count.pop(provider_name, None)
    _sibling_failure_streak_start.pop(provider_name, None)


def _chain_hold_enabled(config: dict) -> bool:
    """Return True when the chain-hold feature is explicitly configured.

    The feature is enabled when either ``chain_hold_seconds`` or
    ``chain_hold_max_cycles`` is present (flat or ``server.*``). Production
    config.yaml ships both (300s / 3 cycles). When neither is present the
    fallback chain runs single-pass with no hold — exactly the legacy
    behavior — so existing unit tests that pass minimal config dicts are
    unaffected.
    """
    server_cfg = config.get("server", {}) if isinstance(config, dict) else {}
    return (
        "chain_hold_seconds" in config
        or "chain_hold_seconds" in server_cfg
        or "chain_hold_max_cycles" in config
        or "chain_hold_max_cycles" in server_cfg
    )


def _get_chain_hold_seconds(config: dict) -> float:
    """Read ``chain_hold_seconds`` from config (flat or ``server.*``).

    Supports the same flat-first / nested-fallback pattern as
    ``_get_cooldown_seconds`` for production configs loaded from
    ``config.yaml``. Defaults to 300 (LP-0MSH94Z7K007VKC9 AC1/AC5).
    """
    val = config.get("chain_hold_seconds")
    if val is None:
        val = config.get("server", {}).get("chain_hold_seconds", 300)
    try:
        return max(0.0, float(val or 0))
    except (ValueError, TypeError):
        return 300.0


def _get_chain_hold_max_cycles(config: dict) -> int:
    """Read ``chain_hold_max_cycles`` from config (flat or ``server.*``).

    0 = infinite (keep holding/retrying until the client disconnects).
    Defaults to 3 (LP-0MSH94Z7K007VKC9 AC2/AC5).
    """
    val = config.get("chain_hold_max_cycles")
    if val is None:
        val = config.get("server", {}).get("chain_hold_max_cycles", 3)
    try:
        return max(0, int(val or 0))
    except (ValueError, TypeError):
        return 3


# Cumulative chain-hold budget across all cycles (see
# ``_get_chain_hold_total_seconds``): strictly below the client's 900 s
# queue-timeout deadline so an exhausted chain can never hold a request to
# (or past) the client limit.
_CHAIN_HOLD_TOTAL_DEFAULT = 720.0


def _get_chain_hold_total_seconds(config: dict) -> float:
    """Read ``chain_hold_total_seconds`` from config (flat or ``server.*``).

    Cumulative wall-clock budget for ALL chain-hold waits across cycles
    (streaming + non-streaming). ``chain_hold_seconds * chain_hold_max_cycles``
    can otherwise reach exactly the client's 900-second queue-timeout deadline
    (300 s x 3 = 900 s) — the AC1 gap from the LP-0MU1S617L002Q9PR audit. The
    default 720 s leaves a 180 s margin below that deadline so the proxy always
    responds before the client gives up. 0 disables the cap (legacy
    cycle-bounded behaviour).
    """
    val = config.get("chain_hold_total_seconds")
    if val is None:
        val = config.get("server", {}).get(
            "chain_hold_total_seconds", _CHAIN_HOLD_TOTAL_DEFAULT
        )
    try:
        return max(0.0, float(val or 0))
    except (ValueError, TypeError):
        return _CHAIN_HOLD_TOTAL_DEFAULT


def validate_priority_config(config: dict) -> list[str]:
    """Validate the per-provider priority labels (LP-0MVGPZWY0001JD1D AC5).

    Priority-chain membership lives on each provider entry as a ``priorities``
    list (``[low, medium, high]``, ``[medium, high]``, …); the model's priority
    chain is a filter over its own ``providers`` list. This validator enforces
    the shapes that keep that filter honest:

    - ``priority_routes`` is **removed** — a model that still declares it is
      rejected with a migration message naming ``priorities`` (a stale overlay
      must fail loudly instead of silently losing its routing).
    - ``priorities`` must be a non-empty **list** of known priority names
      (``low``/``medium``/``high``), with no duplicates. A scalar, a mapping or
      an empty list is ambiguous about membership and is rejected.
    - **Model-level opt-in (fail closed):** if any provider of a model declares
      ``priorities``, every provider of that model must declare it. A silent
      default for an unlabelled entry is exactly the leak this design removes.
    - Every priority must be served by at least one provider of a labelled
      model (Q6 option (a): reject at load rather than silently widening to the
      full ``providers`` list — the paid tiers — inside the cheap window).

    Models that declare no ``priorities`` anywhere stay unlabelled: every
    provider remains eligible for every priority (the documented legacy
    default used by ``embed`` / ``private``).

    Returns a list of human-readable problem descriptions (empty when the
    priority configuration is consistent).
    """
    problems: list[str] = []
    if not isinstance(config, dict):
        return problems
    models = config.get("models")
    if not isinstance(models, dict):
        return problems

    for model_name, model_cfg in models.items():
        if not isinstance(model_cfg, dict):
            continue
        if "priority_routes" in model_cfg:
            problems.append(
                f"model {str(model_name)!r}: 'priority_routes' was removed; "
                "declare 'priorities' on each provider entry instead "
                "(e.g. priorities: [low, medium, high])"
            )
        providers = model_cfg.get("providers")
        if not isinstance(providers, list):
            continue
        entries = [p for p in providers if isinstance(p, dict)]
        labelled = [p for p in entries if "priorities" in p]
        if not labelled:
            continue

        for entry in entries:
            name = entry.get("name", "<unnamed>")
            where = f"model {str(model_name)!r} provider {str(name)!r}"
            if "priorities" not in entry:
                problems.append(
                    f"{where}: declares no 'priorities' but other providers of "
                    "the model do — a labelled model must label every provider "
                    "(no implicit default)"
                )
                continue
            raw = entry.get("priorities")
            if not isinstance(raw, list):
                problems.append(
                    f"{where}: 'priorities' must be a list of "
                    f"{'/'.join(VALID_PRIORITIES)} (got {type(raw).__name__} "
                    f"{raw!r})"
                )
                continue
            if not raw:
                problems.append(
                    f"{where}: 'priorities' is empty — a provider must serve at "
                    "least one priority, otherwise it can never be routed to"
                )
                continue
            seen: list[str] = []
            for value in raw:
                label = str(value).strip().lower() if isinstance(value, str) else None
                if label not in VALID_PRIORITIES:
                    problems.append(
                        f"{where}: unknown priority {value!r} in 'priorities' "
                        f"(valid: {'/'.join(VALID_PRIORITIES)})"
                    )
                    continue
                if label in seen:
                    problems.append(
                        f"{where}: duplicate priority {label!r} in 'priorities'"
                    )
                    continue
                seen.append(label)

        for priority in VALID_PRIORITIES:
            served = any(
                isinstance(p.get("priorities"), list)
                and priority in [str(v).strip().lower() for v in p["priorities"]]
                for p in labelled
            )
            if not served:
                problems.append(
                    f"model {str(model_name)!r}: no provider serves priority "
                    f"{priority!r} — a labelled model must cover every priority "
                    "(an empty chain is never widened to the full provider list)"
                )

    return problems


def validate_chain_hold_config(config: dict) -> list[str]:
    """Validate the chain-hold configuration (LP-0MSH94Z7K007VKC9 AC5).

    Checks that ``chain_hold_seconds`` and ``chain_hold_max_cycles`` (flat or
    ``server.*``) are non-negative numbers when present, and flags the
    pathological combination of a zero hold interval with an unlimited cycle
    count (an unbounded busy-retry loop).

    ``chain_hold_total_seconds`` (LP-0MV6BR3HI00957PF) must be a non-negative
    number and, when non-zero, must sit strictly below the client's 900-second
    queue-timeout deadline — a budget at or above 900 s recreates the exact
    race the bound exists to prevent.

    Returns a list of human-readable problem descriptions (empty when the
    config is consistent).
    """
    problems: list[str] = []
    server_cfg = config.get("server", {}) if isinstance(config, dict) else {}

    seconds = config.get("chain_hold_seconds")
    if seconds is None:
        seconds = server_cfg.get("chain_hold_seconds")
    if seconds is not None:
        try:
            if float(seconds) < 0:
                problems.append(
                    f"server.chain_hold_seconds must be >= 0 (got {seconds!r})"
                )
        except (ValueError, TypeError):
            problems.append(
                f"server.chain_hold_seconds must be a number (got {seconds!r})"
            )

    max_cycles = config.get("chain_hold_max_cycles")
    if max_cycles is None:
        max_cycles = server_cfg.get("chain_hold_max_cycles")
    if max_cycles is not None:
        try:
            if int(max_cycles) < 0:
                problems.append(
                    f"server.chain_hold_max_cycles must be >= 0 (got {max_cycles!r})"
                )
        except (ValueError, TypeError):
            problems.append(
                f"server.chain_hold_max_cycles must be an integer (got {max_cycles!r})"
            )

    total = config.get("chain_hold_total_seconds")
    if total is None:
        total = server_cfg.get("chain_hold_total_seconds")
    if total is not None:
        try:
            total_f = float(total)
            if total_f < 0:
                problems.append(
                    f"server.chain_hold_total_seconds must be >= 0 (got {total!r})"
                )
            elif total_f > 0 and total_f >= 900:
                problems.append(
                    "server.chain_hold_total_seconds must be strictly below "
                    f"the client's 900 s queue-timeout deadline (got {total!r})"
                )
        except (ValueError, TypeError):
            problems.append(
                f"server.chain_hold_total_seconds must be a number (got {total!r})"
            )

    # Unbounded busy-retry: zero hold interval with unlimited cycles.
    try:
        seconds_f = float(seconds) if seconds is not None else None
        cycles_i = int(max_cycles) if max_cycles is not None else None
        if seconds_f is not None and cycles_i is not None and seconds_f == 0 and cycles_i == 0:
            problems.append(
                "server.chain_hold_seconds=0 with server.chain_hold_max_cycles=0 "
                "(infinite) creates an unbounded retry loop; set a positive hold "
                "interval or a finite cycle bound"
            )
    except (ValueError, TypeError):
        pass

    return problems


def _get_local_slot_retry_attempts(config: dict) -> int:
    """Read local slot-exhaustion retry attempts from config.

    Supports flat key (tests) and nested server key (runtime).
    """
    val = config.get("local_slot_exhaustion_retry_attempts")
    if val is None:
        val = config.get("server", {}).get("local_slot_exhaustion_retry_attempts", 0)
    try:
        return max(0, int(val or 0))
    except Exception:
        return 0


def _get_local_slot_retry_delay_seconds(config: dict) -> float:
    """Read local slot-exhaustion retry delay (seconds) from config."""
    val = config.get("local_slot_exhaustion_retry_delay_seconds")
    if val is None:
        val = config.get("server", {}).get("local_slot_exhaustion_retry_delay_seconds", 0.2)
    try:
        return max(0.0, float(val or 0.0))
    except Exception:
        return 0.2


def _get_slot_unavailable_retry_after(config: dict) -> float:
    """Read the short cooldown for slot-exhaustion (slot busy), default 5s.

    Distinct from provider_cooldown_seconds: a busy slot frees quickly (when
    the in-flight request finishes), so we use a short cooldown so the next
    request can retry local soon instead of waiting the full provider cooldown.
    """
    val = config.get("slot_unavailable_retry_after")
    if val is None:
        val = config.get("server", {}).get("slot_unavailable_retry_after", 5)
    try:
        return max(1.0, float(val or 5))
    except Exception:
        return 5.0


def _is_streaming_response(response: Response) -> bool:
    """Return True when response is a StreamingResponse (body is a generator).

    Such responses cannot be inspected for emptiness and should be treated as
    success when their status is 2xx.
    """
    return isinstance(response, StreamingResponse)


def _response_body_text(response: Response) -> str:
    """Best-effort extraction of text body for diagnostics/classification."""
    try:
        if hasattr(response, 'content'):
            b = response.content
        elif hasattr(response, 'body'):
            b = response.body
        else:
            b = None
        if b:
            return b.decode('utf-8', errors='replace') if isinstance(b, (bytes, bytearray)) else str(b)
    except Exception:
        return ""
    return ""


def _add_provider_header(response: Response, provider_name: str) -> Response:
    """Add X-Provider header to a response.

    Uses set (not append) to prevent duplicate headers on fallback responses.
    """
    response.headers["X-Provider"] = provider_name
    return response


def _resolve_display_provider_name(provider_cfg: dict) -> str | None:
    """Resolve the human-readable provider component used in X-Resolved-Model.

    Priority: ``display_name`` (opt-in tier-aware label, e.g. ``MunitoAI
    Free`` / ``OpenCode Go 3``) -> ``provider`` (actual provider brand name)
    -> ``name`` (provider entry name). The ``display_name`` field lets
    operators distinguish provider tiers (free vs paid; same-brand accounts
    such as the OpenCode Go tiers -- LP-0MVCQ36QV009QX8K, LP-0MVDUW7OB006UT62)
    that share a brand + model, without touching failure-domain, cooldown,
    or usage-limit keys (which key on endpoint, model, api_key_env, brand
    and entry name upstream of this display string).
    """
    return (
        provider_cfg.get("display_name")
        or provider_cfg.get("provider")
        or provider_cfg.get("name")
    )


def _build_resolved_model_value(provider_cfg: dict) -> str | None:
    """Build the X-Resolved-Model header value from a provider config.

    Returns ``<provider-name>/<model-id>`` or ``None`` if the config
    doesn't have the required fields.

    For local providers, uses ``llama_model`` as the model ID.
    For remote providers, uses ``model`` (upstream model ID).

    The provider name is resolved by ``_resolve_display_provider_name()``:
    ``display_name`` first (opt-in tier-aware label, e.g. ``MunitoAI Free``),
    then the ``provider`` field (actual provider brand name), falling back
    to ``name`` (provider entry name) for backward compatibility.  A warning
    is logged when a remote provider entry lacks the ``provider`` field.
    """
    provider_name = _resolve_display_provider_name(provider_cfg)
    if not provider_name:
        return None
    model_id = provider_cfg.get("llama_model") or provider_cfg.get("model")
    if not model_id:
        return None
    # Warn when a remote provider entry is missing the ``provider`` field
    if not provider_cfg.get("provider") and provider_cfg.get("type") == "remote":
        logger.warning(
            "Remote provider entry %r is missing the 'provider' field; "
            "X-Resolved-Model header will use 'name' (%r) instead of the "
            "actual provider brand name. Add 'provider: <brand>' to the "
            "provider config to fix this.",
            provider_cfg.get("name"),
            provider_name,
        )
    return f"{provider_name}/{model_id}"


def _add_resolved_model_header(response: Response, provider_cfg: dict) -> Response:
    """Add X-Resolved-Model header to a response based on provider config.

    Sets the header using ``_build_resolved_model_value()``. Overwrites
    any existing value so the fallback's resolved provider takes priority.
    """
    value = _build_resolved_model_value(provider_cfg)
    if value:
        response.headers["X-Resolved-Model"] = value
    return response


def _is_reasoning_content_roundtrip_error(response: Response) -> bool:
    """True when a response is the upstream thinking-mode reasoning_content 400.

    Remote thinking-mode providers (Console opencode.ai/zen, Console Go
    opencode.ai/zen/go, api.deepseek.com) reject multi-turn requests with this
    HTTP 400 when any assistant message lacks the ``reasoning_content`` field
    (LP-0MSGU3JNU0092AFQ). The message appears both wrapped by the Console
    gateway ("Error from provider (Console Go): Upstream request failed:
    [invalid_request_error] The `reasoning_content` ...") and verbatim from
    api.deepseek.com. Match on the invariant substring rather than the exact
    body so both variants are caught.
    """
    try:
        if int(getattr(response, "status_code", 0) or 0) != 400:
            return False
    except Exception:
        return False
    body_l = _response_body_text(response).lower()
    return (
        "reasoning_content" in body_l
        and "must be passed back" in body_l
        and "thinking mode" in body_l
    )


def _build_reasoning_content_roundtrip_error() -> Response:
    """Build the synthetic error returned instead of the raw upstream 400.

    AC3 (LP-0MSGU3JNU0092AFQ): when the reasoning_content round-trip 400 still
    occurs after the sanitizer repaired the payload (edge case) and all
    fallback providers are exhausted, the proxy must not surface the raw
    upstream body to the client. This synthetic 400 carries the cause and
    remediation guidance instead.
    """
    payload = {
        "error": {
            "type": "proxy_error",
            "code": "reasoning_content_roundtrip",
            "message": (
                "Upstream thinking-mode provider rejected the request: an "
                "assistant message in the conversation history is missing "
                "`reasoning_content`. The proxy has repaired the payload; if "
                "this error persists, the conversation history cannot be "
                "replayed to the thinking-mode provider."
            ),
            "suggested_action": (
                "Retry the request. If it persists, compact the conversation "
                "history or start a new session."
            ),
        }
    }
    return Response(
        content=json.dumps(payload).encode("utf-8"),
        status_code=400,
        media_type="application/json",
    )


# Stable machine-readable exhaustion codes (LP-0MU56ZM0K005F69G). Clients must
# discriminate on ``code`` (never on the human-readable ``error``/``detail``
# prose); the existing ``error`` text is retained for older clients.
EXHAUSTION_CODE_ALL = "all_exhausted"
EXHAUSTION_CODE_TIME_WINDOW = "outside_time_window"
EXHAUSTION_CODE_SLOTS = "all_slots_exhausted"
EXHAUSTION_CODE_LOCAL_ADMISSION = "local_admission_reject"
#: The whole chain is blocked by known-until scheduling gates (scheduled
#: ``available_times`` windows, usage-limit resets, quota quarantines), so the
#: client is told *when* it reopens rather than receiving the opaque
#: ``all_exhausted`` 503 it used to retry every minute for hours
#: (LP-0MVWC9CZH004OZYN AC4). Additive: the retained prose ``error`` stays
#: ``All providers exhausted`` for older clients.
EXHAUSTION_CODE_TIME_WINDOW_BLOCKED = "no_provider_available_in_window"


def _build_local_admission_reject_response(
    attempt: dict[str, Any], config: dict | None = None
) -> Response:
    """Retryable response for a request the prefill-ETA guard refused.

    The guard refuses local admission *immediately* when the projected prefill
    cannot finish inside the caller's wait budget, and the request normally
    falls through to a remote provider. When the rest of the chain is
    exhausted as well, the client gets this distinguishable 429 instead of the
    generic exhaustion body (LP-0MVGDUV5E005UWBQ AC3).

    The retry story is reason-aware and shared with
    ``_build_local_only_refusal_response`` via
    :func:`_refusal_retry_timing` (LP-0MVNTT4X8009IO2X AC1/AC2): ETA/occupancy
    reasons carry ``Retry-After`` (how much longer than the caller's budget the
    projected wait is) plus ``retry_at``, while a request that waiting cannot
    heal (``prefill_budget_exceeded``) carries **no** ``Retry-After`` and says
    so with ``retryable: false`` and compaction guidance. The admission token
    evidence is always attached so a client can size the compaction.
    """
    attempt = attempt or {}
    eta = float(attempt.get("eta_prefill_seconds") or 0.0)
    budget = float(attempt.get("budget_seconds") or 0.0)
    projected = attempt.get("projected_wait_seconds")
    reason = str(attempt.get("reason") or "eta_exceeds_budget")
    new_tokens = _admission_token_evidence(attempt, "new_tokens")
    budget_tokens = _admission_token_evidence(attempt, "budget_tokens")
    timing = _refusal_retry_timing(
        reason,
        eta_prefill_seconds=eta,
        budget_seconds=budget,
        projected_wait_seconds=(
            float(projected) if projected is not None else None
        ),
        advertised_retry_after=attempt.get("retry_after_s"),
        config=config,
    )
    payload: dict[str, Any] = {
        "error": "All providers exhausted",
        "code": EXHAUSTION_CODE_LOCAL_ADMISSION,
        "detail": (
            "local admission refused: projected prefill exceeds the wait budget "
            "and no remote provider is available"
        ),
        "reason": reason,
        "eta_prefill_seconds": eta,
        "budget_seconds": budget,
        "retryable": timing.retryable,
        "retry_after": timing.retry_after,
        "suggested_action": _refusal_suggested_action(timing),
    }
    if timing.retry_at is not None:
        payload["retry_at"] = timing.retry_at
    if projected is not None:
        payload["projected_wait_seconds"] = float(projected)
    if new_tokens is not None:
        payload["new_tokens"] = new_tokens
    if budget_tokens is not None:
        payload["budget_tokens"] = budget_tokens
    try:
        payload["diagnostics"] = [attempt]
    except Exception:
        pass
    headers = {
        "Cache-Control": "no-store",
        "X-Local-Admission": "reject",
        "X-Local-Admission-Eta": f"{eta:.1f}",
        "X-Local-Admission-Budget": f"{budget:.1f}",
        # LP-0MVIKPCSG002B0NL AC6: the refusal is a routing outcome, not a
        # remote serve — say so on the response itself.
        "X-Local-Route": "refused",
        "X-Local-Fallback-Reason": reason,
    }
    headers.update(_refusal_timing_headers(timing, new_tokens, budget_tokens))
    return Response(
        content=json.dumps(payload).encode("utf-8"),
        status_code=429,
        media_type="application/json",
        headers=headers,
    )


def _slot_exhaustion_retry_after_seconds(config: dict | None) -> int:
    """Truthful retry delay for the all-slots-exhausted refusal.

    A busy slot frees when its in-flight request finishes, so the measured
    remaining service owed by live prefill occupants
    (:func:`_local_occupant_prefill_seconds`) is the honest wait whenever one
    is observable. The probe is pool-wide because the builder is not
    endpoint-scoped: an occupant on another local backend can only make the
    hint longer, never shorter, and a measured wait may be pessimistic but
    must never be optimistic. With no measurement (a decoding occupant, an
    idle-leased slot, or an observability gap — the probe is fail-open and
    returns ``0``) the configured ``server.slot_unavailable_retry_after``
    (default ``5``, the knob the router-level slot ``503`` already advertises)
    is the best available hint, so the two slot surfaces cannot disagree about
    the order of magnitude. The value is rounded **up**, never down. The 1 s
    floor and the ``server.max_retry_after_seconds`` cap are applied by
    :func:`_refusal_retry_timing`, never re-derived here
    (LP-0MVUXY1CL005KWCC AC2).
    """
    measured = 0.0
    try:
        measured = float(_local_occupant_prefill_seconds() or 0.0)
    except Exception:  # pragma: no cover - the probe is already fail-open
        measured = 0.0
    if measured > 0.0:
        return max(1, int(math.ceil(measured)))
    fallback = _get_slot_unavailable_retry_after(
        config if isinstance(config, dict) else {}
    )
    return max(1, int(math.ceil(fallback)))


def _build_exhausted_response(all_local_slot_exhaustion: bool = False, total_slots: int = 0, unavailable_providers: dict | None = None, diagnostics: list[dict[str, Any]] | None = None, model_config: dict | None = None, config: dict | None = None, earliest_retry_after: int | None = None) -> Response:
    """Build the response when all providers are exhausted.

    Args:
        all_local_slot_exhaustion: If ``True``, all providers exhausted due to
                                   slot exhaustion (returns HTTP 429).
                                   Otherwise, returns HTTP 503 with JSON body.
        total_slots: Total number of slots across local providers (used only
                     for the slot-exhaustion 429 body).
        unavailable_providers: Optional mapping of provider -> remaining cooldown seconds
                               to include in the 503 JSON payload for diagnostics.
        diagnostics: Optional list of per-provider attempt diagnostics (order-preserving)
        model_config: Optional model config (used to derive window-edge waits).
        config: Optional server config; its ``max_retry_after_seconds`` bounds
                the advertised wait (LP-0MV0MM5R60025XZE).
        earliest_retry_after: Optional override for the advertised wait, used
                when the chain is provably dead and the honest answer is the
                EARLIEST known reset rather than the maximum candidate
                (LP-0MW0KZR7A003UFQK AC1). The
                ``max_retry_after_seconds`` cap still applies.

    The JSON body carries a stable ``code`` (``all_exhausted`` or
    ``all_slots_exhausted``) so clients can classify exhaustion without relying
    on the ``error`` prose, whose meaning is preserved for older clients
    (LP-0MU56ZM0K005F69G).

    A request refused by the prefill-ETA admission guard
    (LP-0MVGDUV5E005UWBQ) that then finds no remote provider yields a
    retryable 429 carrying ``Retry-After`` plus the ETA guidance headers
    instead of the generic exhaustion body, so the refusal is actionable.

    The slot-exhaustion branch carries retry timing as well
    (LP-0MVUXY1CL005KWCC): ``Retry-After`` == body ``retry_after``, plus
    ``retry_at`` and ``retryable: true``, derived from the measured remaining
    occupant service or ``server.slot_unavailable_retry_after``.
    ``proxy/tests/test_admission_refusal_retry_contract.py`` pins the builder
    contract for every client-facing admission refusal.

    Verified end-to-end by ``proxy/tests/test_overnight_exhaustion_e2e.py``
    (LP-0MV728XBH00546FB): ``Retry-After`` / ``retry_after`` are identical,
    the stable ``code`` discriminator is present, the advertisement cap is
    applied, and the hold is bounded by the real ``retry_after``.
    """
    if all_local_slot_exhaustion:
        # total_slots may be 0 if unknown; still format per acceptance criteria.
        # JSON keeps the machine-readable ``code`` alongside the retained prose.
        #
        # Retry timing (LP-0MVUXY1CL005KWCC): the last timer-free admission
        # refusal now answers *when* to retry, using the same vocabulary as the
        # other refusals — ``Retry-After`` equal to the body ``retry_after``,
        # plus ``retry_at`` (RFC 3339 UTC) and ``retryable``. The delay is the
        # measured remaining occupant service, else
        # ``server.slot_unavailable_retry_after``; the shared
        # :func:`_refusal_retry_timing` helper owns the 1 s floor and the
        # ``server.max_retry_after_seconds`` cap so there is no second timer
        # formula.
        timing = _refusal_retry_timing(
            EXHAUSTION_CODE_SLOTS,
            advertised_retry_after=_slot_exhaustion_retry_after_seconds(config),
            config=config,
        )
        slot_payload: dict[str, Any] = {
            "error": "All providers exhausted",
            "code": EXHAUSTION_CODE_SLOTS,
            "message": f"Model server busy: 0/{int(total_slots)} slots available. Retry later.",
            "retryable": timing.retryable,
            "retry_after": timing.retry_after,
        }
        if timing.retry_at is not None:
            slot_payload["retry_at"] = timing.retry_at
        slot_headers: dict[str, str] = {"Cache-Control": "no-store"}
        slot_headers.update(_refusal_timing_headers(timing, None, None))
        return Response(
            content=json.dumps(slot_payload).encode("utf-8"),
            status_code=429,
            media_type="application/json",
            headers=slot_headers,
        )

    admission_reject = _local_admission_reject_payload(diagnostics)
    if admission_reject is not None:
        return _build_local_admission_reject_response(admission_reject, config)

    if earliest_retry_after is not None and earliest_retry_after > 0:
        retry_after = int(earliest_retry_after)
    else:
        retry_after = _compute_retry_after(
            unavailable_providers, model_config=model_config, config=config
        )
    if retry_after <= 0:
        # Budget-skip-only exhaustion (LP-0MVF0N9SA0071LWM): a free-tier
        # rolling-window skip records no cooldown and no usage-limit reset, so
        # ``_compute_retry_after`` has no candidate and would advertise 0.
        # Derive the wait from the window rollover instead, otherwise the
        # chain-hold treats the exhaustion as instant recovery and replays
        # every cycle inside the still-full window.
        retry_after = _budget_window_retry_after(diagnostics)
    client_retry_after = min(retry_after, _max_retry_after_seconds(config))
    payload: dict[str, Any] = {
        "error": "All providers exhausted",
        "code": EXHAUSTION_CODE_ALL,
        "retry_after": client_retry_after,
    }
    if unavailable_providers:
        # Attach diagnostic info about which providers are in cooldown
        try:
            payload["unavailable_providers"] = unavailable_providers
        except Exception:
            pass

    if diagnostics:
        try:
            # Include a sanitized diagnostics list to aid troubleshooting
            payload["diagnostics"] = diagnostics
        except Exception:
            pass

    return Response(
        content=json.dumps(payload).encode("utf-8"),
        status_code=503,
        media_type="application/json",
        headers={"Retry-After": str(client_retry_after)},
    )


def _build_time_window_exhausted_response(
    attempts: list[dict[str, Any]],
    unavailable: dict[str, int],
    any_provider_tried: bool,
    model_config: dict | None = None,
    config: dict | None = None,
    earliest_retry_after: int | None = None,
) -> Response | None:
    """Return a distinguishable 503 when every provider was skipped solely due
    to its configured ``available_times`` window.

    The distinguishable response is used only when time windows are the *only*
    reason nothing could be used: no provider was actually tried (no errors, no
    cooldown recorded this request), no provider is currently in cooldown, and
    every recorded skip is an ``outside_time_window`` skip. A usage-limit
    quarantine, a local/compaction skip, an error or any other non-window
    reason means the window is not the sole cause (LP-0MU56ZFII004L7OO).
    Otherwise ``None`` is returned and the caller falls through to the generic
    exhausted response (whose diagnostics still expose any
    ``outside_time_window`` skips).

    The ``outside_time_window`` variant is verified end-to-end by
    ``proxy/tests/test_overnight_exhaustion_e2e.py`` (LP-0MV728XBH00546FB):
    truthful ``retry_after`` + matching header, capped advertisement, and the
    stable ``code`` discriminator.
    """
    if any_provider_tried or unavailable:
        return None
    # Sole-cause check (LP-0MU56ZFII004L7OO): require at least one window skip
    # AND that every recorded attempt is a window skip. A single
    # ``usage_limit_reset`` / local-skip / error diagnostic means the window is
    # not the only blocker and the generic exhausted response must be used.
    if not attempts or any(
        a.get("status") != "outside_time_window" for a in attempts
    ):
        return None
    # Defensive completeness check: when the chain is known, every provider
    # must have been window-skipped. A provider skipped for an unrecorded
    # reason (e.g. a router-level local/compaction skip) must not yield the
    # window-specific message either.
    if model_config is not None:
        window_names = {
            a.get("provider") for a in attempts
            if a.get("status") == "outside_time_window"
        }
        for p in (model_config.get("providers") or []):
            if isinstance(p, dict) and p.get("name") not in window_names:
                return None

    if earliest_retry_after is not None and earliest_retry_after > 0:
        retry_after = int(earliest_retry_after)
    else:
        retry_after = _compute_retry_after(
            unavailable, model_config=model_config, config=config
        )
    client_retry_after = min(retry_after, _max_retry_after_seconds(config))
    payload: dict[str, Any] = {
        "error": "All providers exhausted",
        "code": EXHAUSTION_CODE_TIME_WINDOW,
        "detail": "no provider is available during the current scheduled time window",
        "retry_after": client_retry_after,
    }
    if attempts:
        try:
            payload["diagnostics"] = attempts
        except Exception:
            pass
    return Response(
        content=json.dumps(payload).encode("utf-8"),
        status_code=503,
        media_type="application/json",
        headers={"Retry-After": str(client_retry_after)},
    )


def _is_connection_error(exc: Exception) -> bool:
    """Check if an exception is a connection-related error."""
    return isinstance(exc, (
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
        httpx.WriteTimeout,
        httpx.TimeoutException,
        httpx.RemoteProtocolError,
        httpx.NetworkError,
    ))


# Connection-ESTABLISHMENT failures poison the whole gateway: the TCP/TLS
# connection could not be made (DNS resolution, refused connection, connect
# timeout) or the wire protocol failed before a usable HTTP exchange.
# ``ReadTimeout``/``WriteTimeout`` are deliberately excluded: they can occur
# after the connection is established and may be specific to the upstream
# model, so they stay model-scoped (LP-0MTVMB8DW0067H9A).
_GATEWAY_LEVEL_ERROR_TYPES: tuple[type[Exception], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.RemoteProtocolError,
)


def _is_gateway_level_error(exc: Exception) -> bool:
    """Return True when *exc* indicates the gateway itself is unreachable.

    A ``True`` result means failure-domain exclusion must use the
    endpoint-wide scope (``_gateway_domain_key``): every provider entry
    sharing the endpoint is skipped for the rest of the request, regardless
    of upstream model (LP-0MTVMB8DW0067H9A AC1).

    ``ConnectError`` covers DNS resolution failures and refused connections;
    ``ConnectTimeout`` covers TCP/TLS connect timeouts; ``RemoteProtocolError``
    covers malformed/closes-before-response wire failures. ``ReadTimeout`` is
    intentionally NOT included — it is ambiguous (connect vs post-connect) and
    is treated as request-level/model-scoped (AC2).
    """
    return isinstance(exc, _GATEWAY_LEVEL_ERROR_TYPES)


def _is_http_error_status(status_code: int) -> bool:
    """Check if an HTTP status code indicates a provider failure."""
    return status_code >= 400


# Lazy import to avoid circular dependency
# NOTE: We do NOT cache the result so that tests can patch
# proxy.proxy_remote.proxy_to_remote between calls.


def _get_proxy_to_remote():
    """Lazily import proxy_to_remote.

    Uses ``proxy.server`` as the source so that any monkeypatches
    applied to the server module (e.g. in tests) are picked up.
    """
    from proxy.server import proxy_to_remote
    return proxy_to_remote


def _get_proxy_to_local():
    """Lazily import proxy_to_local.
    Select the best available implementation:
    - If `proxy.server.proxy_to_local` has been monkeypatched (differs from
      the router implementation), prefer that so server-level patches are used.
    - Otherwise, prefer `proxy.router.proxy_to_local` when available (so tests
      that patch the router are respected).
    - Fallback to whichever one is importable.
    """
    try:
        import proxy.router as _router
    except Exception:
        _router = None

    try:
        import proxy.server as _server
    except Exception:
        _server = None

    # If both router and server provide proxy_to_local, try to detect which
    # one has been monkeypatched by tests.  Prefer the implementation that
    # appears to come from outside the package (i.e., its __module__ is not
    # the original module name), otherwise prefer router by default.
    router_fn = getattr(_router, 'proxy_to_local', None) if _router is not None else None
    server_fn = getattr(_server, 'proxy_to_local', None) if _server is not None else None

    if router_fn is not None and server_fn is None:
        return router_fn
    if server_fn is not None and router_fn is None:
        return server_fn

    if router_fn is not None and server_fn is not None:
        router_modname = getattr(router_fn, '__module__', '')
        server_modname = getattr(server_fn, '__module__', '')
        # If router function appears to be patched (not from proxy.router), prefer it
        if not router_modname.startswith('proxy.router') and server_modname.startswith('proxy.server'):
            return router_fn
        # If server function appears to be patched, prefer it
        if not server_modname.startswith('proxy.server') and router_modname.startswith('proxy.router'):
            return server_fn
        # Fallback: prefer router implementation
        return router_fn

    raise ImportError('No proxy_to_local implementation available')


def _local_concurrency_info(
    config: dict,
    endpoint: str | None = None,
    session_id: str | None = None,
    *,
    idle_reuse_admitted: bool = False,
) -> tuple:
    """Per-endpoint-aware wrapper around ``_get_local_concurrency_info``.

    Tests monkeypatch ``_get_local_concurrency_info`` with callables that only
    accept ``(config)``; passing the endpoint kwarg would break them. This
    helper inspects the callable signature and only forwards the kwargs the
    target accepts (LP-0MRPILSMW004T4H8).

    *session_id* (LP-0MW0VH2LB008JSKQ) lets the routing gate exclude the
    requesting session's own non-occupying record — its idle lease, and since
    LP-0MWNHBG7D002NH5S also its finished-but-not-yet-released record; it is
    forwarded only when the target accepts it, so ``(config)``-only and
    ``(config, endpoint=…)`` stubs used by existing tests keep working
    unchanged.

    *idle_reuse_admitted* (LP-0MXB3EO7T0073POF) is forwarded on the same terms:
    only when the target accepts it, so a stubbed counter never sees the reuse
    kwarg it does not understand.
    """
    fn = _get_local_concurrency_info
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        accepts_endpoint = "endpoint" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        accepts_session = "session_id" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        accepts_idle_reuse = "idle_reuse_admitted" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except Exception:
        accepts_endpoint = False
        accepts_session = False
        accepts_idle_reuse = False
    kwargs: dict = {}
    if accepts_endpoint and endpoint is not None:
        kwargs["endpoint"] = endpoint
    if accepts_session and session_id is not None:
        kwargs["session_id"] = session_id
    if accepts_idle_reuse and idle_reuse_admitted:
        kwargs["idle_reuse_admitted"] = True
    return fn(config, **kwargs)


def _dispatch_local(ptr_local, request, path, endpoint: str | None):
    """Dispatch to a local backend, passing the endpoint when supported.

    The endpoint argument was added for multi-backend support
    (LP-0MRPILSMW004T4H8). Legacy implementations / test mocks that accept
    only ``(request, path)`` keep working by falling back to the default
    endpoint resolution inside ``proxy_to_local``.
    """
    try:
        sig = inspect.signature(ptr_local)
        accepts_endpoint = "endpoint" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except Exception:
        accepts_endpoint = False
    if accepts_endpoint:
        return ptr_local(request, path, endpoint=endpoint)
    return ptr_local(request, path)


def _is_own_record_non_occupancy(
    key, record: dict, session_id: str | None
) -> bool:
    """True when *key* is the requesting session's own **non-occupying** record.

    LP-0MW0VH2LB008JSKQ: the routing concurrency gate and the dispatch-lease
    gate must agree about the requesting session's own record. The lease gate
    permits same-session re-acquisition (``own_has_lease`` in
    ``_try_acquire_local_dispatch``), so the 30 s no-preemption retention keeps
    a returning session's slot for it. Counting that same record as occupancy
    at routing time defeated the retention: a session coming back inside its
    own lease window was pushed remote while nothing was generating (measured
    2026-11-03: 15 of 82 ``local_concurrency_limit`` fall-throughs).

    LP-0MWNHBG7D002NH5S: the predicate is keyed on the record's **explicit
    streaming state**, not on ``active`` and not on a teardown timestamp. The
    record is the requester's own non-occupancy when it holds **no** streaming
    dispatch token, which covers both shapes that must not gate the returning
    session:

    - an **idle lease** — ``active: False`` (the LP-0MW0VH2LB008JSKQ case);
    - **finished-but-not-yet-released** — ``active: True`` with an empty
      ``streaming_dispatch_tokens`` set, i.e. the stream has emitted its
      terminal chunk
      (``router_helpers._mark_local_dispatch_stream_finished``) but
      ``request._cleanup_after_request`` has not released the credit yet. A
      sequential client's next turn lands inside that window (~145 ms measured
      against ~1.41 s of teardown latency) and used to be exiled with
      ``local_concurrency_limit``.

    While the own record holds **at least one** streaming dispatch token it is
    genuine in-flight work (a second concurrent request from the same session),
    so it keeps counting exactly as before.

    A record **without** a ``streaming_dispatch_tokens`` key predates the
    marker (legacy or hand-built record): :func:`_dispatch_streaming_tokens`
    reports ``None`` for it and the predicate falls back to the pre-change
    behaviour — only an ``active: False`` own record is excluded.

    ``session_id`` of ``None``/empty excludes nothing (AC3), and the predicate
    is a pure read (it never mutates the record, the registry or a counter).
    """
    if not session_id or not isinstance(record, dict):
        return False
    key_session = key[1] if isinstance(key, tuple) and len(key) == 2 else key
    if key_session != session_id:
        return False
    # Local import: ``router_helpers`` lazily imports the server to avoid a
    # cycle, so this module keeps its imports of it function-local. Only the
    # requester's own record reaches here, at most a couple per routing pass.
    from proxy.router_helpers import _dispatch_streaming_tokens

    streaming = _dispatch_streaming_tokens(record)
    if streaming is None:
        # Legacy record (no marker): keyed on ``active`` alone, as before.
        return not record.get("active")
    return not streaming


#: Backwards-compatible alias (LP-0MWNHBG7D002NH5S). The predicate used to be
#: called ``_is_own_idle_lease`` because it only recognised an ``active: False``
#: record; it now recognises any own record that is not streaming. Kept so
#: existing callers, guards and docs that name the old predicate keep working.
_is_own_idle_lease = _is_own_record_non_occupancy


#: Rollback key for verified-idle foreign-lease reuse (LP-0MXB3EO7T0073POF,
#: parent LP-0MX4UR1ET006Q4XF AC3). ``False`` restores the pre-change occupancy
#: semantics exactly: a foreign idle lease counts as occupancy again.
IDLE_LEASE_REUSE_CONFIG_KEY = "local_idle_lease_reuse_enabled"

#: Attribution event for the reuse verdict (additive to ``local_concurrency_limit``).
IDLE_LEASE_REUSE_EVENT = "routing_idle_lease_reuse"


def _local_idle_lease_reuse_enabled(config) -> bool:
    """Resolve the one-value rollback for verified-idle foreign-lease reuse.

    Shipped default is ``True`` (reuse enabled); an explicit ``false`` / ``0`` /
    ``off`` / ``no`` disables it and restores the pre-change occupancy semantics
    byte-for-byte. A missing or malformed value keeps the default, so a typo can
    never silently disable the reuse.
    """
    server_cfg = config.get("server", config) if isinstance(config, dict) else {}
    if not isinstance(server_cfg, dict):
        return True
    value = server_cfg.get(IDLE_LEASE_REUSE_CONFIG_KEY, True)
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "off", "no")
    return bool(value)


def _is_foreign_verified_idle_non_occupancy(
    key, record: dict, session_id: str | None
) -> bool:
    """True when *key* is a **foreign**, verified-idle dispatch lease.

    Generalises :func:`_is_own_record_non_occupancy` from the requester's own
    record to another session's lease (LP-0MXB3EO7T0073POF, parent
    LP-0MX4UR1ET006Q4XF AC3). A foreign lease is reusable **only** when its
    stream carries no in-flight dispatch token — ``active: False`` inside the
    no-preemption retention, or finished-but-not-yet-released (``active: True``
    with an empty ``streaming_dispatch_tokens`` set). A lease holding at least
    one streaming token is genuine in-flight work and is never a candidate.

    The requester's own record is deliberately excluded here: it is already
    handled by :func:`_is_own_record_non_occupancy`, which applies regardless of
    the reuse key (the LP-0MW0VH2LB008JSKQ behaviour). A legacy record without
    the ``streaming_dispatch_tokens`` marker cannot be verified idle, so it
    returns ``False`` and keeps the pre-change ``active``-only counting.

    Pure read: it never mutates the record, the registry or a counter.
    """
    if not session_id or not isinstance(record, dict):
        return False
    key_session = key[1] if isinstance(key, tuple) and len(key) == 2 else key
    if key_session == session_id:
        return False
    # Local import for the same cycle-avoidance reason as the own predicate.
    from proxy.router_helpers import _dispatch_streaming_tokens

    streaming = _dispatch_streaming_tokens(record)
    if streaming is None:
        return False
    return not streaming


def _get_local_concurrency_info(
    config: dict,
    endpoint: str | None = None,
    session_id: str | None = None,
    *,
    idle_reuse_admitted: bool = False,
) -> tuple:
    """Lazily import and return (current_generating_active, max_local) from config.

    Generating-only pool (LP-0MTH7JX82000YS5N): occupancy is measured as the
    number of sessions currently in the generating phase (first-byte onward).
    Prefill time does not count against session_slot_pool_size.

    When *endpoint* is provided (a full ``http://host:port`` URL), the active
    count is scoped to that specific llama-server instance via its
    per-endpoint dispatch records, so each server's slot pool is evaluated
    independently (LP-0MRPILSMW004T4H8). When it is None (legacy
    single-server mode), the global ``local_generating_queries`` counter is
    used.

    *session_id* is the requesting session. Its own **non-occupying** record is
    not occupancy (see :func:`_is_own_record_non_occupancy`), so a returning
    session keeps the slot its lease reserved — including the
    finished-but-not-yet-released window between a turn's terminal chunk and its
    teardown (LP-0MWNHBG7D002NH5S). ``None`` (anonymous/legacy callers, and the
    pool-description readers used by the status surface) excludes nothing and
    keeps today's count exactly (LP-0MW0VH2LB008JSKQ AC3).

    *idle_reuse_admitted* (LP-0MXB3EO7T0073POF) is set by the routing gate only
    after the shared prefill-ETA guard admitted the request onto a
    verified-idle **foreign** lease. With it ``True`` a foreign record whose
    ``streaming_dispatch_tokens`` list is empty is non-occupancy, exactly like
    the requester's own record; a record holding a token, a legacy record
    without the marker and an expired record keep the pre-change counting. The
    default ``False`` keeps every existing caller byte-for-byte, and the
    ``local_idle_lease_reuse_enabled`` key gates the whole behaviour.

    Returns the current generating-only count and the configured
    local concurrency limit.  Reads ``session_slot_pool_size`` (same value
    that controls ``--parallel`` in llama-server); the legacy
    ``local_max_concurrent_queries`` fallback was removed (LP-0MTCZ35X7009IZKE)
    and a missing value is caught at launch by
    ``validate_local_routing_config``.  Defaults to (0, 1) on error.

    """
    cur_active = 0
    max_local = 1
    reuse_enabled = idle_reuse_admitted and _local_idle_lease_reuse_enabled(config)
    try:
        import proxy.server as _srv
        if endpoint:
            # Per-endpoint active count: count active/unexpired per-endpoint
            # dispatch records for this endpoint.
            records = getattr(_srv, "local_dispatch_records", None)
            # The legacy single-server default URL (used when a ``type:
            # local`` provider declares no explicit endpoint). Plain-key
            # records (created by the pre-multi-backend code paths) occupy
            # this default server (LP-0MRPILSMW004T4H8 backward compat).
            try:
                _server_cfg = config.get("server", config) if isinstance(config, dict) else {}
                default_ep = "http://localhost:{}".format(
                    int(_server_cfg.get("llama_server_port", 8080) or 8080)
                )
            except (TypeError, ValueError):
                default_ep = "http://localhost:8080"
            if isinstance(records, dict):
                if endpoint == default_ep and not any(
                    isinstance(k, tuple) for k in records
                ):
                    # Pure legacy state (records keyed by plain session ids):
                    # the global generating counter is authoritative and must
                    # gate exactly as it did before multi-backend support.
                    try:
                        cur_active = max(0, int(getattr(_srv, 'local_generating_queries', 0) or 0))
                    except Exception:
                        cur_active = max(0, int(getattr(_srv, 'local_active_queries', 0) or 0))
                else:
                    now = time.monotonic()
                    for key, record in records.items():
                        if isinstance(key, tuple) and len(key) == 2 and key[0] == endpoint:
                            if _is_own_record_non_occupancy(key, record, session_id):
                                continue
                            if reuse_enabled and _is_foreign_verified_idle_non_occupancy(
                                key, record, session_id
                            ):
                                continue
                            if record.get("active") or record.get("expires_at", 0) > now:
                                cur_active += 1
                        elif not isinstance(key, tuple) and endpoint == default_ep:
                            # Legacy plain-key record occupies the default
                            # server's pool alongside tuple-keyed records.
                            if _is_own_record_non_occupancy(key, record, session_id):
                                continue
                            if reuse_enabled and _is_foreign_verified_idle_non_occupancy(
                                key, record, session_id
                            ):
                                continue
                            if record.get("active") or record.get("expires_at", 0) > now:
                                cur_active += 1
            else:
                try:
                    cur_active = max(0, int(getattr(_srv, 'local_generating_queries', 0) or 0))
                except Exception:
                    cur_active = max(0, int(getattr(_srv, 'local_active_queries', 0) or 0))
        else:
            try:
                cur_active = max(0, int(getattr(_srv, 'local_generating_queries', 0) or 0))
            except Exception:
                cur_active = max(0, int(getattr(_srv, 'local_active_queries', 0) or 0))

    except Exception:
        pass
    try:
        server_cfg = config.get("server", config)
        max_local = max(1, int(server_cfg.get("session_slot_pool_size", 1) or 1))
    except (ValueError, TypeError):
        pass
    return (cur_active, max_local)


# ---------------------------------------------------------------------------
# Snapshot sidecar measurement (LP-0MVK0E80C009HUQC)
# ---------------------------------------------------------------------------
# How much of the served prompt a saved slot snapshot can honestly claim as
# KV-resident. Derived here (next to the slot-pool accounting) because both
# the request-completion path and the eviction save path consume it, and the
# recorded prefix it reads lives in ``_last_prompt_prefix`` above.


def get_recorded_prompt_prefix(
    model_name: str | None, session_id: str | None
) -> tuple[int, list[str]] | None:
    """Return the recorded ``(prompt_tokens, fingerprints)`` for a session.

    ``None`` when this session has no measured local turn yet. Used by the slot
    eviction save path, which has no request body of its own: the recorded
    prefix is the only trustworthy token count describing what the slot holds
    (LP-0MVK0E80C009HUQC).
    """
    if not model_name or not session_id:
        return None
    record = _last_prompt_prefix.get((model_name, session_id))
    if record is None:
        return None
    try:
        tokens, fingerprints = record
        tokens = int(tokens or 0)
    except (TypeError, ValueError):
        return None
    if tokens <= 0 or not fingerprints:
        return None
    return tokens, list(fingerprints)


def sidecar_cached_tokens(
    model_name: str | None,
    session_id: str | None,
    messages: list | None,
    *,
    measured_prompt_tokens: int = 0,
    server_config: dict | None = None,
) -> int:
    """Token count to record in a slot-snapshot sidecar (``0`` = write none).

    The sidecar is written *after* the slot save, so ``cached_tokens`` is how
    much of the served prompt is now resident in the saved KV cache. Sources,
    in decreasing order of trustworthiness:

    1. the upstream usage block's ``prompt_tokens`` for *this* request
       (unchanged behaviour — a direct measurement);
    2. the recorded prompt prefix from a previous measured local turn, but
       only when its fingerprints prefix-match *messages* — that makes it a
       genuine lower bound for the saved KV rather than a stale guess;
    2b. with ``local_residency_sidecar_full_coverage_enabled`` on, the
       *uncapped* sidecar measurement (:func:`get_sidecar_prefix_measurement`)
       when the routing-credit prefix was corrected to zero by a measured
       divergence but the snapshot still holds the whole measured prompt;
    3. the router's own prompt estimate (``_estimate_prompt_tokens_for_routing``,
       the same tokenizer the routing decision uses, counting message text
       only — it ignores tool definitions and per-message overhead, so it
       under-counts and cannot inflate credit).

    ``0`` when no trustworthy count exists: the caller then writes no sidecar
    rather than inventing a measurement (AC5 risk note, LP-0MVK0E80C009HUQC).
    """
    try:
        measured = int(measured_prompt_tokens or 0)
    except (TypeError, ValueError):
        measured = 0
    if measured > 0:
        return measured
    try:
        from proxy.slot_cache_ratio import message_fingerprints, prefix_matches

        incoming = message_fingerprints(messages)
    except Exception:
        logger.debug("sidecar token resolution failed", exc_info=True)
        return 0
    if not incoming:
        return 0
    recorded = get_recorded_prompt_prefix(model_name, session_id)
    if recorded is not None:
        try:
            if prefix_matches(recorded[1], incoming):
                return recorded[0]
        except Exception:
            logger.debug("sidecar prefix check failed", exc_info=True)
    # 2b: a divergence correction can zero the *routing* prefix while the
    # saved KV still holds the whole measured prompt. The uncapped measurement
    # is a direct measurement, so it beats the estimate fallback; the key
    # restores the pre-change fallback (estimate only) byte-for-byte when off
    # (LP-0MXB3EIRL00627QL).
    try:
        from proxy.slot_cache_ratio import full_coverage_enabled

        if full_coverage_enabled(server_config):
            measurement = get_sidecar_prefix_measurement(model_name, session_id)
            if measurement is not None and prefix_matches(
                measurement[1], incoming
            ):
                return measurement[0]
    except Exception:
        logger.debug("sidecar measurement check failed", exc_info=True)
    try:
        estimate = _estimate_prompt_tokens_for_routing({"messages": messages})
        return max(0, int(estimate or 0))
    except Exception:
        logger.debug("sidecar prompt estimate failed", exc_info=True)
        return 0


def _local_slot_saturation(
    config: dict, max_local: int, endpoint: str | None = None
) -> str | None:
    """Which local occupancy gate is saturated, or None when a slot is free.

    LP-0MU498TWH008DBCI: the contention queue wake predicate must account for
    BOTH occupancy gates that ``_try_acquire_local_dispatch`` enforces:

    - ``"generating"`` — the generating-only pool is at capacity
      (LP-0MTH7JX82000YS5N).
    - ``"prefill"`` — the live prefill-in-flight count (markers backed by an
      ``active`` dispatch record) is at the prefill cap (the router's
      prefill-aware guard, LP-0MTJET4I5009EHNX; live pricing per
      LP-0MWM8BQ5H008N3WF).
    - ``None`` — at least one slot is free for a new dispatch.

    Generating is checked first so a busy generating pool (the common case)
    is labelled correctly. The prefill counter is global (keyed by session),
    so it is not endpoint-scoped.
    """
    try:
        cur_local, _ = _local_concurrency_info(config, endpoint=endpoint)
        if cur_local >= max_local:
            return "generating"
    except Exception:
        pass
    # Prefill-aware guard (LP-0MTJET4I5009EHNX): a prefill in flight holds a
    # slot; never admit more concurrent prefills than the prefill cap.
    # Serialised prefills (LP-0MVGDUUV3001XFRJ): the cap is
    # ``local_max_concurrent_prefills`` (default 1) rather than the slot pool,
    # because concurrent prefills halve per-request throughput at flat
    # aggregate tok/s.
    try:
        import proxy.server as _srv
        from proxy.router_helpers import (
            _effective_prefill_cap,
            _get_live_prefill_in_flight_count,
        )

        server_cfg = config.get("server", config) if isinstance(config, dict) else {}
        # Price the *live* prefill count (LP-0MWM8BQ5H008N3WF): an orphaned
        # marker with no ``active`` dispatch record must not read as prefill
        # saturation and keep a queued waiter from being admitted.
        if _get_live_prefill_in_flight_count(_srv) >= _effective_prefill_cap(
            server_cfg, max_local
        ):
            return "prefill"
    except Exception:
        pass
    return None


def _local_slot_free(
    config: dict, max_local: int, endpoint: str | None = None
) -> bool:
    """Whether a local slot is free, accounting for prefill-in-flight.

    A predicate that only watches the generating count would wake a queued
    request immediately while a prefill is in flight (generating == 0),
    re-dispatch it, be denied by the router's prefill guard and fall through
    to a remote provider without ever waiting for the prefill to finish
    (LP-0MU498TWH008DBCI).
    """
    return _local_slot_saturation(config, max_local, endpoint=endpoint) is None


# ---------------------------------------------------------------------------
# Bounded cross-session contention queue (LP-0MSORQVK50012Q4D)
# ---------------------------------------------------------------------------

def _contention_queue_enabled(
    config: dict,
    priority: str | None = None,
    *,
    warm_remote_ok: bool = False,
) -> bool:
    """True when the contention queue should engage for *priority* (AC3).

    The queue policy was a per-mode knob known to the active mode config
    (``contention_queue_policy``; the retired config-fast.yaml /
    config-cheap.yaml both declared ``queue`` depth 8 / wait 120s). With the
    mode axis removed the policy is a server-level knob and priority gates
    entry:

    - ``high``  — never queues (immediate remote fallback when local slots
      are busy).
    - ``low``   — always queues (bounded by the configured caps): prefer a
      local slot over a paid remote call.
    - ``medium`` — today's behaviour: engages when the merged base config's
      ``contention_queue_policy`` is ``queue``.

    The configured depth/wait caps always bound the queue. Fail-open: any
    error → queue disabled (a broken policy never parks a request).

    *warm_remote_ok* is the one documented exception to the ``high`` never-queue
    rule (LP-0MXW0AKJB000VA4E AC7): a ``remote-ok`` request with measured warm
    local-cache evidence may wait for a local slot at every priority, including
    ``high``, bounded by ``remote_ok_warm_queue_max_wait_seconds`` (callers
    only pass ``True`` when that budget is non-zero and the cache is warm).
    """
    if warm_remote_ok:
        return True
    try:
        from proxy.router import _get_contention_queue_config

        if priority is not None:
            profile = priority_routing_profile(priority, config.get("server", config))
            if priority in (PRIORITY_HIGH, PRIORITY_LOW):
                return bool(profile.get("queue"))
        server_cfg = config.get("server", config) if isinstance(config, dict) else {}
        cq = _get_contention_queue_config(server_cfg)
        if cq["policy"] != "queue":
            return False
        return True
    except Exception:
        return False


async def _effective_routing_tokens(
    config: dict,
    model_config: dict,
    request,
    body_json: dict,
) -> int:
    """Authoritative prompt-token estimate shared by the local routing gates.

    Uses the same pipeline as the smart-routing block below — native tokenizer
    (``_get_tokenizer_for_model``) + session history + ``token_estimate_multiplier``
    — so the contention-queue context bypass and the prefill-ETA admission
    guard cost the prompt identically (LP-0MSEQ71IF0003FRT).

    Fail-open: an estimate failure yields 0 ("no prompt to measure"), which
    keeps every gate open — an estimate error must never drop local from the
    chain.
    """
    try:
        _tokenizer, _multiplier = _get_tokenizer_for_model(model_config, config)
        _tokens = await _estimate_effective_prompt_tokens_for_routing(
            request, body_json, tokenizer=_tokenizer,
        )
        if _multiplier != 1.0:
            _tokens = int(_tokens * _multiplier)
        return max(0, int(_tokens or 0))
    except Exception:
        logger.debug(
            "routing token estimate failed; gates fail open", exc_info=True
        )
        return 0


async def _queue_context_bypass(
    config: dict,
    model_config: dict,
    provider_cfg: dict,
    request,
    body_json: dict,
    session_id: str | None,
    priority: str | None = None,
    estimated_tokens: int | None = None,
    endpoint: str | None = None,
) -> tuple[bool, str | None]:
    """Mirror of the smart-routing large-context skip decision.

    Used ONLY at the contention-queue decision point.  Priority-gated (AC3):
    for ``low`` (cheap semantics) ``large_context_bypass`` is recovered (the
    request proceeds to local and may queue); ``high`` and ``medium`` keep
    today's behaviour where only ``context_too_large`` is a hard bypass
    (LP-0MU5A4QBR003YJM0).  Keeps the same
    thresholds/tokenizer/estimate/``_should_skip_local`` pipeline as the main
    smart-routing block below; returns ``(skip_local, skip_reason)``.

    *estimated_tokens* is the caller's already-computed estimate
    (``_effective_routing_tokens``) so the same queue decision point does not
    pay for the tokenizer twice; ``None`` recomputes it here.
    """
    _llama_model = provider_cfg.get("llama_model", "")
    _cold_threshold, _warm_threshold = _effective_large_context_thresholds(config)
    # A LOCAL entry's ``max_context_tokens`` (LP-0MVF9N2QL001CDA7 AC7) composes
    # as an additional hard cap here too, so a request the local gate will skip
    # is never queued for a local slot (AC6 queue-safety).
    _local_context_limit = _provider_context_limit(provider_cfg)
    if _local_context_limit > 0:
        _warm_threshold = (
            min(_warm_threshold, _local_context_limit)
            if _warm_threshold > 0
            else _local_context_limit
        )
    if estimated_tokens is None:
        _estimated_tokens = await _effective_routing_tokens(
            config, model_config, request, body_json
        )
    else:
        _estimated_tokens = max(0, int(estimated_tokens))
    # Pass the priority-driven recovery flag (AC3): low priority recovers
    # economic bypasses locally even when the base config flag is off.
    _recover_economic = _economic_bypass_serves_local(config, priority)
    # Same pricing basis as the main gate (LP-0MXI6I6WP007C1XD): the queue
    # decision must not price a prompt the dispatcher will not send, or a
    # request the main gate admits would be refused here for a different basis.
    _dispatch_estimate = await _projected_dispatch_tokens(
        request, body_json, _estimated_tokens
    )
    _skip_local, _skip_reason = _should_skip_local(
        _llama_model, session_id, body_json, _cold_threshold,
        estimated_tokens=_estimated_tokens,
        warm_cache_threshold=_warm_threshold,
        economic_bypass_serves_local=_recover_economic,
        resident_prefix_min_ratio=_effective_resident_prefix_min_ratio(config),
        unmeasured_cold_enabled=_unmeasured_residency_cold_enabled(config),
        endpoint=endpoint,
        session_tenants=_resolve_tenants(config),
        tenancy_idle_seconds=_resolve_tenancy_idle(config),
        server_config=_server_section(config),
        dispatch_estimated_tokens=_dispatch_estimate,
    )
    return _skip_local, _skip_reason


def _resolve_tenants(config: dict | None) -> int:
    """Resolve the AC2 tenancy bound (``server.local_session_tenants``)."""
    try:
        from proxy.router_helpers import resolve_session_tenants

        return resolve_session_tenants(config)
    except Exception:
        return 0


def _resolve_tenancy_idle(config: dict | None) -> float | None:
    """Resolve the AC2 tenancy idle-lapse (``local_session_tenancy_idle_seconds``)."""
    try:
        from proxy.router_helpers import resolve_tenancy_idle_seconds

        return resolve_tenancy_idle_seconds(config)
    except Exception:
        return None


def _default_local_endpoint(config: dict | None) -> str:
    """The default single-server local endpoint the proxy itself launches."""
    try:
        server_cfg = config.get("server", config) if isinstance(config, dict) else {}
        port = int(server_cfg.get("llama_server_port", 8080) or 8080)
    except (TypeError, ValueError):
        port = 8080
    return f"http://localhost:{port}"


def _measured_slot_state(
    config: dict | None, endpoint: str | None = None
) -> tuple[set[int], set[int]]:
    """Return measured ``(occupied_slot_ids, prefilling_slot_ids)``.

    LP-0MVZF50MJ00654O1: the admission gate's occupancy used to come only from
    proxy-owned dispatch records and prefill markers, so a slot genuinely held
    on llama-server by work the proxy does not own (a direct-to-backend
    compaction summary, an abandoned/draining prefill, or a marker/bookkeeping
    race) was priced at 0 while a small warm prompt queued behind it until the
    prefill deadline. This reads the *measured* slot signals the rest of the
    proxy already derives:

    - the fresh cached ``/slots`` detail via :mod:`proxy.residency`
      (``is_processing`` / ``n_decoded`` -> prefill when nothing decoded yet),
      and
    - the fresh llama-server log progress cache
      (``observability._slot_progress_cache``), which is exactly the signal
      that remains when ``/slots`` is held for >15 s during a long prefill
      (LP-0MUXTW4MD003TVIC).

    The union is delegated to :func:`observability.measured_occupied_slot_ids`
    (the same derivation the status surface and residual analyser use, so
    occupancy cannot drift between them), then reconciled against the fresh
    ``/slots`` detail: a slot that snapshot reports idle is not occupied even
    if a fossil log line is still inside its trust window. Fail-open: a
    missing/stale snapshot and an empty progress cache return ``(set(), set())``
    byte-for-byte as before. Never raises.
    """
    occupied: set[int] = set()
    prefilling: set[int] = set()
    try:
        from proxy import observability
        from proxy.residency import get_residency_view

        view = get_residency_view(endpoint=endpoint)
        fresh_slots: list[dict] = []
        fresh_idle: set[int] = set()
        decode_ids: set[int] = set()
        if view.known:
            for slot in view.slots:
                if (
                    endpoint is not None
                    and slot.endpoint
                    and slot.endpoint != endpoint
                ):
                    continue
                fresh_slots.append(
                    {"slot_id": slot.slot_id, "is_processing": slot.is_processing}
                )
                if not slot.is_processing:
                    fresh_idle.add(slot.slot_id)
                    continue
                if slot.prefilling:
                    prefilling.add(slot.slot_id)
                else:
                    decode_ids.add(slot.slot_id)
        occupied = set(
            observability.measured_occupied_slot_ids(fresh_slots)
        )
        # The log-derived progress cache is only the proxy-launched local
        # server's log, so it is scoped to the default endpoint.
        log_scoped = endpoint is None or endpoint == _default_local_endpoint(config)
        if not log_scoped:
            occupied &= {
                entry["slot_id"]
                for entry in fresh_slots
                if entry.get("is_processing")
            }
        else:
            now = time.time()
            for sid, entry in list(observability._slot_progress_cache.items()):
                if not isinstance(sid, int) or isinstance(sid, bool):
                    continue
                if sid in decode_ids or sid in fresh_idle:
                    continue
                if not observability._slot_progress_is_fresh(entry, now):
                    continue
                try:
                    progress = float(entry.get("progress"))
                except (TypeError, ValueError):
                    continue
                if progress < 1.0:
                    prefilling.add(sid)
        # A fresh snapshot saying the slot is idle is authoritative over a
        # fossil log-progress entry inside the log cache's trust window.
        occupied -= fresh_idle
    except Exception:
        return set(), set()
    return occupied, prefilling


def _measured_slot_remaining_seconds(
    model_name: str | None,
    config: dict | None,
    endpoint: str | None = None,
) -> float:
    """Measured remaining prefill service from llama-server log progress.

    LP-0MVZF50MJ00654O1: an occupant measured only through the log-progress
    cache (a direct-to-backend compaction summary, a draining prefill, or any
    slot with no live proxy dispatch record) has no ``new_tokens``/``eta``
    record to price from. Its own ``prompt processing progress`` line carries
    both the tokens consumed and the fraction of the prompt completed, so the
    remaining uncached tokens are ``n_tokens * (1 - progress) / progress`` —
    the occupant's measured work — priced at the contended co-residency rate.

    Fail-open: only a genuinely in-progress entry (``0 < progress < 1``) with
    positive ``n_tokens`` and a calibrated contended window contributes; a
    missing/stale cache, an uncalibrated window or a malformed entry yields
    ``0.0`` and leaves the symmetric floor in charge. Never raises.
    """
    if not model_name or config is None:
        return 0.0
    if endpoint is not None and endpoint != _default_local_endpoint(config):
        # The tailed llama-server log belongs to the proxy-launched default
        # server; never attribute its progress to another endpoint's slot.
        return 0.0
    try:
        from proxy import observability, prefill_eta
        from proxy.residency import get_residency_view

        view = get_residency_view(endpoint=endpoint)
        decode_ids: set[int] = set()
        if view.known:
            decode_ids = {
                slot.slot_id
                for slot in view.slots
                if slot.is_processing and not slot.prefilling
            }
        now = time.time()
        total = 0.0
        for sid, entry in list(observability._slot_progress_cache.items()):
            if not isinstance(sid, int) or isinstance(sid, bool):
                continue
            if sid in decode_ids:
                continue
            if not observability._slot_progress_is_fresh(entry, now):
                continue
            try:
                n_tokens = int(entry.get("n_tokens"))
                progress = float(entry.get("progress"))
            except (TypeError, ValueError):
                continue
            if n_tokens <= 0 or not (0.0 < progress < 1.0):
                continue
            remaining_tokens = int(round(n_tokens * (1.0 - progress) / progress))
            if remaining_tokens <= 0:
                continue
            seconds, coeffs = prefill_eta.estimate_prefill_seconds(
                model_name, remaining_tokens, 0.0, config, contended=True
            )
            if not coeffs.calibrated:
                continue
            if not math.isfinite(seconds) or seconds <= 0.0:
                continue
            total += float(seconds)
        return max(0.0, total)
    except Exception:
        return 0.0


def _verified_idle_foreign_record_count(
    config: dict, endpoint: str | None, session_id: str | None
) -> int:
    """Count present foreign verified-idle dispatch records for *endpoint*.

    LP-0MXMI4TYQ002JJSC: used only to remove verified-idle foreign leases from
    the guard's occupancy read while keeping the shared ``_local_concurrency_info``
    call anonymous (so the own-record predicate stays routing-only). A record
    that is not verified idle, the requester's own record, an expired record
    and a legacy record without the streaming marker are not counted.
    """
    if not session_id or not endpoint:
        return 0
    try:
        import proxy.server as _srv

        records = getattr(_srv, "local_dispatch_records", None)
        if not isinstance(records, dict) or not records:
            return 0
        try:
            _server_cfg = config.get("server", config) if isinstance(config, dict) else {}
            default_ep = "http://localhost:{}".format(
                int(_server_cfg.get("llama_server_port", 8080) or 8080)
            )
        except (TypeError, ValueError):
            default_ep = "http://localhost:8080"
        if endpoint == default_ep and not any(isinstance(k, tuple) for k in records):
            # Legacy global-counter path: no per-record state to discount.
            return 0
        now = time.monotonic()
        count = 0
        for key, record in list(records.items()):
            if not isinstance(record, dict):
                continue
            if isinstance(key, tuple) and len(key) == 2:
                if key[0] != endpoint:
                    continue
            elif endpoint != default_ep:
                continue
            if not (record.get("active") or record.get("expires_at", 0) > now):
                continue
            if _is_foreign_verified_idle_non_occupancy(key, record, session_id):
                count += 1
        return count
    except Exception:
        return 0


def _local_gate_occupancy(
    config: dict,
    max_local: int,
    endpoint: str | None = None,
    *,
    requester_session_id: str | None = None,
) -> tuple[int, int]:
    """Return ``(busy_slots, in_flight_prefills)`` for this request's gate.

    LP-0MVICD2YW004DJPV: the admission guard must compare the wait *including
the occupied gate ahead of it* against the budget, so it needs the number of
    occupants — not just the newcomer's own prefill. Two occupancy sources are
    combined, taking the larger (a conservative over-estimate is the safe
    direction, and both can be true at once):

    - the generating concurrency from ``_local_concurrency_info`` (slots that
      will hold the gate while they decode), and
    - the prefill-in-flight count (``_get_live_prefill_in_flight_count``), which is
      the signal that remains when per-slot prefill progress is unobservable
      (``prefill_progress_unobservable``, ``alive=False``). An in-flight
      prefill must never be read as "free soon", and
    - the **measured** slot occupancy (:func:`_measured_slot_state`): a slot
      llama-server reports processing via the fresh ``/slots`` snapshot or
      fresh log-derived prompt progress, even when the proxy owns no dispatch
      record or marker for it (LP-0MVZF50MJ00654O1 — the gate-visibility tail:
      a direct-to-backend compaction summary or a draining/abandoned prefill
      held the slot while a small warm prompt was priced ``busy_slots=0`` and
      stalled to the prefill deadline).

    LP-0MVKUKFSO008GI6O AC3: only in-flight entries *backed by a live
    dispatch record* are counted — an orphaned marker (record released by the
    prefill-deadline release, a non-explicit cleanup, an orphan sweep or a
    session eviction) must not raise ``busy_slots`` for the rest of the pool.
    The 2026-10-23 incident shows a single stuck marker reporting
    ``busy_slots=1 in_flight_prefills=1; available_slots=0`` for every other
    session.

    *requester_session_id* (LP-0MXMI4TYQ002JJSC) discounts **foreign**
    verified-idle leases (the same non-occupancy predicate and
    ``local_idle_lease_reuse_enabled`` rollback the routing concurrency gate
    uses) from the counted occupancy, without forwarding the session into the
    anonymous ``_local_concurrency_info`` read (so the own-record predicate
    stays routing-only). Absent it the pre-change pool-wide count is kept.

    Never raises: a routing decision must not break on an observability gap.
    """
    in_flight = 0
    try:
        import proxy.server as _srv
        from proxy.router_helpers import _get_live_prefill_in_flight_count

        in_flight = max(0, int(_get_live_prefill_in_flight_count(_srv) or 0))
    except Exception:
        in_flight = 0
    cur_local = 0
    try:
        cur_local, _ = _local_concurrency_info(config, endpoint=endpoint)
        cur_local = max(0, int(cur_local or 0))
        if requester_session_id:
            cur_local = max(
                0,
                cur_local
                - _verified_idle_foreign_record_count(
                    config, endpoint, requester_session_id
                ),
            )
    except Exception:
        cur_local = 0
    measured_busy = 0
    measured_prefill = 0
    try:
        measured_occupied, measured_prefilling = _measured_slot_state(
            config, endpoint=endpoint
        )
        measured_busy = len(measured_occupied)
        measured_prefill = len(measured_prefilling)
    except Exception:
        measured_busy = 0
        measured_prefill = 0
    try:
        pool = max(1, int(max_local or 1))
    except (TypeError, ValueError):
        pool = 1
    # A measured in-progress prefill occupies the serialised prefill gate even
    # when the proxy holds no marker for it.
    in_flight = max(in_flight, measured_prefill)
    # Never claim more occupants than the gate can physically hold: a stale
    # counter must not multiply the occupancy term without bound.
    busy = min(pool, max(cur_local, in_flight, measured_busy))
    return busy, in_flight


def _local_occupant_prefill_seconds(
    endpoint: str | None = None, session_id: str | None = None
) -> float:
    """Measured remaining *hold* owed by other sessions' live prefills.

    LP-0MVOFVCA2008DQVE: the symmetric ``eta * busy_slots`` occupancy floor
    prices an occupant at the newcomer's own prefill, which is wrong when a
    small warm prompt queues behind a large cold one. This projects each live
    occupant from its own dispatch record so the deadline bound sees the real
    time to first byte; since LP-0MVS9YK9P006M1NQ the projection re-prices the
    occupant's remaining uncached *new tokens* at the contended co-residency
    rate instead of decaying its optimistic admission ETA, and since
    LP-0MVV29YDQ00437N6 it also carries the occupant's remaining dispatch-lease
    hold (whichever is larger) so the diagnosed ``prefill_in_flight`` blocker
    class is priced rather than assumed to owe nothing.

    Never raises: a routing decision must not break on an observability gap
    (0.0 leaves the symmetric floor in charge).
    """
    try:
        import proxy.server as _srv
        from proxy.router_helpers import _live_prefill_remaining_seconds

        return float(
            _live_prefill_remaining_seconds(
                _srv, exclude_session=session_id, endpoint=endpoint
            )
            or 0.0
        )
    except Exception:
        return 0.0


def _local_occupant_occupancy(
    endpoint: str | None = None,
    session_id: str | None = None,
    *,
    model_name: str | None = None,
    config: dict | None = None,
):
    """Component-split measured occupancy of other sessions' live prefills.

    LP-0MWL0LX3B004U3OR AC4: wraps :func:`_live_prefill_occupancy` so the guard
    log can report the measured service and the raw lease hold separately,
    making an over-priced occupancy verdict attributable from one line. Returns
    ``None`` on any observability gap — the caller then logs ``0.0`` for every
    component, exactly as before this split.

    LP-0MVZF50MJ00654O1: the live dispatch records cover only proxy-owned
    work. When *model_name* and *config* are supplied, the measured remaining
    prefill service of any occupied slot carrying fresh llama-server log
    progress (:func:`_measured_slot_remaining_seconds`) is taken as a floor
    with ``max`` (never summed, so a tracked occupant is not double-counted);
    the projection therefore includes the slot holder's measured service even
    when no dispatch record exists.
    """
    try:
        import proxy.server as _srv
        from proxy.router_helpers import OccupantOccupancy, _live_prefill_occupancy

        occupancy = _live_prefill_occupancy(
            _srv, exclude_session=session_id, endpoint=endpoint
        )
    except Exception:
        return None
    try:
        if model_name and config is not None:
            measured = _measured_slot_remaining_seconds(
                model_name, config, endpoint=endpoint
            )
            if measured > occupancy.total_seconds:
                occupancy = OccupantOccupancy(
                    measured_service_seconds=max(
                        occupancy.measured_service_seconds, measured
                    ),
                    lease_hold_seconds=occupancy.lease_hold_seconds,
                    total_seconds=measured,
                    verified_idle_excluded=occupancy.verified_idle_excluded,
                )
    except Exception:
        pass
    return occupancy


#: Attribute holding the real expiry (seconds from now) behind the recorded
#: local-route exit, and the routing token evidence a refusal advertises.
LOCAL_FALLBACK_RETRY_AFTER_ATTR = "_local_fallback_retry_after_s"
LOCAL_FALLBACK_TOKEN_EVIDENCE_ATTR = "_local_fallback_token_evidence"

#: Request attribute holding the capacity gate's admission verdict
#: (:func:`proxy.capacity_admission.evaluate_capacity_admission`). The dispatch
#: guard reads it so a request this gate admitted against MEASURED idle
#: slot-time is not then refused by the flat cold-prefill token cap it has
#: already out-priced (LP-0MVXWQQ20002HAX4).
LOCAL_CAPACITY_ADMISSION_ATTR = "_local_capacity_admission"

#: Outcome stamped on ``request._local_routing_outcome``: what the proxy
#: actually did with the request's local-route intent. The closed vocabulary of
#: the single per-request outcome line (LP-0MVSM06Z8003UQTM) — every decision
#: point that ends the local route stamps one of these, and
#: :func:`_stamp_local_route_headers` emits the one line that reports it.
#:
#: - ``pinned`` — a pin-local request was refused rather than moved to a paid
#:   provider (the loop-head choke point,
#:   :func:`_build_local_only_refusal_for_remote`).
#: - ``deferred`` — a pin-local ``deferrable`` request spent its contention-queue
#:   (or lease) budget and ended in the retryable 429
#:   (:func:`_build_deferral_refusal_response`).
#: - ``promoted`` — the pre-loop capacity verdict removed the local entry from
#:   the effective chain (LP-0MVSM06LB001PRU4), so the remote tiers serve it.
#: - ``local`` — the local route served the request.
#: - ``remote`` — a non-local provider served the request.
#: - ``exhausted`` — every provider in the chain was exhausted; no provider
#:   served the request and it was not a pin refusal.
LOCAL_ROUTING_OUTCOME_PINNED = "pinned"
LOCAL_ROUTING_OUTCOME_DEFERRED = "deferred"
LOCAL_ROUTING_OUTCOME_PROMOTED = "promoted"
LOCAL_ROUTING_OUTCOME_LOCAL = "local"
LOCAL_ROUTING_OUTCOME_REMOTE = "remote"
LOCAL_ROUTING_OUTCOME_EXHAUSTED = "exhausted"

#: The closed outcome set the per-request line may report (LP-0MVSM06Z8003UQTM
#: Constraints: no new observability vocabulary).
LOCAL_ROUTING_OUTCOMES = frozenset({
    LOCAL_ROUTING_OUTCOME_PINNED,
    LOCAL_ROUTING_OUTCOME_DEFERRED,
    LOCAL_ROUTING_OUTCOME_PROMOTED,
    LOCAL_ROUTING_OUTCOME_LOCAL,
    LOCAL_ROUTING_OUTCOME_REMOTE,
    LOCAL_ROUTING_OUTCOME_EXHAUSTED,
})

#: Stable ``code`` values that identify a chain-exhaustion response
#: (:func:`_build_exhausted_response` and its admission-refusal variant). Used
#: only to classify the outcome of the single per-request line — the response
#: itself is never modified.
_EXHAUSTION_RESPONSE_CODES = frozenset({
    EXHAUSTION_CODE_ALL,
    EXHAUSTION_CODE_SLOTS,
    EXHAUSTION_CODE_TIME_WINDOW,
    EXHAUSTION_CODE_LOCAL_ADMISSION,
})


def _stamp_local_routing_outcome(request, outcome: str) -> None:
    """Stamp the request's terminal local-routing *outcome* (best-effort).

    Called at the decision points that end the local route so the single
    per-request line (:func:`_log_local_preference_resolved`) reports *why* the
    request ended where it did instead of re-deriving it from response headers.
    Never raises: observability must not be able to break routing.
    """
    try:
        setattr(request, "_local_routing_outcome", outcome)
    except Exception:  # pragma: no cover - stamping is best-effort
        pass


#: Server-config key holding the bounded-deferral threshold
#: (``proxy/config.yaml``; ``0`` disables the escalation — LP-0MVUH9PL0005PW90).
DEFERRAL_MAX_REFUSALS_KEY = "local_deferral_max_refusals"

#: Documented default, mirrored by :data:`proxy.local_deferral.DEFAULT_MAX_REFUSALS`.
DEFAULT_DEFERRAL_MAX_REFUSALS = local_deferral.DEFAULT_MAX_REFUSALS

#: Additive refusal-body fields that advertise the remaining budget (AC7).
DEFERRAL_BODY_REFUSALS = "deferral_refusals"
DEFERRAL_BODY_REFUSALS_REMAINING = "deferral_refusals_remaining"


def _deferral_max_refusals(config: dict | None) -> int:
    """The single threshold source: ``local_deferral_max_refusals`` (AC5).

    ``0`` (or a negative value) disables the escalation, which restores today's
    unbounded deferral exactly. An unparsable value falls back to the documented
    default rather than silently turning the bound off.
    """
    server_cfg = config.get("server", config) if isinstance(config, dict) else None
    if not isinstance(server_cfg, dict):
        return DEFAULT_DEFERRAL_MAX_REFUSALS
    raw = server_cfg.get(DEFERRAL_MAX_REFUSALS_KEY)
    if raw is None:
        return DEFAULT_DEFERRAL_MAX_REFUSALS
    try:
        return int(raw)
    except (TypeError, ValueError):
        logger.warning(
            "%s=%r is not an integer; using the default %d",
            DEFERRAL_MAX_REFUSALS_KEY,
            raw,
            DEFAULT_DEFERRAL_MAX_REFUSALS,
        )
        return DEFAULT_DEFERRAL_MAX_REFUSALS


def _deferral_budget_body_fields(
    session, timing: "RefusalRetryTiming", config: dict | None
) -> dict[str, int]:
    """Count this refusal and return the additive budget fields (AC7).

    The counter hooks the **existing** retryability decision: a retryable
    refusal spends one unit of the session's budget and reports the count and
    the remainder; a non-retryable refusal (a prompt that can never fit local)
    is not a deferral at all, so it **resets** the budget instead of escalating
    a client that must compact first (AC8).

    No session id, or the escalation switched off, means today's behaviour: no
    fields, no counting.
    """
    threshold = _deferral_max_refusals(config)
    if threshold <= 0 or not session or session == "unknown":
        return {}
    if not getattr(timing, "retryable", False):
        local_deferral.reset(session)
        return {}
    count = local_deferral.record_refusal(session, threshold=threshold)
    return {
        DEFERRAL_BODY_REFUSALS: count,
        DEFERRAL_BODY_REFUSALS_REMAINING: max(0, threshold - count),
    }


def _log_deferral_escalation(
    session: str, count: int, threshold: int, *, preference: str | None = None
) -> None:
    """The one line an escalation owes (AC6): session, count and threshold.

    Visible and attributable by construction: the LP-0MVNU2KTK009D4AG lesson is
    that spending remote budget without a log line makes the spend
    unreconstructable from ``proxy.log``.
    """
    logger.warning(
        "local_deferral_escalated session=%s refusals=%d threshold=%d "
        "preference=%s reason=%s — the session spent its retryable local-capacity "
        "refusal budget, so the local route was skipped for this request and a "
        "remote tier served it",
        session,
        count,
        threshold,
        preference or PREF_LOCAL_PREFERRED,
        LOCAL_FALLBACK_DEFERRAL_EXHAUSTED,
    )


def _request_session_id(request) -> str | None:
    """The request's session id, resolved case-insensitively (or ``None``)."""
    try:
        from proxy.session import _resolve_session_id_header

        raw_headers = getattr(request, "headers", {}) or {}
        resolved, _source = _resolve_session_id_header(raw_headers)
        if resolved:
            return resolved
    except Exception:  # pragma: no cover - attribution is best-effort
        pass
    return None


def _has_non_local_provider(model_config: dict | None) -> bool:
    """True when the chain has an entry the escalated request could be served by."""
    for entry in (model_config or {}).get("providers") or []:
        if isinstance(entry, dict) and entry.get("type", "remote") != "local":
            return True
    return False


def _deferral_escalation_applies(
    request,
    model_config: dict | None,
    config: dict | None,
    preference: str | None,
) -> bool:
    """Decide — once — that a refusal must become a promotion (AC5/AC6/AC7).

    This is the bounded-deferral decision: a **pin-local** request whose session
    has already been given ``local_deferral_max_refusals`` retryable
    local-capacity refusals is not refused again; it is promoted to the next
    provider instead. Called at exactly the two places a pin-local request would
    otherwise be *refused* — the loop-head choke point and the admission-refusal
    branch — so the decision is one implementation and both dispatch cycles
    agree with the pin predicate (AC7).

    Three conditions keep the escalation honest:

    * a *spent* budget for this session (the
      :mod:`proxy.local_deferral` store owns the counting, TTL and cap);
    * a **non-local entry to serve the request** — a ``private`` (remote-less)
      chain keeps refusing, which is the documented cost-capped escape hatch
      (parent assumption A4);
    * the escalation switched on (``local_deferral_max_refusals > 0``).

    The budget belongs to the **retry loop**, not to the session
    (LP-0MXNUGB970046L8P): the escalation answers the loop that spent it, so
    the spent budget is restored here and the *next* request from the session
    re-tests local with a fresh count instead of being locked remote for the
    counter's 1 h TTL. A transient burst of refusals can therefore promote one
    request, never the session. The decision is idempotent per request: the
    stamped ``_deferral_escalated`` flag short-circuits a second call in the
    same dispatch (a loop re-entry or the other cycle), so the restored budget
    can never turn a promotion back into a refusal.

    Side effects on ``True``: the escalation reason token is stamped on the
    request (so the response header, the ``reason=`` log field and the outcome
    line all name it), the session's refusal budget is restored, and exactly
    one escalation line is emitted for the request, however many cycle
    re-entries it takes.
    """
    if preference != PREF_LOCAL_PREFERRED:
        return False
    try:
        if getattr(request, "_deferral_escalated", False):
            return True
    except Exception:  # pragma: no cover - stamping is best-effort
        pass
    threshold = _deferral_max_refusals(config)
    if threshold <= 0:
        return False
    session = _request_session_id(request)
    if not session:
        return False
    if not local_deferral.budget_spent(session, threshold=threshold):
        return False
    if not _has_non_local_provider(model_config):
        return False
    spent = local_deferral.refusal_count(session, threshold=threshold)
    # Bounded deferral ends THIS retry loop: restore the budget so the next
    # request re-tests local with a fresh count rather than being locked remote
    # for the counter's TTL (LP-0MXNUGB970046L8P).
    local_deferral.reset(session)
    try:
        setattr(request, "_deferral_escalated", True)
        escalations = int(getattr(request, "_deferral_escalations", 0) or 0) + 1
        setattr(request, "_deferral_escalations", escalations)
        setattr(request, "_local_routing_outcome", LOCAL_ROUTING_OUTCOME_PROMOTED)
    except Exception:  # pragma: no cover - stamping is best-effort
        escalations = 1
    _note_local_fallback_reason(request, LOCAL_FALLBACK_DEFERRAL_EXHAUSTED)
    if escalations == 1:
        _log_deferral_escalation(
            session,
            spent,
            threshold,
            preference=preference,
        )
    return True


def _note_local_governing_reason(request, reason: str | None) -> None:
    """Record (or clear) the precise reason behind a local refusal.

    The coarse ``local_admission_guard`` token is kept for compatibility on
    the recorded fallback reason, while this attribute carries the precise
    governing token so the outcome and ``Fallback triggered`` lines can report
    both without re-deriving it from another log line.
    """
    try:
        setattr(request, LOCAL_GOVERNING_REASON_ATTR, reason)
    except Exception:
        pass


def _note_local_decision_pricing(request, decision) -> None:
    """Merge the token counts an admission decision compared onto *request*.

    ``estimated_tokens`` (current context size), ``new_tokens`` (priced
    uncached tokens) and ``budget_tokens`` (the bound) are carried verbatim
    from the guard decision so the outcome and fallback lines report the same
    numbers the refusal compared.
    """
    try:
        if decision is None:
            return
        evidence: dict[str, int] = {}
        for key in ("estimated_tokens", "new_tokens", "budget_tokens"):
            value = getattr(decision, key, None)
            if value is not None:
                evidence[key] = int(value)
        if not evidence:
            return
        existing = getattr(request, LOCAL_FALLBACK_TOKEN_EVIDENCE_ATTR, None)
        merged = dict(existing) if isinstance(existing, dict) else {}
        merged.update(evidence)
        setattr(request, LOCAL_FALLBACK_TOKEN_EVIDENCE_ATTR, merged)
    except Exception:
        pass


def _note_local_fallback_reason(
    request,
    reason: str | None,
    retry_after_s: int | float | None = None,
    *,
    governing_reason: str | None = None,
) -> None:
    """Record why local was not used, for ``X-Local-Fallback-Reason``.

    LP-0MVIKPCSG002B0NL AC6: a client must be able to observe its loss at the
    moment it happens. The reason is stamped on the request as the routing
    cycle falls back and surfaced by ``_stamp_local_route_headers`` at the
    top-level return, so every fallback path is covered by one choke point.

    *retry_after_s* records the **real** expiry behind this exit — the cooldown
    remainder, the lease remainder or the contention-queue window — so the
    refusal can advertise when local capacity actually returns instead of the
    ETA formula (LP-0MVQ23B80009OZ9V AC1–AC4). It is always overwritten, so a
    later exit can never inherit a stale expiry; ``None`` clears it. Never
    raises: header bookkeeping must not break routing.

    The precise governing reason is stamped alongside the coarse fallback
    token: for ``local_admission_guard`` it comes from the admission decision
    that refused the request, and the decision's token counts are merged into
    the refusal evidence so the per-request outcome line is self-contained.
    """
    try:
        setattr(request, "_local_fallback_reason", reason)
        setattr(request, LOCAL_FALLBACK_RETRY_AFTER_ATTR, retry_after_s)
        _note_local_governing_reason(request, reason)
        if reason == "local_admission_guard":
            decision = getattr(request, "_local_admission_decision", None)
            precise = governing_reason or (
                getattr(decision, "reason", None) if decision is not None else None
            )
            if precise:
                _note_local_governing_reason(request, str(precise))
            if decision is not None:
                _note_local_decision_pricing(request, decision)
    except Exception:
        pass


def _note_local_token_evidence(
    request,
    *,
    estimated_tokens=None,
    new_tokens=None,
    budget_tokens=None,
) -> None:
    """Record the token evidence a refused client needs to size a compaction.

    The routing probe already priced the prompt (``new_tokens`` against the
    flat cold-prefill cap), so a chain-resolution skip such as
    ``context_too_large`` can carry the same evidence the admission guard
    emits instead of forcing the client to guess (LP-0MVNTT4X8009IO2X AC4).
    Missing values are omitted rather than reported as a misleading ``0``.

    *estimated_tokens* is the current context size the routing probe priced;
    it joins ``new_tokens``/``budget_tokens`` in the same evidence map so the
    outcome and fallback lines can report all three.
    """
    evidence: dict[str, int] = {}
    try:
        if estimated_tokens is not None:
            evidence["estimated_tokens"] = int(estimated_tokens)
        if new_tokens is not None:
            evidence["new_tokens"] = int(new_tokens)
        if budget_tokens is not None:
            evidence["budget_tokens"] = int(budget_tokens)
        setattr(request, LOCAL_FALLBACK_TOKEN_EVIDENCE_ATTR, evidence or None)
    except Exception:
        pass


def _request_local_preference(request) -> str:
    """Return the request's ``X-Local-Preference`` (default ``remote-ok``).

    An **unknown** value resolves to the default and logs one ``WARNING``
    naming the value received and the default it resolved to
    (LP-0MVUH9PUU005HVS4 AC22): the header stays additive, but a client typo
    must be visible in ``proxy.log``. The parsed value is cached on the request
    so both routing cycles and the refusal path agree.

    A **retired** value raises :class:`LocalPreferenceRetiredError` instead of
    falling back (LP-0MVUH9PAZ002UAPA AC1/AC2): the retirement must fail closed
    on every path, so it is never swallowed into a live value here. The request
    entry points reject such a request before this is ever reached; a raise
    from here therefore means a caller bypassed them, and staying loud is
    better than routing a policy the client did not ask for.
    """
    cached = getattr(request, "_local_preference", None)
    if cached:
        return cached
    try:
        preference = parse_preference(getattr(request, "headers", {}) or {})
    except LocalPreferenceRetiredError:
        raise
    except Exception:
        preference = DEFAULT_PREFERENCE
    try:
        setattr(request, "_local_preference", preference)
    except Exception:
        pass
    return preference


def _log_retired_local_preference(
    request, exc: LocalPreferenceRetiredError
) -> None:
    """Emit the one attributable ``WARNING`` a rejection owes (parent AC2).

    The line names the retired value, its live successors and the session id
    when one is resolvable, so a deployed client still on the withdrawn
    spelling can be identified from ``proxy.log`` alone. It never raises: a
    rejection must not turn into an error because the log could not be built.
    """
    session_id = "unknown"
    try:
        from proxy.session import _resolve_session_id_header

        # ``_resolve_session_id_header`` looks up lowercase keys, which
        # Starlette's Headers satisfy but a plain dict (in-process callers,
        # test doubles) does not: normalise before resolving so the line stays
        # attributable however the request was built.
        raw_headers = getattr(request, "headers", {}) or {}
        try:
            lookup = {str(key).lower(): value for key, value in raw_headers.items()}
        except Exception:
            lookup = raw_headers
        resolved, _source = _resolve_session_id_header(lookup)
        session_id = resolved or "unknown"
    except Exception:
        pass
    logger.warning(
        "X-Local-Preference=%r is retired; rejected with 400 "
        "(code=local_preference_retired) — send %s (session=%s)",
        exc.value,
        " or ".join(repr(successor) for successor in exc.successors),
        session_id,
    )


def _retired_local_preference_response(request, model_config: dict) -> Response | None:
    """Reject a retired ``X-Local-Preference`` **before** any routing state.

    One implementation for both dispatch entry points (parent AC1: the
    rejection is emitted before routing, queueing, leasing, dispatch or
    cooldown state exists). Returns ``None`` — the request proceeds — for every
    live value, every unknown value (still additive, AC8) and an absent header.

    The parsed value is cached on the request exactly as
    :func:`_request_local_preference` does, so a valid request is still parsed
    once per request and not once per decision.
    """
    headers = getattr(request, "headers", {}) or {}
    try:
        preference = parse_preference(headers)
    except LocalPreferenceRetiredError as exc:
        _log_retired_local_preference(request, exc)
        return JSONResponse(
            status_code=400, content=retired_preference_body(exc)
        )
    except Exception:
        return None
    try:
        setattr(request, "_local_preference", preference)
    except Exception:
        pass
    return None


def _local_capacity_verdict_for_request(request):
    """Return this request's local-capacity verdict (one implementation).

    The verdict answers *why* the local route cannot serve the request right
    now: ``deferrable`` when waiting can help (stay pinned to local) or
    ``too_large`` when waiting cannot help (the request may fall through to a
    remote provider).

    Single-implementation contract (LP-0MVSLZY470051ZB2 AC3): the
    classification comes from
    :func:`admission_reserve.local_capacity_verdict` and never from a reason or
    size table re-derived here — ``provider.py`` must not own a second verdict.
    The evidence is what the routing cycle already recorded: the guard's own
    decision (``request._local_admission_decision``), the skip reason stamped
    by :func:`_note_local_fallback_reason` and the token evidence stamped by
    :func:`_note_local_token_evidence`, so nothing is re-priced.

    A verdict computed once per request before the dispatch loop
    (``request._local_capacity_verdict``) is reused verbatim; without one the
    verdict is derived from the live evidence and deliberately **not** cached,
    because the recorded reason changes as the cycle walks its exits and a
    stale ``too_large`` (or ``deferrable``) would silently re-route the
    request.
    """
    cached = getattr(request, "_local_capacity_verdict", None)
    if cached is not None:
        return cached
    from proxy import admission_reserve

    evidence = getattr(request, LOCAL_FALLBACK_TOKEN_EVIDENCE_ATTR, None) or {}
    return admission_reserve.local_capacity_verdict(
        getattr(request, "_local_admission_decision", None),
        reason=getattr(request, "_local_fallback_reason", None),
        new_tokens=evidence.get("new_tokens"),
        budget_tokens=evidence.get("budget_tokens"),
    )


def _local_preference_pins_local(request, preference: str | None = None) -> bool:
    """True when *preference* pins this request to the local route.

    The single pin decision (LP-0MVSLZY470051ZB2 AC3): every local-route exit
    that would otherwise hand the request to a non-local provider asks this
    predicate instead of comparing the preference itself, so the choke point,
    the admission refusal and the free-slot guard cannot drift apart.

    ``True`` only when the *resolved* preference is the canonical pin-local
    value (``local-preferred``, including a legacy ``local-only`` header
    normalised upstream by :func:`admission_reserve.parse_preference`) **and**
    the capacity verdict is not ``too_large``:

    * ``deferrable`` — waiting can help, so the request is never moved to a
      paid provider (parent assumption A2): it is deferred or refused.
    * ``too_large`` — waiting cannot help, so the request must fall through to
      the remote tiers and must **not** be refused for local capacity
      (parent AC4). Chain-level stripping and the promoted outcome line belong
      to LP-0MVSM06LB001PRU4; this predicate only declines the pin.
    * ``remote-ok`` / absent header — never pinned: the default is the
      immediate-step policy, so a pin never applies to it (parent AC5).
      (``prefer-local`` is retired and answers ``400`` before routing.)

    Fail-safe direction (parent constraints): an unclassifiable exit stays
    pinned, because
    :func:`admission_reserve.local_capacity_verdict` defaults an unknown (or
    absent) reason to ``deferrable`` — an unknown reason can therefore never
    promote a fits-local request to a paid provider.
    """
    resolved = (
        preference if preference is not None else _request_local_preference(request)
    )
    if resolved != PREF_LOCAL_PREFERRED:
        return False
    return _local_capacity_verdict_for_request(request).verdict != CAPACITY_TOO_LARGE


async def _promote_too_large_local_request(
    request,
    chain: list[dict],
    preference: str | None,
    config: dict,
    body_json: dict | None,
    routing_estimate,
    session_id: str | None = None,
    priority: str | None = None,
) -> list[dict]:
    """Drop the local entry when a pin-local request is ``too_large`` (AC1).

    Called once per cycle, after the authoritative routing estimate exists and
    **before** the dispatch loop. A ``too_large`` verdict means the prompt
    outgrows the local serving envelope, so waiting cannot help: the local
    entry is removed from the chain at resolution time (the capacity filter
    :func:`proxy.priority.apply_local_preference`) and the
    remote tiers serve the request with no local attempt, no queue entry, no
    lease and no local-capacity 429 (parent AC4). A ``deferrable`` verdict
    leaves the chain untouched — a fits-local request stays pinned.

    Inputs are the ones the cycle already built, never a second estimate:

    * the shared :class:`_RoutingEstimateCache` for the prompt size,
    * ``expected_cached_ratio`` for the *new* (uncached) tokens the cold-prefill
      budget prices — the same ratio the in-loop gate uses, so a warm large
      prompt is not mistaken for a cold one,
    * ``server.local_cold_prefill_budget_tokens`` through
      :func:`_cold_prefill_budget_tokens` (i.e.
      :data:`proxy.prefill_eta.COLD_PREFILL_BUDGET_KEY`),
    * the local entry's own context ceiling
      (:func:`_provider_context_limit`), and
    * the admission guard's own decision for the deadline token capacity
      (LP-0MW957RB3000ER79, LP-0MWFN1DIL002TTSP AC1): ``evaluate_admission``
      prices the whole prompt cold when residency is unmeasured and the
      measured new tokens when a measured record exists, and attributes the
      CAPACITY refusal only when the deadline / deadline-relative safety
      budget is not the binding temporal bound on the same cold price — so a
      prompt whose cold basis exceeds the capacity is promoted exactly like a
      flat-cap ``prefill_budget_exceeded`` request, never kept pinned for a
      retry waiting cannot help. An uncalibrated capacity stays fail-open
      (AC5).

    The classification itself is delegated to
    :func:`admission_reserve.local_capacity_verdict` — the single verdict
    source (parent AC1/AC3); no reason or size table is re-derived here.

    Only a pin-local (``local-preferred``) request is eligible: ``remote-ok``
    (the default) and a headerless request keep the immediate-step behaviour
    (parent AC5). A chain with no
    non-local entry is left intact (the filter's remote-less carve-out):
    stripping it would manufacture an empty-chain exhaustion, so the local
    route keeps its existing deferral/refusal exits (parent A5/AC5).

    The verdict is cached on the request (``request._local_capacity_verdict``)
    and the outcome stamped (``request._local_routing_outcome``) so the pin
    predicate and the observability slice reuse this one computation instead of
    re-pricing the prompt (AC2). Only a verdict that actually stripped is
    cached: a ``deferrable`` verdict is derived from live exit evidence by
    :func:`_local_capacity_verdict_for_request`, because the recorded reason
    changes as the cycle walks its exits and a stale value would silently
    re-route the request.

    Returns:
        The chain to dispatch. When nothing was stripped the *same list object*
        is returned, so the caller can skip re-stamping ``model_config``.
    """
    if preference != PREF_LOCAL_PREFERRED:
        return chain
    local_entry = next(
        (
            entry
            for entry in chain
            if isinstance(entry, dict) and entry.get("type") == "local"
        ),
        None,
    )
    if local_entry is None:
        # No local route in the chain (e.g. a remote-only model): there is no
        # local capacity to classify.
        return chain
    estimated = 0
    if routing_estimate is not None:
        try:
            estimated = int(await routing_estimate.get())
        except Exception:  # pragma: no cover - estimate is best-effort
            logger.debug("too-large verdict: prompt estimate unavailable")
            estimated = 0
    try:
        cached_ratio = expected_cached_ratio(
            local_entry.get("llama_model") or "",
            session_id,
            estimated,
            body_json.get("messages") if isinstance(body_json, dict) else None,
            server_config=(
                config.get("server", config) if isinstance(config, dict) else None
            ),
        )
    except Exception:  # pragma: no cover - ratio is best-effort
        cached_ratio = 0.0
    try:
        new_tokens = int(estimated * (1 - float(cached_ratio or 0.0)))
    except (TypeError, ValueError):  # pragma: no cover - defensive
        new_tokens = 0
    from proxy import admission_reserve, prefill_eta

    # Deadline token capacity (LP-0MW957RB3000ER79, LP-0MWFN1DIL002TTSP AC1):
    # the admission guard prices the whole prompt cold when residency is
    # unmeasured and the measured new tokens when a measured record exists, and
    # attributes the CAPACITY refusal only when neither the deadline nor its
    # deadline-relative safety budget is the binding bound on the same cold
    # price (the temporal deadline refusal is deliberately kept otherwise —
    # the capacity would be redundant there). Let the guard's own decision
    # classify the request instead of re-deriving a size table here, so the
    # promotion can never disagree with the in-loop admission gate about
    # whether a prompt's COLD basis exceeds the deadline capacity
    # (single-implementation contract LP-0MVSLZY470051ZB2 AC3). An
    # uncalibrated capacity stays fail-open (AC5).
    model_name = local_entry.get("llama_model") or ""
    # Measured-basis ETA pricing (LP-0MWRQ6LSV009DVP4 AC1): resolve the measured
    # resident prefix once so the pre-dispatch capacity classifier prices the
    # request exactly as the in-loop admission guard does.
    measured_n_past, _eta_facts = _resolve_eta_residency(
        model_name,
        session_id,
        estimated,
        server_config=(config.get("server", config) if isinstance(config, dict) else None),
        messages=(body_json or {}).get("messages") if isinstance(body_json, dict) else None,
        routing_cached_ratio=cached_ratio,
    )
    try:
        decision = prefill_eta.evaluate_admission(
            config,
            model_name,
            estimated,
            cached_ratio,
            priority,
            # Only a resident prefix resolved for this prompt is measured
            # evidence (LP-0MWM0CT2J006H0RX); a prior-turn ratio alone is a
            # prediction and the guard prices the prompt conservatively.
            residency_measured=(measured_n_past is not None),
            measured_n_past=measured_n_past,
            # Gate warmth evidence (LP-0MXUAJRHO005ROMN): the same ratio and
            # new-token price derived for the routing decision.
            gate_cached_ratio=cached_ratio,
            gate_new_tokens=new_tokens,
        )
    except Exception:  # pragma: no cover - defensive, mirrors the guard
        logger.debug("too-large verdict: admission guard failed", exc_info=True)
        decision = None

    verdict = admission_reserve.local_capacity_verdict(
        decision,
        new_tokens=new_tokens,
        budget_tokens=_cold_prefill_budget_tokens(config),
        estimated_tokens=estimated,
        context_limit=_provider_context_limit(local_entry),
    )
    if verdict.verdict != CAPACITY_TOO_LARGE:
        return chain
    stripped = apply_local_preference(chain, preference, verdict=verdict.verdict)
    if stripped is chain:
        # Remote-less chain: the filter kept it intact so the existing local
        # attempt/deferral/refusal behaviour applies. Nothing to cache — a
        # cached ``too_large`` would change the pin decision.
        return chain
    # A ``too_large`` promotion is a different outcome from a deferral, so it
    # clears the session's deferral budget (LP-0MVUH9PL0005PW90 AC8): the
    # prompt, not the wait, was the problem.
    local_deferral.reset(session_id)
    try:
        setattr(request, "_local_capacity_verdict", verdict)
        setattr(request, "_local_routing_outcome", LOCAL_ROUTING_OUTCOME_PROMOTED)
    except Exception:  # pragma: no cover - stamping is best-effort
        pass
    # Name the reason (LP-0MXMHWQ77004W6LY): without it the per-request outcome
    # line read `outcome=promoted reason=none` and this — the largest lost-local
    # class — was unattributable from the log. The token is the canonical
    # too_large value, so the header, the outcome line and the refusal body can
    # never disagree (the deferral escalation below already does the same).
    _note_local_fallback_reason(request, LOCAL_FALLBACK_TOO_LARGE)
    # No log line here: the single per-request outcome line
    # (LP-0MVSM06Z8003UQTM) reports the stamped outcome.
    return stripped


def _admission_token_evidence(attempt: dict[str, Any], key: str) -> int | None:
    """Read one admission token count from *attempt*, or ``None`` when absent.

    The evidence is threaded from the guard's own decision (never recomputed
    here — LP-0MVNTT4X8009IO2X Constraints), so a refusal advertises exactly
    the numbers the guard compared.
    """
    raw = attempt.get(key)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _refusal_timing_headers(
    timing: RefusalRetryTiming,
    new_tokens: int | None,
    budget_tokens: int | None,
) -> dict[str, str]:
    """Headers for *timing*: ``Retry-After`` only when a retry can help (AC1/AC2).

    An over-budget prompt must carry **no** ``Retry-After`` at all — a delay
    header is what invited the 2026-10-25 retry storm — while the token
    evidence stays on every refusal so the client can compact instead.
    """
    headers: dict[str, str] = {}
    if timing.retry_after is not None:
        headers["Retry-After"] = str(timing.retry_after)
    if new_tokens is not None:
        headers["X-Local-Admission-New-Tokens"] = str(new_tokens)
    if budget_tokens is not None:
        headers["X-Local-Admission-Budget-Tokens"] = str(budget_tokens)
    return headers


def _log_local_only_refusal(
    reason: str | None,
    preference: str | None = None,
    verdict: str | None = None,
    *,
    session: str | None = None,
    provider: str | None = None,
    priority: str | None = None,
    new_tokens: int | None = None,
    budget_tokens: int | None = None,
    eta_prefill_seconds: float | None = None,
    budget_seconds: float | None = None,
) -> None:
    """One attributable line per pin-local refusal (parent AC4/AC5).

    LP-0MVRMC275000R2W6: a pin-local request that ends in the refusal must be
    visible in ``proxy.log`` without correlating headers back to the client, so
    the line names the refusal reason *and* the intent that caused it. Emitted
    by the refusal paths (the shared builder below plus the admission-reject
    refusal) so there is exactly one line per refused request. Never raises:
    observability must not break a refusal.

    LP-0MVSMINPR006SWT6: the refusal builder also passes the capacity
    ``verdict`` (``deferrable`` / ``too_large``) computed once by
    :func:`admission_reserve.local_capacity_verdict`, so the line reports the
    same classification as the 429 body rather than a second guess.

    LP-0MVNTJQVB007QWEZ: the line is the *countable* token for this failure
    class (``decision=reject`` is shared with the ``remote-ok`` fall-through
    that is served remotely), so it also carries the dispatch context
    (``session`` / ``provider`` / ``priority``) and the admission decision's own
    evidence (``new_tokens`` / ``budget_tokens`` / ``eta_prefill_seconds`` /
    ``budget_seconds``) plus the constant ``route=refused``. Every optional key
    is appended only when supplied — a missing value is omitted, never guessed.

    ``preference`` is the *parsed* intent threaded in by the call sites; it
    defaults to ``PREF_LOCAL_ONLY`` so a direct builder caller (and the
    pre-existing log contract) keeps its current spelling.
    """
    try:
        fields = [
            f"reason={reason or LOCAL_ROUTE_UNAVAILABLE}",
            f"preference={preference or PREF_LOCAL_ONLY}",
        ]
        if verdict is not None:
            fields.append(f"verdict={verdict}")
        if session:
            fields.append(f"session={session}")
        if provider:
            fields.append(f"provider={provider}")
        if priority:
            fields.append(f"priority={priority}")
        if new_tokens is not None:
            fields.append(f"new_tokens={int(new_tokens)}")
        if budget_tokens is not None:
            fields.append(f"budget_tokens={int(budget_tokens)}")
        if eta_prefill_seconds is not None:
            fields.append(f"eta_prefill_seconds={round(float(eta_prefill_seconds), 1)}")
        if budget_seconds is not None:
            fields.append(f"budget_seconds={round(float(budget_seconds), 1)}")
        fields.append("route=refused")
        logger.info("local_only_refused %s", " ".join(fields))
    except Exception:  # pragma: no cover - observability is best-effort
        pass


def _refusal_dispatch_context(
    request: Any,
    provider: str | None = None,
    priority: str | None = None,
) -> dict[str, str]:
    """Dispatch context fields for the ``local_only_refused`` line (AC2).

    LP-0MVNTJQVB007QWEZ: a refusal is only attributable if the line names the
    request it refused and the provider that could not serve it. The session is
    resolved from the same ``X-Session-Id`` chain every other line uses; a
    request without one reports ``unknown`` (never an empty value). Best-effort:
    observability must never break a refusal.
    """
    context: dict[str, str] = {}
    try:
        from proxy.session import _resolve_session_id_header

        session_id, _ = _resolve_session_id_header(
            getattr(request, "headers", {}) or {}
        )
        context["session"] = session_id or "unknown"
    except Exception:  # pragma: no cover - attribution is best-effort
        context["session"] = "unknown"
    if provider:
        context["provider"] = provider
    if priority:
        context["priority"] = priority
    return context


def _build_local_only_refusal_response(
    attempt: dict[str, Any] | None,
    config: dict | None = None,
    preference: str | None = None,
    context: dict[str, str] | None = None,
) -> Response:
    """429 for a pin-local request that could not be served locally (AC4).

    Unlike the exhaustion path, this response is produced **while remote
    providers are still available**: the client pinned local, so moving it
    remote would silently violate its intent, and with a ``deferrable``
    capacity verdict the honest answer is a retry timer rather than a
    fall-through (LP-0MVSHXTLS000VMLE). A ``too_large`` request never reaches
    this builder — the pin declines and the remote tiers serve it. The retry story is the shared
    reason→timing decision (:func:`_refusal_retry_timing`), so this path can
    never advertise a different timer from the exhaustion refusal: ETA/occupancy
    reasons carry ``Retry-After`` + ``retry_at``, reasons waiting cannot heal
    carry neither (LP-0MVNTT4X8009IO2X AC1/AC2). Adds
    ``X-Local-Route: refused``.

    This is the **only** builder a pin-local request can be refused with
    (LP-0MVNTJJGX00375VQ AC1/AC2): both the contention-queue/lease
    ``refused_local_only`` branches and the direct free-slot admission guard
    return it, so a pinned client sees one body/header shape and one truthful
    prose whichever path refused it. ``All providers exhausted`` stays reserved
    for :func:`_build_exhausted_response`, i.e. a chain that really did exhaust
    — a pinned request never consults the rest of the chain, so claiming
    exhaustion for its refusal was the 2026-10-25 defect.

    LP-0MVSMINPR006SWT6: this builder is the **only** place in ``provider.py``
    that classifies a refusal, and it delegates that classification to
    :func:`admission_reserve.local_capacity_verdict` — the shared helper is the
    single implementation (parent AC1/AC3). The helper is called *once* here,
    from evidence already on *attempt* (the guard's own ``reason`` /
    ``new_tokens`` / ``budget_tokens``); the one resulting verdict feeds both
    the additive 429 body field and the log line, so the two surfaces cannot
    disagree and no reason table is re-derived here. *preference* is the parsed
    ``X-Local-Preference`` intent, forwarded to the log line only; it defaults
    to ``PREF_LOCAL_ONLY`` so direct unit-test callers keep today's line.
    """
    attempt = attempt or {}
    eta = float(attempt.get("eta_prefill_seconds") or 0.0)
    budget = float(attempt.get("budget_seconds") or 0.0)
    measured_wait = attempt.get("projected_wait_seconds")
    # An occupancy-aware measurement displaces the own-prefill ETA; without one
    # the ETA is the best available wait, and with neither (a guard verdict
    # that never costed a prefill, e.g. ``prefill_budget_exceeded``) the field
    # is omitted rather than reported as a misleading 0 s.
    projected = (
        float(measured_wait)
        if measured_wait is not None
        else (eta if eta > 0.0 else None)
    )
    reason = str(attempt.get("reason") or "eta_exceeds_budget")
    new_tokens = _admission_token_evidence(attempt, "new_tokens")
    budget_tokens = _admission_token_evidence(attempt, "budget_tokens")
    from proxy import admission_reserve

    # Single implementation (parent AC1/AC3): the only verdict computation in
    # ``provider.py`` — a second table or estimator here would be the defect
    # this contract forbids. Evidence comes from the attempt, never recomputed.
    capacity = admission_reserve.local_capacity_verdict(
        reason=reason,
        new_tokens=new_tokens,
        budget_tokens=budget_tokens,
        # Deadline capacity evidence (LP-0MW957RB3000ER79): threaded from the
        # guard decision so a capacity refusal classifies ``too_large`` even
        # under a coarse fallback reason, and never advertises a retry timer
        # (LP-0MWFN1DIL002TTSP AC2).
        deadline_capacity_tokens=_admission_token_evidence(
            attempt, "deadline_capacity_tokens"
        ),
        capacity_priced_tokens=_admission_token_evidence(
            attempt, "capacity_priced_tokens"
        ),
        deadline_capacity_calibrated=bool(
            attempt.get("deadline_capacity_calibrated", False)
        ),
    )
    timing = _refusal_retry_timing(
        reason,
        eta_prefill_seconds=eta,
        budget_seconds=budget,
        projected_wait_seconds=(
            float(measured_wait) if measured_wait is not None else None
        ),
        advertised_retry_after=attempt.get("retry_after_s"),
        config=config,
    )
    payload: dict[str, Any] = {
        "error": "Local admission refused",
        "code": EXHAUSTION_CODE_LOCAL_ADMISSION,
        "detail": (
            "local admission refused: the request is pinned to the local route "
            "(X-Local-Preference: local-only / local-preferred) and the local "
            "capacity guard refused it; no remote provider was used"
        ),
        "reason": reason,
        # Additive only (parent AC2/AC3): every pre-existing field and header
        # keeps its exact value; ``verdict`` is the one new key.
        "verdict": capacity.verdict,
        "eta_prefill_seconds": eta,
        "budget_seconds": budget,
        "retryable": timing.retryable,
        "retry_after": timing.retry_after,
        "suggested_action": _refusal_suggested_action(timing),
    }
    if projected is not None:
        payload["projected_wait_seconds"] = projected
    if timing.retry_at is not None:
        payload["retry_at"] = timing.retry_at
    if new_tokens is not None:
        payload["new_tokens"] = new_tokens
    if budget_tokens is not None:
        payload["budget_tokens"] = budget_tokens
    # Bounded deferral (LP-0MVUH9PL0005PW90 AC3): the refusal advertises the
    # budget it just spent, so the client can compact or switch preference
    # instead of discovering the escalation by surprise. Purely additive —
    # appended after every pre-existing key, and absent for a non-retryable
    # refusal, a keyless request and the disabled knob.
    payload.update(
        _deferral_budget_body_fields((context or {}).get("session"), timing, config)
    )
    headers = {
        "Cache-Control": "no-store",
        "X-Local-Admission": "reject",
        "X-Local-Admission-Eta": f"{eta:.1f}",
        "X-Local-Admission-Budget": f"{budget:.1f}",
        "X-Local-Route": "refused",
        "X-Local-Fallback-Reason": reason,
    }
    headers.update(_refusal_timing_headers(timing, new_tokens, budget_tokens))
    # One line per refusal, naming the reason the client is told about, the
    # intent that produced it and the verdict computed above (parent AC4).
    _log_local_only_refusal(
        reason,
        preference=preference,
        verdict=capacity.verdict,
        session=(context or {}).get("session"),
        provider=(context or {}).get("provider"),
        priority=(context or {}).get("priority"),
        new_tokens=new_tokens,
        budget_tokens=budget_tokens,
        eta_prefill_seconds=eta,
        budget_seconds=budget,
    )
    return Response(
        content=json.dumps(payload).encode("utf-8"),
        status_code=429,
        media_type="application/json",
        headers=headers,
    )


def _response_is_chain_exhaustion(response: Any) -> bool:
    """True when *response* is a chain-exhaustion response, not an upstream error.

    Exhaustion responses are built by :func:`_build_exhausted_response` (and its
    admission-refusal variant) and are the only error responses carrying one of
    the stable :data:`_EXHAUSTION_RESPONSE_CODES`. Read-only: the response is
    inspected, never modified. Never raises — a body that cannot be read simply
    classifies as "not exhaustion".
    """
    try:
        headers = getattr(response, "headers", None)
        if headers is None:
            return False
        if headers.get("X-Provider"):
            # A provider served (or answered) this response: whatever the body
            # says, the chain did not exhaust.
            return False
        if int(getattr(response, "status_code", 200) or 200) < 400:
            return False
        body = getattr(response, "body", None)
        if not body:
            return False
        payload = json.loads(body)
        return (
            isinstance(payload, dict)
            and payload.get("code") in _EXHAUSTION_RESPONSE_CODES
        )
    except Exception:  # pragma: no cover - classification is best-effort
        return False


def _local_routing_outcome_for_response(response: Any, request) -> str:
    """Resolve the outcome the per-request line reports (one closed value).

    The stamped outcome wins: a pin refusal, deferral or promotion is known at
    its decision point and is more specific than what the response alone shows
    (a promoted request is *served* remotely but its outcome is ``promoted``).
    Everything else is classified from the response the top-level return is
    about to hand back, so ``local`` / ``remote`` / ``exhausted`` need no extra
    stamping inside either dispatch loop — which is what keeps the line emitted
    exactly once per request rather than once per cycle (AC5).
    """
    stamped = getattr(request, "_local_routing_outcome", None)
    if stamped:
        return stamped
    headers = getattr(response, "headers", None) or {}
    route = headers.get("X-Local-Route")
    if route == "refused":
        # A refusal that did not stamp an outcome is either a pin refusal (the
        # client's intent was honoured) or the admission-refusal exhaustion
        # variant reached by a client that never asked to be pinned — the one
        # pin predicate decides, so the line never claims a pin that was not
        # there.
        if _local_preference_pins_local(request):
            return LOCAL_ROUTING_OUTCOME_PINNED
        return LOCAL_ROUTING_OUTCOME_EXHAUSTED
    if _response_is_chain_exhaustion(response):
        return LOCAL_ROUTING_OUTCOME_EXHAUSTED
    if route == "local":
        return LOCAL_ROUTING_OUTCOME_LOCAL
    return LOCAL_ROUTING_OUTCOME_REMOTE


def _local_routing_reason_for_response(response: Any, request) -> str:
    """Resolve the reason token the per-request line reports (or ``none``).

    A refusal already names the exact canonical token the client is told, so the
    response header wins there — the request's own ``_local_fallback_reason``
    can be a coarser interim token (``local_admission_guard``) than the reason
    the refusal body and header carry (``eta_exceeds_budget_direct``), and the
    line must agree with the refusal it describes (AC2). Every other outcome
    reports the reason the request recorded, or ``none`` when it recorded none
    (a promotion or a clean local serve has no skip reason).
    """
    headers = getattr(response, "headers", None) or {}
    if headers.get("X-Local-Route") == "refused":
        return (
            headers.get("X-Local-Fallback-Reason")
            or getattr(request, "_local_fallback_reason", None)
            or "none"
        )
    return getattr(request, "_local_fallback_reason", None) or "none"


def _log_local_preference_resolved(
    response: Any, request, model_config: dict | None
) -> None:
    """Emit the single per-request routing-outcome line (best-effort).

    One line per **request**, never per cycle, per skip branch or per refusal
    builder: it is called only from :func:`_stamp_local_route_headers`, the
    top-level return choke point both entries reach exactly once after
    ``_run_chain_cycles()``, so a chain-hold retry that runs several cycles still
    produces one line (AC5).

    The line names the **resolved** preference (``request._local_preference``,
    the value the canonical parser cached — so a legacy ``local-only`` header is
    reported as ``local-preferred``, AC3), the outcome and the recorded reason
    token (``none`` when the request recorded none), so an operator can tell a
    deferral (``outcome=deferred reason=fallback_after_queue``) from chain
    exhaustion (``outcome=exhausted``) without correlating per-skip lines
    (AC2).

    For a local refusal that led to a remote fallback (or a refusal outcome),
    the line additionally names the precise governing reason and the token
    counts the refusal compared (``governing_reason=`` / ``estimated_tokens=`` /
    ``new_tokens=`` / ``budget_tokens=``). New fields are additive: the
    pre-existing ``reason=`` keeps its coarse token (e.g.
    ``local_admission_guard``) so existing consumers keep parsing the line.

    Side-effect free by contract (AC4): wrapped in ``try/except`` and it never
    touches the response, so observability can never break or alter a request.
    """
    try:
        preference = _request_local_preference(request)
        outcome = _local_routing_outcome_for_response(response, request)
        reason = _local_routing_reason_for_response(response, request)
        extra = ""
        if (
            reason != "none"
            and outcome != LOCAL_ROUTING_OUTCOME_LOCAL
        ):
            fields = _local_refusal_log_fields(request, reason=reason)
            if fields:
                extra = " " + " ".join(
                    f"{key}={fields[key]}"
                    for key in LOCAL_REFUSAL_LOG_FIELDS
                    if key in fields
                )
        try:
            _queued_duration_s = getattr(
                request, REMOTE_OK_QUEUED_DURATION_ATTR, None
            )
        except Exception:
            _queued_duration_s = None
        if _queued_duration_s is not None:
            extra = (
                f"{extra} queued=true "
                f"queued_duration_s={float(_queued_duration_s):.2f}"
            )
        session_id = "unknown"
        try:
            from proxy.session import _resolve_session_id_header

            session_id, _ = _resolve_session_id_header(
                getattr(request, "headers", {}) or {}
            )
        except Exception:
            session_id = "unknown"
        logger.info(
            "local_preference_resolved preference=%s outcome=%s reason=%s%s "
            "session=%s model=%s",
            preference,
            outcome,
            reason,
            extra,
            session_id or "unknown",
            (model_config or {}).get("name") or "unknown",
        )
    except Exception:  # pragma: no cover - emission is best-effort
        logger.debug("local preference resolution line failed", exc_info=True)


def _stamp_local_route_headers(
    response: Response, request, model_config: dict
) -> Response:
    """Add ``X-Local-Route`` / ``X-Local-Fallback-Reason`` and log the outcome.

    Single choke point on the top-level return path so local success, remote
    success, refusal and exhaustion are all covered (LP-0MVIKPCSG002B0NL AC6).
    A response that already carries the route header (a pin-local refusal) is
    left untouched; every other response is classified by the ``X-Provider``
    that served it.

    This is also the single emission point for the per-request routing-outcome
    line (LP-0MVSM06Z8003UQTM): both entries call this exactly once, *after*
    ``_run_chain_cycles()``, so exactly one
    ``local_preference_resolved preference=… outcome=… reason=…`` line is
    emitted per request. The outcome is **stamped on the request at the decision
    point that produced it** (pin refusal, deferral, promotion) and only
    classified from the response for the three outcomes that have no branch of
    their own (``local`` / ``remote`` / ``exhausted``) — logging at each branch
    would emit one line per cycle, per skip and per refusal builder, which is
    exactly the correlation work this line exists to remove. Emission is
    best-effort and never mutates the response, so the line can never change
    behaviour (AC4).
    """
    try:
        from proxy import admission_reserve

        stamped = admission_reserve.stamp_route_headers(
            response,
            model_config,
            fallback_reason=getattr(request, "_local_fallback_reason", None),
        )
    except Exception:  # pragma: no cover - header stamping is best-effort
        logger.debug("route header stamping failed", exc_info=True)
        stamped = response
    # A local serve clears the session's deferral budget (LP-0MVUH9PL0005PW90
    # AC8): the wait it was being asked to retry has been answered. Read from
    # the *stamped* route rather than from the dispatch path so every local
    # success (either cycle, direct or compaction-rescued) resets exactly once.
    try:
        if getattr(stamped, "headers", {}).get("X-Local-Route") == "local":
            from proxy.session import _resolve_session_id_header

            raw_headers = getattr(request, "headers", {}) or {}
            try:
                lookup = {
                    str(key).lower(): value for key, value in raw_headers.items()
                }
            except Exception:
                lookup = raw_headers
            resolved, _source = _resolve_session_id_header(lookup)
            local_deferral.reset(resolved)
    except Exception:  # pragma: no cover - bookkeeping must not break the request
        logger.debug("deferral budget reset on local success failed", exc_info=True)
    _log_local_preference_resolved(stamped, request, model_config)
    return stamped


#: ``X-Local-Fallback-Reason`` tokens the pin-local choke point emits when
#: the request recorded no skip reason (LP-0MVRMC1L3006F0F3). ``_note_local_fallback_reason()``
#: is the primary source; these two defaults keep the structural refusal
#: attributable when an exit left no reason behind:
#:
#: - ``local_only_no_local_route`` — the model's chain has no local entry at
#:   all, so there was no local route to skip (planned-AC1 reading made
#:   explicit in LP-0MVRMC1W6003MV3Y).
#: - ``local_route_unavailable`` — a local entry existed but was skipped
#:   without recording a reason (a chain-resolution skip inside
#:   ``_resolve_provider_with_exclusions``, e.g. cooldown/quota/window; the
#:   sibling LP-0MVRMC1W6003MV3Y pins the per-branch vocabulary and narrows
#:   this generic fallback).

def _canonical_local_fallback_reason(token: str) -> str:
    """Resolve *token* against the canonical reason-token table (AC1).

    The table lives in :mod:`proxy.admission_reserve` (the module that owns
    the header) so every surface draws from one place; importing it lazily
    keeps this module's import graph free of a new module-level dependency
    while still failing loudly on a token the table does not know.
    """
    from proxy import admission_reserve

    return admission_reserve.canonical_local_fallback_reason(token)


LOCAL_ONLY_NO_LOCAL_ROUTE = _canonical_local_fallback_reason(
    "local_only_no_local_route"
)
LOCAL_ROUTE_UNAVAILABLE = _canonical_local_fallback_reason(
    "local_route_unavailable"
)

#: Chain-resolution skip tokens (LP-0MVRMC1W6003MV3Y AC2): the same strings
#: the ``reason=`` log fields carry, so a skip can be attributed verbatim.
SKIP_REASON_LOCAL_PROVIDER_COOLDOWN = _canonical_local_fallback_reason(
    "local_provider_cooldown"
)
SKIP_REASON_QUOTA_HARD_STOP = _canonical_local_fallback_reason("quota_hard_stop")
SKIP_REASON_USAGE_LIMIT_RESET_PENDING = _canonical_local_fallback_reason(
    "usage_limit_reset_pending"
)
SKIP_REASON_OUTSIDE_AVAILABLE_WINDOW = _canonical_local_fallback_reason(
    "outside_available_window"
)

#: Lease-active continue token: expected local contention, which used to fall
#: through to remote with no recorded reason at all.
SKIP_REASON_LOCAL_LEASE_ACTIVE = _canonical_local_fallback_reason(
    "local_lease_active"
)

#: Reason-scoped local 5xx release (LP-0MVWFKESK0005G61): the measured
#: cache-deficit abort released the dispatch because this *prompt* cannot be
#: served in time, not because local is unhealthy. The token names that detour
#: on the request so a log reader can tell it apart from a genuine local fault
#: and from the entry-wide ``local_provider_cooldown`` it replaces.
SKIP_REASON_MEASURED_CACHE_DEFICIT = _canonical_local_fallback_reason(
    MEASURED_CACHE_DEFICIT_REASON
)

#: Thrash-gate refusal tokens (LP-0MVXSSYTN001TBW5): the router's post-deadline
#: local gate refused this request's dispatch because the request itself is
#: already terminal for local (``post_deadline_terminal``) or because the
#: session/prompt is inside its post-deadline window
#: (``prefill_thrash_cooldown``). Both are verdicts on the request, not on
#: local's health — a neighbour's aborted prompt must never become a 60 s
#: entry-wide outage. Spelled as literals here (and in router_helpers, which
#: owns the gate) because ``router_helpers`` imports ``provider`` lazily: the
#: drift guard is a test asserting these keys equal the gate's own constants.
SKIP_REASON_POST_DEADLINE_TERMINAL = _canonical_local_fallback_reason(
    "post_deadline_terminal"
)
SKIP_REASON_PREFILL_THRASH_COOLDOWN = _canonical_local_fallback_reason(
    "prefill_thrash_cooldown"
)

#: Local-dispatch markers (``X-Local-Dispatch-Reason``) that name a *deferral*
#: rather than a local fault, mapped to the skip/canonical reason token the
#: fallback loop records and logs. The deferral is reason-scoped: a marker that
#: is absent or not listed here keeps the pre-existing entry quarantine.
DEFERRABLE_LOCAL_DISPATCH_REASONS: dict[str, str] = {
    MEASURED_CACHE_DEFICIT_REASON: SKIP_REASON_MEASURED_CACHE_DEFICIT,
    "post_deadline_terminal": SKIP_REASON_POST_DEADLINE_TERMINAL,
    "prefill_thrash_cooldown": SKIP_REASON_PREFILL_THRASH_COOLDOWN,
}

#: Local-route exits whose retry hint is a *real* availability expiry rather
#: than the ETA formula (LP-0MVQ23B80009OZ9V AC1–AC4). An exit records the
#: expiry it measured via ``_note_local_fallback_reason(..., retry_after_s=)``;
#: the chain-resolution reasons are recomputed from the live cooldown / reset /
#: window state at refusal time because no expiry reaches the request through
#: the ``reason_sink`` callback.
REAL_EXPIRY_FALLBACK_REASONS = frozenset({
    SKIP_REASON_LOCAL_PROVIDER_COOLDOWN,
    SKIP_REASON_USAGE_LIMIT_RESET_PENDING,
    SKIP_REASON_OUTSIDE_AVAILABLE_WINDOW,
    SKIP_REASON_LOCAL_LEASE_ACTIVE,
    SKIP_REASON_PREFILL_THRASH_COOLDOWN,
    "fallback_after_queue",
})


def _compute_local_retry_after(
    model_config: dict | None,
    config: dict | None = None,
    now_utc: datetime | None = None,
) -> int:
    """Real seconds until a local entry is usable again (AC2).

    The local-scoped counterpart of :func:`_compute_retry_after`: it reads the
    same real state (entry cooldown ``_provider_unavailable_until``, usage-limit
    quarantine ``_usage_reset_at``, ``available_times`` window edges) but only
    for ``type: local`` entries, so a refusal never advertises a remote
    provider's cooldown the client is forbidden from using. Returns ``0`` when
    no local entry has a pending expiry (an unknown wait, not an instant one).
    """
    candidates: list[float] = []
    for p in (model_config or {}).get("providers") or []:
        if not isinstance(p, dict) or p.get("type") != "local":
            continue
        cooldown_key = _entry_cooldown_key(p)
        if cooldown_key is not None:
            remaining = _provider_cooldown_remaining(cooldown_key)
            if remaining > 0:
                candidates.append(float(remaining))
        reset_remaining = _usage_reset_remaining(_usage_limit_account_key(p))
        if reset_remaining > 0:
            candidates.append(float(reset_remaining))
        window = _seconds_until_next_window(p, now_utc=now_utc, config=config)
        if window is not None and window > 0:
            candidates.append(float(window))
    if not candidates:
        return 0
    return int(max(candidates))


def _local_lease_retry_after_seconds(
    config: dict | None, endpoint: str | None = None
) -> int:
    """Real seconds until a held local dispatch lease is released (AC3).

    The live dispatch record's ``expires_at`` is the truthful remainder; when
    no record is visible (an anonymous/legacy dispatch, or a unit test) the
    configured ``local_dispatch_lease_timeout_seconds`` — the same bound
    :func:`proxy.router_helpers._get_lease_timeout_seconds` reports — is the
    best available answer. ``0`` means no lease expiry could be resolved.
    """
    try:
        import proxy.server as _srv
        from proxy.router_helpers import _get_lease_timeout_seconds
    except Exception:  # pragma: no cover - imports are always available
        return 0
    now = time.monotonic()
    remaining: list[float] = []
    try:
        records = getattr(_srv, "local_dispatch_records", None) or {}
        for key, record in list(records.items()):
            if not isinstance(record, dict):
                continue
            # Endpoint-aware records are keyed (endpoint, session): a lease on
            # ANOTHER local backend says nothing about this one.
            if (
                endpoint
                and isinstance(key, tuple)
                and key
                and key[0]
                and key[0] != endpoint
            ):
                continue
            expires_at = float(record.get("expires_at") or 0.0)
            if not record.get("active") and expires_at <= now:
                continue
            remaining.append(max(0.0, expires_at - now))
    except Exception:  # pragma: no cover - defensive
        remaining = []
    if remaining:
        return max(1, int(math.ceil(max(remaining))))
    try:
        configured = _get_lease_timeout_seconds(
            type("_LeaseConfigView", (), {"config": config})()
        )
    except Exception:  # pragma: no cover - defensive
        return 0
    if configured <= 0:
        return 0
    return max(1, int(math.ceil(configured)))


def _contention_queue_expiry_seconds(config: dict | None) -> int:
    """The contention-queue wait window, in seconds (AC4).

    A request that exits the queue has spent (or been refused) that window; a
    retry that ignores it would spend the same window again, so the window is
    the honest retry hint. Resolved through the router's own config helper so
    the advertised value is the clamped value the queue actually used.
    """
    try:
        from proxy.router import _get_contention_queue_config

        server_cfg = (
            config.get("server", config) if isinstance(config, dict) else {}
        )
        max_wait = float(_get_contention_queue_config(server_cfg)["max_wait_seconds"])
    except Exception:  # pragma: no cover - defensive
        return 0
    if max_wait <= 0:
        return 0
    return max(1, int(math.ceil(max_wait)))


def _contention_queue_wait_budget_seconds(
    config: dict | None, already_waited_seconds: float | None
) -> float:
    """Queue wait budget left for a *second* wait in the same turn (AC2).

    LP-0MVV29Y1M004GAW0: one request can reach the contention queue twice in a
    single turn — the ``local_concurrency_limit`` gate and then the
    ``local_lease_active`` retry after the local dispatch was denied. Charging
    each wait the full ``contention_queue_max_wait_seconds`` lets a turn spend
    up to twice the configured budget, which inflates both the abandoned-wait
    denominator and the client's latency.

    The spent wait is *measured* (``_contention_queue_wait_seconds``), so the
    second wait is bounded by the remainder of the same window — never a fresh
    budget, and never more than the configured cap. A spent wait that already
    consumed the window yields ``0.0``: the queue then expires the wait
    immediately (``cause=queue_wait_expired``) instead of parking the request
    for another full window.

    Returns a float because the bound is the clamped config value the queue
    itself uses; :func:`_contention_queue_remaining_seconds` stays the
    whole-second ``Retry-After`` projection of the same window.
    """
    try:
        from proxy.router import _get_contention_queue_config

        server_cfg = (
            config.get("server", config) if isinstance(config, dict) else {}
        )
        window = float(_get_contention_queue_config(server_cfg)["max_wait_seconds"])
    except Exception:  # pragma: no cover - defensive
        return 0.0
    try:
        spent = max(0.0, float(already_waited_seconds or 0.0))
    except (TypeError, ValueError):
        spent = 0.0
    return max(0.0, window - spent)


def _remote_ok_warm_queue_max_wait_seconds(config: dict | None) -> float:
    """Resolve the configured warm-cache ``remote-ok`` wait budget (AC4)."""
    try:
        from proxy.router import _get_remote_ok_warm_queue_max_wait_seconds

        server_cfg = (
            config.get("server", config) if isinstance(config, dict) else {}
        )
        return float(_get_remote_ok_warm_queue_max_wait_seconds(server_cfg))
    except Exception:  # pragma: no cover - defensive
        return 0.0


def _remote_ok_warm_queue_budget_seconds(
    config: dict | None, already_waited_seconds: float | None
) -> float:
    """Wait budget left for a warm-cache ``remote-ok`` request (AC4/AC1).

    Resolves ``remote_ok_warm_queue_max_wait_seconds`` (shipped default 45 s,
    ``0`` disables). The warm remote-ok budget is independent of
    ``contention_queue_max_wait_seconds`` so raising it for warm work sessions
    does not widen every other queue waiter's wait. The turn's already-spent
    queue wait is deducted so one turn still spends at most one budget.
    """
    try:
        from proxy.router import _get_remote_ok_warm_queue_max_wait_seconds

        server_cfg = (
            config.get("server", config) if isinstance(config, dict) else {}
        )
        window = float(
            _get_remote_ok_warm_queue_max_wait_seconds(server_cfg)
        )
        if window <= 0:
            return 0.0
    except Exception:  # pragma: no cover - defensive
        return 0.0
    try:
        spent = max(0.0, float(already_waited_seconds or 0.0))
    except (TypeError, ValueError):
        spent = 0.0
    return max(0.0, window - spent)


def _contention_queue_remaining_seconds(
    config: dict | None, elapsed_wait_seconds: float | None
) -> int:
    """Queue wait budget still measurable after a queue exit (AC6).

    LP-0MVSM06BK008FZUE: a deferral ends when the contention queue hands the
    request back — its wait budget expired, or the depth cap refused to
    enqueue it. Both exits know *how much of the window they consumed*
    (``elapsed_wait_seconds``), so the honest retry hint is the remainder of
    that window rather than a re-derived estimate:

    - a depth-cap exit never started the clock, so the whole window remains;
    - a wait-budget expiry has consumed the window, so the 1 s floor is all
      that is left (``_refusal_retry_timing`` clamps the same way).

    The remainder is ceiling-rounded because the queue itself accounts in
    whole seconds and a client must not retry a fraction of a second early.
    ``_contention_queue_expiry_seconds`` supplies the clamped window the queue
    actually used, so this can never advertise more than the configured bound.
    """
    window = _contention_queue_expiry_seconds(config)
    try:
        elapsed = max(0.0, float(elapsed_wait_seconds or 0.0))
    except (TypeError, ValueError):
        elapsed = 0.0
    if window <= 0:
        return 1
    return max(1, int(math.ceil(window - elapsed)))


def _cold_prefill_budget_tokens(config: dict | None) -> int:
    """The flat cold-prefill token cap, for refusal token evidence (AC5)."""
    try:
        from proxy.prefill_eta import resolve_config

        return int(resolve_config(config).cold_prefill_budget_tokens)
    except Exception:  # pragma: no cover - defensive
        return 0


def _local_refusal_retry_after_s(
    request, reason: str | None, model_config: dict | None, config: dict | None
) -> int | None:
    """Real expiry (seconds) behind a non-admission local-route exit (AC1).

    The exit's own measurement wins (a lease remainder, a queue window, the
    thrash-cooldown remainder). A chain-resolution exit records no expiry on
    the request, so it is recomputed from live local availability state. Every
    other reason — ETA/occupancy and the not-time-retryable causes — returns
    ``None`` so the shared timing decision is left untouched.
    """
    recorded = getattr(request, LOCAL_FALLBACK_RETRY_AFTER_ATTR, None)
    if recorded is not None:
        try:
            return max(1, int(recorded))
        except (TypeError, ValueError):
            pass
    if reason in REAL_EXPIRY_FALLBACK_REASONS:
        recomputed = _compute_local_retry_after(model_config, config)
        if recomputed > 0:
            return recomputed
    return None


async def _stamp_local_routing_token_evidence(
    request, body_json, model_config, config, routing_estimate
) -> None:
    """Stamp routing token evidence for a pin-local refusal (AC5).

    Called only when a refusal is actually being built — the choke point has
    already decided not to dispatch — so the tokenizer pass this may trigger
    is paid at most once per refused request (never on the dispatch path).
    The admission guard's own evidence is left alone when a decision exists:
    it is the more specific record of what was compared.
    """
    if getattr(request, "_local_admission_decision", None) is not None:
        return
    if getattr(request, LOCAL_FALLBACK_TOKEN_EVIDENCE_ATTR, None):
        return
    if routing_estimate is None:
        return
    local_model = ""
    for entry in (model_config.get("providers") or []):
        if isinstance(entry, dict) and entry.get("type") == "local":
            local_model = entry.get("llama_model", "") or ""
            break
    else:
        # No local entry in the chain: the cold-prefill budget is meaningless
        # evidence, and pricing the prompt would be wasted work.
        return
    try:
        estimated = await routing_estimate.get()
        if estimated <= 0:
            return
        try:
            from proxy.session import _resolve_session_id_header

            session_id, _ = _resolve_session_id_header(
                getattr(request, "headers", {}) or {}
            )
        except Exception:
            session_id = None
        server_config = (
            config.get("server", config) if isinstance(config, dict) else None
        )
        ratio = expected_cached_ratio(
            local_model,
            session_id,
            estimated,
            body_json.get("messages") if isinstance(body_json, dict) else None,
            server_config=(
                server_config if isinstance(server_config, dict) else None
            ),
        )
        _note_local_token_evidence(
            request,
            estimated_tokens=estimated,
            new_tokens=int(estimated * (1 - ratio)),
            budget_tokens=_cold_prefill_budget_tokens(config),
        )
    except Exception:  # pragma: no cover - evidence is best-effort
        logger.debug("local refusal token evidence unavailable", exc_info=True)


def _build_deferral_refusal_response(
    request,
    config: dict | None,
    preference: str | None,
    reason: str,
    *,
    retry_after_s: int | float | None = None,
    elapsed_wait_seconds: float | None = None,
    provider: str | None = None,
    priority: str | None = None,
) -> Response | None:
    """End a spent local deferral in the retryable 429 (parent AC3/AC6).

    LP-0MVSM06BK008FZUE: with ``X-Local-Preference: local-preferred`` and a
    ``deferrable`` capacity verdict the request *waited* in the contention
    queue — so a queue exit is the end of that deferral, not a licence to
    promote a fits-local request to a paid provider (parent assumption A2).
    Both queue exits (wait budget expired, depth cap refusing to enqueue) and
    the ``local_lease_active`` exit funnel through here, which

    - refuses **before** the next candidate is resolved and before any
      remote dispatch, attempt, cooldown or usage-limit state is written, so
      the request is enqueued at most once and takes no lease it will not use;
    - builds the single refusal payload in
      :func:`_build_local_only_refusal_response` (the one place that
      classifies a refusal), so the header and body agree on *reason* and the
      verdict stays ``deferrable``;
    - supplies the *measured* expiry through ``advertised_retry_after`` so
      ``Retry-After`` / ``retry_at`` come from
      :func:`_refusal_retry_timing` and name the real wait instead of a
      re-derived estimate.

    Returns ``None`` — leaving the caller's pre-existing ``continue`` exactly
    as it was — when the request is not pinned to local (``remote-ok`` /
    ``remote-ok`` / absent header keep today's fall-through) or when its
    verdict is ``too_large`` (waiting cannot help; that request is promoted to
    the remote tiers by the sibling chain-stripping slice, never refused for
    local capacity).
    """
    if not _local_preference_pins_local(request, preference):
        return None
    attempt: dict[str, Any] = {"reason": reason}
    if retry_after_s is not None:
        attempt["retry_after_s"] = retry_after_s
    if elapsed_wait_seconds is not None:
        attempt["elapsed_wait_seconds"] = round(float(elapsed_wait_seconds), 3)
    response = _build_local_only_refusal_response(
        attempt,
        config,
        preference=preference,
        # A spent deferral has no provider in scope by name, but the session
        # still attributes the refusal (LP-0MVNTJQVB007QWEZ AC2).
        context=_refusal_dispatch_context(
            request, provider=provider, priority=priority
        ),
    )
    # The deferral outcome is stamped where the deferral ends, so the single
    # per-request line can tell a spent deferral (``deferred``) from chain
    # exhaustion (``exhausted``) without correlating per-skip lines
    # (LP-0MVSM06Z8003UQTM AC2).
    _stamp_local_routing_outcome(request, LOCAL_ROUTING_OUTCOME_DEFERRED)
    return response


async def _build_local_only_refusal_for_remote(
    request,
    provider_cfg: dict,
    model_config: dict,
    config: dict,
    preference: str,
    routing_estimate=None,
    body_json: dict | None = None,
) -> Response | None:
    """The pin-local choke point: refuse before any non-local dispatch.

    LP-0MVRMC1L3006F0F3 (parent AC1/AC2): with a pin-local ``X-Local-Preference``
    — the canonical ``local-preferred``, including a legacy ``local-only``
    header normalised to it by :func:`admission_reserve.parse_preference`
    (LP-0MVSHWYVE005MS16 AC5) — the dispatch loop must NEVER hand the request
    to a non-local provider, regardless of which skip branch the local route
    took — the structural analogue of the capacity promotion being enforced by
    ``apply_local_preference()`` (intent enforced by structure, not by
    remembering to patch each ``continue``). Called at the head of both
    dispatch cycles immediately after the next candidate provider is resolved;
    when the candidate is not local and the client is pin-local it returns
    the refusal built from the skip reason already recorded on the request by
    :func:`_note_local_fallback_reason`, so no existing ``continue`` path is
    edited and the loop returns the refusal before the first remote dispatch.

    The refusal's ``X-Local-Fallback-Reason`` is that recorded reason; when
    the exit recorded none (a chain-resolution skip in
    ``_resolve_provider_with_exclusions``, or a chain with no local entry at
    all) the refusal is attributed with the stable fallback tokens above — the
    sibling reason-token item (LP-0MVRMC1W6003MV3Y) pins the per-branch
    vocabulary and narrows the generic fallback.

    Inert for a local candidate (the request still completes locally) and,
    through the single pin predicate
    :func:`_local_preference_pins_local`, for ``remote-ok`` / absent header /
    ``remote-ok`` clients, so AC3 byte-compatibility is preserved and a
    ``remote-ok`` request keeps the local route (it falls through at the
    admission decision instead — LP-0MVUH9OYZ007GMWF AC1/AC4). The predicate
    also declines the pin when the request's
    capacity verdict is ``too_large`` (LP-0MVSLZY470051ZB2 AC4): a prompt that
    outgrows the local serving envelope is never refused for local capacity —
    it falls through to the remote tiers. The refusal is terminal for the
    request: no attempt/cooldown/budget state is written and the request is
    never enqueued, so the response is stamped exactly once and no
    contention-queue slot/lease is leaked.

    The refusal's retry story is reason-driven: a non-admission exit advertises
    the real expiry it recorded (or one recomputed from live local availability
    state), the ETA/occupancy reasons keep the projected-wait timer, and the
    not-time-retryable reasons carry no timer at all
    (LP-0MVQ23B80009OZ9V AC1–AC5). Token evidence is added for a
    chain-resolution refusal so the client can size a compaction.

    Single-implementation contract (LP-0MVSMINPR006SWT6 AC1/AC6): this choke
    point does **not** classify the refusal itself — it forwards the parsed
    *preference* and the evidence it already gathered to
    :func:`_build_local_only_refusal_response`, which is the one place that
    consults :func:`admission_reserve.local_capacity_verdict`. Both dispatch
    cycles therefore reach the same single verdict computation.
    """
    if not _local_preference_pins_local(request, preference):
        return None
    if provider_cfg.get("type", "remote") == "local":
        return None
    if _deferral_escalation_applies(request, model_config, config, preference):
        # The session already spent its retryable-refusal budget: refuse
        # nothing, let this (non-local) candidate serve the request. The
        # escalation token is stamped on the request, so the response names
        # ``deferral_refusals_exhausted`` rather than a deferral reason
        # (LP-0MVUH9PL0005PW90 AC5/AC6).
        return None
    reason = getattr(request, "_local_fallback_reason", None)
    if not reason:
        has_local_entry = any(
            isinstance(entry, dict) and entry.get("type") == "local"
            for entry in (model_config.get("providers") or [])
        )
        reason = (
            LOCAL_ONLY_NO_LOCAL_ROUTE
            if not has_local_entry
            else LOCAL_ROUTE_UNAVAILABLE
        )
    # Non-admission retry timing (AC1–AC4): resolve the real expiry BEFORE
    # re-recording the reason — recording clears a stale expiry by default, so
    # the exit's own measurement would otherwise be lost here.
    retry_after_s = _local_refusal_retry_after_s(
        request, reason, model_config, config
    )
    _note_local_fallback_reason(request, reason, retry_after_s)
    # Token evidence (AC5/parent AC4) when no admission decision supplies it,
    # e.g. a chain-resolution skip (cooldown) or ``context_too_large``.
    await _stamp_local_routing_token_evidence(
        request, body_json, model_config, config, routing_estimate
    )
    attempt: dict[str, Any] = {"reason": reason}
    # Routing token evidence (AC5): a chain-resolution skip such as
    # ``context_too_large`` carries the numbers the routing probe actually used,
    # so the client can size a compaction instead of waiting for a timer that
    # cannot help.
    token_evidence = getattr(request, LOCAL_FALLBACK_TOKEN_EVIDENCE_ATTR, None)
    if isinstance(token_evidence, dict):
        attempt.update(token_evidence)
    decision = getattr(request, "_local_admission_decision", None)
    if decision is not None:
        attempt.update(_local_admission_evidence(decision))
    if retry_after_s is not None:
        attempt["retry_after_s"] = retry_after_s
    # The parsed intent is threaded through so the single refusal line names the
    # preference that actually caused the refusal (LP-0MVSMINPR006SWT6 AC4);
    # the builder computes the verdict exactly once and never re-derives it.
    # The dispatch context (session + the provider the chain resolved) is
    # threaded too, so the refusal is attributable from the log line alone
    # (LP-0MVNTJQVB007QWEZ AC2).
    response = _build_local_only_refusal_response(
        attempt,
        config,
        preference=preference,
        context=_refusal_dispatch_context(
            request, provider=(provider_cfg or {}).get("name")
        ),
    )
    # Pin refusal: the client's intent was honoured and the request was not
    # promoted (LP-0MVSM06Z8003UQTM).
    _stamp_local_routing_outcome(request, LOCAL_ROUTING_OUTCOME_PINNED)
    return response


async def _prefill_admission_guard(
    config: dict,
    provider_cfg: dict,
    estimated_tokens: int,
    session_id: str | None,
    priority: str | None = None,
    messages: list | None = None,
    max_local: int = 1,
    endpoint: str | None = None,
    reason_label: str | None = None,
    free_slot: bool = False,
    capacity_admitted: bool = False,
    last_resort_admitted: bool = False,
    routing_cached_ratio: float | None = None,
    routing_new_tokens: int | None = None,
    cross_session_ratio: float | None = None,
):
    """Evaluate (and log) the prefill-ETA admission guard.

    Returns the :class:`proxy.prefill_eta.AdmissionDecision` when the guard
    actually decided (a calibrated ETA against a real wait budget), else
    ``None`` — an inert guard leaves today's queueing behaviour untouched
    (LP-0MVGDUV5E005UWBQ AC1/AC3). Never raises: the guard must not be able to
    break local routing.  *messages* (the request message list) lets the guard
    cost the *expected* reusable prefix (LP-0MVI2XOTY008Q4UV) rather than the
    raw measured ratio.

    The verdict is occupancy-aware (LP-0MVICD2YW004DJPV): *max_local* and
    *endpoint* let it read the occupied gate ahead of this request, so the
    projected wait it compares against the budget includes the in-flight
    prefill rather than the own-prefill term alone.

    *reason_label* / *free_slot* let the direct (free-slot) dispatch guard
    (LP-0MVIQ0F8T002FS42) reuse this one implementation and one budget source
    while logging the decision as ``eta_exceeds_budget_direct`` — the log line
    is emitted exactly once, by this helper. That label is a *dispatch* label
    for the ETA/budget bound only: a deadline, deadline-relative safety-budget
    or flat cold-prefill refusal replaces it with the decision's own reason
    (``prefill_eta_exceeds_deadline`` / ``prefill_eta_exceeds_safety_budget`` /
    ``prefill_budget_exceeded``), so a non-ETA bound is never relabelled and
    the reason-driven retry contract stays truthful on both dispatch paths
    (LP-0MVRO3AHN002UM1Q AC1/AC8).

    *capacity_admitted* (LP-0MVXWQQ20002HAX4) says the capacity gate has
    already admitted this request against MEASURED idle slot-time and the
    prefill deadline, so the flat cold-prefill token cap must not override it
    (the measured bounds still do). Without it the two gates contradict each
    other: routing admitted the prompt and the guard then always refused it.

    *last_resort_admitted* (LP-0MVWAMY8M001KE4W) says the ladder's FINAL rung
    admitted this dispatch against a provably idle GPU and priced it against
    its own ``local_last_resort_deadline_seconds``. The flat cold-prefill cap
    and the normal prefill deadline are precisely the bounds that rung exists
    to overrule when there is nowhere else to send the request, so the guard is
    inert for it — the equivalent of ``capacity_admitted`` for the
    capacity-blind last-resort case. Every other path keeps both bounds.
    """
    try:
        from proxy import prefill_eta

        if last_resort_admitted:
            logger.info(
                "local_admission_guard_skipped reason=last_resort_admitted "
                "estimated_tokens=%d session=%s%s",
                max(0, int(estimated_tokens or 0)),
                session_id or "unknown",
                turn_field(),
            )
            return None
        if estimated_tokens <= 0:
            return None
        server_cfg = config.get("server", config) if isinstance(config, dict) else {}
        guard_cfg = prefill_eta.resolve_config(server_cfg)
        if guard_cfg.policy == prefill_eta.POLICY_OFF:
            return None
        # NOTE (LP-0MVN4LBZ500281Z7): no early return on a zero wait budget.
        # ``high`` priority has no queue budget, but the cold-prefill budget
        # prices GPU COMPUTE and must still bind; ``evaluate_admission``
        # returns ``no_budget`` (inert) for the wait bound on its own, so the
        # pre-existing never-queue semantics are preserved.
        model_name = (
            provider_cfg.get("llama_model", "")
            if isinstance(provider_cfg, dict)
            else ""
        )
        server_cfg = config.get("server", config) if isinstance(config, dict) else {}
        if routing_cached_ratio is not None:
            try:
                ratio = min(1.0, max(0.0, float(routing_cached_ratio)))
            except (TypeError, ValueError):
                ratio = expected_cached_ratio(
                    model_name,
                    session_id,
                    estimated_tokens,
                    messages,
                    server_config=server_cfg,
                )
        else:
            ratio = expected_cached_ratio(
                model_name,
                session_id,
                estimated_tokens,
                messages,
                server_config=server_cfg,
            )
        try:
            gate_new_tokens = (
                max(0, int(routing_new_tokens))
                if routing_new_tokens is not None
                else max(0, int(estimated_tokens * (1.0 - ratio)))
            )
        except (TypeError, ValueError):
            gate_new_tokens = None
        # Measured-basis ETA pricing (LP-0MWRQ6LSV009DVP4 AC1): resolve the
        # session's measured resident prefix once, from the already-cached
        # residency view (never a synchronous /slots query). The measured
        # figure prices new_tokens only when a REAL measurement exists
        # (``measured`` / ``measured_last_dispatch``); every other source keeps
        # the predicted ratio.
        measured_n_past, _eta_facts = _resolve_eta_residency(
            model_name,
            session_id,
            estimated_tokens,
            endpoint=endpoint,
            server_config=server_cfg,
            messages=messages,
            # The ratio the routing decision already trusts: the gate prices
            # from it, so the guard must see it too (AC-R1.1).
            routing_cached_ratio=ratio,
            # Cross-session warmth handed off by the routing gate, so the
            # guard prices the same measured warmth (LP-0MXUAJRHO005ROMN).
            cross_session_ratio=cross_session_ratio,
        )
        # Occupancy-aware verdict (LP-0MVICD2YW004DJPV): the wait a newcomer
        # actually faces is its own prefill *plus* the occupied gate ahead of
        # it, so the guard needs the occupants before it can compare against
        # the budget.
        occupancy, in_flight_prefills = _local_gate_occupancy(
            config,
            max_local,
            endpoint=endpoint,
            requester_session_id=session_id,
        )
        # Occupant-evidence pricing (LP-0MVOFVCA2008DQVE): price the remaining
        # service the in-flight prefills still owe, not the newcomer's own
        # ETA, so the deadline bound reflects the real time to first byte.
        # LP-0MWL0LX3B004U3OR AC4: carry the component split to the log so the
        # priced term (``occupant_hold_s``) is attributable to its measured
        # service vs its raw lease hold.
        occupant_occupancy = _local_occupant_occupancy(
            endpoint=endpoint,
            session_id=session_id,
            model_name=model_name,
            config=config,
        )
        if occupant_occupancy is not None:
            occupant_prefill_seconds = occupant_occupancy.total_seconds
            occupant_service_seconds = occupant_occupancy.measured_service_seconds
            occupant_lease_seconds = occupant_occupancy.lease_hold_seconds
            occupant_verified_idle = bool(
                getattr(occupant_occupancy, "verified_idle_excluded", 0)
            )
        else:
            occupant_prefill_seconds = 0.0
            occupant_service_seconds = 0.0
            occupant_lease_seconds = 0.0
            occupant_verified_idle = False
        decision = prefill_eta.evaluate_admission(
            config,
            model_name,
            estimated_tokens,
            ratio,
            priority,
            busy_slots=occupancy,
            in_flight_prefills=in_flight_prefills,
            occupant_prefill_seconds=occupant_prefill_seconds,
            occupant_verified_idle=occupant_verified_idle,
            capacity_admitted=capacity_admitted,
            # Deadline token capacity (LP-0MW957RB3000ER79 AC3): a measured
            # residency record prices the measured new tokens; anything else
            # (no measurement, a predicted/credited ratio) is priced as a cold
            # whole prompt, so a predicted-warm prompt can never slip past the
            # capacity on optimism.
            # Only a resolved measured resident prefix is evidence for this
            # prompt (LP-0MWM0CT2J006H0RX); ``_residency_is_measured`` covers a
            # prior-turn ratio, which is a prediction, so without a prefix the
            # guard prices conservatively (whole prompt cold).
            residency_measured=(measured_n_past is not None),
            # Measured resident prefix for the ETA price (LP-0MWRQ6LSV009DVP4
            # AC1); ``None`` prices conservatively in measured-basis mode.
            measured_n_past=measured_n_past,
            # Gate warmth evidence for reconciliation (LP-0MXUAJRHO005ROMN).
            gate_cached_ratio=ratio,
            gate_new_tokens=gate_new_tokens,
            # Direct (free-slot) dispatch path marker (LP-0MXBETZGJ004QT8G):
            # lets the free-gate bound rung apply when one in-flight prefill
            # occupies the gate on this path; queue-entry keeps the queue bound.
            free_slot=free_slot,
        )
        if not decision.active:
            # An inert decision admits without adjudicating (an uncalibrated
            # bucket, every time bound disabled, or policy off). Log it with
            # ``reason=inert_admit reason_inert=<reason>`` so a later
            # ``prefill_deadline`` eviction of this dispatch is attributable
            # from the log alone (LP-0MVZF4SU10032OZH AC1); the return stays
            # ``None`` so today's queueing behaviour is byte-for-byte
            # unchanged.
            prefill_eta.record_guard_decision(
                decision,
                provider=(
                    provider_cfg.get("name")
                    if isinstance(provider_cfg, dict)
                    else None
                ),
                session_id=session_id,
                model=model_name,
                priority=priority,
                reason_label=reason_label,
                free_slot=free_slot,
                occupant_service_seconds=occupant_service_seconds,
                occupant_lease_seconds=occupant_lease_seconds,
                ratio_source=(
                    "measured_prefix"
                    if cross_session_ratio is not None
                    and float(cross_session_ratio or 0.0) > 0.0
                    else None
                ),
            )
            return None
        # For the deadline refusal keep the decision's own reason so the
        # log reason is ``prefill_eta_exceeds_deadline`` on both paths
        # (LP-0MVKUKEU80022C3U AC1).  The budget refusal still gets the
        # queue/direct suffix.  The cold-prefill budget and its
        # deadline-relative sibling keep their own reasons too
        # (LP-0MVN4LBZ500281Z7 AC7).
        log_label = reason_label
        if reason_label and str(decision.reason).startswith(
            (
                "prefill_eta_exceeds_deadline",
                "prefill_eta_exceeds_safety_budget",
                "prefill_budget_exceeded",
                "prefill_eta_exceeds_capacity",
            )
        ):
            log_label = decision.reason
        prefill_eta.record_guard_decision(
            decision,
            provider=(provider_cfg.get("name") if isinstance(provider_cfg, dict) else None),
            session_id=session_id,
            model=model_name,
            priority=priority,
            reason_label=log_label,
            free_slot=free_slot,
            occupant_service_seconds=occupant_service_seconds,
            occupant_lease_seconds=occupant_lease_seconds,
            ratio_source=(
                "measured_prefix"
                if cross_session_ratio is not None
                and float(cross_session_ratio or 0.0) > 0.0
                else None
            ),
        )
        return decision
    except Exception:
        logger.debug(
            "prefill-ETA admission guard failed; admitting as today", exc_info=True
        )
        return None


def _local_admission_evidence(decision: Any) -> dict[str, Any]:
    """Admission evidence fields for a refusal attempt record.

    The evidence is read off the guard's own decision, so the refusal carries
    the numbers the guard actually compared — ``new_tokens`` against
    ``budget_tokens`` (LP-0MVN4LBZ500281Z7) and the occupancy-aware
    ``projected_wait_seconds`` the retry timer is derived from
    (LP-0MVNTT4X8009IO2X AC2). ``projected_wait_seconds`` keeps full precision:
    it feeds ``ceil(wait - budget)``, so rounding it could move the advertised
    delay. Missing attributes are omitted rather than guessed.
    """
    evidence: dict[str, Any] = {
        "eta_prefill_seconds": round(
            float(getattr(decision, "eta_prefill_seconds", 0.0) or 0.0), 1
        ),
        "budget_seconds": round(
            float(getattr(decision, "budget_seconds", 0.0) or 0.0), 1
        ),
    }
    projected = getattr(decision, "projected_wait_seconds", None)
    if projected is not None:
        evidence["projected_wait_seconds"] = float(projected)
    new_tokens = getattr(decision, "new_tokens", None)
    if new_tokens is not None:
        evidence["new_tokens"] = int(new_tokens)
    budget_tokens = getattr(decision, "budget_tokens", None)
    if budget_tokens is not None:
        evidence["budget_tokens"] = int(budget_tokens)
    # Current context size (``estimated_tokens``) the guard compared, so the
    # attempt and the outcome/fallback lines name all three numbers together.
    estimated_tokens = getattr(decision, "estimated_tokens", None)
    if estimated_tokens is not None:
        evidence["estimated_tokens"] = int(estimated_tokens)
    # Deadline token capacity evidence (LP-0MW957RB3000ER79): a capacity
    # refusal carries the token counts the guard actually compared, so the
    # 429 body states the target size explicitly (like the flat cap does).
    capacity_tokens = getattr(decision, "deadline_capacity_tokens", None)
    if capacity_tokens is not None:
        evidence["deadline_capacity_tokens"] = int(capacity_tokens)
    capacity_priced = getattr(decision, "capacity_priced_tokens", None)
    if capacity_priced:
        evidence["capacity_priced_tokens"] = int(capacity_priced)
    # LP-0MW957RB3000ER79 / LP-0MWFN1DIL002TTSP AC2: whether the capacity is
    # calibrated decides whether it is enforceable — the refusal payload's
    # verdict must classify a capacity refusal as ``too_large`` even when a
    # coarse fallback reason masks the decision reason, so the flag is
    # threaded with the token counts the verdict helper consumes.
    calibrated = getattr(decision, "deadline_capacity_calibrated", False)
    if capacity_tokens is not None:
        evidence["deadline_capacity_calibrated"] = bool(calibrated)
    return evidence


def _local_admission_reject_payload(attempts: list | None) -> dict | None:
    """Return the ETA-guard rejection diagnostic from *attempts*, if any.

    A request refused by the prefill-ETA admission guard falls through to the
    remote chain; when that chain is exhausted too, the client must see a
    retryable status (with ``Retry-After`` and the ETA guidance headers)
    rather than a generic exhaustion error, so the refusal is recoverable
    (LP-0MVGDUV5E005UWBQ AC3).
    """
    if not attempts:
        return None
    for attempt in attempts:
        if not isinstance(attempt, dict):
            continue
        if attempt.get("status") == "local_admission_reject":
            return attempt
    return None


def _set_queue_wait_on_request(request, elapsed: float) -> None:
    """Record the elapsed contention-queue wait on the request so
    ``proxy_to_local`` can subtract it from the adaptive timeout budget
    (Q2=a: total wait + serve stays within ``llama_adaptive_timeout_*``).

    LP-0MVV29Y1M004GAW0: the value is the *cumulative* wait of the turn, and
    it doubles as the spent-wait marker the lease-active re-queue path reads
    back (:func:`_queue_wait_spent_on_request`) to bound its own wait by the
    remainder of one budget."""
    try:
        setattr(request, "_contention_queue_wait_seconds", float(elapsed or 0.0))
    except Exception:
        pass


def _queue_wait_spent_on_request(request) -> float:
    """Queue wait this request has already spent in this turn (else ``0.0``).

    LP-0MVV29Y1M004GAW0 AC2: the lease-active retry re-enters the queue after
    the request may already have waited at the concurrency gate. The marker is
    written by :func:`_set_queue_wait_on_request` on every queue admission, so
    reading it here charges the turn one budget rather than two. Best-effort:
    a missing/unparsable marker means "nothing spent yet" (today's
    behaviour).
    """
    try:
        spent = float(
            getattr(request, "_contention_queue_wait_seconds", 0.0) or 0.0
        )
    except (TypeError, ValueError, AttributeError):
        return 0.0
    return spent if spent > 0 else 0.0


#: Request attribute holding the queued request's OWN priced new-token count,
#: stamped when it enters the contention queue (LP-0MVV29WR0009DY1A AC2). The
#: ``contention_queue_dispatch`` / ``contention_queue_fallback_after_queue``
#: lines that end the same wait read it back, so all three lines of one queue
#: wait carry identical, own-request evidence and the conversion harness never
#: has to join a wait to another request's admission.
CONTENTION_QUEUE_NEW_TOKENS_ATTR = "_contention_queue_new_tokens"


#: Request attribute holding the explicit abandon cause of the queue wait that
#: just ended (LP-0MVV29X2E004INFL AC1): ``queue_wait_expired`` when the wait
#: budget ran out, ``queue_depth_exceeded`` when the depth cap refused the
#: enqueue. The ``contention_queue_fallback_after_queue`` line reads it back so
#: the cause is *logged*, never inferred from ``queued_duration`` later.
CONTENTION_QUEUE_CAUSE_ATTR = "_contention_queue_cause"


#: Request attribute holding the entry path of a queue wait
#: (``concurrency_limit`` | ``local_lease_active``, LP-0MVV29X2E004INFL AC2).
#: Stamped so the enqueue and outcome lines of one wait agree even when the
#: caller reads it back instead of threading the literal through.
CONTENTION_QUEUE_TRIGGER_ATTR = "_contention_queue_trigger"


def _stamp_queue_cause(request, cause: str | None) -> None:
    """Best-effort stamp of :data:`CONTENTION_QUEUE_CAUSE_ATTR`."""
    if cause is None:
        return
    try:
        setattr(request, CONTENTION_QUEUE_CAUSE_ATTR, str(cause))
    except Exception:
        pass


def _queue_cause_from_request(request) -> str | None:
    """Read back the abandon cause stamped by the queue wait, if any."""
    try:
        value = getattr(request, CONTENTION_QUEUE_CAUSE_ATTR, None)
    except Exception:
        return None
    return value if isinstance(value, str) else None


#: Request attribute recording that a warm-cache ``remote-ok`` request queued
#: and then fell through remote, with the measured wait seconds
#: (LP-0MXW0AKJB000VA4E AC3). ``local_preference_resolved`` reads it back so the
#: remote move logs ``queued=true queued_duration_s=<seconds>`` only when the
#: request really queued.
REMOTE_OK_QUEUED_DURATION_ATTR = "_remote_ok_queued_duration_s"


def _stamp_remote_ok_queued(
    request, elapsed_seconds: float | None, preference: str | None
) -> None:
    """Best-effort stamp of a remote-ok queue-then-remote move (AC3)."""
    if preference != PREF_REMOTE_OK or elapsed_seconds is None:
        return
    if _queue_cause_from_request(request) == "queue_depth_exceeded":
        return
    try:
        setattr(
            request,
            REMOTE_OK_QUEUED_DURATION_ATTR,
            float(elapsed_seconds or 0.0),
        )
    except Exception:
        pass


def _stamp_queue_trigger(request, trigger: str | None) -> None:
    """Best-effort stamp of :data:`CONTENTION_QUEUE_TRIGGER_ATTR`."""
    if trigger is None:
        return
    try:
        setattr(request, CONTENTION_QUEUE_TRIGGER_ATTR, str(trigger))
    except Exception:
        pass


def _queue_trigger_from_request(request) -> str | None:
    """Read back the entry trigger stamped by the queue wait, if any."""
    try:
        value = getattr(request, CONTENTION_QUEUE_TRIGGER_ATTR, None)
    except Exception:
        return None
    return value if isinstance(value, str) else None


def _queue_own_new_tokens(
    config: dict,
    provider_cfg: dict,
    session_id: str | None,
    estimated_tokens: int | None,
    messages: list | None,
    decision=None,
) -> int | None:
    """Return *this request's* priced new (uncached) token count.

    The admission guard's own decision is preferred — it priced this exact
    prompt against this exact prefix ratio. When the guard is inert the prompt is
    priced from the routing ratio exactly as the dispatch path does
    (``int(estimated_tokens * (1 - expected_cached_ratio(...)))``), so the
    enqueue, dispatch and fallback lines of one wait band identically.

    ``None`` (logged by callers as ``new_tokens=unknown``) when the prompt cannot
    be priced — an absent field is honest, a guessed band is not.
    """
    if decision is not None:
        value = getattr(decision, "new_tokens", None)
        if value is not None:
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                pass
    try:
        tokens = max(0, int(estimated_tokens or 0))
        if tokens <= 0:
            return None
        model_name = (
            provider_cfg.get("llama_model", "")
            if isinstance(provider_cfg, dict)
            else ""
        )
        server_cfg = config.get("server", config) if isinstance(config, dict) else {}
        ratio = expected_cached_ratio(
            model_name, session_id, tokens, messages, server_config=server_cfg
        )
        return max(0, int(round(tokens * (1.0 - ratio))))
    except Exception:
        logger.debug("queue-wait new_tokens pricing failed", exc_info=True)
        return None


def _stamp_queue_new_tokens(request, value: int | None) -> None:
    """Best-effort stamp of :data:`CONTENTION_QUEUE_NEW_TOKENS_ATTR`."""
    if value is None:
        return
    try:
        setattr(request, CONTENTION_QUEUE_NEW_TOKENS_ATTR, int(value))
    except Exception:
        pass


def _queue_new_tokens_from_request(request) -> int | None:
    """Read back the enqueue-time pricing stamped on *request*, if any."""
    try:
        value = getattr(request, CONTENTION_QUEUE_NEW_TOKENS_ATTR, None)
    except Exception:
        return None
    return value if isinstance(value, int) else None


#: Attribute name on the request holding the admission-time pricing snapshot.
#: LP-0MVODJ3P6000AIUM AC1: stamped once by :func:`_stamp_local_admission_evidence`
#: before the first local dispatch so every dispatch-record creation path
#: (router ``_try_acquire_local_dispatch`` / ``_increment_local_active_queries``,
#: including the slot-retry re-dispatches) inherits the same verbatim numbers
#: instead of re-pricing the prompt at record creation.
LOCAL_ADMISSION_EVIDENCE_ATTR = "_local_admission_evidence"


def _stamp_pricing_for_decision(
    decision,
    routing_cached_ratio: float,
    routing_new_tokens: int,
    estimated_tokens: int,
) -> tuple[float, int]:
    """The ``(cached_ratio, new_tokens)`` the dispatch record should stamp.

    Parent AC2 (LP-0MWRQ6LSV009DVP4): when the governing decision priced from a
    **measured** resident prefix (``eta_pricing_basis == "measured"``), stamp the
    ratio and new-token count the ETA actually enforced, so
    ``prefill_eta_accuracy`` scores the priced figure instead of a re-derived
    prediction. Every other case — no decision, a predicted-basis decision, the
    ``predicted`` rollback — returns the routing-time values byte-for-byte.

    Best-effort: a malformed decision or estimate falls back to the routing
    values; the stamp must never break a routing decision.
    """
    try:
        if (
            decision is None
            or getattr(decision, "eta_pricing_basis", None) != "measured"
        ):
            return routing_cached_ratio, routing_new_tokens
        measured_ratio = getattr(decision, "eta_pricing_ratio", None)
        if measured_ratio is None:
            return routing_cached_ratio, routing_new_tokens
        decided_new = getattr(decision, "new_tokens", None)
        if isinstance(decided_new, int) and not isinstance(decided_new, bool):
            return float(measured_ratio), decided_new
        return float(measured_ratio), max(
            0,
            int(round(float(estimated_tokens or 0) * (1.0 - float(measured_ratio)))),
        )
    except Exception:
        return routing_cached_ratio, routing_new_tokens


def _stamp_local_admission_evidence(
    request,
    *,
    estimated_tokens: int | None,
    cached_ratio: float,
    new_tokens: int | None,
    decision=None,
    model_name: str | None = None,
    busy_slots: int | None = None,
    in_flight_prefills: int | None = None,
    slot_id: int | None = None,
) -> None:
    """Stamp the routing/admission decision's pricing values on the request.

    Called exactly once, immediately before the first local dispatch, with the
    values the admission model actually used: ``_estimated_tokens``,
    ``_routing_cached_ratio`` and ``_routing_new_tokens`` from the routing
    probe plus ``eta_prefill_seconds`` from the governing admission decision
    (direct guard, queue-entry guard, or the idle-admit budget verdict — the
    most authoritative one available). The dispatch record then stores these
    numbers verbatim (LP-0MVODJ3P6000AIUM AC1), so the post-acceptance
    eviction event can never claim an over-budget admission that the decision
    never priced (AC3).

    *busy_slots* / *in_flight_prefills* (LP-0MVS9Y76R004B5M8) stamp the
    admission-time co-residency snapshot: an occupied gate at admission marks
    the dispatch's future calibration sample as contended, which the router
    ORs with a first-byte-time live check before recording the sample.

    *slot_id* (LP-0MW959RRO008AAH9 AC10a) is the candidate slot candidate-first
    admission assigned **before** the verdict (LP-0MW959P9S005DJY7), so the
    dispatch record can persist the slot the decision was measured against.
    ``None`` (no candidate: the pool is unconfigured, exhausted, or the caller
    is a legacy path) keeps the pre-change behaviour — the record's slot is
    then resolved from the ownership registry at dispatch instead.

    Best-effort: a non-request object or a stamping failure is a no-op — a
    routing decision must never break on observability instrumentation.
    """
    try:
        eta = None
        if decision is not None:
            try:
                eta = getattr(decision, "eta_prefill_seconds", None)
            except Exception:
                eta = None
        if eta is None:
            # No governing decision carried an ETA (inert/uncalibrated guard,
            # or no budget-configured gate): cost the prompt NOW with the
            # admission-time routing values through the same conservative
            # estimator the guards use. This keeps the ETA on every accept
            # path (LP-0MVODJ3P6000AIUM AC1) without ever re-sampling
            # drifted inputs at record creation.
            try:
                from proxy import prefill_eta

                eta, _ = prefill_eta.estimate_prefill_seconds(
                    model_name,
                    max(0, int(estimated_tokens or 0)) if estimated_tokens is not None else 0,
                    float(cached_ratio or 0.0) if cached_ratio is not None else 0.0,
                )
            except Exception:
                eta = None
        setattr(
            request,
            LOCAL_ADMISSION_EVIDENCE_ATTR,
            {
                "estimated_tokens": max(0, int(estimated_tokens or 0))
                if estimated_tokens is not None else None,
                "cached_ratio": cached_ratio,
                "new_tokens": max(0, int(new_tokens or 0))
                if new_tokens is not None else None,
                "eta_prefill_s": eta,
                "busy_slots": max(0, int(busy_slots or 0))
                if busy_slots is not None else None,
                "in_flight_prefills": max(0, int(in_flight_prefills or 0))
                if in_flight_prefills is not None else None,
                # LP-0MW959RRO008AAH9 AC10a: the candidate slot assigned by
                # candidate-first admission, persisted on the dispatch record
                # so the request is attributable to a llama slot/task.
                "slot_id": int(slot_id)
                if isinstance(slot_id, int) and not isinstance(slot_id, bool)
                and slot_id >= 0 else None,
            },
        )
    except Exception:
        pass


async def _maybe_queue_for_local_slot(
    config: dict,
    cur_local: int,
    max_local: int,
    request,
    body_json: dict,
    model_config: dict,
    provider_cfg: dict,
    session_id: str | None,
    endpoint: str | None = None,
    priority: str | None = None,
    loss_reason: str = "fallback_after_queue",
    trigger: str = "concurrency_limit",
    already_waited_seconds: float = 0.0,
) -> tuple[str, str | None, float | None]:
    """Queue-wait for a local slot (low/medium priority, queue policy)
    instead of immediately falling back to the next remote provider.

    Returns ``(action, reason, elapsed_seconds)`` where action is one of:

      - ``"dispatch"`` — a slot freed within the caps; the caller should
        dispatch local. *elapsed_seconds* is the queue wait (for the Q2=a
        budget subtraction).
      - ``"fallback"`` — caps exceeded; the caller falls back to the next
        remote provider exactly as today.
      - ``"context_bypass"`` — the request cannot fit a KV slot; it was
        never queued; the caller records ``cached_tokens_skip`` with the
        returned *reason*.
      - ``"fallback_policy"`` — no queue applies to this request: the policy
        is fallback, the priority is ``high`` (never queues), or the
        preference is ``remote-ok`` (see below). The caller keeps today's
        ``local_concurrency_limit`` fall-through behaviour.
      - ``"admission_reject"`` — the prefill-ETA admission guard refused
        local admission because the projected prefill cannot finish inside
        the wait budget; the caller falls through to the next provider
        immediately (no queueing) and records the ETA diagnostic
        (LP-0MVGDUV5E005UWBQ).
      - ``"refused_local_only"`` — the guard refused and the request is pinned
        to local (``local-preferred``, including the normalised alias) with a
        ``deferrable`` verdict: the caller must return the retryable 429
        admission response instead of falling back to a remote provider
        (LP-0MVIKPCSG002B0NL AC4).

    *already_waited_seconds* is the queue wait this turn has already spent
    (``_queue_wait_spent_on_request``). One turn may reach the queue twice —
    at the ``local_concurrency_limit`` gate and again on the
    ``local_lease_active`` retry — so the second wait is bounded by the
    *remainder* of ``contention_queue_max_wait_seconds`` rather than a fresh
    window (LP-0MVV29Y1M004GAW0 AC2). The default of ``0.0`` keeps every other
    caller byte-for-byte on today's behaviour, and the returned elapsed wait
    is cumulative for the turn so ``queued_duration=``/the adaptive-timeout
    budget see the whole wait.

    ``remote-ok`` normally steps straight to the next provider when local
    capacity is unavailable (LP-0MVUH9OYZ007GMWF AC4 / parent AC20): the value
    means *"local allowed, remote acceptable"*, and a non-warm request still
    declines before the reservation ticket is consumed and before any queue
    state is written, so no ticket is spent and no local-capacity ``429`` is
    produced. **Warm-cache exception** (LP-0MXW0AKJB000VA4E): when the session
    has measured warm local-cache evidence (``_has_measured_warm_local_cache``)
    and ``remote_ok_warm_queue_max_wait_seconds`` is non-zero (shipped default
    30 s), the request DOES enter the queue and waits up to that budget —
    including at ``high`` priority (the never-queue rule is superseded for this
    case only) and even when the configured queue depth is full. A wait that
    expires falls through remote as usual (never a 429).

    A valid ``X-Local-Reservation`` ticket is consumed first: a reservation is
    a pre-granted admission, so the follow-up request dispatches without
    re-checking or queueing (LP-0MVIKPCSG002B0NL AC1).
    """
    # ``remote-ok`` declines to queue for non-warm requests *before* the
    # reservation ticket is consumed and before any queue bookkeeping: the
    # value promises an immediate step to the next provider, so spending a
    # single-use ticket (or a queue slot) on a request that will not wait would
    # waste a resource the next request needs (LP-0MVUH9OYZ007GMWF AC4). A
    # WARM-cache ``remote-ok`` request is the documented exception
    # (LP-0MXW0AKJB000VA4E): with measured warm evidence and a non-zero
    # ``remote_ok_warm_queue_max_wait_seconds`` budget it continues into the
    # queue, including at ``high`` priority.
    _preference = _request_local_preference(request)
    _warm_remote_ok = False
    if _preference == PREF_REMOTE_OK:
        _warm_model = (
            provider_cfg.get("llama_model", "")
            if isinstance(provider_cfg, dict)
            else ""
        )
        _warm_budget_enabled = _remote_ok_warm_queue_max_wait_seconds(config) > 0.0
        _warm_remote_ok = bool(
            _warm_budget_enabled
            and _has_measured_warm_local_cache(_warm_model, session_id)
        )
        if not _warm_remote_ok:
            return ("fallback_policy", None, None)

    # Atomic local-admission reservation (LP-0MVIKPCSG002B0NL): a ticket
    # claimed via POST /llama/local/reserve is a pre-granted admission. It is
    # single-use and TTL-bound, so consuming it here is what makes the
    # follow-up dispatch skip both the admission re-check and the queue. A
    # stale / missing / already-consumed ticket simply falls through to the
    # ordinary path — never a hard failure (AC3).
    try:
        from proxy import admission_reserve as _reservations

        _ticket_id = _reservations.reservation_id_from_headers(
            getattr(request, "headers", {}) or {}
        )
        _ticket = _reservations.peek(_ticket_id)
        if _ticket is not None:
            # Reservations are scoped per provider/model: a ticket for another
            # local model must not fast-path (nor consume) this endpoint's
            # gate (the work item's "per-gate, scoped per provider endpoint"
            # constraint).
            _ticket_local_model = (
                provider_cfg.get("llama_model", "")
                if isinstance(provider_cfg, dict)
                else ""
            )
            if _ticket_local_model and _ticket.provider and (
                _ticket.provider != _ticket_local_model
            ):
                _ticket = None
            else:
                _ticket = _reservations.claim(_ticket_id)
    except Exception:
        _ticket = None
    if _ticket is not None:
        _note_local_fallback_reason(request, None)
        # Own-request evidence for the dispatch line that follows: a
        # reservation is a pre-granted admission, so its estimated size is the
        # only pricing available.
        _stamp_queue_new_tokens(
            request,
            _queue_own_new_tokens(
                config,
                provider_cfg,
                session_id,
                _ticket.estimated_tokens,
                body_json.get("messages") if isinstance(body_json, dict) else None,
            ),
        )
        logger.info(
            "local_admission_reserve_claimed ticket=%s session=%s tokens=%d",
            _ticket.ticket_id,
            _ticket.session_id or "unknown",
            _ticket.estimated_tokens,
        )
        return ("dispatch", "reserved", 0.0)

    if not _contention_queue_enabled(
        config, priority, warm_remote_ok=_warm_remote_ok
    ):
        return ("fallback_policy", None, None)
    # One authoritative prompt estimate, shared by the context-bypass check,
    # the smart-routing mirror and the prefill-ETA guard below.
    _estimated_tokens = await _effective_routing_tokens(
        config, model_config, request, body_json
    )
    # Context bypasses never queue (AC4): a request that cannot fit the KV
    # slot must fall back exactly as today.
    skip_local, skip_reason = await _queue_context_bypass(
        config, model_config, provider_cfg, request, body_json, session_id,
        priority=priority, estimated_tokens=_estimated_tokens,
        endpoint=endpoint,
    )
    if skip_local:
        return ("context_bypass", skip_reason, None)

    # Prefill-ETA admission guard (LP-0MVGDUV5E005UWBQ): a wait that cannot
    # finish the prefill inside the budget is a guaranteed loss (measured 85 %
    # of queued waits were abandoned after up to 120 s and went remote). Refuse
    # immediately and let the caller fall through instead. Inert (``None``)
    # when uncalibrated, so today's queueing behaviour is unchanged.
    _admission = await _prefill_admission_guard(
        config,
        provider_cfg,
        _estimated_tokens,
        session_id,
        priority=priority,
        messages=body_json.get("messages") if isinstance(body_json, dict) else None,
        max_local=max_local,
        endpoint=endpoint,
        capacity_admitted=bool(
            getattr(request, LOCAL_CAPACITY_ADMISSION_ATTR, None)
        ),
        last_resort_admitted=bool(
            getattr(request, LOCAL_LAST_RESORT_ATTR, None)
        ),
    )
    if _admission is not None and not _admission.admit:
        # The queue's admission guard refused local: the candidate the bypass
        # mirror above acquired (if any) has no dispatch to hand it to, so it is
        # released with the refusing reason here — the contention-queue refusal
        # rung of the release contract (LP-0MW959PWL001WYSM AC2c). Idempotent,
        # so a request that never acquired one is unaffected.
        _release_session_admission_candidate(
            session_id, endpoint=endpoint, reason=_admission.reason
        )
        try:
            setattr(request, "_local_admission_decision", _admission)
        except Exception:
            pass
        # Explicit client intent (LP-0MVIKPCSG002B0NL AC4 / pin slice
        # LP-0MVSLZY470051ZB2 AC1/AC2): the single pin predicate. With a
        # pin-local preference (``local-preferred``, incl. the normalised
        # legacy ``local-only`` alias) and a ``deferrable`` capacity verdict
        # the client must never be moved remote; the caller turns this into
        # the retryable 429 admission response instead of falling through to
        # the next provider. A ``too_large`` verdict declines the pin, so the
        # request keeps the ``admission_reject`` fall-through with no 429.
        _preference = _request_local_preference(request)
        if _local_preference_pins_local(request, _preference):
            return ("refused_local_only", _admission.reason, None)
        return ("admission_reject", _admission.reason, None)

    from proxy.router import _get_contention_queue_config

    server_cfg = config.get("server", config) if isinstance(config, dict) else {}
    cq = _get_contention_queue_config(server_cfg)

    import time as _time

    from proxy import contention_queue

    # LP-0MU498TWH008DBCI AC5: record which gate the request waits on so
    # generating-saturation and prefill-saturation waits are distinguishable.
    # LP-0MVGDUUV3001XFRJ AC4: the saturation is stamped on the request so the
    # local-dispatch path can emit ``prefill_gate_wait_ms`` (the time this
    # request waited specifically for the prefill gate).
    _saturation = _local_slot_saturation(config, max_local, endpoint=endpoint)
    try:
        setattr(request, "_local_queue_saturation", _saturation)
    except Exception:
        pass
    # Own-request enqueue evidence (LP-0MVV29WR0009DY1A AC2): the wait is logged
    # with the request's own session and pricing, so banding the wait never
    # depends on joining it to an admission (which could be another request's).
    # The same numbers are stamped on the request for the dispatch/fallback line
    # that ends this wait.
    _enqueue_new_tokens = _queue_own_new_tokens(
        config,
        provider_cfg,
        session_id,
        _estimated_tokens,
        body_json.get("messages") if isinstance(body_json, dict) else None,
        decision=_admission,
    )
    _stamp_queue_new_tokens(request, _enqueue_new_tokens)
    _stamp_queue_trigger(request, trigger)
    _enqueue_rate_bucket = getattr(_admission, "rate_bucket", None) or "unknown"
    # One queue budget per turn (LP-0MVV29Y1M004GAW0 AC2): whatever this turn
    # already spent at an earlier gate is deducted from the window, so the
    # cumulated wait of a turn can never exceed the configured cap.
    _spent_wait_seconds = max(0.0, float(already_waited_seconds or 0.0))
    if _warm_remote_ok:
        _max_wait_seconds = _remote_ok_warm_queue_budget_seconds(
            config, _spent_wait_seconds
        )
    else:
        _max_wait_seconds = _contention_queue_wait_budget_seconds(
            config, _spent_wait_seconds
        )
    logger.info(
        "contention_queue_wait max_wait=%.1fs max_depth=%d saturation=%s "
        "session=%s new_tokens=%s rate_bucket=%s trigger=%s "
        "spent_wait=%.1fs budget=%.1fs",
        float(cq["max_wait_seconds"]),
        cq["max_depth"],
        _saturation or "none",
        session_id or "unknown",
        _enqueue_new_tokens if _enqueue_new_tokens is not None else "unknown",
        _enqueue_rate_bucket,
        trigger,
        _spent_wait_seconds,
        _max_wait_seconds,
    )

    _wait_started = _time.monotonic()
    # Lease-owner retention priority (LP-0MVI2VRT2000V1AP): a session that
    # holds, or has just released, a local lease and still has cache history
    # queues ahead of newcomers, so it reclaims the slot it just left instead
    # of burning the full budget and detouring to a paid provider.
    _retained = False
    try:
        _grace = float(cq.get("lease_grace_seconds", 300) or 0)
        _retained = contention_queue.is_retained_local_owner(
            session_id,
            (
                provider_cfg.get("llama_model", "")
                if isinstance(provider_cfg, dict)
                else None
            ),
            grace_seconds=_grace,
        )
    except Exception:
        logger.debug("retention check failed; queueing as a newcomer", exc_info=True)
    _cause_out: list[str] = []
    try:
        elapsed = await contention_queue.wait_for_local_slot(
            max_wait_seconds=_max_wait_seconds,
            max_depth=cq["max_depth"],
            slot_free_check=lambda: _local_slot_free(
                config, max_local, endpoint=endpoint
            ),
            session_id=session_id,
            retained=_retained,
            # ETA-aware ordering (LP-0MVIQ0G2M0006QF6 AC1): the admission guard
            # already costed this request's prefill, so the queue can admit the
            # shortest projected prefill first within its retention class.
            eta_seconds=(
                float(getattr(_admission, "eta_prefill_seconds", 0.0) or 0.0)
                if _admission is not None
                else None
            ),
            eta_ordering=bool(cq.get("eta_ordering", False)),
            promote_after_seconds=float(cq.get("eta_promotion_seconds", 0) or 0),
            # LP-0MVWPJW2700966ZU: the queue records a loss on its own drop points
            # (depth cap, wait expiry) with the canonical fall-through reason this
            # call site reports. The default is ``fallback_after_queue``; the
            # lease-protected call site passes ``local_lease_active``.
            loss_reason=loss_reason,
            cause_out=_cause_out,
            # Cumulative bookkeeping (AC3): a second wait in the same turn reports
            # the whole turn's wait, not just this gate's slice.
            already_waited_seconds=_spent_wait_seconds,
            # Warm-cache remote-ok waits even at a full queue depth (AC8); all
            # other waiters keep the configured depth cap.
            depth_cap_exempt=_warm_remote_ok,
        )
    except BaseException:
        # A wait that raises (client disconnect / cancellation) ends the
        # local route without a dispatch, so the candidate the bypass mirror
        # acquired is released before the exception continues
        # (LP-0MW959PWL001WYSM AC2c). Idempotent: never a double-free.
        _release_session_admission_candidate(
            session_id, endpoint=endpoint, reason="exception"
        )
        raise
    if elapsed is None:
        # The wait expired or the depth cap refused the enqueue, so the request
        # falls back to the next provider and its candidate is released with
        # that reason (LP-0MW959PWL001WYSM AC2c).
        _release_session_admission_candidate(
            session_id, endpoint=endpoint, reason=loss_reason
        )
        # Explicit abandon cause (LP-0MVV29X2E004INFL AC1): the queue reports
        # whether the depth cap refused the enqueue or the wait budget ran out.
        # The fallback line logs it verbatim, so the analyser never infers the
        # cause from ``queued_duration``.
        _stamp_queue_cause(
            request,
            _cause_out[0] if _cause_out else "queue_wait_expired",
        )
        # Caps exceeded — the caller falls back. Surface the measured wait so
        # the fallback-after-queue event can record elapsed wait time (F4 AC2).
        # It is cumulative for the turn (LP-0MVV29Y1M004GAW0 AC3), so the logged
        # ``queued_duration=`` and the deferral remainder price the whole wait.
        return (
            "fallback",
            None,
            _spent_wait_seconds + (_time.monotonic() - _wait_started),
        )
    return ("dispatch", None, elapsed)





def _parse_slot_exhaustion(response):
    """Parse a slot-exhaustion response and return slot info.

    Returns a dict with keys:
      - total_slots
      - available_slots
      - reason (optional)
      - local_owner_session_id (optional)

    when the response indicates slot exhaustion, otherwise returns None.

    Handles two response formats:

    1. Proxy-generated (``_build_slot_exhaustion_response``):

           {"error": {"code": "no_slots_available", ...}, "total_slots": 1}

    2. Llama-server native (flat):

           {"type": "server_busy", "code": "no_slots_available", ...}
    """
    try:
        if response.status_code != 503:
            return None
        import json
        body = json.loads(response.body)

        # Format 1: nested error.code
        error = body.get("error", {})
        if isinstance(error, dict) and error.get("code") == "no_slots_available":
            total = int(body.get("total_slots", 0) or 0)
            avail = int(body.get("available_slots", 0) or 0)
            reason = body.get("reason") or error.get("reason")
            owner = body.get("local_owner_session_id")
            return {
                "total_slots": total,
                "available_slots": avail,
                "reason": reason,
                "local_owner_session_id": owner,
            }

        # Format 2: flat top-level code (llama-server native)
        if body.get("code") == "no_slots_available":
            total = int(body.get("total_slots", 0) or 0)
            avail = int(body.get("available_slots", 0) or 0)
            reason = body.get("reason")
            owner = body.get("local_owner_session_id")
            return {
                "total_slots": total,
                "available_slots": avail,
                "reason": reason,
                "local_owner_session_id": owner,
            }
    except Exception:
        pass
    return None


def _is_slot_exhaustion_response(response) -> bool:
    """Backward-compatible boolean check for slot exhaustion."""
    return _parse_slot_exhaustion(response) is not None


def _is_local_lease_active_response(response) -> bool:
    """Return True when response indicates local lease-active contention."""
    try:
        slot_info = _parse_slot_exhaustion(response)
        if isinstance(slot_info, dict):
            reason = str(slot_info.get("reason") or "").strip().lower()
            if reason == "local_lease_active":
                return True
    except Exception:
        pass

    # Fallback heuristic in case payload shape is unexpected.
    try:
        body_text = _response_body_text(response).lower()
        return "local_lease_active" in body_text
    except Exception:
        return False


def _has_next_provider(
    model_config: dict,
    attempted_provider_names: set[str],
    excluded_domains: set[str] | None = None,
    *,
    config: dict | None = None,
) -> bool:
    """True if at least one more provider remains untried (and not in cooldown).

    Used to gate pre-content streaming pre-flight: re-route is only worthwhile
    when the chain has a remaining provider to fall back to (LP-0MSETOTWY000SU0Z).
    Accepts already-failed failure domains so same-gateway siblings are not
    counted as a usable fallback (LP-0MSG45I8Q0020N1F).

    Delegates to :func:`_resolve_provider_with_exclusions`, so it walks the
    same headroom-ranked chain as resolution (LP-0MVF7KIKE002DZVD AC3b) and
    must be given the same ``config``.
    """
    return (
        _resolve_provider_with_exclusions(
            model_config,
            attempted_provider_names,
            excluded_domains,
            config=config,
        )
        is not None
    )


def _failure_domain_key(provider_cfg: dict) -> str:
    """Return a canonical failure-domain key for a provider entry.

    Remote entries (with an ``endpoint``) key on the normalized endpoint URL
    PLUS the upstream ``model``: ``normalized_endpoint:model``. This allows
    router endpoints (e.g. ``https://opencode.ai/zen/go``) to distinguish
    between different upstream models — a failure for model A does not exclude
    model B on the same gateway.

    When no ``model`` is provided for a remote entry, a wildcard ``*`` is used
    so all such entries on the same endpoint still share one domain.

    Local / no-endpoint entries fall back to the ``provider`` brand, then to
    the entry name (last resort so entries without either never share a key).

    Entries that share a failure-domain key are treated as ONE failure domain:
    a stall/terminal error on one entry excludes the whole domain from the
    fallback chain / mid-stream re-route (LP-0MSG45I8Q0020N1F).
    """
    endpoint = provider_cfg.get("endpoint")
    if endpoint:
        normalized = _normalize_endpoint_for_failure_domain(str(endpoint))
        if normalized:
            model = provider_cfg.get("model") or "*"
            return f"{normalized}:{model}"
    brand = provider_cfg.get("provider")
    if brand:
        return str(brand)
    return str(provider_cfg.get("name") or "unknown")


def _normalize_endpoint_for_failure_domain(endpoint: str) -> str | None:
    """Normalize an endpoint URL into a canonical failure-domain key.

    Lowercases scheme+host, drops default ports (80/443), strips a trailing
    slash and any fragment, preserves path case and query strings. Returns
    ``None`` when the URL cannot be parsed.
    """
    try:
        parsed = urlsplit(endpoint)
    except Exception:
        return None
    if not parsed.scheme or not parsed.hostname:
        return None
    scheme = parsed.scheme.lower()
    host = parsed.hostname.lower()
    default_port = {"http": 80, "https": 443}.get(scheme)
    port = parsed.port
    if port and port == default_port:
        netloc = host
    elif port:
        netloc = f"{host}:{port}"
    else:
        netloc = host
    path = parsed.path.rstrip("/")
    # Keep query strings; drop the fragment.
    return urlunsplit((scheme, netloc, path, parsed.query, ""))


def _gateway_domain_key(provider_cfg: dict) -> str:
    """Return the endpoint-only failure-domain key for a provider entry.

    Unlike ``_failure_domain_key`` (which appends ``:model``), this key
    identifies the whole gateway: a connection-level failure poisons it so
    ALL entries sharing the endpoint are excluded for the rest of the request,
    regardless of upstream model (LP-0MTVMB8DW0067H9A AC1).

    Remote entries key on the normalized endpoint; local/no-endpoint entries
    fall back to the brand, then the entry name (mirroring
    ``_failure_domain_key`` so local domains stay unchanged).
    """
    endpoint = provider_cfg.get("endpoint")
    if endpoint:
        normalized = _normalize_endpoint_for_failure_domain(str(endpoint))
        if normalized:
            return normalized
    brand = provider_cfg.get("provider")
    if brand:
        return str(brand)
    return str(provider_cfg.get("name") or "unknown")


def _is_domain_excluded(provider_cfg: dict, excluded_domains: set[str]) -> str | None:
    """Return the excluded key matching *provider_cfg*, or ``None``.

    Checks BOTH the model-scoped failure domain (``endpoint:model``) and the
    endpoint-wide gateway domain (``endpoint``): a connection-level failure
    records the latter so every model on the dead gateway is skipped
    (LP-0MTVMB8DW0067H9A AC1), while request-level failures record the former
    (AC2).
    """
    domain = _failure_domain_key(provider_cfg)
    if domain in excluded_domains:
        return domain
    gateway = _gateway_domain_key(provider_cfg)
    if gateway != domain and gateway in excluded_domains:
        return gateway
    return None


def _connection_error_domain_key(provider_cfg: dict, exc: Exception) -> str:
    """Return the failure-domain key to record for a connection exception.

    Connection-establishment failures exclude the whole gateway
    (``_gateway_domain_key``); ambiguous connection-ish failures such as
    ``ReadTimeout`` stay model-scoped (``_failure_domain_key``)
    (LP-0MTVMB8DW0067H9A AC1/AC2).
    """
    if _is_gateway_level_error(exc):
        return _gateway_domain_key(provider_cfg)
    return _failure_domain_key(provider_cfg)


def _usage_limit_account_key(provider_cfg: dict) -> str:
    """Return a canonical key identifying the upstream ACCOUNT for usage-limit
    quarantine (LP-0MSMBWB23009XYPW).

    Usage limits are per-account (per API key), NOT per endpoint: entries that
    share a gateway but use different ``api_key_env`` values (e.g.
    ``opencode-go`` and ``opencode-go-2`` on https://opencode.ai/zen/go) have
    independent limits and must be quarantined independently. The key combines
    ``api_key_env`` with the normalized endpoint so distinct accounts on the
    same gateway stay separate. Entries without an ``api_key_env`` cannot be
    distinguished by account and fall back to the failure-domain key.
    """
    api_key_env = provider_cfg.get("api_key_env")
    if api_key_env:
        return f"{api_key_env}@{_failure_domain_key(provider_cfg)}"
    return _failure_domain_key(provider_cfg)


def _chain_skip_reason(
    provider_cfg: dict,
    reason_sink: Callable[[str | None], None] | None,
    local_token: str,
    generic_reason: str,
) -> str:
    """Return the ``reason=`` value a chain-resolution skip must log.

    LP-0MVRMC1W6003MV3Y AC2/AC3: chain resolution walks every candidate, so a
    skip reason belongs to the *local* route only when the skipped entry is
    itself local — a remote entry's cooldown must never mint a local fallback
    token. For a local entry the canonical token is recorded on the request
    through *reason_sink* and returned verbatim, so the log field, the
    ``X-Local-Fallback-Reason`` header and the refusal body cannot drift. For
    any other entry the branch's generic name is returned and nothing is
    recorded.

    Never raises: observability must not break routing.
    """
    if not isinstance(provider_cfg, dict) or (
        provider_cfg.get("type", "remote") != "local"
    ):
        return generic_reason
    if reason_sink is not None:
        try:
            reason_sink(local_token)
        except Exception:  # pragma: no cover - sinks are best-effort
            logger.debug("chain-skip reason sink failed", exc_info=True)
    return local_token


def _preference_log_suffix(preference: str | None) -> str:
    """The `` preference=<parsed>`` suffix for skip/fallback log lines.

    LP-0MVRMC275000R2W6 (parent AC4): every line that decides "not local"
    names the parsed ``X-Local-Preference`` so an intent violation is visible
    in ``proxy.log``. The value comes from the request's single cached parse
    (``_request_local_preference``) — never a second parse of the header. An
    empty suffix is returned for callers that have no request at all (e.g. the
    ``_has_next_provider`` predicate), so no line invents a preference.
    """
    return f" preference={preference}" if preference else ""


def _resolve_provider_with_exclusions(
    model_config: dict,
    excluded_provider_names: set[str],
    excluded_domains: set[str] | None = None,
    *,
    config: dict | None = None,
    reason_sink: Callable[[str | None], None] | None = None,
    preference: str | None = None,
    skip_sink: Callable[[str, str], None] | None = None,
) -> dict | None:
    """Resolve next available provider while excluding names tried this request
    and any entry sharing an already-failed failure domain.

    ``excluded_domains`` holds failure-domain keys (see ``_failure_domain_key``)
    that already stalled / terminally failed during THIS request, so the chain
    skips straight past same-gateway API-key siblings (LP-0MSG45I8Q0020N1F).
    Usage-limit account keys (see ``_usage_limit_account_key``) are checked
    against the same set so an account exhausted by a usage-limit error is not
    retried via another entry sharing that account (LP-0MSMBWB23009XYPW).

    Quota-managed entries are walked in descending headroom urgency order
    (LP-0MVF7KIKE002DZVD); ``config`` supplies the ordering gates and defaults
    to the documented behaviour when omitted.

    ``reason_sink`` is an optional callback that receives the stable reason
    token of a chain-resolution skip **for a local entry only** (cooldown,
    quota hard stop, pending usage-limit reset, ``available_times`` window).
    The routing cycles pass ``_note_local_fallback_reason`` bound to their
    request, which is how a pin-local refusal learns *why* local was
    unavailable instead of reporting the generic fallback
    (LP-0MVRMC1W6003MV3Y AC3). The return contract is unchanged for every
    other caller.

    ``skip_sink`` receives ``(provider_name, reason)`` for EVERY chain-resolution
    skip — remote entries included, unlike ``reason_sink`` which is local-only
    (LP-0MW0KZR7A003UFQK AC1). It is how a request-scoped record of "what was
    skipped, and why" survives the cycle: without it the exhaustion tail could
    only approximate the reasons from attempt statuses, which use a different
    vocabulary and cannot represent a quota hard stop at all. Optional and
    best-effort: resolution never fails because a sink raised.

    ``preference`` carries the request's parsed ``X-Local-Preference`` so EVERY
    skip line emitted here also logs `` preference=<parsed>``
    (LP-0MVRMC275000R2W6 AC4, completed for the failure-domain /
    usage-limit-account / proactive-quota lines in LP-0MVTI957W006KS0P): a
    chain-resolution skip of the local entry becomes attributable to the
    request that caused it. Optional: unfederated callers without a request
    (e.g. the ``_has_next_provider`` predicate) omit it and the lines are
    emitted unchanged.
    """
    providers = _quota_ranked_providers(model_config, config)
    if not providers:
        return None

    excluded_domains = excluded_domains or set()

    def _note_skip(reason: str, provider_name: str = "") -> None:
        """Record the skip for the caller (best-effort, never raises)."""
        if skip_sink is None:
            return
        try:
            skip_sink(provider_name, reason)
        except Exception:  # pragma: no cover - sinks are best-effort
            logger.debug("chain-skip sink failed", exc_info=True)

    for provider_cfg in providers:
        name = provider_cfg.get("name", "")
        if name in excluded_provider_names:
            continue
        matched_domain = _is_domain_excluded(provider_cfg, excluded_domains)
        if matched_domain is not None:
            logger.info(
                "Skipping provider=%s: same failure domain as an already-failed "
                "entry (domain=%s)%s",
                name,
                matched_domain,
                _preference_log_suffix(preference),
            )
            _note_skip("failure_domain", name)
            continue
        # Usage-limit reset pending (LP-0MSLJPOCC0001ROJ): the ACCOUNT hit an
        # upstream usage-limit error (GoUsageLimitError etc.) and is
        # quarantined until the computed reset time + margin passes. Keyed on
        # the API-key account, not the endpoint: distinct api_key_env entries
        # on the same gateway have independent limits (LP-0MSMBWB23009XYPW).
        usage_key = _usage_limit_account_key(provider_cfg)
        if usage_key in excluded_domains:
            logger.info(
                "Skipping provider=%s: same usage-limit account as an "
                "already-exhausted entry (account=%s)%s",
                name,
                usage_key,
                _preference_log_suffix(preference),
            )
            _note_skip("usage_limit_account", name)
            continue
        # Proactive quota state says this account has nothing left to spend
        # (LP-0MVF7KIKE002DZVD): treat it as unavailable.
        quota_reason = _quota_unavailable_reason(provider_cfg, config)
        if quota_reason is not None:
            logger.info(
                "Skipping provider=%s: %s%s",
                name,
                quota_reason,
                _preference_log_suffix(preference),
            )
            # The proactive quota gate's reason text starts with its class
            # (``quota_exhausted (...)``); record the class so the fail-fast
            # verdict can read it as the deterministic account-exhaustion state
            # it is (LP-0MW0KZR7A003UFQK AC1).
            _note_skip(str(quota_reason).split(" ")[0], name)
            continue
        reset_remaining = _usage_reset_remaining(usage_key)
        if reset_remaining > 0:
            _reason = _chain_skip_reason(
                provider_cfg,
                reason_sink,
                SKIP_REASON_USAGE_LIMIT_RESET_PENDING,
                "usage_limit_reset_pending",
            )
            logger.info(
                "Skipping provider=%s: usage_limit_reset_pending "
                "(account=%s, window=%s, reset_at=%s, reset_in=%ds) reason=%s%s",
                name,
                usage_key,
                _usage_reset_window.get(usage_key, "unknown"),
                datetime.fromtimestamp(_usage_reset_at[usage_key], tz=UTC).isoformat(),
                int(reset_remaining),
                _reason,
                _preference_log_suffix(preference),
            )
            _note_skip("usage_limit_reset_pending", name)
            continue
        # Quota hard stop (LP-0MVF7KO8C005NB59): at-or-near the monthly cap the
        # entry is skipped before any upstream request is attempted. Runs after
        # the usage-limit-quarantine and cooldown checks so those reasons keep
        # their precedence, and before the available_times/surge gate so the
        # final-week surge can never re-enable an exhausted account. The
        # guard is independent of the surge kill switch/dry-run.
        quota_hard_stop, quota_stop_reason = _quota_exhausted(
            provider_cfg, config
        )
        if quota_hard_stop:
            _reason = _chain_skip_reason(
                provider_cfg,
                reason_sink,
                SKIP_REASON_QUOTA_HARD_STOP,
                "quota_hard_stop",
            )
            logger.info(
                "Skipping provider=%s: %s reason=%s%s",
                name,
                quota_stop_reason,
                _reason,
                _preference_log_suffix(preference),
            )
            _note_skip("quota_hard_stop", name)
            continue
        cooldown_key = _entry_cooldown_key(provider_cfg)
        if cooldown_key is not None:
            remaining = _provider_cooldown_remaining(cooldown_key)
            _reason = _chain_skip_reason(
                provider_cfg,
                reason_sink,
                SKIP_REASON_LOCAL_PROVIDER_COOLDOWN,
                "provider_cooldown",
            )
            logger.info(
                "Skipping provider=%s: %s in cooldown (%ds remaining) reason=%s%s",
                name,
                cooldown_key,
                remaining,
                _reason,
                _preference_log_suffix(preference),
            )
            _note_skip("provider_cooldown", name)
            continue
        if not _provider_in_allowed_window(provider_cfg, config):
            _reason = _chain_skip_reason(
                provider_cfg,
                reason_sink,
                SKIP_REASON_OUTSIDE_AVAILABLE_WINDOW,
                "outside_available_window",
            )
            logger.info(
                "Skipping provider=%s: outside its available_times window (UTC) "
                "reason=%s%s",
                name,
                _reason,
                _preference_log_suffix(preference),
            )
            _note_skip("outside_available_window", name)
            continue
        return provider_cfg
    return None


def _is_model_loading_response(response: Response, body_text: str) -> bool:
    """Return True when a 503 response represents transient model loading."""
    if int(getattr(response, "status_code", 0) or 0) != 503:
        return False

    try:
        payload = json.loads(body_text) if body_text else None
    except Exception:
        payload = None

    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            code = str(error.get("code", "")).strip().lower()
            err_type = str(error.get("type", "")).strip().lower()
            message = str(error.get("message", "")).strip().lower()
            if code == "model_loading" or err_type == "model_loading":
                return True
            if "model" in message and "loading" in message:
                return True
        elif isinstance(error, str):
            lowered = error.strip().lower()
            if "model_loading" in lowered or ("model" in lowered and "loading" in lowered):
                return True

    lowered_body = (body_text or "").strip().lower()
    if "model_loading" in lowered_body:
        return True
    if "model" in lowered_body and "loading" in lowered_body:
        return True

    return False


def _is_free_usage_limit_error(response: Response, body_text: str) -> bool:
    """Return True when a 429 response is a FreeUsageLimitError.

    Detects upstream quota-exhaustion responses where the JSON body contains
    ``error.type = "FreeUsageLimitError"`` (case-insensitive).  When detected,
    the proxy applies a 3-hour cooldown on the affected provider entry so the
    fallback chain routes to paid alternatives instead of repeatedly retrying
    the exhausted free tier.

    Expected upstream format (observed from opencode.ai/zen):
        HTTP 429
        Body: {"type": "error", "error": {"type": "FreeUsageLimitError", ...}}
    """
    status = int(getattr(response, "status_code", 0) or 0)
    if status != 429:
        return False

    try:
        payload = json.loads(body_text) if body_text else None
    except Exception:
        payload = None

    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            err_type = str(error.get("type", "")).strip().lower()
            if err_type == "freeusagelimiterror":
                return True

    # Fallback: check raw body text for the error type string
    lowered_body = (body_text or "").strip().lower()
    if "freeusagelimiterror" in lowered_body:
        return True

    return False


#: 429 body markers identifying a per-ACCOUNT quota / usage-limit event.
#: ``rate_limit_error`` / ``rate_limit_exceeded`` are the observed api.munito.ai
#: per-minute quota; ``insufficient_quota`` / ``free_daily_limit_exceeded`` are
#: the out-of-credit and daily-capped shapes (LP-0MVT8SAZE00570J5). All are
#: account-scoped: an independent API key on the same endpoint keeps serving.
_ACCOUNT_QUOTA_ERROR_TYPES = frozenset({"rate_limit_error", "insufficient_quota"})
_ACCOUNT_QUOTA_ERROR_CODES = frozenset(
    {"rate_limit_exceeded", "free_daily_limit_exceeded"}
)
_ACCOUNT_QUOTA_MARKERS = tuple(
    _ACCOUNT_QUOTA_ERROR_TYPES | _ACCOUNT_QUOTA_ERROR_CODES
)


def _is_account_rate_limit_error(response: Response, body_text: str) -> bool:
    """Return True when a 429 response is a per-ACCOUNT rate-limit error.

    Detects upstream responses whose JSON body identifies the rate limit as
    bound to a specific API-key account -- ``type == "rate_limit_error"``,
    ``code == "rate_limit_exceeded"``, ``type == "insufficient_quota"`` or
    ``code == "free_daily_limit_exceeded"`` (case-insensitive), either
    top-level (observed api.munito.ai body) or nested under an ``error`` dict.

    A per-account quota is consumed by ONE API key: entries that share a
    gateway but use different ``api_key_env`` values have independent quota
    (LP-0MSMBWB23009XYPW), so the failing entry must poison only its ACCOUNT
    key in the per-request exclusion set, NOT the shared endpoint failure
    domain -- otherwise paid sibling keys on the same gateway are skipped for
    the rest of the request despite having independent quota
    (LP-0MVCX0E2V001VB5N). ``insufficient_quota`` / ``free_daily_limit_exceeded``
    are the same shape of event: an out-of-credit or daily-capped KEY cannot
    serve, while its paid sibling on the same endpoint/model still can
    (LP-0MVT8SAZE00570J5 AC5).

    Expected upstream formats (observed on api.munito.ai):
        HTTP 429
        Body: {"code": "rate_limit_exceeded", "type": "rate_limit_error"}
        Body: {"error": {"type": "insufficient_quota",
                         "code": "free_daily_limit_exceeded", "message": ...}}
    """
    status = int(getattr(response, "status_code", 0) or 0)
    if status != 429:
        return False

    try:
        payload = json.loads(body_text) if body_text else None
    except Exception:
        payload = None

    if isinstance(payload, dict):
        # Check the top level first, then a nested ``error`` dict (OpenAI-style
        # bodies nest the markers under ``error``; the observed api.munito.ai
        # body is top-level).
        candidates = [payload]
        error = payload.get("error")
        if isinstance(error, dict):
            candidates.append(error)
        for cand in candidates:
            err_type = str(cand.get("type", "")).strip().lower()
            code = str(cand.get("code", "")).strip().lower()
            if (
                err_type in _ACCOUNT_QUOTA_ERROR_TYPES
                or code in _ACCOUNT_QUOTA_ERROR_CODES
            ):
                return True

    # Fallback: check raw body text for the identifying markers
    lowered_body = (body_text or "").strip().lower()
    return any(marker in lowered_body for marker in _ACCOUNT_QUOTA_MARKERS)


# ---------------------------------------------------------------------------
# Transient upstream overload vs genuine balance exhaustion
# (LP-0MW46PBWL008T317)
#
# Once a ``use_balance: true`` account may dispatch on credit, two reactive
# paths become live and must be told apart:
#
# - **Transient overload** — the upstream answers HTTP 429
#   ``[overloaded] the server is overloaded; retry shortly`` with
#   ``Retry-After: 2`` / ``retry-after-ms: 2000`` (live sampling alternated
#   3 x 429 then 2 x 200). This is a SHORT retryable cooldown honouring the
#   upstream's own wait (bounded), never a permanent domain failure and never
#   an account quarantine.
# - **Balance exhaustion** — the prepaid credit / usage is genuinely spent:
#   ``/v1/usage`` carries no balance field, so the first signal is the
#   upstream error itself (HTTP 402 or a usage-limit body). The ACCOUNT is
#   quarantined with the existing reset-aware usage-limit quarantine (real
#   reset timing), so the entry is not retried in a loop.
# ---------------------------------------------------------------------------

#: Default cooldown for an ``[overloaded]`` 429 when the upstream sends no
#: ``Retry-After`` at all: still a short bounded retryable wait, never a long
#: quarantine.
_OVERLOADED_BASE_COOLDOWN_SECONDS = 1.0

#: Upper bound for an ``[overloaded]`` 429 cooldown. The upstream's
#: ``Retry-After`` is honoured but capped here so a wildly large value cannot
#: park a transiently-overloaded entry for a long cooldown. Configurable via
#: ``server.overloaded_cooldown_max_seconds``.
_OVERLOADED_COOLDOWN_DEFAULT_MAX_SECONDS = 30.0


def _overloaded_cooldown_max_seconds(config: dict | None = None) -> float:
    """Return the cap on an ``[overloaded]`` 429 cooldown (seconds).

    Reads ``server.overloaded_cooldown_max_seconds`` (accepting the flat form
    for tests), defaulting to :data:`_OVERLOADED_COOLDOWN_DEFAULT_MAX_SECONDS`;
    a missing, malformed or non-positive value falls through to the default so
    the cap can never be accidentally disabled.
    """
    candidates: list[Any] = []
    if isinstance(config, dict):
        server_cfg = config.get("server", config)
        if isinstance(server_cfg, dict):
            candidates.append(server_cfg.get("overloaded_cooldown_max_seconds"))
        candidates.append(config.get("overloaded_cooldown_max_seconds"))
    for value in candidates:
        if value is None:
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed
    return float(_OVERLOADED_COOLDOWN_DEFAULT_MAX_SECONDS)


def _overloaded_retry_after_seconds(response: Response) -> float | None:
    """Return the upstream's requested wait for an ``[overloaded]`` 429.

    Honours the standard ``Retry-After`` header first (the observed OpenCode
    shape ``Retry-After: 2``), then the millisecond variant
    ``retry-after-ms`` (``retry-after-ms: 2000``). Returns ``None`` when
    neither header is present/parseable, so the caller falls back to the
    base cooldown.
    """
    seconds = _parse_retry_after(response)
    if seconds is not None:
        return seconds
    raw = response.headers.get("retry-after-ms") if response.headers else None
    if raw is not None:
        try:
            ms = float(raw)
        except (TypeError, ValueError):
            return None
        if ms > 0:
            return ms / 1000.0
    return None


def _overloaded_cooldown_seconds(
    response: Response, config: dict | None = None
) -> float:
    """A bounded, short cooldown (seconds) for an ``[overloaded]`` 429.

    Floors the upstream's ``Retry-After`` / ``retry-after-ms`` wait at the
    1-second base (so a missing header cannot spin an instant retry loop) and
    caps it at :func:`_overloaded_cooldown_max_seconds` (so a transient blip
    is never parked for a long cooldown). Deliberately NOT exponential and
    NOT counted by the sibling-fallback breaker: overload is transient and
    must stay short (LP-0MW46PBWL008T317 AC1/AC5/AC10).
    """
    retry_after = _overloaded_retry_after_seconds(response)
    if retry_after is None:
        retry_after = _OVERLOADED_BASE_COOLDOWN_SECONDS
    return min(
        max(retry_after, _OVERLOADED_BASE_COOLDOWN_SECONDS),
        _overloaded_cooldown_max_seconds(config),
    )


def _is_overloaded_error(response: Response, body_text: str) -> bool:
    """Return True when a response is a transient upstream ``[overloaded]``.

    Classifies the OpenCode Go overload shape — an HTTP 429 whose body
    carries the ``[overloaded]`` marker (observed ``429 ... [overloaded] the
    server is overloaded; retry shortly``), an ``error.type`` / ``code`` of
    ``overloaded``, or the combined "server is overloaded" + "retry shortly"
    wording. It is deliberately distinct from the quota / usage-limit
    classifiers: the caller applies a SHORT retryable cooldown honouring
    ``Retry-After`` (bounded), never an account quarantine and never a
    permanent failure-domain exclusion (LP-0MW46PBWL008T317 AC1/AC10).
    """
    status = int(getattr(response, "status_code", 0) or 0)
    if status != 429:
        return False

    try:
        payload = json.loads(body_text) if body_text else None
    except Exception:
        payload = None

    err_types: list[str] = []
    codes: list[str] = []
    messages: list[str] = []
    if isinstance(payload, dict):
        candidates = [payload]
        error = payload.get("error")
        if isinstance(error, dict):
            candidates.append(error)
        for cand in candidates:
            err_types.append(str(cand.get("type", "")).strip().lower())
            codes.append(str(cand.get("code", "")).strip().lower())
            if isinstance(cand.get("message"), str):
                messages.append(cand["message"].strip().lower())

    for marker in (*err_types, *codes):
        if marker in ("overloaded", "[overloaded]"):
            return True

    lowered_body = (body_text or "").strip().lower()
    if "[overloaded]" in lowered_body:
        return True
    # Conservative wording fallback: the combined "server is overloaded" +
    # "retry shortly" phrase names the same transient-overload event without
    # the bracket marker.
    if any("server is overloaded" in m for m in messages) or (
        "server is overloaded" in lowered_body
        and "retry shortly" in lowered_body
    ):
        return True
    return False


#: Body markers identifying a genuine balance-exhaustion response (an
#: out-of-credit / usage-spent account) on a NON-429 error status. Mirrors the
#: usage-limit vocabulary resolved by ``_usage_limit_reset_info``; a 429 never
#: reaches this detector because the 429 quota / usage-limit paths own it.
_BALANCE_EXHAUSTION_BODY_MARKERS = (
    "insufficient_quota",
    "free_daily_limit_exceeded",
    "gousagelimiterror",
    "freeusagelimiterror",
    "usage_limit_reached",
)


def _is_balance_exhaustion_error(response: Response, body_text: str) -> bool:
    """Return True when a response signals genuine credit/balance exhaustion.

    Two shapes (LP-0MW46PBWL008T317 AC3):

    - **HTTP 402 "Payment Required"** — the classic out-of-credit signal;
      ``/v1/usage`` carries no balance field, so the 402 is the reactive proof
      the prepaid credit is spent;
    - **any other non-429 error status** whose body carries the usage-limit
      markers (``insufficient_quota`` / ``free_daily_limit_exceeded`` /
      ``GoUsageLimitError`` / ``FreeUsageLimitError`` / ``usage_limit_reached``)
      — a usage-limit-shaped body on a status the 429 path does not own.

    A 429 is deliberately NOT matched here: 429s route through the quota /
    usage-limit reset path (``_usage_limit_reset_info``) and the per-account
    rate-limit handling, never through the balance-quarantine branch.
    """
    status = int(getattr(response, "status_code", 0) or 0)
    if status == 429:
        return False
    if status == 402:
        return True
    if not _is_http_error_status(status):
        return False
    lowered_body = (body_text or "").strip().lower()
    return any(marker in lowered_body for marker in _BALANCE_EXHAUSTION_BODY_MARKERS)


def _balance_exhaustion_reset_info(
    response: Response,
    body_text: str,
    config: dict | None = None,
    provider_cfg: dict | None = None,
) -> "_UsageLimitReset | None":
    """Resolve the account quarantine for a balance-exhaustion response.

    Reuses the reset-aware usage-limit resolution (:func:`_usage_limit_reset_info`,
    now 402-capable) when the body carries usage-limit evidence; otherwise the
    account's real ``/v1/usage`` snapshot reset is used (the authoritative
    window reset, LP-0MVPAE77Z002VGIA), and a bounded guessed quarantine is
    the last resort so an out-of-credit account is never re-probed in a tight
    loop. Returns ``None`` only when even the guess cannot be computed
    (defensive: the caller keeps the generic cooldown path then).
    """
    info = _usage_limit_reset_info(
        response, body_text, config, provider_cfg=provider_cfg
    )
    if info is not None:
        return info
    if provider_cfg is not None:
        snapshot_seconds = _quota_snapshot_reset_seconds(provider_cfg, config)
        if snapshot_seconds is not None:
            return _UsageLimitReset(
                float(snapshot_seconds) + _USAGE_LIMIT_RESET_MARGIN_SECONDS,
                True,
                None,
                None,
            )
    guessed = _usage_limit_guess_cap_seconds(config)
    if guessed > 0:
        return _UsageLimitReset(
            float(guessed) + _USAGE_LIMIT_RESET_MARGIN_SECONDS, False, None, None
        )
    return None


def _parse_resets_in(message: str) -> float | None:
    """Parse a ``Resets in ...`` duration from an upstream error message.

    Handles the observed opencode format (``Resets in 22hr 43min.``) plus
    plural/full-word variants: hours, minutes, seconds, and days (used by
    monthly limits). Returns the duration in seconds, or ``None`` when the
    message carries no parseable reset duration.
    """
    match = re.search(r"resets?\s+in\s+(.+?)(?:\.|$)", message or "", re.IGNORECASE)
    if not match:
        return None
    total = 0.0
    found = False
    for num_str, unit in re.findall(
        r"(\d+(?:\.\d+)?)\s*(days?|d|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)",
        match.group(1),
        re.IGNORECASE,
    ):
        value = float(num_str)
        u = unit.lower()
        if u in ("d", "day", "days"):
            total += value * 86400
        elif u in ("h", "hr", "hrs", "hour", "hours"):
            total += value * 3600
        elif u in ("m", "min", "mins", "minute", "minutes"):
            total += value * 60
        elif u in ("s", "sec", "secs", "second", "seconds"):
            total += value
        found = True
    return total if found else None


#: Absolute-timestamp shapes an upstream 429 message may advertise for the
#: instant a quota resets. Only forms carrying explicit timezone evidence are
#: matched (`` UTC`` suffix, ``Z``, or a ``±HH:MM``/``±HHMM`` offset): a bare
#: local-time timestamp is deliberately NOT guessed, because assuming the
#: wrong zone would quarantine for hours in the wrong direction
#: (LP-0MVT8SAZE00570J5 AC2/AC4, assumption A3).
_RESETS_AT_ISO_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)"
    r"(Z|[+-]\d{2}:?\d{2})",
    re.IGNORECASE,
)
_RESETS_AT_UTC_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\s*UTC\b",
    re.IGNORECASE,
)

#: Quota period names an upstream body may advertise; mirrors the keys of
#: :data:`_PERIOD_DEFAULT_SECONDS`. Used to bound an absolute-timestamp
#: quarantine to the period the payload itself names.
_PERIOD_KEYWORD_RE = re.compile(r"\b(daily|weekly|monthly)\b", re.IGNORECASE)


def _parse_resets_at_timestamp(
    message: str, now: datetime | None = None
) -> float | None:
    """Parse an absolute ``resets at <timestamp>`` instant into seconds.

    Returns the seconds from *now* until the advertised reset instant, or
    ``None`` when the message carries no usable timestamp. Supported forms,
    all with explicit timezone evidence::

        … It resets at 2026-10-30 00:00 UTC.      (observed MunitoAI body)
        … resets at 2026-10-30 00:00:30 UTC.
        … resets at 2026-10-30T00:00:00Z.
        … resets at 2026-10-30T02:00:00+02:00.

    ``_parse_resets_in`` handles *relative* durations only (``Resets in 22hr
    43min``), so a gateway advertising an absolute instant
    (``error.code=free_daily_limit_exceeded``, observed api.munito.ai) was
    previously unparseable and fell back to re-probing a dead account every
    ~60 s (LP-0MVT8SAZE00570J5).

    A timestamp in the past is not usable evidence and returns ``None`` (as
    does anything unparseable), so the caller falls back to the guessed-period
    rules rather than quarantining on stale data. ``now`` is injectable for
    deterministic tests and defaults to ``datetime.now(timezone.utc)``.
    """
    text = message or ""
    if now is None:
        now = datetime.now(UTC)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=UTC)

    target: datetime | None = None
    match = _RESETS_AT_ISO_RE.search(text)
    if match:
        zone = match.group(3).upper()
        if zone == "Z":
            zone = "+00:00"
        elif ":" not in zone:
            zone = f"{zone[:3]}:{zone[3:]}"
        try:
            target = datetime.fromisoformat(
                f"{match.group(1)}T{match.group(2)}{zone}"
            )
        except ValueError:
            target = None
    if target is None:
        match = _RESETS_AT_UTC_RE.search(text)
        if match:
            try:
                target = datetime.fromisoformat(
                    f"{match.group(1)}T{match.group(2)}"
                ).replace(tzinfo=UTC)
            except ValueError:
                target = None
    if target is None:
        return None

    seconds = (target - now.astimezone(UTC)).total_seconds()
    if seconds <= 0:
        return None
    return seconds


def _usage_limit_period_name(
    message: str | None,
    limit_name: str | None,
    codes: list[str] | None = None,
) -> str | None:
    """Name the quota period a 429 payload advertises, or ``None``.

    ``metadata.limitName`` wins when it names a known period; otherwise the
    payload's own wording is used — the observed MunitoAI free-tier body names
    no ``limitName`` but says "The daily free limit of …" and carries
    ``code=free_daily_limit_exceeded`` (LP-0MVT8SAZE00570J5). Only
    ``daily``/``weekly``/``monthly`` are recognised; anything else is
    unparseable and leaves the caller on its bounded fallback.
    """
    if limit_name in _PERIOD_DEFAULT_SECONDS:
        return limit_name
    if "free_daily_limit_exceeded" in (codes or ()):
        return "daily"
    match = _PERIOD_KEYWORD_RE.search(message or "")
    return match.group(1).lower() if match else None


class _UsageLimitReset(NamedTuple):
    """Resolved usage-limit reset for a 429 response.

    ``explicit`` is True only when the reset came from hard evidence — an
    actual ``Resets in ...`` duration in the gateway message, an absolute
    ``resets at <timestamp>`` instant, or the account's own quota-snapshot
    reset. A duration guessed from ``metadata.limitName`` / the payload's
    period wording (or bounded because the named window's snapshot data is
    contradictory) is ``explicit=False`` and is capped and treated as
    soft/re-checkable (LP-0MUQTCMW2001VXH8).

    An explicit absolute-timestamp reset is still **bounded** by the period
    the payload names (``free_daily_limit_exceeded`` / "daily … limit" → 24 h)
    plus the safety margin, so a far-future or clock-skewed timestamp cannot
    lock an account out indefinitely; a payload that names no period is
    bounded by the guess cap instead (LP-0MVT8SAZE00570J5 AC4).

    ``window`` names the quota window (``rolling`` / ``weekly`` / ``monthly``)
    whose own reset bounded the quarantine, or ``None`` when no window was
    involved (message duration, stale/absent quota state, x-ratelimit
    headers, legacy state). The window is what lets a later fresh poll clear
    the quarantine as soon as that window is reported lifted
    (LP-0MVPAE77Z002VGIA AC7/AC11).
    """

    seconds: float
    explicit: bool
    limit_name: str | None
    window: str | None = None


class _WindowResetChoice(NamedTuple):
    """One window-aware quarantine duration, before the safety margin.

    Internal to :func:`_usage_limit_reset_info`: ``source`` is the stable
    ``source=`` code for the log line (``snapshot`` for hard snapshot
    evidence, ``snapshot-bounded`` for a bounded/guessed snapshot derivation).
    """

    seconds: float
    explicit: bool
    window: str | None
    source: str


def _usage_limit_guess_cap_seconds(config: dict | None = None) -> float:
    """Return the cap applied to a guessed (period-name-only) quarantine.

    FALLBACK-ONLY (LP-0MVF7MPZN009GOJB): this cap is applied only when an
    ``opencode-*`` account has no fresh quota snapshot (stale/absent/disabled
    quota state) or the entry is not quota-managed at all; with a fresh
    snapshot the authoritative ``/v1/usage`` reset is used instead. See
    :func:`_usage_limit_reset_info` for the resolution order.

    Resolution order: ``server.usage_limit_guess_cap_seconds`` (accepting a
    flat or nested ``server:`` config), then the
    ``LLAMA_PROXY_USAGE_LIMIT_GUESS_CAP_SECONDS`` env override, then the
    24-hour default. Invalid/non-positive values fall through to the default.
    """
    candidates: list[Any] = []
    if isinstance(config, dict):
        server_cfg = config.get("server", config)
        if isinstance(server_cfg, dict):
            candidates.append(server_cfg.get("usage_limit_guess_cap_seconds"))
    candidates.append(os.environ.get(_USAGE_LIMIT_GUESS_CAP_ENV))
    for value in candidates:
        if value is None:
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed
    return float(_USAGE_LIMIT_GUESS_MAX_SECONDS)


def _fresh_quota_snapshot(
    provider_cfg: dict | None, config: dict | None = None
) -> quota_state.QuotaSnapshot | None:
    """Return the fresh quota snapshot for *provider_cfg*, or ``None``.

    A snapshot is usable when the entry is quota-managed (``opencode-*``), a
    snapshot exists and it is younger than
    ``server.quota_state_max_age_seconds``. Deliberately **ignores** the surge
    kill switch and dry-run: those switch quota-driven *routing* decisions
    off, not the revalidation of an existing quarantine
    (LP-0MVPAE77Z002VGIA AC7). Never blocks, never polls and never raises:
    a pure cache read on the request path with a fail-safe exception guard.
    """
    if not isinstance(provider_cfg, dict):
        return None
    try:
        if not quota_state.is_quota_provider(provider_cfg, config):
            return None
        snapshot = quota_state.get_quota_snapshot(provider_cfg, config)
        if snapshot is None:
            return None
        if not snapshot.is_fresh(quota_state.quota_state_max_age_seconds(config)):
            return None
    except Exception:
        logger.info(
            "usage-limit snapshot unavailable; falling back to the "
            "message/guess path",
            exc_info=True,
        )
        return None
    return snapshot


def _quota_snapshot_for_reset(
    provider_cfg: dict | None, config: dict | None = None
) -> quota_state.QuotaSnapshot | None:
    """The fresh snapshot an *opencode-* entry may resolve a 429 against.

    Adds the routing-mode gate on top of :func:`_fresh_quota_snapshot`: the
    value is honoured only while the quota source is strictly **enabled**
    (:func:`proxy.quota_state.quota_behaviour`): a disabled (kill switch),
    stale (suspended) or dry-run quota mode returns ``None`` so the reactive
    usage-limit handling keeps its pre-feature guessed/message behaviour for
    every other case (LP-0MVF7MPZN009GOJB). Never raises.
    """
    if not isinstance(provider_cfg, dict):
        return None
    try:
        if not quota_state.quota_behaviour(config).applies:
            return None
    except Exception:
        logger.info(
            "usage-limit snapshot reset unavailable; falling back to the "
            "message/guess path",
            exc_info=True,
        )
        return None
    return _fresh_quota_snapshot(provider_cfg, config)


def _quota_snapshot_reset_seconds(
    provider_cfg: dict | None, config: dict | None = None
) -> float | None:
    """Return the account-level authoritative reset for *provider_cfg*.

    See :func:`_quota_snapshot_for_reset` for the gating; the returned value
    is the account-level
    :attr:`~proxy.quota_state.QuotaSnapshot.seconds_to_reset` (the monthly
    allowance window, resolved per account from ``monthly.resetsAt`` — the
    same value surge and ``available_times`` treat as authoritative) rather
    than the guessed cap from :func:`_usage_limit_guess_cap_seconds`. A
    missing/unparseable reset, an absent snapshot, a stale snapshot or a
    non-positive value all return ``None`` (fail open to the existing
    message/guess cascade). Never blocks, never polls and never raises: a
    pure cache read on the request path with a fail-safe exception guard.

    Window-aware reset resolution (which window the 429 actually named) is
    handled by :func:`_usage_limit_reset_info`;
    :func:`_quota_snapshot_window_reset_seconds` exposes a single window's
    countdown for tests and callers that need it.
    """
    snapshot = _quota_snapshot_for_reset(provider_cfg, config)
    if snapshot is None:
        return None
    seconds = snapshot.seconds_to_reset
    if seconds <= 0:
        return None
    return float(seconds)


def _quota_snapshot_window_reset_seconds(
    provider_cfg: dict | None,
    config: dict | None = None,
    window: str | None = None,
) -> float | None:
    """Return one window's own authoritative reset for *provider_cfg*.

    Like :func:`_quota_snapshot_reset_seconds` but for a single named window
    (``rolling`` / ``weekly`` / ``monthly``): the countdown for **that**
    window's ``resetsAt``, or ``None`` when the window is unknown, the
    snapshot is unusable or the countdown is non-positive (LP-0MVPAE77Z002VGIA
    AC1-AC3). Never blocks, never polls and never raises.
    """
    if window is None:
        return None
    snapshot = _quota_snapshot_for_reset(provider_cfg, config)
    if snapshot is None:
        return None
    try:
        seconds = snapshot.window(window).seconds_to_reset
    except Exception:
        return None
    if seconds <= 0:
        return None
    return float(seconds)


def _window_reset_seconds(
    snapshot: quota_state.QuotaSnapshot, window: str
) -> float:
    """Seconds until *window* resets according to *snapshot* (0 unusable)."""
    try:
        seconds = float(snapshot.window(window).seconds_to_reset)
    except Exception:
        return 0.0
    return seconds if seconds > 0 else 0.0


def _soonest_usable_window_reset(
    snapshot: quota_state.QuotaSnapshot,
) -> tuple[str, float] | None:
    """The ``(name, seconds)`` of the soonest still-usable window, or ``None``.

    A window is *usable* when it is present, healthy (not blocking) and has a
    positive reset countdown. Used to bound a quarantine whose limit name does
    not identify a window (absent/empty/unknown `limitName`, AC4), so the
    quarantine can never outlive the shortest window that is genuinely still
    open.
    """
    best: tuple[str, float] | None = None
    for name in quota_state.WINDOW_NAMES:
        window = snapshot.window(name)
        if window.blocking:
            continue
        seconds = window.seconds_to_reset
        if seconds <= 0:
            continue
        if best is None or seconds < best[1]:
            best = (name, float(seconds))
    return best


#: A quota window reads as "effectively empty" (i.e. it has rolled over) at
#: or below this consumption percentage. Used only by the window-quarantine
#: revalidation as strong evidence that a window reset, so an account that is
#: merely *near* its limit keeps its quarantine until the window actually
#: resets (LP-0MVPAE77Z002VGIA AC7).
_WINDOW_RESET_PERCENT = 1.0


def _window_limit_lifted(
    snapshot: quota_state.QuotaSnapshot,
    window: str,
    config: dict | None,
    remaining_seconds: float = 0.0,
) -> bool:
    """True when *snapshot* proves *window*'s limit has been lifted (AC7).

    Two signals, both requiring the window to be healthy (present, status ok)
    and its consumption to be back below the quota hard-stop threshold:

    - **rollover** — the window reads as effectively empty
      (:data:`_WINDOW_RESET_PERCENT`), which is what a reset does; or
    - **extended countdown** — the window now resets *later* than the
      quarantine would expire (``remaining_seconds``), so it must have rolled
      over since the quarantine was recorded.

    A window still sitting near its limit therefore keeps the quarantine until
    its own reset: over-quarantining is bounded by the window, whereas
    clearing early would dispatch to a still-limited account and burn a 429
    on every poll cycle.
    """
    try:
        w = snapshot.window(window)
    except Exception:
        return False
    if w.blocking:
        return False
    if w.percent >= quota_state.quota_exhaustion_percent(config):
        return False
    if w.percent <= _WINDOW_RESET_PERCENT:
        return True
    return w.seconds_to_reset > remaining_seconds


def _snapshot_shows_exhaustion(
    snapshot: quota_state.QuotaSnapshot, config: dict | None
) -> bool:
    """True when any window is blocking or at/above the hard-stop threshold.

    The legacy/account-level answer to "is this account still exhausted": a
    window that is missing, unhealthy, or consumed to the quota hard stop
    keeps the quarantine. A poll showing no window anywhere near the limit
    clears it (AC11).
    """
    threshold = quota_state.quota_exhaustion_percent(config)
    for name in quota_state.WINDOW_NAMES:
        w = snapshot.window(name)
        if w.blocking or w.percent >= threshold:
            return True
    return False


def _snapshot_reset_choice(
    snapshot: quota_state.QuotaSnapshot,
    config: dict | None,
    named_window: str | None,
) -> _WindowResetChoice | None:
    """Choose the quarantine duration a fresh snapshot supports (AC1-AC4/AC8).

    Resolution, in order:

    1. The quota window the 429 named (``metadata.limitName``) and whose own
       reset the snapshot reports as positive → quarantine for **that**
       window's remaining time, hard/explicit (AC1-AC3, AC5). This replaces
       the pre-fix behaviour of always using the monthly account-level reset.
    2. The named window's reset is non-positive (contradictory, stale
       snapshot) while upstream still 429s for it → bounded by the named
       period capped at the guess cap, recorded *guessed* so the self-healing
       probe revalidates it — never a multi-week explicit lockout (AC8).
    3. No usable limit name (absent/empty/unknown) → bounded by the **soonest
       usable window** reset, recorded *guessed*: never the monthly value
       while a shorter window is still open (AC4).
    4. No usable window at all → the account-level ``seconds_to_reset`` +
       margin path is retained, unchanged (AC4 tail).

    Returns ``None`` when nothing yields a positive duration (the caller then
    falls through to the message/guess cascade). Never raises.
    """
    if named_window is not None:
        seconds = _window_reset_seconds(snapshot, named_window)
        if seconds > 0:
            return _WindowResetChoice(seconds, True, named_window, "snapshot")
        bounded = min(
            float(
                _PERIOD_DEFAULT_SECONDS.get(
                    named_window, _USAGE_LIMIT_GUESS_MAX_SECONDS
                )
            ),
            _usage_limit_guess_cap_seconds(config),
        )
        return _WindowResetChoice(bounded, False, named_window, "snapshot-bounded")

    soonest = _soonest_usable_window_reset(snapshot)
    if soonest is not None:
        return _WindowResetChoice(soonest[1], False, soonest[0], "snapshot-bounded")

    account_seconds = snapshot.seconds_to_reset
    if account_seconds > 0:
        return _WindowResetChoice(float(account_seconds), True, None, "snapshot")
    return None


def _usage_limit_reset_info(
    response: Response,
    body_text: str,
    config: dict | None = None,
    provider_cfg: dict | None = None,
) -> _UsageLimitReset | None:
    """Return the resolved usage-limit reset for a 429 error response.

    Recognizes ``GoUsageLimitError`` (LP-0MSLJPOCC0001ROJ), any usage-limit
    error variant that carries a reset duration in its message (including
    ``FreeUsageLimitError`` responses that include one), and the
    ``insufficient_quota`` / ``free_daily_limit_exceeded`` markers (the
    observed MunitoAI free-tier daily-limit body, LP-0MVT8SAZE00570J5 AC1).
    Those markers are read from the top level **and** from a nested ``error``
    dict, because gateways disagree about the nesting.

    Resolution order, **window-aware** (LP-0MVPAE77Z002VGIA): for an
    ``opencode-*`` entry with a **fresh** quota snapshot and quota behaviour
    strictly enabled, the quarantine is derived from the quota window the 429
    named in ``metadata.limitName``:

    - a known window (``rolling`` / ``weekly`` / ``monthly``) with a positive
      reset countdown quarantines for **that window's** remaining time + the
      2-minute margin, as a hard ``explicit=True`` quarantine
      (``source=snapshot``, AC1-AC3);
    - a known window whose snapshot reset is non-positive (contradictory —
      stale evidence) is bounded by the named period capped at
      :func:`_usage_limit_guess_cap_seconds` and marked *guessed* so the
      self-healing probe revalidates it (``source=snapshot-bounded``, AC8);
    - an absent, empty or unknown ``limitName`` (e.g. the documentation-only
      upstream ``daily``) is bounded by the **soonest usable window** reset and
      marked *guessed*, so it can never outlive the shortest open window —
      in particular never the monthly value (AC4);
    - when no window yields a usable reset, the account-level
      :attr:`~proxy.quota_state.QuotaSnapshot.seconds_to_reset` (monthly) path
      is retained unchanged (AC4 tail).

    Otherwise (non-``opencode-*`` entry, or stale/absent/disabled/dry-run
    quota state) the previous cascade is unchanged: an explicit
    ``Resets in 22hr 43min`` duration is honoured in full; an absolute
    ``resets at 2026-10-30 00:00 UTC`` instant is parsed by
    :func:`_parse_resets_at_timestamp` and honoured as explicit evidence,
    **bounded** to the period the payload names (daily → 24 h, else the guess
    cap) so a far-future or clock-skewed timestamp cannot lock the account out
    indefinitely; when neither is present, ``metadata.limitName`` / the
    payload's period wording supplies a GUESSED period capped at
    :func:`_usage_limit_guess_cap_seconds` (24h by default) — the full 30-day
    period is never used without explicit evidence (LP-0MUQTCMW2001VXH8). An
    ``insufficient_quota`` 429 with no reset information of any kind is
    quarantined *guessed* for the cap (self-healing probe, never persisted) so
    an out-of-credit account is not re-probed every ~60 s. The 2-minute safety
    margin is added to every returned duration.

    The chosen window (if any) is carried on the returned
    :class:`_UsageLimitReset` so the quarantine can be persisted with it and
    revalidated as soon as a fresh poll reports that window lifted (AC7).
    An absolute-timestamp reset names no quota *window*, so it is recorded
    without window metadata and revalidated as a legacy entry.

    Returns ``None`` when the response is not a 429/402 usage-limit error or no
    reset duration can be computed — callers then fall back to the existing
    ``FreeUsageLimitError`` 3-hour cooldown / generic rate-limit handling.

    Expected upstream format (observed from opencode.ai/zen):
        HTTP 429
        Body: {"type": "error", "error": {"type": "GoUsageLimitError",
              "message": "Weekly usage limit reached. Resets in 22hr 43min."},
              "metadata": {"limitName": "weekly"}}

    Expected daily-limit format (observed from api.munito.ai):
        HTTP 429
        Body: {"error": {"message": "The daily free limit of
              deepseek-ai/deepseek-v4-flash is reached. It resets at
              2026-10-30 00:00 UTC. Add credits to continue now.",
              "type": "insufficient_quota", "code":
              "free_daily_limit_exceeded"}}

    HTTP 402 (``Payment Required``) is accepted as well as 429: a genuinely
    exhausted prepaid balance surfaces as a 402 / usage-limit body, and the
    balance-exhaustion path (``_balance_exhaustion_reset_info``) resolves the
    SAME reset-aware quarantine from it (LP-0MW46PBWL008T317). Any other
    status is never a usage-limit reset event.
    """
    status = int(getattr(response, "status_code", 0) or 0)
    if status not in (402, 429):
        return None

    try:
        payload = json.loads(body_text) if body_text else None
    except Exception:
        payload = None

    err_types: list[str] = []
    codes: list[str] = []
    message = None
    limit_name = None
    if isinstance(payload, dict):
        # Two-candidate reading (payload then nested ``error``), matching
        # ``_is_account_rate_limit_error``: some gateways put the markers at
        # the top level (observed api.munito.ai), others nest them under
        # ``error`` (OpenAI-style), and the top-level ``type`` may be a generic
        # wrapper such as ``"error"`` — so every candidate is inspected
        # instead of taking the first non-empty value.
        candidates = [payload]
        error = payload.get("error")
        if isinstance(error, dict):
            candidates.append(error)
        for cand in candidates:
            cand_type = str(cand.get("type", "")).strip().lower()
            cand_code = str(cand.get("code", "")).strip().lower()
            if cand_type:
                err_types.append(cand_type)
            if cand_code:
                codes.append(cand_code)
            if message is None and isinstance(cand.get("message"), str):
                message = cand["message"]
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            limit_name = str(metadata.get("limitName", "")).strip().lower()

    quota_marker = any(
        err_type == "insufficient_quota" for err_type in err_types
    ) or "free_daily_limit_exceeded" in codes
    if not quota_marker and not any(
        err_type in ("gousagelimiterror", "freeusagelimiterror")
        for err_type in err_types
    ):
        return None

    if provider_cfg is not None:
        snapshot = _quota_snapshot_for_reset(provider_cfg, config)
        if snapshot is not None:
            choice = _snapshot_reset_choice(
                snapshot,
                config,
                quota_state.window_for_limit_name(limit_name),
            )
            if choice is not None:
                logger.info(
                    "usage-limit reset source=%s provider=%s account=%s "
                    "window=%s seconds_to_reset=%.0f limit=%s",
                    choice.source,
                    provider_cfg.get("name", ""),
                    _usage_limit_account_key(provider_cfg),
                    choice.window or "account",
                    choice.seconds + _USAGE_LIMIT_RESET_MARGIN_SECONDS,
                    limit_name or "",
                )
                return _UsageLimitReset(
                    choice.seconds + _USAGE_LIMIT_RESET_MARGIN_SECONDS,
                    choice.explicit,
                    limit_name,
                    choice.window,
                )

    account = (
        _usage_limit_account_key(provider_cfg)
        if isinstance(provider_cfg, dict)
        else None
    )
    period = _usage_limit_period_name(message, limit_name, codes)
    seconds = _parse_resets_in(message) if message else None
    if seconds is not None:
        if account is not None:
            logger.info(
                "usage-limit reset source=message provider=%s account=%s "
                "seconds_to_reset=%.0f limit=%s",
                provider_cfg.get("name", ""),
                account,
                float(seconds),
                limit_name or "",
            )
        return _UsageLimitReset(
            float(seconds) + _USAGE_LIMIT_RESET_MARGIN_SECONDS, True, limit_name
        )

    timestamp_seconds = _parse_resets_at_timestamp(message) if message else None
    if timestamp_seconds is not None:
        # Explicit evidence, but bounded by the period the payload itself
        # names (daily → 24h) so a malformed / far-future / clock-skewed
        # timestamp cannot lock the account out indefinitely (AC4). A payload
        # naming no period is bounded by the guessed-period cap instead.
        bound = (
            float(_PERIOD_DEFAULT_SECONDS[period])
            if period is not None
            else _usage_limit_guess_cap_seconds(config)
        )
        bounded = min(float(timestamp_seconds), bound)
        if account is not None:
            logger.info(
                "usage-limit reset source=timestamp provider=%s account=%s "
                "seconds_to_reset=%.0f limit=%s",
                provider_cfg.get("name", ""),
                account,
                bounded + _USAGE_LIMIT_RESET_MARGIN_SECONDS,
                period or limit_name or "",
            )
        return _UsageLimitReset(
            bounded + _USAGE_LIMIT_RESET_MARGIN_SECONDS,
            True,
            period or limit_name,
        )

    if period in _PERIOD_DEFAULT_SECONDS:
        guessed = min(
            float(_PERIOD_DEFAULT_SECONDS[period]),
            _usage_limit_guess_cap_seconds(config),
        )
        if account is not None:
            logger.info(
                "usage-limit reset source=guess provider=%s account=%s "
                "seconds_to_reset=%.0f limit=%s",
                provider_cfg.get("name", ""),
                account,
                guessed + _USAGE_LIMIT_RESET_MARGIN_SECONDS,
                period,
            )
        return _UsageLimitReset(
            guessed + _USAGE_LIMIT_RESET_MARGIN_SECONDS, False, period
        )

    if quota_marker:
        # An out-of-credit account with no reset information of any kind: a
        # capped GUESS (self-healing probe, never persisted) instead of the
        # generic ~60 s re-probe loop this item exists to remove (AC4).
        guessed = _usage_limit_guess_cap_seconds(config)
        if account is not None:
            logger.info(
                "usage-limit reset source=guess provider=%s account=%s "
                "seconds_to_reset=%.0f limit=%s",
                provider_cfg.get("name", ""),
                account,
                guessed + _USAGE_LIMIT_RESET_MARGIN_SECONDS,
                limit_name or "",
            )
        return _UsageLimitReset(
            guessed + _USAGE_LIMIT_RESET_MARGIN_SECONDS, False, limit_name
        )
    return None


def _usage_limit_reset_seconds(
    response: Response,
    body_text: str,
    config: dict | None = None,
    provider_cfg: dict | None = None,
) -> float | None:
    """Backwards-compatible wrapper returning only the reset duration.

    See :func:`_usage_limit_reset_info` for the snapshot-vs-message-vs-guessed
    detail and the optional ``provider_cfg`` snapshot preference.
    """
    info = _usage_limit_reset_info(response, body_text, config, provider_cfg)
    return info.seconds if info is not None else None


def _set_usage_limit_quarantine(
    account: str, reset: _UsageLimitReset
) -> None:
    """Record a usage-limit quarantine and persist it (best effort).

    Guessed (period-name-only) quarantines are tagged in
    ``_usage_reset_guessed`` so they are capped at read time, skipped by the
    persistence layer, and eligible for self-healing probes
    (LP-0MUQTCMW2001VXH8). The quota window that bounded the quarantine (when
    known) is recorded in ``_usage_reset_window`` so a later fresh poll can
    clear it as soon as that window is reported lifted (LP-0MVPAE77Z002VGIA
    AC7); entries without a window (message durations, x-ratelimit headers,
    legacy state) carry no metadata and are revalidated as legacy entries.

    The quarantine is **cumulative**: an existing quarantine is never cleared
    or shortened by a later reset (LP-0MW46PBWL008T317 AC4). A fresh
    balance-exhaustion signal arriving while a longer usage-limit quarantine
    is already recorded leaves the recorded expiry and metadata untouched; a
    longer new reset replaces it.
    """
    existing = _usage_reset_at.get(account)
    now = time.time()
    if existing is not None and existing - now > reset.seconds:
        # A longer quarantine is already recorded — never clear or shorten it
        # (LP-0MW46PBWL008T317 AC4). The existing metadata (window,
        # guessed/explicit marking) stays too, so the recorded state remains
        # internally consistent.
        logger.info(
            "usage-limit quarantine kept for account=%s: existing longer "
            "(%ds remaining) than the new reset (%ds)",
            account,
            int(existing - now),
            int(reset.seconds),
        )
        return
    _usage_reset_at[account] = now + reset.seconds
    if reset.explicit:
        _usage_reset_guessed.discard(account)
    else:
        _usage_reset_guessed.add(account)
    if reset.window:
        _usage_reset_window[account] = reset.window
    else:
        _usage_reset_window.pop(account, None)
    _persist_provider_state_best_effort()


def clear_usage_limit_quarantine(account: str | None = None) -> list[str]:
    """Clear pending usage-limit quarantine entries at runtime.

    With ``account`` set, clears just that account (a no-op when absent).
    With ``account`` ``None``, clears every pending entry. Returns the list of
    cleared account keys and persists the change (best effort). This backs the
    ``POST /admin/clear-usage-limit`` escape hatch so an operator can
    reintroduce a healthy account without restarting the proxy
    (LP-0MUQTCMW2001VXH8).
    """
    if account is None:
        cleared = list(_usage_reset_at)
        _usage_reset_at.clear()
        _usage_reset_guessed.clear()
        _usage_reset_window.clear()
        _usage_limit_last_probe.clear()
    elif account in _usage_reset_at:
        del _usage_reset_at[account]
        _usage_reset_guessed.discard(account)
        _usage_reset_window.pop(account, None)
        _usage_limit_last_probe.pop(account, None)
        cleared = [account]
    else:
        cleared = []
    if cleared:
        _persist_provider_state_best_effort()
    return cleared


def _usage_reset_remaining(failure_domain: str) -> float:
    """Return the remaining seconds before a usage-limit reset for an account
    / failure-domain key (see ``_usage_limit_account_key``).

    Returns 0.0 when the domain has no pending usage reset or its reset time
    has passed (expired entries are cleaned up lazily, mirroring the cooldown
    dict behaviour).
    """
    expiry = _usage_reset_at.get(failure_domain)
    if expiry is None:
        return 0.0
    remaining = expiry - time.time()
    if remaining <= 0:
        del _usage_reset_at[failure_domain]
        _usage_reset_guessed.discard(failure_domain)
        _usage_reset_window.pop(failure_domain, None)
        _usage_limit_last_probe.pop(failure_domain, None)
        return 0.0
    return remaining


# ---------------------------------------------------------------------------
# Usage-limit self-healing probe (LP-0MUQTCMW2001VXH8)
# ---------------------------------------------------------------------------


async def _default_usage_limit_probe_transport(provider_cfg: dict) -> bool:
    """Send a cheap probe request to the provider's upstream.

    Returns True on any 2xx response (the account can serve again). A missing
    endpoint/api key, a non-2xx status, or any transport error returns False —
    the caller then keeps the quarantine. Never raises.
    """
    endpoint = str(provider_cfg.get("endpoint", "") or "").rstrip("/")
    if not endpoint:
        return False
    api_key = None
    api_key_env = provider_cfg.get("api_key_env")
    if api_key_env:
        api_key = os.environ.get(api_key_env)
    if not api_key:
        api_key = provider_cfg.get("api_key")
    if not api_key:
        return False
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    try:
        # opencode gateways reject requests without a session id header.
        from .proxy_remote import _is_opencode_upstream

        if _is_opencode_upstream(endpoint):
            headers["x-opencode-session"] = "usage-limit-probe"
    except Exception:
        pass
    model = provider_cfg.get("model") or provider_cfg.get("name") or "probe"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "stream": False,
    }
    try:
        async with httpx.AsyncClient(timeout=_USAGE_LIMIT_PROBE_TIMEOUT_SECONDS) as client:
            response = await client.post(
                f"{endpoint}/v1/chat/completions",
                headers=headers,
                json=payload,
            )
    except Exception:
        logger.info(
            "usage-limit probe transport error for account=%s",
            _usage_limit_account_key(provider_cfg),
            exc_info=True,
        )
        return False
    return 200 <= int(response.status_code) < 300


async def _probe_usage_limit_account(provider_cfg: dict) -> bool:
    """Return True when a quarantined account is usable again.

    Uses the injectable ``_usage_limit_probe_transport`` when set (tests),
    otherwise :func:`_default_usage_limit_probe_transport`. Never raises: any
    error is treated as "still unavailable" (False).
    """
    transport = _usage_limit_probe_transport
    try:
        if transport is not None:
            return bool(await transport(provider_cfg))
        return bool(await _default_usage_limit_probe_transport(provider_cfg))
    except Exception:
        logger.info(
            "usage-limit probe failed for account=%s (keeping quarantine)",
            _usage_limit_account_key(provider_cfg),
            exc_info=True,
        )
        return False


async def _maybe_probe_quarantined_accounts(
    model_config: dict,
    config: dict | None = None,
) -> None:
    """Self-heal quotas before routing: probe guesses, revalidate windows.

    Three revalidation paths, all on the existing cadence (never per-request
    polling, no blocking I/O on the request path):

    - **Guessed** quarantines (``_usage_reset_guessed``): the existing cheap
      transport probe, interval-gated, clears on success
      (LP-0MUQTCMW2001VXH8).
    - **Window-derived** quarantines (window metadata in
      ``_usage_reset_window``): revalidated from a fresh quota snapshot —
      when the window that produced the quarantine is reported lifted, the
      quarantine is cleared without any network call (AC7).
    - **Legacy** entries (no window metadata): cleared by the first healthy
      poll that shows no window exhausted, so a schema version-1 state file
      can never survive as a multi-week lockout (AC11).

    Hard explicit quarantines with a window are deliberately revalidated
    rather than probed: the fast path reintroduces them without upstream
    traffic the moment their own window rolls over.

    Never raises.
    """
    if not _usage_reset_at:
        return
    now = time.time()
    seen: set[str] = set()
    for provider_cfg in (model_config.get("providers") or []):
        if not isinstance(provider_cfg, dict):
            continue
        account = _usage_limit_account_key(provider_cfg)
        if account in seen:
            continue
        seen.add(account)
        if account not in _usage_reset_at:
            _usage_reset_guessed.discard(account)
            continue
        if account in _usage_reset_guessed:
            # Soft guess: cheap transport probe, interval-gated.
            last = _usage_limit_last_probe.get(account, 0.0)
            if now - last < _USAGE_LIMIT_PROBE_INTERVAL_SECONDS:
                continue
            _usage_limit_last_probe[account] = now
            if await _probe_usage_limit_account(provider_cfg):
                logger.info(
                    "usage-limit probe succeeded; clearing quarantine for "
                    "account=%s",
                    account,
                )
                clear_usage_limit_quarantine(account)
            continue
        # Hard window-derived / legacy entry: revalidate from a fresh snapshot.
        _revalidate_quarantine_from_snapshot(account, provider_cfg, config)


def _revalidate_quarantine_from_snapshot(
    account: str, provider_cfg: dict, config: dict | None
) -> bool:
    """Clear a quarantined *account* when a fresh poll proves the limit lifted.

    Window-derived entries are cleared when the window that produced them is
    reported lifted (healthy and below the hard-stop threshold); legacy
    entries (no window metadata — schema version 1, or the account-level
    fallback) are cleared on the first poll showing no window exhausted. A
    missing/stale snapshot, or a snapshot that still shows exhaustion, keeps
    the quarantine.

    Returns True when the quarantine was cleared. Never raises.
    """
    try:
        snapshot = _fresh_quota_snapshot(provider_cfg, config)
    except Exception:
        return False
    if snapshot is None:
        return False
    window = _usage_reset_window.get(account)
    if window:
        remaining = _usage_reset_at.get(account, 0.0) - time.time()
        if not _window_limit_lifted(snapshot, window, config, remaining):
            return False
    elif _snapshot_shows_exhaustion(snapshot, config):
        return False
    logger.info(
        "usage-limit quarantine lifted account=%s window=%s reason=window_reset",
        account,
        window or "unknown",
    )
    clear_usage_limit_quarantine(account)
    return True


# ---------------------------------------------------------------------------
# Shared fallback primitives (extracted from proxy_with_remote_fallback and
# proxy_with_fallback to eliminate duplicated state-machine logic)
# ---------------------------------------------------------------------------


def _record_attempt(attempts: list[dict[str, Any]], **fields) -> None:
    """Append a diagnostic attempt entry to the attempts list.

    Each entry records which provider was tried, the outcome, and optional
    diagnostic payload (status code, body snippet, cooldown, etc.).
    """
    attempts.append(dict(fields))


class StreamingPreContentError(Exception):
    """Raised when a remote streaming response fails before delivering any
    content-bearing chunk (stall-exhausted, empty response, or stream error).

    The fallback chain catches this, marks the provider unavailable (Tier-2
    cooldown), and routes to the next provider in the chain
    (LP-0MSETOTWY000SU0Z / proxy/docs/error-analysis-2026-08-03.md
    Recommendation 1).
    """

    def __init__(self, provider_name: str, reason: str):
        self.provider_name = provider_name
        self.reason = reason
        super().__init__(f"pre-content stream failure for {provider_name}: {reason}")


class StreamingRecoverableAfterReasoningError(Exception):
    """Raised when a remote streaming response stalls AFTER delivering
    reasoning_content but BEFORE any final-answer content (and with zero
    tool_calls) was delivered.

    This is the mid-stream re-route signal (LP-0MSF1PUM90099ZSW): the client
    has not committed to a final answer (no final content chunk forwarded, no
    tool-result round-trip), so the fallback chain can re-route the SAME
    request to the next provider instead of surfacing an error that tells the
    client to retry.

    Tool-call-only stalls do NOT use this exception: once tool_calls are
    delivered, re-routing would make the model re-plan the request, so they
    terminate via the existing enriched-error path (operator decision Q1).
    """

    def __init__(self, provider_name: str, reason: str):
        self.provider_name = provider_name
        self.reason = reason
        super().__init__(f"mid-stream stall after reasoning for {provider_name}: {reason}")


class ChainExhaustedError(Exception):
    """Raised when a fallback chain CYCLE exhausts every provider.

    This is the distinguishable exhaustion signal at the chain-hold wrapper
    boundary (LP-0MSH94Z7K007VKC9): the fallback cycle functions raise it from
    their exhaustion tail instead of returning an error response, so the
    cycle-hold wrapper can decide whether to hold + restart a new cycle from
    the first provider, or return the carried response verbatim once the hold
    bound is reached. Genuine mid-stream failures NEVER raise this — they
    re-route inside the cycle or return a normal (non-exhaustion) response.

    Attributes:
        response: The response the exhausted chain would have returned
            (503 "All providers exhausted", first-provider error, time-window
            exhaustion, etc.).
    """

    def __init__(self, response: Response):
        self.response = response
        super().__init__(f"provider chain exhausted: status={getattr(response, 'status_code', '?')}")


def _classify_stream_chunk(chunk: bytes) -> tuple[bool, bool, bool, bool, bool]:
    """Classify one raw SSE chunk for pre-content recovery pre-flight.

    Returns ``(has_final_content, has_tool_calls, has_reasoning,
    is_terminal_error, is_done)`` where:
    - ``has_final_content``: the chunk carries a non-empty final-answer
      ``content`` delta — the commit point for mid-stream re-route
      (LP-0MSF1PUM90099ZSW).
    - ``has_tool_calls``: the chunk carries a non-empty ``tool_calls`` delta
      (intermediate; terminate-eligible).
    - ``has_reasoning``: the chunk carries a non-empty ``reasoning_content``
      delta (intermediate; re-route-eligible).
    - ``is_terminal_error``: a choice carries ``finish_reason: "error"``.
    - ``is_done``: a ``[DONE]`` marker or ``finish_reason: "stop"``.

    Keep-alive comments (``: keep-alive``) and non-``data:`` lines are
    ignored, so a stalled-but-alive stream yields all-False until either
    content or a terminal event arrives.
    """
    has_final_content = False
    has_tool_calls = False
    has_reasoning = False
    is_terminal_error = False
    is_done = False
    try:
        text = chunk.decode("utf-8", errors="replace")
    except Exception:
        return False, False, False, False, False
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            is_done = True
            continue
        try:
            j = json.loads(payload)
        except Exception:
            continue
        for choice in j.get("choices", []):
            if not isinstance(choice, dict):
                continue
            fr = choice.get("finish_reason")
            if fr == "error":
                is_terminal_error = True
            elif fr == "stop":
                is_done = True
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            c = delta.get("content")
            if isinstance(c, str) and c.strip():
                has_final_content = True
            tc = delta.get("tool_calls")
            if isinstance(tc, list) and tc:
                has_tool_calls = True
            rc = delta.get("reasoning_content")
            if isinstance(rc, str) and rc.strip():
                has_reasoning = True
    return has_final_content, has_tool_calls, has_reasoning, is_terminal_error, is_done


async def _preflight_streaming_response(
    response: Response,
    request,
    provider_name: str,
) -> Response:
    """Pre-consume a 2xx streaming response up to the commit point or a
    terminal event, so a mid-stream failure can re-route.

    Reads the response body iterator chunk-by-chunk, buffering intermediate
    chunks (reasoning_content / tool_calls) WITHOUT forwarding them, until one
    of:
    - the commit point: a final-answer ``content`` chunk arrives → returns a
      wrapped response that replays the buffered chunks in order then
      continues the original iterator (LP-0MSF1PUM90099ZSW commit point);
    - a terminal ``finish_reason: error`` event arrives with only
      reasoning_content delivered (zero tool_calls, zero final content) →
      raises :class:`StreamingRecoverableAfterReasoningError` so the fallback
      chain re-routes to the next provider (buffer discarded);
    - a terminal ``finish_reason: error`` event arrives with zero content of
      any kind → raises :class:`StreamingPreContentError` (existing behavior,
      LP-0MSETOTWY000SU0Z);
    - a terminal ``finish_reason: error`` event arrives with tool_calls
      delivered → returns the wrapped response as-is (replay buffer +
      continue): the enriched error event reaches the client and the chain
      does NOT re-route (operator decision Q1, tool-call-only stalls
      terminate);
    - the stream ends with zero content (empty response) → raises
      :class:`StreamingPreContentError`;
    - a stream exception occurs with zero content → raises
      :class:`StreamingPreContentError`.

    ``[DONE]`` / ``finish_reason: stop`` markers are consumed but do NOT
    terminate the pre-flight: the upstream generator retries empty responses
    internally (LP-0MRF77A0E0026B9T) and only yields a terminal error event
    once those retries are exhausted, so the pre-flight keeps consuming until
    content or that terminal error.

    Args:
        response: The candidate response from the remote provider.
        request: The client request (for disconnect checks).
        provider_name: Config entry name, used for the error signal.

    Returns:
        The (possibly wrapped) response to stream to the client.
    """
    if not _is_streaming_response(response) or int(getattr(response, "status_code", 0) or 0) >= 400:
        return response

    original = response.body_iterator
    buffered: list[bytes] = []
    saw_final_content = False
    saw_tool_calls = False
    saw_reasoning = False
    disconnected = False
    try:
        while True:
            try:
                if await request.is_disconnected():
                    disconnected = True
                    break
            except Exception:
                pass
            try:
                chunk = await original.__anext__()
            except StopAsyncIteration:
                break
            except Exception as exc:
                if not (saw_final_content or saw_tool_calls or saw_reasoning):
                    raise StreamingPreContentError(
                        provider_name,
                        f"stream_exception:{type(exc).__name__}",
                    ) from exc
                break
            buffered.append(chunk)
            (
                has_final_content,
                has_tool_calls,
                has_reasoning,
                is_terminal_error,
                _is_done,
            ) = _classify_stream_chunk(chunk)
            # Accumulate what has been delivered so far (buffered intermediate
            # chunks count toward the stall classification decision).
            saw_final_content = saw_final_content or has_final_content
            saw_tool_calls = saw_tool_calls or has_tool_calls
            saw_reasoning = saw_reasoning or has_reasoning
            if has_final_content:
                saw_final_content = True
                break
            if is_terminal_error:
                if saw_tool_calls:
                    # Tool-call-only stall: terminate via the enriched error
                    # (replay buffer + continue; the error event is in the
                    # stream). No re-route (operator decision Q1).
                    break
                if saw_reasoning:
                    raise StreamingRecoverableAfterReasoningError(
                        provider_name,
                        "stall_after_reasoning",
                    )
                raise StreamingPreContentError(provider_name, "finish_reason:error")
            # [DONE] / finish_reason: stop with zero content is NOT terminal
            # here — the generator retries empty responses internally and only
            # yields a terminal error event once those retries are exhausted
            # (LP-0MRF77A0E0026B9T). Keep consuming.
    except GeneratorExit:
        raise

    if disconnected:
        # Client is gone — hand the (partially consumed) response back as-is;
        # re-routing to another provider would be wasteful.
        return response

    if not (saw_final_content or saw_tool_calls or saw_reasoning):
        raise StreamingPreContentError(provider_name, "empty_response")

    async def _replay_and_continue():
        for c in buffered:
            yield c
        async for c in original:
            yield c

    return StreamingResponse(
        _replay_and_continue(),
        media_type=response.media_type,
        headers=dict(response.headers),
        status_code=response.status_code,
    )


def _handle_streaming_success(
    response: Response,
    provider_name: str,
    provider_type: str,
    attempts: list[dict[str, Any]],
    prev_provider: str | None,
    fallback_reason: str | None,
    path: str,
    session_id: str | None = None,
    budget_evidence: dict[str, Any] | None = None,
    request=None,
) -> Response | None:
    """If *response* is a 2xx StreamingResponse, record the attempt, add
    the ``X-Provider`` header, log the fallback (if one occurred), and
    return the augmented response.

    The ``Fallback triggered`` line carries ``session=``/``attempt=`` (and the
    budget evidence for ``provider_budget_exhausted*`` reasons) so per-session attribution
    never has to guess (LP-0MVMBMSWR0036RES AC1-AC3).

    Returns ``None`` if *response* is **not** a streaming success (caller
    should continue normal processing).
    """
    if _is_streaming_response(response) and int(getattr(response, "status_code", 0) or 0) < 400:
        _record_attempt(
            attempts,
            provider=provider_name,
            type=provider_type,
            status="streaming_success",
            status_code=int(getattr(response, "status_code", 0) or 0),
        )
        # Reset exponential-backoff failure count on success
        _reset_provider_failure_count(provider_name)
        # Reset sibling-failure count on success (LP-0MTPMF03P0046MFG)
        _reset_sibling_failure_count(provider_name)
        result = _add_provider_header(response, provider_name)
        if prev_provider:
            logger.info(
                "Fallback triggered for model=%s, from=%s, to=%s, reason=%s%s",
                path, prev_provider, provider_name, fallback_reason or "streaming",
                _fallback_evidence(
                    session_id,
                    fallback_reason or "streaming",
                    budget_evidence,
                    request=request,
                ),
            )
        return result
    return None


def _route_redispatched_streaming_success(
    response: Response,
    provider_name: str,
    provider_type: str,
    attempts: list[dict[str, Any]],
    prev_provider: str | None,
    fallback_reason: str | None,
    path: str,
    session_id: str | None = None,
    budget_evidence: dict[str, Any] | None = None,
    request=None,
    provider_cfg: dict | None = None,
    body_json: dict | None = None,
) -> Response | None:
    """LP-0MXWBZU5A009KYLD: shared streaming-success routing for a FRESH
    response obtained *after* the loop's primary ``_handle_streaming_success``
    call — the post-queue lease re-dispatch and the local empty-retry loop.

    A ``StreamingResponse`` evaluated as non-streaming here would fall into
    the empty-response check (its body text reads as ``""``), misclassifying
    a successful local stream as ``empty_response``: local empty retries, a
    false ``client_disconnect`` from the abandoned generator, a
    local-provider cooldown and an avoidable remote fallback
    (herdr-1797799452-310619, turn 42f61cda).

    Mirrors the main loop's streaming-success handling: the local-400 streak
    reset and the resolved-model header. Returns the augmented response, or
    ``None`` when *response* is not a streaming success (the caller then
    continues its normal processing).
    """
    result = _handle_streaming_success(
        response, provider_name, provider_type, attempts,
        prev_provider, fallback_reason, path,
        session_id=session_id, budget_evidence=budget_evidence,
        request=request,
    )
    if result is None:
        return None
    if provider_type == "local":
        _reset_local_http_400_streak(session_id, provider_name, body_json)
    _add_resolved_model_header(result, provider_cfg)
    return result


async def _abandon_local_stream_response(response: Response, request) -> None:
    """LP-0MXWBZU5A009KYLD AC3: explicitly discard a local ``StreamingResponse``
    the proxy will not return to the client.

    Marks the request scope with the internal-discard verdict *before*
    closing the body iterator, so the router's generator-close attribution
    logs ``reason=internally_discarded`` instead of blaming a downstream
    ``client_disconnect`` for a proxy-internal abandon (the
    herdr-1797799452-310619 GC-close artefact). Closing also makes the
    discard deterministic instead of waiting for garbage collection. The
    close runs under a bounded wait so a wedged generator can never hang the
    routing decision. Best-effort: never raises.
    """
    try:
        mark_stream_internally_discarded(request)
    except Exception:
        pass
    try:
        iterator = getattr(response, "body_iterator", None)
        if iterator is not None and hasattr(iterator, "aclose"):
            await asyncio.wait_for(iterator.aclose(), timeout=5.0)
    except Exception:
        pass


def _prepend_sse_comment(response: Response, comment: str) -> Response:
    """Return a StreamingResponse whose body emits *comment* (an SSE comment
    line, e.g. ``: re-route provider=a->b reason=stall_after_reasoning``)
    before the original body bytes.

    If *response* is not a streaming response, the comment is dropped (the
    client gets the JSON/other body as-is) — the marker is best-effort.
    """
    if not _is_streaming_response(response):
        return response
    original = response.body_iterator
    comment_bytes = (comment if comment.endswith("\n\n") else comment + "\n\n").encode()

    async def _with_comment():
        yield comment_bytes
        async for c in original:
            yield c

    return StreamingResponse(
        _with_comment(),
        media_type=response.media_type,
        headers=dict(response.headers),
        status_code=response.status_code,
    )


def _build_fallback_success_response(
    response: Response,
    provider_name: str,
    provider_type: str,
    attempts: list[dict[str, Any]],
    prev_provider: str | None,
    fallback_reason: str | None,
    path: str,
    body_text: str = "",
    status_override: str = "success",
    session_id: str | None = None,
    budget_evidence: dict[str, Any] | None = None,
    request=None,
) -> Response:
    """Record a successful provider attempt, add the ``X-Provider`` header,
    log the fallback (if one occurred), and return the augmented response.

    This is the normal (non-streaming) success path used by both fallback
    entrypoints when a provider returns a successful response. The
    ``Fallback triggered`` line carries ``session=``/``attempt=`` plus the
    budget evidence for ``provider_budget_exhausted*`` reasons (LP-0MVMBMSWR0036RES).
    """
    _record_attempt(
        attempts,
        provider=provider_name,
        type=provider_type,
        status=status_override,
        status_code=int(getattr(response, "status_code", 0) or 0),
        body_snippet=(body_text[:512] if body_text else None),
    )
    # Reset exponential-backoff failure count on success
    _reset_provider_failure_count(provider_name)
    # Reset sibling-failure count on success (LP-0MTPMF03P0046MFG)
    _reset_sibling_failure_count(provider_name)
    result = _add_provider_header(response, provider_name)
    if prev_provider:
        logger.info(
            "Fallback triggered for model=%s, from=%s, to=%s, reason=%s%s",
            path,
            prev_provider,
            provider_name,
            fallback_reason or "unknown",
            _fallback_evidence(
                session_id,
                fallback_reason or "unknown",
                budget_evidence,
                request=request,
            ),
        )
    return result


def _local_dispatch_deferral_reason(
    response: Response, provider_type: str
) -> str | None:
    """Return the reason marker when *response* is a deferrable local 503.

    Only a local **503** carrying one of
    :data:`DEFERRABLE_LOCAL_DISPATCH_REASONS` is deferrable. Each marker names a
    verdict on the *request/prompt* — the measured ``prompt_progress`` proved
    the dispatch was re-prefilling far more than admission priced
    (``measured_cache_deficit``), the request already had a local dispatch
    cancelled post-deadline (``post_deadline_terminal``), or the session/prompt
    is inside its post-deadline thrash window (``prefill_thrash_cooldown``) —
    none of which says anything about local's health for any *other* session.

    The exemption is **reason-scoped**, never "any 503 from local": an
    unmarked local 503, another status code, or a 503 carrying a different
    marker all keep the pre-change quarantine. The marker is read from the
    response's in-process attribute as well as its header, so a header lost in
    transit cannot silently re-enable the entry cooldown.
    """
    if provider_type != "local":
        return None
    try:
        if int(getattr(response, "status_code", 0) or 0) != 503:
            return None
    except Exception:  # pragma: no cover - response stand-ins
        return None
    marker = admission_reserve.local_dispatch_reason(response)
    if marker is None:
        return None
    return DEFERRABLE_LOCAL_DISPATCH_REASONS.get(marker)


def _note_local_route_arm(
    provider_type: str,
    cooldown_seconds: float,
    config: dict | None = None,
    reason: str = LOCAL_ROUTE_REASON_PROVIDER_COOLDOWN,
) -> None:
    """Feed the local-route starvation detector (LP-0MVWFKIVO007EGDU AC11).

    Called *after* an intended cooldown was applied, so the detector observes
    the same arming the chain will honour. Observability only: this never
    changes the cooldown, never touches the failure counter and never raises —
    a remote arm is ignored entirely (a remote cooldown is not local-route
    starvation) and so is a zero-length one.

    The measured 2026-10-31 fingerprint (217 arms / 5.5 h, local share 2.8 %)
    was produced by exactly this path, so the detector is fed from it rather
    than from a new poll.
    """
    if provider_type != "local":
        return
    try:
        record_local_route_arm(reason, cooldown_seconds, config=config)
    except Exception:  # pragma: no cover - observability must never fail an arm
        pass


def _handle_connection_error_in_fallback(
    exc: Exception,
    provider_name: str,
    provider_type: str,
    cooldown_seconds: float,
    attempts: list[dict[str, Any]],
    config: dict | None = None,
) -> bool:
    """If *exc* is a connection error, mark the provider unavailable, record
    a diagnostic attempt entry, and return ``True`` (caller should ``continue``
    to the next provider).

    Applies exponential backoff for remote providers (capped at configured
    *cooldown_seconds*, so setting it to 0 disables backoff entirely).

    Grace-period immunity (LP-0MV9UNIOZ009RIAN): while ``cold_start.is_cold()``
    is True and *provider_type* is ``"local"``, a connection error reflects the
    backend still warming up after a restart, not a provider fault — so it is
    DEFERRED instead of quarantined.  The attempt is recorded as
    ``cold_start_deferral``, no cooldown is applied and the failure counter is
    not bumped, letting the next chain cycle try local again immediately.

    Returns ``False`` if *exc* is **not** a connection error (caller should
    re-raise or handle differently).
    """
    if _is_connection_error(exc):
        if provider_type == "local" and cold_start.is_cold(config):
            _record_attempt(
                attempts,
                provider=provider_name,
                type=provider_type,
                status="cold_start_deferral",
                error=str(type(exc).__name__),
            )
            return True
        # LP-0MW42T6IJ006EQA3 AC1/AC3: a *refused* connection on a local
        # dispatch is deterministic — the backend has no listener. The
        # fail-fast inside ``_call_with_backend_retries`` already arms the
        # routing skip; arming here too covers a cycle whose local dispatch
        # surface raised directly (UI/direct ``proxy_to_local`` paths), so a
        # chain-hold cycle restarts with local skipped, never re-dispatching
        # the dead backend (no per-cycle retry storm).
        if provider_type == "local" and _is_connection_refused(exc):
            _arm_local_backend_unreachable(config)
            logger.warning(
                "backend_fail_fast provider=%s type=%s reason=connection_refused "
                "→ failing over to next provider%s",
                provider_name,
                provider_type,
                turn_field(),
            )
        cooldown = cooldown_seconds
        if provider_type == "remote" and cooldown_seconds > 0:
            count = _provider_failure_count.get(provider_name, 0)
            backoff = min(
                _BACKOFF_BASE_SECONDS * (2 ** count),
                _BACKOFF_MAX_SECONDS,
            )
            cooldown = min(backoff, cooldown_seconds)
            _provider_failure_count[provider_name] = count + 1
        mark_provider_unavailable(provider_name, cooldown)
        _note_local_route_arm(provider_type, cooldown, config=config)
        _record_attempt(
            attempts,
            provider=provider_name,
            type=provider_type,
            status="connection_error",
            error=str(type(exc).__name__),
        )
        return True
    return False


def _handle_http_error_with_cooldown(
    response: Response,
    provider_name: str,
    provider_type: str,
    cooldown_seconds: float,
    attempts: list[dict[str, Any]],
    body_text: str,
    config: dict | None = None,
    provider_cfg: dict | None = None,
) -> float:
    """Handle an HTTP error response: compute effective cooldown, mark the
    provider unavailable, record a diagnostic attempt entry, and return the
    effective cooldown duration.

    Applies exponential backoff for remote providers.

    When the provider entry opts into ``respect_ratelimit_headers`` (or the
    behaviour is enabled globally under ``server``), a 429 carrying parseable
    ``x-ratelimit-reset-*`` headers sets the cooldown to at least the upstream
    reset duration plus a small safety margin.  Exponential backoff still
    applies, so a cooldown is the *longer* of the two and repeated failures
    keep extending it sensibly (LP-0MVBHDNLB007ALLJ).

    Grace-period immunity (LP-0MV9UNIOZ009RIAN): while ``cold_start.is_cold()``
    is True and *provider_type* is ``"local"``, an HTTP 503 reflects llama-server
    still warming up after a restart, not a provider fault — so it is DEFERRED
    instead of quarantined.  The attempt is recorded as ``cold_start_deferral``
    (with the configured Retry-After hint), no cooldown is applied, the failure
    counter is not bumped, and the retry hint is returned so the caller can
    surface Retry-After.  Any other status code during the window still
    quarantines normally so genuine faults are not masked.

    Reason-scoped deferral (LP-0MVWFKESK0005G61, extended by
    LP-0MVXSSYTN001TBW5): a local 503 carrying a marker listed in
    ``DEFERRABLE_LOCAL_DISPATCH_REASONS`` means the router released or refused
    *this dispatch* for a reason about the request/prompt — the measured prefix
    deficit proved the prompt could not be served in time
    (``measured_cache_deficit``), this request already had a local dispatch
    cancelled post-deadline (``post_deadline_terminal``), or the session/prompt
    is inside its post-deadline window (``prefill_thrash_cooldown``) — not that
    local is unhealthy. Quarantining the entry starved every other session's
    ``prefer-local`` work while the GPU idled (measured 2026-10-31: 217 arms /
    5.5 h, local share 2.8 %; then 87.1 % of the 2026-11-01 cooldown skips came
    from the unmarked thrash-gate 503). Such a 503 is DEFERRED the same way:
    recorded as ``local_dispatch_deferral``, no entry cooldown, no
    failure-counter bump, and the response's own ``Retry-After`` returned as
    the hint. The aborting/refused prompt is still refused for the configured
    ``local_prefill_thrash_cooldown_seconds`` by the per-session/per-prompt
    window. The cold-start branch keeps precedence (AC3), and an unmarked 503
    is untouched.

    The caller is responsible for setting ``fallback_reason``, ``prev_provider``,
    and ``all_slot_exhaustion`` after calling this function, and for issuing
    ``continue``.
    """
    if (
        provider_type == "local"
        and cold_start.is_cold(config)
        and int(response.status_code) == 503
    ):
        retry_hint = cold_start.retry_after_seconds(config)
        _record_attempt(
            attempts,
            provider=provider_name,
            type=provider_type,
            status="cold_start_deferral",
            status_code=int(response.status_code),
            retry_after_seconds=retry_hint,
        )
        return float(retry_hint)

    local_deferral_reason = _local_dispatch_deferral_reason(
        response, provider_type
    )
    if local_deferral_reason is not None:
        # The response's own Retry-After is the only hint: the deferral applies
        # no cooldown (nothing is quarantined), so an absent header means "no
        # wait enforced" rather than the configured provider cooldown.
        retry_hint = _parse_retry_after(response) or 0.0
        _record_attempt(
            attempts,
            provider=provider_name,
            type=provider_type,
            status="local_dispatch_deferral",
            status_code=int(response.status_code),
            retry_after_seconds=retry_hint,
            reason=local_deferral_reason,
        )
        return float(retry_hint)

    # Parse Retry-After separately so we can respect it alongside backoff
    retry_after = _parse_retry_after(response)

    # Upstream x-ratelimit-* headers (LP-0MVBHDNLB007ALLJ): opt-in per entry or
    # globally; only consulted for a 429 so unrelated HTTP errors keep the
    # pre-existing behaviour exactly.  A missing/parseable-less reset leaves
    # the exponential-backoff guess untouched (AC3).
    ratelimit_reset: float | None = None
    ratelimit_over_limit = False
    if (
        provider_cfg is not None
        and int(response.status_code) == 429
        and _get_respect_ratelimit_headers(config, provider_cfg)
    ):
        ratelimit_over_limit = _ratelimit_over_limit(response.headers)
        ratelimit_reset = _parse_ratelimit_reset_seconds(response.headers)

    cooldown = cooldown_seconds
    if provider_type == "remote" and cooldown_seconds > 0:
        count = _provider_failure_count.get(provider_name, 0)
        backoff = min(
            _BACKOFF_BASE_SECONDS * (2 ** count),
            _BACKOFF_MAX_SECONDS,
        )
        cooldown = min(backoff, cooldown_seconds)
        _provider_failure_count[provider_name] = count + 1

    # Respect Retry-After header regardless of backoff
    if retry_after is not None:
        cooldown = max(cooldown, retry_after)

    # Honour the upstream's own reset timing when it is longer than the
    # backoff guess: at least the reset duration plus a safety margin.
    if ratelimit_reset is not None:
        margin = _get_ratelimit_cooldown_margin_seconds(config)
        cooldown = max(cooldown, ratelimit_reset + margin)

    # Account-scoped application (LP-0MVFA1VRT007T9HT): the reset also poisons
    # the failing API-key ACCOUNT (reset + 2-minute margin) so the wait outlives
    # the entry cooldown and is consumed by the exclusion / retry-after / chain
    # hold machinery unchanged. Only applied to a quota 429 that parsed a reset
    # header; a plain 429 with no reset signal keeps the pre-existing behaviour.
    account_quarantine_seconds: float | None = None
    if ratelimit_reset is not None and provider_cfg is not None:
        account_quarantine_seconds = _apply_ratelimit_account_quarantine(
            response, body_text, provider_cfg, ratelimit_reset
        )

    mark_provider_unavailable(provider_name, cooldown)
    _note_local_route_arm(provider_type, cooldown, config=config)
    attempt_fields: dict[str, Any] = {
        "provider": provider_name,
        "type": provider_type,
        "status": "http_error",
        "status_code": int(response.status_code),
        "body_snippet": (body_text[:512] if body_text else None),
        "cooldown_seconds": cooldown,
    }
    if ratelimit_reset is not None:
        attempt_fields["ratelimit_reset_seconds"] = ratelimit_reset
        attempt_fields["ratelimit_over_limit"] = ratelimit_over_limit
    if account_quarantine_seconds is not None:
        attempt_fields["account_quarantine_seconds"] = account_quarantine_seconds
    _record_attempt(attempts, **attempt_fields)
    return cooldown


def _observe_http_error_400(
    response: Response,
    provider_name: str,
    provider_type: str,
    path: str,
    body_text: str,
    fallback_reason: str,
) -> None:
    """Observability for remote HTTP 400 rejections (LP-0MSC1BNP90017L9K).

    Emits a per-fallback INFO log line containing the response body snippet
    (first 512 chars) and increments ``proxy_http_errors_total{status=400}``
    with the fallback reason, so rejection causes are discoverable without
    code changes. Best-effort: never raises.
    """
    try:
        if int(response.status_code) != 400 or provider_type != "remote":
            return
        snippet = (body_text or "")[:512]
        logger.info(
            "Remote HTTP 400 from provider=%s model=%s reason=%s body_snippet=%s",
            provider_name,
            path,
            fallback_reason,
            snippet,
        )
        try:
            from proxy.metrics import record_http_error

            record_http_error(path, "400", fallback_reason)
        except Exception:
            pass
    except Exception:
        pass


def _request_messages(body_json: Any) -> list[Any] | None:
    """Return the request's non-empty ``messages`` array, else ``None``.

    The fingerprint is only defined for a conversation, so a body without
    ``messages`` (health probes, model-listing style calls, tests) records no
    verdict at all rather than one for an empty history.
    """
    if not isinstance(body_json, dict):
        return None
    messages = body_json.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    return messages


def fingerprint_backoff_state(
    session_id: str | None,
    body_json: Any,
    *,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Return the per-prompt-fingerprint backoff verdict for this request.

    Read-side entry point for the typed-error layer (LP-0MW95BDJQ002DSVI) and
    the terminal breaker (LP-0MW95BE7X00574OL): they ask "is *this history* in
    a backoff window?" without touching fingerprint internals.

    Returns ``None`` when the request carries no conversation history (nothing
    to fingerprint) or the history has no recorded verdict; otherwise a dict
    with ``fingerprint``, ``entry`` (see
    :func:`proxy.fingerprint_backoff.get_backoff_entry`), ``expired`` and
    ``remaining_seconds``. An expired entry is still reported (``expired:
    True``, ``remaining_seconds: 0.0``) because the resend that follows it
    continues the ladder rather than restarting it.

    Cheap on the hot path: the fingerprint comes from the per-session hash
    chain (only appended messages are hashed, and a byte-identical resend
    hashes nothing), and a session that moved to a different history drops its
    previous entry as a side effect of resolving the new one (parent AC2's
    "changed history resets the backoff").
    """
    messages = _request_messages(body_json)
    if messages is None:
        return None
    fingerprint = fingerprint_backoff.fingerprint_for_session(session_id, messages)
    entry = fingerprint_backoff.get_backoff_entry(fingerprint)
    if entry is None:
        return None
    return {
        "fingerprint": fingerprint,
        "entry": entry,
        "expired": fingerprint_backoff.check_backoff_expired(fingerprint, now=now),
        "remaining_seconds": fingerprint_backoff.remaining_backoff_seconds(
            fingerprint, now=now
        ),
    }


def _reset_local_http_400_streak(
    session_id: str | None,
    provider_name: str,
    body_json: Any | None = None,
) -> None:
    """Reset the deterministic local-400 streak after a successful dispatch.

    A session whose local 400s are interspersed with successful local
    dispatches is NOT deterministic — only an unbroken same-session run of
    400s escalates (LP-0MTXEBQ4E001BMI2, mirroring the sibling-failure
    streak semantics). Called from the local success paths of
    ``_proxy_with_fallback_cycle``.

    LP-0MW95BCVV004LO0K: a local success also clears the per-prompt-fingerprint
    backoff for the history that just succeeded, so a session that recovers
    (or a history compacted into something llama-server accepts) restarts at
    the bottom of the ladder — parent AC2's "resets on any successful stream".
    Only a *local* success counts: the loop this guards is local 400 -> remote
    success -> local 400, so treating the remote success as recovery would stop
    the ladder ever advancing.
    """
    key = (session_id or "unknown", provider_name)
    _local_http_400_streaks.pop(key, None)
    messages = _request_messages(body_json)
    if messages is not None:
        fingerprint = fingerprint_backoff.fingerprint_for_session(session_id, messages)
        fingerprint_backoff.clear_backoff(fingerprint)


def _prune_local_http_400_streaks(now: float) -> None:
    """Drop stale (session, provider) local-400 streak entries.

    Keeps the in-memory streak dict bounded (LP-0MTXEBQ4E001BMI2); entries
    whose window has fully elapsed are removed on the prune path.
    """
    for key in list(_local_http_400_streaks):
        entry = _local_http_400_streaks[key]
        if now - float(entry.get("start", 0.0)) > _DETERMINISTIC_LOCAL_400_WINDOW_SECONDS:
            del _local_http_400_streaks[key]


def _observe_local_http_error_400(
    response: Response,
    provider_name: str,
    path: str,
    body_text: str,
    session_id: str | None = None,
    body_json: Any | None = None,
) -> None:
    """Observability for local HTTP 400 fallbacks (LP-0MTXEBQ4E001BMI2).

    A local 400 is otherwise silent: the local-4xx branch falls back to the
    next provider without cooldown and without any log/metric, so a
    request-shape rejection that is deterministic for a session (repeats
    turn after turn on the same history) invisibly routes remote forever.

    This helper makes every occurrence visible:

    1. **Per occurrence (AC1):** INFO log line with the upstream body
       snippet plus ``proxy_http_errors_total{status=400, reason="local_http_400"}``
       so the rejection cause is discoverable (the snippet is the first
       diagnostic an operator needs to root-cause a compacted-pointer or
       request-shape 400).
    2. **Deterministic repeat (AC2):** when the same session repeats the
       400 within the sliding window (threshold ``_DETERMINISTIC_LOCAL_400_THRESHOLD``),
       a WARNING + ``local_http_400_deterministic`` metric escalates the
       failure instead of silently routing remote each turn.

    Transient one-off 400s never cooldown the local provider (the caller's
    ``http_error_no_cooldown`` path is unchanged — AC4). Best-effort: never
    raises.
    """
    try:
        if int(getattr(response, "status_code", 0) or 0) != 400:
            return
        snippet = (body_text or "")[:512]
        logger.info(
            "Local HTTP 400 from provider=%s model=%s session=%s body_snippet=%s",
            provider_name,
            path,
            session_id or "unknown",
            snippet,
        )
        try:
            from proxy.metrics import record_http_error

            record_http_error(path, "400", "local_http_400")
        except Exception:
            pass

        # Deterministic-repeat escalation (AC2): same session + provider
        # rejecting turn after turn is a request-shape incompatibility that
        # will recur every turn; make it visible instead of silent routing.
        key = (session_id or "unknown", provider_name)
        now = time.monotonic()
        entry = _local_http_400_streaks.get(key)
        if entry is None or now - float(entry.get("start", 0.0)) > _DETERMINISTIC_LOCAL_400_WINDOW_SECONDS:
            entry = {"count": 0, "start": now}
            _local_http_400_streaks[key] = entry
            if len(_local_http_400_streaks) > _MAX_LOCAL_HTTP_400_STREAK_ENTRIES:
                _prune_local_http_400_streaks(now)
        entry["count"] = int(entry.get("count", 0) or 0) + 1

        # Per-prompt-fingerprint backoff (LP-0MW95BCVV004LO0K, parent AC2).
        # The streak above is per (session, provider) and only makes the loop
        # *visible*; the verdict that must actually throttle the request is
        # keyed by the history itself, so two sessions resending the same bad
        # conversation share one ladder (1 min -> 5 min -> 15 min cap). The
        # entry is recorded on the first rejection — the typed-error layer
        # (LP-0MW95BDJQ002DSVI) decides which resend it answers, and the
        # terminal breaker (LP-0MW95BE7X00574OL) counts these resends.
        messages = _request_messages(body_json)
        if messages is not None:
            fingerprint = fingerprint_backoff.fingerprint_for_session(session_id, messages)
            backoff = fingerprint_backoff.record_backoff(fingerprint, session_id)
            entry["fingerprint"] = fingerprint
            entry["backoff_resend_count"] = int(backoff["resend_count"])
            entry["backoff_retry_after"] = float(backoff["retry_after"])
            entry["backoff_until"] = float(backoff["until"])

        if int(entry["count"]) >= _DETERMINISTIC_LOCAL_400_THRESHOLD:
            logger.warning(
                "Deterministic local HTTP 400: provider=%s model=%s session=%s "
                "consecutive=%d threshold=%d fingerprint=%s resend_count=%s "
                "retry_after=%s body_snippet=%s — local rejects this "
                "history every turn; inspect llama-server for the request-shape cause",
                provider_name,
                path,
                session_id or "unknown",
                int(entry["count"]),
                _DETERMINISTIC_LOCAL_400_THRESHOLD,
                (entry.get("fingerprint") or "unknown")[:12],
                entry.get("backoff_resend_count"),
                entry.get("backoff_retry_after"),
                snippet,
            )
            try:
                from proxy.metrics import record_http_error

                record_http_error(path, "400", "local_http_400_deterministic")
            except Exception:
                pass
    except Exception:
        pass


#: Typed deterministic-client-error contract (LP-0MW95BDJQ002DSVI, parent AC1).
#:
#: A history llama-server rejects byte-identically is not a provider-health
#: failure: retrying it — locally or on a remote — cannot succeed, so the
#: CLIENT has to act (compact, then resend a *changed* history). The proxy
#: therefore stops routing and says exactly that, in machine-readable form.
DETERMINISTIC_CLIENT_ERROR = "deterministic_client_error"
DETERMINISTIC_CLIENT_ERROR_REASON_IDENTICAL_HISTORY = "identical_history"
#: Response header that lets a client detect the typed error without parsing
#: the body (parent AC1's machine-readable contract).
DETERMINISTIC_CLIENT_ERROR_HEADER = "X-Deterministic-Client-Error"

#: Terminal breaker vocabulary (LP-0MW95BE7X00574OL, parent AC3/AC5). The
#: values live beside the mechanism in ``fingerprint_backoff`` so the payload
#: contract is stated once.
SESSION_WEDGED = fingerprint_backoff.SESSION_WEDGED
SESSION_WEDGED_CAUSE = fingerprint_backoff.SESSION_WEDGED_CAUSE
#: Response header that distinguishes the terminal error from the typed one
#: (parent AC5) for clients that branch on headers instead of parsing JSON.
SESSION_WEDGED_HEADER = "X-Session-Wedged"


def _deterministic_client_error_verdict(
    session_id: str | None,
    provider_name: str,
    body_json: Any,
    *,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Return the fingerprint verdict when this resend is provably identical.

    The typed error may only be returned when *this exact history* is known to
    be rejected, which needs both halves of the evidence:

    1. the per-(session, provider) streak has reached
       ``_DETERMINISTIC_LOCAL_400_THRESHOLD`` — this session's local 400s are
       not a one-off (LP-0MTXEBQ4E001BMI2), and
    2. the per-prompt-fingerprint entry's ``resend_count`` has reached the
       same threshold — the *history* itself was rejected before. A session
       can repeat 400s with a *changed* history (the streak is per session,
       not per history); claiming ``identical_history`` for that would be
       wrong, and the fresh fingerprint's count of 1 filters it out.

    Returns ``None`` when either half is missing (no conversation history, no
    streak, or a history seen only once) — i.e. when normal fallback must still
    run. Read-only: the write side is
    :func:`_observe_local_http_error_400`, which has already recorded this
    occurrence before the caller asks.
    """
    streak = _local_http_400_streaks.get((session_id or "unknown", provider_name))
    if streak is None or int(streak.get("count", 0) or 0) < _DETERMINISTIC_LOCAL_400_THRESHOLD:
        return None
    state = fingerprint_backoff_state(session_id, body_json, now=now)
    if state is None:
        return None
    if int(state["entry"].get("resend_count", 0) or 0) < _DETERMINISTIC_LOCAL_400_THRESHOLD:
        return None
    return state


def _deterministic_client_error_retry_after_seconds(state: dict[str, Any]) -> int:
    """Return the ``Retry-After`` seconds advertised on the typed 400.

    The value is the fingerprint ladder's remaining window, so the header and
    the body always agree with the backoff the proxy actually enforces. When
    the window has already expired the resend continues the ladder, so the
    entry's *next* rung is advertised instead of a meaningless ``0``.
    """
    remaining = float(state.get("remaining_seconds") or 0.0)
    if remaining <= 0.0:
        remaining = float(
            state["entry"].get("retry_after")
            or fingerprint_backoff.BACKOFF_INITIAL_SECONDS
        )
    return max(1, int(math.ceil(remaining)))


def _build_session_wedged_response(
    path: str,
    provider_name: str,
    session_id: str | None,
    state: dict[str, Any],
    config: dict | None = None,
    *,
    now: float | None = None,
) -> Response | None:
    """Build the terminal ``session_wedged`` 400 once the breaker trips.

    The typed ``deterministic_client_error`` (parent AC1) tells the client to
    compact; this terminal error (parent AC3) is the answer when the client
    ignored that and kept resending the *same* history after every backoff
    window — ``deterministic_client_error_escalation_threshold`` resends
    (default 5, read top-level or inside the ``server`` section).

    Both are HTTP 400, so they are made distinguishable without parsing the
    body (parent AC5): the terminal response carries
    ``X-Session-Wedged: repeated_deterministic_400`` and
    ``X-Deterministic-Client-Error: session_wedged`` rather than
    ``identical_history``.

    Returns ``None`` below the threshold, so the caller answers with the typed
    error instead. The caller only reaches here with the typed error's
    evidence in hand (this history was already rejected), so even a degenerate
    threshold of 1 can never convict a lone 400 as wedged.

    ``Retry-After`` is the ladder's remaining window floored at
    :data:`proxy.fingerprint_backoff.SESSION_WEDGED_MIN_RETRY_AFTER_SECONDS`
    (60 s): a wedged session must not be retried immediately. Best-effort like
    its typed sibling: any failure returns ``None``.
    """
    try:
        wedged = fingerprint_backoff.session_wedged_error(
            state["fingerprint"], config=config, now=now
        )
        if wedged is None:
            return None
        retry_after = max(1, int(wedged.get("retry_after") or 0))
        resend_count = int(wedged.get("resend_count") or 0)
        logger.warning(
            "Session wedged: provider=%s model=%s session=%s fingerprint=%s "
            "resend_count=%s retry_after=%ss — this history has been resent "
            "after every backoff window; returning the terminal "
            "session_wedged error (compaction is the only way forward)",
            provider_name,
            path,
            session_id or "unknown",
            (state.get("fingerprint") or "unknown")[:12],
            resend_count,
            retry_after,
        )
        try:
            from proxy.metrics import record_http_error

            record_http_error(path, "400", SESSION_WEDGED)
        except Exception:
            pass
        payload = {
            "error": SESSION_WEDGED,
            "cause": SESSION_WEDGED_CAUSE,
            "hint": fingerprint_backoff.SESSION_WEDGED_HINT,
            "retry_after": retry_after,
            "resend_count": resend_count,
        }
        return Response(
            content=json.dumps(payload),
            status_code=400,
            media_type="application/json",
            headers={
                "Retry-After": str(retry_after),
                "X-Provider": provider_name,
                SESSION_WEDGED_HEADER: SESSION_WEDGED_CAUSE,
                DETERMINISTIC_CLIENT_ERROR_HEADER: SESSION_WEDGED,
            },
        )
    except Exception:
        return None


def _build_typed_400_response(
    path: str,
    provider_name: str,
    body_text: str,
    session_id: str | None,
    body_json: Any,
    config: dict | None = None,
    *,
    now: float | None = None,
) -> Response | None:
    """Build the typed ``deterministic_client_error`` 400 for an identical resend.

    Returns ``None`` when this local 400 is not a byte-identical resend of a
    history already known to be rejected, so the caller keeps its unchanged
    fallback behaviour (parent AC1's "single 400 falls back normally").

    This is also the terminal breaker's entry point
    (LP-0MW95BE7X00574OL): once this identical resend reaches
    ``deterministic_client_error_escalation_threshold`` resends the client
    gets the terminal ``session_wedged`` payload instead of another typed 400
    it has already ignored.

    The response is a plain ``Response`` (not a raise): the caller returns it
    directly from the local-4xx branch, i.e. **before** any remote dispatch or
    chain-hold cycle can run, so a wedged session can never starve the rest of
    the proxy. Best-effort: any failure returns ``None`` rather than turning a
    routing edge case into an error.
    """
    try:
        state = _deterministic_client_error_verdict(
            session_id, provider_name, body_json, now=now
        )
        if state is None:
            return None
        # Parent AC3: a client that ignored the typed error and resent the same
        # history this many times gets the terminal verdict instead.
        wedged = _build_session_wedged_response(
            path, provider_name, session_id, state, config, now=now
        )
        if wedged is not None:
            return wedged
        retry_after = _deterministic_client_error_retry_after_seconds(state)
        entry = state["entry"]
        snippet = (body_text or "")[:512]
        logger.warning(
            "Deterministic client error: provider=%s model=%s session=%s "
            "fingerprint=%s resend_count=%s retry_after=%ss — returning typed "
            "HTTP 400 without remote fallback or chain hold (this exact "
            "history is rejected every time; compaction may help)",
            provider_name,
            path,
            session_id or "unknown",
            (state.get("fingerprint") or "unknown")[:12],
            entry.get("resend_count"),
            retry_after,
        )
        try:
            from proxy.metrics import record_http_error

            record_http_error(path, "400", DETERMINISTIC_CLIENT_ERROR)
        except Exception:
            pass
        payload = {
            "error": DETERMINISTIC_CLIENT_ERROR,
            "reason": DETERMINISTIC_CLIENT_ERROR_REASON_IDENTICAL_HISTORY,
            "retry_after": retry_after,
            "body_snippet": snippet,
        }
        return Response(
            content=json.dumps(payload),
            status_code=400,
            media_type="application/json",
            headers={
                "Retry-After": str(retry_after),
                "X-Provider": provider_name,
                DETERMINISTIC_CLIENT_ERROR_HEADER: (
                    DETERMINISTIC_CLIENT_ERROR_REASON_IDENTICAL_HISTORY
                ),
            },
        )
    except Exception:
        return None


def _handle_empty_response_with_cooldown(
    response: Response,
    provider_name: str,
    provider_type: str,
    cooldown_seconds: float,
    attempts: list[dict[str, Any]],
    body_text: str,
    config: dict | None = None,
) -> float:
    """Handle an empty (non-reasoning) successful response: compute effective
    cooldown, mark the provider unavailable, record a diagnostic attempt entry,
    and return the effective cooldown duration.

    Applies exponential backoff for remote providers, capped at
    ``empty_response_max_cooldown_seconds`` (default 10s).  Retry-After
    headers still override upward.

    The caller is responsible for setting ``fallback_reason``, ``prev_provider``,
    and ``all_slot_exhaustion`` after calling this function, and for issuing
    ``continue``.
    """
    # Parse Retry-After separately so we can respect it alongside backoff
    retry_after = _parse_retry_after(response)

    cooldown = cooldown_seconds
    if provider_type == "remote" and cooldown_seconds > 0:
        count = _provider_failure_count.get(provider_name, 0)
        backoff = min(
            _BACKOFF_BASE_SECONDS * (2 ** count),
            _BACKOFF_MAX_SECONDS,
        )
        cooldown = min(backoff, cooldown_seconds)
        _provider_failure_count[provider_name] = count + 1

    # Cap for empty responses (LP-0MTVPJBF0001SQF4): transient quirks deserve
    # a lighter penalty than hard failures.  Retry-After still overrides
    # upward (checked below).
    if config is not None:
        max_cd = _get_empty_response_max_cooldown_seconds(config)
        cooldown = min(cooldown, max_cd)

    # Respect Retry-After header regardless of backoff
    if retry_after is not None:
        cooldown = max(cooldown, retry_after)

    mark_provider_unavailable(provider_name, cooldown)
    _record_attempt(
        attempts,
        provider=provider_name,
        type=provider_type,
        status="empty_response",
        status_code=int(getattr(response, "status_code", 0) or 0),
        body_snippet=(body_text[:512] if body_text else None),
        cooldown_seconds=cooldown,
    )
    return cooldown


def _resolve_reasoning_content_promotion(
    response: Response,
    provider_name: str,
    provider_type: str,
    attempts: list[dict[str, Any]],
    prev_provider: str | None,
    fallback_reason: str | None,
    path: str,
    body_text: str,
    session_id: str | None = None,
    budget_evidence: dict[str, Any] | None = None,
    request=None,
) -> Response | None:
    """If the response body contains ``reasoning_content``, treat this
    empty-but-meaningful response as a success (promote it).  Records the
    attempt, adds the provider header, logs the fallback, and returns the
    augmented response.

    The ``Fallback triggered`` line carries ``session=``/``attempt=`` plus the
    budget evidence for ``provider_budget_exhausted*`` reasons (LP-0MVMBMSWR0036RES).

    Returns ``None`` if the body does **not** contain ``reasoning_content``
    (caller should continue with empty-response cooldown logic).

    Consistency note (LP-0MTTSBT0R004HC6B): thinking-only responses
    (``reasoning_content`` present, no tool call) are now treated as
    non-empty directly by ``_is_empty_response`` (which checks
    ``reasoning_content`` independently), so the fallback chain treats
    them as plain successes without reaching this function. This function
    remains the safety net for bodies whose raw text contains the
    ``reasoning_content`` key but where extraction found nothing usable
    (e.g. an empty ``reasoning_content`` value) - those still count as
    promoted successes rather than triggering cooldown/fallback.
    """
    body_l = (body_text or "").lower()
    if "reasoning_content" in body_l:
        _record_attempt(
            attempts,
            provider=provider_name,
            type=provider_type,
            status="promoted_reasoning",
            status_code=int(getattr(response, "status_code", 0) or 0),
            body_snippet=(body_text[:512] if body_text else None),
        )
        # Reset exponential-backoff failure count on success
        _reset_provider_failure_count(provider_name)
        result = _add_provider_header(response, provider_name)
        if prev_provider:
            logger.info(
                "Fallback triggered for model=%s, from=%s, to=%s, reason=%s%s",
                path,
                prev_provider,
                provider_name,
                fallback_reason or "promoted_reasoning",
                _fallback_evidence(
                    session_id,
                    fallback_reason or "promoted_reasoning",
                    budget_evidence,
                    request=request,
                ),
            )
        return result
    return None


def _log_exhausted_providers(model_config: dict, path: str) -> dict[str, int]:
    """Log diagnostic details about which providers are in cooldown and return
    the mapping of provider key to remaining cooldown seconds.

    Includes BOTH entry-name and provider-brand cooldown keys so a Tier-3
    stall circuit breaker trip (which marks the brand unavailable) is visible
    when all providers are exhausted (LP-0MSG45LOO007K236).
    """
    unavailable: dict[str, int] = {}
    quarantined: list[dict[str, Any]] = []
    try:
        providers = model_config.get("providers", []) or []
        for p in providers:
            if not isinstance(p, dict):
                continue
            for key in (p.get("name"), p.get("provider")):
                if not key:
                    continue
                remaining = _provider_cooldown_remaining(key)
                if remaining > 0:
                    unavailable[key] = remaining
        # Usage-limit quarantine does not populate the cooldown map; surface
        # it explicitly so operators can distinguish a quota block from a
        # transient cooldown. Quarantine overrides a cooldown on the same
        # provider because the resolver checks it first
        # (LP-0MU56ZFVD001LP0H).
        quarantined = _quarantined_providers(model_config)
        for q in quarantined:
            unavailable[q["name"]] = q["reset_in"]
        logger.warning(
            "All providers exhausted for model=%s; unavailable=%s; "
            "usage_limit_reset=%s",
            path,
            unavailable,
            {q["name"]: q["reset_in"] for q in quarantined} or None,
        )
    except Exception:
        pass
    return unavailable


# ---------------------------------------------------------------------------
# Chain-hold retry (LP-0MSH94Z7K007VKC9)
#
# When a fallback chain CYCLE exhausts every provider, the request is held for
# ``server.chain_hold_seconds`` (default 300) — giving short cooldowns
# (provider cooldown, stall circuit breaker, time-window edges) time to
# expire — then a NEW cycle starts from the FIRST provider with fresh
# per-request state. The number of hold-retry cycles is bounded by
# ``server.chain_hold_max_cycles`` (default 3; 0 = infinite).
#
# The hold only defers the exhaustion verdict: successful responses, provider
# ordering, and existing cooldown/circuit-breaker behavior are unchanged.
# Streaming requests receive periodic SSE comment lines
# (``: chain exhausted (...); retrying from <first> in <Ns>``) so the client
# can surface live progress; non-streaming requests are held silently
# (deferred). A client disconnect aborts the hold promptly.
#
# The feature is enabled when either config key is present (flat or
# ``server.*``); production config.yaml ships both (300s / 3 cycles).
# ---------------------------------------------------------------------------


def _first_provider_name(model_config: dict) -> str:
    """Return the name of the first provider in the chain.

    Used for the ``retrying from <first-model>`` hold-feedback comment: a new
    cycle always restarts from the first provider.
    """
    providers = model_config.get("providers") or []
    for p in providers:
        if isinstance(p, dict):
            return str(p.get("name") or p.get("provider") or "unknown")
    return "unknown"


def _exhaustion_diagnostics(response: Response) -> str:
    """Extract a compact provider-diagnostics string from an exhaustion response.

    Reads the ``error``, ``unavailable_providers`` and ``diagnostics`` fields
    of the exhausted 503 payload (built by ``_build_exhausted_response``) so
    the hold-feedback comment can tell the client which providers were
    unavailable and why. Returns "" when the body is not a JSON payload.

    A planned-unavailable payload (LP-0MVWC9CZH004OZYN) additionally carries
    the stable ``code``, the honest ``retry_at`` and the ``detail`` naming the
    earliest reopening provider; those are surfaced on the streaming hold
    comment too, so a held client sees the same story as the terminal body.
    Other payloads keep the historical string exactly (AC9c).
    """
    try:
        body_text = _response_body_text(response)
        payload = json.loads(body_text) if body_text else None
        if isinstance(payload, dict):
            bits: list[str] = []
            err = payload.get("error")
            if isinstance(err, str) and err:
                bits.append(f"error={err}")
            unavail = payload.get("unavailable_providers")
            if isinstance(unavail, dict) and unavail:
                bits.append(f"unavailable={unavail}")
            diag = payload.get("diagnostics")
            if isinstance(diag, list) and diag:
                bits.append(f"attempts={len(diag)}")
            if payload.get("code") == EXHAUSTION_CODE_TIME_WINDOW_BLOCKED:
                bits.append(f"code={payload['code']}")
                if payload.get("retry_at"):
                    bits.append(f"retry_at={payload['retry_at']}")
                detail = payload.get("detail")
                if isinstance(detail, str) and detail:
                    bits.append(detail)
            if bits:
                return ", ".join(bits)[:512]
    except Exception:
        pass
    return ""


def _build_chain_hold_comment(first_provider: str, hold_seconds: float, diagnostics: str) -> str:
    """Build the SSE hold-feedback comment line.

    Mirrors the existing ``: re-route provider=a->b reason=...`` comment
    format (LP-0MSF1PUM90099ZSW)::

        : chain exhausted (<provider diagnostics>); retrying from <first> in <Ns>

    Clients may surface these comment lines as live progress while the
    request is held (companion item SA-0MSHAKSEA001LQ6T).
    """
    return (
        f": chain exhausted ({diagnostics}); retrying from {first_provider} "
        f"in {int(hold_seconds)}s"
    )


async def _request_is_streaming(request) -> bool:
    """Return True when the request asks for an SSE stream (``stream: true``).

    Best-effort: reads the (Starlette-cached) request body; defaults to False
    when the body cannot be read or parsed.
    """
    try:
        raw = await request.body()
        payload = json.loads(raw) if raw else {}
        return bool(payload.get("stream", False))
    except Exception:
        return False


async def _hold_sleep(request, seconds: float) -> bool:
    """Silent (non-streaming) hold: sleep *seconds* with periodic disconnect
    checks.

    Returns True when the client disconnected during the hold (caller should
    abort the hold, AC4), False when the full hold elapsed. A zero-length hold
    still checks for a disconnect so an instant-retry (``retry_after == 0``)
    loop with ``chain_hold_max_cycles == 0`` cannot spin forever on a gone
    client (LP-0MU56ZKQD005SX08).
    """
    try:
        if await request.is_disconnected():
            return True
    except Exception:
        pass
    if seconds <= 0:
        return False
    interval = min(1.0, max(0.05, seconds / 20))
    remaining = seconds
    while remaining > 0:
        try:
            if await request.is_disconnected():
                return True
        except Exception:
            pass
        slice_ = min(interval, remaining)
        await asyncio.sleep(slice_)
        remaining -= slice_
    return False


async def _hold_feedback(request, hold_seconds: float, comment: str):
    """Async generator: emit *comment* as an SSE line, periodically, while
    sleeping *hold_seconds*.

    Aborts (stops yielding) as soon as the client disconnects (AC4). A
    zero-length hold still emits one comment so the client sees the hold
    start.
    """
    comment_bytes = (comment + "\n\n").encode("utf-8")
    try:
        if await request.is_disconnected():
            return
    except Exception:
        pass
    if hold_seconds <= 0:
        yield comment_bytes
        return
    interval = min(30.0, max(0.1, hold_seconds / 10))
    remaining = hold_seconds
    while remaining > 0:
        try:
            if await request.is_disconnected():
                return
        except Exception:
            pass
        yield comment_bytes
        slice_ = min(interval, remaining)
        await asyncio.sleep(slice_)
        remaining -= slice_


def _response_body_bytes(response: Response) -> bytes:
    """Best-effort extraction of the raw body bytes of a plain Response."""
    try:
        if hasattr(response, "body"):
            b = response.body
            return b if isinstance(b, bytes) else str(b).encode("utf-8")
        if hasattr(response, "content"):
            b = response.content
            return b if isinstance(b, bytes) else str(b).encode("utf-8")
    except Exception:
        pass
    return b""


def _response_to_sse_bytes(response: Response) -> bytes:
    """Serialize a plain Response body as one SSE ``data:`` chunk.

    Used to deliver the terminal exhaustion/error response inside a streaming
    hold, where the stream already started with 200 + hold comments.
    """
    body = _response_body_bytes(response)
    if not body:
        return b"data: {}\n\n"
    if body.lstrip().startswith(b"data:"):
        return body
    return b"data: " + body + b"\n\n"


def _log_chain_hold_start(path: str, hold_seconds: float, cycle: int, max_cycles: int) -> None:
    """Log the start of a chain hold (operator-visible, mirrors the existing
    re-route / exhausted log lines)."""
    logger.warning(
        "Chain exhausted for model=%s; holding %.0fs before restarting cycle "
        "from the first provider (chain_hold_cycle=%d, cycle=%d, max_cycles=%s)",
        path,
        hold_seconds,
        cycle,
        cycle,
        max_cycles if max_cycles else "infinite",
    )


def _set_chain_hold_cycle(request, cycle: int) -> None:
    """Record the current chain-hold cycle index on the request.

    Cycle 0 is the first (pre-hold) cycle; every hold-restart increments it.
    The value is surfaced on routing / skip / compaction / hold log lines so a
    single held request re-emitted across cycles is distinguishable from
    genuine new client demand (LP-0MU5AIAAY003KVM0 AC4). Fail-open: requests
    without a ``state`` (test stubs) simply do not carry the field.
    """
    try:
        request.state.chain_hold_cycle = int(cycle)
    except Exception:
        pass


def _get_chain_hold_cycle(request) -> int:
    """Return the current chain-hold cycle index (0 when unset)."""
    try:
        return int(getattr(request.state, "chain_hold_cycle", 0))
    except Exception:
        return 0


def _set_chain_hold_consumed(request, consumed: float) -> None:
    """Record the cumulative chain-hold budget consumed on the request.

    Mirrors ``_set_chain_hold_cycle``: the streaming hold generator and the
    non-streaming hold loop share the running total via ``request.state`` so
    the cumulative budget (``chain_hold_total_seconds``) is never exceeded
    across the two code paths (LP-0MV6BR3HI00957PF). Fail-open: test stubs
    without a ``state`` do not carry the field.
    """
    try:
        request.state.chain_hold_consumed = float(consumed)
    except Exception:
        pass


def _get_chain_hold_consumed(request, default: float = 0.0) -> float:
    """Return the cumulative chain-hold budget consumed (0.0 when unset)."""
    try:
        return float(getattr(request.state, "chain_hold_consumed", default))
    except Exception:
        return default


# ===================================================================
# Provably dead residual chain: fail fast instead of holding
# (LP-0MW0KZR7A003UFQK)
#
# 2026-11-03 08:41:42: every remote provider was skipped for a deterministic,
# long-horizon reason (``usage_limit_reset_pending`` ~15.4 h away,
# ``quota_exhausted`` ~14 days, four entries ``outside_available_window``). The
# proxy nonetheless logged ``Chain exhausted ... holding 300s before restarting
# cycle`` three times, because the exhaustion tail returned the first
# provider's raw 400 — a body with no ``Retry-After`` — and
# ``_bounded_hold_seconds`` reads an absent ``retry_after`` as "legacy full
# hold".
#
# The verdict below answers the only question the hold needs to ask: can ANY
# wait inside the hold budget change the outcome? That can only be answered
# from the per-provider chain-resolution skips, which were *logged* but never
# *recorded* per request (the vocabulary gap this module now closes).
# ===================================================================

#: Chain-resolution skip reasons that no wait inside a chain hold can change.
#: A closed set named by the *operator-facing* reason string the resolution
#: branches emit — deliberately NOT the attempt ``status`` vocabulary, which
#: differs (``quota_hard_stop`` vs ``quota_exhausted``,
#: ``usage_limit_reset_pending`` vs ``usage_limit_reset``). A reason outside
#: this set is **transient** by contract: a new reason keeps today's bounded
#: hold, which is the safe direction (LP-0MW0KZR7A003UFQK AC1).
DETERMINISTIC_CHAIN_SKIP_REASONS: frozenset[str] = frozenset(
    {
        # A recorded usage-limit reset, hours or days away.
        "usage_limit_reset_pending",
        # The proactive quota gate's class (``quota_exhausted (...)``): the
        # account has nothing left to spend.
        "quota_exhausted",
        # The monthly/rolling hard stop — the same state, caught before any
        # upstream request.
        "quota_hard_stop",
        # A scheduled ``available_times`` window that is closed now.
        "outside_available_window",
    }
)

#: Skip reasons *derived* from another provider's outcome rather than from a
#: provider's own state: a sibling sharing a failed failure domain, or an
#: account already exhausted by a sibling entry. They neither prove nor defeat
#: the verdict — the root provider's own attempt decides it — so a
#: deterministically skipped chain is not disqualified by one of its members
#: being skipped twice for two reasons (LP-0MW0KZR7A003UFQK AC1).
DERIVED_CHAIN_SKIP_REASONS: frozenset[str] = frozenset(
    {"failure_domain", "usage_limit_account"}
)

#: ``request.state`` attribute carrying ``{provider: skip_reason}`` for the
#: request's chain-resolution skips (LP-0MW0KZR7A003UFQK AC1). Request-scoped
#: by construction: it dies with the request, so it can never leak across
#: turns, sessions or cycles.
_CHAIN_SKIP_STATE_ATTR = "chain_resolution_skips"

#: ``request.state`` attribute carrying the fail-fast verdict once reached.
#: ``_bounded_hold_seconds`` reads its presence to refuse the hold.
_CHAIN_FAIL_FAST_STATE_ATTR = "chain_planned_unavailable"

#: HTTP 4xx codes that are *not* terminal request-scoped refusals: the request
#: can succeed on a retry of the same prompt, so a hold (or a later cycle) may
#: legitimately help. Everything else in 400-499 is a refusal the prompt will
#: always reproduce (AC1's "terminal request-scoped error").
_RETRYABLE_4XX_STATUSES = frozenset({408, 425, 429})


def _note_chain_resolution_skip(request, provider_name: str, reason: str) -> None:
    """Record that chain resolution skipped *provider_name* for *reason*.

    The single request-scoped record the fail-fast verdict reads
    (LP-0MW0KZR7A003UFQK AC1). Chain resolution already *logs* every skip with
    its operator-facing reason; before this record existed the reason was
    unavailable after the cycle, so the exhaustion tail could only re-derive
    an approximation from attempt statuses (which use a different vocabulary
    and do not represent a quota hard stop at all).

    Fail-open like the other ``request.state`` stamps: a stub request without
    ``state`` simply carries no record, and the verdict then declines
    (transient) — a hold is taken, exactly as before.
    """
    try:
        state = request.state
        current = dict(getattr(state, _CHAIN_SKIP_STATE_ATTR, None) or {})
        current[str(provider_name)] = str(reason)
        setattr(state, _CHAIN_SKIP_STATE_ATTR, current)
    except Exception:
        pass


def _chain_resolution_skips(request) -> dict[str, str]:
    """Return ``{provider: skip_reason}`` recorded on *request* (never raises)."""
    try:
        recorded = getattr(request.state, _CHAIN_SKIP_STATE_ATTR, None)
    except Exception:
        return {}
    if not isinstance(recorded, dict):
        return {}
    return {str(k): str(v) for k, v in recorded.items()}


def _set_chain_fail_fast_verdict(request, verdict: dict | None) -> None:
    """Stamp (or clear) the fail-fast verdict on the request (fail-open)."""
    try:
        setattr(request.state, _CHAIN_FAIL_FAST_STATE_ATTR, verdict)
    except Exception:
        pass


def _get_chain_fail_fast_verdict(request) -> dict | None:
    """Return the fail-fast verdict stamped on *request*, or ``None``."""
    if request is None:
        return None
    try:
        verdict = getattr(request.state, _CHAIN_FAIL_FAST_STATE_ATTR, None)
    except Exception:
        return None
    return verdict if isinstance(verdict, dict) else None


def _attempt_is_terminal_request_scoped(attempt: Any) -> bool:
    """True when an attempt is a refusal this prompt will always reproduce.

    A non-retryable 4xx (the 08:40 shape: a bare 400 from the first provider)
    is terminal for the request; a connection error, a timeout, a 5xx, a 429
    or a budget skip is not, and keeps the hold (LP-0MW0KZR7A003UFQK AC1).
    """
    if not isinstance(attempt, dict):
        return False
    try:
        status_code = int(attempt.get("status_code") or 0)
    except (TypeError, ValueError):
        return False
    if not 400 <= status_code < 500:
        return False
    return status_code not in _RETRYABLE_4XX_STATUSES


@dataclass(frozen=True)
class _ReopeningCandidate:
    """One deterministically skipped entry's honest reopening instant.

    *seconds* is the wait from now until the gate reopens; *provider* and
    *reason* let the response ``detail`` and the chain-end ``blocked=[...]``
    evidence name *which* entry reopens first and *why* it was closed
    (LP-0MVWC9CZH004OZYN AC2/AC4/AC-O6).
    """

    provider: str
    reason: str
    seconds: float


def _deterministic_reopening_candidates(
    skips: dict[str, str],
    model_config: dict | None,
    config: dict | None = None,
) -> list[_ReopeningCandidate]:
    """Per-skip reopening instants for a deterministically skipped chain.

    The single computation of "when does each blocked entry come back" — the
    earliest-instant rule (AC2), the ``detail`` provider/gate naming (AC4) and
    the ``blocked=[...]`` chain-end evidence (AC-O6) all read it, so there is
    no second earliest-instant computation (LP-0MW0KZR7A003UFQK AC11).

    Only honestly-derivable instants are emitted — a usage-limit reset
    countdown, the next ``available_times`` window start, the soonest quota
    window reset. A skip whose instant cannot be computed is omitted (the
    caller fails open rather than guessing, AC8).
    """
    candidates: list[_ReopeningCandidate] = []
    providers = [
        p for p in ((model_config or {}).get("providers") or []) if isinstance(p, dict)
    ]
    by_name = {str(p.get("name", "")): p for p in providers}
    for name, reason in skips.items():
        provider_cfg = by_name.get(name)
        if provider_cfg is None:
            continue
        waiters = {
            "usage_limit_reset_pending": lambda: float(
                _usage_reset_remaining(_usage_limit_account_key(provider_cfg))
            ),
            "outside_available_window": lambda: (
                _seconds_until_next_window(provider_cfg, config=config) or 0.0
            ),
            "quota_hard_stop": lambda: _quota_hard_stop_wait_seconds(
                provider_cfg, config
            ),
            # AC1 lists ``quota_exhausted`` as a known-until gate whose reset
            # interval is known; it shares the quota-window rollover
            # computation with the hard stop rather than adding a second one.
            "quota_exhausted": lambda: _quota_hard_stop_wait_seconds(
                provider_cfg, config
            ),
        }
        compute = waiters.get(reason)
        if compute is None:
            continue
        try:
            seconds = float(compute())
        except Exception:
            continue
        if seconds > 0:
            candidates.append(
                _ReopeningCandidate(provider=name, reason=reason, seconds=seconds)
            )
    return candidates


def _earliest_deterministic_reset_seconds(
    skips: dict[str, str],
    model_config: dict | None,
    config: dict | None = None,
) -> int | None:
    """Earliest known instant at which a deterministically skipped entry can serve.

    AC1 (LP-0MW0KZR7A003UFQK) requires the fail-fast ``Retry-After`` to be the
    **earliest** known reset, not the maximum: the max is dominated by the
    slowest skip (measured 2026-11-03: one entry ~15 h out, another ~14 days),
    so advertising it would park the client far longer than capacity needs.

    Only honestly-derivable instants are considered — a usage-limit reset
    countdown, the next ``available_times`` window start, the soonest quota
    window reset for a hard-stopped or quota-exhausted account. ``None`` when
    none is derivable (the verdict still fails fast; the caller then keeps the
    exhaustion payload's own timing).
    """
    candidates = _deterministic_reopening_candidates(skips, model_config, config)
    if not candidates:
        return None
    return int(min(candidate.seconds for candidate in candidates))


def _quota_hard_stop_wait_seconds(
    provider_cfg: dict, config: dict | None
) -> float:
    """Soonest reset of any quota window on a hard-stopped *provider_cfg*.

    A hard stop blocks the entry until a window frees capacity, so the
    earliest window reset is the honest "known until". Returns ``0.0`` when no
    snapshot is available (the skip stays deterministic; only its timing is
    unknown).
    """
    snapshot = quota_state.get_quota_snapshot(provider_cfg, config)
    if snapshot is None:
        return 0.0
    waits = [
        _window_reset_seconds(snapshot, name) for name in quota_state.WINDOW_NAMES
    ]
    waits = [w for w in waits if w > 0]
    return min(waits) if waits else 0.0


def _residual_chain_verdict(
    request,
    model_config: dict | None,
    attempts: list[dict[str, Any]] | None,
    config: dict | None = None,
) -> dict | None:
    """Return the fail-fast verdict when the residual chain is provably dead.

    *Provably dead* means every provider of the model's chain is either

    - **deterministically skipped** (a reason in
      :data:`DETERMINISTIC_CHAIN_SKIP_REASONS` — a state no wait inside the
      hold budget can change), or
    - **terminally refused** for this request (a non-retryable 4xx attempt);

    and at least one deterministic skip exists. A single provider that was
    merely cooled down, timed out, failed a connection, hit a 5xx/429 or was
    budget-skipped keeps today's behaviour: the verdict is ``None`` and the
    bounded hold is taken (LP-0MW0KZR7A003UFQK AC1, constraint 1).

    The 2026-11-03 08:40 shape is the subtle one: a real first-provider error
    (400) alongside the deterministic skips. A terminal request-scoped refusal
    does not by itself defeat the verdict, because holding cannot change it.

    Returns ``{"skips", "terminal", "providers", "retry_after_seconds"}`` or
    ``None``.
    """
    skips = _chain_resolution_skips(request)
    if not skips:
        return None
    if any(
        reason not in DETERMINISTIC_CHAIN_SKIP_REASONS
        and reason not in DERIVED_CHAIN_SKIP_REASONS
        for reason in skips.values()
    ):
        # At least one provider is skipped for a reason a wait can change
        # (cooldown, stall breaker, and every unknown/future reason).
        return None
    if not any(
        reason in DETERMINISTIC_CHAIN_SKIP_REASONS for reason in skips.values()
    ):
        return None

    providers = [
        p for p in ((model_config or {}).get("providers") or []) if isinstance(p, dict)
    ]
    if not providers:
        return None
    terminal = {
        str(a.get("provider"))
        for a in (attempts or [])
        if _attempt_is_terminal_request_scoped(a)
    }
    for provider_cfg in providers:
        name = str(provider_cfg.get("name", "unknown"))
        if name in skips or name in terminal:
            continue
        # A provider with neither a deterministic skip nor a terminal refusal
        # could be tried again (or become available) inside a hold.
        return None

    return {
        "skips": dict(skips),
        "terminal": sorted(terminal),
        "providers": len(providers),
        "retry_after_seconds": _earliest_deterministic_reset_seconds(
            skips, model_config, config
        ),
    }


def _remote_chain_has_capacity(
    request,
    model_config: dict | None,
    config: dict | None = None,
    exclude_name: str | None = None,
) -> bool:
    """True when at least one remote provider could serve this request now.

    AC2 (LP-0MW0KZR7A003UFQK): the local prefill-ETA guard's refusal is a
    *capacity* judgement about the local engine. Moving the request remote is
    only justified when a remote provider can actually take it — otherwise the
    refusal pushes a ``remote-ok`` request onto a provably dead chain (measured
    2026-11-03 08:49:40: refused locally on an enforced ETA bound, routed to a
    chain where every entry was deterministically skipped, ended ``exhausted``;
    the identical prompt was admitted 61 s later and produced a first byte in
    6 s).

    "Has capacity" is the resolution predicate's own vocabulary, applied
    read-only and in the same order: not deterministically skipped (this
    request's recorded chain-resolution skips), not in cooldown, no pending
    usage-limit reset, not quota-hard-stopped, inside its ``available_times``
    window. Transient states a wait can heal — a cooldown about to expire, a
    window edge about to roll — are *not* capacity: the point of the check is
    whether there is somewhere to go **now**.

    Returns ``False`` for a chain with no remote provider at all, which is
    exactly right: there is no remote chain to bounce to.
    """
    skips = _chain_resolution_skips(request)
    for provider_cfg in (model_config or {}).get("providers") or []:
        if not isinstance(provider_cfg, dict):
            continue
        if provider_cfg.get("type", "remote") != "remote":
            continue
        name = str(provider_cfg.get("name", "unknown"))
        if exclude_name is not None and name == exclude_name:
            continue
        if skips.get(name) in DETERMINISTIC_CHAIN_SKIP_REASONS:
            continue
        try:
            cooldown_key = _entry_cooldown_key(provider_cfg)
            if cooldown_key is not None and _provider_cooldown_remaining(cooldown_key) > 0:
                continue
            if _usage_reset_remaining(_usage_limit_account_key(provider_cfg)) > 0:
                continue
            if _quota_exhausted(provider_cfg, config)[0]:
                continue
            if _quota_unavailable_reason(provider_cfg, config) is not None:
                continue
            if not _provider_in_allowed_window(provider_cfg, config):
                continue
        except Exception:
            # Fail-open: an unreadable provider state is not proof of no
            # capacity, and over-refusing locally is the worse error.
            return True
        return True
    return False


def _with_retry_timing(
    response: Response, retry_after: int | None, config: dict | None = None
) -> Response:
    """Return *response* with honest retry timing attached, body preserved.

    AC1 (LP-0MW0KZR7A003UFQK) keeps the first provider's error body and status
    (the client sees the real ``400``, not a generic ``all_exhausted``) while
    adding the timing the hold needs: a ``Retry-After`` header and the matching
    ``retry_after`` body field, both from the **earliest** known reset and both
    bounded by ``server.max_retry_after_seconds`` (the advertisement cap is
    unchanged, so the true reset stays visible in diagnostics).

    A response with a non-JSON body keeps its bytes untouched and gains only
    the header, so an upstream payload is never mangled for the sake of a
    timer. Returns *response* unchanged when *retry_after* is absent/zero.
    """
    if not retry_after or retry_after <= 0:
        return response
    capped = min(int(retry_after), _max_retry_after_seconds(config))
    # Rebuild the header set case-insensitively: the source headers arrive
    # lower-cased from Starlette, so adding a capitalised ``Retry-After``
    # beside an existing ``retry-after`` would emit the header twice and leave
    # the client reading the stale value. ``content-length`` is dropped because
    # the body is re-serialised below, and ``cache-control`` is set explicitly
    # (the no-store contract every refusal in this module carries).
    headers = {
        k: v
        for k, v in (getattr(response, "headers", {}) or {}).items()
        if k.lower() not in {"retry-after", "content-length", "content-type", "cache-control"}
    }
    headers["Retry-After"] = str(capped)
    headers["Cache-Control"] = "no-store"
    body = _response_body_bytes(response)
    payload = None
    if body:
        try:
            payload = json.loads(body)
        except Exception:
            payload = None
    if isinstance(payload, dict):
        payload = dict(payload)
        # Forced, not defaulted: the client contract is ``Retry-After`` ==
        # ``retry_after``, so a payload that carried a different value must be
        # brought in line with the header rather than left inconsistent.
        payload["retry_after"] = capped
        return Response(
            content=json.dumps(payload).encode("utf-8"),
            status_code=int(getattr(response, "status_code", 502) or 502),
            media_type=getattr(response, "media_type", None) or "application/json",
            headers=headers,
        )
    return Response(
        content=body,
        status_code=int(getattr(response, "status_code", 502) or 502),
        media_type=getattr(response, "media_type", None),
        headers=headers,
    )


def _planned_unavailable_detail(
    verdict: dict,
    model_config: dict | None = None,
    config: dict | None = None,
) -> str:
    """Name the earliest reopening provider and its gate (AC4).

    The prose ``error`` deliberately stays ``All providers exhausted`` for
    older clients; this ``detail`` is where a newer client learns *which*
    entry reopens first and *what* closed it.
    """
    skips = verdict.get("skips") or {}
    candidates = _deterministic_reopening_candidates(skips, model_config, config)
    if candidates:
        first = min(candidates, key=lambda candidate: candidate.seconds)
        return (
            "no provider is available now: the earliest reopening provider is "
            f"{first.provider} (blocked by {first.reason}) at "
            f"{_retry_at_isoformat(int(first.seconds))}"
        )
    # No computable instant, but the chain is still known-blocked: name a
    # blocked entry without inventing a time (AC8 fail-open).
    if skips:
        name = sorted(skips)[0]
        return (
            "no provider is available now: every provider in the chain is "
            f"blocked by a scheduled or account gate (first blocked: {name}, "
            f"reason {skips[name]})"
        )
    return "no provider is available now: every provider in the chain is blocked"


def _build_planned_unavailable_response(
    verdict: dict | None,
    config: dict | None = None,
    model_config: dict | None = None,
) -> Response | None:
    """Build the planned-unavailable 503 from a residual-chain verdict.

    The whole chain is blocked by *known-until* gates (AC1's classification
    lives in :func:`_residual_chain_verdict`), so instead of the opaque
    ``all_exhausted`` 503 the client gets a stable ``code``, the honest
    **earliest** recovery instant and a truncation flag when the advertised
    delay is capped (LP-0MVWC9CZH004OZYN AC2/AC3/AC4).

    Returns ``None`` when the verdict carries no computable reopening instant
    or that instant is already past — the caller then keeps the generic
    exhausted response, so a stale or fabricated ``retry_at`` is never
    advertised (AC8 fail-open).

    ``retry_at`` is the **untruncated** instant: when the true wait exceeds
    ``server.max_retry_after_seconds`` the advertised ``retry_after`` is capped
    (as every other refusal is) but the body still carries ``retry_at`` and
    ``retry_after_truncated: true`` so a client can sleep through the whole
    window instead of polling every hour (AC3 — no silent cap).
    """
    if not isinstance(verdict, dict):
        return None
    true_wait = verdict.get("retry_after_seconds")
    if true_wait is None:
        return None
    try:
        true_wait = int(true_wait)
    except (TypeError, ValueError):
        return None
    if true_wait <= 0:
        # The earliest recovery is already past: the chain is available now,
        # so no stale timer may be advertised (AC2 row c / AC8).
        return None

    capped = min(true_wait, _max_retry_after_seconds(config))
    truncated = true_wait > capped
    payload: dict[str, Any] = {
        "error": "All providers exhausted",
        "code": EXHAUSTION_CODE_TIME_WINDOW_BLOCKED,
        "retryable": True,
        "retry_after": capped,
        "retry_at": _retry_at_isoformat(true_wait),
        "detail": _planned_unavailable_detail(verdict, model_config, config),
    }
    if truncated:
        payload["retry_after_truncated"] = True
    return Response(
        content=json.dumps(payload).encode("utf-8"),
        status_code=503,
        media_type="application/json",
        headers={"Retry-After": str(capped), "Cache-Control": "no-store"},
    )


def _pinned_remote_planned_unavailable_response(
    request,
    model_config: dict | None,
    attempts: list[dict[str, Any]] | None,
    config: dict | None = None,
) -> Response | None:
    """Planned-unavailable response for a pinned refusal on a blocked chain (AC7).

    A ``local-preferred`` request never consults the remote tiers for a
    *service* decision (the pin is honoured), but its refusal should still be
    honest about *when* the chain can serve: the 2026-10-31 08:16 incident
    answered the pinned client with a bare ``429 Local admission refused`` and
    an unrelated local-capacity timer while every remote entry was scheduled
    off until 10:00 UTC.

    The classification reuses the sanctioned seam rather than a second
    classifier (LP-0MW0KZR7A003UFQK AC11): the request-scoped skip record that
    chain resolution already filled (:func:`_chain_resolution_skips`), the
    remote-only slice of the chain, and :func:`_residual_chain_verdict` — so
    the verdict and its earliest reopening instant are the same computation as
    the non-pinned path. Returns ``None`` when the request is not pinned, the
    local route was not refused, or the remote chain is not deterministically
    blocked (today's refusal then stands, AC-T7b scope).
    """
    if not _local_preference_pins_local(request):
        return None
    if _local_admission_reject_payload(attempts) is None:
        return None
    remotes = [
        entry
        for entry in ((model_config or {}).get("providers") or [])
        if isinstance(entry, dict) and entry.get("type", "remote") != "local"
    ]
    if not remotes:
        return None
    remote_config = {"providers": remotes}
    verdict = _residual_chain_verdict(request, remote_config, [], config)
    if verdict is None:
        return None
    return _build_planned_unavailable_response(
        verdict, config=config, model_config=remote_config
    )


def _log_chain_planned_unavailable(
    path: str,
    verdict: dict,
    effect: str = "hold=skipped",
    model_config: dict | None = None,
    config: dict | None = None,
) -> None:
    """Log the chain-end line that distinguishes fail-fast from a hold (AC3).

    ``chain_planned_unavailable`` is the ONE vocabulary for "this chain cannot
    serve until a known instant" (the sibling epic LP-0MVWC9CZH004OZYN owns
    its extension), so a fail-fast return is distinguished from
    ``Chain exhausted ... holding`` by the explicit ``hold=skipped
    reason=deterministic_residual_chain`` marker on the same line.

    AC-O6 (LP-0MVWC9CZH004OZYN) extends the same line with the aggregate
    ``retry_at`` and a ``blocked=[provider:gate@instant, ...]`` list, so the
    condition is diagnosable without joining per-provider skip lines. One line
    per request, never per entry.
    """
    try:
        retry_after = verdict.get("retry_after_seconds")
        retry_at = "unknown"
        try:
            if retry_after is not None and int(retry_after) > 0:
                retry_at = _retry_at_isoformat(int(retry_after))
        except (TypeError, ValueError):
            retry_at = "unknown"
        blocked = "none"
        try:
            candidates = _deterministic_reopening_candidates(
                verdict.get("skips") or {}, model_config, config
            )
            if candidates:
                blocked = "[" + ", ".join(
                    f"{c.provider}:{c.reason}@{_retry_at_isoformat(int(c.seconds))}"
                    for c in sorted(candidates, key=lambda c: c.seconds)
                ) + "]"
        except Exception:
            blocked = "none"
        logger.info(
            "chain_planned_unavailable model=%s reason=%s %s "
            "retry_at=%s retry_after=%s providers=%d deterministic_skips=%s "
            "blocked=%s terminal=%s",
            path,
            "deterministic_residual_chain",
            effect,
            retry_at,
            retry_after,
            int(verdict.get("providers") or 0),
            ",".join(
                f"{name}:{reason}" for name, reason in (verdict.get("skips") or {}).items()
            )
            or "none",
            blocked,
            ",".join(verdict.get("terminal") or []) or "none",
        )
    except Exception:
        pass


def _exhaustion_retry_after(response: Response) -> int | None:
    """Return an exhaustion response's real wait in seconds (hold-side).

    Prefers the ``Retry-After`` header; falls back to the JSON
    ``retry_after`` field. Returns ``None`` when neither is present/parsable
    (unknown wait — the caller then preserves the legacy full hold).

    When the payload carries ``retry_after_truncated: true`` the header is the
    client-facing *capped* value while ``retry_at`` is the untruncated instant
    (LP-0MVWC9CZH004OZYN AC3). The hold must bound itself by the **real** wait,
    not the cap, or it would replay the chain before the window reopens
    (AC9b); so a truncated payload's ``retry_at`` wins over the header. Every
    other payload keeps the historical header-first behaviour byte-identically
    (AC9c) — none of them set the flag.
    """
    try:
        body = _response_body_text(response)
        payload = json.loads(body) if body else None
    except Exception:
        payload = None
    if isinstance(payload, dict) and payload.get("retry_after_truncated") is True:
        try:
            retry_at = datetime.fromisoformat(str(payload["retry_at"]))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            return max(0, int((retry_at - datetime.now(UTC)).total_seconds()))
        except Exception:
            # Fall through to the header/field value rather than guessing.
            pass
    try:
        header = response.headers.get("Retry-After")
        if header is not None:
            return max(0, int(float(header)))
    except Exception:
        pass
    if isinstance(payload, dict) and "retry_after" in payload:
        try:
            return max(0, int(float(payload["retry_after"])))
        except Exception:
            pass
    return None


def _bounded_hold_seconds(
    hold_seconds: float, response: Response, max_cycles: int, request=None
) -> float | None:
    """Bound a chain hold by the exhaustion response's real ``retry_after``.

    Semantics (LP-0MU56ZKQD005SX08): a hold only helps when a provider can
    become available within the configured hold budget. Returns:

    - ``None`` when the chain must NOT hold — ``retry_after`` exceeds the
      total budget ``hold_seconds * max_cycles`` (a window edge / usage-limit
      reset hours away), so holding would only add latency before an
      inevitable exhaustion. The response is returned immediately with its
      accurate ``Retry-After``.
    - ``min(hold_seconds, retry_after)`` when ``retry_after`` is within the
      budget, so the next cycle runs as soon as a provider can serve. A
      ``retry_after`` of 0 (instant cooldown expiry) returns ``0.0`` — retry
      immediately without latency.
    - ``hold_seconds`` (legacy behaviour) when ``retry_after`` is unknown
      (non-JSON error responses), so existing short-cooldown recovery is
      preserved.
    - ``None`` when the request carries a fail-fast verdict
      (LP-0MW0KZR7A003UFQK AC1): every provider of the residual chain is
      deterministically skipped or terminally refused, so no wait inside the
      budget can change the outcome. ``request`` is optional for callers (and
      tests) that bound a hold without one; an unstamped request keeps every
      behaviour above byte-identically.
    """
    if _get_chain_fail_fast_verdict(request) is not None:
        return None
    retry_after = _exhaustion_retry_after(response)
    if retry_after is None:
        return hold_seconds
    if retry_after <= 0:
        # No known wait (e.g. instant cooldown expiry): retry immediately
        # without adding latency.
        return 0.0
    total_budget = (
        hold_seconds * max_cycles if max_cycles and max_cycles > 0 else hold_seconds
    )
    if retry_after > total_budget:
        return None
    return min(hold_seconds, float(retry_after))


def _build_streaming_hold_response(
    request,
    path: str,
    model_config: dict,
    config: dict,
    cycle_fn,
    next_cycle: int,
    max_cycles: int,
    hold_seconds: float,
    total_budget: float,
    consumed: float,
    exhaustion_response: Response,
) -> StreamingResponse:
    """Build the streaming response that delivers the chain hold (AC3/AC4).

    The generator:
    1. emits ``: chain exhausted (...)`` SSE comment lines periodically while
       sleeping *hold_seconds* (disconnect-aware — AC4);
    2. runs the next chain cycle from the FIRST provider;
    3. on success, replays the cycle's response body after the comments;
    4. on exhaustion, repeats from step 1 until the cycle bound is reached,
       then emits the terminal exhaustion body as an SSE ``data:`` chunk.

    *total_budget* (``chain_hold_total_seconds``) caps the CUMULATIVE hold
    time across all cycles so the request can never be held to (or past) the
    client's 900-second queue-timeout deadline; *consumed* carries the budget
    already spent before this streaming response began (LP-0MV6BR3HI00957PF).
    A zero/disabled budget preserves the legacy cycle-bounded behaviour.
    """
    first_provider = _first_provider_name(model_config)

    async def _gen():
        nonlocal consumed
        cycle = next_cycle
        current_exhaustion = exhaustion_response
        while True:
            if total_budget > 0 and consumed >= total_budget:
                # Cumulative hold budget spent — surface the exhaustion now
                # instead of holding through doomed cycles.
                yield _response_to_sse_bytes(current_exhaustion)
                return
            effective_hold = _bounded_hold_seconds(
                hold_seconds, current_exhaustion, max_cycles, request
            )
            if effective_hold is None:
                # retry_after exceeds the budget — surface the exhaustion
                # immediately instead of holding through doomed cycles.
                yield _response_to_sse_bytes(current_exhaustion)
                return
            if total_budget > 0 and consumed + effective_hold > total_budget:
                effective_hold = max(0.0, total_budget - consumed)
            consumed += effective_hold
            _set_chain_hold_consumed(request, consumed)
            _log_chain_hold_start(path, effective_hold, cycle, max_cycles)
            comment = _build_chain_hold_comment(
                first_provider,
                effective_hold,
                _exhaustion_diagnostics(current_exhaustion),
            )
            async for c in _hold_feedback(request, effective_hold, comment):
                yield c
            try:
                if await request.is_disconnected():
                    return
            except Exception:
                pass
            try:
                _set_chain_hold_cycle(request, cycle)
                result = await cycle_fn(request, path, model_config, config)
            except ChainExhaustedError as exc:
                if max_cycles != 0 and cycle >= max_cycles:
                    yield _response_to_sse_bytes(exc.response)
                    return
                current_exhaustion = exc.response
                cycle += 1
                continue
            # Success — replay the cycle's response body (streaming or plain).
            if _is_streaming_response(result):
                async for chunk in result.body_iterator:
                    yield chunk
            else:
                yield _response_to_sse_bytes(result)
            return

    return StreamingResponse(_gen(), media_type="text/event-stream")


async def _run_chain_cycles(
    request,
    path: str,
    model_config: dict,
    config: dict,
    cycle_fn,
) -> Response:
    """Run the provider chain with cycle-hold semantics.

    Each call to *cycle_fn* runs one full fallback cycle from the FIRST
    provider with fresh per-request state; on exhaustion it raises
    :class:`ChainExhaustedError` carrying the exhaustion response.

    When the chain-hold feature is enabled (``chain_hold_seconds`` and/or
    ``chain_hold_max_cycles`` configured), an exhausted cycle holds the
    request for ``chain_hold_seconds`` (default 300) before starting a NEW
    cycle, so short cooldowns (provider cooldown, stall circuit breaker,
    time-window edges) can expire. The number of hold-retry cycles is bounded
    by ``chain_hold_max_cycles`` (default 3; 0 = infinite). After the bound
    the exhaustion response is returned unchanged.

    Streaming requests receive periodic SSE hold-feedback comments (AC3);
    non-streaming requests are held silently (deferred). A client disconnect
    aborts the hold promptly (AC4).

    When the feature is not configured, *cycle_fn* is run exactly once —
    legacy single-pass behavior with no hold.

    The request's per-turn correlation id is bound here — the earliest point
    every provider-chain request is known — so every hop of the chain
    (local, remote, chain-hold retries) logs the same id
    (LP-0MVMBM467005BT4A AC1/AC2). Binding is idempotent: a nested call from
    ``proxy_to_local``/``proxy_to_remote`` keeps the id instead of
    re-generating it.
    """
    bind_turn_id(request)
    if not _chain_hold_enabled(config):
        try:
            return await cycle_fn(request, path, model_config, config)
        except ChainExhaustedError as exc:
            return exc.response

    hold_seconds = _get_chain_hold_seconds(config)
    max_cycles = _get_chain_hold_max_cycles(config)
    total_budget = _get_chain_hold_total_seconds(config)
    consumed = 0.0
    _set_chain_hold_consumed(request, 0.0)

    # Semantics (LP-0MU5AIAAY003KVM0, option (a) — decided): every hold cycle
    # re-runs the FULL fallback cycle, including local routing and compaction
    # evaluation. Local session handling (``_handle_session``) runs whenever a
    # cycle dispatches local; when local is bypassed, the bypass path still
    # re-evaluates compaction (``_evaluate_compaction_for_bypass``). A
    # summarizer failure in one cycle therefore does NOT pin the request: a
    # later cycle re-evaluates compaction, and a success refreshes the request
    # body before dispatch. ``_set_chain_hold_cycle`` stamps each cycle so the
    # repeated routing_check / compaction log lines are attributable to one
    # held request (AC4/AC5).
    cycle = 0
    while True:
        try:
            _set_chain_hold_cycle(request, cycle)
            return await cycle_fn(request, path, model_config, config)
        except ChainExhaustedError as exc:
            if max_cycles != 0 and cycle >= max_cycles:
                return exc.response
            effective_hold = _bounded_hold_seconds(
                hold_seconds, exc.response, max_cycles, request
            )
            if effective_hold is None:
                # retry_after exceeds the hold budget (or is 0): holding could
                # not make the next cycle succeed, so return the exhaustion
                # response immediately with its accurate Retry-After
                # (LP-0MU56ZKQD005SX08).
                return exc.response
            # Cumulative hold budget (LP-0MV6BR3HI00957PF): ``chain_hold_seconds
            # * chain_hold_max_cycles`` can reach exactly the client's 900 s
            # deadline; the total budget caps ALL holds across cycles so the
            # proxy always responds first. Zero disables the cap.
            if total_budget > 0:
                if consumed >= total_budget:
                    return exc.response
                if consumed + effective_hold > total_budget:
                    effective_hold = max(0.0, total_budget - consumed)
            consumed += effective_hold
            _set_chain_hold_consumed(request, consumed)
            _log_chain_hold_start(path, effective_hold, cycle, max_cycles)
            if await _request_is_streaming(request):
                # Streaming: return a streaming response that emits SSE hold
                # comments, sleeps, then runs the remaining cycles inside the
                # generator (AC3). Cycle 0 already ran; resume at cycle + 1.
                return _build_streaming_hold_response(
                    request,
                    path,
                    model_config,
                    config,
                    cycle_fn,
                    next_cycle=cycle + 1,
                    max_cycles=max_cycles,
                    hold_seconds=hold_seconds,
                    total_budget=total_budget,
                    consumed=consumed,
                    exhaustion_response=exc.response,
                )
            # Non-streaming: silent (deferred) hold, then a new cycle from
            # the first provider.
            if await _hold_sleep(request, effective_hold):
                # Client disconnected during the hold — abort (AC4).
                return exc.response
            cycle += 1


async def _proxy_with_remote_fallback_cycle(
    request,
    path: str,
    model_config: dict,
    config: dict,
) -> Response:
    """Proxy a request to a remote model with provider fallback (one cycle).

    Iterates through the model's configured providers (in order) and
    returns the first successful response.  On failure (connection error
    or HTTP status >= 400), the provider is marked with a cooldown and
    the next provider is tried.

    Runs ONE cycle: when every provider is exhausted, raises
    :class:`ChainExhaustedError` carrying the exhaustion response so the
    cycle-hold wrapper (``proxy_with_remote_fallback``) can hold + restart
    from the first provider (LP-0MSH94Z7K007VKC9).

    Args:
        request: The incoming FastAPI Request.
        path: The API path to proxy (e.g., ``v1/chat/completions``).
        model_config: Model configuration dict with a ``providers`` list.
        config: Server configuration dict (for ``provider_cooldown_seconds``).

    Returns:
        A ``Response`` from a successful provider.

    Raises:
        ChainExhaustedError: when all providers are exhausted (the carried
            response is the 503/429/error response the cycle would return).
    """
    # Self-healing: re-validate guessed (period-name-only) and window-derived
    # usage-limit quarantines so a recovered account is reintroduced within
    # this request cycle (LP-0MUQTCMW2001VXH8, LP-0MVPAE77Z002VGIA).
    await _maybe_probe_quarantined_accounts(model_config, config)
    cooldown_seconds = _get_cooldown_seconds(config)
    all_slot_exhaustion = True
    any_provider_tried = False
    prev_provider: str | None = None
    fallback_reason: str | None = None
    # Budget snapshot behind a ``provider_budget_exhausted`` fallback, re-emitted on the
    # ``Fallback triggered`` line (LP-0MVMBMSWR0036RES AC3).
    _budget_evidence: dict[str, Any] | None = None
    # SSE comment emitted on the next successful streaming response after a
    # mid-stream re-route (LP-0MSF1PUM90099ZSW). ``{to}`` is filled in once
    # the next provider is resolved.
    _pending_reroute: str | None = None
    # AC3 (LP-0MSGU3JNU0092AFQ): remember the first reasoning_content
    # round-trip 400 so the exhausted path returns a synthetic error with
    # remediation guidance instead of the raw upstream body (or a 503 whose
    # diagnostics leak it).
    _reasoning_roundtrip_response: Response | None = None

    ptr = _get_proxy_to_remote()

    # Diagnostics: record attempts (ordered) for inclusion in exhausted responses
    attempts: list[dict[str, Any]] = []
    attempted_provider_names: set[str] = set()
    # Failure-domain keys already failed/stalled THIS request — same-gateway
    # API-key siblings are skipped so re-route hops to a different gateway
    # (LP-0MSG45I8Q0020N1F). Per-request only; cross-request quarantine stays
    # with the Tier-3 stall circuit breaker (LP-0MSG45LOO007K236).
    attempted_domains: set[str] = set()

    # Preserve first model-loading response so single-provider models
    # do not collapse into generic "All providers exhausted".
    first_model_loading_response: Response | None = None

    # Session identity for the free-tier budget gate's in-progress check
    # (LP-0MVDQ1GMO00801PL). Resolved once; per-request affinity never leaks
    # between sessions.
    _budget_session_id: str | None = None
    try:
        from proxy.session import _resolve_session_id_header
        _budget_session_id, _ = _resolve_session_id_header(
            getattr(request, "headers", {}) or {}
        )
    except Exception:
        pass

    # Effective priority (AC1/AC2): cheap-window capped header value, stamped
    # on the request; the remote-only chain is selected by it (per-provider
    # ``priorities`` labels, LP-0MVGPZWY0001JD1D)
    # just like the local+remote cycle, so a ``low`` request on a remote-only
    # model uses its low chain (e.g. free-tier-first).
    server_cfg = config.get("server", config) if isinstance(config, dict) else {}
    _priority = request_priority(request, server_cfg)
    from proxy.priority import set_request_priority

    set_request_priority(request, _priority)
    _preference = _request_local_preference(request)
    _chain = effective_chain_for_request(request, model_config, server_cfg)
    if _chain:
        model_config = {**model_config, "providers": _chain}
    logger.info(
        "priority_routing model=%s priority=%s providers=%d preference=%s "
        "session=%s",
        model_config.get("name") or "unknown",
        _priority,
        len(_chain or model_config.get("providers") or []),
        _preference,
        # Already resolved once above for this cycle's gates — the same
        # ``_resolve_session_id_header`` value names this line's session, so
        # a preference can be tied to a request without correlation
        # heuristics and the header is never parsed twice (parent AC5).
        _budget_session_id or "unknown",
    )

    # Per-entry context ceiling (LP-0MVF9N2QL001CDA7): parse the body once so
    # the authoritative routing estimate can be computed lazily (once per
    # cycle) for entries that declare ``max_context_tokens``. Fail-open on a
    # body read error (e.g. a synthetic request without a ``body()`` method):
    # routing must never break because the estimate cannot be produced, so the
    # estimate degrades to whatever the session history yields (usually 0).
    _raw_body = None
    try:
        _raw_body = await request.body()
    except Exception:
        logger.debug("max_context_tokens body read failed; gate disabled for this request")
    try:
        body_json = json.loads(_raw_body) if _raw_body else {}
    except Exception:
        body_json = {}
    _routing_estimate = _RoutingEstimateCache(
        request, body_json, model_config, config,
    )

    # Too-large promotion (LP-0MVSM06LB001PRU4, parent AC4): a pin-local
    # request whose capacity verdict is ``too_large`` never resolves, queues,
    # leases or refuses the local entry — the local entry is removed from the
    # chain here, before the dispatch loop, through the same filter
    # ``remote-ok`` uses. The verdict is computed once and cached on the
    # request for the pin predicate and the outcome line (AC2). A chain with
    # no non-local entry is returned unchanged (remote-less carve-out), so a
    # ``private`` model keeps its existing local exits.
    _promoted_chain = await _promote_too_large_local_request(
        request,
        _chain,
        _preference,
        config,
        body_json,
        _routing_estimate,
        session_id=_budget_session_id,
        priority=_priority,
    )
    if _promoted_chain is not _chain:
        _chain = _promoted_chain
        model_config = {**model_config, "providers": _chain}

    while True:
        provider_cfg = _resolve_provider_with_exclusions(
            model_config, attempted_provider_names, attempted_domains,
            config=config,
            # Chain-resolution skips (cooldown / quota / usage-limit reset /
            # available_times window) record their stable token on THIS
            # request, so a pin-local refusal reports why local was
            # unavailable instead of the generic fallback
            # (LP-0MVRMC1W6003MV3Y AC3). ``preference`` adds the parsed
            # intent to those skip lines (LP-0MVRMC275000R2W6 AC4).
            reason_sink=lambda token: _note_local_fallback_reason(request, token),
            preference=_preference,
            # LP-0MW0KZR7A003UFQK AC1: the request-scoped record of EVERY
            # chain-resolution skip (remote entries included). The exhaustion
            # tail reads it to decide whether any wait inside the hold budget
            # could change the outcome, instead of approximating the reasons
            # from attempt statuses (a different vocabulary).
            skip_sink=lambda skip_name, skip_reason: _note_chain_resolution_skip(
                request, skip_name, skip_reason
            ),
        )
        if provider_cfg is None:
            break

        provider_name = provider_cfg.get("name", "unknown")
        attempted_provider_names.add(provider_name)
        provider_type = provider_cfg.get("type", "remote")
        # LP-0MVRMC1L3006F0F3: the pin-local choke point — one structural
        # guard ahead of every ``continue``, so a skip can never hand a
        # pin-local client to a non-local provider. The refusal is built from
        # the reason already recorded on the request; inert for every other
        # preference, for a ``too_large`` verdict and for a local candidate.
        _refusal = await _build_local_only_refusal_for_remote(
            request, provider_cfg, model_config, config, _preference,
            routing_estimate=_routing_estimate, body_json=body_json,
        )
        if _refusal is not None:
            return _refusal
        try:
            # Mark that we attempted this provider
            any_provider_tried = True

            # Per-entry context ceiling (LP-0MVF9N2QL001CDA7 AC2/AC5/AC6): a
            # request whose estimate exceeds the entry's ``max_context_tokens``
            # falls through to the next provider BEFORE the budget gate and
            # dispatch. A skip is a size mismatch, not a failure — no cooldown,
            # usage-limit reset, failure-domain exclusion or affinity — and it
            # never consumes a rate-limit slot.
            _entry_limit = _provider_context_limit(provider_cfg)
            if _entry_limit > 0:
                _entry_estimate = await _routing_estimate.get()
                _context_skip, _context_limit = _should_skip_provider_context(
                    provider_cfg, _entry_estimate,
                )
                if _context_skip:
                    _record_provider_context_skip(
                        attempts, provider_name, provider_type,
                        _entry_estimate, _context_limit, _budget_session_id,
                        preference=_preference,
                    )
                    fallback_reason = "provider_context_exceeded"
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    continue

            # Capacity-aware request budget for free-tier style entries
            # (LP-0MVDQ1GMO00801PL): dispatches only while the rolling window
            # has capacity. A NEW session is never parked — it passes straight
            # through to the next provider — while a session already using the
            # entry waits a bounded time for the window to reset so it keeps
            # its prompt cache/prefix continuity.
            _budget = await acquire_provider_budget(
                provider_cfg, config, _budget_session_id, request,
                model_config=model_config,
            )
            if not _budget.allowed:
                _record_attempt(
                    attempts,
                    provider=provider_name,
                    type="remote",
                    status="provider_budget_exhausted",
                    status_code=429,
                    reason=_budget.reason,
                    limit_rpm=_budget.limit_rpm,
                    effective_limit=_budget.effective_limit,
                    reserve_slots=_budget.reserve_slots,
                    remaining=_budget.remaining,
                    elapsed_wait_seconds=round(_budget.waited_seconds, 3),
                    **_budget_diagnostics(_budget),
                )
                fallback_reason = "provider_budget_exhausted"
                _budget_evidence = _fallback_budget_evidence(_budget)
                prev_provider = provider_name
                all_slot_exhaustion = False
                continue
            if _budget.waited:
                _record_attempt(
                    attempts,
                    provider=provider_name,
                    type="remote",
                    status="provider_budget_exhausted_waited",
                    reason=_budget.reason,
                    limit_rpm=_budget.limit_rpm,
                    effective_limit=_budget.effective_limit,
                    reserve_slots=_budget.reserve_slots,
                    remaining=_budget.remaining,
                    elapsed_wait_seconds=round(_budget.waited_seconds, 3),
                    **_budget_diagnostics(_budget),
                )

            # Local→remote boundary compaction (LP-0MVTDUBR00038ZRL): a
            # session that was already served locally sends its compacted
            # history upstream. Gated, idempotent per request and fail-open —
            # on any skip the body is dispatched unchanged.
            await _evaluate_boundary_compaction_for_remote(
                request,
                provider_name,
                provider_cfg,
                body_json,
                _budget_session_id,
                config,
            )

            response = await ptr(request, path, provider_cfg)
            _maybe_record_provider_affinity(
                provider_cfg, _budget_session_id, response, config,
                model_config=model_config,
            )

            # Pre-flight remote streaming responses: detect a pre-content
            # finish_reason: error / empty / stream-exception so the fallback
            # chain re-routes to the next provider instead of surfacing a
            # bare error to the client (LP-0MSETOTWY000SU0Z, Recommendation 1).
            if provider_type == "remote" and _has_next_provider(
                model_config, attempted_provider_names, attempted_domains,
                config=config,
            ):
                try:
                    response = await _preflight_streaming_response(
                        response, request, provider_name
                    )
                except StreamingPreContentError as exc:
                    mark_provider_unavailable(provider_name, cooldown_seconds)
                    # Sibling-fallback circuit breaker (LP-0MTPMF03P0046MFG):
                    # a pre-content stream error (empty_response / finish_reason:
                    # error with zero content) counts toward the consecutive-
                    # failure streak so the provider gets an extended cooldown
                    # after the threshold and the retry cycle skips to a sibling.
                    _record_sibling_failure(
                        provider_name, config, provider_cfg.get("provider"),
                        domain_key=_failure_domain_key(provider_cfg)
                    )
                    attempted_domains.add(_failure_domain_key(provider_cfg))
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="stream_error",
                        error=exc.reason,
                    )
                    fallback_reason = exc.reason
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    continue
                except StreamingRecoverableAfterReasoningError as exc:
                    # Mid-stream re-route (LP-0MSF1PUM90099ZSW): reasoning was
                    # delivered but no final content / no tool_calls, so the
                    # client has not committed to an answer. Re-route the SAME
                    # request to the next provider; the buffered intermediate
                    # output is discarded (never reaches the client).
                    mark_provider_unavailable(provider_name, cooldown_seconds)
                    # Sibling-fallback circuit breaker (LP-0MTPMF03P0046MFG):
                    # reasoning was delivered but the provider stalled before
                    # usable final content; repeated stalls on the same provider
                    # count toward the streak so it is skipped for a sibling
                    # after the threshold.
                    _record_sibling_failure(
                        provider_name, config, provider_cfg.get("provider"),
                        domain_key=_failure_domain_key(provider_cfg)
                    )
                    # Same-gateway exclusion (LP-0MSG45I8Q0020N1F): the stalled
                    # entry's failure domain is skipped for the rest of this
                    # request so the re-route hops straight to a different
                    # gateway instead of retrying via another API-key sibling.
                    attempted_domains.add(_failure_domain_key(provider_cfg))
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="stream_reroute",
                        error=exc.reason,
                    )
                    fallback_reason = exc.reason
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    _pending_reroute = f": re-route provider={provider_name}->{{to}} reason={exc.reason}"
                    logger.warning(
                        "Mid-stream re-route: provider=%s model=%s reason=%s "
                        "(no final content committed; routing to next provider)",
                        provider_name, path, exc.reason,
                    )
                    continue

            # Shared primitive: handle streaming success
            stream_result = _handle_streaming_success(
                response, provider_name, provider_type, attempts,
                prev_provider, fallback_reason, path,
                session_id=_budget_session_id, budget_evidence=_budget_evidence,
                request=request,
            )
            if stream_result is not None:
                if _pending_reroute:
                    stream_result = _prepend_sse_comment(
                        stream_result,
                        _pending_reroute.format(to=provider_name),
                    )
                    _pending_reroute = None
                return stream_result

            # Safely extract a small body snippet for diagnostics
            body_text = _response_body_text(response)

            # Check for HTTP error status
            if _is_http_error_status(response.status_code):
                if _is_model_loading_response(response, body_text):
                    fallback_reason = "model_loading"
                    prev_provider = provider_name
                    if first_model_loading_response is None:
                        first_model_loading_response = response
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="model_loading",
                        status_code=int(response.status_code),
                        body_snippet=(body_text[:512] if body_text else None),
                    )
                    all_slot_exhaustion = False
                    continue

                # Usage-limit reset (LP-0MSLJPOCC0001ROJ): GoUsageLimitError /
                # FreeUsageLimitError-with-reset-time / insufficient_quota (the
                # MunitoAI daily free limit, LP-0MVT8SAZE00570J5) quarantines the
                # failing API-key ACCOUNT until the computed reset time + 2m
                # margin. Not the whole endpoint: distinct api_key_env entries on
                # the same gateway have independent limits (LP-0MSMBWB23009XYPW).
                _reset_info = _usage_limit_reset_info(
                    response, body_text, config, provider_cfg=provider_cfg
                )
                if _reset_info is not None:
                    _reset_account = _usage_limit_account_key(provider_cfg)
                    _set_usage_limit_quarantine(_reset_account, _reset_info)
                    fallback_reason = "usage_limit_reset"
                    prev_provider = provider_name
                    attempted_domains.add(_reset_account)
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="usage_limit_reset",
                        status_code=int(response.status_code),
                        body_snippet=(body_text[:512] if body_text else None),
                        reset_in_seconds=int(_reset_info.seconds),
                    )
                    all_slot_exhaustion = False
                    continue

                # FreeUsageLimitError: apply cooldown on affected provider
                # so the fallback chain routes to paid alternatives instead of
                # repeatedly retrying the exhausted free tier (LP-0MRGU0I91006ODFD).
                if _is_free_usage_limit_error(response, body_text):
                    fallback_reason = "free_usage_limit"
                    prev_provider = provider_name
                    cooldown_seconds = _FREE_USAGE_LIMIT_COOLDOWN_SECONDS
                    mark_provider_unavailable(provider_name, cooldown_seconds)
                    attempted_domains.add(_failure_domain_key(provider_cfg))
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="free_usage_limit",
                        status_code=int(response.status_code),
                        body_snippet=(body_text[:512] if body_text else None),
                        cooldown_seconds=cooldown_seconds,
                    )
                    all_slot_exhaustion = False
                    continue

                # Transient upstream overload (LP-0MW46PBWL008T317): an OpenCode
                # ``[overloaded]`` 429 is a SHORT retryable cooldown honouring
                # ``Retry-After`` (bounded), NOT a failure-domain exclusion and
                # NOT an account quarantine. Deliberately no
                # ``attempted_domains.add`` and no cooldown on the failure
                # domain here: a momentary blip on one key must not poison
                # ``https://opencode.ai/zen/go`` for sibling accounts (AC1,
                # AC10). The entry is re-tried by the next chain-hold cycle
                # (AC2); a chain that keeps overloading falls through to the
                # next provider after the bounded holds instead of exhausting
                # or hanging (AC5).
                if _is_overloaded_error(response, body_text):
                    fallback_reason = "overloaded"
                    prev_provider = provider_name
                    _overload_retry = _overloaded_retry_after_seconds(response)
                    _overload_cooldown = _overloaded_cooldown_seconds(
                        response, config
                    )
                    mark_provider_unavailable(provider_name, _overload_cooldown)
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="overloaded",
                        status_code=int(response.status_code),
                        body_snippet=(body_text[:512] if body_text else None),
                        cooldown_seconds=_overload_cooldown,
                        retry_after_seconds=(
                            _overload_retry if _overload_retry is not None else 0.0
                        ),
                    )
                    logger.info(
                        "provider=%s transient overloaded 429 "
                        "(cooldown=%.1fs retry_after=%ss) reason=overloaded",
                        provider_name,
                        _overload_cooldown,
                        (_overload_retry if _overload_retry is not None else 0.0),
                    )
                    all_slot_exhaustion = False
                    continue

                # Genuine balance exhaustion (LP-0MW46PBWL008T317 AC3): the
                # prepaid credit / usage is spent — the upstream error itself
                # (HTTP 402 or a usage-limit body) is the reactive proof. The
                # ACCOUNT is quarantined with real reset timing via the same
                # reset-aware usage-limit quarantine, so the entry is NOT
                # retried in a loop and the quarantine is cumulative with an
                # existing usage-limit quarantine (AC4). Same-account siblings
                # on the gateway stay eligible (account-scoped poisoning).
                if _is_balance_exhaustion_error(response, body_text):
                    _balance_reset = _balance_exhaustion_reset_info(
                        response, body_text, config, provider_cfg=provider_cfg
                    )
                    if _balance_reset is not None:
                        _balance_account = _usage_limit_account_key(provider_cfg)
                        _set_usage_limit_quarantine(_balance_account, _balance_reset)
                        fallback_reason = "balance_exhaustion"
                        prev_provider = provider_name
                        attempted_domains.add(_balance_account)
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="balance_exhaustion",
                            status_code=int(response.status_code),
                            body_snippet=(body_text[:512] if body_text else None),
                            reset_in_seconds=int(_balance_reset.seconds),
                        )
                        logger.info(
                            "provider=%s balance_exhaustion account=%s "
                            "reset_in=%ds reason=balance_exhaustion",
                            provider_name,
                            _balance_account,
                            int(_balance_reset.seconds),
                        )
                        all_slot_exhaustion = False
                        continue

                # Shared primitive: HTTP error with cooldown
                _handle_http_error_with_cooldown(
                    response, provider_name, provider_type,
                    cooldown_seconds, attempts, body_text, config,
                    provider_cfg=provider_cfg,
                )
                # AC3 (LP-0MSGU3JNU0092AFQ): remember this specific 400 so the
                # exhausted path can return a synthetic error instead of the
                # raw upstream body / exhausted-503-with-diagnostics.
                if _reasoning_roundtrip_response is None and _is_reasoning_content_roundtrip_error(response):
                    _reasoning_roundtrip_response = response
                # Per-account rate limit (LP-0MVCX0E2V001VB5N): a 429 with
                # body type=rate_limit_error / code=rate_limit_exceeded is a
                # per-ACCOUNT quota event (independent per api_key_env), NOT an
                # endpoint-level failure. Poison only the failing account key in
                # the per-request exclusion set so paid siblings on the same
                # gateway stay eligible (e.g. munitoai-free 429 must not skip
                # the paid munitoai key). Other HTTP errors keep poisoning the
                # shared failure domain (AC2).
                if _is_account_rate_limit_error(response, body_text):
                    attempted_domains.add(_usage_limit_account_key(provider_cfg))
                else:
                    attempted_domains.add(_failure_domain_key(provider_cfg))
                # LP-0MVXSSYTN001TBW5 AC5: a deferrable local 503 (measured
                # cache deficit, post-deadline terminal, thrash window) names
                # itself on the request and on the fallback line, so the detour
                # is attributable as its own reason instead of the generic
                # ``HTTP 503`` a genuine local fault carries.
                _deferral_reason = _local_dispatch_deferral_reason(
                    response, provider_type
                )
                if _deferral_reason is not None:
                    _note_local_fallback_reason(request, _deferral_reason)
                fallback_reason = (
                    _deferral_reason or f"HTTP {response.status_code}"
                )
                prev_provider = provider_name
                # A bare 429 from a LOCAL backend means "slots busy", so the
                # exhaustion is reported as slot exhaustion. A 429 from a
                # remote provider is a rate limit, never local slot pressure —
                # treating it as slot exhaustion advertised an untrue
                # "Model server busy: 0/N slots available" refusal (and, now
                # that the slot refusal carries a retry timer, the wrong
                # wait). LP-0MVUXY1CL005KWCC.
                if response.status_code != 429 or provider_type != "local":
                    all_slot_exhaustion = False
                _observe_http_error_400(
                    response, provider_name, provider_type, path, body_text, fallback_reason,
                )
                continue

            # Treat empty successful responses as failures to allow fallback
            try:
                resp_json = None
                try:
                    resp_json = json.loads(body_text) if body_text else None
                except Exception:
                    resp_json = None
                if _is_empty_response(body_text or '', resp_json):
                    # Shared primitive: check for reasoning_content promotion
                    promoted = _resolve_reasoning_content_promotion(
                        response, provider_name, provider_type, attempts,
                        prev_provider, fallback_reason, path, body_text,
                        session_id=_budget_session_id, budget_evidence=_budget_evidence,
                        request=request,
                    )
                    if promoted is not None:
                        # LP-0MR4ZIGDT004A3E1: Surface resolved provider/model for Pi extension
                        _add_resolved_model_header(promoted, provider_cfg)
                        return promoted

                    # Shared primitive: empty response with cooldown
                    _handle_empty_response_with_cooldown(
                        response, provider_name, provider_type,
                        cooldown_seconds, attempts, body_text, config,
                    )
                    # Sibling-fallback circuit breaker (LP-0MTPMF03P0046MFG):
                    # track consecutive empty/stall failures across cycles.
                    # Only poison the failure domain (skip same-endpoint
                    # siblings) once the streak threshold is exceeded so a
                    # single empty response does not block sibling API keys
                    # on the same endpoint (LP-0MTVPJQ6T004EZ75).
                    # LP-0MUNTOGLB005LUKY: pass provider_type so the breaker
                    # can skip local providers entirely.
                    _threshold_exceeded = _record_sibling_failure(
                        provider_name, config, provider_cfg.get("provider"),
                        domain_key=_failure_domain_key(provider_cfg),
                        provider_type=provider_type,
                    )
                    if _threshold_exceeded:
                        attempted_domains.add(_failure_domain_key(provider_cfg))
                    fallback_reason = "empty_response"
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    continue
            except Exception:
                pass

            # Shared primitive: success path
            result = _build_fallback_success_response(
                response, provider_name, provider_type, attempts,
                prev_provider, fallback_reason, path, body_text,
                session_id=_budget_session_id, budget_evidence=_budget_evidence,
                request=request,
            )
            # LP-0MR4ZIGDT004A3E1: Surface resolved provider/model for Pi extension
            _add_resolved_model_header(result, provider_cfg)
            return result

        except Exception as exc:
            # Shared primitive: handle connection errors
            if _handle_connection_error_in_fallback(
                exc, provider_name, provider_type, cooldown_seconds, attempts, config,
            ):
                any_provider_tried = True
                attempted_domains.add(_connection_error_domain_key(provider_cfg, exc))
                fallback_reason = str(type(exc).__name__)
                prev_provider = provider_name
                all_slot_exhaustion = False
                continue
            # Non-connection error — propagate
            raise

    # All providers exhausted — log diagnostic details
    unavailable = _log_exhausted_providers(model_config, path)

    # Usage-limit quarantine takes precedence over the window reason, so it
    # is recorded first; the window loop below skips providers already
    # quarantined (LP-0MU56ZFVD001LP0H).
    _record_quarantine_attempts(attempts, model_config)

    # Record time-window skips as distinct diagnostics so operators can tell
    # whether providers were excluded by their available_times windows rather
    # than by cooldown/errors (LP-0MS4ETBNO0022QAC).
    for skipped in _providers_outside_window(model_config, config):
        _record_attempt(
            attempts,
            provider=skipped["name"],
            type=skipped["type"],
            status="outside_time_window",
        )

    # Fail-fast verdict (LP-0MW0KZR7A003UFQK AC1): when every provider of the
    # residual chain is either deterministically skipped (a state no wait
    # inside the hold budget can change) or terminally refused for THIS
    # request, the hold cannot help. Stamping the verdict on the request is
    # what makes _bounded_hold_seconds refuse the hold on both the streaming
    # and the non-streaming path, and the chain-end line makes the difference
    # from ``Chain exhausted ... holding`` visible in the log (AC3).
    _fail_fast = _residual_chain_verdict(request, model_config, attempts, config)
    _set_chain_fail_fast_verdict(request, _fail_fast)
    _fail_fast_retry = None
    if _fail_fast is not None:
        _log_chain_planned_unavailable(
            path, _fail_fast, model_config=model_config, config=config
        )
        _fail_fast_retry = _fail_fast.get("retry_after_seconds")

    # Distinguishable exhaustion: when time windows are the *only* reason no
    # provider could be used, surface a specific message instead of the generic
    # "All providers exhausted" (LP-0MS4ETBNO0022QAC). Kept first so its
    # sole-cause triggers keep their exact body (LP-0MVWC9CZH004OZYN AC5).
    time_window_exhausted = _build_time_window_exhausted_response(
        attempts, unavailable, any_provider_tried, model_config=model_config,
        config=config, earliest_retry_after=_fail_fast_retry,
    )
    if time_window_exhausted is not None:
        raise ChainExhaustedError(time_window_exhausted)

    # Mixed-but-fully-planned chain (LP-0MVWC9CZH004OZYN AC1/AC2/AC3/AC4):
    # every entry is blocked by a known-until scheduling gate, so advertise the
    # honest earliest reopening instant instead of the opaque all_exhausted
    # 503. A ``None`` return fails open to the generic fallbacks below (AC8).
    planned_unavailable = _build_planned_unavailable_response(
        _fail_fast, config=config, model_config=model_config,
    )
    if planned_unavailable is None:
        # AC7 (LP-0MVWC9CZH004OZYN): a pinned request never consults the remote
        # tiers, but when its local route is refused on a known-until-blocked
        # remote chain its refusal must still name the reopening instant rather
        # than a local-capacity timer.
        planned_unavailable = _pinned_remote_planned_unavailable_response(
            request, model_config, attempts, config,
        )
    if planned_unavailable is not None:
        raise ChainExhaustedError(planned_unavailable)

    if not any_provider_tried:
        raise ChainExhaustedError(
            _build_exhausted_response(all_local_slot_exhaustion=False, unavailable_providers=unavailable, diagnostics=attempts, model_config=model_config, config=config, earliest_retry_after=_fail_fast_retry)
        )

    if first_model_loading_response is not None:
        logger.info(
            "Returning model_loading response instead of generic exhausted message for model=%s",
            path,
        )
        raise ChainExhaustedError(first_model_loading_response)

    # AC3 (LP-0MSGU3JNU0092AFQ): never surface the raw upstream
    # reasoning_content round-trip 400 (or a 503 whose diagnostics leak it);
    # return a synthetic error with remediation guidance instead.
    if _reasoning_roundtrip_response is not None:
        logger.warning(
            "Intercepting reasoning_content round-trip 400 for model=%s; "
            "returning synthetic error instead of raw upstream body",
            path,
        )
        raise ChainExhaustedError(_build_reasoning_content_roundtrip_error())

    raise ChainExhaustedError(
        _build_exhausted_response(all_local_slot_exhaustion=all_slot_exhaustion, unavailable_providers=unavailable, diagnostics=attempts, model_config=model_config, config=config)
    )


async def proxy_with_remote_fallback(
    request,
    path: str,
    model_config: dict,
    config: dict,
) -> Response:
    """Proxy a request to a remote model with provider fallback and chain-hold
    retry semantics (LP-0MSH94Z7K007VKC9).

    Runs the provider chain; when every provider in the fallback chain is
    exhausted (final model unavailable), the request is HELD for
    ``server.chain_hold_seconds`` (default 300) and a NEW cycle starts from
    the FIRST provider — giving short cooldowns time to expire instead of
    erroring immediately. Streaming requests receive periodic SSE feedback
    comments (``: chain exhausted (...); retrying from <first> in <Ns>``);
    non-streaming requests are held silently. The number of hold-retry cycles
    is bounded by ``server.chain_hold_max_cycles`` (default 3; 0 = infinite);
    after the bound the exhaustion response is returned unchanged. A client
    disconnect aborts the hold promptly.

    Args:
        request: The incoming FastAPI Request.
        path: The API path to proxy (e.g., ``v1/chat/completions``).
        model_config: Model configuration dict with a ``providers`` list.
        config: Server configuration dict (for ``provider_cooldown_seconds``).

    Returns:
        A ``Response`` from a successful provider, or the 503/429 exhaustion
        response once the hold-retry bound is reached.
    """
    retired = _retired_local_preference_response(request, model_config)
    if retired is not None:
        return retired
    response = await _run_chain_cycles(
        request, path, model_config, config, _proxy_with_remote_fallback_cycle,
    )
    return _stamp_local_route_headers(response, request, model_config)


async def _evaluate_compaction_for_bypass(
    config: dict,
    provider_name: str,
    body_json: dict,
    session_id: str | None,
) -> dict:
    """Evaluate server-side session compaction in the local-bypass path.

    LP-0MU5ARWSP001BYYB: the bypass path used to ``continue`` before any
    session handling, so oversized sessions — the ones that need compaction
    most — were never evaluated. This delegates to the shared
    :func:`proxy.router_helpers.evaluate_and_apply_compaction` so the bypass
    path and the local-dispatch path share one implementation.

    The helper mutates ``body_json`` in place when a live compaction is
    applied (rewriting ``messages`` to the compacted history) and also
    updates the persisted session history.

    Fail-open: any error is logged and a noop outcome is returned so routing
    continues unchanged.
    """
    outcome: dict[str, Any] = {
        "evaluated": False,
        "action": "noop",
        "applied": False,
        "estimated_before": 0,
        "estimated_after": 0,
        "reason": None,
        "messages": None,
    }
    try:
        import proxy.server as _server
        from proxy.router_helpers import evaluate_and_apply_compaction

        server_config = (
            config.get("server", config) if isinstance(config, dict) else {}
        )
        result = {"session_id": session_id}
        return await evaluate_and_apply_compaction(
            _server,
            result,
            body_json,
            server_config,
        )
    except Exception:
        logger.warning(
            "Bypass compaction evaluation failed; continuing unchanged "
            "(provider=%s session=%s)",
            provider_name,
            str(session_id or "")[:8],
            exc_info=True,
        )
        return outcome


async def _evaluate_boundary_compaction_for_remote(
    request,
    provider_name: str,
    provider_cfg: dict,
    body_json: dict,
    session_id: str | None,
    config: dict,
) -> dict:
    """Evaluate local→remote boundary compaction before a remote POST.

    LP-0MVTDUBR00038ZRL (parent AC1/AC3/AC4): called by **both** remote
    dispatch points (``_proxy_with_remote_fallback_cycle`` for remote-only
    chains and ``_proxy_with_fallback_cycle`` for mixed local+remote chains)
    immediately before the remote dispatcher runs. Delegates to the single
    implementation in
    :func:`proxy.router_helpers.evaluate_boundary_compaction`, which owns the
    gating, the slot-pinned summarisation, the body rewrite and the
    structured ``boundary_compaction`` event.

    Fail-open twice over: the helper never raises, and any error surfacing
    here is logged and swallowed so routing continues with today's history.

    Args:
        request: The incoming request (idempotence flag + cached body).
        provider_name: Provider entry name, for the failure log line.
        provider_cfg: The provider entry about to be dispatched.
        body_json: Parsed outgoing body (mutated on successful compaction).
        session_id: Resolved session id (None disables the hook).
        config: Server configuration dict.

    Returns:
        The outcome dict from the helper, or a no-op outcome on failure.
    """
    outcome: dict[str, Any] = {
        "evaluated": False,
        "applied": False,
        "reason": None,
        "messages": None,
    }
    if not session_id:
        return outcome
    try:
        import proxy.server as _server
        from proxy.router_helpers import evaluate_boundary_compaction

        return await evaluate_boundary_compaction(
            _server,
            config,
            body_json,
            session_id,
            provider_cfg,
            request=request,
        )
    except Exception:
        logger.warning(
            "boundary_compaction_failed provider=%s session=%s; dispatching "
            "the history unchanged",
            provider_name,
            str(session_id)[:8],
            exc_info=True,
        )
        return outcome


def _refresh_request_body(
    request,
    body_json: dict,
    provider_name: str,
    session_id: str | None,
) -> None:
    """Replace the cached request body with the compacted ``body_json``.

    ``proxy_to_local`` reads ``await request.body()``; Starlette caches the
    parsed bytes in ``Request._body``. Re-serialising the compacted body into
    that cache lets the ordinary local-dispatch path below forward the
    compacted history without a second ``_dispatch_local`` call
    (LP-0MU5ARWSP001BYYB).
    """
    try:
        request._body = json.dumps(body_json).encode("utf-8")
    except Exception:
        logger.warning(
            "compaction_local_redispatch body refresh failed provider=%s "
            "session=%s",
            provider_name,
            str(session_id or "")[:8],
            exc_info=True,
        )


async def _proxy_with_fallback_cycle(
    request,
    path: str,
    model_config: dict,
    config: dict,
) -> Response:
    """Proxy a request with fallback across both local and remote providers (one cycle).

    Iterates through the model's configured providers (in order) and
    tries each one.  Local providers are dispatched via ``proxy_to_local``,
    remote providers via ``proxy_to_remote``.  On failure (connection error,
    HTTP status >= 400 for remote, slot exhaustion for local), the provider
    enters cooldown and the next provider is tried.

    Runs ONE cycle: when every provider is exhausted, raises
    :class:`ChainExhaustedError` carrying the exhaustion response so the
    cycle-hold wrapper (``proxy_with_fallback``) can hold + restart from the
    first provider (LP-0MSH94Z7K007VKC9).

    Args:
        request: The incoming FastAPI Request.
        path: The API path to proxy.
        model_config: Model configuration dict with a ``providers`` list.
        config: Server configuration dict.

    Returns:
        A ``Response`` from a successful provider.

    Raises:
        ChainExhaustedError: when all providers are exhausted (the carried
            response is the 503/429/error response the cycle would return).
    """
    # Self-healing: re-validate guessed (period-name-only) and window-derived
    # usage-limit quarantines so a recovered account is reintroduced within
    # this request cycle (LP-0MUQTCMW2001VXH8, LP-0MVPAE77Z002VGIA).
    await _maybe_probe_quarantined_accounts(model_config, config)
    cooldown_seconds = _get_cooldown_seconds(config)
    local_slot_retry_attempts = _get_local_slot_retry_attempts(config)
    local_slot_retry_delay_seconds = _get_local_slot_retry_delay_seconds(config)
    slot_unavailable_cooldown = _get_slot_unavailable_retry_after(config)
    all_slot_exhaustion = True
    any_provider_tried = False
    prev_provider: str | None = None
    fallback_reason: str | None = None
    # Budget snapshot behind a ``provider_budget_exhausted`` fallback, re-emitted on the
    # ``Fallback triggered`` line (LP-0MVMBMSWR0036RES AC3).
    _budget_evidence: dict[str, Any] | None = None
    # SSE comment emitted on the next successful streaming response after a
    # mid-stream re-route (LP-0MSF1PUM90099ZSW). ``{to}`` is filled in once
    # the next provider is resolved.
    _pending_reroute: str | None = None

    # Accumulate slot counts when local providers report slot exhaustion
    total_slots_sum = 0
    available_slots_sum = 0

    # Track the first error response so we can return it when all providers
    # are exhausted, instead of the generic "All providers exhausted" message.
    # This preserves the actual error (e.g. backend_unavailable, concurrency)
    # that a single-provider model would have returned directly.
    _first_error_response = None

    ptr_remote = _get_proxy_to_remote()
    ptr_local = _get_proxy_to_local()

    # Read request body for smart-routing decisions (LP-0MRCSSBTM002NK3B).
    # The body is cached by Starlette/FastAPI after the first read, so this
    # is safe to call before dispatching to local/remote.
    _raw_body = await request.body()
    try:
        body_json = json.loads(_raw_body) if _raw_body else {}
    except Exception:
        body_json = {}

    # Resolve session_id for per-session cache state tracking (LP-0MRMMBZ7T007ER59)
    _session_id: str | None = None
    try:
        from proxy.session import _resolve_session_id_header
        _session_id, _ = _resolve_session_id_header(getattr(request, "headers", {}))
    except Exception:
        pass

    # Effective priority (AC1/AC2): cheap-window capped header value, stamped
    # on the request; the provider chain is selected by it (per-provider
    # ``priorities`` labels, LP-0MVGPZWY0001JD1D).
    # Rebound local ``model_config`` so the whole cycle (including the
    # lease-active fallback below) iterates the priority-selected chain.
    server_cfg = config.get("server", config) if isinstance(config, dict) else {}
    _priority = request_priority(request, server_cfg)
    from proxy.priority import set_request_priority

    set_request_priority(request, _priority)
    _preference = _request_local_preference(request)
    _chain = effective_chain_for_request(request, model_config, server_cfg)
    if _chain:
        model_config = {**model_config, "providers": _chain}
    logger.info(
        "priority_routing model=%s priority=%s providers=%d preference=%s "
        "session=%s",
        model_config.get("name") or "unknown",
        _priority,
        len(_chain or model_config.get("providers") or []),
        _preference,
        # Already resolved once above for this cycle's routing gates — reuse
        # it rather than parsing the header again (parent AC5).
        _session_id or "unknown",
    )

    # Shared per-cycle routing estimate (LP-0MVF9N2QL001CDA7 AC4): computed
    # once on first use — by the local smart-routing gate and/or the per-entry
    # ``max_context_tokens`` ceiling — and reused for every provider in the
    # chain, so the gate never adds a tokenizer pass per entry.
    _routing_estimate = _RoutingEstimateCache(
        request, body_json, model_config, config,
    )

    # Too-large promotion (LP-0MVSM06LB001PRU4, parent AC4): with a
    # ``too_large`` verdict the local entry leaves the chain before the
    # dispatch loop — no local resolution, queue entry, lease or local-capacity
    # 429 (the loop only ever sees the remote tiers). ``deferrable`` verdicts
    # leave the chain intact, and a remote-less chain is never stripped.
    _promoted_chain = await _promote_too_large_local_request(
        request,
        _chain,
        _preference,
        config,
        body_json,
        _routing_estimate,
        session_id=_session_id,
        priority=_priority,
    )
    if _promoted_chain is not _chain:
        _chain = _promoted_chain
        model_config = {**model_config, "providers": _chain}

    # Diagnostics: record attempts (ordered) for inclusion in exhausted responses
    attempts: list[dict[str, Any]] = []
    attempted_provider_names: set[str] = set()
    # Failure-domain keys already failed/stalled THIS request — same-gateway
    # API-key siblings are skipped so re-route hops to a different gateway
    # (LP-0MSG45I8Q0020N1F). Per-request only; cross-request quarantine stays
    # with the Tier-3 stall circuit breaker (LP-0MSG45LOO007K236).
    attempted_domains: set[str] = set()

    while True:
        provider_cfg = _resolve_provider_with_exclusions(
            model_config, attempted_provider_names, attempted_domains,
            config=config,
            # Same per-request reason sink as the remote-only cycle: every
            # chain-resolution skip is attributed on the request
            # (LP-0MVRMC1W6003MV3Y AC3), and the parsed preference rides
            # along on those skip lines (LP-0MVRMC275000R2W6 AC4).
            reason_sink=lambda token: _note_local_fallback_reason(request, token),
            preference=_preference,
            # LP-0MW0KZR7A003UFQK AC1: the request-scoped record of EVERY
            # chain-resolution skip (remote entries included). The exhaustion
            # tail reads it to decide whether any wait inside the hold budget
            # could change the outcome, instead of approximating the reasons
            # from attempt statuses (a different vocabulary).
            skip_sink=lambda skip_name, skip_reason: _note_chain_resolution_skip(
                request, skip_name, skip_reason
            ),
        )
        if provider_cfg is None and fallback_reason == "local_lease_active":
            # Deferral backstop (LP-0MVSM06BK008FZUE): a pin-local
            # ``deferrable`` request that ends on the lease-active exit must
            # never run this remote-only walk — a fits-local request is not
            # promoted. Its refusal names ``local_lease_active`` and carries
            # the lease remainder; the walk below stays byte-identical for
            # ``remote-ok`` / absent-header clients.
            _lease_refusal = _build_deferral_refusal_response(
                request,
                config,
                _preference,
                SKIP_REASON_LOCAL_LEASE_ACTIVE,
                retry_after_s=_local_refusal_retry_after_s(
                    request, SKIP_REASON_LOCAL_LEASE_ACTIVE, model_config, config
                ),
                priority=_priority,
            )
            if _lease_refusal is not None:
                return _lease_refusal
            # Local lease-active is expected contention, not provider failure.
            # For transparent fallback, allow trying the next remote provider
            # even if it is currently in cooldown.
            providers = model_config.get("providers") or []
            for candidate in providers:
                if not isinstance(candidate, dict):
                    continue
                candidate_name = candidate.get("name", "")
                if candidate_name in attempted_provider_names:
                    continue
                if _is_domain_excluded(candidate, attempted_domains) is not None:
                    continue
                if candidate.get("type") != "remote":
                    continue
                if not _provider_in_allowed_window(candidate, config):
                    continue
                provider_cfg = candidate
                break

        if provider_cfg is None:
            break

        provider_name = provider_cfg.get("name", "unknown")
        attempted_provider_names.add(provider_name)
        provider_type = provider_cfg.get("type", "remote")
        # LP-0MVRMC1L3006F0F3: the pin-local choke point (see
        # ``_build_local_only_refusal_for_remote``) — refuse before any
        # non-local dispatch, whatever reason the local route exited.
        _refusal = await _build_local_only_refusal_for_remote(
            request, provider_cfg, model_config, config, _preference,
            routing_estimate=_routing_estimate, body_json=body_json,
        )
        if _refusal is not None:
            return _refusal

        # The slot candidate this attempt's local admission acquired, if any
        # (LP-0MW959PWL001WYSM). Reset per provider attempt and released by the
        # ``finally`` below unless the admission kept it, so no exit path —
        # refusal, exception, fall-through — can leave a fabricated occupancy
        # in the slot registry.
        _candidate_lease = _AdmissionCandidateLease()
        try:
            # Mark attempt
            any_provider_tried = True
            if provider_type == "local":
                # Resolve the per-endpoint target for this local provider
                # (LP-0MRPILSMW004T4H8). When the provider config has no
                # explicit ``endpoint`` the legacy default is used, keeping
                # single-server deployments working without changes.
                local_endpoint = _get_local_provider_endpoint(provider_cfg, config)
                # LP-0MW42T6IJ006EQA3 AC2: skip local BEFORE dispatch when the
                # backend is known unreachable — a deterministic
                # connection-refused fail-fast armed the skip deadline, or the
                # slots snapshot is older than the configured staleness bound.
                # No connection is attempted: the chain falls to the next
                # provider while the skip is armed. The state is TTL-bounded
                # and cleared by a successful dispatch / fresh probe, so a
                # recovered backend is re-tried immediately (AC3 — no
                # permanent quarantine).
                _backend_skip_remaining = _local_backend_unreachable_remaining_seconds(
                    config
                )
                if _backend_skip_remaining > 0:
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="backend_unreachable_skip",
                        reason="backend_unreachable",
                        skip_remaining_seconds=round(_backend_skip_remaining, 1),
                    )
                    fallback_reason = "backend_unreachable"
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    _note_local_fallback_reason(
                        request, "backend_unreachable", _backend_skip_remaining
                    )
                    logger.info(
                        "routing_skip_local provider=%s model=%s session=%s "
                        "preference=%s skip_remaining=%.0fs "
                        "reason=backend_unreachable → skipping local, "
                        "routing to next remote provider%s",
                        provider_name,
                        provider_cfg.get("llama_model") or "unknown",
                        _session_id or "unknown",
                        _preference,
                        _backend_skip_remaining,
                        turn_field(),
                    )
                    continue
                # LP-0MVKUKFHH005UDWL: post-deadline prefill-thrash cooldown.
                # A session whose last local dispatch was cancelled by the
                # prefill deadline must not immediately re-dispatch the
                # identical prompt and burn the whole prefill again (the
                # 2026-10-23 incident: 41 local POSTs, 35 inside 02:00-03:00,
                # re-prefilling near-duplicates of the same prompt). While the
                # session cools down, local is skipped here — BEFORE the
                # concurrency / queue / smart-routing gates, so the request
                # never queues for a slot it would then be forbidden to use —
                # and the chain reaches the next provider (AC1/AC4). The
                # window is armed by router.py on the deadline event, cleared
                # on expiry or a successful local first byte, and per-session
                # (AC2 cross-session isolation).
                #
                # LP-0MVT2KSXY002O75C (parent LP-0MVRMI5HK00558TB AC2) narrows
                # what this gate refuses, without weakening that it does
                # engage on every dispatch entry:
                #
                # - the window is keyed by (session, prompt fingerprint), so an
                #   unrelated — usually much smaller — prompt is no longer
                #   vetoed by one doomed prompt (measured 2026-10-24 20:00 →
                #   2026-10-25 07:00: 916 skips / 46 sessions, 241 of them for
                #   21 ``herdr-*`` sessions);
                # - when the proxy's own fresh snapshot proves the GPU free,
                #   the window is released before the skip is taken (336 of
                #   those 916 skips had ``local_in_flight_requests=0``, 308
                #   with ``capacity_hint=idle``).
                #
                # A missing fingerprint falls back to the session-wide window,
                # so a site that cannot fingerprint a request fails open to the
                # pre-fix behaviour rather than losing the gate.
                _thrash_cooldown_remaining = 0.0
                try:
                    from proxy.router_helpers import (
                        _prefill_thrash_cooldown_remaining,
                        _prefill_thrash_fingerprint,
                        _release_prefill_thrash_cooldown_on_free_gpu,
                    )

                    _thrash_fingerprint = _prefill_thrash_fingerprint(body_json)
                    _thrash_cooldown_remaining = (
                        _prefill_thrash_cooldown_remaining(
                            _session_id,
                            config,
                            fingerprint=_thrash_fingerprint,
                        )
                        or 0.0
                    )
                    if _thrash_cooldown_remaining > 0:
                        # Release ONLY on positive free-GPU evidence
                        # (fresh snapshot, no live dispatch, no
                        # non-abandoned processing slot). The release is
                        # logged with an attributable reason; when it fires
                        # the request proceeds through the remaining gates
                        # exactly as if no window had been armed.
                        if _release_prefill_thrash_cooldown_on_free_gpu(
                            _session_id,
                            config,
                            endpoint=local_endpoint,
                            fingerprint=_thrash_fingerprint,
                        ):
                            _thrash_cooldown_remaining = 0.0
                except Exception:
                    _thrash_cooldown_remaining = 0.0
                if _thrash_cooldown_remaining > 0:
                    logger.info(
                        "routing_skip_local provider=%s model=%s "
                        "session=%s preference=%s cooldown_remaining=%.0fs "
                        "reason=prefill_thrash_cooldown → skipping local, "
                        "routing to next remote provider%s",
                        provider_name,
                        provider_cfg.get("llama_model") or "unknown",
                        _session_id or "unknown",
                        _preference,
                        _thrash_cooldown_remaining,
                        turn_field(),
                    )
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="cached_tokens_skip",
                        reason="prefill_thrash_cooldown",
                        cooldown_remaining_seconds=round(
                            _thrash_cooldown_remaining, 1
                        ),
                    )
                    fallback_reason = "prefill_thrash_cooldown"
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    _note_local_fallback_reason(
                        request,
                        "prefill_thrash_cooldown",
                        # Real expiry: the session's cooldown remainder.
                        _thrash_cooldown_remaining,
                    )
                    continue
                # Local concurrency limit check (LP-0MR5MAJNM005R905):
                # if local concurrency limit (session_slot_pool_size) is exceeded, skip to next
                # provider without marking local as unavailable. The check is
                # scoped per-endpoint so each llama-server's own slot pool is
                # evaluated independently (LP-0MRPILSMW004T4H8).
                cur_local, max_local = _local_concurrency_info(
                    config, endpoint=local_endpoint, session_id=_session_id
                )
                # Verified-idle foreign-lease reuse (LP-0MXB3EO7T0073POF, parent
                # LP-0MX4UR1ET006Q4XF AC3/AC6/AC7). When the pool reads "full"
                # only because foreign leases are merely leased, price the
                # prompt with the shared ETA guard; on an admit the idle leases
                # are non-occupancy and the request continues local. A refusal
                # keeps today's fall-through and is attributed by the helper's
                # additive ``routing_idle_lease_reuse`` line, so the
                # ``local_concurrency_limit`` denominator stays comparable.
                _idle_lease_reuse_decision = None
                if cur_local >= max_local:
                    _reuse_outcome = await _maybe_admit_idle_lease_reuse(
                        config,
                        provider_cfg,
                        endpoint=local_endpoint,
                        session_id=_session_id,
                        cur_local=cur_local,
                        max_local=max_local,
                        routing_estimate=_routing_estimate,
                        body_json=body_json,
                        server_config=server_cfg,
                        request=request,
                    )
                    if _reuse_outcome is not None:
                        cur_local, _idle_lease_reuse_decision = _reuse_outcome
                if cur_local >= max_local:
                    # Per-mode contention queue (LP-0MSORQVK50012Q4D): in cheap
                    # mode with policy=queue, a request that finds local slots
                    # exhausted QUEUES (bounded by caps) instead of immediately
                    # falling back to the next remote provider. When a slot
                    # frees within the caps it is dispatched local; when the
                    # caps are exceeded it falls back exactly as today.
                    _cq_action, _cq_reason, _cq_elapsed = (
                        await _maybe_queue_for_local_slot(
                            config, cur_local, max_local, request, body_json,
                            model_config, provider_cfg, _session_id,
                            endpoint=local_endpoint,
                            priority=_priority,
                            trigger="concurrency_limit",
                        )
                    )
                    if _cq_action == "dispatch":
                        # A slot freed within the caps — dispatch local below.
                        _set_queue_wait_on_request(request, _cq_elapsed)
                        try:
                            from proxy import contention_queue

                            _cq_depth = contention_queue.queue_depth()
                        except Exception:
                            _cq_depth = 0
                        _cq_new_tokens = _queue_new_tokens_from_request(request)
                        logger.info(
                            "contention_queue_dispatch provider=%s session=%s "
                            "queued_duration=%.2fs policy=queue depth=%d "
                            "trigger=concurrency_limit new_tokens=%s",
                            provider_name, _session_id or "unknown",
                            _cq_elapsed or 0.0,
                            _cq_depth,
                            _cq_new_tokens
                            if _cq_new_tokens is not None
                            else "unknown",
                        )
                    elif _cq_action == "fallback":
                        # Caps exceeded — the request never got a local slot:
                        # either the depth cap refused to enqueue it or its
                        # wait budget expired. Both are the *end* of a
                        # deferral, so the remainder of the queue window is
                        # what a retry should honour (F4 AC2).
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="fallback_after_queue",
                            active=cur_local,
                            max=max_local,
                            elapsed_wait_seconds=round(_cq_elapsed or 0.0, 3),
                        )
                        fallback_reason = "fallback_after_queue"
                        prev_provider = provider_name
                        all_slot_exhaustion = False
                        # Real expiry (AC4): the queue's *measured* remainder,
                        # not the whole window and not the ETA formula.
                        _cq_remaining_s = _contention_queue_remaining_seconds(
                            config, _cq_elapsed
                        )
                        _note_local_fallback_reason(
                            request,
                            fallback_reason,
                            _cq_remaining_s,
                        )
                        _cq_new_tokens = _queue_new_tokens_from_request(request)
                        logger.info(
                            "contention_queue_fallback_after_queue provider=%s "
                            "session=%s queued_duration=%.2fs preference=%s "
                            "trigger=concurrency_limit cause=%s new_tokens=%s",
                            provider_name, _session_id or "unknown",
                            _cq_elapsed or 0.0,
                            _preference,
                            _queue_cause_from_request(request) or "unknown",
                            _cq_new_tokens
                            if _cq_new_tokens is not None
                            else "unknown",
                        )
                        _stamp_remote_ok_queued(request, _cq_elapsed, _preference)
                        # Deferral (LP-0MVSM06BK008FZUE): a pin-local
                        # ``deferrable`` request must never be promoted — the
                        # spent queue wait ends in the retryable 429, built by
                        # the one refusal builder and timed from the measured
                        # remainder. Returned here, before the next candidate
                        # is resolved, so nothing is enqueued twice and no
                        # lease/attempt state is written for a refusal.
                        _deferral_refusal = _build_deferral_refusal_response(
                            request, config, _preference, fallback_reason,
                            retry_after_s=_cq_remaining_s,
                            elapsed_wait_seconds=_cq_elapsed,
                            provider=provider_name,
                            priority=_priority,
                        )
                        if _deferral_refusal is not None:
                            return _deferral_refusal
                        continue
                    elif _cq_action == "context_bypass":
                        # Context bypasses never queue (AC4): fall back exactly
                        # as today with the context skip reason.
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="cached_tokens_skip",
                            reason=_cq_reason,
                        )
                        fallback_reason = _cq_reason
                        prev_provider = provider_name
                        all_slot_exhaustion = False
                        _note_local_fallback_reason(request, _cq_reason)
                        continue
                    elif _cq_action == "admission_reject":
                        # Prefill-ETA admission guard (LP-0MVGDUV5E005UWBQ):
                        # the projected prefill cannot finish inside the wait
                        # budget, so refuse local admission NOW and fall
                        # through to the next provider instead of parking in
                        # the contention queue for the full budget.
                        _admission = getattr(
                            request, "_local_admission_decision", None
                        )
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="local_admission_reject",
                            reason=_cq_reason,
                            **_local_admission_evidence(_admission),
                        )
                        fallback_reason = "local_admission_guard"
                        prev_provider = provider_name
                        all_slot_exhaustion = False
                        _note_local_fallback_reason(
                            request, fallback_reason, governing_reason=_cq_reason
                        )
                        continue
                    elif _cq_action == "refused_local_only":
                        # AC4 (LP-0MVIKPCSG002B0NL) / LP-0MVSHXTLS000VMLE: the
                        # client pinned local and the admission guard refused a
                        # deferrable request. Unlike admission_reject, the request
                        # must NOT fall through to a remote provider — return
                        # the retryable 429 with X-Local-Route: refused now.
                        #
                        # Bounded deferral (LP-0MVUH9PL0005PW90 AC5/AC7): unless
                        # this session has already been told to retry
                        # ``local_deferral_max_refusals`` times — then the
                        # refusal becomes a promotion and the remote tiers serve
                        # it, which is the whole point of the budget.
                        if _deferral_escalation_applies(
                            request, model_config, config, _preference
                        ):
                            _record_attempt(
                                attempts,
                                provider=provider_name,
                                type=provider_type,
                                status="local_deferral_escalated",
                                reason=_cq_reason,
                            )
                            fallback_reason = _cq_reason or "fallback_after_queue"
                            prev_provider = provider_name
                            all_slot_exhaustion = False
                            _note_local_fallback_reason(
                                request, LOCAL_FALLBACK_DEFERRAL_EXHAUSTED
                            )
                            continue
                        _admission = getattr(
                            request, "_local_admission_decision", None
                        )
                        _note_local_fallback_reason(request, _cq_reason)
                        _refusal_attempt = {
                            "status": "local_admission_reject",
                            "reason": _cq_reason or "eta_exceeds_budget",
                            **_local_admission_evidence(_admission),
                        }
                        # The verdict and the preference named on the single
                        # refusal line come from the shared builder / the parsed
                        # intent (LP-0MVSMINPR006SWT6 AC1/AC4) — never re-derived
                        # on this branch. The dispatch context is threaded so
                        # the line names the session, provider and priority
                        # the refusal happened on (LP-0MVNTJQVB007QWEZ AC2).
                        return _build_local_only_refusal_response(
                            _refusal_attempt,
                            config,
                            preference=_preference,
                            context={
                                "session": _session_id or "unknown",
                                "provider": provider_name,
                                "priority": _priority,
                            },
                        )
                    else:  # fallback_policy — fast mode unchanged
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="local_concurrency_limit",
                            active=cur_local,
                            max=max_local,
                        )
                        fallback_reason = "local_concurrency_limit"
                        prev_provider = provider_name
                        all_slot_exhaustion = False
                        _note_local_fallback_reason(request, fallback_reason)
                        continue

                # Smart routing: skip local when cache is cold and request is large
                # (LP-0MRCSSBTM002NK3B). This avoids expensive full re-prefill of
                # large contexts when the slot cache is invalidated.
                # Smart routing: skip local when cache is cold and request is large
                # (LP-0MRP44W7I0085I6N). Uses cached_tokens ratio from the last
                # local response instead of inferred cache-cold state.
                _llama_model = provider_cfg.get("llama_model", "")
                # Clamp the WARM threshold to the actual per-slot context so
                # prompts that cannot fit the KV slot fall through to remote
                # BEFORE context exhaustion (LP-0MSAZXXDY005AWA1). COLD stays
                # as the economic new-token threshold so the (cold, warm] band
                # keeps the cached_ratio check reachable (LP-0MSI2M5BT004BCDP).
                _cold_threshold, _warm_threshold = _effective_large_context_thresholds(
                    config
                )
                # Per-entry context ceiling on a LOCAL entry
                # (LP-0MVF9N2QL001CDA7 AC7): ``max_context_tokens`` composes as
                # an ADDITIONAL hard cap on the existing warm threshold —
                # effective = ``min(existing, limit)`` — so it can only tighten
                # the local gate, never loosen it.
                _local_context_limit = _provider_context_limit(provider_cfg)
                if _local_context_limit > 0:
                    _warm_threshold = (
                        min(_warm_threshold, _local_context_limit)
                        if _warm_threshold > 0
                        else _local_context_limit
                    )
                # Resolve the native tokenizer + multiplier via the shared
                # helper (LP-0MSEQ71IF0003FRT): a named tokenizer (e.g.
                # ``tokenizer: qwen`` on the model entry) replaces the
                # tiktoken-vs-Qwen mismatch (~1.69x undercount,
                # LP-0MSAOQTJS000FFVM F2/F3) with exact counts and forces
                # the multiplier to 1.0; without a tokenizer, the server-
                # level / per-model token_estimate_multiplier still applies
                # (LP-0MSEGPO77005CYCQ F2). The estimate itself is shared per
                # cycle (_RoutingEstimateCache) with the per-entry ceiling.
                _estimated_tokens = await _routing_estimate.get()
                # Seed the routing ratio from the persisted local slot snapshot
                # (LP-0MVGD9YXH008O304): a session whose KV prefix is already on
                # disk is warm even though this process has no in-memory record
                # of it (fresh session, or any request after a proxy restart).
                # Fail-open: any problem keeps today's cached_ratio (cold).
                try:
                    from proxy.slot_cache_ratio import seed_cached_ratio

                    seed_cached_ratio(
                        config.get("server", config)
                        if isinstance(config, dict)
                        else {},
                        body_json,
                        _llama_model,
                        _session_id,
                        _estimated_tokens,
                        endpoint=_get_local_provider_endpoint(provider_cfg, config),
                    )
                except Exception:
                    logger.debug(
                        "slot snapshot ratio seeding failed", exc_info=True
                    )
                # Cross-session warmth (LP-0MWRWBPFV00339XP): llama-server's prompt
                # cache is global, so a fresh session whose prefix is already warm
                # for another session can be priced from that measured reuse instead
                # of as a cold prefill. Fail-open, read-only, and it can only RAISE
                # the ratio — a prediction is never lowered and never relabelled as a
                # measurement. Rollback: ``server.local_cross_session_warmth_enabled: 0``.
                try:
                    from proxy import warm_prefix as _warm_prefix

                    if _warm_prefix.enabled(
                        config.get("server", config) if isinstance(config, dict) else None
                    ):
                        _warm = _warm_prefix.lookup(
                            _llama_model,
                            body_json.get("messages")
                            if isinstance(body_json, dict)
                            else None,
                            _estimated_tokens,
                            server_config=(
                                config.get("server", config)
                                if isinstance(config, dict)
                                else None
                            ),
                        )
                        if _warm is not None:
                            logger.info(
                                "cross_session_warmth session=%s model=%s "
                                "measured_warmth=%.4f estimated_tokens=%d",
                                _session_id or "unknown",
                                _llama_model or "unknown",
                                _warm,
                                int(_estimated_tokens or 0),
                            )
                except Exception:
                    _warm = None
                # Hand the SAME credit to the gate (LP-0MXLSILDX006NBWU): pricing
                # and admission must never disagree about the same measurement.
                _cross_session_ratio = _warm if "_warm" in dir() else None
                # Compute once for reuse in logs and reason detection. The
                # expected-reuse credit (LP-0MVI2XOTY008Q4UV) makes the first
                # turn after a cold start non-zero when the prompt extends the
                # previous local prompt.
                _routing_cached_ratio = expected_cached_ratio(
                    _llama_model,
                    _session_id,
                    _estimated_tokens,
                    body_json.get("messages") if isinstance(body_json, dict) else None,
                    server_config=(
                        config.get("server", config) if isinstance(config, dict) else None
                    ),
                )
                try:
                    from proxy.router_helpers import _classify_cache_state

                    _routing_cache_state = _classify_cache_state(
                        _routing_cached_ratio,
                        _get_cached_ratio_source(_llama_model, _session_id),
                    )
                except Exception:
                    _routing_cache_state = "cold"
                # Apply the cross-session credit AFTER the per-session ratio is
                # computed, so it can only raise it and every downstream log keeps
                # showing the per-session value it always did.
                try:
                    if "_warm" in dir() and _warm is not None and _warm > _routing_cached_ratio:
                        _routing_cached_ratio = _warm
                except Exception:
                    pass
                _routing_new_tokens = int(
                    _estimated_tokens * (1 - _routing_cached_ratio)
                )
                # Ratio source (LP-0MWRWBPFV00339XP AC1): names the rung the
                # ratio came from so a warm admit is provable from the guard
                # log line itself.
                try:
                    if "_warm" in dir() and _warm is not None:
                        _routing_ratio_source = "measured_prefix"
                    elif float(_routing_cached_ratio or 0.0) > 0.0:
                        _routing_ratio_source = (
                            _get_cached_ratio_source(_llama_model, _session_id)
                            or "predicted"
                        )
                    else:
                        _routing_ratio_source = "cold"
                except Exception:
                    _routing_ratio_source = "unknown"
                logger.info(
                    "routing_check provider=%s model=%s "
                    "estimated_tokens=%d cold_threshold=%d warm_threshold=%d "
                    "new_tokens=%d cached_ratio=%.2f cache_state=%s "
                    "messages=%d session=%s "
                    "chain_hold_cycle=%d preference=%s cache_ratio_source=%s",
                    provider_name,
                    _llama_model or "unknown",
                    _estimated_tokens,
                    _cold_threshold,
                    _warm_threshold,
                    _routing_new_tokens,
                    _routing_cached_ratio,
                    _routing_cache_state,
                    len(body_json.get("messages", [])) if isinstance(body_json, dict) else -1,
                    _session_id or "unknown",
                    _get_chain_hold_cycle(request),
                    _preference,
                    _routing_ratio_source,
                )
                # Context-pressure compaction signal (LP-0MSDCLQ2W001LGWC):
                # KV reads scale linearly with context (20 KB/token at f16),
                # so sessions approaching the per-slot limit decode at a
                # fraction of their earlier speed. Warn so agents/operators
                # compact before decode degrades.
                if should_warn_context_pressure(_estimated_tokens, config):
                    _active_ctx = _get_active_local_ctx_size(config)
                    _per_slot = effective_per_slot_threshold(
                        _active_ctx,
                        _get_active_local_slots(config),
                    )
                    logger.warning(
                        "context_pressure session=%s estimated_tokens=%d "
                        "per_slot_ctx=%d ratio=%.2f >= %.2f; consider "
                        "compacting the session history to reduce local decode "
                        "cost (KV read scales with context)",
                        _session_id or "unknown",
                        _estimated_tokens,
                        _per_slot,
                        context_pressure_ratio(
                            _estimated_tokens,
                            _active_ctx,
                            _get_active_local_slots(config),
                        ),
                        _get_context_pressure_warn_ratio(config),
                    )
                # Resolve the priority-driven economic-bypass recovery flag
                # (AC3, LP-0MVDT94F0003VHUA): low priority recovers economic
                # bypasses locally (cheap semantics); high routes remote;
                # medium uses the merged base config flag (absent — false).
                _recover_economic = _economic_bypass_serves_local(config, _priority)
                _resident_min_ratio = _effective_resident_prefix_min_ratio(config)
                # The single unmeasured-cold rollback (LP-0MW81DJZ60049X5W),
                # resolved once next to the ratio it modifies; the compaction
                # re-check below reuses the same value.
                _unmeasured_cold_enabled = _unmeasured_residency_cold_enabled(
                    config
                )
                _session_tenants = _resolve_tenants(config)
                _tenancy_idle = _resolve_tenancy_idle(config)
                # Start the admission-overhead clock here, not inside the
                # ladder, because the acquisition happens in this scope
                # (LP-0MW959R5S009WDM8 AC4a): the reported figure is the cost
                # of the work candidate-first admission added. ``None`` when the
                # ladder is disabled — nothing is measured, nothing is
                # fabricated.
                _admission_overhead_clock = _admission_overhead_start(
                    _resident_min_ratio > 0.0
                )
                # Candidate-first admission (LP-0MW959PWL001WYSM): the candidate
                # is acquired **here**, at the admission decision point, and
                # its lifecycle is owned by this branch's lease — kept when the
                # request goes local, released with the refusing reason on every
                # refusal (including the ETA-guard refusal below) and on any
                # exception on the way out, so an acquired-but-refused candidate
                # never lingers as fabricated occupancy (AC2a–AC2e). The single
                # attempt is ``own_candidate=False`` for the ladder: a second,
                # hidden acquisition behind the lease's back could never be
                # released by it.
                if _resident_min_ratio > 0.0:
                    _candidate_lease = _AdmissionCandidateLease(
                        _acquire_admission_candidate(
                            _session_id,
                            endpoint=local_endpoint,
                            server_config=_server_section(config),
                        )
                    )
                # Price the body the dispatcher will send, not the client
                # conversation (LP-0MXI6I6WP007C1XD): a returning session
                # forwards only its delta, so pricing the conversation asked a
                # question that body can never answer.
                _dispatch_estimate = await _projected_dispatch_tokens(
                    request, body_json, _estimated_tokens
                )
                _skip_local, _skip_reason = _should_skip_local(
                    _llama_model,
                    _session_id,
                    body_json,
                    _cold_threshold,
                    estimated_tokens=_estimated_tokens,
                    warm_cache_threshold=_warm_threshold,
                    economic_bypass_serves_local=_recover_economic,
                    resident_prefix_min_ratio=_resident_min_ratio,
                    unmeasured_cold_enabled=_unmeasured_cold_enabled,
                    endpoint=local_endpoint,
                    session_tenants=_session_tenants,
                    tenancy_idle_seconds=_tenancy_idle,
                    server_config=_server_section(config),
                    candidate_slot=_candidate_lease.candidate,
                    own_candidate=False,
                    overhead_start=_admission_overhead_clock,
                    dispatch_estimated_tokens=_dispatch_estimate,
                    routing_cached_ratio=_routing_cached_ratio,
                    cross_session_ratio=_cross_session_ratio,
                )
                # LP-0MVODJ3P6000AIUM: initialised here so the admission-evidence
                # stamp below can consult the idle-admit verdict even on the
                # direct-admit path (where this block does not run).
                _idle_admit = None
                # Idle-aware local admission (LP-0MVGD9Z8Z0055Y5J): spend
                # obviously idle GPU capacity instead of paying for a remote
                # call. Only the ECONOMIC misses are overridable — the physical
                # ``context_too_large`` cap still applies (the request cannot
                # fit the KV slot), while a residency-gate denial is overridable
                # because an idle GPU has nothing to evict
                # (``IDLE_OVERRIDABLE_SKIP_REASONS``).
                if _skip_local and _skip_reason in IDLE_OVERRIDABLE_SKIP_REASONS:
                    _idle_admit = _evaluate_idle_admission_override(
                        config,
                        provider_cfg,
                        _estimated_tokens,
                        _routing_cached_ratio,
                        _session_id,
                        routing_new_tokens=_routing_new_tokens,
                        cross_session_ratio=_cross_session_ratio,
                    )
                    if _idle_admit is not None and not _idle_admit.get(
                        "admitted", True
                    ):
                        # Idle capacity is available but the shared cold-prefill
                        # budget refused the dispatch (LP-0MVN4LBZ500281Z7
                        # AC3c/AC7): keep skipping local and log the refusal so
                        # it is attributable, not silently mistaken for an idle
                        # block.
                        logger.info(
                            "routing_idle_admit_refused provider=%s model=%s "
                            "reason=%s idle_seconds=%.1f "
                            "threshold_seconds=%.1f estimated_tokens=%d "
                            "new_tokens=%d cached_ratio=%.2f cache_state=%s "
                            "session=%s",
                            provider_name,
                            _llama_model or "unknown",
                            _idle_admit.get("guard_reason")
                            or "prefill_budget_exceeded",
                            _idle_admit["idle_seconds"],
                            _idle_admit["threshold_seconds"],
                            _estimated_tokens,
                            _routing_new_tokens,
                            _routing_cached_ratio,
                            _routing_cache_state,
                            _session_id or "unknown",
                        )
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="idle_admit_refused",
                            reason=_idle_admit.get("guard_reason")
                            or "prefill_budget_exceeded",
                            estimated_tokens=_estimated_tokens,
                            idle_seconds=round(_idle_admit["idle_seconds"], 1),
                            threshold_seconds=_idle_admit["threshold_seconds"],
                        )
                        _idle_admit = None
                    if _idle_admit is not None:
                        logger.info(
                            "routing_idle_admit provider=%s model=%s "
                            "reason=%s idle_seconds=%.1f threshold_seconds=%.1f "
                            "estimated_tokens=%d new_tokens=%d cached_ratio=%.2f "
                            "cache_state=%s session=%s",
                            provider_name,
                            _llama_model or "unknown",
                            _idle_admit["reason"],
                            _idle_admit["idle_seconds"],
                            _idle_admit["threshold_seconds"],
                            _estimated_tokens,
                            _routing_new_tokens,
                            _routing_cached_ratio,
                            _routing_cache_state,
                            _session_id or "unknown",
                        )
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="idle_admit",
                            reason=_idle_admit["reason"],
                            estimated_tokens=_estimated_tokens,
                            idle_seconds=round(_idle_admit["idle_seconds"], 1),
                            threshold_seconds=_idle_admit["threshold_seconds"],
                        )
                        _skip_local = False
                        _skip_reason = None
                # Capacity-based admission (LP-0MVGDUVS6003T2IX): admit the
                # economic band locally while the projected slot-seconds of
                # admissions stay inside a share of MEASURED idle slot time.
                # The physical ``context_too_large`` cap is never overridden.
                # Default-off: the rollback switch is
                # ``local_capacity_admission_enabled``.
                if _skip_local and _skip_reason == "large_context_bypass":
                    try:
                        from proxy.capacity_admission import (
                            evaluate_capacity_admission,
                        )

                        _capacity_admit = evaluate_capacity_admission(
                            config,
                            _llama_model,
                            _estimated_tokens,
                            _routing_cached_ratio,
                        )
                    except Exception:
                        _capacity_admit = None
                    if _capacity_admit is not None:
                        # Stamp the admission on the request so the dispatch
                        # guard's flat cold-prefill cap cannot override a
                        # verdict this gate already priced against measured
                        # idle slot-time and the prefill deadline
                        # (LP-0MVXWQQ20002HAX4: without this the two gates
                        # contradicted each other and the capacity gate could
                        # never admit anything).
                        try:
                            setattr(
                                request,
                                LOCAL_CAPACITY_ADMISSION_ATTR,
                                dict(_capacity_admit),
                            )
                        except Exception:
                            pass
                        logger.info(
                            "routing_capacity_admit provider=%s model=%s "
                            "reason=%s projected_s=%.1f prefill_s=%.1f "
                            "admitted_s=%.1f budget_s=%.1f idle_s=%.1f "
                            "budget_ratio=%.2f horizon_s=%.0f "
                            "deadline_s=%.1f deadline_budget_s=%.1f "
                            "estimated_tokens=%d cached_ratio=%.2f "
                            "cache_state=%s warm_threshold=%d session=%s",
                            provider_name,
                            _llama_model or "unknown",
                            _capacity_admit["reason"],
                            _capacity_admit["projected_seconds"],
                            _capacity_admit.get("prefill_seconds", 0.0),
                            _capacity_admit["admitted_seconds"],
                            _capacity_admit["budget_seconds"],
                            _capacity_admit["idle_seconds"],
                            _capacity_admit["budget_ratio"],
                            _capacity_admit["horizon_seconds"],
                            _capacity_admit.get("deadline_seconds", 0.0),
                            _capacity_admit.get("deadline_budget_seconds", 0.0),
                            _estimated_tokens,
                            _routing_cached_ratio,
                            _routing_cache_state,
                            _warm_threshold,
                            _session_id or "unknown",
                        )
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="capacity_admit",
                            reason=_capacity_admit["reason"],
                            estimated_tokens=_estimated_tokens,
                            projected_seconds=round(
                                _capacity_admit["projected_seconds"], 1
                            ),
                            budget_seconds=round(
                                _capacity_admit["budget_seconds"], 1
                            ),
                        )
                        _skip_local = False
                        _skip_reason = None

                # Last-resort rung (LP-0MVWAMY8M001KE4W): the FINAL rung of the
                # ladder, after every existing gate. When no remote provider
                # could serve this request now AND the GPU has been idle for
                # ``local_last_resort_idle_seconds``, serve it locally with a
                # size-appropriate deadline instead of answering the retryable
                # ``All providers exhausted`` 503. Narrow by construction (warm
                # cap, measured-empty remote chain, provably idle GPU), and
                # absent entirely when the knob is 0.
                if _skip_local:
                    _last_resort = _evaluate_last_resort_admission(
                        config,
                        provider_cfg,
                        model_config,
                        request,
                        _estimated_tokens,
                        _routing_cached_ratio,
                    )
                    if _last_resort is not None:
                        # Stamp the accepted admission so the dispatch-time
                        # prefill-ETA guard stays inert (this rung priced the
                        # dispatch against an idle GPU) and the router uses the
                        # rung's deadline instead of the normal one.
                        try:
                            setattr(
                                request,
                                LOCAL_LAST_RESORT_ATTR,
                                dict(_last_resort),
                            )
                        except Exception:
                            pass
                        _log_last_resort_admit(
                            _last_resort,
                            provider_name,
                            _llama_model,
                            _session_id,
                        )
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="last_resort_admit",
                            reason=_last_resort["reason"],
                            estimated_tokens=_last_resort["estimated_tokens"],
                            new_tokens=_last_resort["new_tokens"],
                            idle_seconds=round(_last_resort["idle_seconds"], 1),
                            threshold_seconds=_last_resort["threshold_seconds"],
                            deadline_seconds=_last_resort["deadline_s"],
                            remote_exhausted=True,
                        )
                        _skip_local = False
                        _skip_reason = None

                if _skip_local:
                    # Every override above had its chance to re-admit; the
                    # verdict is final, so the candidate acquired for this
                    # admission is released with the refusing reason
                    # (LP-0MW959PWL001WYSM AC2b/AC2c). The lease's ``finally``
                    # safety net covers the exits below (compaction rescue keep
                    # path, ETA-guard refusal, exceptions) without a second
                    # release.
                    _candidate_lease.note_refusal(_skip_reason)
                    logger.info(
                        "routing_skip_local provider=%s model=%s "
                        "estimated_tokens=%d cold_threshold=%d warm_threshold=%d "
                        "new_tokens=%d cached_ratio=%.2f cache_state=%s "
                        "preference=%s "
                        "reason=%s → skipping local, routing to next remote provider "
                        "session=%s chain_hold_cycle=%d%s",
                        provider_name,
                        _llama_model or "unknown",
                        _estimated_tokens,
                        _cold_threshold,
                        _warm_threshold,
                        _routing_new_tokens,
                        _routing_cached_ratio,
                        _routing_cache_state,
                        _preference,
                        _skip_reason,
                        _session_id or "unknown",
                        _get_chain_hold_cycle(request),
                        turn_field(),
                    )
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="cached_tokens_skip",
                        estimated_tokens=_estimated_tokens,
                        cold_threshold=_cold_threshold,
                        warm_threshold=_warm_threshold,
                        new_tokens=_routing_new_tokens,
                        cached_ratio=_routing_cached_ratio,
                        cache_state=_routing_cache_state,
                        reason=_skip_reason,
                    )
                    fallback_reason = _skip_reason
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    _note_local_fallback_reason(request, _skip_reason)
                    # Token evidence for a size-driven skip (AC5): the refusal
                    # names how far over the flat cold-prefill cap the prompt
                    # was, so the client can compact instead of retrying.
                    _note_local_token_evidence(
                        request,
                        estimated_tokens=_estimated_tokens,
                        new_tokens=_routing_new_tokens,
                        budget_tokens=_cold_prefill_budget_tokens(config),
                    )

                    # Server-side compaction rescue (LP-0MU5ARWSP001BYYB).
                    # The bypass used to ``continue`` here, before any session
                    # handling, so oversized sessions were never evaluated for
                    # compaction. Always evaluate now; a successful compaction
                    # may bring the session back under the local thresholds.
                    _bypass_compaction = await _evaluate_compaction_for_bypass(
                        config, provider_name, body_json, _session_id,
                    )
                    _rescued_local = False
                    if _bypass_compaction["applied"]:
                        # Re-run local eligibility against the compacted size so
                        # a session bypassed purely for size can return to
                        # local on this same request (AC2). ``recompute()`` also
                        # refreshes the per-cycle cache for any later entry.
                        _compacted_tokens = await _routing_estimate.recompute()
                        _skip_after, _skip_after_reason = _should_skip_local(
                            _llama_model,
                            _session_id,
                            body_json,
                            _cold_threshold,
                            estimated_tokens=_compacted_tokens,
                            warm_cache_threshold=_warm_threshold,
                            economic_bypass_serves_local=_recover_economic,
                            resident_prefix_min_ratio=_resident_min_ratio,
                            unmeasured_cold_enabled=_unmeasured_cold_enabled,
                            endpoint=local_endpoint,
                            session_tenants=_session_tenants,
                            tenancy_idle_seconds=_tenancy_idle,
                            server_config=_server_section(config),
                            candidate_slot=_candidate_lease.candidate,
                            own_candidate=False,
                            # This re-check re-uses the lease's candidate, so
                            # nothing is acquired here: a fresh clock measures
                            # the residency resolution it actually pays for
                            # (LP-0MW959R5S009WDM8 AC4a).
                            overhead_start=_admission_overhead_start(
                                _resident_min_ratio > 0.0
                            ),
                            dispatch_estimated_tokens=_dispatch_estimate,
                            routing_cached_ratio=_routing_cached_ratio,
                            cross_session_ratio=_cross_session_ratio,
                        )
                        if _skip_after:
                            logger.info(
                                "routing_compaction_still_oversized provider=%s "
                                "model=%s est_before=%d est_after=%d "
                                "reason=%s session=%s",
                                provider_name,
                                _llama_model or "unknown",
                                _bypass_compaction["estimated_before"],
                                _bypass_compaction["estimated_after"],
                                _skip_after_reason,
                                _session_id or "unknown",
                            )
                        else:
                            logger.info(
                                "routing_compaction_local_redispatch provider=%s "
                                "model=%s est_before=%d est_after=%d "
                                "skip_reason=%s session=%s",
                                provider_name,
                                _llama_model or "unknown",
                                _bypass_compaction["estimated_before"],
                                _bypass_compaction["estimated_after"],
                                _skip_reason,
                                _session_id or "unknown",
                            )
                            _record_attempt(
                                attempts,
                                provider=provider_name,
                                type=provider_type,
                                status="compaction_local_redispatch",
                                estimated_tokens=_compacted_tokens,
                                reason="compaction_reenabled_local",
                            )
                            # Refresh the cached body so the ordinary local
                            # dispatch below forwards the compacted history.
                            # Its own session handling re-evaluates compaction,
                            # but the compacted history is below the trigger so
                            # that evaluation is a cheap no-op — no second
                            # summarisation and only one local dispatch.
                            _refresh_request_body(
                                request, body_json, provider_name, _session_id,
                            )
                            _rescued_local = True
                    else:
                        logger.info(
                            "compaction_bypass_eval provider=%s model=%s "
                            "evaluated=%s action=%s reason=%s est_before=%d "
                            "est_after=%d session=%s chain_hold_cycle=%d",
                            provider_name,
                            _llama_model or "unknown",
                            _bypass_compaction["evaluated"],
                            _bypass_compaction["action"],
                            _bypass_compaction.get("reason"),
                            _bypass_compaction["estimated_before"],
                            _bypass_compaction["estimated_after"],
                            _session_id or "unknown",
                            _get_chain_hold_cycle(request),
                        )
                    if not _rescued_local:
                        # No rescue — preserve the original bypass behaviour
                        # and continue to the next (remote) provider.
                        continue
                    # Rescued: fall through to the ordinary local dispatch
                    # below with the compacted body.

                # Cheap-mode economic-bypass recovery: log when a request
                # that would have been cold-cache-bypassed proceeds to local
                # (LP-0MU5A4QBR003YJM0).  The `_recover_economic` /
                # `_cold_threshold` variables are available from the scope
                # above.
                if (
                    _recover_economic
                    and _cold_threshold > 0
                    and _routing_new_tokens > _cold_threshold
                ):
                    logger.info(
                        "routing_economic_bypass_local provider=%s model=%s "
                        "estimated_tokens=%d cold_threshold=%d warm_threshold=%d "
                        "new_tokens=%d cached_ratio=%.2f cache_state=%s session=%s",
                        provider_name,
                        _llama_model or "unknown",
                        _estimated_tokens,
                        _cold_threshold,
                        _warm_threshold,
                        _routing_new_tokens,
                        _routing_cached_ratio,
                        _routing_cache_state,
                        _session_id or "unknown",
                    )
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="economic_bypass_local_serve",
                        estimated_tokens=_estimated_tokens,
                        cold_threshold=_cold_threshold,
                        warm_threshold=_warm_threshold,
                        new_tokens=_routing_new_tokens,
                        cached_ratio=_routing_cached_ratio,
                        reason="economic_bypass_local_serve",
                    )

                # Prefill-gate wait accounting (LP-0MVGDUUV3001XFRJ AC4): how
                # long this request waited specifically for the prefill gate.
                # ``_local_queue_saturation`` is stamped by
                # ``_maybe_queue_for_local_slot`` before the wait and
                # ``_contention_queue_wait_seconds`` records the measured wait,
                # so both are read here (0.0 when the request was never
                # prefill-gated).
                _prefill_gate_wait_ms = 0.0
                try:
                    if (
                        getattr(request, "_local_queue_saturation", None)
                        == "prefill"
                    ):
                        _prefill_gate_wait_ms = max(
                            0.0,
                            float(
                                getattr(
                                    request,
                                    "_contention_queue_wait_seconds",
                                    0.0,
                                )
                                or 0.0
                            ),
                        ) * 1000.0
                except Exception:
                    _prefill_gate_wait_ms = 0.0
                try:
                    logger.info(
                        "prefill_gate_wait_ms=%.1f saturation=%s session=%s "
                        "model=%s provider=%s",
                        _prefill_gate_wait_ms,
                        getattr(request, "_local_queue_saturation", None) or "none",
                        _session_id or "unknown",
                        _llama_model or "unknown",
                        provider_name,
                    )
                except Exception:
                    pass

                # Prefill-ETA guard on the DIRECT (free-slot) dispatch path
                # (LP-0MVIQ0F8T002FS42). The queue-entry guard only runs when
                # every local slot is busy; without this a request that finds a
                # free slot starts a 40-80k-token prefill that cannot finish
                # inside the caller's wait budget and is abandoned (baseline: 48
                # of 606 local dispatches had a first byte after >120 s). Same
                # estimator, same single budget source
                # (``contention_queue_max_wait_seconds``) — this is the same
                # decision applied one step earlier. Inert (``None``) when the
                # bucket is uncalibrated, so cold start behaves exactly as
                # today.
                _direct_admission = await _prefill_admission_guard(
                    config,
                    provider_cfg,
                    _estimated_tokens,
                    _session_id,
                    priority=_priority,
                    messages=(
                        body_json.get("messages")
                        if isinstance(body_json, dict)
                        else None
                    ),
                    max_local=max_local,
                    endpoint=local_endpoint,
                    reason_label="eta_exceeds_budget_direct",
                    free_slot=True,
                    capacity_admitted=bool(
                        getattr(request, LOCAL_CAPACITY_ADMISSION_ATTR, None)
                    ),
                    last_resort_admitted=bool(
                        getattr(request, LOCAL_LAST_RESORT_ATTR, None)
                    ),
                    # Gate -> guard handoff (LP-0MXUAJRHO005ROMN): the same
                    # ratio/new_tokens/cross-session warmth the routing gate
                    # logged, so the guard cannot price a warm prompt cold.
                    routing_cached_ratio=_routing_cached_ratio,
                    routing_new_tokens=_routing_new_tokens,
                    cross_session_ratio=_cross_session_ratio,
                )
                if _direct_admission is not None and not _direct_admission.admit:
                    # Deadline refusal (LP-0MVKUKEU80022C3U) keeps its own
                    # reason so the diagnostic says *why* local was refused.
                    # The cold-prefill budget and its deadline-relative sibling
                    # keep their own reasons too (LP-0MVNTT4X8009IO2X AC1): the
                    # retry contract is reason-driven, so relabelling the
                    # refusal as an ETA miss would advertise a timer for a
                    # prompt that waiting cannot heal.
                    if str(_direct_admission.reason).startswith(
                        (
                            "prefill_eta_exceeds_deadline",
                            "prefill_eta_exceeds_safety_budget",
                            "prefill_budget_exceeded",
                            "prefill_eta_exceeds_capacity",
                        )
                    ):
                        _direct_reason = str(_direct_admission.reason)
                    else:
                        _direct_reason = "eta_exceeds_budget_direct"
                    # Record the refusing reason for the candidate release: the
                    # ETA/capacity guard is the last admission refusal before
                    # the dispatch, so it must name its reason on the
                    # ``candidate_released`` line like every ladder rung
                    # (LP-0MW959PWL001WYSM AC2b/AC2c).
                    _candidate_lease.note_refusal(_direct_reason)
                    try:
                        setattr(request, "_local_admission_decision", _direct_admission)
                    except Exception:
                        pass
                    # The guard helper already emitted the single
                    # ``local_admission_guard ... reason=<governing reason>``
                    # line: ``eta_exceeds_budget_direct`` only when the
                    # free-slot ETA/budget bound is the cause, otherwise the
                    # deadline / safety-budget / cold-budget reason above. The
                    # log and the attempt recorded here therefore cannot
                    # disagree. Record the attempt so the fallback provider and
                    # the diagnostics carry it too (AC4).
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="local_admission_reject",
                        reason=_direct_reason,
                        **_local_admission_evidence(_direct_admission),
                    )
                    # Explicit client intent (LP-0MVIKPCSG002B0NL AC4 / pin
                    # slice LP-0MVSLZY470051ZB2 AC1/AC2): the single pin
                    # predicate. A pin-local client (``local-preferred`` or
                    # its normalized ``local-only`` alias) with a
                    # ``deferrable`` capacity verdict must never be moved
                    # remote — the caller turns the decision into the
                    # retryable 429. A ``too_large`` verdict (e.g.
                    # ``prefill_budget_exceeded``) declines the pin and keeps
                    # the direct-guard fall-through to the next provider.
                    if _local_preference_pins_local(request, _preference):
                        # Bounded deferral (LP-0MVUH9PL0005PW90 AC5): a session
                        # that has spent its retryable-refusal budget is not
                        # refused a fourth time — it falls through to the next
                        # provider, visibly (token stamped by the helper).
                        if _deferral_escalation_applies(
                            request, model_config, config, _preference
                        ):
                            # The hop line keeps naming the *exit* (why local
                            # was not used); the escalation token travels on
                            # the request header, the escalation line and the
                            # outcome line, so it is reported exactly once
                            # (LP-0MVUH9PL0005PW90 AC6).
                            fallback_reason = "local_admission_guard"
                            prev_provider = provider_name
                            all_slot_exhaustion = False
                            _note_local_fallback_reason(
                                request, LOCAL_FALLBACK_DEFERRAL_EXHAUSTED
                            )
                            continue
                        fallback_reason = "local_admission_guard"
                        prev_provider = provider_name
                        all_slot_exhaustion = False
                        _note_local_fallback_reason(
                            request, fallback_reason, governing_reason=_direct_reason
                        )
                        # A local-only refusal is a *capacity/intent* outcome,
                        # not chain exhaustion (LP-0MVNTJJGX00375VQ AC1/AC2):
                        # the request never consulted the rest of the chain, so
                        # ``All providers exhausted`` is false whenever a
                        # remote provider is available — and it made clients
                        # treat a recoverable refusal as terminal.
                        #
                        # Both pin-local refusal paths therefore share the one
                        # refusal builder (the queue/lease ``refused_only``
                        # branches above). It also emits the single
                        # ``local_only_refused`` line, naming ``_direct_reason``
                        # with the parsed intent, the capacity verdict and — via
                        # ``context`` — the dispatch context, so this branch
                        # emits no line of its own and never claims it routed
                        # onwards (LP-0MVNTJQVB007QWEZ AC1/AC2). The exhaustion
                        # builder keeps its admission-refusal variant for the
                        # genuinely exhausted chain a ``remote-ok`` request
                        # reaches after the guard refused it.
                        return _build_local_only_refusal_response(
                            {
                                "status": "local_admission_reject",
                                "reason": _direct_reason,
                                **_local_admission_evidence(_direct_admission),
                            },
                            config,
                            preference=_preference,
                            context={
                                "session": _session_id or "unknown",
                                "provider": provider_name,
                                "priority": _priority,
                            },
                        )
                    # AC2 (LP-0MW0KZR7A003UFQK): an ETA-bound refusal only
                    # justifies moving the request remote when a remote
                    # provider can actually take it. When the remote chain
                    # cannot serve, the request is ADMITTED locally and waits
                    # for its own prefill instead of being bounced onto a dead
                    # chain and reported exhausted.
                    #
                    # Only the ETA bound is overridable: the request-property
                    # refusals (``prefill_budget_exceeded``,
                    # ``context_too_large`` and the deadline/safety-budget
                    # reasons) say this prompt cannot be served locally at all,
                    # so admitting it would burn a dispatch that can only fail.
                    # They keep their own reasons and keep refusing.
                    _remote_capacity_checked = False
                    _remote_capacity = True
                    # The override is about *where to send* a request, so it
                    # only applies when the chain actually offers a remote
                    # destination. A local-only model has nothing to bounce to:
                    # its ETA bound is the only honest answer to a caller whose
                    # budget cannot cover the prefill, and admitting it would
                    # blow through that budget silently
                    # (``test_exhausted_chain_keeps_the_exhaustion_prose``).
                    _chain_has_remote = any(
                        isinstance(p, dict) and p.get("type", "remote") == "remote"
                        for p in (model_config.get("providers") or [])
                    )
                    if (
                        _direct_reason == "eta_exceeds_budget_direct"
                        and _chain_has_remote
                    ):
                        _remote_capacity_checked = True
                        _remote_capacity = _remote_chain_has_capacity(
                            request,
                            model_config,
                            config,
                            exclude_name=provider_name,
                        )
                    if _remote_capacity_checked and not _remote_capacity:
                        try:
                            logger.info(
                                "local_admission_guard_local_wait "
                                "provider=%s model=%s session=%s preference=%s "
                                "reason=%s free_slot=true → remote chain has no "
                                "capacity; admitting locally and waiting for "
                                "the prefill",
                                provider_name,
                                _llama_model or "unknown",
                                _session_id or "unknown",
                                _preference,
                                _direct_reason,
                            )
                        except Exception:
                            pass
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="local_admission_override",
                            reason=_direct_reason,
                            **_local_admission_evidence(_direct_admission),
                        )
                        # Deliberately do NOT note a local fallback reason: the
                        # request is not falling back, it is being served here.
                    else:
                        # Only reached on a REAL fall-through: the next provider
                        # will be tried, so the line may say so
                        # (LP-0MVNTJQVB007QWEZ AC1 — it used to be emitted
                        # before the pin-local branch above, claiming routing
                        # that never happened).
                        try:
                            logger.info(
                                "local_admission_guard_direct_fallback "
                                "provider=%s model=%s session=%s preference=%s "
                                "reason=%s free_slot=true → routing to next provider",
                                provider_name,
                                _llama_model or "unknown",
                                _session_id or "unknown",
                                _preference,
                                _direct_reason,
                            )
                        except Exception:
                            pass
                        fallback_reason = "local_admission_guard"
                        prev_provider = provider_name
                        all_slot_exhaustion = False
                        _note_local_fallback_reason(
                            request, fallback_reason, governing_reason=_direct_reason
                        )
                        continue

                # LP-0MVODJ3P6000AIUM AC1: stamp the admission-time pricing
                # snapshot (the numbers the decision above actually used) ONCE,
                # immediately before the first local dispatch, so every
                # dispatch-record creation path — including the slot-retry
                # re-dispatches below, which reuse this request — inherits the
                # same verbatim values. The ETA comes from the most
                # authoritative decision in scope: the direct free-slot guard,
                # else the idle-admit budget verdict (which now carries its
                # decision on the admit path), else the verified-idle reuse
                # verdict (LP-0MXB3EO7T0073POF: the ETA the guard actually
                # costed is threaded, never re-priced). Best-effort; never
                # throws.
                _admission_snapshot_decision = None
                for _snapshot_candidate in (
                    _direct_admission,
                    (_idle_admit or {}).get("guard_decision"),
                    _idle_lease_reuse_decision,
                ):
                    if (
                        _snapshot_candidate is not None
                        and getattr(
                            _snapshot_candidate, "eta_prefill_seconds", None
                        )
                        is not None
                    ):
                        _admission_snapshot_decision = _snapshot_candidate
                        break
                # Co-residency snapshot (LP-0MVS9Y76R004B5M8): the admission-
                # time occupancy, taken from the same governing decision so the
                # contended tag on the future calibration sample matches the
                # gate state that priced the admission (never re-queried at
                # stamp time). Missing decision -> None markers, and the router
                # falls back to its first-byte-time live check.
                try:
                    _snapshot_busy = getattr(
                        _admission_snapshot_decision, "busy_slots", None
                    ) if _admission_snapshot_decision is not None else None
                    _snapshot_in_flight = getattr(
                        _admission_snapshot_decision, "in_flight_prefills", None
                    ) if _admission_snapshot_decision is not None else None
                except Exception:
                    _snapshot_busy, _snapshot_in_flight = None, None
                # Stamped-evidence basis (LP-0MWRQ6LSV009DVP4 AC2): when the
                # governing decision priced from a MEASURED resident prefix,
                # stamp that measured ratio and its new-token count, so
                # ``prefill_eta_accuracy`` scores the figure the guard actually
                # enforced rather than the routing-time prediction. Every other
                # case (prediction, ``session_slot``, stale view, the
                # ``predicted`` rollback) keeps the routing values
                # byte-for-byte.
                _stamp_cached_ratio, _stamp_new_tokens = _stamp_pricing_for_decision(
                    _admission_snapshot_decision,
                    _routing_cached_ratio,
                    _routing_new_tokens,
                    _estimated_tokens,
                )
                try:
                    _stamp_local_admission_evidence(
                        request,
                        estimated_tokens=_estimated_tokens,
                        cached_ratio=_stamp_cached_ratio,
                        new_tokens=_stamp_new_tokens,
                        decision=_admission_snapshot_decision,
                        model_name=_llama_model or provider_name,
                        busy_slots=_snapshot_busy,
                        in_flight_prefills=_snapshot_in_flight,
                        # LP-0MW959RRO008AAH9 AC10a: the candidate slot this
                        # admission was measured against, so the dispatch record
                        # carries the association key.
                        slot_id=getattr(_candidate_lease.candidate, "slot_id", None),
                    )
                except Exception:
                    pass

                # The admission is now certain to dispatch locally: the
                # candidate is handed to the existing slot bookkeeping unchanged
                # — no second assignment and no release (LP-0MW959PWL001WYSM
                # AC2d). Every exit before this point has already released it
                # through the lease's ``finally``.
                _candidate_lease.keep()
                response = await _dispatch_local(ptr_local, request, path, local_endpoint)

                # LP-0MTBOX45O005LD1S AC2: the cheap-mode compaction gate
                # (429) is TERMINAL.  Without this, the local-4xx branch
                # below would ``continue`` to the next provider → a silent
                # remote fallback for a request the gate exists to reject.
                if _is_compaction_gate_response(response):
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="compaction_gate",
                        status_code=int(getattr(response, "status_code", 0) or 0),
                    )
                    return response

            else:
                # Per-entry context ceiling (LP-0MVF9N2QL001CDA7 AC2/AC5/AC6):
                # same gate as the remote-only cycle — an over-limit entry is
                # skipped BEFORE the budget gate and dispatch, records no
                # failure-side state, and the chain proceeds to the next
                # eligible provider. The routing estimate is the shared
                # per-cycle one, so a local probe above already paid for it.
                _entry_limit = _provider_context_limit(provider_cfg)
                if _entry_limit > 0:
                    _entry_estimate = await _routing_estimate.get()
                    _context_skip, _context_limit = _should_skip_provider_context(
                        provider_cfg, _entry_estimate,
                    )
                    if _context_skip:
                        _record_provider_context_skip(
                            attempts, provider_name, provider_type,
                            _entry_estimate, _context_limit, _session_id,
                            preference=_preference,
                        )
                        fallback_reason = "provider_context_exceeded"
                        prev_provider = provider_name
                        all_slot_exhaustion = False
                        continue

                # Capacity-aware request budget for free-tier style entries
                # (LP-0MVDQ1GMO00801PL). See _proxy_with_remote_fallback_cycle:
                # new sessions pass straight through, in-progress sessions wait
                # a bounded time for the window to reset.
                _budget = await acquire_provider_budget(
                    provider_cfg, config, _session_id, request,
                    model_config=model_config,
                )
                if not _budget.allowed:
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type="remote",
                        status="provider_budget_exhausted",
                        status_code=429,
                        reason=_budget.reason,
                        limit_rpm=_budget.limit_rpm,
                        effective_limit=_budget.effective_limit,
                        reserve_slots=_budget.reserve_slots,
                        remaining=_budget.remaining,
                        elapsed_wait_seconds=round(_budget.waited_seconds, 3),
                        **_budget_diagnostics(_budget),
                    )
                    fallback_reason = "provider_budget_exhausted"
                    _budget_evidence = _fallback_budget_evidence(_budget)
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    continue
                if _budget.waited:
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type="remote",
                        status="provider_budget_exhausted_waited",
                        reason=_budget.reason,
                        limit_rpm=_budget.limit_rpm,
                        effective_limit=_budget.effective_limit,
                        reserve_slots=_budget.reserve_slots,
                        remaining=_budget.remaining,
                        elapsed_wait_seconds=round(_budget.waited_seconds, 3),
                        **_budget_diagnostics(_budget),
                    )

                # Local→remote boundary compaction (LP-0MVTDUBR00038ZRL): same
                # hook as the remote-only cycle, at the mixed chain's remote
                # dispatch point.
                await _evaluate_boundary_compaction_for_remote(
                    request,
                    provider_name,
                    provider_cfg,
                    body_json,
                    _session_id,
                    config,
                )

                response = await ptr_remote(request, path, provider_cfg)
                _maybe_record_provider_affinity(
                    provider_cfg, _session_id, response, config,
                    model_config=model_config,
                )

            # Pre-flight remote streaming responses: detect a pre-content
            # finish_reason: error / empty / stream-exception so the fallback
            # chain re-routes to the next provider instead of surfacing a
            # bare error to the client (LP-0MSETOTWY000SU0Z, Recommendation 1).
            if provider_type == "remote" and _has_next_provider(
                model_config, attempted_provider_names, attempted_domains,
                config=config,
            ):
                try:
                    response = await _preflight_streaming_response(
                        response, request, provider_name
                    )
                except StreamingPreContentError as exc:
                    mark_provider_unavailable(provider_name, cooldown_seconds)
                    # Sibling-fallback circuit breaker (LP-0MTPMF03P0046MFG):
                    # a pre-content stream error (empty_response / finish_reason:
                    # error with zero content) counts toward the consecutive-
                    # failure streak so the provider gets an extended cooldown
                    # after the threshold and the retry cycle skips to a sibling.
                    _record_sibling_failure(
                        provider_name, config, provider_cfg.get("provider"),
                        domain_key=_failure_domain_key(provider_cfg)
                    )
                    attempted_domains.add(_failure_domain_key(provider_cfg))
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="stream_error",
                        error=exc.reason,
                    )
                    fallback_reason = exc.reason
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    continue
                except StreamingRecoverableAfterReasoningError as exc:
                    # Mid-stream re-route (LP-0MSF1PUM90099ZSW): reasoning was
                    # delivered but no final content / no tool_calls, so the
                    # client has not committed to an answer. Re-route the SAME
                    # request to the next provider; the buffered intermediate
                    # output is discarded (never reaches the client).
                    mark_provider_unavailable(provider_name, cooldown_seconds)
                    # Sibling-fallback circuit breaker (LP-0MTPMF03P0046MFG):
                    # reasoning was delivered but the provider stalled before
                    # usable final content; repeated stalls on the same provider
                    # count toward the streak so it is skipped for a sibling
                    # after the threshold.
                    _record_sibling_failure(
                        provider_name, config, provider_cfg.get("provider"),
                        domain_key=_failure_domain_key(provider_cfg)
                    )
                    # Same-gateway exclusion (LP-0MSG45I8Q0020N1F): the stalled
                    # entry's failure domain is skipped for the rest of this
                    # request so the re-route hops straight to a different
                    # gateway instead of retrying via another API-key sibling.
                    attempted_domains.add(_failure_domain_key(provider_cfg))
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="stream_reroute",
                        error=exc.reason,
                    )
                    fallback_reason = exc.reason
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    _pending_reroute = f": re-route provider={provider_name}->{{to}} reason={exc.reason}"
                    logger.warning(
                        "Mid-stream re-route: provider=%s model=%s reason=%s "
                        "(no final content committed; routing to next provider)",
                        provider_name, path, exc.reason,
                    )
                    continue

            # Shared primitive: handle streaming success
            stream_result = _handle_streaming_success(
                response, provider_name, provider_type, attempts,
                prev_provider, fallback_reason, path,
                session_id=_session_id, budget_evidence=_budget_evidence,
                request=request,
            )
            if stream_result is not None:
                # LP-0MTXEBQ4E001BMI2: local success resets the deterministic
                # local-400 streak (only unbroken same-session 400 runs escalate).
                # LP-0MW95BCVV004LO0K: and clears this history's backoff.
                if provider_type == "local":
                    _reset_local_http_400_streak(_session_id, provider_name, body_json)
                # LP-0MR4ZIGDT004A3E1: Surface resolved provider/model for Pi extension
                _add_resolved_model_header(stream_result, provider_cfg)
                if _pending_reroute:
                    stream_result = _prepend_sse_comment(
                        stream_result,
                        _pending_reroute.format(to=provider_name),
                    )
                    _pending_reroute = None
                return stream_result

            # Capture the first non-success response so we can return it when
            # all providers are exhausted (instead of the generic exhausted message).
            # Do not capture local slot-exhaustion responses here — they are
            # routing signals (busy/lease-active), not terminal provider errors.
            if _first_error_response is None and response.status_code >= 400:
                _first_slot_info = _parse_slot_exhaustion(response)
                if not (provider_type == "local" and _first_slot_info is not None):
                    _first_error_response = response

            # Extract small response snippet for diagnostics
            body_text = _response_body_text(response)

            # Check for slot exhaustion (local model)
            slot_info = _parse_slot_exhaustion(response)
            if slot_info:
                slot_reason = str(slot_info.get("reason") or "").strip().lower()

                # Lease-aware behavior: when local is reserved for another
                # session, do not retry local and do not put local in cooldown.
                # Route to the next provider in the chain immediately.
                if provider_type == "local" and slot_reason == "local_lease_active":
                    fallback_reason = "local_lease_active"
                    prev_provider = provider_name
                    total_slots_sum += int(slot_info.get("total_slots", 0) or 0)
                    available_slots_sum += int(slot_info.get("available_slots", 0) or 0)
                    # Name the exit before deciding whether to queue: the
                    # lease denial is the reason local was not used, and it is
                    # the only exit a ``remote-ok`` request can take here
                    # (that preference never queues, so the
                    # ``fallback_policy`` outcome below leaves no later note
                    # behind — LP-0MVUH9OYZ007GMWF AC4). A queued request that
                    # later falls through overwrites this with its own
                    # measured reason, and a local re-dispatch is served with
                    # ``X-Local-Route: local``, which carries no reason at all.
                    _note_local_fallback_reason(
                        request,
                        SKIP_REASON_LOCAL_LEASE_ACTIVE,
                        _local_lease_retry_after_seconds(config, local_endpoint),
                    )
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="local_lease_active",
                        slot_info=slot_info,
                    )
                    # A lease denial is a LOCAL CAPACITY condition, not a
                    # provider failure. With the queue policy, wait for the
                    # protected local slot (bounded by
                    # contention_queue_max_wait_seconds) before falling
                    # through to a remote chain that may be entirely out of
                    # window (LP-0MU5BOMJM008F17C).
                    _lease_cur, _lease_max = _local_concurrency_info(
                        config, endpoint=local_endpoint, session_id=_session_id
                    )
                    # LP-0MVV29Y1M004GAW0: this retry is the *second* queue
                    # entry of the turn, so it must carry the request's real
                    # priority (``high`` never queues — the documented
                    # contract this call site used to skip) and the wait the
                    # turn already spent, so the budget is charged once.
                    _lease_already_waited = _queue_wait_spent_on_request(request)
                    _lease_action, _lease_reason, _lease_elapsed = (
                        await _maybe_queue_for_local_slot(
                            config, _lease_cur, _lease_max, request, body_json,
                            model_config, provider_cfg, _session_id,
                            endpoint=local_endpoint,
                            priority=_priority,
                            # LP-0MVWPJW2700966ZU: a lease-protected slot that
                            # does not free within the budget is a queue loss
                            # with the canonical ``local_lease_active`` reason.
                            loss_reason=SKIP_REASON_LOCAL_LEASE_ACTIVE,
                            trigger="local_lease_active",
                            already_waited_seconds=_lease_already_waited,
                        )
                    )
                    if _lease_action == "dispatch":
                        # A slot freed within the budget: re-dispatch local
                        # with the queue wait subtracted from the adaptive
                        # timeout budget.
                        _set_queue_wait_on_request(request, _lease_elapsed)
                        try:
                            from proxy import contention_queue as _cq_mod
                            _lease_depth = _cq_mod.queue_depth()
                        except Exception:
                            _lease_depth = 0
                        _cq_new_tokens = _queue_new_tokens_from_request(request)
                        logger.info(
                            "contention_queue_dispatch provider=%s session=%s "
                            "queued_duration=%.2fs policy=queue depth=%d "
                            "reason=local_lease_active trigger=local_lease_active "
                            "new_tokens=%s",
                            provider_name,
                            _session_id or "unknown",
                            _lease_elapsed or 0.0,
                            _lease_depth,
                            _cq_new_tokens
                            if _cq_new_tokens is not None
                            else "unknown",
                        )
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="local_lease_queued",
                            elapsed_wait_seconds=round(_lease_elapsed or 0.0, 3),
                        )
                        response = await _dispatch_local(
                            ptr_local, request, path, local_endpoint
                        )
                        body_text = _response_body_text(response)
                        slot_info = _parse_slot_exhaustion(response)
                        if slot_info is not None and _is_local_lease_active_response(
                            response
                        ):
                            # Still denied after the wait: fall through to the
                            # remote chain (bounded, no further waiting).
                            # LP-0MVRMC1W6003MV3Y: record WHY local was
                            # unavailable — this continue was the silent
                            # fall-through of the 2026-10-25 incident.
                            all_slot_exhaustion = False
                            _note_local_fallback_reason(
                                request,
                                SKIP_REASON_LOCAL_LEASE_ACTIVE,
                                # Real expiry (AC3): the lease remainder.
                                _local_lease_retry_after_seconds(
                                    config, local_endpoint
                                ),
                            )
                            continue
                        # LP-0MXWBZU5A009KYLD AC1: the re-dispatched response
                        # is a FRESH response the loop's earlier
                        # ``_handle_streaming_success`` call never saw. A
                        # successful local ``StreamingResponse`` must be routed
                        # through the streaming-success primitive here —
                        # falling through to the non-streaming empty-response
                        # check classifies it as empty (its body text reads as
                        # ""), triggering local empty retries, a false
                        # ``client_disconnect`` from the abandoned generator,
                        # a local-provider cooldown and an avoidable remote
                        # fallback (herdr-1797799452-310619, turn 42f61cda).
                        _stream_result = _route_redispatched_streaming_success(
                            response, provider_name, provider_type, attempts,
                            prev_provider, fallback_reason, path,
                            session_id=_session_id,
                            budget_evidence=_budget_evidence,
                            request=request,
                            provider_cfg=provider_cfg,
                            body_json=body_json,
                        )
                        if _stream_result is not None:
                            if _pending_reroute:
                                _stream_result = _prepend_sse_comment(
                                    _stream_result,
                                    _pending_reroute.format(to=provider_name),
                                )
                                _pending_reroute = None
                            return _stream_result
                        # Slot freed — evaluate the fresh response below.
                    elif _lease_action == "fallback":
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="fallback_after_queue",
                            elapsed_wait_seconds=round(_lease_elapsed or 0.0, 3),
                        )
                        _cq_new_tokens = _queue_new_tokens_from_request(request)
                        logger.info(
                            "contention_queue_fallback_after_queue provider=%s "
                            "session=%s queued_duration=%.2fs preference=%s "
                            "reason=local_lease_active trigger=local_lease_active "
                            "cause=%s new_tokens=%s",
                            provider_name,
                            _session_id or "unknown",
                            _lease_elapsed or 0.0,
                            _preference,
                            _queue_cause_from_request(request) or "unknown",
                            _cq_new_tokens
                            if _cq_new_tokens is not None
                            else "unknown",
                        )
                        _stamp_remote_ok_queued(request, _lease_elapsed, _preference)
                        all_slot_exhaustion = False
                        # The token matches the log's reason= field verbatim.
                        # Real expiry (AC3): the lease remainder, measured once
                        # so the recorded expiry and the refusal timing below
                        # cannot drift apart.
                        _lease_remaining_s = _local_lease_retry_after_seconds(
                            config, local_endpoint
                        )
                        _note_local_fallback_reason(
                            request,
                            SKIP_REASON_LOCAL_LEASE_ACTIVE,
                            _lease_remaining_s,
                        )
                        # Deferral (LP-0MVSM06BK008FZUE): a pin-local
                        # ``deferrable`` request that waited out the lease
                        # queue is refused on the spot (naming
                        # ``local_lease_active``) instead of walking to a
                        # remote candidate below.
                        _deferral_refusal = _build_deferral_refusal_response(
                            request,
                            config,
                            _preference,
                            SKIP_REASON_LOCAL_LEASE_ACTIVE,
                            retry_after_s=_lease_remaining_s,
                            elapsed_wait_seconds=_lease_elapsed,
                            provider=provider_name,
                            priority=_priority,
                        )
                        if _deferral_refusal is not None:
                            return _deferral_refusal
                        continue
                    elif _lease_action == "context_bypass":
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="cached_tokens_skip",
                            reason=_lease_reason,
                        )
                        fallback_reason = _lease_reason
                        all_slot_exhaustion = False
                        # Contention-queue context bypass: the skip reason is
                        # the router's own context token, recorded verbatim
                        # (mirrors the first queue decision point).
                        _note_local_fallback_reason(request, _lease_reason)
                        continue
                    elif _lease_action == "admission_reject":
                        # Prefill-ETA admission guard (LP-0MVGDUV5E005UWBQ) on
                        # the lease-denial path: refuse the wait immediately.
                        _admission = getattr(
                            request, "_local_admission_decision", None
                        )
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="local_admission_reject",
                            reason=_lease_reason,
                            **_local_admission_evidence(_admission),
                        )
                        fallback_reason = "local_admission_guard"
                        all_slot_exhaustion = False
                        _note_local_fallback_reason(
                            request, fallback_reason, governing_reason=_lease_reason
                        )
                        continue
                    elif _lease_action == "refused_local_only":
                        # AC4 (LP-0MVIKPCSG002B0NL) / LP-0MVSHXTLS000VMLE:
                        # pinned-local + guard refusal on the lease path —
                        # return the 429 instead of falling through to a
                        # remote provider.
                        #
                        # Bounded deferral (LP-0MVUH9PL0005PW90 AC5/AC7): a
                        # session that has spent its refusal budget is promoted
                        # instead, exactly as on the contention-queue path.
                        if _deferral_escalation_applies(
                            request, model_config, config, _preference
                        ):
                            _record_attempt(
                                attempts,
                                provider=provider_name,
                                type=provider_type,
                                status="local_deferral_escalated",
                                reason=_lease_reason,
                            )
                            fallback_reason = _lease_reason
                            prev_provider = provider_name
                            all_slot_exhaustion = False
                            _note_local_fallback_reason(
                                request, LOCAL_FALLBACK_DEFERRAL_EXHAUSTED
                            )
                            continue
                        _admission = getattr(
                            request, "_local_admission_decision", None
                        )
                        _note_local_fallback_reason(request, _lease_reason)
                        _refusal_attempt = {
                            "status": "local_admission_reject",
                            "reason": _lease_reason or "eta_exceeds_budget",
                            **_local_admission_evidence(_admission),
                        }
                        # Same single-implementation contract as the queue
                        # branch above: the builder classifies, the parsed
                        # preference and the dispatch context are only threaded
                        # for the log line (LP-0MVSMINPR006SWT6 AC1/AC4,
                        # LP-0MVNTJQVB007QWEZ AC2).
                        return _build_local_only_refusal_response(
                            _refusal_attempt,
                            config,
                            preference=_preference,
                            context={
                                "session": _session_id or "unknown",
                                "provider": provider_name,
                                "priority": _priority,
                            },
                        )
                    else:
                        # Queue disabled / fallback policy: preserve the
                        # pre-existing immediate remote fallback.
                        all_slot_exhaustion = False
                        continue

                # A successful post-dispatch lease re-dispatch clears
                # ``slot_info``; fall through to the common response handling
                # instead of the slot-retry paths (LP-0MU5BOMJM008F17C).
                if slot_info is None:
                    pass
                # Optional local retry window for startup races where router/model
                # is loaded but slot probes briefly report 0 available.
                elif provider_type == "local" and local_slot_retry_attempts > 0:
                    resolved_after_retry = False
                    for retry_idx in range(1, local_slot_retry_attempts + 1):
                        if local_slot_retry_delay_seconds > 0:
                            await asyncio.sleep(local_slot_retry_delay_seconds)

                        retry_response = await _dispatch_local(ptr_local, request, path, local_endpoint)
                        retry_body_text = _response_body_text(retry_response)
                        retry_slot_info = _parse_slot_exhaustion(retry_response)

                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="slot_exhaustion_retry",
                            retry_attempt=retry_idx,
                            status_code=int(getattr(retry_response, "status_code", 0) or 0),
                            slot_info=retry_slot_info,
                            body_snippet=(retry_body_text[:512] if retry_body_text else None),
                        )

                        if retry_slot_info:
                            # Preserve lease-aware semantics during retry loop.
                            retry_reason = str(retry_slot_info.get("reason") or "").strip().lower()
                            if retry_reason == "local_lease_active":
                                slot_info = retry_slot_info
                                break
                            slot_info = retry_slot_info
                            continue

                        response = retry_response
                        body_text = retry_body_text
                        slot_info = None
                        resolved_after_retry = True
                        break

                    if resolved_after_retry and slot_info is None:
                        # Continue evaluating updated response below.
                        pass
                    else:
                        # If retries ended with lease-active, skip cooldown and
                        # route to next provider immediately.
                        final_reason = str((slot_info or {}).get("reason") or "").strip().lower()
                        if provider_type == "local" and final_reason == "local_lease_active":
                            fallback_reason = "local_lease_active"
                            prev_provider = provider_name
                            total_slots_sum += int((slot_info or {}).get("total_slots", 0) or 0)
                            available_slots_sum += int((slot_info or {}).get("available_slots", 0) or 0)
                            _record_attempt(
                                attempts,
                                provider=provider_name,
                                type=provider_type,
                                status="local_lease_active",
                                slot_info=slot_info,
                            )
                            all_slot_exhaustion = False
                            # LP-0MVRMC1W6003MV3Y: the retry loop ended on a
                            # lease-active answer — name that reason on the
                            # request so the refusal can report it.
                            # Real expiry (AC3): the lease remainder.
                            _note_local_fallback_reason(
                                request,
                                SKIP_REASON_LOCAL_LEASE_ACTIVE,
                                _local_lease_retry_after_seconds(
                                    config, local_endpoint
                                ),
                            )
                            continue

                        mark_provider_unavailable(provider_name, slot_unavailable_cooldown)
                        attempted_domains.add(_failure_domain_key(provider_cfg))
                        fallback_reason = "slot_exhaustion"
                        prev_provider = provider_name
                        total_slots_sum += int(slot_info.get("total_slots", 0) or 0)
                        available_slots_sum += int(slot_info.get("available_slots", 0) or 0)
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="slot_exhaustion",
                            slot_info=slot_info,
                        )
                        continue
                else:
                    mark_provider_unavailable(provider_name, slot_unavailable_cooldown)
                    attempted_domains.add(_failure_domain_key(provider_cfg))
                    fallback_reason = "slot_exhaustion"
                    prev_provider = provider_name
                    total_slots_sum += int(slot_info.get("total_slots", 0) or 0)
                    available_slots_sum += int(slot_info.get("available_slots", 0) or 0)
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="slot_exhaustion",
                        slot_info=slot_info,
                    )
                    continue

            # Check for HTTP error status
            if _is_http_error_status(response.status_code):
                # GPU OOM detection for local backends (LP-0MRPILSMW004T4H8
                # AC5b): a wedged server surfaces memory-exhaustion patterns in
                # its error body. When detected, put the provider in cooldown
                # so the fallback chain skips it instead of retrying a server
                # that is OOM-thrashing.
                if provider_type == "local" and _check_local_backend_gpu_oom(
                    local_endpoint, body_text
                ):
                    logger.warning(
                        "local_gpu_oom provider=%s endpoint=%s status=%s",
                        provider_name, local_endpoint, response.status_code,
                    )
                    mark_provider_unavailable(provider_name, slot_unavailable_cooldown)
                    attempted_domains.add(_failure_domain_key(provider_cfg))
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="gpu_oom",
                        status_code=int(response.status_code),
                        body_snippet=(body_text[:512] if body_text else None),
                    )
                    fallback_reason = "gpu_oom"
                    prev_provider = provider_name
                    all_slot_exhaustion = False
                    continue

                if _is_model_loading_response(response, body_text):
                    fallback_reason = "model_loading"
                    prev_provider = provider_name
                    _record_attempt(
                        attempts,
                        provider=provider_name,
                        type=provider_type,
                        status="model_loading",
                        status_code=int(response.status_code),
                        body_snippet=(body_text[:512] if body_text else None),
                    )
                    all_slot_exhaustion = False
                    continue

                # Local 5xx can be transient right after startup (slot routing,
                # backend warm-up). Retry local a few times before falling back.
                if provider_type == "local" and int(response.status_code) >= 500 and local_slot_retry_attempts > 0:
                    for retry_idx in range(1, local_slot_retry_attempts + 1):
                        if local_slot_retry_delay_seconds > 0:
                            await asyncio.sleep(local_slot_retry_delay_seconds)

                        retry_response = await _dispatch_local(ptr_local, request, path, local_endpoint)
                        retry_body_text = _response_body_text(retry_response)
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="local_http_retry",
                            retry_attempt=retry_idx,
                            status_code=int(getattr(retry_response, "status_code", 0) or 0),
                            body_snippet=(retry_body_text[:512] if retry_body_text else None),
                        )

                        response = retry_response
                        body_text = retry_body_text
                        if not _is_http_error_status(response.status_code):
                            break

                    if _is_model_loading_response(response, body_text):
                        fallback_reason = "model_loading"
                        prev_provider = provider_name
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="model_loading",
                            status_code=int(response.status_code),
                            body_snippet=(body_text[:512] if body_text else None),
                        )
                        all_slot_exhaustion = False
                        continue

                if _is_http_error_status(response.status_code):
                    # Local 4xx responses are typically request-shape
                    # incompatibilities (e.g. optional OpenAI fields unsupported
                    # by llama-server), not provider health failures. Allow
                    # same-request fallback, but do not poison local provider
                    # cooldown across subsequent requests.
                    if provider_type == "local" and 400 <= int(response.status_code) < 500:
                        fallback_reason = f"HTTP {response.status_code}"
                        prev_provider = provider_name
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="http_error_no_cooldown",
                            status_code=int(response.status_code),
                            body_snippet=(body_text[:512] if body_text else None),
                        )
                        all_slot_exhaustion = False
                        # LP-0MTXEBQ4E001BMI2: local 400s are otherwise silent —
                        # log the upstream body snippet (AC1) and escalate when
                        # the same session repeats the 400 (AC2), so a
                        # deterministic compacted-history rejection never routes
                        # remote invisibly turn after turn.
                        if int(response.status_code) == 400:
                            _observe_local_http_error_400(
                                response,
                                provider_name,
                                path,
                                body_text,
                                _session_id,
                                body_json,
                            )
                            # LP-0MW95BDJQ002DSVI (parent AC1): a
                            # byte-identical resend of a history local
                            # rejects every time is answered HERE, before any
                            # remote dispatch and before the chain-hold
                            # wrapper can consume a cycle — the error is
                            # deterministic, so retrying it cannot help and
                            # holding it would starve every other session.
                            _typed_400 = _build_typed_400_response(
                                path,
                                provider_name,
                                body_text,
                                _session_id,
                                body_json,
                                config,
                            )
                            if _typed_400 is not None:
                                return _typed_400
                        continue

                    # Usage-limit reset (LP-0MSLJPOCC0001ROJ): GoUsageLimitError /
                    # FreeUsageLimitError-with-reset-time / insufficient_quota (the
                    # MunitoAI daily free limit, LP-0MVT8SAZE00570J5) quarantines
                    # the failing API-key ACCOUNT until the computed reset time +
                    # 2m margin. Not the whole endpoint: distinct api_key_env
                    # entries on the same gateway have independent limits
                    # (LP-0MSMBWB23009XYPW).
                    _reset_info = _usage_limit_reset_info(
                        response, body_text, config, provider_cfg=provider_cfg
                    )
                    if _reset_info is not None:
                        _reset_account = _usage_limit_account_key(provider_cfg)
                        _set_usage_limit_quarantine(_reset_account, _reset_info)
                        fallback_reason = "usage_limit_reset"
                        prev_provider = provider_name
                        attempted_domains.add(_reset_account)
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="usage_limit_reset",
                            status_code=int(response.status_code),
                            body_snippet=(body_text[:512] if body_text else None),
                            reset_in_seconds=int(_reset_info.seconds),
                        )
                        all_slot_exhaustion = False
                        continue

                    # FreeUsageLimitError: apply cooldown on affected provider
                    # so the fallback chain routes to paid alternatives instead of
                    # repeatedly retrying the exhausted free tier (LP-0MRGU0I91006ODFD).
                    if _is_free_usage_limit_error(response, body_text):
                        fallback_reason = "free_usage_limit"
                        prev_provider = provider_name
                        cooldown_seconds = _FREE_USAGE_LIMIT_COOLDOWN_SECONDS
                        mark_provider_unavailable(provider_name, cooldown_seconds)
                        attempted_domains.add(_failure_domain_key(provider_cfg))
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="free_usage_limit",
                            status_code=int(response.status_code),
                            body_snippet=(body_text[:512] if body_text else None),
                            cooldown_seconds=cooldown_seconds,
                        )
                        all_slot_exhaustion = False
                        continue

                    # Transient upstream overload (LP-0MW46PBWL008T317): see the
                    # identically-shaped branch in the remote-only cycle — a
                    # short bounded retryable cooldown honouring ``Retry-After``,
                    # never a failure-domain exclusion and never an account
                    # quarantine (AC1/AC10).
                    if _is_overloaded_error(response, body_text):
                        fallback_reason = "overloaded"
                        prev_provider = provider_name
                        _overload_retry = _overloaded_retry_after_seconds(response)
                        _overload_cooldown = _overloaded_cooldown_seconds(
                            response, config
                        )
                        mark_provider_unavailable(provider_name, _overload_cooldown)
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="overloaded",
                            status_code=int(response.status_code),
                            body_snippet=(body_text[:512] if body_text else None),
                            cooldown_seconds=_overload_cooldown,
                            retry_after_seconds=(
                                _overload_retry if _overload_retry is not None else 0.0
                            ),
                        )
                        logger.info(
                            "provider=%s transient overloaded 429 "
                            "(cooldown=%.1fs retry_after=%ss) reason=overloaded",
                            provider_name,
                            _overload_cooldown,
                            (_overload_retry if _overload_retry is not None else 0.0),
                        )
                        all_slot_exhaustion = False
                        continue

                    # Genuine balance exhaustion (LP-0MW46PBWL008T317 AC3): see
                    # the identically-shaped branch in the remote-only cycle —
                    # the ACCOUNT is quarantined with real reset timing via the
                    # reset-aware usage-limit quarantine, cumulative with an
                    # existing one (AC4).
                    if _is_balance_exhaustion_error(response, body_text):
                        _balance_reset = _balance_exhaustion_reset_info(
                            response, body_text, config, provider_cfg=provider_cfg
                        )
                        if _balance_reset is not None:
                            _balance_account = _usage_limit_account_key(provider_cfg)
                            _set_usage_limit_quarantine(_balance_account, _balance_reset)
                            fallback_reason = "balance_exhaustion"
                            prev_provider = provider_name
                            attempted_domains.add(_balance_account)
                            _record_attempt(
                                attempts,
                                provider=provider_name,
                                type=provider_type,
                                status="balance_exhaustion",
                                status_code=int(response.status_code),
                                body_snippet=(body_text[:512] if body_text else None),
                                reset_in_seconds=int(_balance_reset.seconds),
                            )
                            logger.info(
                                "provider=%s balance_exhaustion account=%s "
                                "reset_in=%ds reason=balance_exhaustion",
                                provider_name,
                                _balance_account,
                                int(_balance_reset.seconds),
                            )
                            all_slot_exhaustion = False
                            continue

                    # Shared primitive: HTTP error with cooldown
                    _handle_http_error_with_cooldown(
                        response, provider_name, provider_type,
                        cooldown_seconds, attempts, body_text, config,
                        provider_cfg=provider_cfg,
                    )
                    # Per-account rate limit (LP-0MVCX0E2V001VB5N): a 429 with
                    # body type=rate_limit_error / code=rate_limit_exceeded is a
                    # per-ACCOUNT quota event (independent per api_key_env), NOT
                    # an endpoint-level failure. Poison only the failing account
                    # key in the per-request exclusion set so paid siblings on
                    # the same gateway stay eligible (e.g. munitoai-free 429
                    # must not skip the paid munitoai key). Other HTTP errors
                    # keep poisoning the shared failure domain (AC2).
                    if _is_account_rate_limit_error(response, body_text):
                        attempted_domains.add(_usage_limit_account_key(provider_cfg))
                    else:
                        attempted_domains.add(_failure_domain_key(provider_cfg))
                    # LP-0MVWFKESK0005G61 AC5: a reason-scoped deferral names
                    # itself on the request (``X-Local-Fallback-Reason`` and the
                    # routing-outcome line) and on the fallback line, so the
                    # detour is attributable as ``measured_cache_deficit``
                    # instead of the generic ``HTTP 503`` a genuine local fault
                    # carries.
                    _deferral_reason = _local_dispatch_deferral_reason(
                        response, provider_type
                    )
                    if _deferral_reason is not None:
                        _note_local_fallback_reason(request, _deferral_reason)
                    fallback_reason = (
                        _deferral_reason or f"HTTP {response.status_code}"
                    )
                    prev_provider = provider_name
                    # See _proxy_with_remote_fallback_cycle: only a LOCAL 429
                    # is local slot pressure (LP-0MVUXY1CL005KWCC).
                    if response.status_code != 429 or provider_type != "local":
                        all_slot_exhaustion = False
                    _observe_http_error_400(
                        response, provider_name, provider_type, path, body_text, fallback_reason,
                    )
                    continue

            # LP-0MXWBZU5A009KYLD AC2: a ``StreamingResponse`` must never be
            # classified as empty. A retry loop above can replace ``response``
            # with a streaming success after the loop's primary
            # ``_handle_streaming_success`` call; route it through that
            # primitive here instead of the empty-response check below.
            _stream_result = _route_redispatched_streaming_success(
                response, provider_name, provider_type, attempts,
                prev_provider, fallback_reason, path,
                session_id=_session_id,
                budget_evidence=_budget_evidence,
                request=request,
                provider_cfg=provider_cfg,
                body_json=body_json,
            )
            if _stream_result is not None:
                if _pending_reroute:
                    _stream_result = _prepend_sse_comment(
                        _stream_result,
                        _pending_reroute.format(to=provider_name),
                    )
                    _pending_reroute = None
                return _stream_result

            # Treat empty successful responses as failures to allow fallback
            try:
                resp_json = None
                try:
                    resp_json = json.loads(body_text) if body_text else None
                except Exception:
                    resp_json = None
                if _is_empty_response(body_text or '', resp_json):
                    # Shared primitive: check for reasoning_content promotion
                    promoted = _resolve_reasoning_content_promotion(
                        response, provider_name, provider_type, attempts,
                        prev_provider, fallback_reason, path, body_text,
                        session_id=_session_id, budget_evidence=_budget_evidence,
                        request=request,
                    )
                    if promoted is not None:
                        # LP-0MR4ZIGDT004A3E1: Surface resolved provider/model for Pi extension
                        _add_resolved_model_header(promoted, provider_cfg)
                        return promoted

                    # Local empty 200 can be transient (slot busy/cancelled
                    # right after a previous request). Retry locally before
                    # falling back to remote providers.
                    if provider_type == "local" and local_slot_retry_attempts > 0:
                        resolved_after_empty_retry = False
                        for retry_idx in range(1, local_slot_retry_attempts + 1):
                            if local_slot_retry_delay_seconds > 0:
                                await asyncio.sleep(local_slot_retry_delay_seconds)
                            retry_response = await _dispatch_local(ptr_local, request, path, local_endpoint)
                            # LP-0MXWBZU5A009KYLD AC2: a streaming retry
                            # response must never be passed to
                            # ``_is_empty_response`` — its empty body text is
                            # the stream, not an empty completion. A 2xx
                            # stream is a streaming success; a non-2xx stream
                            # is explicitly abandoned (AC3) so the router
                            # never attributes the internal discard to the
                            # client.
                            if _is_streaming_response(retry_response):
                                _stream_result = _route_redispatched_streaming_success(
                                    retry_response, provider_name,
                                    provider_type, attempts, prev_provider,
                                    fallback_reason, path,
                                    session_id=_session_id,
                                    budget_evidence=_budget_evidence,
                                    request=request, provider_cfg=provider_cfg,
                                    body_json=body_json,
                                )
                                if _stream_result is not None:
                                    if _pending_reroute:
                                        _stream_result = _prepend_sse_comment(
                                            _stream_result,
                                            _pending_reroute.format(to=provider_name),
                                        )
                                        _pending_reroute = None
                                    return _stream_result
                                _record_attempt(
                                    attempts,
                                    provider=provider_name,
                                    type=provider_type,
                                    status="local_empty_retry",
                                    retry_attempt=retry_idx,
                                    status_code=int(getattr(retry_response, "status_code", 0) or 0),
                                    body_snippet=None,
                                )
                                await _abandon_local_stream_response(retry_response, request)
                                continue
                            retry_body_text = _response_body_text(retry_response)
                            _record_attempt(
                                attempts,
                                provider=provider_name,
                                type=provider_type,
                                status="local_empty_retry",
                                retry_attempt=retry_idx,
                                status_code=int(getattr(retry_response, "status_code", 0) or 0),
                                body_snippet=(retry_body_text[:512] if retry_body_text else None),
                            )
                            try:
                                retry_resp_json = json.loads(retry_body_text) if retry_body_text else None
                            except Exception:
                                retry_resp_json = None
                            if not _is_empty_response(retry_body_text or "", retry_resp_json):
                                response = retry_response
                                body_text = retry_body_text
                                resolved_after_empty_retry = True
                                break

                        if resolved_after_empty_retry:
                            # Shared primitive: check reasoning_content after retry
                            promoted2 = _resolve_reasoning_content_promotion(
                                response, provider_name, provider_type, attempts,
                                prev_provider, fallback_reason, path, body_text,
                                session_id=_session_id, budget_evidence=_budget_evidence,
                                request=request,
                            )
                            if promoted2 is not None:
                                # LP-0MR4ZIGDT004A3E1: Surface resolved provider/model
                                _add_resolved_model_header(promoted2, provider_cfg)
                                return promoted2
                            # Fall through to success path below.
                            pass
                        else:
                            # Shared primitive: empty response with cooldown
                            _handle_empty_response_with_cooldown(
                                response, provider_name, provider_type,
                                cooldown_seconds, attempts, body_text, config,
                            )
                            # LP-0MUNTOGLB005LUKY: pass provider_type so the
                            # breaker can skip local providers entirely.
                            _threshold_exceeded = _record_sibling_failure(
                                provider_name, config, provider_cfg.get("provider"),
                                domain_key=_failure_domain_key(provider_cfg),
                                provider_type=provider_type,
                            )
                            if _threshold_exceeded:
                                attempted_domains.add(_failure_domain_key(provider_cfg))
                            fallback_reason = "empty_response"
                            prev_provider = provider_name
                            all_slot_exhaustion = False
                            continue
                    else:
                        # Shared primitive: empty response with cooldown
                        _handle_empty_response_with_cooldown(
                            response, provider_name, provider_type,
                            cooldown_seconds, attempts, body_text, config,
                        )
                        # LP-0MUNTOGLB005LUKY: pass provider_type so the
                        # breaker can skip local providers entirely.
                        _threshold_exceeded = _record_sibling_failure(
                            provider_name, config, provider_cfg.get("provider"),
                            domain_key=_failure_domain_key(provider_cfg),
                            provider_type=provider_type,
                        )
                        if _threshold_exceeded:
                            attempted_domains.add(_failure_domain_key(provider_cfg))
                        fallback_reason = "empty_response"
                        prev_provider = provider_name
                        all_slot_exhaustion = False
                        continue
            except Exception:
                pass

            # Shared primitive: success path
            result = _build_fallback_success_response(
                response, provider_name, provider_type, attempts,
                prev_provider, fallback_reason, path, body_text,
                session_id=_session_id, budget_evidence=_budget_evidence,
                request=request,
            )
            # LP-0MTXEBQ4E001BMI2: local success resets the deterministic
            # local-400 streak (only unbroken same-session 400 runs escalate).
            # LP-0MW95BCVV004LO0K: and clears this history's backoff.
            if provider_type == "local":
                _reset_local_http_400_streak(_session_id, provider_name, body_json)
            # LP-0MR4ZIGDT004A3E1: Surface resolved provider/model for Pi extension
            _add_resolved_model_header(result, provider_cfg)
            return result

        except Exception as exc:
            # Shared primitive: handle connection errors
            if _handle_connection_error_in_fallback(
                exc, provider_name, provider_type, cooldown_seconds, attempts, config,
            ):
                any_provider_tried = True
                attempted_domains.add(_connection_error_domain_key(provider_cfg, exc))
                fallback_reason = str(type(exc).__name__)
                prev_provider = provider_name
                all_slot_exhaustion = False
                continue
            # HTTPException from the local provider (e.g., backend busy, slot
            # queue full, concurrency limit) should also trigger fallback.
            # Only 5xx responses are retryable via fallback; 4xx errors are
            # client errors that should propagate.
            if isinstance(exc, HTTPException) and exc.status_code >= 500:
                any_provider_tried = True

                # Local 5xx HTTPException can be transient (slot warm-up,
                # brief concurrency spike right after restart). Retry local a
                # few times before falling back to remote providers.
                if provider_type == "local" and local_slot_retry_attempts > 0:
                    retry_exc: Exception | None = exc
                    resolved_response: Response | None = None
                    for retry_idx in range(1, local_slot_retry_attempts + 1):
                        if local_slot_retry_delay_seconds > 0:
                            await asyncio.sleep(local_slot_retry_delay_seconds)
                        try:
                            retry_response = await _dispatch_local(ptr_local, request, path, local_endpoint)
                        except Exception as inner_exc:
                            retry_exc = inner_exc
                            _record_attempt(
                                attempts,
                                provider=provider_name,
                                type=provider_type,
                                status="local_http_exception_retry",
                                retry_attempt=retry_idx,
                                error=str(type(inner_exc).__name__),
                            )
                            continue
                        retry_exc = None
                        resolved_response = retry_response
                        _record_attempt(
                            attempts,
                            provider=provider_name,
                            type=provider_type,
                            status="local_http_exception_retry",
                            retry_attempt=retry_idx,
                            status_code=int(getattr(retry_response, "status_code", 0) or 0),
                        )
                        break

                    if retry_exc is None and resolved_response is not None:
                        # Local retry succeeded; re-enter success-path checks by
                        # re-processing the resolved response.
                        response = resolved_response
                        # LP-0MXWBZU5A009KYLD: a 2xx ``StreamingResponse``
                        # returned by the HTTP-exception retry is a streaming
                        # success — route it through the shared
                        # streaming-success primitive (the same path as the
                        # lease re-dispatch) instead of the non-streaming
                        # success/empty handling below.
                        _stream_result = _route_redispatched_streaming_success(
                            response, provider_name, provider_type, attempts,
                            prev_provider, fallback_reason, path,
                            session_id=_session_id,
                            budget_evidence=_budget_evidence,
                            request=request,
                            provider_cfg=provider_cfg,
                            body_json=body_json,
                        )
                        if _stream_result is not None:
                            if _pending_reroute:
                                _stream_result = _prepend_sse_comment(
                                    _stream_result,
                                    _pending_reroute.format(to=provider_name),
                                )
                                _pending_reroute = None
                            return _stream_result
                        body_text = _response_body_text(response)
                        slot_info = _parse_slot_exhaustion(response)
                        if slot_info is None and not _is_http_error_status(response.status_code):
                            # Success — record and return below via normal path.
                            result = _build_fallback_success_response(
                                response, provider_name, provider_type, attempts,
                                prev_provider, fallback_reason, path, body_text,
                                status_override="success_after_http_exception_retry",
                                session_id=_session_id,
                                budget_evidence=_budget_evidence,
                                request=request,
                            )
                            # LP-0MR4ZIGDT004A3E1: Surface resolved provider/model
                            _add_resolved_model_header(result, provider_cfg)
                            return result
                        # Retry produced a response but still slot-exhaustion/error;
                        # fall through to normal handling by continuing the loop.
                        continue

                if _first_error_response is None:
                    # Capture the first HTTPException as an error response so
                    # the actual error (e.g. concurrency limit, slot queue) is
                    # preserved instead of replaced by the generic exhausted message.
                    _first_error_response = Response(
                        content=json.dumps({
                            "error": {
                                "type": "backend_error",
                                "code": "backend_error",
                                "message": str(exc.detail),
                            },
                            "status": exc.status_code,
                        }).encode("utf-8"),
                        status_code=exc.status_code,
                        media_type="application/json",
                    )
                mark_provider_unavailable(provider_name, cooldown_seconds)
                attempted_domains.add(_failure_domain_key(provider_cfg))
                fallback_reason = f"HTTPException {exc.status_code}"
                prev_provider = provider_name
                _record_attempt(
                    attempts,
                    provider=provider_name,
                    type=provider_type,
                    status="http_exception",
                    status_code=exc.status_code,
                    error=str(exc),
                )
                all_slot_exhaustion = False
                continue
            # Non-connection error — propagate
            raise
        finally:
            # The single safety release for this attempt (LP-0MW959PWL001WYSM
            # AC2a/AC2e): a candidate acquired for a refused admission is handed
            # back here on every exit this attempt can take — the ladder
            # refusal, the compaction bail-out, the ETA/capacity guard refusal,
            # any ``continue``/``return``/``raise`` above — unless the admission
            # kept it for the dispatch (AC2d). Idempotent, so an explicit
            # refusal release is never a double-free.
            _candidate_lease.release()

    # All providers exhausted — log diagnostic details
    unavailable = _log_exhausted_providers(model_config, path)

    # Usage-limit quarantine takes precedence over the window reason, so it
    # is recorded first; the window loop below skips providers already
    # quarantined (LP-0MU56ZFVD001LP0H).
    _record_quarantine_attempts(attempts, model_config)

    # Record time-window skips as distinct diagnostics so operators can tell
    # whether providers were excluded by their available_times windows rather
    # than by cooldown/errors (LP-0MS4ETBNO0022QAC).
    for skipped in _providers_outside_window(model_config, config):
        _record_attempt(
            attempts,
            provider=skipped["name"],
            type=skipped["type"],
            status="outside_time_window",
        )

    # Fail-fast verdict (LP-0MW0KZR7A003UFQK AC1): when every provider of the
    # residual chain is either deterministically skipped (a state no wait
    # inside the hold budget can change) or terminally refused for THIS
    # request, the hold cannot help. Stamping the verdict on the request is
    # what makes _bounded_hold_seconds refuse the hold on both the streaming
    # and the non-streaming path, and the chain-end line makes the difference
    # from ``Chain exhausted ... holding`` visible in the log (AC3).
    _fail_fast = _residual_chain_verdict(request, model_config, attempts, config)
    _set_chain_fail_fast_verdict(request, _fail_fast)
    _fail_fast_retry = None
    if _fail_fast is not None:
        _log_chain_planned_unavailable(
            path, _fail_fast, model_config=model_config, config=config
        )
        _fail_fast_retry = _fail_fast.get("retry_after_seconds")

    # Distinguishable exhaustion: when time windows are the *only* reason no
    # provider could be used, surface a specific message instead of the generic
    # "All providers exhausted" (LP-0MS4ETBNO0022QAC). Kept first so its
    # sole-cause triggers keep their exact body (LP-0MVWC9CZH004OZYN AC5).
    time_window_exhausted = _build_time_window_exhausted_response(
        attempts, unavailable, any_provider_tried, model_config=model_config,
        config=config, earliest_retry_after=_fail_fast_retry,
    )
    if time_window_exhausted is not None:
        raise ChainExhaustedError(time_window_exhausted)

    # Mixed-but-fully-planned chain (LP-0MVWC9CZH004OZYN AC1/AC2/AC3/AC4):
    # every entry is blocked by a known-until scheduling gate, so advertise the
    # honest earliest reopening instant instead of the opaque all_exhausted
    # 503. A ``None`` return fails open to the generic fallbacks below (AC8).
    planned_unavailable = _build_planned_unavailable_response(
        _fail_fast, config=config, model_config=model_config,
    )
    if planned_unavailable is None:
        # AC7 (LP-0MVWC9CZH004OZYN): a pinned request never consults the remote
        # tiers, but when its local route is refused on a known-until-blocked
        # remote chain its refusal must still name the reopening instant rather
        # than a local-capacity timer.
        planned_unavailable = _pinned_remote_planned_unavailable_response(
            request, model_config, attempts, config,
        )
    if planned_unavailable is not None:
        raise ChainExhaustedError(planned_unavailable)

    if not any_provider_tried:
        raise ChainExhaustedError(
            _build_exhausted_response(all_local_slot_exhaustion=False, unavailable_providers=unavailable, diagnostics=attempts, model_config=model_config, config=config, earliest_retry_after=_fail_fast_retry)
        )

    # If all failures were slot exhaustion, include total slots in message
    if all_slot_exhaustion:
        raise ChainExhaustedError(
            _build_exhausted_response(all_local_slot_exhaustion=True, total_slots=total_slots_sum, unavailable_providers=unavailable, diagnostics=attempts, model_config=model_config, config=config)
        )

    # When all providers are exhausted, return the first provider's actual
    # error response instead of the generic "All providers exhausted"
    # message.  This preserves the real error (e.g. backend_unavailable,
    # concurrency limit, slot exhaustion, backend error) that the client
    # would have received from a single-provider model or direct call.
    #
    # Exception: if the first error is local lease-active contention and the
    # model has remote providers, do not return that local routing signal to
    # clients; prefer generic exhausted/remote error semantics.
    if _first_error_response is not None:
        has_remote_provider = any(
            isinstance(p, dict) and p.get("type") == "remote"
            for p in (model_config.get("providers") or [])
        )
        if has_remote_provider and _is_local_lease_active_response(_first_error_response):
            logger.info(
                "Suppressing local_lease_active first error response for model=%s; "
                "remote fallback chain present",
                path,
            )
        elif _is_reasoning_content_roundtrip_error(_first_error_response):
            # AC3 (LP-0MSGU3JNU0092AFQ): never surface the raw upstream
            # reasoning_content round-trip 400 to the client; return a
            # synthetic error with remediation guidance instead.
            logger.warning(
                "Intercepting reasoning_content round-trip 400 for model=%s; "
                "returning synthetic error instead of raw upstream body",
                path,
            )
            raise ChainExhaustedError(_build_reasoning_content_roundtrip_error())
        else:
            logger.info(
                "Returning first provider error response instead of generic exhausted "
                "message for model=%s (status=%s)",
                path, _first_error_response.status_code,
            )
            # AC1 (LP-0MW0KZR7A003UFQK): the 08:40 shape — a real first
            # provider error (400) alongside deterministic skips. Keep the
            # error, attach the earliest known reset so the client (and the
            # hold bound) has honest timing instead of none.
            raise ChainExhaustedError(
                _with_retry_timing(
                    _first_error_response, _fail_fast_retry, config
                )
            )

    raise ChainExhaustedError(
        _build_exhausted_response(all_local_slot_exhaustion=False, unavailable_providers=unavailable, diagnostics=attempts, model_config=model_config, config=config)
    )


async def proxy_with_fallback(
    request,
    path: str,
    model_config: dict,
    config: dict,
) -> Response:
    """Proxy a request with fallback across both local and remote providers,
    with chain-hold retry semantics (LP-0MSH94Z7K007VKC9).

    Runs the provider chain; when every provider in the fallback chain is
    exhausted (final model unavailable), the request is HELD for
    ``server.chain_hold_seconds`` (default 300) and a NEW cycle starts from
    the FIRST provider — giving short cooldowns time to expire instead of
    erroring immediately. Streaming requests receive periodic SSE feedback
    comments (``: chain exhausted (...); retrying from <first> in <Ns>``);
    non-streaming requests are held silently. The number of hold-retry cycles
    is bounded by ``server.chain_hold_max_cycles`` (default 3; 0 = infinite);
    after the bound the exhaustion response is returned unchanged. A client
    disconnect aborts the hold promptly.

    Args:
        request: The incoming FastAPI Request.
        path: The API path to proxy.
        model_config: Model configuration dict with a ``providers`` list.
        config: Server configuration dict.

    Returns:
        A ``Response`` from a successful provider, or the 503/429 exhaustion
        response once the hold-retry bound is reached.
    """
    retired = _retired_local_preference_response(request, model_config)
    if retired is not None:
        return retired
    response = await _run_chain_cycles(
        request, path, model_config, config, _proxy_with_fallback_cycle,
    )
    return _stamp_local_route_headers(response, request, model_config)
