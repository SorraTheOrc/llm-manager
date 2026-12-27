"""Per-request priority routing for the LLM proxy (LP-0MVDT94F0003VHUA).

The proxy no longer has a global fast/cheap operating mode. Instead, every
request carries a **priority** (``X-Priority: low|medium|high``, default
``medium``) and the per-request routing knobs — provider-chain selection,
contention-queue entry, economic-bypass recovery — are keyed to the request's
**effective priority**.

Effective priority
------------------

A request's effective priority is its header value, unless the proxy is inside
the **cheap window** (``server.priority_window``, derived from the retired
mode schedule; default local time 01:00–10:00). During the cheap window every
request routes as ``low`` regardless of its header — the header itself is
never modified and no 503/Retry-After deferral is applied (AC1).

Priority semantics (AC3)
------------------------

- ``high`` — never queue; prefer immediate remote fallback when local slots
  are busy; economic cold-cache bypass routes remote (fast-mode semantics).
- ``medium`` — today's behaviour: config-driven queue policy and
  economic-bypass recovery from the merged base config (parity baseline).
- ``low`` — prefer local and queue (bounded by the configured contention-queue
  caps), then the free tier, over paid remote fallback; economic cold-cache
  bypass is recovered locally (cheap-mode semantics in both windows).
  **Off-peak exception (LP-0MVF17VP70053JXX):** after local and the free tier
  are exhausted, the ``low`` chain continues into the ``opencode-go`` entries
  while they are inside their ``available_times`` (UTC) windows — see
  :func:`priority_routing_profile` for the full rationale and caveats.

Provider chains (AC2)
---------------------

Each provider entry of a model may declare ``priorities`` — a list of the
``low|medium|high`` priorities it may serve. The chain used for a request is
the model's own ``providers`` list filtered by the request's effective
priority, in list order (LP-0MVGPZWY0001JD1D):

    chain(P) = [p for p in providers if P in p["priorities"]]

A model whose providers declare no ``priorities`` anywhere is **unlabelled**
and keeps today's behaviour: every provider eligible for every priority (the
full ``providers`` list). A labelled model never widens an empty filtered
chain back to the full list — an empty ``chain(P)`` is rejected at load time
(``validate_priority_config``) or surfaces as explicit exhaustion, never a
silent fallback (AC11). The old per-model priority route map was removed
with this item.

Known limitation (not a gap): **per-priority ordering is not supported** —
chain order is always the ``providers`` order, so one entry cannot be first
for ``high`` and later for ``low``. The removed route map was the only way to
express that, and no model used it; add a separate provider entry (or a
separate model) if a real need appears.

Observability (AC6)
-------------------

Every request is stamped with its effective priority:
``request.state.priority``; decision points log ``priority=<value>`` and the
top-level endpoint adds the ``X-Priority-Applied`` response header.
"""

import logging
from datetime import datetime
from datetime import time as dt_time
from pathlib import Path
from typing import Any

logger = logging.getLogger("llama-proxy")

# ---------------------------------------------------------------------------
# Priority vocabulary
# ---------------------------------------------------------------------------

PRIORITY_LOW = "low"
PRIORITY_MEDIUM = "medium"
PRIORITY_HIGH = "high"
VALID_PRIORITIES = (PRIORITY_LOW, PRIORITY_MEDIUM, PRIORITY_HIGH)
PRIORITY_RANK = {PRIORITY_LOW: 0, PRIORITY_MEDIUM: 1, PRIORITY_HIGH: 2}
DEFAULT_PRIORITY = PRIORITY_MEDIUM

# Request header carrying the client-declared priority (in v1 there is no
# trust gate per decision d in the intake: any reachable client may claim
# ``high``; hardening is tracked separately in LP-0MVDTE0CI0088QOR).
PRIORITY_HEADER = "X-Priority"
# Response header recording the effective (post cheap-window cap) priority
# for observability (AC6).
PRIORITY_APPLIED_HEADER = "X-Priority-Applied"

# ---------------------------------------------------------------------------
# Cheap window (default derived from the retired mode schedule 01:00–10:00)
# ---------------------------------------------------------------------------

DEFAULT_CHEAP_WINDOW_START = "01:00"
DEFAULT_CHEAP_WINDOW_END = "10:00"


def proxy_dir() -> Path:
    """Return the proxy directory (parent of the ``proxy`` package)."""
    return Path(__file__).resolve().parent.parent


def parse_priority(value: Any) -> str:
    """Parse a raw ``X-Priority`` header value into a valid priority.

    Absent, empty or invalid values default to ``medium``. Whitespace and
    case are tolerated (``HIGH`` → ``high``); any value outside
    ``low|medium|high`` logs a warning and resolves to ``medium`` (AC1).
    """
    if value is None:
        return DEFAULT_PRIORITY
    text = str(value).strip().lower()
    if not text:
        return DEFAULT_PRIORITY
    if text not in VALID_PRIORITIES:
        logger.warning(
            "Invalid X-Priority value %r; defaulting to %s", value, DEFAULT_PRIORITY
        )
        return DEFAULT_PRIORITY
    return text


def is_valid_priority(value: Any) -> bool:
    """True when *value* is one of ``low`` / ``medium`` / ``high``."""
    return str(value).strip().lower() in VALID_PRIORITIES


def _parse_hhmm(text: str) -> dt_time | None:
    """Parse an ``HH:MM`` string into a time, or None when invalid."""
    parts = str(text).strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return dt_time(hour, minute)


def cheap_window_config(server_config: dict | None = None) -> dict:
    """Resolve the ``server.priority_window`` config with defaults.

    Key names mirror the retired ``server.mode_switch_drain`` style:

    - ``enabled`` (default True) — master switch; ``enabled: false`` disables
      the cheap-window low-capping entirely (every request keeps its header
      priority).
    - ``start`` / ``end`` (default ``01:00`` / ``10:00``, local time) — the
      half-open window during which every request routes as ``low``. A window
      where ``start > end`` wraps across midnight. Invalid times are skipped
      with a warning and reset to the defaults (a broken window never crashes
      routing and never blocks requests).

    Returns:
        A dict with ``enabled`` (bool), ``start`` (dt_time), ``end`` (dt_time).
    """
    section = {}
    if isinstance(server_config, dict):
        raw = server_config.get("priority_window")
        if isinstance(raw, dict):
            section = raw
    enabled = bool(section.get("enabled", True))
    start = _parse_hhmm(str(section.get("start", DEFAULT_CHEAP_WINDOW_START)))
    end = _parse_hhmm(str(section.get("end", DEFAULT_CHEAP_WINDOW_END)))
    if start is None:
        logger.warning(
            "priority_window: invalid start=%r; using default %s",
            section.get("start"),
            DEFAULT_CHEAP_WINDOW_START,
        )
        start = _parse_hhmm(DEFAULT_CHEAP_WINDOW_START)
    if end is None:
        logger.warning(
            "priority_window: invalid end=%r; using default %s",
            section.get("end"),
            DEFAULT_CHEAP_WINDOW_END,
        )
        end = _parse_hhmm(DEFAULT_CHEAP_WINDOW_END)
    return {"enabled": enabled, "start": start, "end": end}


def in_cheap_window(
    server_config: dict | None = None,
    now: datetime | None = None,
) -> bool:
    """Whether *now* (default: current local time) falls inside the cheap window.

    The window is half-open ``[start, end)`` and wraps across midnight when
    ``start > end`` (e.g. ``22:00–06:00``). Returns False when the window is
    disabled or malformed (a broken window never blocks or re-routes).
    """
    cfg = cheap_window_config(server_config)
    if not cfg["enabled"]:
        return False
    current = (now if now is not None else datetime.now()).time()
    start, end = cfg["start"], cfg["end"]
    if start <= end:
        return start <= current < end
    # Overnight wrap: at/after start, or before end.
    return current >= start or current < end


def effective_priority(
    header_value: Any,
    server_config: dict | None = None,
    now: datetime | None = None,
) -> str:
    """Compute the effective priority for a request (AC1).

    The parsed header priority, capped to ``low`` while the cheap window is
    active — the header value itself is unmodified and no deferral is
    applied (a spoofed ``high`` at 03:00 still routes as ``low``).
    """
    priority = parse_priority(header_value)
    if in_cheap_window(server_config, now=now):
        return PRIORITY_LOW
    return priority


def priority_from_headers(
    headers,
    server_config: dict | None = None,
    now: datetime | None = None,
) -> str:
    """Effective priority read from a request's header mapping.

    *headers* may be a Starlette ``Headers`` object, a plain dict, or an
    object exposing ``.get`` — the lookup is case-insensitive for dict-like
    headers (Starlette already is; a plain dict is normalised).
    """
    value = None
    try:
        if hasattr(headers, "get"):
            value = headers.get(PRIORITY_HEADER)
            if value is None:
                # Plain dicts are case-sensitive; normalise the key.
                lower = {str(k).lower(): v for k, v in headers.items()}
                value = lower.get(PRIORITY_HEADER.lower())
    except Exception:
        logger.debug("priority: unable to read X-Priority header", exc_info=True)
        value = None
    return effective_priority(value, server_config, now=now)


def set_request_priority(request, priority: str) -> None:
    """Stamp the effective priority on the request (``request.state``).

    Decision points read it via :func:`request_priority` so the cheap-window
    cap computed at the top level is honoured consistently across the whole
    request cycle (never recomputed with a different clock).
    """
    try:
        if not hasattr(request, "state"):
            return
        request.state.priority = priority
    except Exception:
        logger.debug("priority: unable to stamp request state", exc_info=True)


def request_priority(request, server_config: dict | None = None) -> str:
    """Effective priority for *request* (stamped value, else recomputed).

    Falls back to recomputing from the request headers when no stamp exists
    (e.g. a dispatch path that did not go through the top-level endpoint).
    """
    try:
        stamped = getattr(request.state, "priority", None)
        if stamped in VALID_PRIORITIES:
            return stamped
    except Exception:
        pass
    try:
        return priority_from_headers(getattr(request, "headers", None), server_config)
    except Exception:
        return DEFAULT_PRIORITY


# ---------------------------------------------------------------------------
# Priority routing profile (AC3)
# ---------------------------------------------------------------------------


def priority_routing_profile(
    priority: str,
    server_config: dict | None = None,
) -> dict:
    """Resolve the per-priority routing knobs (AC3).

    Returns a dict with:

    - ``queue`` (bool) — whether the request enters the bounded contention
      queue when local slots are busy:
        * ``high``: never queues (immediate remote fallback).
        * ``low``: always queues (bounded by the configured caps), preferring
          a local slot over a paid remote call.
        * ``medium``: today's config-driven behaviour (``contention_queue_
          policy == "queue"`` in the merged base config).
    - ``economic_bypass_serves_local`` (bool) — whether an economic cold-cache
      ``large_context_bypass`` is recovered locally (served local / queued)
      instead of skipped:
        * ``high``: False (fast-mode semantics — bypass routes remote).
        * ``low``: True (cheap-mode semantics — recover locally).
        * ``medium``: the merged base config flag
          (``local_large_context_economic_bypass_serves_local``).
    - ``warm_remote_ok_queue`` (bool) — whether a ``remote-ok`` request with
      measured warm local-cache evidence may wait in the contention queue for
      a local slot. True at every priority: the warm-cache wait supersedes the
      ``high`` never-queue rule for this case only (work sessions send
      ``priority=high`` and no preference header, LP-0MXW0AKJB000VA4E). Its
      budget is ``remote_ok_warm_queue_max_wait_seconds``; ``0`` disables the
      exception.

    Paid-tier invariant for ``low`` (LP-0MVF17VP70053JXX, relaxed by
    LP-0MVY8REC80097HI0): ``low`` never *prefers* a paid remote tier — local
    is preferred, then the free tier — but it is no longer forbidden from
    spending at all. Once the free tier is exhausted the chain continues into
    the ``opencode-go`` entries, which are only eligible inside their own
    off-peak ``available_times`` (UTC) windows, and then into the
    business-hours paid tail ``munitoai`` (UTC 10:00-23:00) →
    ``deepseek-flash`` (reachable at ``low`` since LP-0MVY8REC80097HI0, so
    low-priority requests keep a paid fallback when the free tier is
    quarantined and the opencode accounts are quota-exhausted). The cheap
    priority window is local ``Europe/Dublin`` 01:00-10:00 (= UTC
    00:00-09:00) while the opencode windows are UTC 00:00-01:00, 04:00-06:00
    and 10:00-00:00, so the opencode exception adds capacity in ~3 of the 9
    cheap hours; outside those windows the paid tail absorbs overflow. Within
    the UTC 01:00-04:00 and 06:00-10:00 gaps the opencode entries are
    skipped (the windows are never widened to close them) but the paid tiers
    remain eligible as the final fallback; ``munitoai``'s own window
    (10:00-23:00 UTC, paid spend confined to business hours) leaves the
    UTC 01:00-04:00 and 06:00-10:00 gaps to ``deepseek-flash``'s windows, so
    neither paid tier is reachable at those times, and overflow is deferred
    (chain-hold) or refused by the queue budget.

    ``low`` failover capacity vs resiliency:

    - rate-limit (429) failures are quarantined per API-key account
      (``_usage_limit_account_key`` = ``api_key_env@endpoint``), so the three
      ``opencode-go`` entries carry independent quota and give 3x rate-limit
      capacity;
    - 5xx/stall failures are quarantined per failure domain
      (``_failure_domain_key`` = ``endpoint:model``), so the three entries
      share ONE domain and do **not** give 3x outage resilience — the chain
      skips straight past them during an opencode outage.

    Unknown priorities fall back to medium (defence in depth).
    """
    priority = parse_priority(priority)
    if priority == PRIORITY_HIGH:
        return {
            "queue": False,
            "economic_bypass_serves_local": False,
            "warm_remote_ok_queue": True,
        }
    if priority == PRIORITY_LOW:
        return {
            "queue": True,
            "economic_bypass_serves_local": True,
            "warm_remote_ok_queue": True,
        }
    server_config = server_config or {}
    policy = str(
        server_config.get("contention_queue_policy", "fallback") or "fallback"
    ).strip().lower()
    economic = bool(
        server_config.get("local_large_context_economic_bypass_serves_local", False)
    )
    return {
        "queue": policy == "queue",
        "economic_bypass_serves_local": economic,
        "warm_remote_ok_queue": True,
    }


# ---------------------------------------------------------------------------
# Per-model priority provider chains (AC2)
# ---------------------------------------------------------------------------


def provider_chain_for_priority(
    model_config: dict, priority: str
) -> list[dict]:
    """Provider chain selected by *priority* for *model_config* (AC2).

    The chain is a filter over the model's own ``providers`` list, in list
    order — no name lookup, rank table or monotonicity assumption:

        chain(P) = [p for p in providers if P in p["priorities"]]

    A model whose providers declare no ``priorities`` anywhere is
    **unlabelled** and keeps the legacy behaviour: every provider eligible
    for every priority (the full ``providers`` list — what ``embed`` /
    ``private`` use). A **labelled** model yields the filtered
    chain as-is: an empty result is returned as ``[]`` and is **never**
    widened to the full list (LP-0MVGPZWY0001JD1D AC11); a config validator
    (``validate_priority_config``) rejects the shapes that would leave a
    labelled model with no provider for a priority.
    """
    priority = parse_priority(priority)
    raw = list(model_config.get("providers") or [])
    entries = [p for p in raw if isinstance(p, dict)]
    if not any("priorities" in p for p in entries):
        return raw
    return [
        p
        for p in entries
        if priority
        in [str(label).strip().lower() for label in (p.get("priorities") or [])]
    ]


def local_preference_for_request(request) -> str:
    """Return the request's resolved ``X-Local-Preference`` value.

    LP-0MVIKPCSG002B0NL: the header is additive — a missing or unknown value
    resolves to ``admission_reserve.DEFAULT_PREFERENCE`` rather than being
    rejected (AC8). The parsed value is cached on the request so every routing
    decision in the same request agrees.

    The resolved value selects *pinning*, never *stripping*
    (LP-0MVUH9OYZ007GMWF AC1): ``local-preferred`` pins a deferrable request to
    the local route, and every other live value — including ``remote-ok`` —
    lets the request fall through to the next provider. ``remote-ok`` is a
    historic name: it means *"local allowed, remote acceptable"*, not
    *"remote only"*.
    """
    cached = getattr(request, "_local_preference", None)
    if cached:
        return cached
    # One canonical parser and one fallback value: the vocabulary (and the
    # legacy-alias normalisation) lives in ``admission_reserve`` only
    # (LP-0MVSHWYVE005MS16 AC4).
    from proxy.admission_reserve import (
        DEFAULT_PREFERENCE,
        LocalPreferenceRetiredError,
        parse_preference,
    )

    try:
        preference = parse_preference(getattr(request, "headers", {}) or {})
    except LocalPreferenceRetiredError:
        # A retired value must never be resolved here: the request entry points
        # reject it with a 400 before routing (LP-0MVUH9PAZ002UAPA AC1), so a
        # raise reaching this point means the vocabulary was bypassed and the
        # caller must see it rather than inherit a silent demotion.
        raise
    except Exception:
        preference = DEFAULT_PREFERENCE
    try:
        setattr(request, "_local_preference", preference)
    except Exception:
        pass
    return preference


def apply_local_preference(
    chain: list[dict], preference: str, verdict: str | None = None
) -> list[dict]:
    """Filter *chain* by the request's **capacity verdict**.

    This is the single chain filter: exactly one comprehension removes
    ``type: local`` entries, and there is exactly one stripping reason
    (LP-0MVSM06LB001PRU4 AC4).

    * **``too_large`` (by capacity).** A verdict of
      :data:`proxy.admission_reserve.CAPACITY_TOO_LARGE` means the prompt
      outgrows the local serving envelope, so waiting cannot help: the local
      entry is removed and the remote tiers serve the request with no local
      attempt, no queueing and no local capacity 429 (parent AC4). Any other
      verdict (``deferrable``, ``None``) leaves the chain untouched: a
      fits-local request is never promoted to a paid provider.
    * **No preference strips** (LP-0MVUH9OYZ007GMWF AC1). ``remote-ok`` keeps
      the local entry: the value means *"local allowed, remote acceptable"*,
      not *"remote only"*, and the historic name records the opposite of the
      shipped behaviour — a preference strip used to remove every local entry
      here. Do not restore one: a preference may never empty a chain (parent
      AC16), and the local route must be attempted exactly as a headerless
      request attempts it. The difference between the live values is enforced
      at the admission decision instead: a pinned, ``deferrable``
      ``local-preferred`` request is answered with the retryable 429 rather
      than falling through to a remote provider (LP-0MVSHXTLS000VMLE), and a
      ``remote-ok`` request that cannot be served locally *right now* steps to
      the next provider without queueing (parent AC20).

    Remote-less carve-out: capacity stripping never *manufactures* an empty
    chain. When every entry is ``type: local`` (a ``private`` model) the chain
    is returned intact, so its existing local attempt / deferral / refusal
    behaviour applies and the exhaustion path is never reached through this
    filter (parent assumption A5/A6).

    Args:
        chain: The priority-selected provider chain.
        preference: The resolved ``X-Local-Preference`` value. Retained so the
            filter stays the single chain-filtering entry point for every
            caller and its routing decision remains attributable to the
            parsed intent; it no longer selects a strip.
        verdict: The request's capacity verdict, when one has been computed.
            ``None`` keeps the verdict-free behaviour of
            :func:`effective_chain_for_request` (the verdict needs the routing
            estimate, which only the dispatch cycle can produce).

    Returns:
        The (possibly filtered) chain. An unchanged chain is returned as the
        *same list object*, so a caller can detect "nothing stripped".
    """
    from proxy.admission_reserve import CAPACITY_TOO_LARGE

    if verdict != CAPACITY_TOO_LARGE:
        return chain
    filtered = [
        entry
        for entry in chain
        if not (isinstance(entry, dict) and entry.get("type") == "local")
    ]
    if not filtered:
        # Remote-less chain: stripping would leave nothing to serve the
        # request, so keep the local route and its existing exit behaviour.
        return chain
    return filtered


def effective_chain_for_request(
    request, model_config: dict, server_config: dict | None = None
) -> list[dict]:
    """Provider chain for *request*: effective priority → ``providers``.

    Convenience used by the dispatch cycles: computes the effective priority
    (cheap-window capped), stamps it on the request, and returns the
    priority-selected provider chain. The chain filter is applied last, and it
    strips only for capacity: **no** ``X-Local-Preference`` value removes a
    local entry (LP-0MVUH9OYZ007GMWF AC1), so a ``remote-ok`` request sees the
    same chain a headerless request sees.

    No capacity verdict is applied here: classifying a request as
    ``too_large`` needs the routing estimate, which is built after this call.
    The dispatch cycles therefore re-apply this filter with the verdict once
    the estimate exists (LP-0MVSM06LB001PRU4) — same filter, second reason.

    A labelled model's filtered chain is returned as-is, including when it is
    empty: it is never widened back to the full ``providers`` list
    (LP-0MVGPZWY0001JD1D AC11).
    """
    priority = request_priority(request, server_config)
    set_request_priority(request, priority)
    chain = provider_chain_for_priority(model_config, priority)
    return apply_local_preference(chain, local_preference_for_request(request))
