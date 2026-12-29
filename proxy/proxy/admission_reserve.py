
# <!-- REFACTOR-LP-0MVIR51KL0096QOB
# smell: unused_import
# severity: critical
# description: Local variable `_expired` referenced before assignment
# -->
"""Atomic local-admission reservations (LP-0MVIKPCSG002B0NL).

A client that wants to keep its work local can *claim* local capacity for a
specific request before sending it.  ``POST /llama/local/reserve`` evaluates
the request with the **same** occupancy-aware estimator the admission guard
uses (``prefill_eta.evaluate_admission``) and, when the projected wait fits the
caller's budget, returns a short-TTL, single-use ticket. A follow-up request
carrying ``X-Local-Reservation: <id>`` then dispatches without re-checking or
queueing.

Why a handshake: polling ``/llama/local/status`` and then sending is racy —
N clients can observe the same idle window and all queue behind the same
serialised prefill gate (queue depth reached 7 while the status payload still
reported 2 available slots). A reservation is a serialised decision, i.e. a
gate ticket, taken *before* the work is sent.

Design constraints (from the work item):

- The verdict comes from ``prefill_eta`` — this module never duplicates ETA
  maths. ``busy_slots`` / ``in_flight_prefills`` are supplied by the caller so
  the reserve verdict and the guard verdict are identical for identical inputs.
- One budget, one resolver: the number the verdict is priced against is
  ``prefill_eta.wait_budget_seconds(config, priority)`` (the contention-queue
  max wait, 30 s in the shipped config since LP-0MVT1146V007WXA4) — the same
  number the admission guard compares against. This module holds no budget
  constant and applies no per-call default.
- Fail-open: an inert (uncalibrated) guard admits. A refusal requires a
  calibrated verdict against a real budget.
- Tickets are TTL-bound (default 10 s, capped at 60 s), single-use and
  cancellable. A stale/missing ticket falls back to the ordinary path — never
  a hard failure.
- Ticket IDs are unpredictable (24 random bytes).
- Dispatch-class probe (LP-0MXAH58K7007QJD6): a caller may pass an open
  vocabulary ``kind`` (``audit``, ``implement``, …) and/or an explicit
  ``min_free_slots``. The proxy applies a *configured* per-kind minimum
  free-slot floor and echoes ``kind_applied`` / ``min_free_slots_applied`` /
  ``free_slots`` / ``admission_bound_s`` on every verdict. An unknown or
  absent kind applies floor 0 — fail open — so a consumer can ship before the
  proxy learns its vocabulary. The floor is compared against the free-slot
  count the caller's occupancy probe already produced; it is not a second
  capacity model and never re-prices the prompt.
"""

from __future__ import annotations

import logging
import secrets
import time
from dataclasses import dataclass, field, replace
from typing import Any

from proxy.prefill_eta import (
    REASON_DEADLINE_CAPACITY,
    AdmissionDecision,
    _server_config,
    evaluate_admission,
    suggested_retry_after_seconds,
    wait_budget_seconds,
)

logger = logging.getLogger("llama-proxy")

#: Config key holding the per-dispatch-class minimum free-slot floor map
#: (``server.local_dispatch_kind_min_free_slots``). A dispatch class absent from
#: the map (or an absent/unknown ``kind``) resolves floor 0 — fail open — so a
#: consumer can ship before the proxy learns its vocabulary (LP-0MXAH58K7007QJD6).
KIND_FLOORS_KEY = "local_dispatch_kind_min_free_slots"

#: Reason token for a refusal caused solely by a dispatch class's minimum
#: free-slot floor (the pool has fewer free slots than the class needs). It is
#: a *temporal* capacity verdict (waiting can help), so the shared
#: :func:`local_capacity_verdict` classifies it ``deferrable``.
REASON_SLOT_FLOOR = "min_free_slots_unmet"

#: Default and maximum ticket lifetime (seconds).
DEFAULT_RESERVE_TTL_SECONDS = 10
MAX_RESERVE_TTL_SECONDS = 60

#: Sliding window (seconds) during which repeated ``reserve`` calls for the
#: SAME caller and request signature reuse one pending (unused) ticket instead
#: of minting a new one (LP-0MXRHA6FE004T3X6). The window is refreshed by every
#: repeat, so a per-tick retry storm collapses onto a single pending ticket
#: while it is unconsumed, yet a caller that goes away leaves the ticket to
#: expire normally and the key lapses after this window.
PENDING_REUSE_WINDOW_SECONDS = 600

#: Canonical ``X-Local-Preference`` values (AC2 of the work item).
#:
#: ``local-preferred`` is the **canonical pin-local value**: the client asks
#: that its request never be moved to a remote provider while local can serve
#: it (the deferral/timing semantics live outside this vocabulary module).
#: ``remote-ok`` is the **default**: it keeps the local route and normally does
#: not wait for it (a warm-cache request may wait up to
#: ``remote_ok_warm_queue_max_wait_seconds``, LP-0MXW0AKJB000VA4E), so it is
#: reached by an absent header and by any unknown value.
#: ``prefer-local`` is retired (a ``400`` before routing,
#: LP-0MVUH9PUU005HVS4) and survives only as a
#: :data:`RETIRED_PREFERENCES` entry.
#:
#: ``remote-ok`` is a **historic name** (LP-0MVUH9OYZ007GMWF AC1): it means
#: *"local allowed, remote acceptable"* — the local entry stays in the chain
#: and is attempted exactly as a headerless request attempts it, and a request
#: that cannot be served locally *right now* steps straight to the next
#: provider without queueing (except a measured warm-cache request, which waits
#: for bounded local capacity first). It does **not** mean "remote only"; no
#: preference strips the local route from a chain any more (only a
#: ``CAPACITY_TOO_LARGE`` verdict does).
PREF_LOCAL_PREFERRED = "local-preferred"
PREF_PREFER_LOCAL = "prefer-local"
PREF_REMOTE_OK = "remote-ok"

#: Deployed wire value **retired** by LP-0MVUH9PAZ002UAPA. It was a deprecated
#: alias of :data:`PREF_LOCAL_PREFERRED` (LP-0MVSHWYVE005MS16); it is now
#: withdrawn: an explicit request carrying it is refused with a stable ``400``
#: (:data:`RETIRED_PREFERENCE_CODE`) instead of being normalised — silently
#: re-interpreting it would deliver a policy the client did not ask for — and
#: instead of being resolved to the default, which would let a cost-capped
#: client be billed without consent (LP-0MVNU2KTK009D4AG). The constant stays
#: a first-class name so the retired-value table can never drift from it.
PREF_LOCAL_ONLY = "local-only"

#: Stable machine-readable code carried by a retired-value rejection body
#: (parent AC1). Clients branch on this, not on the prose.
RETIRED_PREFERENCE_CODE = "local_preference_retired"

#: ``retired value -> live successors``. The **single** table a rejection body
#: and its log line are both built from, so the two observability surfaces
#: cannot drift apart. A retired value is never normalised and never resolved
#: to :data:`DEFAULT_PREFERENCE` (fail closed).
RETIRED_PREFERENCES: dict[str, tuple[str, ...]] = {
    PREF_LOCAL_ONLY: (PREF_LOCAL_PREFERRED,),
    # ``prefer-local`` was the default until LP-0MVUH9PUU005HVS4. It meant
    # "wait for local while the request fits", which is now expressed by the
    # explicit ``local-preferred``; the new default (``remote-ok``) means
    # "take local only when it is free *right now*". Silently re-interpreting
    # one as the other would deliver a materially different policy with no
    # signal — a client relying on the queue wait would start paying for
    # remote dispatch — so an explicit ``prefer-local`` is a loud 400.
    PREF_PREFER_LOCAL: (PREF_LOCAL_PREFERRED, PREF_REMOTE_OK),
}

#: ``alias -> canonical value``. Empty since the last alias was retired
#: (LP-0MVUH9PAZ002UAPA); kept as the single normalisation seam that
#: :func:`parse_preference` consults, so a future alias has exactly one place
#: to live and the removal is directly assertable.
LEGACY_PREFERENCE_ALIASES: dict[str, str] = {}

#: Exactly two live values (parent AC21): the pin-local intent and the
#: default. ``prefer-local`` is withdrawn (see
#: :data:`RETIRED_PREFERENCES`).
VALID_PREFERENCES = (PREF_LOCAL_PREFERRED, PREF_REMOTE_OK)

#: The default an absent header (and any genuinely unknown value) resolves to.
#: ``remote-ok`` is the *historic* name for "local allowed, remote acceptable":
#: the local route is attempted when a slot is free, and when it cannot serve
#: the request right now the request steps straight to the next provider with
#: no queueing, no deferral and no local-capacity refusal (parent AC20/AC21).
DEFAULT_PREFERENCE = PREF_REMOTE_OK


class LocalPreferenceRetiredError(ValueError):
    """A **withdrawn** ``X-Local-Preference`` value was requested.

    Raised by :func:`parse_preference` so the retirement fails *closed*: no
    caller can silently fall back to a live value for a value the client asked
    for and the proxy no longer honours. The request entry points convert this
    into the stable ``400`` built by :func:`retired_preference_body` **before**
    any routing, queueing, lease or dispatch state is written.

    Attributes:
        value: The retired value the client sent (normalised: stripped and
            lower-cased, exactly as the parse site compares it).
        successors: The live values that replace it, in preference order.
    """

    def __init__(self, value: str, successors: tuple[str, ...]) -> None:
        self.value = value
        self.successors = successors
        super().__init__(
            f"X-Local-Preference={value!r} is retired; send "
            + " or ".join(repr(successor) for successor in successors)
        )


def retired_preference_body(exc: LocalPreferenceRetiredError) -> dict[str, Any]:
    """Stable JSON body for a retired-value rejection (parent AC1).

    The three keys are the contract a client may branch on: ``error`` (human
    summary), ``code`` (machine-readable, :data:`RETIRED_PREFERENCE_CODE`) and
    ``detail``, which names every live successor **and** tells a
    zero-remote-spend client that the guarantee is a chain property, not a
    preference value (parent assumption A4).
    """
    successors = ", ".join(repr(successor) for successor in exc.successors)
    return {
        "error": "X-Local-Preference value is retired",
        "code": RETIRED_PREFERENCE_CODE,
        "detail": (
            f"X-Local-Preference {exc.value!r} is retired and is no longer "
            f"accepted; send {successors} instead. A client that must never "
            "spend remote budget should pin a chain with no remote entries "
            "(e.g. the private model) rather than a preference value."
        ),
    }

HEADER_PREFERENCE = "x-local-preference"
HEADER_RESERVATION = "x-local-reservation"
HEADER_ROUTE = "X-Local-Route"
HEADER_FALLBACK_REASON = "X-Local-Fallback-Reason"

#: Marker a local 5xx carries when the router released the dispatch for a
#: *reason* that says nothing about local's health (LP-0MVWFKESK0005G61). The
#: value is a canonical token from :data:`LOCAL_FALLBACK_REASON_TOKENS`, so the
#: fallback loop can defer the one request instead of quarantining the whole
#: local entry for every session. Additive: the header is absent from every
#: other backend error, which therefore stays byte-identical.
HEADER_LOCAL_DISPATCH_REASON = "X-Local-Dispatch-Reason"

#: Attribute carrying the same marker on the response object itself, so a
#: response whose header was dropped in transit (proxy hop, response rebuild)
#: stays attributable instead of silently re-enabling the entry quarantine.
LOCAL_DISPATCH_REASON_ATTR = "local_dispatch_reason"

# ---------------------------------------------------------------------------
# Canonical local-route-exit reason tokens (LP-0MVRMC1W6003MV3Y AC1)
#
# One table is the single source of truth for the ``X-Local-Fallback-Reason``
# header, the ``reason=`` fields of the routing log lines and the refusal body
# ``reason``: an exit that records anything else (or a new exit that records
# nothing) fails loudly through :func:`canonical_local_fallback_reason`
# instead of silently drifting between the three observability surfaces.
#
# The 2026-10-25 incident was exactly that drift: chain-resolution skips
# (cooldown / quota / usage-limit reset / ``available_times`` window) and the
# lease-active ``continue`` left no reason on the request, so a pin-local
# refusal (the header was then spelled ``local-only``) reported the generic
# ``local_route_unavailable`` instead of why local was unavailable.
# ---------------------------------------------------------------------------

#: Tokens a local-route exit may stamp on a request. Chain-resolution skips
#: record the *local* token (a remote entry's cooldown must never mint a local
#: fallback reason); the lease token names expected local contention; the last
#: two are the structural refusals used when there was no local route at all
#: or an exit left no reason behind.
#: Reason token of a *bounded-deferral* promotion: the session spent its
#: retryable-refusal budget, so the pin was declined and a remote tier served
#: the request (LP-0MVUH9PL0005PW90). Distinct from a ``too_large`` promotion,
#: which means the prompt could never fit local.
LOCAL_FALLBACK_DEFERRAL_EXHAUSTED = "deferral_refusals_exhausted"

#: Reason token of a ``too_large`` promotion (LP-0MXMHWQ77004W6LY): the prompt
#: cannot fit the local route, so the request is served remotely. The promotion
#: stamp at ``provider.py`` used to set the outcome without recording any reason,
#: so the per-request outcome line read ``outcome=promoted reason=none`` and the
#: largest lost-local class was unattributable — measured 2026-12-14: 27-72
#: promoted-with-no-reason events per half hour, the biggest bucket in the
#: remote-routing breakdown.
LOCAL_FALLBACK_TOO_LARGE = "too_large"

LOCAL_FALLBACK_REASON_TOKENS: frozenset[str] = frozenset(
    {
        # Chain resolution (``_resolve_provider_with_exclusions``).
        "local_provider_cooldown",
        "quota_hard_stop",
        "usage_limit_reset_pending",
        "outside_available_window",
        # Lease-active continue: expected contention, not a provider failure.
        "local_lease_active",
        # Reason-scoped local 5xx release (LP-0MVWFKESK0005G61): the measured
        # cache-deficit abort is a verdict on the *prompt*, not on local's
        # health, so it is deferred rather than quarantined. Mirrors
        # ``measured_cache_abort.MEASURED_CACHE_DEFICIT_REASON``.
        "measured_cache_deficit",
        # Thrash-gate refusals (LP-0MVXSSYTN001TBW5): the router's post-deadline
        # local gate refused *this* dispatch either because this very request
        # already had a local dispatch cancelled post-deadline
        # (``post_deadline_terminal``) or because the session/prompt is inside
        # its post-deadline window (``prefill_thrash_cooldown``). Both are
        # verdicts on the request/prompt, not on local's health, so the 503 they
        # return joins the non-quarantining deferral set instead of cooling the
        # whole entry for every session.
        "post_deadline_terminal",
        "prefill_thrash_cooldown",
        # Watchdog-terminal refusal (LP-0MXQ2WV9U0064JR1): the prefill watchdog
        # released this request's dispatch before a first byte
        # (``prefill_eta_exceeded`` / ``prefill_stalled`` /
        # ``prefill_max_exceeded``). Local is terminal for that request/turn —
        # a verdict on the request, not on local's health — so the refusal is a
        # non-quarantining deferral. Mirrors
        # ``router_helpers.LOCAL_GATE_REASON_WATCHDOG_TERMINAL``.
        "watchdog_terminal",
        # Structural refusals.
        "local_only_no_local_route",
        "local_route_unavailable",
        # Bounded deferral (LP-0MVUH9PL0005PW90): the session spent its
        # retryable-refusal budget, so the pin is declined and a remote tier
        # serves the request. Distinct from ``local_route_unavailable`` and
        # from the ``too_large`` promotion, so client, header and log can all
        # tell "we stopped waiting for you" from "your prompt cannot fit".
        LOCAL_FALLBACK_DEFERRAL_EXHAUSTED,
        # Prompt-too-large promotion (LP-0MXMHWQ77004W6LY): the prompt can never
        # fit local, so the request is promoted rather than deferred. Distinct
        # from the deferral token so the log tells "stop waiting" from "cannot
        # fit".
        LOCAL_FALLBACK_TOO_LARGE,
    }
)


def local_dispatch_reason(response: Any) -> str | None:
    """Return the local-dispatch reason marker carried by *response*, if any.

    The router stamps the marker twice — as
    :data:`HEADER_LOCAL_DISPATCH_REASON` on the wire and as
    :data:`LOCAL_DISPATCH_REASON_ATTR` on the response object — so a header lost
    in transit can never silently re-enable an entry quarantine the reason does
    not justify. The in-process half is read first.

    Never raises: marker sniffing must not break fallback routing.
    """
    try:
        marker = getattr(response, LOCAL_DISPATCH_REASON_ATTR, None)
    except Exception:  # pragma: no cover - exotic response stand-ins
        marker = None
    if isinstance(marker, str) and marker:
        return marker

    try:
        headers = getattr(response, "headers", None) or {}
    except Exception:  # pragma: no cover - exotic response stand-ins
        return None
    try:
        marker = headers.get(HEADER_LOCAL_DISPATCH_REASON)
    except Exception:  # pragma: no cover - exotic header containers
        marker = None
    if isinstance(marker, str) and marker:
        return marker
    try:
        for key, value in dict(headers).items():
            if str(key).lower() == HEADER_LOCAL_DISPATCH_REASON.lower():
                return value if isinstance(value, str) and value else None
    except Exception:  # pragma: no cover - exotic header containers
        return None
    return None


def canonical_local_fallback_reason(token: str) -> str:
    """Return *token* when it belongs to the canonical reason-token table.

    Raises:
        ValueError: *token* is not a canonical reason token. Callers that add
            a new local-route exit must canonicalise its token in
            :data:`LOCAL_FALLBACK_REASON_TOKENS` first, so the header, the
            ``reason=`` log field and the refusal body can never disagree.
    """
    if token not in LOCAL_FALLBACK_REASON_TOKENS:
        raise ValueError(
            f"unknown local-fallback reason token {token!r}; add it to "
            "admission_reserve.LOCAL_FALLBACK_REASON_TOKENS to canonicalise it"
        )
    return token


# ---------------------------------------------------------------------------
# Local-capacity verdict: ``deferrable`` vs ``too_large`` (LP-0MVSHX47F003XEIZ)
#
# One authoritative classification of *why* the local route cannot serve a
# request right now, so chain selection can distinguish "wait, a slot is
# coming" from "this prompt will never fit local".
#
# **Single-implementation contract.** Both dispatch cycles and the pin-local
# refusal builder call :func:`local_capacity_verdict`; ``provider.py`` must
# never re-derive this split. A second copy in the dispatcher would be a
# defect, not a local optimisation.
#
# The inputs are *already computed* by the caller — the
# :class:`proxy.prefill_eta.AdmissionDecision` and/or the raw values below.
# The helper never re-prices a prompt: no ETA maths, no token estimation and
# no second sizing model (parent assumption A1). The reason tokens themselves
# stay owned by ``prefill_eta`` and ``provider``; this module only classifies
# them (naming them locally would otherwise need a ``provider`` import, which
# would create an import cycle).
# ---------------------------------------------------------------------------

#: Verdict vocabulary — exactly these two values.
CAPACITY_DEFERRABLE = "deferrable"
CAPACITY_TOO_LARGE = "too_large"

CAPACITY_VERDICTS: frozenset[str] = frozenset(
    {CAPACITY_DEFERRABLE, CAPACITY_TOO_LARGE}
)

#: Reason tokens that describe a property of the request size: waiting cannot
#: help, so the caller may compact or fall through to a remote provider.
CAPACITY_TOO_LARGE_REASONS: frozenset[str] = frozenset(
    {
        # ``prefill_eta`` cold-prefill cap (``new_tokens > budget_tokens``).
        "prefill_budget_exceeded",
        # ``prefill_eta`` deadline token capacity (whole-prompt cold / measured
        # new tokens over ``deadline_capacity_tokens``, LP-0MW957RB3000ER79):
        # the request itself is too large to finish inside the deadline, so
        # waiting cannot help and a remote tier must serve it.
        "prefill_eta_exceeds_capacity",
        # Local context/size skip (router/priority and provider hard cap).
        "context_too_large",
    }
)


@dataclass(frozen=True)
class CapacityVerdict:
    """Why the local route cannot serve a request right now.

    Attributes:
        verdict: :data:`CAPACITY_DEFERRABLE` when the blocking reason is
            temporal (waiting can help, stay pinned to local) or
            :data:`CAPACITY_TOO_LARGE` when the request exceeds the local
            serving envelope (waiting cannot help).
        reason: The underlying reason token, preserved verbatim so the
            refusal body and log line can report *why*.
    """

    verdict: str
    reason: str | None = None


def _as_int(value: Any) -> int | None:
    """Return *value* as an ``int``, or ``None`` when it is not numeric."""
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _exceeds(value: Any, limit: Any) -> bool:
    """True when *value* is greater than an enabled (positive) *limit*.

    A missing value or a non-positive limit means the bound is disabled
    (``local_cold_prefill_budget_tokens: 0`` / unset context limit), so the
    comparison cannot fire and the verdict stays fail-safe.
    """
    value_int = _as_int(value)
    limit_int = _as_int(limit)
    if value_int is None or limit_int is None or limit_int <= 0:
        return False
    return value_int > limit_int


def local_capacity_verdict(
    decision: AdmissionDecision | None = None,
    *,
    reason: str | None = None,
    new_tokens: int | None = None,
    budget_tokens: int | None = None,
    estimated_tokens: int | None = None,
    context_limit: int | None = None,
    deadline_capacity_tokens: int | None = None,
    capacity_priced_tokens: int | None = None,
    deadline_capacity_calibrated: bool = False,
) -> CapacityVerdict:
    """Classify why the local route cannot serve this request right now.

    Classification rule table:

    =================== =====================================================
    Verdict             Trigger
    =================== =====================================================
    ``too_large``       The reason is ``prefill_budget_exceeded`` (the guard's
                        cold-prefill cap), ``prefill_eta_exceeds_capacity``
                        (the deadline token capacity) or ``context_too_large``
                        (the local context/size skip).
    ``too_large``       ``new_tokens > budget_tokens`` with ``budget_tokens >
                        0`` — the raw form of the cold-prefill cap.
    ``too_large``       ``estimated_tokens > context_limit`` with
                        ``context_limit > 0`` — the raw form of the size skip.
    ``too_large``       ``capacity_priced_tokens > deadline_capacity_tokens``
                        with ``deadline_capacity_calibrated`` — the raw form
                        of the deadline token capacity (LP-0MW957RB3000ER79),
                        and the same evidence read off the guard decision when
                        one is supplied. A calibrated capacity that is
                        exceeded is a request-property bound: waiting cannot
                        help, so it stays ``too_large`` even if a coarse
                        fallback reason is later recorded on the request
                        (LP-0MWFN1DIL002TTSP AC2).
    ``deferrable``      A temporal reason: ``eta_exceeds_budget``,
                        ``eta_exceeds_budget_direct``,
                        ``prefill_eta_exceeds_deadline``,
                        ``prefill_eta_exceeds_safety_budget``,
                        ``local_lease_active``, ``local_provider_cooldown``,
                        occupancy/busy-slot (``slot_exhaustion``), queue-expiry
                        (``fallback_after_queue``), ``model_loading`` or
                        stall/cooldown (``prefill_thrash_cooldown``). Waiting
                        can help, so the request stays pinned to local.
    ``deferrable``      Fail safe: an unknown or absent reason, or missing
                        inputs. Never promotes a fits-local request. An
                        uncalibrated deadline capacity is never enforced
                        (AC5 fail-open).
    =================== =====================================================

    Args:
        decision: The guard decision already computed by
            :func:`proxy.prefill_eta.evaluate_admission` (read-only input).
            The decision's own deadline-capacity evidence
            (``deadline_capacity_tokens`` / ``capacity_priced_tokens`` /
            ``deadline_capacity_calibrated``) is read when the caller does not
            supply it, so a capacity refusal can never be misclassified as
            deferrable through a coarse reason override.
        reason: A reason token for exits that produced no guard decision
            (non-guard temporal exits and routing/context skips). Overrides
            ``decision.reason`` when supplied — but the deadline-capacity
            evidence takes precedence over a reason override, because it
            describes a property of the request itself.
        new_tokens: New (uncached) tokens priced by the caller. Overrides
            ``decision.new_tokens`` when supplied.
        budget_tokens: The configured cold-prefill budget
            (``server.local_cold_prefill_budget_tokens``). Overrides
            ``decision.budget_tokens`` when supplied.
        estimated_tokens: The caller's prompt estimate for the local context
            bound (the same number the size skip compared).
        context_limit: The local model's context limit; ``0``/``None``
            disables the bound.
        deadline_capacity_tokens: The deadline token capacity
            (``floor(local_prefill_deadline_seconds * 1000 /
            cold_ms_per_token)``). Overrides ``decision.deadline_capacity_tokens``
            when supplied.
        capacity_priced_tokens: The token count priced against the deadline
            capacity (whole prompt cold when residency is unmeasured, else
            the measured new tokens). Overrides
            ``decision.capacity_priced_tokens`` when supplied.
        deadline_capacity_calibrated: Whether the cold window behind the
            capacity is calibrated. An uncalibrated bound is never enforced
            (AC5 fail-open); read from ``decision.deadline_capacity_calibrated``
            when the caller does not supply it.

    Returns:
        :class:`CapacityVerdict` carrying the verdict and the reason token
        (verbatim, or ``None`` when no reason was supplied).
    """
    resolved_reason = reason
    if resolved_reason is None and decision is not None:
        resolved_reason = decision.reason

    resolved_new_tokens = new_tokens
    if resolved_new_tokens is None and decision is not None:
        resolved_new_tokens = decision.new_tokens

    resolved_budget_tokens = budget_tokens
    if resolved_budget_tokens is None and decision is not None:
        resolved_budget_tokens = decision.budget_tokens

    resolved_capacity_tokens = deadline_capacity_tokens
    resolved_capacity_priced = capacity_priced_tokens
    resolved_capacity_calibrated = deadline_capacity_calibrated
    # Decision-form rescue (LP-0MWFN1DIL002TTSP AC2): when the guard itself
    # attributed the refusal to the deadline token capacity, its evidence must
    # survive a later coarse fallback reason (``local_admission_guard``) so a
    # capacity refusal is never rebuilt as ``deferrable`` with a retry timer.
    # Only a capacity-ATTRIBUTED decision rescues: when the deadline or its
    # safety budget fires on the same cold price the guard deliberately keeps
    # that temporal attribution (the capacity is redundant there,
    # LP-0MW957RB3000ER79), so reading its evidence would wrongly flip a
    # ``prefill_eta_exceeds_deadline`` refusal to ``too_large``.
    if decision is not None and decision.reason == REASON_DEADLINE_CAPACITY:
        if resolved_capacity_tokens is None:
            resolved_capacity_tokens = decision.deadline_capacity_tokens
        if resolved_capacity_priced is None:
            resolved_capacity_priced = decision.capacity_priced_tokens
        if not resolved_capacity_calibrated:
            resolved_capacity_calibrated = decision.deadline_capacity_calibrated

    too_large = (
        resolved_reason in CAPACITY_TOO_LARGE_REASONS
        or _exceeds(resolved_new_tokens, resolved_budget_tokens)
        or _exceeds(estimated_tokens, context_limit)
        or (
            resolved_capacity_calibrated
            and _exceeds(resolved_capacity_priced, resolved_capacity_tokens)
        )
    )

    return CapacityVerdict(
        verdict=CAPACITY_TOO_LARGE if too_large else CAPACITY_DEFERRABLE,
        reason=resolved_reason,
    )


@dataclass(frozen=True)
class Reservation:
    """One claimed local-admission ticket."""

    ticket_id: str
    estimated_tokens: int
    cached_ratio: float
    priority: str | None
    provider: str | None
    session_id: str | None
    created_at: float = field(default_factory=time.monotonic)
    ttl_seconds: float = DEFAULT_RESERVE_TTL_SECONDS
    #: Caller + request-signature key for pending-ticket idempotency; ``None``
    #: for callers without an identity (direct/test calls keep today's
    #: mint-per-call behaviour).
    idempotency_key: str | None = None
    #: Last time this ticket was returned to (or minted for) its caller; the
    #: sliding reuse window is measured from here.
    last_requested_at: float = field(default_factory=time.monotonic)

    @property
    def expires_at(self) -> float:
        return self.created_at + self.ttl_seconds

    def is_expired(self) -> bool:
        return time.monotonic() > self.expires_at


#: ``ticket_id -> Reservation``
_reservations: dict[str, Reservation] = {}
#: ``session_id -> ticket_id`` of that session's most recent claimed ticket.
_session_reservation: dict[str, str] = {}
#: Pending-ticket idempotency (LP-0MXRHA6FE004T3X6): the last reservation for
#: a caller + request-signature key, kept after expiry so a slow retry can
#: revive the SAME ticket until the sliding reuse window lapses.
_pending_by_key: dict[str, str] = {}
_pending_tickets: dict[str, Reservation] = {}
#: Observed-but-unused tickets (AC monitoring: "reserved-but-unused").
_issued = 0
_used = 0
_cancelled = 0
_expired = 0


def reset() -> None:
    """Clear all reservation state (test helper)."""
    global _issued, _used, _cancelled, _expired
    _reservations.clear()
    _session_reservation.clear()
    _pending_by_key.clear()
    _pending_tickets.clear()
    _issued = _used = _cancelled = _expired = 0


def stats() -> dict[str, int]:
    """Reservation counters for the status payload / monitoring."""
    return {
        "reserved_outstanding": len(_reservations),
        "reserved_issued": _issued,
        "reserved_used": _used,
        "reserved_cancelled": _cancelled,
        "reserved_expired": _expired,
    }


def _drop_pending(ticket_id: str) -> None:
    """Forget the pending-idempotency record for *ticket_id*."""
    reservation = _pending_tickets.pop(ticket_id, None)
    if reservation is not None and reservation.idempotency_key is not None:
        if _pending_by_key.get(reservation.idempotency_key) == ticket_id:
            del _pending_by_key[reservation.idempotency_key]


def _prune_pending(now: float) -> None:
    """Drop stale pending records whose ticket is no longer active."""
    for ticket_id, reservation in list(_pending_tickets.items()):
        if ticket_id in _reservations:
            continue
        if now - reservation.last_requested_at > PENDING_REUSE_WINDOW_SECONDS:
            _drop_pending(ticket_id)


def _prune_expired(now: float | None = None) -> None:
    """Drop expired tickets (and their session pointers).

    The pending-idempotency record is kept (until the sliding reuse window
    lapses) so a repeated reserve call can revive the SAME ticket instead of
    minting another one (LP-0MXRHA6FE004T3X6).
    """
    global _expired
    now = time.monotonic() if now is None else now
    for ticket_id, reservation in list(_reservations.items()):
        if now > reservation.expires_at:
            del _reservations[ticket_id]
            _expired += 1
            sid = reservation.session_id
            if sid and _session_reservation.get(sid) == ticket_id:
                del _session_reservation[sid]
    _prune_pending(now)


def _new_ticket_id() -> str:
    """Unpredictable ticket ID (security constraint: never guessable)."""
    return secrets.token_hex(24)


def _reservation_idempotency_key(
    *,
    session_id: str | None,
    client_key: str | None,
    model: str | None,
    priority: str | None,
    estimated_tokens: int,
    kind: str | None,
    min_free_slots: int,
) -> str | None:
    """Identify a caller's pending reservation request.

    A session id is the strongest identity. Otherwise the caller host plus the
    request signature (model / priority / token estimate / dispatch class) is
    used, so a dispatcher retrying the SAME candidate collapses onto one
    pending ticket while a different candidate or host still gets its own.
    Callers with no identity (direct unit calls) keep mint-per-call behaviour.
    """
    if session_id:
        return f"session:{session_id}"
    if not client_key:
        return None
    return "|".join(
        (
            f"client:{client_key}",
            f"model:{model or ''}",
            f"priority:{priority or ''}",
            f"tokens:{estimated_tokens}",
            f"kind:{kind or ''}",
            f"min_free_slots:{min_free_slots}",
        )
    )


def _normalise_kind(raw: Any) -> str | None:
    """Return the body's ``kind`` as a trimmed non-empty string, else ``None``."""
    if not isinstance(raw, str):
        return None
    return raw.strip() or None


def _resolve_kind_floor(
    config: dict | None,
    kind: str | None,
    explicit_min_free_slots: int | None,
) -> tuple[int, str | None]:
    """Resolve the minimum free-slot floor for a dispatch class.

    Precedence (LP-0MXAH58K7007QJD6 AC1/AC4):

    1. An explicit ``min_free_slots`` body field wins — a consumer with no
       registered kind can still ask the proxy for a floor.
    2. Otherwise the configured ``server.local_dispatch_kind_min_free_slots``
       entry for *kind*.
    3. Otherwise ``0`` — **fail open**: an unknown or absent ``kind`` never
       refuses on the floor alone and never turns the probe into a ``400``,
       so a consumer can ship before the proxy learns its vocabulary.

    Returns ``(min_free_slots_applied, kind_applied)`` where *kind_applied* is
    the normalised kind the floor was resolved for (or ``None``), echoed so a
    consumer can log exactly what the proxy applied. The floor is never a
    second capacity model: it is compared against the free-slot count the
    caller's occupancy probe already produced.
    """
    if explicit_min_free_slots is not None:
        return max(0, int(explicit_min_free_slots)), kind

    floors = _server_config(config).get(KIND_FLOORS_KEY)
    if kind is not None and isinstance(floors, dict):
        raw = floors.get(kind)
        if raw is not None:
            try:
                return max(0, int(raw)), kind
            except (TypeError, ValueError):
                # A malformed configured floor fails open to 0 (never a 400).
                return 0, kind
    return 0, kind


def _free_slots(total_slots: Any, busy_slots: Any) -> int | None:
    """Free local pool slots, or ``None`` when the pool size is unusable.

    A pure subtraction from the caller's occupancy probe: the pool size and the
    busy count are supplied by the same probe the admission guard uses, so this
    is not a second capacity model (AC5). ``None`` (never ``0``) is returned
    when the pool size is unknown, so a consumer cannot mistake "unknown" for
    "full".
    """
    try:
        total = int(total_slots or 0)
        busy = max(0, int(busy_slots or 0))
    except (TypeError, ValueError):
        return None
    if total <= 0:
        return None
    return max(0, total - busy)


def _dispatch_class_fields(
    *,
    free_slots: int | None,
    min_free_slots_applied: int,
    kind_applied: str | None,
    admission_bound_s: float | None,
) -> dict[str, Any]:
    """Additive dispatch-class echo fields carried by every verdict (AC3).

    ``free_slots``, ``min_free_slots_applied`` and ``kind_applied`` let a
    consumer log *why* a dispatch was refused without polling
    ``/llama/local/status``; ``admission_bound_s`` is the bound the guard
    actually compared the projected wait against for this decision (so a free
    gate and a busy gate report their own binding threshold). """
    return {
        "free_slots": free_slots,
        "min_free_slots_applied": min_free_slots_applied,
        "kind_applied": kind_applied,
        "admission_bound_s": admission_bound_s,
    }


# ---------------------------------------------------------------------------
# POST /llama/local/reserve
# ---------------------------------------------------------------------------

def reserve(
    body: dict[str, Any],
    config: dict,
    *,
    model: str | None = None,
    busy_slots: int = 0,
    in_flight_prefills: int = 0,
    occupant_prefill_seconds: float | None = None,
    total_slots: int = 0,
    measured_n_past: int | None = None,
    residency_measured: bool | None = None,
    client_key: str | None = None,
    gate_cached_ratio: float | None = None,
    gate_new_tokens: int | None = None,
) -> tuple[int, dict[str, Any]]:
    """Evaluate and (unless refused / dry-run) claim a reservation ticket.

    *busy_slots* / *in_flight_prefills* must come from the caller's occupancy
    probe so the verdict is identical to the admission guard's (AC7).
    *occupant_prefill_seconds* is the same measured remaining occupant service
    the guard prices (LP-0MVOFVCA2008DQVE) so the two verdicts cannot drift
    for identical live state. *total_slots* is the pool size reported by the
    same probe; it is used only to publish ``free_slots`` and to apply a
    dispatch class's minimum free-slot floor — never to re-derive an ETA
    (LP-0MXAH58K7007QJD6 AC5).

    A dispatch-class probe (LP-0MXAH58K7007QJD6) passes an optional ``kind``
    and/or ``min_free_slots``. The floor is resolved from
    ``server.local_dispatch_kind_min_free_slots`` (explicit ``min_free_slots``
    wins); an unknown/absent kind resolves floor 0 and is **fail open** — never
    a ``400`` and never a refusal on the floor alone. When ``free_slots`` is
    below the applied floor the probe refuses with reason
    :data:`REASON_SLOT_FLOOR`. With ``dry_run: true`` the verdict is returned
    and no ticket is claimed.

    Returns ``(status_code, payload)``.

    *measured_n_past* and *residency_measured* (LP-0MXN97TNG009A1KT AC1) are
    the residency facts the caller resolved the same way the in-loop admission
    guard does (``provider._resolve_eta_residency`` with the request's messages
    and the routing ratio). They are forwarded verbatim to
    ``evaluate_admission`` so a warm prompt the guard would admit is not priced
    cold by the probe. Absent them (``None``), the pre-existing rule is kept
    byte-for-byte: only a live reading counts as measured, and the whole prompt
    is priced cold otherwise.

    *client_key* identifies the calling host for pending-ticket idempotency
    (LP-0MXRHA6FE004T3X6): a repeated request for the SAME caller and request
    signature returns the outstanding unused ticket (``reused: true``) while
    that ticket is pending, refreshing its TTL instead of minting another.
    """
    _prune_expired()
    if not isinstance(body, dict):
        return 400, {"error": "invalid body", "admit": False}

    raw_tokens = body.get("estimated_tokens")
    if raw_tokens is None:
        return 400, {"error": "estimated_tokens is required", "admit": False}
    try:
        estimated_tokens = int(raw_tokens)
    except (TypeError, ValueError):
        return 400, {
            "error": "estimated_tokens must be a positive integer",
            "admit": False,
        }
    if estimated_tokens <= 0:
        return 400, {
            "error": "estimated_tokens must be a positive integer",
            "admit": False,
        }

    try:
        cached_ratio = min(1.0, max(0.0, float(body.get("cached_ratio") or 0.0)))
    except (TypeError, ValueError):
        cached_ratio = 0.0
    session_id = body.get("session_id") or None
    # Live-prefix agreement with the admission guard (LP-0MVN1IQTF0037WTG
    # AC1/AC3): when the residency view carries a *measured* reusable prefix
    # for this session it wins over the caller's prediction, so
    # ``POST /llama/local/reserve`` and ``_should_skip_local`` price the same
    # prefill from the same facts. Fail-open: no fresh view / no measurement
    # leaves today's body-supplied ratio untouched.
    cached_ratio, cached_ratio_source = _resolve_cached_ratio(
        cached_ratio, session_id, estimated_tokens
    )
    priority = body.get("priority") or None
    try:
        ttl = int(body.get("ttl_seconds", DEFAULT_RESERVE_TTL_SECONDS))
    except (TypeError, ValueError):
        ttl = DEFAULT_RESERVE_TTL_SECONDS
    ttl = max(1, min(MAX_RESERVE_TTL_SECONDS, ttl))
    dry_run = body.get("dry_run") is True

    # Dispatch-class floor (LP-0MXAH58K7007QJD6 AC1/AC4). The floor is resolved
    # once and echoed back on every verdict so a consumer can log what was
    # applied. An unknown/absent kind resolves floor 0 (fail open), so this is
    # purely additive for today's callers.
    kind = _normalise_kind(body.get("kind"))
    raw_min_free_slots = body.get("min_free_slots")
    explicit_min_free_slots: int | None = None
    if raw_min_free_slots is not None:
        try:
            explicit_min_free_slots = int(raw_min_free_slots)
        except (TypeError, ValueError):
            explicit_min_free_slots = -1
        if explicit_min_free_slots < 0:
            return 400, {
                "error": "min_free_slots must be a non-negative integer",
                "admit": False,
            }
    min_free_slots_applied, kind_applied = _resolve_kind_floor(
        config, kind, explicit_min_free_slots
    )
    free_slots = _free_slots(total_slots, busy_slots)

    decision = evaluate_admission(
        config,
        model,
        estimated_tokens,
        cached_ratio,
        priority,
        busy_slots=busy_slots,
        in_flight_prefills=in_flight_prefills,
        occupant_prefill_seconds=occupant_prefill_seconds,
        # Deadline token capacity (LP-0MW957RB3000ER79 AC3): a live residency
        # view (``source == "live"``) measured a reusable prefix, so the
        # measured new tokens are priced; a caller-supplied/predicted ratio is
        # not evidence and is priced as a cold whole prompt. An explicit
        # residency view from the caller (LP-0MXN97TNG009A1KT AC1) wins — it is
        # the same fact set the in-loop guard resolves — and absent it today's
        # live-only rule is unchanged.
        residency_measured=(
            residency_measured
            if residency_measured is not None
            else (cached_ratio_source == "live")
        ),
        measured_n_past=measured_n_past,
        # Gate warmth evidence handed off by the probe caller
        # (LP-0MXUAJRHO005ROMN): reconciles a gate-confirmed warm prompt
        # against an implausibly small residency measurement.
        gate_cached_ratio=gate_cached_ratio,
        gate_new_tokens=gate_new_tokens,
    )
    pricing_fields = _pricing_fields(decision)

    projected = (
        decision.projected_wait_seconds
        if decision.projected_wait_seconds is not None
        else float(decision.eta_prefill_seconds or 0.0)
    )
    admission_bound_s = (
        round(float(decision.bound_seconds), 1)
        if decision.bound_seconds is not None
        else None
    )
    class_fields = _dispatch_class_fields(
        free_slots=free_slots,
        min_free_slots_applied=min_free_slots_applied,
        kind_applied=kind_applied,
        admission_bound_s=admission_bound_s,
    )

    if not decision.admit:
        # The retry hint is the real overshoot over the enforced bound. A
        # never-queue class (``high``) now reports the enforced bound as its
        # budget on a temporal deferral (LP-0MXRHA5NO0051675), so its hint is
        # derived from the projected wait; every queueing priority keeps the
        # historical eta-minus-queue-budget formula byte-for-byte.
        hint_wait = decision.eta_prefill_seconds
        if (
            float(decision.budget_seconds or 0.0) > 0.0
            and wait_budget_seconds(config, priority) <= 0.0
        ):
            hint_wait = projected
        retry_after = suggested_retry_after_seconds(
            hint_wait, decision.budget_seconds
        )
        logger.info(
            "local_admission_reserve admit=false reason=%s projected_wait_s=%.1f "
            "budget_s=%.1f retry_after_s=%d busy_slots=%d session=%s "
            "pricing_basis=%s new_tokens=%d cold_budget_tokens=%d",
            decision.reason,
            projected,
            float(decision.budget_seconds or 0.0),
            retry_after,
            decision.busy_slots,
            session_id or "unknown",
            pricing_fields["pricing_basis"],
            pricing_fields["new_tokens"],
            pricing_fields["cold_budget_tokens"],
        )
        return 429, {
            "admit": False,
            "reason": decision.reason,
            "queue_eta_s": round(projected, 1),
            "budget_s": round(float(decision.budget_seconds or 0.0), 1),
            "retry_after_s": retry_after,
            "cached_ratio": round(cached_ratio, 4),
            "cached_ratio_source": cached_ratio_source,
            **pricing_fields,
            **class_fields,
        }

    # Dispatch-class pool floor (LP-0MXAH58K7007QJD6): the guard's ETA verdict
    # admitted, but the pool may still have fewer free slots than this class
    # requires (an audit needs room for the audit *and* the implement it
    # follows). This is a temporal capacity refusal — waiting can help — so it
    # defers without panicking a consumer. Floor 0 (unknown/absent kind) or an
    # unknown pool size never refuses here.
    if (
        free_slots is not None
        and min_free_slots_applied > 0
        and free_slots < min_free_slots_applied
    ):
        retry_after = suggested_retry_after_seconds(
            decision.eta_prefill_seconds, decision.budget_seconds
        )
        logger.info(
            "local_admission_reserve admit=false reason=%s kind=%s "
            "free_slots=%d min_free_slots=%d busy_slots=%d session=%s "
            "pricing_basis=%s new_tokens=%d cold_budget_tokens=%d",
            REASON_SLOT_FLOOR,
            kind_applied or "none",
            free_slots,
            min_free_slots_applied,
            decision.busy_slots,
            session_id or "unknown",
            pricing_fields["pricing_basis"],
            pricing_fields["new_tokens"],
            pricing_fields["cold_budget_tokens"],
        )
        return 429, {
            "admit": False,
            "reason": REASON_SLOT_FLOOR,
            "queue_eta_s": round(projected, 1),
            "budget_s": round(float(decision.budget_seconds or 0.0), 1),
            "retry_after_s": retry_after,
            "cached_ratio": round(cached_ratio, 4),
            "cached_ratio_source": cached_ratio_source,
            **pricing_fields,
            **class_fields,
        }

    if dry_run:
        return 200, {
            "admit": True,
            "dry_run": True,
            "reason": decision.reason,
            "projected_wait_s": round(projected, 1),
            "budget_s": (
                round(float(decision.budget_seconds or 0.0), 1)
                if decision.budget_seconds is not None
                else None
            ),
            "busy_slots": decision.busy_slots,
            "cached_ratio": round(cached_ratio, 4),
            "cached_ratio_source": cached_ratio_source,
            **pricing_fields,
            **class_fields,
        }

    global _issued, _expired
    idempotency_key = _reservation_idempotency_key(
        session_id=session_id,
        client_key=client_key,
        model=model,
        priority=priority,
        estimated_tokens=estimated_tokens,
        kind=kind_applied,
        min_free_slots=min_free_slots_applied,
    )
    now = time.monotonic()
    if idempotency_key is not None:
        pending_id = _pending_by_key.get(idempotency_key)
        pending = _pending_tickets.get(pending_id) if pending_id else None
        if pending is not None and (
            now - pending.last_requested_at <= PENDING_REUSE_WINDOW_SECONDS
        ):
            was_active = pending.ticket_id in _reservations
            refreshed = replace(
                pending,
                estimated_tokens=estimated_tokens,
                cached_ratio=cached_ratio,
                priority=priority,
                provider=model,
                session_id=session_id,
                created_at=now,
                ttl_seconds=float(ttl),
                last_requested_at=now,
            )
            _reservations[refreshed.ticket_id] = refreshed
            _pending_tickets[refreshed.ticket_id] = refreshed
            if session_id:
                _session_reservation[session_id] = refreshed.ticket_id
            if not was_active and _expired > 0:
                # The pending ticket had expired and been counted; reviving it
                # under the same id means it is no longer an expired ticket.
                _expired -= 1
            logger.info(
                "local_admission_reserve reused=true ticket=%s projected_wait_s=%.1f "
                "ttl_s=%d tokens=%d busy_slots=%d session=%s",
                refreshed.ticket_id,
                projected,
                ttl,
                estimated_tokens,
                decision.busy_slots,
                session_id or "unknown",
            )
            return 200, {
                "admit": True,
                "reservation_id": refreshed.ticket_id,
                "reused": True,
                "projected_wait_s": round(projected, 1),
                "ttl_s": ttl,
                "cached_ratio": round(cached_ratio, 4),
                "cached_ratio_source": cached_ratio_source,
                **pricing_fields,
                **class_fields,
            }
        if pending is not None:
            _drop_pending(pending.ticket_id)

    ticket_id = _new_ticket_id()
    reservation = Reservation(
        ticket_id=ticket_id,
        estimated_tokens=estimated_tokens,
        cached_ratio=cached_ratio,
        priority=priority,
        provider=model,
        session_id=session_id,
        created_at=now,
        ttl_seconds=float(ttl),
        idempotency_key=idempotency_key,
        last_requested_at=now,
    )
    _reservations[ticket_id] = reservation
    if idempotency_key is not None:
        _pending_by_key[idempotency_key] = ticket_id
        _pending_tickets[ticket_id] = reservation
    if session_id:
        _session_reservation[session_id] = ticket_id
    _issued += 1
    logger.info(
        "local_admission_reserve admit=true ticket=%s projected_wait_s=%.1f "
        "ttl_s=%d tokens=%d busy_slots=%d session=%s",
        ticket_id,
        projected,
        ttl,
        estimated_tokens,
        decision.busy_slots,
        session_id or "unknown",
    )
    return 200, {
        "admit": True,
        "reservation_id": ticket_id,
        "projected_wait_s": round(projected, 1),
        "ttl_s": ttl,
        "cached_ratio": round(cached_ratio, 4),
        "cached_ratio_source": cached_ratio_source,
        **pricing_fields,
        **class_fields,
    }


def _pricing_fields(decision: AdmissionDecision) -> dict[str, Any]:
    """The pricing basis a reserve verdict reports (LP-0MXN97TNG009A1KT AC3).

    Additive on every reserve line and payload so one grep of ``proxy.log``
    tells whether a refusal compared a measured price or a cold assumption,
    how many new tokens that price was, and against which configured cold
    budget. Derived from the decision (``prefill_eta`` owns the vocabulary) —
    never blank.
    """
    return {
        "pricing_basis": (
            getattr(decision, "pricing_basis", None) or "predicted"
        ),
        "new_tokens": int(getattr(decision, "new_tokens", 0) or 0),
        "cold_budget_tokens": int(
            getattr(decision, "cold_budget_tokens", 0) or 0
        ),
    }


def _resolve_cached_ratio(
    body_ratio: float, session_id: str | None, estimated_tokens: int
) -> tuple[float, str]:
    """Price the reusable prefix from the live residency view when possible.

    Returns ``(cached_ratio, source)`` where *source* is ``"live"`` when the
    cached ``/slots`` snapshot measured a reusable prefix for *session_id*,
    else ``"body"`` (the caller's own ``cached_ratio``) or ``"none"`` when
    the body carried no ratio at all.

    The measurement is the slot's **cached prefix** (``cached_prefix_tokens``:
    ``n_prompt_tokens_cache``, else ``n_past``), never
    ``n_prompt_tokens_processed`` — newly prefilled tokens are not reusable
    (LP-0MXUAJQS60060IO4).

    Fail-open by construction: an unknown/stale view, a session that owns no
    slot, or a slot that did not report a cached-prefix field all leave the
    caller's ratio in place (LP-0MVN1IQTF0037WTG AC1 fallback ladder).
    """
    if not session_id or estimated_tokens <= 0:
        return body_ratio, ("body" if body_ratio > 0.0 else "none")
    try:
        from proxy.residency import get_residency_view

        view = get_residency_view()
        if not view.known:
            return body_ratio, ("body" if body_ratio > 0.0 else "none")
        cached_prefix = view.cached_prefix_tokens_for_session(session_id)
    except Exception:
        return body_ratio, ("body" if body_ratio > 0.0 else "none")
    if cached_prefix is None:
        return body_ratio, ("body" if body_ratio > 0.0 else "none")
    reusable = min(int(cached_prefix), int(estimated_tokens))
    return min(1.0, max(0.0, reusable / float(estimated_tokens))), "live"


# ---------------------------------------------------------------------------
# Ticket lookup (follow-up request) and cancellation
# ---------------------------------------------------------------------------

def peek(ticket_id: str | None) -> Reservation | None:
    """Non-consuming lookup of *ticket_id* (expired tickets pruned).

    Lets the caller decide whether a ticket belongs to this gate before
    single-use consumption. Returns the reservation or ``None``.
    """
    if not ticket_id:
        return None
    _prune_expired()
    reservation = _reservations.get(ticket_id)
    if reservation is None:
        return None
    if reservation.is_expired():
        return None
    return reservation


def claim(ticket_id: str | None) -> Reservation | None:
    """Consume *ticket_id* (single-use).

    Returns the reservation when it exists and has not expired, removing it
    from the store; otherwise ``None`` (the caller falls back to today's
    ordinary path — never a hard failure).
    """
    global _used, _expired
    if not ticket_id:
        return None
    _prune_expired()
    reservation = _reservations.pop(ticket_id, None)
    if reservation is None:
        _drop_pending(ticket_id)
        return None
    if reservation.is_expired():
        _expired += 1
        _drop_pending(ticket_id)
        return None
    _used += 1
    sid = reservation.session_id
    if sid and _session_reservation.get(sid) == ticket_id:
        del _session_reservation[sid]
    _drop_pending(ticket_id)
    return reservation


def cancel(ticket_id: str) -> tuple[int, dict[str, Any]]:
    """Cancel an outstanding ticket, releasing its gate claim."""
    global _cancelled
    _prune_expired()
    reservation = _reservations.pop(ticket_id, None)
    if reservation is None:
        _drop_pending(ticket_id)
        return 404, {
            "error": "reservation_not_found",
            "reservation_id": ticket_id,
            "cancelled": False,
        }
    _cancelled += 1
    sid = reservation.session_id
    if sid and _session_reservation.get(sid) == ticket_id:
        del _session_reservation[sid]
    _drop_pending(ticket_id)
    logger.info(
        "local_admission_reserve cancelled ticket=%s session=%s",
        ticket_id,
        sid or "unknown",
    )
    return 200, {"cancelled": True, "reservation_id": ticket_id}


# ---------------------------------------------------------------------------
# X-Local-Preference
# ---------------------------------------------------------------------------

def reservation_id_from_headers(headers: Any) -> str | None:
    """Return the ``X-Local-Reservation`` value (case-tolerant).

    Starlette's ``Headers`` is case-insensitive; plain dicts (tests, direct
    callers) are not, so both spellings are accepted.
    """
    if not headers:
        return None
    for key in (HEADER_RESERVATION, "X-Local-Reservation"):
        try:
            value = headers.get(key)
        except Exception:
            value = None
        if value:
            return str(value).strip() or None
    return None


#: Set once when the vocabulary banner has been emitted (AC17: one line only).
_VOCABULARY_BANNER_LOGGED = False


def log_vocabulary_banner() -> None:
    """Name the live vocabulary, the default and the retirements — once (AC17).

    An operator must be able to prove from ``proxy.log`` which
    ``X-Local-Preference`` policy the **running** proxy applies: a deploy that
    ships the code without the intended behaviour is otherwise invisible, and
    the retired values are exactly what a stale client will trip over. Emitted
    at most once per process; callers may invoke it at startup and again
    lazily on the first dispatch (whichever happens first wins).
    """
    global _VOCABULARY_BANNER_LOGGED
    if _VOCABULARY_BANNER_LOGGED:
        return
    _VOCABULARY_BANNER_LOGGED = True
    logger.info(
        "local_preference_vocabulary default=%s live=%s retired=%s",
        DEFAULT_PREFERENCE,
        ",".join(VALID_PREFERENCES),
        ",".join(sorted(RETIRED_PREFERENCES)),
    )


def parse_preference(headers: Any) -> str:
    """Parse ``X-Local-Preference`` (case-insensitive header names).

    Missing or unknown values fall back to :data:`DEFAULT_PREFERENCE` — the
    header stays purely additive for anything genuinely unrecognised (AC8).

    A **retired** value (:data:`RETIRED_PREFERENCES`) is not additive: it
    raises :class:`LocalPreferenceRetiredError`, which the request entry points turn
    into the stable ``400`` of LP-0MVUH9PAZ002UAPA AC1. A retired value is
    therefore never normalised to a live value and never resolved to the
    default — both would be silent re-interpretations of an explicit request.

    Remaining aliases (none at present, :data:`LEGACY_PREFERENCE_ALIASES`) are
    normalised here and log one ``WARNING`` naming both values; because both
    call sites cache the parsed value on the request
    (``request._local_preference``), that is once per request, not once per
    routing decision (AC2).
    """
    log_vocabulary_banner()
    if not headers:
        return DEFAULT_PREFERENCE
    raw = None
    try:
        raw = headers.get(HEADER_PREFERENCE)
        if raw is None:
            raw = headers.get("X-Local-Preference")
    except Exception:
        raw = None
    if not raw:
        return DEFAULT_PREFERENCE
    requested = str(raw).strip().lower()
    retired = RETIRED_PREFERENCES.get(requested)
    if retired is not None:
        # Fail closed: never a live value, never the default.
        raise LocalPreferenceRetiredError(requested, retired)
    value = LEGACY_PREFERENCE_ALIASES.get(requested, requested)
    if value in VALID_PREFERENCES:
        if value != requested:
            logger.warning(
                "deprecated X-Local-Preference=%r; treating it as %r — clients "
                "should send %r",
                requested,
                value,
                PREF_LOCAL_PREFERRED,
            )
        return value
    # AC22: a typo must be visible. The header stays additive (an unknown value
    # still resolves to the default), but at ``WARNING`` — one line per request
    # (the parse is cached on the request), naming the value received and the
    # default it resolved to, so ``local-preffered`` is distinguishable from a
    # client that sent no header at all.
    logger.warning(
        "unknown X-Local-Preference=%r; using %r", raw, DEFAULT_PREFERENCE
    )
    return DEFAULT_PREFERENCE


def headers_for_route(route: str, reason: str | None = None) -> dict[str, str]:
    """Response headers describing where the request was served."""
    headers = {HEADER_ROUTE: route}
    if route in ("remote", "refused"):
        headers[HEADER_FALLBACK_REASON] = reason or "unknown"
    return headers


# ---------------------------------------------------------------------------
# Response stamping (single choke point for AC6)
# ---------------------------------------------------------------------------

def _provider_is_local(model_config: dict, provider_name: str | None) -> bool:
    if not provider_name:
        return False
    for provider in (model_config or {}).get("providers") or []:
        if isinstance(provider, dict) and provider.get("name") == provider_name:
            return provider.get("type") == "local"
    return False


def stamp_route_headers(
    response: Any,
    model_config: dict,
    *,
    fallback_reason: str | None = None,
) -> Any:
    """Add ``X-Local-Route`` / ``X-Local-Fallback-Reason`` to *response*.

    Applied at the top-level entry point so every path (local success, remote
    success, refusal, exhaustion) is covered. A response that already carries
    ``X-Local-Route`` (e.g. a pin-local refusal) is left untouched.
    """
    try:
        headers = getattr(response, "headers", None)
        if headers is None:
            return response
        if headers.get(HEADER_ROUTE):
            return response
        served_by = headers.get("X-Provider")
        if _provider_is_local(model_config, served_by):
            headers[HEADER_ROUTE] = "local"
        else:
            headers[HEADER_ROUTE] = "remote"
            headers[HEADER_FALLBACK_REASON] = fallback_reason or "no_local_provider"
    except Exception:  # pragma: no cover - headers are best-effort
        logger.debug("stamp_route_headers failed", exc_info=True)
    return response
