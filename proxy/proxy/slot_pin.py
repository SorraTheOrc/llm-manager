"""Pin the served llama-server slot to the slot the session owns (H3 fix).

LP-0MXHNBJYD008YTRO / parent LP-0MXHML0OJ0045WL6 AC2.

Why
---

Candidate-first admission (LP-0MW959P9S005DJY7) assigns every local admission
a slot **candidate** and measures that candidate's reusable prefix, and the
in-process registry (``session._slot_owners``) is the source of truth for
which slot a session owns. Nothing, however, told llama-server which slot to
use: the main local dispatch forwarded the client body unchanged, so llama.cpp
picked a slot per request. The registry entry was fiction — the session owned
slot N, the request was served by some other slot, and the owned slot's KV
cache was never reused.

Measured 2026-12-10 (adjudication ``docs/dev/residency-slot-ownership.md``,
H3): 321 of 330 measured residency decisions read ``n_past_actual=0`` even
though the deciding session *was* the registry holder, and with contention
fully cleared (258/258 measured) resident admission was still **0** because
the measurement read zero. ``id_slot`` appeared in exactly one production
sender (``proxy/compaction_summarizer.py``).

What this module provides
-------------------------

``pinned_slot_id``
    The slot this dispatch should ask llama-server to serve: the session's
    registry binding, read **read-only** (it never assigns). ``None`` when the
    session owns nothing, the feature is rolled back, or the registry cannot
    be read — the fail-open direction, which leaves the request body
    byte-for-byte unchanged.

``plan_pin``
    Build the ``SlotPin`` the dispatch carries: the upstream body with
    ``id_slot`` added (to a **copy** — the parsed client body that the proxy
    records/stores keeps no internal key, the same discipline as
    ``measured_prefill.inject_return_progress``), the original body for the
    fail-open retry, and the degradation state.

``is_slot_pin_rejection``
    Whether an upstream error response is llama-server refusing the pinned
    slot. Used at the one place a response's status/body is cheap to inspect;
    a rejection degrades the dispatch to the unpinned body instead of surfacing
    a 4xx the client never asked for (AC4).

Fail-open contract (AC4)
------------------------

Nothing here raises: an empty session, an unreadable registry, a non-JSON or
non-mapping body, a client that already set its own ``id_slot``, and a
malformed config all resolve to "no pin" — i.e. the pre-change dispatch,
byte-for-byte. The pin is **best effort**: a rejected pin costs exactly one
extra (non-generating) request and is reported on a ``slot_pin_fallback``
line, never as a user-visible error.

Queueing consequence (documented, not hidden)
---------------------------------------------

A pinned slot serialises the session's own concurrent requests behind that one
slot (the router already serialises per-slot with ``SlotLockCoordinator``);
llama-server may also queue a pinned request behind another request holding
that slot. The trade-off is deliberate: the alternative is not reusing the
prefix at all. The rollback key restores the unpinned dispatch if a measured
window shows the cost outweighs the reuse.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("llama-proxy.slot_pin")

#: llama-server's per-request slot selector (``id_slot`` body field).
ID_SLOT_KEY = "id_slot"

#: ``server`` config key: the single rollback for slot pinning.
ENABLED_KEY = "local_slot_pin_enabled"

#: Shipped default. The rollback key restores the pre-change (unpinned)
#: dispatch byte-for-byte; an absent key keeps the target behaviour enabled so
#: a partially-configured deploy does not silently keep the defect.
DEFAULT_ENABLED = True

#: Upstream statuses on which a pinned slot can be **rejected** (a client-side
#: validation failure, before any generation happened, so a single unpinned
#: retry is free of side effects). A 5xx is a real backend failure and keeps
#: its existing retry/degrade path.
SLOT_REJECTION_STATUSES = frozenset({400, 404, 422})

#: Substrings that identify a *slot* rejection inside llama-server's error
#: message. Checking the message (not the status alone) keeps a genuine bad
#: request — a context overrun, a malformed message list — from being misread
#: as "this build does not support ``id_slot``".
_SLOT_REJECTION_MARKERS = (
    "id_slot",
    "slot id",
    "slot_id",
    "invalid slot",
    "no such slot",
    "slot out of range",
    "slot unavailable",
)


def _coerce_enabled(value: Any) -> bool | None:
    """Interpret an enable switch; ``None`` when the value is unusable."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value != 0
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in {"1", "true", "yes", "on", "enabled"}:
            return True
        if normalised in {"0", "false", "no", "off", "disabled", ""}:
            return False
    return None


def slot_pin_enabled(server_config: Mapping[str, Any] | None) -> bool:
    """Resolve the ``local_slot_pin_enabled`` rollback switch (default on).

    Tolerates both a ``server:`` section and a flat config, exactly like the
    other local-feature switches. A malformed value keeps the shipped default
    (enabled): a typo must not silently restore the defect the pin fixes.
    """
    if server_config is None:
        return DEFAULT_ENABLED
    if not isinstance(server_config, Mapping):
        return DEFAULT_ENABLED
    server_cfg = server_config.get("server", server_config)
    if not isinstance(server_cfg, Mapping):
        return DEFAULT_ENABLED
    resolved = _coerce_enabled(server_cfg.get(ENABLED_KEY, DEFAULT_ENABLED))
    return DEFAULT_ENABLED if resolved is None else resolved


def pinned_slot_id(
    session_id: str | None,
    *,
    endpoint: str | None = None,
    server_config: Mapping[str, Any] | None = None,
) -> int | None:
    """The slot this dispatch should serve, or ``None`` for no pin.

    Read-only: unlike ``session._slot_id_for_session`` this never assigns a
    slot, so the pin can never fabricate ownership. The endpoint scope is
    preferred and the whole registry is the fallback (legacy single-server
    mode registers ownership under the empty endpoint while the router
    resolves a concrete URL). Never raises.
    """
    if not session_id:
        return None
    if not slot_pin_enabled(server_config):
        return None
    try:
        from proxy.session import _assigned_slot_for_session
    except Exception:
        return None
    scopes: tuple[str | None, ...] = (endpoint, None) if endpoint else (None,)
    for scope in scopes:
        try:
            slot_id = _assigned_slot_for_session(session_id, endpoint=scope)
        except Exception:
            slot_id = None
        if slot_id is not None:
            return slot_id
    return None


@dataclass
class SlotPin:
    """One dispatch's best-effort slot pin.

    ``pinned_body`` is the upstream body carrying ``id_slot``; ``unpinned_body``
    is the body the dispatch would have sent without this feature. The
    degradation state is one-way (once llama-server has rejected the pin, the
    dispatch stays unpinned for its remaining attempts) so a retry can never
    oscillate between the two bodies.
    """

    slot_id: int
    pinned_body: bytes
    unpinned_body: bytes
    degraded: bool = field(default=False)
    degrade_status: int | None = None

    def body(self) -> bytes:
        """The body the next upstream attempt should send."""
        return self.unpinned_body if self.degraded else self.pinned_body

    def can_degrade(self) -> bool:
        """True while the pin is still in force (a rejection may degrade it)."""
        return not self.degraded

    def degrade(self, status_code: int | None, *, session_id: str | None = None,
                endpoint: str | None = None) -> bool:
        """Fail open to the unpinned body; ``False`` when already degraded.

        Emits the additive ``slot_pin_fallback`` line, so a build that rejects
        ``id_slot`` is visible in the log (and countable) instead of silently
        reverting to the pre-change behaviour.
        """
        if self.degraded:
            return False
        self.degraded = True
        self.degrade_status = status_code
        try:
            logger.info(
                "slot_pin_fallback session=%s slot=%d status=%s "
                "reason=upstream_rejected endpoint=%s",
                session_id or "unknown",
                int(self.slot_id),
                status_code if status_code is not None else "none",
                endpoint or "none",
            )
        except Exception:  # pragma: no cover - logging never fails a dispatch
            pass
        return True


def pin_body(body_json: Any, slot_id: int) -> bytes | None:
    """Serialise *body_json* with ``id_slot`` added, or ``None`` for no pin.

    Returns ``None`` — leaving the caller's body untouched — when the parsed
    body is not a non-empty mapping, already carries a client-supplied
    ``id_slot`` (the client's own pin is never rewritten), cannot be
    serialised, or the slot id is not an integer.

    The key is added to a **copy**: ``body_json`` is the client-visible /
    recorded payload and must not gain internal keys.
    """
    if not isinstance(body_json, Mapping) or not body_json:
        return None
    if ID_SLOT_KEY in body_json:
        return None
    if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id < 0:
        return None
    try:
        upstream = dict(body_json)
        upstream[ID_SLOT_KEY] = int(slot_id)
        return json.dumps(upstream).encode("utf-8")
    except (TypeError, ValueError):
        return None


def plan_pin(
    session_id: str | None,
    body_json: Any,
    upstream_body: bytes,
    *,
    endpoint: str | None = None,
    server_config: Mapping[str, Any] | None = None,
) -> SlotPin | None:
    """Plan this dispatch's pin, or ``None`` when nothing is pinned.

    ``None`` means "send ``upstream_body`` unchanged" — the pre-change
    behaviour, byte-for-byte (AC1). Never raises.
    """
    try:
        slot_id = pinned_slot_id(
            session_id, endpoint=endpoint, server_config=server_config
        )
        if slot_id is None:
            return None
        pinned = pin_body(body_json, slot_id)
        if pinned is None:
            return None
        return SlotPin(
            slot_id=slot_id,
            pinned_body=pinned,
            unpinned_body=upstream_body,
        )
    except Exception:
        return None


def is_slot_pin_rejection(status_code: Any, message: Any = None) -> bool:
    """True when *status_code*/*message* is llama-server rejecting the pin.

    Only the client-error statuses in :data:`SLOT_REJECTION_STATUSES` qualify
    (a generation never started, so an unpinned retry is safe), and the
    message must name the slot field — a context overrun or a malformed body
    keeps its existing behaviour. Fails open: an unreadable value is ``False``.
    """
    try:
        status = int(status_code)
    except (TypeError, ValueError):
        return False
    if status not in SLOT_REJECTION_STATUSES:
        return False
    try:
        if isinstance(message, (bytes, bytearray)):
            text = bytes(message).decode("utf-8", errors="replace")
        else:
            text = "" if message is None else str(message)
    except Exception:
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in _SLOT_REJECTION_MARKERS)
