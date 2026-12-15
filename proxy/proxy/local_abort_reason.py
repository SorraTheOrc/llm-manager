"""Remember the proxy-side abort reason that ended a local dispatch.

`LP-0MX5CN15F003KJUR` AC2. A local stream that dies because the proxy released its
lease (a prefill-ETA or tenancy watchdog abort) surfaces to the router as a
connection ``ReadError``, and the client was told *"llama-server may be
unhealthy"* — pointing the operator at the wrong subsystem.

MEASURED 2026-12-15 (08:48 → 14:48, `scripts/explain_local_stream_readerror.py`):
18 of 18 local ReadErrors followed a proxy-side lease release with a **0 ms** gap
(18 `tenancy_lease_expired`). So the error text blamed the backend for a proxy
policy decision.

This registry is written where the reclaim actually happens
(`router_helpers._record_local_eviction`, the single chokepoint) and read when the
stream error is synthesised, so the message can name the real cause. Bounded and
time-limited: a reason older than the join window is not borrowed, because a late
ReadError must not inherit an unrelated turn's abort.
"""

from __future__ import annotations

import time

#: How long a recorded abort reason may be attributed to a later stream error.
#: The observed release→ReadError gap is 1 ms; 10 s is generous without letting a
#: previous turn's abort explain a new failure.
ATTRIBUTION_WINDOW_SECONDS = 10.0

_last_abort: dict[str, tuple[str, float]] = {}


def note_local_abort(session_id: str | None, reason: str | None, *, now: float | None = None) -> None:
    """Record that *session_id*'s local dispatch was released for *reason*."""
    if not session_id or not reason:
        return
    try:
        _last_abort[str(session_id)] = (str(reason), time.time() if now is None else float(now))
    except Exception:  # pragma: no cover - defensive
        pass


def last_local_abort(
    session_id: str | None,
    *,
    now: float | None = None,
    window_seconds: float = ATTRIBUTION_WINDOW_SECONDS,
) -> str | None:
    """The reason that ended this session's local dispatch recently, or ``None``."""
    if not session_id:
        return None
    entry = _last_abort.get(str(session_id))
    if not entry:
        return None
    reason, stamp = entry
    current = time.time() if now is None else float(now)
    if current - stamp > window_seconds:
        return None
    return reason


def clear_local_aborts() -> None:
    """Forget every recorded reason (tests and process reset)."""
    _last_abort.clear()
