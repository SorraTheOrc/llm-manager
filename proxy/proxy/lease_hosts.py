"""Bounded per-host local dispatch-lease accounting (LP-0MX3VLSBB004VPNR).

``proxy/lease_hosts.py`` owns the per-host counters that ``GET
/llama/local/status`` publishes (parent epic LP-0MX3LRGWF008CTK0): how many
*local* dispatch leases each client host holds right now, how many that host has
opened and closed over the process lifetime, and the cumulative local
``slot_seconds`` attributed to it — the lease wall-clock duration (acquisition →
release / reap / teardown), the proxy's own occupancy accounting.

Design goals
------------

* **Bounded cardinality.** The registry holds at most ``max_hosts`` distinct
  client identities. A client whose identity does not resolve (``None``, empty
  or blank, or a value that explodes on coercion) and any *new* host beyond the
  cap are attributed to the explicit :data:`UNKNOWN_HOST` bucket. An
  already-tracked host is never evicted, so the payload cannot be grown without
  bound by a large or erratic client population.
* **Fail-open.** Every public entry point swallows exceptions — a broken
  observation must never break request handling or the status endpoint.
* **Process-lifetime cumulatives.** :func:`snapshot` never resets the counters;
  polling is read-only and returns a copy.

The module has no import-time side effects and no dependency on the server, so
it can be unit-tested standalone.

Contract (pinned by ``proxy/tests/test_lease_hosts.py``)::

    DEFAULT_MAX_HOSTS: int        # modest cardinality cap, 0 < value <= 1024
    UNKNOWN_HOST: str             # "unknown"  (the explicit overflow bucket)

    configure(max_hosts=None) -> int   # effective cap; None restores default
    reset() -> None                    # clear state (test helper)
    observe_start(host) -> None        # live+1, leases_opened+1
    observe_release(host, slot_seconds) -> None
                                       # slot_seconds += value, live-1, closed+1
    snapshot() -> dict[str, dict]      # per-host entries, keys sorted
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque

#: Modest default cardinality cap. Keeps the status payload small on a busy or
#: hostile client population while still covering a realistic LAN.
DEFAULT_MAX_HOSTS = 256

#: Hard ceiling for :func:`configure` — a caller cannot disable the bound.
_MAX_HOSTS_CAP = 1024

#: Wire value of the explicit overflow / unresolvable-identity bucket.
UNKNOWN_HOST = "unknown"

#: Bound on the per-bucket acquisition-timestamp ring. The explicit
#: ``slot_seconds`` argument is authoritative; the timestamps only back up a
#: release that supplies no usable duration. Bounding them keeps a host that
#: never releases from growing memory without limit.
_MAX_ACQUISITIONS = 4096


class _Bucket:
    """One host's (or the ``unknown`` bucket's) cumulative counters."""

    __slots__ = ("live", "opened", "closed", "slot_seconds", "acquired")

    def __init__(self) -> None:
        self.live = 0
        self.opened = 0
        self.closed = 0
        self.slot_seconds = 0.0
        # Acquisition timestamps of live leases (monotonic), for the fallback
        # duration calculation when a release supplies no usable slot_seconds.
        self.acquired: deque[float] = deque(maxlen=_MAX_ACQUISITIONS)


# Process-global state. ``_lock`` guards every mutation so concurrent request
# handlers cannot corrupt the counters.
_lock = threading.Lock()
_hosts: dict[str, _Bucket] = {}
_unknown = _Bucket()
_unknown_seen = False
_max_hosts = DEFAULT_MAX_HOSTS


def _coerce_cap(value) -> int:
    """Return a sane cap from *value*, falling back to the default."""
    if value is None or isinstance(value, bool):
        return DEFAULT_MAX_HOSTS
    try:
        cap = int(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_MAX_HOSTS
    if cap < 1:
        return DEFAULT_MAX_HOSTS
    return min(cap, _MAX_HOSTS_CAP)


def _normalise_host(host) -> str:
    """Resolve *host* to a registry key, mapping bad input to ``unknown``."""
    if host is None:
        return UNKNOWN_HOST
    try:
        text = str(host).strip()
    except Exception:
        return UNKNOWN_HOST
    return text or UNKNOWN_HOST


def _coerce_slot_seconds(value) -> float | None:
    """Return a finite, non-negative duration, or ``None`` when unusable."""
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _bucket_for(host: str, *, create: bool) -> _Bucket | None:
    """Return the bucket *host* accounts to, honouring the cardinality cap.

    ``create`` permits a new resolved host (or the ``unknown`` bucket) to be
    materialised; when ``False`` an untracked host resolves to ``None`` and the
    caller simply observes nothing.
    """
    global _unknown_seen

    if host == UNKNOWN_HOST:
        if not _unknown_seen:
            if not create:
                return None
            _unknown_seen = True
        return _unknown

    bucket = _hosts.get(host)
    if bucket is not None:
        return bucket

    if len(_hosts) < _max_hosts:
        if not create:
            return None
        bucket = _Bucket()
        _hosts[host] = bucket
        return bucket

    # Cardinality overflow: a *new* host rolls into the explicit unknown bucket
    # rather than growing the registry.
    if not _unknown_seen:
        if not create:
            return None
        _unknown_seen = True
    return _unknown


def configure(max_hosts=None) -> int:
    """Set the cardinality cap and return the effective value.

    ``None`` restores :data:`DEFAULT_MAX_HOSTS`; a nonsense value falls back to
    the default too, so the bound can never be disabled accidentally. Fail-open:
    never raises.
    """
    global _max_hosts
    try:
        cap = _coerce_cap(max_hosts)
        _max_hosts = cap
        return cap
    except Exception:
        return _max_hosts


def reset() -> None:
    """Clear all accounting state (test isolation / operator reset)."""
    global _unknown_seen
    try:
        with _lock:
            _hosts.clear()
            _unknown.__init__()
            _unknown_seen = False
    except Exception:
        pass


def observe_start(host) -> None:
    """Record that *host* acquired one local dispatch lease.

    Increments the live count and cumulative leases-opened, and records the
    acquisition timestamp for slot-second calculation. Fail-open: never raises.
    """
    try:
        key = _normalise_host(host)
        with _lock:
            bucket = _bucket_for(key, create=True)
            if bucket is None:  # pragma: no cover - create=True always returns
                return
            bucket.live += 1
            bucket.opened += 1
            try:
                bucket.acquired.append(time.monotonic())
            except Exception:  # pragma: no cover - clock failure is non-fatal
                pass
    except Exception:
        pass


def observe_release(host, slot_seconds) -> None:
    """Record that *host* released one local dispatch lease.

    Adds the lease's wall-clock duration (``slot_seconds``) to the host's
    cumulative slot-seconds, decrements the live count (never below zero) and
    increments cumulative leases-closed. A negative / NaN / infinite / ``None``
    duration is replaced by the elapsed acquisition time (or zero), so the
    published total is always finite and non-negative. Fail-open: never raises.
    """
    try:
        key = _normalise_host(host)
        seconds = _coerce_slot_seconds(slot_seconds)
        now = time.monotonic()
        with _lock:
            bucket = _bucket_for(key, create=True)
            if bucket is None:  # pragma: no cover - create=True always returns
                return
            acquired_at = None
            try:
                if bucket.acquired:
                    acquired_at = bucket.acquired.popleft()
            except Exception:  # pragma: no cover - defensive
                acquired_at = None
            if seconds is None:
                seconds = (
                    max(0.0, now - acquired_at) if acquired_at is not None else 0.0
                )
            bucket.slot_seconds += seconds
            bucket.closed += 1
            if bucket.live > 0:
                bucket.live -= 1
    except Exception:
        pass


def _render(bucket: _Bucket) -> dict:
    """Render one bucket as the published shape (JSON-safe values)."""
    slot_seconds = bucket.slot_seconds
    if not isinstance(slot_seconds, (int, float)) or not math.isfinite(
        slot_seconds
    ):
        slot_seconds = 0.0
    return {
        "live_local_leases": int(bucket.live),
        "leases_opened": int(bucket.opened),
        "leases_closed": int(bucket.closed),
        "slot_seconds": round(max(0.0, float(slot_seconds)), 3),
    }


def snapshot() -> dict[str, dict]:
    """Return a deterministic, sorted copy of the per-host counters.

    Empty on a fresh registry (no phantom ``unknown`` entry). The returned map
    and its entries are copies — mutating them never changes the accounting.
    Fail-open: on any internal error returns an empty map instead of raising.
    """
    try:
        with _lock:
            rendered: dict[str, dict] = {}
            for host, bucket in _hosts.items():
                rendered[host] = _render(bucket)
            if _unknown_seen:
                rendered[UNKNOWN_HOST] = _render(_unknown)
        return {host: rendered[host] for host in sorted(rendered)}
    except Exception:
        return {}
