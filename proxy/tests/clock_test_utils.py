"""Deterministic clocks for tests that fabricate monotonic fetch stamps.

``time.monotonic()`` is only guaranteed to start near zero at boot, so a test
that back-dates a stamp with ``time.monotonic() - age`` produces a **negative**
stamp on a host whose uptime is shorter than ``age``. The proxy's age helpers
deliberately treat a non-positive stamp as "never fetched" (the module caches
initialise their stamp to ``0.0``), so a fabricated fossil silently degrades
to "no snapshot": staleness assertions then fail on a freshly booted host and
pass only on a long-uptime one. That is exactly the host-dependent failure the
slot-surface suites (``test_health_slots_surface`` /
``test_slots_snapshot_ceiling``) hit after a reboot.

Freeze the clock the code under test reads to a base larger than the age being
fabricated. ``backdated_stamp(age)`` is then a positive, datable stamp and any
age the code derives is a difference between two readings of one clock.
"""

from __future__ import annotations

import time

#: Frozen ``time.monotonic()`` reading (seconds) used by :class:`FrozenClock`.
#: Large enough that back-dating by the incident's 8 h 17 m (29 825 s) — or by
#: any other realistic age — still yields a positive stamp.
CLOCK_BASE_SECONDS: float = 1_000_000.0


class FrozenClock:
    """Proxy the real ``time`` module, pinning only ``monotonic``.

    Everything else (``sleep``, ``time``, ...) is delegated to the real module,
    so a patched module keeps functioning; only the monotonic reading the age
    arithmetic uses is frozen.
    """

    def __init__(self, now: float = CLOCK_BASE_SECONDS) -> None:
        self._now = float(now)

    def __getattr__(self, name: str):
        return getattr(time, name)

    def monotonic(self) -> float:
        return self._now


def backdated_stamp(
    age_seconds: float, now: float = CLOCK_BASE_SECONDS
) -> float:
    """A positive monotonic stamp *age_seconds* before the frozen *now*."""
    return float(now) - float(age_seconds)
