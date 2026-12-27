"""Event-weighted vs session-weighted rates — and saying which is which.

LP-0MXKQ4L3K008FM9I. Most of the rates this reporting prints are **event
counts** presented as rates, in populations small enough that session
composition decides the number:

* one session with an unpaired snapshot re-logs ``missing_sidecar`` on *every*
  request, so 5 sessions produced 132 "failures";
* one long session produces dozens of residency ``admit`` decisions, so "44.7 %
  admitted" corresponded to 14 of 31 admitted sessions ever being served.

An event-weighted rate answers "how much is happening" (load). A
session-weighted rate answers "how many sessions are affected" (quality).
Conflating them is what produced three withdrawn findings in one day, so this
module exists to make the unit impossible to omit: :func:`rate` returns both
numbers **and** an explicit label.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

#: The two units a rate can be expressed in. A rate that names neither is the
#: bug this module exists to prevent.
EVENT = "event"
SESSION = "session"


@dataclass(frozen=True)
class Rate:
    """A rate in both units, with the unit named.

    ``event_rate`` is ``events / opportunities`` (or a plain count when
    *opportunities* is unknown); ``session_rate`` is
    ``sessions / sessions_total``. ``dominant`` says which unit the rate is
    usually quoted in, so a reader knows which one a bare percentage meant
    before this distinction existed.
    """

    num: int
    den: int
    sessions_num: int | None
    sessions_den: int | None
    unit: str

    @property
    def event_rate(self) -> float | None:
        return round(self.num / self.den, 4) if self.den else None

    @property
    def session_rate(self) -> float | None:
        if not self.sessions_den:
            return None
        return round((self.sessions_num or 0) / self.sessions_den, 4)

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "event_rate": self.event_rate,
            "session_rate": self.session_rate,
        }

    def label(self) -> str:
        """One line naming both units, so neither can be quoted alone."""
        ev = "—" if self.event_rate is None else f"{self.event_rate:.0%}"
        se = "—" if self.session_rate is None else f"{self.session_rate:.0%}"
        return (
            f"{ev} of events ({self.num}/{self.den}) vs {se} of sessions "
            f"({self.sessions_num or 0}/{self.sessions_den or 0}); "
            f"primary unit: {self.unit}"
        )


def rate(
    events: Sequence[Any],
    sessions: Iterable[str] | None = None,
    *,
    opportunities: int | None = None,
    unit: str = EVENT,
) -> Rate:
    """Build a :class:`Rate` from an event list and the sessions behind it.

    *opportunities* is the denominator for the event rate when the caller knows
    it (e.g. all seed attempts, not just the failures). When it is omitted the
    event rate is the raw count as a share of itself, which is only useful for
    labelling a count — so callers that want a meaningful percentage pass it.
    """
    if unit not in (EVENT, SESSION):
        raise ValueError(f"unknown rate unit {unit!r}")
    events = list(events)
    den = opportunities if opportunities is not None else len(events)
    if sessions is None:
        sessions_num = sessions_den = None
    else:
        session_set = set(sessions)
        sessions_num = len(session_set)
        sessions_den = last_denominator(session_set, opportunities)
    return Rate(
        num=len(events),
        den=den,
        sessions_num=sessions_num,
        sessions_den=sessions_den,
        unit=unit,
    )


def last_denominator(
    session_set: set[str], opportunities: int | None
) -> int | None:
    """Session denominator: the session count itself when no wider set is known.

    A caller that knows the *population* of sessions (e.g. all sessions that made
    a request) should pass it through :func:`rate`'s *opportunities* equivalents;
    without it the honest denominator is the affected sessions themselves, and
    the rate reads 100 %, which is correct and visibly uninformative rather than
    quietly wrong.
    """
    if not session_set:
        return 0
    return len(session_set)


def labelled(rate_obj: Rate, title: str) -> str:
    """``title: <both units>`` — the form every report line should use."""
    return f"{title}: {rate_obj.label()}"
