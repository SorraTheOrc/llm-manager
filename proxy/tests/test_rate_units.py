"""Event-weighted vs session-weighted rates (LP-0MXKQ4L3K008FM9I).

A rate that names no unit is the bug: one busy session can move an
event-weighted percentage by 30 points with no behavioural change, which is what
produced three withdrawn findings in one day.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lib import rate_units  # noqa: E402


def test_both_units_are_returned_and_labelled():
    r = rate_units.rate(["e"] * 132, sessions={f"s{i%1}" for i in range(132)}, opportunities=206)

    assert r.num == 132
    assert r.den == 206
    assert r.event_rate == pytest.approx(132 / 206, abs=1e-3)
    assert r.sessions_num == 1
    assert "of events" in r.label() and "of sessions" in r.label()


def test_one_session_does_not_impersonate_a_population():
    """132 events from 1 session is 1 session, however the percentage reads."""
    r = rate_units.rate(["e"] * 132, sessions={"s1"}, opportunities=206)

    assert r.event_rate > 0.6
    assert r.sessions_num == 1


def test_no_sessions_yields_no_session_rate():
    r = rate_units.rate(["e"] * 5, sessions=None, opportunities=10)

    assert r.session_rate is None
    assert r.sessions_den is None


def test_unit_must_be_named():
    with pytest.raises(ValueError):
        rate_units.rate(["e"], sessions={"s"}, unit="vibes")


def test_label_never_omits_the_session_denominator():
    r = rate_units.rate(["e"] * 3, sessions={"a", "b"}, opportunities=6)
    text = r.label()

    assert "3/6" in text
    assert "2/2" in text
    assert "primary unit: event" in text


def test_as_dict_carries_both_rates():
    d = rate_units.rate(["e"] * 2, sessions={"a"}, opportunities=4).as_dict()

    assert d["event_rate"] == 0.5
    assert d["session_rate"] == 1.0
    assert d["unit"] == "event"


def test_labelled_prefixes_the_title():
    r = rate_units.rate(["e"], sessions={"a"}, opportunities=1)

    assert rate_units.labelled(r, "seed found").startswith("seed found: ")


def test_event_weighted_rate_inflates_while_session_weighted_rate_is_stable():
    """AC3: fixing the session set and raising the event count inflates the
    event-weighted rate while the session-weighted rate is unchanged."""
    one = rate_units.rate(["e"], sessions={"s1", "s2"}, opportunities=10)
    many = rate_units.rate(["e"] * 8, sessions={"s1", "s2"}, opportunities=10)

    assert many.event_rate > one.event_rate
    assert many.session_rate == one.session_rate
