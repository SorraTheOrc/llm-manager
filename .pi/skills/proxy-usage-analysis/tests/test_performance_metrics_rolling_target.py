"""Rolling 28-day target basis and target trend indicator (LP-0MYBOOEPT004HZEA).

The scorecard target is derived from the measurements recorded in the last
28 days relative to the report window (``TARGET_WINDOW_DAYS``), never from an
all-time best-three that averages across retired proxy behaviour. A target
whose previous-day calculation is also computable carries an up/down trend.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import performance_metrics as pm  # noqa: E402

HIGHER = "higher"
LOWER = "lower"
FP = "slots=2,ctx=131072"


def measurement(value: float, day: str) -> dict:
    return {"window": day, "value": value, "date": day, "fingerprint": FP}


def days_ending(end: date, values: list[float]) -> list[dict]:
    """One measurement per day, oldest first, ending at *end*."""
    n = len(values)
    return [
        measurement(value, (end - timedelta(days=n - 1 - index)).isoformat())
        for index, value in enumerate(values)
    ]


def test_target_window_is_28_days():
    assert pm.TARGET_WINDOW_DAYS == 28


def test_target_uses_only_measurements_inside_the_rolling_28_day_window():
    anchor = date(2026, 12, 30)
    # Old measurements (outside 28 days) are extremely good values that would
    # have dominated an all-time best-three target; they must be ignored.
    old = [
        measurement(99.0, "2026-10-01"),
        measurement(98.0, "2026-10-15"),
        measurement(97.0, "2026-11-01"),
    ]
    recent = days_ending(anchor, [30.0, 36.0, 42.0])
    measurements = old + recent

    target = pm.target_from(measurements, HIGHER, as_of=anchor)

    assert target == pytest.approx((30.0 + 36.0 + 42.0) / 3)


def test_baseline_is_restricted_to_the_rolling_window():
    anchor = date(2026, 12, 30)
    measurements = [
        measurement(99.0, "2026-10-01"),  # outside the window
        *days_ending(anchor, [30.0, 36.0, 42.0]),
    ]

    baseline = pm.baseline_from(measurements, HIGHER, as_of=anchor)

    assert baseline == {"value": 42.0, "date": "2026-12-30"}


def test_window_boundary_is_28_calendar_days_inclusive():
    anchor = date(2026, 12, 30)
    inside = (anchor - timedelta(days=27)).isoformat()
    outside = (anchor - timedelta(days=28)).isoformat()
    measurements = [
        measurement(10.0, outside),
        measurement(20.0, inside),
        measurement(30.0, "2026-12-29"),
        measurement(40.0, "2026-12-30"),
    ]

    target = pm.target_from(measurements, HIGHER, as_of=anchor)

    assert target == pytest.approx((20.0 + 30.0 + 40.0) / 3)


def test_target_is_none_below_three_measurements_in_the_window():
    anchor = date(2026, 12, 30)
    measurements = [
        measurement(10.0, "2026-10-01"),
        measurement(20.0, "2026-10-02"),
        measurement(30.0, "2026-11-01"),
        *days_ending(anchor, [40.0, 50.0]),
    ]

    assert pm.target_from(measurements, HIGHER, as_of=anchor) is None
    assert (
        pm.derive_verdict(45.0, measurements, HIGHER, as_of=anchor)
        == pm.INSUFFICIENT
    )


def test_lower_is_better_target_is_the_window_mean_and_verdict_direction_aware():
    anchor = date(2026, 12, 30)
    measurements = days_ending(anchor, [10.0, 20.0, 30.0])

    target = pm.target_from(measurements, LOWER, as_of=anchor)

    assert target == pytest.approx(20.0)
    assert pm.derive_verdict(19.0, measurements, LOWER, as_of=anchor) == pm.MET
    assert pm.derive_verdict(25.0, measurements, LOWER, as_of=anchor) == pm.UNMET


def test_repeated_window_is_counted_once_in_the_target():
    anchor = date(2026, 12, 30)
    measurements = days_ending(anchor, [10.0, 20.0, 30.0])
    duplicate = measurement(30.0, "2026-12-30")
    measurements.append(duplicate)

    target = pm.target_from(measurements, HIGHER, as_of=anchor)

    assert target == pytest.approx(20.0)


def test_trend_is_up_when_the_new_measurement_raises_the_target():
    anchor = date(2026, 12, 30)
    # Previous calculation (ending 2026-12-29) saw 10, 10, 10 -> 10.0;
    # current window sees 10, 10, 10, 20 -> 12.5.
    measurements = days_ending(anchor, [10.0, 10.0, 10.0, 20.0])

    trend = pm.target_trend(measurements, HIGHER, as_of=anchor)

    assert trend["direction"] == "up"
    assert trend["delta"] == pytest.approx(2.5)
    assert trend["previous_target"] == pytest.approx(10.0)


def test_trend_is_down_when_the_new_measurement_lowers_the_target():
    anchor = date(2026, 12, 30)
    measurements = days_ending(anchor, [20.0, 20.0, 20.0, 10.0])

    trend = pm.target_trend(measurements, LOWER, as_of=anchor)

    assert trend["direction"] == "down"
    assert trend["delta"] == pytest.approx(-2.5)
    assert trend["previous_target"] == pytest.approx(20.0)


def test_trend_is_flat_when_the_target_is_unchanged():
    anchor = date(2026, 12, 30)
    measurements = days_ending(anchor, [15.0, 15.0, 15.0, 15.0])

    trend = pm.target_trend(measurements, HIGHER, as_of=anchor)

    assert trend["direction"] == "flat"
    assert trend["delta"] == pytest.approx(0.0)


def test_trend_is_none_when_the_previous_calculation_has_no_target():
    anchor = date(2026, 12, 29)
    # Only two measurements in the previous window (ending 2026-12-28).
    measurements = [
        measurement(10.0, "2026-12-27"),
        measurement(10.0, "2026-12-28"),
        measurement(20.0, "2026-12-29"),
    ]

    assert pm.target_from(measurements, HIGHER, as_of=anchor) == pytest.approx(
        (10.0 + 10.0 + 20.0) / 3
    )
    assert pm.target_trend(measurements, HIGHER, as_of=anchor) is None


def test_as_of_defaults_to_the_latest_measurement_date():
    measurements = [
        measurement(10.0, "2026-10-01"),
        measurement(20.0, "2026-12-10"),
        measurement(30.0, "2026-12-20"),
        measurement(40.0, "2026-12-30"),
    ]

    assert pm.target_from(measurements, HIGHER) == pytest.approx(
        (20.0 + 30.0 + 40.0) / 3
    )
