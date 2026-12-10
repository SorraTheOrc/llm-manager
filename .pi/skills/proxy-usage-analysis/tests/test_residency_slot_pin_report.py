"""Slot-pin provenance in the usage report (LP-0MXHNC12Y0028IQ7).

LP-0MXHNBJYD008YTRO pinned the served slot to the session's owned candidate and
added the parent AC4 observability field: every ``routing_resident_prefix``
decision line now ends with an additive ``id_slot_pinned=true|false``. The field
is emitted by the proxy but was not readable by the analyser, so a window could
not answer the one question the re-measurement turns on — *did the measurement
read a pinned slot?*

This module pins the consumption half:

- the field parses tri-state onto :class:`log_parser.LogEvent` — ``True``,
  ``False``, and ``None`` for a line that predates the field, so a pre-deploy
  window is never reclassified as "unpinned";
- ``summary_to_json`` exposes the per-window pinned / unpinned split of the
  **measured-reuse population** (and of the admits) under **additive** keys;
- the rendered ``## Residency-aware admission`` section states the split, and
  says explicitly when the field is absent from a window instead of printing a
  misleading zero.

The production-side emission (field placement, one value per line) is pinned by
``proxy/tests/test_dispatch_slot_task_association.py`` and
``proxy/tests/test_local_slot_pin.py``.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregation  # noqa: E402
import bucketing  # noqa: E402
import log_parser  # noqa: E402
import reporting  # noqa: E402

WINDOW_START = datetime(2026, 12, 11, 0, 0, 0)
WINDOW_END = datetime(2026, 12, 12, 0, 0, 0)

TS = "2026-12-11 09:00:00,000"


def _decision(
    decision: str,
    *,
    n_past: str,
    ratio: str,
    session: str,
    pin: str | None,
) -> str:
    """Render one ``routing_resident_prefix`` line, optionally with the pin."""
    pin_field = "" if pin is None else f" id_slot_pinned={pin}"
    return (
        f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen "
        f"decision={decision} n_past_actual={n_past} "
        f"estimated_tokens=104831 reuse_ratio={ratio} "
        f"slot_owner_session={session} residency_source=measured "
        f"measurement=measured min_ratio=0.50 tenants=none occupants=0 "
        f"session={session}{pin_field}"
    )


def _analyse(lines: list[str]):
    events = [
        e for e in (log_parser.parse_log_line(ln) for ln in lines) if e is not None
    ]
    return aggregation.aggregate(
        events,
        WINDOW_START,
        WINDOW_END,
        bucketing.schedule_from_entries([]),
    )


def _report(summary) -> str:
    out: list[str] = []
    reporting._append_residency_section(out.append, summary)
    return "\n".join(out)


def _residency_json(summary) -> dict:
    return reporting.summary_to_json(summary)["residency_effectiveness"]


# --- parsing ----------------------------------------------------------------


def test_pinned_true_and_false_parse_to_booleans() -> None:
    pinned = log_parser.parse_log_line(
        _decision("admit", n_past="104831", ratio="1.0000", session="s1", pin="true")
    )
    unpinned = log_parser.parse_log_line(
        _decision(
            "resident_prefix_insufficient",
            n_past="0",
            ratio="0.0000",
            session="s1",
            pin="false",
        )
    )
    assert pinned is not None and pinned.id_slot_pinned is True
    assert unpinned is not None and unpinned.id_slot_pinned is False


def test_absent_pin_field_stays_none_not_false() -> None:
    """A pre-deploy line is ``None``; describing it as unpinned would be a lie."""
    event = log_parser.parse_log_line(
        _decision(
            "resident_prefix_insufficient",
            n_past="0",
            ratio="0.0000",
            session="s1",
            pin=None,
        )
    )
    assert event is not None
    assert event.id_slot_pinned is None


def test_unknown_pin_value_is_not_fabricated() -> None:
    line = _decision(
        "admit", n_past="104831", ratio="1.0000", session="s1", pin="maybe"
    )
    event = log_parser.parse_log_line(line)
    assert event is not None
    assert event.id_slot_pinned is None


# --- machine-readable split -------------------------------------------------


def test_json_splits_the_measured_population_by_pin() -> None:
    summary = _analyse(
        [
            _decision("admit", n_past="104831", ratio="1.0000", session="s1", pin="true"),
            _decision("admit", n_past="90000", ratio="0.9000", session="s2", pin="false"),
            _decision(
                "resident_prefix_insufficient",
                n_past="500",
                ratio="0.0050",
                session="s3",
                pin="true",
            ),
            _decision(
                "resident_prefix_insufficient",
                n_past="0",
                ratio="0.0000",
                session="s4",
                pin="false",
            ),
        ]
    )
    payload = _residency_json(summary)
    assert payload["slot_pinned_measured_decisions"] == 2
    assert payload["slot_unpinned_measured_decisions"] == 2
    assert payload["slot_pin_unrecorded_measured_decisions"] == 0
    assert payload["slot_pinned_admits"] == 1
    assert payload["slot_unpinned_admits"] == 1


def test_json_reports_unrecorded_and_excludes_unmeasured_decisions() -> None:
    """Unmeasured decisions have no reuse evidence to attribute a pin to."""
    summary = _analyse(
        [
            _decision("admit", n_past="104831", ratio="1.0000", session="s1", pin=None),
            _decision(
                "resident_prefix_insufficient",
                n_past="0",
                ratio="0.0000",
                session="s2",
                pin="false",
            ),
            # An unmeasured no-slot denial carrying the field.
            (
                f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen "
                "decision=resident_prefix_insufficient n_past_actual=none "
                "estimated_tokens=104831 reuse_ratio=none slot_owner_session=none "
                "residency_source=non_resident measurement=unavailable:no_slot "
                "min_ratio=0.50 tenants=none occupants=0 session=s3 "
                "id_slot_pinned=false"
            ),
        ]
    )
    payload = _residency_json(summary)
    assert payload["slot_pinned_measured_decisions"] == 0
    assert payload["slot_unpinned_measured_decisions"] == 1
    assert payload["slot_pin_unrecorded_measured_decisions"] == 1


def test_json_is_none_when_no_measured_decision_exists() -> None:
    """A window with nothing measured reports ``None``, never a zero verdict."""
    summary = _analyse(
        [
            (
                f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen "
                "decision=resident_prefix_insufficient n_past_actual=none "
                "estimated_tokens=104831 reuse_ratio=none slot_owner_session=none "
                "residency_source=non_resident measurement=unavailable:no_slot "
                "min_ratio=0.50 tenants=none occupants=0 session=s3"
            )
        ]
    )
    payload = _residency_json(summary)
    assert payload["slot_pinned_measured_decisions"] is None
    assert payload["slot_unpinned_measured_decisions"] is None
    assert payload["slot_pin_unrecorded_measured_decisions"] is None


# --- rendered section -------------------------------------------------------


def test_report_renders_the_pinned_unpinned_split() -> None:
    summary = _analyse(
        [
            _decision("admit", n_past="104831", ratio="1.0000", session="s1", pin="true"),
            _decision("admit", n_past="90000", ratio="0.9000", session="s2", pin="false"),
        ]
    )
    report = _report(summary)
    assert "Slot pin (`id_slot_pinned=`)" in report
    assert "**1** pinned / **1** unpinned" in report


def test_report_states_when_the_field_is_absent_from_the_window() -> None:
    """Honesty: a pre-deploy window must say so, not print ``0 pinned``."""
    summary = _analyse(
        [
            _decision(
                "resident_prefix_insufficient",
                n_past="0",
                ratio="0.0000",
                session="s1",
                pin=None,
            )
        ]
    )
    report = _report(summary)
    assert "not recorded on any measured decision" in report
    assert "LP-0MXHNBJYD008YTRO" in report
