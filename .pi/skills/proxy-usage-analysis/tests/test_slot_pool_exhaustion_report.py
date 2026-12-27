"""Slot-ownership pool exhaustion in the usage report (LP-0MXHNBSR0001E88G).

The proxy emits ``slot_pool_exhausted`` once per pool-state change (the onset
of exhaustion, and any change of holders) when every slot of a local backend's
pool is bound (``proxy.session._assign_slot_locked``). This module verifies the
reporting half:

- AC1 the line parses as its own event kind with its endpoint, pool size,
  holder count and ``<session>@slot<id>:<age>s`` holder list, and a truncated
  line stays parseable with ``None`` detail rather than a guess;
- AC2 ``summary_to_json`` exposes the count and the per-endpoint breakdown
  under **additive** keys (no existing key changes meaning or value);
- AC3 a window with one exhaustion per state change counts pool states, not
  denied requests.

The production-side emission (one line per state change, with holder names and
ages) is pinned by
``proxy/tests/test_slot_ownership_lifecycle.py::test_pool_exhaustion_is_logged_once_per_pool_state_change``.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import aggregation  # noqa: E402
import bucketing  # noqa: E402
import log_parser  # noqa: E402
import reporting  # noqa: E402

WINDOW_START = datetime(2026, 12, 10, 10, 0, 0)
WINDOW_END = datetime(2026, 12, 10, 12, 0, 0)

ENDPOINT = "http://192.168.0.199:8080"

LINE_TWO_HOLDERS = (
    "2026-12-10 10:21:29,123 - INFO - slot_pool_exhausted "
    f"endpoint={ENDPOINT} pool_size=2 holder_count=2 "
    "holders=01a25fbd-...@slot0:3600.5s,01a25fa1-...@slot1:125.0s"
)
LINE_OTHER_ENDPOINT = (
    "2026-12-10 10:45:00,000 - INFO - slot_pool_exhausted "
    "endpoint=http://192.168.0.200:8080 pool_size=2 holder_count=1 "
    "holders=01a25fbd-...@slot0:90.0s"
)
LINE_TRUNCATED = (
    "2026-12-10 11:00:00,000 - INFO - slot_pool_exhausted"
)


def _schedule():
    return bucketing.schedule_from_entries([])


def _analyse(lines: list[str]):
    events = [
        e for e in (log_parser.parse_log_line(ln) for ln in lines) if e is not None
    ]
    return aggregation.aggregate(events, WINDOW_START, WINDOW_END, _schedule())


def test_exhaustion_line_parses_as_its_own_kind() -> None:
    event = log_parser.parse_log_line(LINE_TWO_HOLDERS)
    assert event is not None
    assert event.kind == "slot_pool_exhausted"
    assert event.endpoint == ENDPOINT
    assert event.pool_size == 2
    assert event.holder_count == 2
    assert event.holders == "01a25fbd-...@slot0:3600.5s,01a25fa1-...@slot1:125.0s"


def test_truncated_exhaustion_line_keeps_none_detail() -> None:
    event = log_parser.parse_log_line(LINE_TRUNCATED)
    assert event is not None
    assert event.kind == "slot_pool_exhausted"
    assert event.endpoint is None
    assert event.pool_size is None
    assert event.holder_count is None
    assert event.holders is None


def test_summary_json_counts_pool_states_and_endpoints() -> None:
    summary = _analyse([LINE_TWO_HOLDERS, LINE_OTHER_ENDPOINT, LINE_TRUNCATED])
    assert len(summary.pool_exhausted_events) == 3

    payload = reporting.summary_to_json(summary)
    assert payload["residency_pool_exhausted_events"] == 3
    assert payload["residency_pool_exhausted_by_endpoint"] == {
        ENDPOINT: 1,
        "http://192.168.0.200:8080": 1,
        "none": 1,
    }


def test_exhaustion_count_is_additive() -> None:
    """No pre-existing residency key changes value when this kind is present."""
    line = (
        "2026-12-10 10:21:29,123 - INFO - routing_resident_prefix provider=local "
        "model=Qwen decision=resident_prefix_insufficient n_past_actual=none "
        "estimated_tokens=130000 residency_source=non_resident "
        "measurement=unavailable:no_slot session=01a25fbc-... slot_candidate=none"
    )
    base = reporting.summary_to_json(_analyse([line]))
    with_pool = reporting.summary_to_json(
        _analyse([line, LINE_TWO_HOLDERS, LINE_OTHER_ENDPOINT])
    )
    for key in (
        "residency_decisions",
        "residency_resident_admits",
        "residency_evicted_denials",
        "residency_measured_decisions",
        "residency_unmeasured_reasons",
    ):
        assert key in base
        assert with_pool[key] == base[key], f"{key} changed meaning with the new kind"
    assert base["residency_decisions"] == 1
    # The pool-state count is its own additive key.
    assert with_pool["residency_pool_exhausted_events"] == 2
    assert base["residency_pool_exhausted_events"] == 0
