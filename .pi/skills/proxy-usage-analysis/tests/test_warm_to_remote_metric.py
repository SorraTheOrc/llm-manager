"""Warm-prompt → remote fallback metric (LP-0MXUB6XBL009R0HK).

The admission-guard regression the metric makes repeatable: a session starts
local and then goes remote on a request the routing gate just classified as
warm with only a handful of new tokens (``cache_state=warm``,
``new_tokens < 5,000``) and/or on a guard rejection whose reason is the flat
``prefill_budget_exceeded`` cap.

What is pinned:

- ``routing_check`` lines parse into their own event carrying the gate's
  ``estimated_tokens`` / ``new_tokens`` / ``cached_ratio`` / ``cache_state``
  (and tolerate old lines that predate ``cache_state``);
- ``--json`` gains an additive ``warm_to_remote_fallback`` block counting the
  matching sessions over the analysis window;
- every pre-existing ``--json`` field is unchanged by the new parse path —
  the block is purely additive.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import aggregation
import bucketing
import log_parser
import reporting

WINDOW_START = datetime(2026, 12, 19, 10, 0, 0)
WINDOW_END = datetime(2026, 12, 19, 15, 0, 0)

RECORDED_ROUTING_CHECK = (
    "2026-12-19 10:36:09,000 - INFO - routing_check provider=local-qwen "
    "model=Qwen estimated_tokens=34219 cold_threshold=32768 warm_threshold=131072 "
    "new_tokens=4 cached_ratio=1.00 cache_state=warm messages=12 "
    "session=herdr-1797618818-2668634-11120 "
    "chain_hold_cycle=0 preference=local-preferred"
)
LEGACY_ROUTING_CHECK = (
    "2026-08-02 13:57:33,529 - INFO - routing_check provider=local-qwen3 "
    "model=Qwen3 estimated_tokens=12217 cold_threshold=39594 warm_threshold=39594 "
    "new_tokens=12217 cached_ratio=0.00 messages=2 "
    "session=019fc28d-051b-75fd-9f88-1c336f6779e0"
)


def _schedule() -> bucketing.SlotSchedule:
    return bucketing.schedule_from_entries([("23:59", 8), ("10:00", 6)])


def _stream_started(ts: str, session: str, provider: str, model: str) -> str:
    return (
        f"2026-12-19 {ts},000 - INFO - Stream started: provider={provider} "
        f"model={model} session={session}"
    )


def _stream_finished(ts: str, session: str, provider: str, model: str) -> str:
    return (
        f"2026-12-19 {ts},000 - INFO - Stream finished: reason=stop "
        f"session={session} provider={provider} model={model} tokens=10/5/15"
    )


def _routing_check(
    ts: str,
    session: str,
    *,
    estimated: int,
    new_tokens: int,
    cached_ratio: str,
    cache_state: str,
) -> str:
    return (
        f"2026-12-19 {ts},000 - INFO - routing_check provider=local-qwen "
        f"model=Qwen estimated_tokens={estimated} cold_threshold=32768 "
        f"warm_threshold=131072 new_tokens={new_tokens} "
        f"cached_ratio={cached_ratio} cache_state={cache_state} messages=12 "
        f"session={session} chain_hold_cycle=0 preference=local-preferred"
    )


def _guard_reject(ts: str, session: str, reason: str = "prefill_budget_exceeded") -> str:
    return (
        f"2026-12-19 {ts},000 - INFO - local_admission_guard decision=reject "
        f"reason={reason} enforced=true eta_prefill_s=0.0 budget_s=30.0 "
        f"new_tokens=34215 budget_tokens=25000 capacity_basis=cold "
        f"deadline_capacity_tokens=unknown eta_pricing_basis=measured "
        f"eta_pricing_ratio=0.0001 free_slot=true priority=low policy=reject "
        f"model=Qwen provider=local-llama session={session}"
    )


def _events(lines: list[str]) -> list:
    return [e for e in (log_parser.parse_log_line(ln) for ln in lines) if e is not None]


def _summary(lines: list[str]):
    return aggregation.aggregate(_events(lines), WINDOW_START, WINDOW_END, _schedule())


def _fallback_session_lines(
    session: str,
    *,
    routing_check: str | None = None,
    guard: str | None = None,
) -> list[str]:
    """A session that starts local and then moves to remote."""
    lines = [
        _stream_started("10:01:00", session, "local", "Qwen3"),
        _stream_finished("10:01:02", session, "local", "Qwen3"),
    ]
    if routing_check is not None:
        lines.append(routing_check)
    if guard is not None:
        lines.append(guard)
    lines.extend(
        [
            _stream_started("10:01:05", session, "opencode", "deepseek-v4-flash"),
            _stream_finished("10:01:07", session, "opencode", "deepseek-v4-flash"),
        ]
    )
    return lines


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class TestRoutingCheckParsing:
    def test_recorded_warm_routing_check_parses_gate_evidence(self):
        ev = log_parser.parse_log_line(RECORDED_ROUTING_CHECK)
        assert ev is not None
        assert ev.kind == "routing_check"
        assert ev.session == "herdr-1797618818-2668634-11120"
        assert ev.provider == "local-qwen"
        assert ev.model == "Qwen"
        assert ev.estimated_tokens == 34219
        assert ev.new_tokens == 4
        assert ev.cached_ratio == 1.0
        assert ev.cache_state == "warm"

    def test_legacy_routing_check_without_cache_state_still_parses(self):
        ev = log_parser.parse_log_line(LEGACY_ROUTING_CHECK)
        assert ev is not None
        assert ev.kind == "routing_check"
        assert ev.session == "019fc28d-051b-75fd-9f88-1c336f6779e0"
        assert ev.estimated_tokens == 12217
        assert ev.new_tokens == 12217
        assert ev.cached_ratio == 0.0
        assert ev.cache_state is None


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------


class TestWarmToRemoteFallbackMetric:
    def _mixed_lines(self) -> list[str]:
        lines: list[str] = []
        # Warm + small new_tokens, fell back remote.
        lines += _fallback_session_lines(
            "sess-warm",
            routing_check=_routing_check(
                "10:01:01",
                "sess-warm",
                estimated=34219,
                new_tokens=4,
                cached_ratio="1.00",
                cache_state="warm",
            ),
        )
        # Cold routing evidence, but the guard refused on prefill_budget_exceeded.
        lines += _fallback_session_lines(
            "sess-budget",
            routing_check=_routing_check(
                "10:02:01",
                "sess-budget",
                estimated=34219,
                new_tokens=34219,
                cached_ratio="0.00",
                cache_state="cold",
            ),
            guard=_guard_reject("10:01:01", "sess-budget"),
        )
        # Warm but new_tokens at/over the 5,000 threshold, no budget refusal:
        # not counted.
        lines += _fallback_session_lines(
            "sess-large-new",
            routing_check=_routing_check(
                "10:03:01",
                "sess-large-new",
                estimated=34219,
                new_tokens=6000,
                cached_ratio="0.82",
                cache_state="warm",
            ),
        )
        # Cold prompt, fell back for a different reason: not counted.
        lines += _fallback_session_lines(
            "sess-cold",
            routing_check=_routing_check(
                "10:04:01",
                "sess-cold",
                estimated=34219,
                new_tokens=34219,
                cached_ratio="0.00",
                cache_state="cold",
            ),
            guard=_guard_reject("10:01:01", "sess-cold", reason="eta_exceeds_budget"),
        )
        # A warm request that stayed local is not a fallback session.
        lines += [
            _stream_started("10:05:00", "sess-local", "local", "Qwen3"),
            _routing_check(
                "10:05:01",
                "sess-local",
                estimated=34219,
                new_tokens=4,
                cached_ratio="1.00",
                cache_state="warm",
            ),
            _stream_finished("10:05:02", "sess-local", "local", "Qwen3"),
        ]
        return lines

    def test_counts_sessions_that_started_local_then_went_remote(self):
        summary = _summary(self._mixed_lines())
        block = reporting.summary_to_json(summary)["warm_to_remote_fallback"]
        assert block["sessions"] == 2
        assert block["warm_small_new_tokens_sessions"] == 1
        assert block["prefill_budget_exceeded_sessions"] == 1
        assert block["new_tokens_threshold"] == 5000
        assert block["session_ids"] == ["sess-budget", "sess-warm"]

    def test_empty_window_reports_zero_counts_not_null(self):
        block = reporting.summary_to_json(_summary([]))["warm_to_remote_fallback"]
        assert block["sessions"] == 0
        assert block["warm_small_new_tokens_sessions"] == 0
        assert block["prefill_budget_exceeded_sessions"] == 0
        assert block["session_ids"] == []

    def test_warm_routing_check_after_the_remote_move_does_not_count(self):
        session = "sess-after-move"
        lines = _fallback_session_lines(session)
        lines.append(
            _routing_check(
                "10:01:06",
                session,
                estimated=34219,
                new_tokens=4,
                cached_ratio="1.00",
                cache_state="warm",
            )
        )
        summary = _summary(lines)
        block = reporting.summary_to_json(summary)["warm_to_remote_fallback"]
        assert block["sessions"] == 0


class TestAdditiveJsonContract:
    def test_existing_output_fields_are_unchanged_by_the_new_metric(self):
        """Adding the block must not alter any pre-existing ``--json`` field."""
        lines = [
            _stream_started("10:01:00", "sess-warm", "local", "Qwen3"),
            _routing_check(
                "10:01:01",
                "sess-warm",
                estimated=34219,
                new_tokens=4,
                cached_ratio="1.00",
                cache_state="warm",
            ),
            _guard_reject("10:01:01", "sess-warm"),
            _stream_started("10:01:05", "sess-warm", "opencode", "deepseek"),
            _stream_finished("10:01:07", "sess-warm", "opencode", "deepseek"),
            "2026-12-19 10:06:00,000 - INFO - Fallback triggered for model=hybrid, "
            "from=local-qwen, to=opencode, reason=local_admission_guard "
            "session=sess-warm attempt=1",
        ]
        without_checks = [ln for ln in lines if "routing_check " not in ln]

        with_block = reporting.summary_to_json(_summary(lines))
        without_block = reporting.summary_to_json(_summary(without_checks))

        assert "warm_to_remote_fallback" in with_block
        assert "warm_to_remote_fallback" in without_block
        # Every pre-existing field is byte-for-byte equal once the additive
        # block is set aside.
        existing_with = {
            k: v for k, v in with_block.items() if k != "warm_to_remote_fallback"
        }
        existing_without = {
            k: v
            for k, v in without_block.items()
            if k != "warm_to_remote_fallback"
        }
        assert json.dumps(existing_with, sort_keys=True, default=str) == json.dumps(
            existing_without, sort_keys=True, default=str
        )
