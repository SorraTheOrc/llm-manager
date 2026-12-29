"""Bounded reconciliation of active dispatch records with no live streaming token.

LP-0MXQ2SNLK007S65X (parent LP-0MXQ2S74L0063ED9 AC3/AC6).

An ``active`` dispatch record whose ``streaming_dispatch_tokens`` marker is
present and empty is a finished-but-unreleased lease: every dispatch that took
a credit has already emitted its terminal chunk. Left alone, the sweep extends
it on ``recent_progress`` or waits for the ~180 s ``decode_stalled`` watchdog,
so its credit and slot assignment keep logically blocking the local gate while
free physical slots exist.

AC coverage:

- AC1 — an active record with no live streaming token is reconciled within one
  configured sweep interval (default 10 s, capped at 30 s), not at the 180 s
  decode watchdog.
- AC2 — the release is logged with the distinct reason
  ``active_no_streaming_token`` and names session, endpoint, record age and
  token evidence.
- AC3 — live generating records (non-empty streaming set) and legacy/unmarked
  records are untouched.
- AC4 — the sweep wakes the contention queue and cleans the prefill marker and
  slot assignment.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import proxy.metrics as metrics
import proxy.router_helpers as helpers
import proxy.session as session_module
import pytest


class _FakeStreamCM:
    def __init__(self):
        self.exits = 0

    async def __aexit__(self, *args):
        self.exits += 1


def _make_srv(records: dict, markers: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        config={"server": {"local_dispatch_cleanup_interval_seconds": 10}},
        local_active_queries=1,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records=records,
        local_dispatch_records_lock=asyncio.Lock(),
        local_prefill_in_flight=markers if markers is not None else {},
        local_dispatch_reconciliations=0,
        logger=MagicMock(),
    )


def _active_record(**overrides) -> dict:
    now = time.monotonic()
    record = {
        "backend": "http://127.0.0.1:8080",
        "session": "sess-stale",
        "turn": "turn-1",
        "started_at": now - 25,
        "active": True,
        # Adaptive lease far in the future: expiry alone would not free it.
        "expires_at": now + 600,
        "last_progress_ts": now,
        "model_name": "Qwen3",
        "dispatch_token": 1,
        "dispatch_credits": [1],
        # Terminal chunk already seen: no live streaming token.
        "streaming_dispatch_tokens": [],
        "streaming_idle_since": now - 15,
        "first_byte_seen": True,
    }
    record.update(overrides)
    return record


def _warning_lines(srv) -> list[str]:
    lines = []
    for call in srv.logger.warning.call_args_list:
        if call.args:
            try:
                lines.append(str(call.args[0]) % tuple(call.args[1:]))
                continue
            except Exception:
                pass
        lines.append(str(call))
    return lines


# ---------------------------------------------------------------------------
# AC1/AC2/AC4 — reconciliation of a stale active-no-token record
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_active_record_without_streaming_token_is_reconciled(monkeypatch):
    """AC1/AC4: one sweep reconciles an active record whose streaming set has
    been empty for more than one sweep interval, even though its lease expires
    far in the future and its progress clock is fresh."""
    stream_cm = _FakeStreamCM()
    record = _active_record(stream_cm=stream_cm)
    srv = _make_srv(
        records={("local", "sess-stale"): record},
        markers={"sess-stale": object()},
    )
    freed: list[tuple] = []
    monkeypatch.setattr(
        session_module,
        "_free_slot_assignment",
        lambda *a, **k: freed.append((a, k)),
    )
    wake_mock = AsyncMock()
    monkeypatch.setattr("proxy.contention_queue.wake", wake_mock)
    reconcile_metric = MagicMock()
    monkeypatch.setattr(
        metrics, "record_local_dispatch_reconciliation", reconcile_metric
    )
    slot_probe = AsyncMock(return_value=False)
    monkeypatch.setattr(helpers, "_query_slot_processing", slot_probe)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 1, "Stale active record must be reconciled in one sweep"
    assert not srv.local_dispatch_records, "Record must be released"
    # Never reaches the /slots probe: reconciled in phase 1 before expiry.
    assert slot_probe.await_count == 0
    # AC4: credit reclaimed, marker popped, slot assignment freed, stream
    # closed, contention queue woken.
    assert srv.local_active_queries == 0
    assert "sess-stale" not in srv.local_prefill_in_flight
    assert len(freed) == 1
    assert freed[0][0][0] == "sess-stale"
    assert freed[0][1].get("endpoint") == "http://127.0.0.1:8080"
    assert stream_cm.exits == 1
    wake_mock.assert_awaited_once_with(1)
    # Counter/status field and metric incremented with the distinct reason.
    assert srv.local_dispatch_reconciliations == 1
    reconcile_metric.assert_called_once_with("active_no_streaming_token")


@pytest.mark.asyncio
async def test_reconciliation_log_names_reason_session_endpoint_age_and_tokens(
    monkeypatch,
):
    """AC2: the release line carries the distinct reason and the required
    evidence: session, endpoint, record age and token evidence."""
    srv = _make_srv(records={("local", "sess-stale"): _active_record()})
    monkeypatch.setattr(
        session_module, "_free_slot_assignment", lambda *a, **k: None
    )
    monkeypatch.setattr("proxy.contention_queue.wake", AsyncMock())
    monkeypatch.setattr(
        metrics, "record_local_dispatch_reconciliation", MagicMock()
    )

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 1
    lines = _warning_lines(srv)
    released = [line for line in lines if "lease_released" in line]
    assert len(released) == 1, f"Expected one release line, got {lines}"
    line = released[0]
    assert "reason=active_no_streaming_token" in line
    assert "session=sess-stale" in line
    assert "endpoint=http://127.0.0.1:8080" in line
    assert "elapsed_s=25" in line or "elapsed_s=2" in line  # record age
    assert "streaming_tokens=0" in line
    assert "held_credits=1" in line
    assert "idle_s=" in line
    # Distinct from the decode / idle watchdog reasons.
    assert "decode_stalled" not in " ".join(lines)
    assert "idle_timeout" not in " ".join(lines)


@pytest.mark.asyncio
async def test_multiple_held_credits_are_all_reclaimed(monkeypatch):
    """AC4: a record holding several leaked credits reclaims every one of them
    so ``local_active_queries`` keeps matching the record set."""
    record = _active_record(
        dispatch_token=2,
        dispatch_credits=[1, 2],
    )
    srv = _make_srv(records={("local", "sess-stale"): record})
    srv.local_active_queries = 2
    monkeypatch.setattr(
        session_module, "_free_slot_assignment", lambda *a, **k: None
    )
    monkeypatch.setattr("proxy.contention_queue.wake", AsyncMock())
    monkeypatch.setattr(
        metrics, "record_local_dispatch_reconciliation", MagicMock()
    )

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 1
    assert srv.local_active_queries == 0
    assert "held_credits=2" in " ".join(_warning_lines(srv))


# ---------------------------------------------------------------------------
# AC1 — the threshold is one sweep interval, capped at 30 s
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fresh_idle_stamp_is_not_reconciled_yet(monkeypatch):
    """AC1: a record whose streaming set became empty less than one sweep
    interval ago is left alone until the interval has passed."""
    record = _active_record(streaming_idle_since=time.monotonic() - 1.0)
    srv = _make_srv(records={("local", "sess-fresh"): record})
    wake_mock = AsyncMock()
    monkeypatch.setattr("proxy.contention_queue.wake", wake_mock)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert srv.local_dispatch_records, "Fresh idle record must be preserved"
    assert srv.local_active_queries == 1
    wake_mock.assert_not_awaited()


def test_default_sweep_interval_is_within_the_ac_bound():
    """AC1: the default sweep interval is 10 s and the reconciliation
    threshold is capped at 30 s regardless of a longer sweep config."""
    default_srv = SimpleNamespace(config={"server": {}})
    assert helpers._get_dispatch_cleanup_interval_seconds(default_srv) == 10.0
    assert helpers._get_streaming_reconcile_seconds(default_srv) <= 30.0
    slow_srv = SimpleNamespace(
        config={"server": {"local_dispatch_cleanup_interval_seconds": 120}}
    )
    assert helpers._get_dispatch_cleanup_interval_seconds(slow_srv) == 120.0
    assert helpers._get_streaming_reconcile_seconds(slow_srv) == 30.0


# ---------------------------------------------------------------------------
# AC3 — live and unmarked records are untouched
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_streaming_record_is_untouched(monkeypatch):
    """AC3: a record whose live request still holds a streaming credit is
    never reconciled, however old the record is."""
    record = _active_record(
        streaming_dispatch_tokens=[1],
        streaming_idle_since=time.monotonic() - 600,
    )
    srv = _make_srv(records={("local", "sess-live"): record})
    wake_mock = AsyncMock()
    monkeypatch.setattr("proxy.contention_queue.wake", wake_mock)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert "sess-live" in [k[1] for k in srv.local_dispatch_records if isinstance(k, tuple)]
    assert srv.local_active_queries == 1
    wake_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_unmarked_legacy_record_is_untouched(monkeypatch):
    """AC3: a record with no ``streaming_dispatch_tokens`` marker has no
    evidence of a finished stream and keeps the legacy behaviour."""
    record = _active_record()
    del record["streaming_dispatch_tokens"]
    del record["streaming_idle_since"]
    srv = _make_srv(records={("local", "sess-legacy"): record})
    monkeypatch.setattr("proxy.contention_queue.wake", AsyncMock())

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert len(srv.local_dispatch_records) == 1
    assert srv.local_active_queries == 1


def test_reconcile_reason_is_none_without_an_idle_stamp():
    """AC3: an empty streaming set with no idle stamp cannot be timed, so no
    reconciliation reason is returned (conservative)."""
    srv = SimpleNamespace(config={"server": {}})
    record = _active_record()
    del record["streaming_idle_since"]
    assert helpers._streaming_reconcile_reason(srv, record) is None
    assert (
        helpers._streaming_reconcile_reason(
            srv, _active_record(streaming_dispatch_tokens=[1])
        )
        is None
    )
    assert (
        helpers._streaming_reconcile_reason(srv, _active_record(active=False))
        is None
    )
    assert (
        helpers._streaming_reconcile_reason(srv, _active_record())
        == helpers.ACTIVE_NO_STREAMING_TOKEN_REASON
    )


# ---------------------------------------------------------------------------
# AC1 — the idle stamp tracks the streaming-token lifecycle
# ---------------------------------------------------------------------------


def test_streaming_idle_stamp_is_set_when_the_set_empties_and_cleared_on_join():
    """AC1: the stamp appears when the terminal chunk empties the streaming
    set and is cleared the moment a new live token joins the record."""
    now = time.monotonic()
    record = {
        "dispatch_credits": [1],
        "streaming_dispatch_tokens": [1],
    }
    helpers._prune_streaming_dispatch_tokens(record)
    assert "streaming_idle_since" not in record, (
        "A live streaming token must not carry an idle stamp"
    )

    # Terminal chunk: the last streaming token leaves the set.
    record["streaming_dispatch_tokens"] = []
    helpers._prune_streaming_dispatch_tokens(record)
    assert record["streaming_idle_since"] <= time.monotonic()
    assert record["streaming_idle_since"] >= now

    # A later turn joins the same active record with a new live token.
    record["dispatch_credits"] = [1, 2]
    helpers._add_streaming_dispatch_token(record, 2)
    assert "streaming_idle_since" not in record, (
        "Joining a live token must clear the idle stamp"
    )


# ---------------------------------------------------------------------------
# Scope — /health field and metrics counter
# ---------------------------------------------------------------------------


def test_health_reports_the_reconciliation_count():
    """Scope: ``/health`` exposes the process-lifetime reconciliation count."""
    from test_gpu_wedge_detection import _call_health_check, _make_server_mock

    srv = _make_server_mock(gpu_wedge_detected=False)
    srv.local_dispatch_reconciliations = 3
    result = _call_health_check(srv)
    assert result["local_dispatch_reconciliations"] == 3


def test_reconciliation_metric_increments_the_reason_label(monkeypatch):
    """Scope: the Prometheus counter records the reconciliation reason."""

    class _FakeCounter:
        def __init__(self):
            self.labels_used: list[dict] = []
            self.increments = 0

        def labels(self, **kwargs):
            self.labels_used.append(kwargs)
            return self

        def inc(self):
            self.increments += 1

    fake = _FakeCounter()
    monkeypatch.setattr(metrics, "_enabled", True)
    monkeypatch.setattr(
        metrics, "llama_local_dispatch_reconciliations_total", fake
    )

    metrics.record_local_dispatch_reconciliation("active_no_streaming_token")

    assert fake.labels_used == [{"reason": "active_no_streaming_token"}]
    assert fake.increments == 1
