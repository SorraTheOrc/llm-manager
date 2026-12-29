"""Bounded reconciliation when a fresh /slots snapshot proves a slot free.

LP-0MXQ2WXYP0005OA1 (parent LP-0MXQ2S74L0063ED9 AC7).

The ``local_occupancy_divergence reason=llama_reports_free_slots`` signal
fires when llama-server reports free slots while the lease gate still refuses:
a stale ``active`` dispatch record keeps pinning the gate after its stream is
gone. The cleanup sweep now reconciles such a record when a **fresh** ``/slots``
snapshot positively proves the record's assigned slot is not processing and the
record shows no live streaming credit or progress.

AC coverage:

- AC1 — a fresh snapshot proving the slot free reconciles the stale active
  record within the configured bound (the evidence max-age / sweep window).
- AC2 — a live generating stream (processing slot or live streaming token) is
  never released by this path.
- AC3 — the reconciliation logs session, endpoint, slot, evidence age and
  outcome, and double release is impossible (the record is deleted under the
  records lock; the sibling no-live-token path and this path are mutually
  exclusive per sweep iteration).
- AC4 — regression coverage for free-slot divergence, stale snapshot and live
  stream preservation.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import proxy.metrics as metrics
import proxy.observability as observability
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
        config={
            "server": {
                "local_dispatch_cleanup_interval_seconds": 10,
                "llama_server_port": 8080,
            }
        },
        local_active_queries=1,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records=records,
        local_dispatch_records_lock=asyncio.Lock(),
        local_prefill_in_flight=markers if markers is not None else {},
        local_dispatch_reconciliations=0,
        logger=MagicMock(),
    )


def _stale_record(**overrides) -> dict:
    """An active record with no live streaming token and no recent progress.

    Deliberately carries **no** ``streaming_dispatch_tokens`` marker so the
    sibling no-live-token path (LP-0MXQ2SNLK007S65X) cannot claim it — this
    item's path owns the record. The lease expires far in the future (adaptive
    lease), so only the divergence evidence can free it.
    """
    now = time.monotonic()
    record = {
        "backend": "http://127.0.0.1:8080",
        "session": "sess-stale",
        "turn": "turn-1",
        "started_at": now - 60,
        "active": True,
        "expires_at": now + 600,
        "last_progress_ts": now - 15,
        "model_name": "Qwen3",
        "dispatch_token": 1,
        "dispatch_credits": [1],
        "slot_id": 1,
        "first_byte_seen": True,
    }
    record.update(overrides)
    return record


def _fresh_free_slots(monkeypatch, *, slot_id: int = 1,
                      is_processing: bool = False, age_s: float = 2.0):
    """Install a fresh /slots detail snapshot proving *slot_id* free/busy."""
    monkeypatch.setattr(
        observability,
        "_last_slot_details_cache",
        [
            {
                "slot_id": slot_id,
                "is_processing": is_processing,
                "n_decoded": 0,
                "context_tokens": 0,
            }
        ],
    )
    monkeypatch.setattr(
        observability,
        "_last_slot_details_at",
        time.monotonic() - age_s,
    )


def _log_lines(logger) -> list[str]:
    lines = []
    for call in getattr(logger, "warning", MagicMock()).call_args_list:
        if call.args:
            try:
                lines.append(str(call.args[0]) % tuple(call.args[1:]))
                continue
            except Exception:
                pass
            lines.append(str(call))
    for call in getattr(logger, "info", MagicMock()).call_args_list:
        if call.args:
            try:
                lines.append(str(call.args[0]) % tuple(call.args[1:]))
                continue
            except Exception:
                pass
            lines.append(str(call))
    return lines


def _patch_common(monkeypatch, freed: list | None = None):
    monkeypatch.setattr(
        session_module,
        "_free_slot_assignment",
        lambda *a, **k: (freed.append((a, k)) if freed is not None else True),
    )
    monkeypatch.setattr("proxy.contention_queue.wake", AsyncMock())
    reconcile_metric = MagicMock()
    monkeypatch.setattr(
        metrics, "record_local_dispatch_reconciliation", reconcile_metric
    )
    return reconcile_metric


# ---------------------------------------------------------------------------
# AC1/AC3/AC4 — a fresh free-slot snapshot reconciles the stale record
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_free_slot_snapshot_reconciles_stale_active_record(monkeypatch):
    """AC1/AC3/AC4: one sweep releases a stale active record whose assigned
    slot a fresh /slots snapshot proves free, with the distinct reason, the
    counter, the slot-registry release, marker pop and queue wake."""
    stream_cm = _FakeStreamCM()
    record = _stale_record(stream_cm=stream_cm)
    srv = _make_srv(
        records={("local", "sess-stale"): record},
        markers={"sess-stale": object()},
    )
    _fresh_free_slots(monkeypatch, slot_id=1, is_processing=False)
    freed: list[tuple] = []
    reconcile_metric = _patch_common(monkeypatch, freed)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 1, "Stale record must be reconciled in one sweep"
    assert not srv.local_dispatch_records, "Record must be released"
    # AC4: credit reclaimed, marker popped, slot assignment freed, stream
    # closed, contention queue woken.
    assert srv.local_active_queries == 0
    assert "sess-stale" not in srv.local_prefill_in_flight
    assert len(freed) == 1
    assert freed[0][0][0] == "sess-stale"
    assert stream_cm.exits == 1
    # AC3: distinct reconciliation reason and its counter.
    assert srv.local_dispatch_reconciliations == 1
    reconcile_metric.assert_called_once_with("slots_prove_free")
    # AC3: the reconciliation line names session, endpoint, slot, evidence
    # age and outcome.
    lines = _log_lines(srv.logger)
    reconciled = [line for line in lines if "local_occupancy_reconciled" in line]
    assert len(reconciled) == 1, f"Expected one reconciled line, got {lines}"
    line = reconciled[0]
    assert "session=sess-stale" in line
    assert "endpoint=http://127.0.0.1:8080" in line
    assert "slot=1" in line
    assert "evidence_age_s=" in line
    assert "outcome=released" in line
    assert "reason=slots_prove_free" in line


@pytest.mark.asyncio
async def test_release_within_configured_bound(monkeypatch):
    """AC1: reconciliation happens within the configured bound — the sweep
    runs the evidence check every sweep interval, so a record that only just
    crossed the no-progress bound is released on the next sweep, not held for
    the ~180 s watchdog."""
    now = time.monotonic()
    srv = _make_srv(
        records={
            ("local", "sess-stale"): _stale_record(
                started_at=now - 60,
                last_progress_ts=now - 11,  # just past the 10 s bound
            )
        }
    )
    _fresh_free_slots(monkeypatch)
    _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 1
    assert not srv.local_dispatch_records


# ---------------------------------------------------------------------------
# AC2 — live streams are never released
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_processing_slot_is_never_reconciled(monkeypatch):
    """AC2: a slot still processing on the backend is a live generating
    stream — the divergence evidence must not release it."""
    srv = _make_srv(records={("local", "sess-stale"): _stale_record()})
    _fresh_free_slots(monkeypatch, slot_id=1, is_processing=True)
    _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert len(srv.local_dispatch_records) == 1


@pytest.mark.asyncio
async def test_live_streaming_token_is_never_reconciled(monkeypatch):
    """AC2: a record holding a live streaming dispatch token is never
    released by this path, even when the snapshot proves the slot free."""
    record = _stale_record(streaming_dispatch_tokens=[7])
    srv = _make_srv(records={("local", "sess-stale"): record})
    _fresh_free_slots(monkeypatch)
    _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert len(srv.local_dispatch_records) == 1


@pytest.mark.asyncio
async def test_recent_progress_is_never_reconciled(monkeypatch):
    """AC2: a record whose progress clock is inside the configured bound may
    be a young request that has not reached the backend yet — the free-slot
    evidence must not release it."""
    now = time.monotonic()
    srv = _make_srv(
        records={
            ("local", "sess-stale"): _stale_record(
                last_progress_ts=now - 1,  # well inside the 10 s bound
            )
        }
    )
    _fresh_free_slots(monkeypatch)
    _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert len(srv.local_dispatch_records) == 1


# ---------------------------------------------------------------------------
# AC4 — inconclusive and stale evidence never reconciles
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stale_snapshot_does_not_reconcile(monkeypatch):
    """AC4: a snapshot older than the configured bound is not fresh evidence
    — the record is left alone."""
    srv = _make_srv(records={("local", "sess-stale"): _stale_record()})
    _fresh_free_slots(monkeypatch, age_s=60.0)  # > 10 s bound
    _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert len(srv.local_dispatch_records) == 1


@pytest.mark.asyncio
async def test_missing_snapshot_does_not_reconcile(monkeypatch):
    """AC4: no snapshot at all is absence of evidence, never proof of a free
    slot."""
    srv = _make_srv(records={("local", "sess-stale"): _stale_record()})
    monkeypatch.setattr(observability, "_last_slot_details_cache", [])
    monkeypatch.setattr(observability, "_last_slot_details_at", 0.0)
    _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert len(srv.local_dispatch_records) == 1


@pytest.mark.asyncio
async def test_slot_absent_from_snapshot_does_not_reconcile(monkeypatch):
    """AC4: a snapshot that does not contain the record's assigned slot is
    inconclusive for it — the record is left alone."""
    srv = _make_srv(records={("local", "sess-stale"): _stale_record()})
    _fresh_free_slots(monkeypatch, slot_id=2)  # snapshot proves slot 2, not 1
    _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert len(srv.local_dispatch_records) == 1


@pytest.mark.asyncio
async def test_record_without_slot_id_does_not_reconcile(monkeypatch):
    """AC4: a record with no assigned slot cannot be proven by a slot
    snapshot — inconclusive, left alone."""
    record = _stale_record()
    record.pop("slot_id")
    srv = _make_srv(records={("local", "sess-stale"): record})
    _fresh_free_slots(monkeypatch)
    _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert len(srv.local_dispatch_records) == 1


@pytest.mark.asyncio
async def test_remote_backend_record_is_never_reconciled(monkeypatch):
    """The cached snapshot describes the local llama-server; a record
    dispatched to a different backend port cannot be proven by it."""
    record = _stale_record(backend="http://192.168.1.50:9090")
    srv = _make_srv(records={("remote", "sess-stale"): record})
    _fresh_free_slots(monkeypatch)
    _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 0
    assert len(srv.local_dispatch_records) == 1


# ---------------------------------------------------------------------------
# AC3 — coordination with the sibling no-live-token path (no double release)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sibling_path_wins_and_double_release_is_impossible(monkeypatch):
    """AC3: a record matching both paths is released exactly once, by the
    sibling no-live-token check (it runs first), and a second sweep finds
    nothing to release."""
    now = time.monotonic()
    record = _stale_record(
        streaming_dispatch_tokens=[],
        streaming_idle_since=now - 15,  # sibling: idle past the interval
    )
    srv = _make_srv(records={("local", "sess-stale"): record})
    _fresh_free_slots(monkeypatch)
    reconcile_metric = _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)
    assert removed == 1
    reconcile_metric.assert_called_once_with("active_no_streaming_token")

    # Second sweep: the record is gone — no second release, no second count.
    removed_again = await helpers._cleanup_stale_local_dispatch(srv)
    assert removed_again == 0
    assert not srv.local_dispatch_records
    assert srv.local_dispatch_reconciliations == 1
    reconcile_metric.assert_called_once()


@pytest.mark.asyncio
async def test_empty_marker_within_interval_uses_slots_evidence(monkeypatch):
    """AC3: an empty streaming marker whose idle stamp is still inside the
    sibling interval is not the sibling's to release; the fresh free-slot
    evidence reconciles it exactly once under the distinct reason."""
    now = time.monotonic()
    record = _stale_record(
        streaming_dispatch_tokens=[],
        streaming_idle_since=now - 2,  # inside the 10 s sibling interval
    )
    srv = _make_srv(records={("local", "sess-stale"): record})
    _fresh_free_slots(monkeypatch)
    reconcile_metric = _patch_common(monkeypatch)

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 1
    reconcile_metric.assert_called_once_with("slots_prove_free")
    assert srv.local_dispatch_reconciliations == 1


# ---------------------------------------------------------------------------
# Unit-level evidence function
# ---------------------------------------------------------------------------


def test_evidence_function_requires_fresh_free_snapshot(monkeypatch):
    """The evidence helper returns the slot and age only for a fresh snapshot
    proving the assigned slot free; every other shape is ``None``."""
    srv = _make_srv(records={})
    now = time.monotonic()

    # Fresh + free → evidence.
    monkeypatch.setattr(
        observability,
        "_last_slot_details_cache",
        [{"slot_id": 1, "is_processing": False}],
    )
    monkeypatch.setattr(observability, "_last_slot_details_at", now - 1.0)
    evidence = helpers._slots_free_divergence_evidence(
        srv, _stale_record(), now=now
    )
    assert evidence is not None
    assert evidence["slot_id"] == 1
    assert 0.0 <= evidence["evidence_age_s"] <= 10.0

    # Stale snapshot → None.
    monkeypatch.setattr(observability, "_last_slot_details_at", now - 60.0)
    assert (
        helpers._slots_free_divergence_evidence(
            srv, _stale_record(), now=now
        )
        is None
    )

    # Processing slot → None.
    monkeypatch.setattr(
        observability,
        "_last_slot_details_cache",
        [{"slot_id": 1, "is_processing": True}],
    )
    monkeypatch.setattr(observability, "_last_slot_details_at", now - 1.0)
    assert (
        helpers._slots_free_divergence_evidence(
            srv, _stale_record(), now=now
        )
        is None
    )

    # Inactive record → None.
    assert (
        helpers._slots_free_divergence_evidence(
            srv, _stale_record(active=False), now=now
        )
        is None
    )
