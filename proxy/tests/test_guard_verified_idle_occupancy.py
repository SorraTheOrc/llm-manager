"""Guard occupancy prices a verified-idle foreign lease at zero.

LP-0MXMI4TYQ002JJSC. The admission guard priced a foreign occupant's remaining
work from lease age even when the lease was verified idle (no streaming
dispatch token), while the routing concurrency gate already knew the same lease
was non-occupancy (``local_idle_lease_reuse_enabled`` /
``_is_foreign_verified_idle_non_occupancy``).

Measured incident 2026-12-13 16:18:33: `routing_idle_lease_reuse ...
candidates=1 outcome=admitted` admitted the request past the concurrency gate
on the strength of that idle lease, then the direct guard refused it with
`eta_occupancy_s=41.3 occupant_service_s=13.8 occupant_lease_s=192.6
reason=eta_exceeds_budget_direct free_slot=true`.

AC map:

- **AC1** -- an idle foreign lease (no streaming dispatch tokens) prices zero
  occupancy in the guard; an active streaming lease keeps its occupancy.
- **AC2** -- the pricing line reports whether verified-idle was applied
  (`occupant_verified_idle=true|false`).
- **AC3** -- idle lease -> occupancy 0 and the small prompt admits; active
  streaming lease -> occupancy unchanged and the small prompt refuses.
- **Rollback** -- `local_idle_lease_reuse_enabled: false` restores the
  pre-change pricing.
"""

from __future__ import annotations

import logging
import time
from unittest.mock import patch

import proxy.provider as provider
import pytest
from proxy.router_helpers import _live_prefill_occupancy

from proxy import prefill_eta

ENDPOINT = "http://localhost:8080"
MODEL = "Qwen3"
NEWCOMER_TOKENS = 2_000
OCCUPANT_SESSION = "audit-idle-occupant"
NEWCOMER_SESSION = "s-newcomer"


def _cfg(**server_overrides) -> dict:
    server = {
        "llama_server_port": 8080,
        "session_slot_pool_size": 2,
        "contention_queue_policy": "queue",
        "contention_queue_max_wait_seconds": 30,
        "contention_queue_max_depth": 4,
        "local_prefill_deadline_seconds": 180,
        "local_dispatch_lease_timeout_seconds": 30,
    }
    server.update(server_overrides)
    return {"provider_cooldown_seconds": 60, "server": server}


@pytest.fixture(autouse=True)
def _clean_state():
    prefill_eta.reset()
    yield
    prefill_eta.reset()


def _seed_calibration() -> None:
    """Calibrate the solitary (newcomer) and contended (occupant) windows."""
    for _ in range(6):
        prefill_eta.record_dispatch_sample(
            MODEL, NEWCOMER_TOKENS, 0.0, NEWCOMER_TOKENS * 3.5
        )
        prefill_eta.record_dispatch_sample(
            MODEL, NEWCOMER_TOKENS, 0.0, NEWCOMER_TOKENS * 8.33, contended=True
        )


def _occupant_record(*, streaming: list[int] | None, active: bool = True) -> dict:
    """A foreign dispatch record in the production post-acquire shape.

    ``streaming=[]`` is the verified-idle lease (nothing streaming on it);
    ``streaming=[...]`` is genuine in-flight work. ``streaming=None`` models a
    legacy record without the marker.
    """
    now = time.monotonic()
    record = {
        "backend": "local",
        "started_at": now - 2.0,
        "active": active,
        "expires_at": now + 192.6,
        "model_name": MODEL,
        "endpoint": ENDPOINT,
        "session": OCCUPANT_SESSION,
        "eta_prefill_s": 120.0,
        "new_tokens": 4_000,
        "cached_ratio": 0.0,
        "first_byte_seen": False,
        "dispatch_token": 7101,
        "dispatch_credits": [7101],
    }
    if streaming is not None:
        record["streaming_dispatch_tokens"] = list(streaming)
    return record


class _RecordSrv:
    """Stand-in for ``proxy.server`` holding one foreign dispatch record."""

    def __init__(self, records: dict, config: dict):
        self.local_dispatch_records = records
        self.local_prefill_in_flight = set()
        self.local_generating_queries = 0
        self.local_generating_sessions = set()
        self.local_active_queries = 0
        self.config = config


async def _guard_decision(records: dict, *, config: dict | None = None):
    cfg = config or _cfg()
    srv = _RecordSrv(records, cfg)
    with patch("proxy.server", srv):
        return await provider._prefill_admission_guard(
            cfg,
            {"name": "local-llama", "llama_model": MODEL},
            NEWCOMER_TOKENS,
            NEWCOMER_SESSION,
            priority="low",
            max_local=2,
            endpoint=ENDPOINT,
            reason_label="eta_exceeds_budget_direct",
            free_slot=True,
        )


def _key() -> tuple[str, str]:
    return (ENDPOINT, OCCUPANT_SESSION)


def _guard_line(caplog) -> str:
    return next(
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("local_admission_guard")
    )


# ---------------------------------------------------------------------------
# AC1 / AC3 -- verified-idle lease prices zero occupancy
# ---------------------------------------------------------------------------

def test_idle_foreign_lease_prices_zero_occupancy():
    """AC1/AC3: an idle foreign lease (empty streaming set) contributes 0."""
    _seed_calibration()
    occupancy = _live_prefill_occupancy(
        _RecordSrv({_key(): _occupant_record(streaming=[])}, _cfg()),
        exclude_session=NEWCOMER_SESSION,
        endpoint=ENDPOINT,
    )

    assert occupancy.total_seconds == 0.0
    assert occupancy.measured_service_seconds == 0.0
    assert occupancy.lease_hold_seconds == 0.0
    assert occupancy.verified_idle_excluded == 1


def test_active_streaming_foreign_lease_keeps_its_occupancy():
    """AC1/AC3: a lease holding a streaming token is genuine work."""
    _seed_calibration()
    occupancy = _live_prefill_occupancy(
        _RecordSrv({_key(): _occupant_record(streaming=[7101])}, _cfg()),
        exclude_session=NEWCOMER_SESSION,
        endpoint=ENDPOINT,
    )

    assert occupancy.total_seconds > 30.0
    assert occupancy.verified_idle_excluded == 0


def test_legacy_record_without_the_marker_keeps_pre_change_occupancy():
    """A legacy record cannot be verified idle: pricing is unchanged."""
    _seed_calibration()
    legacy = _live_prefill_occupancy(
        _RecordSrv({_key(): _occupant_record(streaming=None)}, _cfg()),
        exclude_session=NEWCOMER_SESSION,
        endpoint=ENDPOINT,
    )
    streaming = _live_prefill_occupancy(
        _RecordSrv({_key(): _occupant_record(streaming=[7101])}, _cfg()),
        exclude_session=NEWCOMER_SESSION,
        endpoint=ENDPOINT,
    )

    assert legacy.verified_idle_excluded == 0
    assert legacy.total_seconds == pytest.approx(streaming.total_seconds)


@pytest.mark.asyncio
async def test_idle_lease_admits_the_small_prompt_and_logs_verified_idle(caplog):
    """AC2/AC3: the incident prompt admits with occupancy 0, flagged in log."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration()

    decision = await _guard_decision({_key(): _occupant_record(streaming=[])})

    assert decision is not None
    assert decision.admit is True
    assert decision.eta_occupancy_seconds == 0.0
    assert decision.occupant_verified_idle is True
    line = _guard_line(caplog)
    assert "occupant_verified_idle=true" in line
    assert "eta_occupancy_s=0.0" in line


@pytest.mark.asyncio
async def test_inactive_retention_idle_lease_admits_and_is_reported(caplog):
    """AC2/AC3: an `active: false` idle retention lease (the other shape of
    the reuse predicate) also prices zero occupancy and is flagged."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration()

    decision = await _guard_decision(
        {_key(): _occupant_record(streaming=[], active=False)}
    )

    assert decision is not None
    assert decision.admit is True
    assert decision.eta_occupancy_seconds == 0.0
    assert decision.occupant_verified_idle is True
    assert "occupant_verified_idle=true" in _guard_line(caplog)


@pytest.mark.asyncio
async def test_active_streaming_lease_still_refuses_the_small_prompt(caplog):
    """AC2/AC3: active work keeps the occupancy and the refusal unchanged."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration()

    decision = await _guard_decision({_key(): _occupant_record(streaming=[7101])})

    assert decision is not None
    assert decision.admit is False
    assert decision.reason == "eta_exceeds_budget"
    assert decision.eta_occupancy_seconds > 30.0
    assert decision.occupant_verified_idle is False
    line = _guard_line(caplog)
    assert "occupant_verified_idle=false" in line


@pytest.mark.asyncio
async def test_active_streaming_and_idle_lease_occupancy_is_unchanged():
    """AC3: the streaming lease prices identically whether or not the marker
    exists on another record; the idle record adds nothing."""
    _seed_calibration()
    active_only = await _guard_decision({_key(): _occupant_record(streaming=[7101])})
    with_idle = await _guard_decision(
        {
            _key(): _occupant_record(streaming=[7101]),
            (ENDPOINT, "other-idle"): {
                **_occupant_record(streaming=[]),
                "session": "other-idle",
            },
        }
    )

    assert active_only is not None and with_idle is not None
    assert with_idle.admit is False
    assert with_idle.eta_occupancy_seconds == pytest.approx(
        active_only.eta_occupancy_seconds
    )


@pytest.mark.asyncio
async def test_rollback_key_restores_the_pre_change_occupancy():
    """AC1 rollback: `local_idle_lease_reuse_enabled: false` prices the idle
    lease again, exactly as before the reuse gate existed."""
    _seed_calibration()
    cfg = _cfg(local_idle_lease_reuse_enabled=False)

    decision = await _guard_decision(
        {_key(): _occupant_record(streaming=[])}, config=cfg
    )

    assert decision is not None
    assert decision.admit is False
    assert decision.eta_occupancy_seconds > 30.0
    assert decision.occupant_verified_idle is False
