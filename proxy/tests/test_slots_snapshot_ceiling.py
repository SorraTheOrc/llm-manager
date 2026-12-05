"""Bound the served slot snapshot (LP-0MW1VVKPF001ZAV5).

Slice 3 of LP-0MW1VDWY0007EMH7 — **this is the actual defect**. On 2026-11-04
``/llama/local/status`` published ``slots_snapshot_age_seconds=29825.67``
(8 h 17 m) **and kept claiming availability** from that fossil:
``available_slots=2 capacity_hint=idle``. ``slots_snapshot_age_seconds`` was
reported but never enforced, so a single frozen snapshot could starve the
dispatcher indefinitely.

The counts cache was already bounded (``SLOT_COUNTS_STALE_AFTER_SECONDS``,
1 h); the *per-slot detail* cache (``_last_slot_details_cache`` /
``_last_slot_details_at``) had no bound at all. This module pins the new
``local_slots_max_snapshot_age_seconds`` ceiling:

* the knob resolves config-first, then env, then a default derived from the
  status poll cadence (never a hard-coded magic hour);
* past the ceiling the proxy stops serving the stale list: ``slots`` is empty,
  availability is not claimed from the fossil, and the reason is
  ``snapshot_too_old``;
* below the ceiling the existing graceful-degradation behaviour is unchanged,
  including the true age;
* recovery is automatic — the next successful ``/slots?model=…`` poll restores
  a fresh surface with no restart.
"""

from __future__ import annotations

import contextlib
import logging
import time
from unittest.mock import patch

import httpx
import pytest
from clock_test_utils import FrozenClock, backdated_stamp

from proxy import observability as obs

# ======================================================================
# The knob
# ======================================================================


class TestCeilingKnob:
    """``local_slots_max_snapshot_age_seconds`` resolution order."""

    def test_default_is_derived_from_the_poll_cadence(self):
        """The default is cadence-derived, not a magic hour."""
        default = obs.local_slots_max_snapshot_age_seconds(config={})
        assert default == max(
            120.0, 10.0 * obs.STATUS_POLL_CADENCE_SECONDS
        )
        assert default != 3600.0, (
            "the ceiling must be a small multiple of the poll cadence, not the "
            "counts-cache hour"
        )

    def test_config_value_wins(self):
        cfg = {"server": {"local_slots_max_snapshot_age_seconds": 45}}
        assert obs.local_slots_max_snapshot_age_seconds(config=cfg) == 45.0

    def test_env_value_used_when_config_absent(self, monkeypatch):
        monkeypatch.setenv("LOCAL_SLOTS_MAX_SNAPSHOT_AGE_SECONDS", "77")
        assert obs.local_slots_max_snapshot_age_seconds(config={}) == 77.0

    def test_config_beats_env(self, monkeypatch):
        monkeypatch.setenv("LOCAL_SLOTS_MAX_SNAPSHOT_AGE_SECONDS", "77")
        cfg = {"server": {"local_slots_max_snapshot_age_seconds": 45}}
        assert obs.local_slots_max_snapshot_age_seconds(config=cfg) == 45.0

    @pytest.mark.parametrize("bad", ["not-a-number", "", "0", "-5", None])
    def test_unparseable_value_falls_back_to_the_default(self, bad, monkeypatch):
        """A bad value never raises and never disables the bound."""
        monkeypatch.setenv("LOCAL_SLOTS_MAX_SNAPSHOT_AGE_SECONDS", str(bad))
        default = max(120.0, 10.0 * obs.STATUS_POLL_CADENCE_SECONDS)
        assert obs.local_slots_max_snapshot_age_seconds(config={}) == default
        cfg = {"server": {"local_slots_max_snapshot_age_seconds": bad}}
        assert obs.local_slots_max_snapshot_age_seconds(config=cfg) == default

    def test_missing_server_section_is_safe(self):
        default = max(120.0, 10.0 * obs.STATUS_POLL_CADENCE_SECONDS)
        assert obs.local_slots_max_snapshot_age_seconds(config=None) == default
        assert obs.local_slots_max_snapshot_age_seconds(config={"server": None}) == default


class TestFabricatedFossilIsHostIndependent:
    """A back-dated fossil stamp must not depend on host uptime.

    ``time.monotonic()`` starts near zero at boot, so seeding
    ``time.monotonic() - 29_825`` produced a *negative* stamp on a host up for
    under 8 h 17 m. The age helpers treat a non-positive stamp as "never
    fetched", so the fossil silently degraded to "no snapshot" and every
    ceiling assertion below passed only on long-uptime hosts. These two
    properties are what ``clock_test_utils`` guarantees.
    """

    def test_backdated_stamp_stays_positive(self):
        assert backdated_stamp(29_825.67) > 0.0

    def test_backdated_stamp_reads_back_as_the_intended_age(self):
        stamp = backdated_stamp(29_825.67)
        assert FrozenClock().monotonic() - stamp == pytest.approx(29_825.67)


class TestTooOldPredicate:
    """``slots_snapshot_too_old`` is a plain, total comparison."""

    @pytest.mark.parametrize(
        "age,ceiling,expected",
        [
            (0.0, 300.0, False),
            (299.9, 300.0, False),
            (300.0, 300.0, False),  # the ceiling is the last acceptable age
            (300.1, 300.0, True),
            (29825.67, 300.0, True),
        ],
    )
    def test_comparison(self, age, ceiling, expected):
        assert obs.slots_snapshot_too_old(age, ceiling) is expected

    def test_unknown_age_is_not_too_old(self):
        """No age is no evidence of staleness — never fail on a missing age."""
        assert obs.slots_snapshot_too_old(None, 300.0) is False


# ======================================================================
# Payload enforcement
# ======================================================================


class _Resp:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    async def json(self):
        return self._payload


class _NoopLock:
    def locked(self):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass


class _ScriptedClient:
    """Router-mode client whose ``/slots`` behaviour a test scripts per poll."""

    def __init__(self, ok=True, slots=None):
        self.ok = ok
        self.slots = (
            [{"id": 0, "is_processing": False}, {"id": 1, "is_processing": False}]
            if slots is None
            else list(slots)
        )

    async def get(self, url, **kwargs):
        if not self.ok:
            return _Resp(500)
        return _Resp(200, self.slots)


class _HttpxShim:
    def __init__(self, client):
        self.AsyncClient = lambda **kwargs: client

    def __getattr__(self, name):
        return getattr(httpx, name)


FOSSIL = [
    {"slot_id": 0, "is_processing": False, "n_decoded": None},
    {"slot_id": 1, "is_processing": False, "n_decoded": None},
]


async def _get_status(client, server_config=None, fossil=None, age_seconds=None,
                      stamp=None):
    """Poll ``/llama/local/status`` against a scripted router-mode server.

    ``age_seconds`` back-dates the seeded fossil cache's stamp so the served
    snapshot has a known, deterministic age: the handler clock is frozen at
    ``clock_test_utils.CLOCK_BASE_SECONDS`` for the request so the fabricated
    stamp stays positive regardless of host uptime (a negative stamp is the
    "never fetched" sentinel and would silently serve no snapshot).
    ``stamp`` seeds the stamp directly (a frozen backend served repeatedly).
    """
    from proxy.server import app

    from proxy import server

    config = {
        "server": {
            "llama_server_port": 8080,
            "llama_router_mode": True,
            **(server_config or {}),
        }
    }

    obs._last_slot_details_cache[:] = list(fossil or [])
    freeze_clock = age_seconds is not None and stamp is None
    if stamp is not None:
        obs._last_slot_details_at = stamp
    elif fossil and freeze_clock:
        obs._last_slot_details_at = backdated_stamp(float(age_seconds))
    elif fossil:
        obs._last_slot_details_at = time.monotonic()
    else:
        obs._last_slot_details_at = 0.0

    async def fake_query_llama_status():
        return {"llama_server_running": True}

    transport = httpx.ASGITransport(app=app)
    with (
        (
            patch("proxy.handlers.time", FrozenClock())
            if freeze_clock
            else contextlib.nullcontext()
        ),
        patch(
            "proxy.server.query_llama_status", side_effect=fake_query_llama_status
        ),
        patch.object(server, "current_model", "Qwen3"),
        patch.object(server, "model_switch_refcount", 0),
        patch.object(server, "model_switch_lock", _NoopLock()),
        patch.object(server, "background_loads", {}),
        patch.object(server, "local_dispatch_records", {}),
        patch.object(server, "local_dispatch_records_lock", _NoopLock()),
        patch.object(server, "config", config),
        patch.object(server, "_http_client", client),
        patch(
            "proxy.router_helpers._resolve_local_slots_target",
            lambda *a, **k: (None, 41395),
        ),
        patch.object(obs, "httpx", _HttpxShim(client)),
    ):
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as ac:
            resp = await ac.get("/llama/local/status")
    assert resp.status_code == 200
    return resp.json(), _last_status_request_record()


_STATUS_REQUEST_RECORDS: list = []


class _CaptureStatusRequest(logging.Handler):
    """Collect ``status_request`` records so their ``extra`` fields are visible.

    ``slots_snapshot_source`` / ``slots_snapshot_age_seconds`` are published on
    the ``status_request`` log line (LP-0MVVXGHT1001I5YX), not in the JSON body.
    """

    def emit(self, record):
        if record.getMessage() == "status_request":
            _STATUS_REQUEST_RECORDS.append(record)


def _last_status_request_record():
    return _STATUS_REQUEST_RECORDS[-1] if _STATUS_REQUEST_RECORDS else None


@pytest.fixture(autouse=True)
def _clean_caches():
    logger = logging.getLogger("llama-proxy")
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    handler = _CaptureStatusRequest()
    logger.addHandler(handler)
    _STATUS_REQUEST_RECORDS.clear()
    obs.reset_slots_poll_cache()
    obs.reset_slots_stale_reason()
    obs._last_slot_counts_cache = None
    obs._last_slot_details_cache[:] = []
    obs._last_slot_details_at = 0.0
    yield
    obs.reset_slots_poll_cache()
    obs.reset_slots_stale_reason()
    obs._last_slot_counts_cache = None
    obs._last_slot_details_cache[:] = []
    obs._last_slot_details_at = 0.0
    logger.removeHandler(handler)
    logger.setLevel(previous_level)


class TestClockAdvancePastCeiling:
    """The defect: an 8-hour freeze must be impossible."""

    @pytest.mark.asyncio
    async def test_payload_stops_claiming_availability_past_the_ceiling(self):
        """The incident's own numbers: a 29825 s-old two-slot fossil."""
        payload, record = await _get_status(
            _ScriptedClient(ok=False),
            server_config={"local_slots_max_snapshot_age_seconds": 300},
            fossil=FOSSIL,
            age_seconds=29_825.67,
        )

        # No availability is claimed from the fossil.
        assert payload["slots"] == []
        assert payload["available_slots"] == 0
        assert payload["total_slots"] == 0
        assert payload["capacity_hint"] != "idle"

        # ...and the cause is explicit and machine-readable.
        assert payload["slots_stale"] is True
        assert payload["slots_detail_stale"] is True
        assert payload["slots_stale_reason"] == "snapshot_too_old"

    @pytest.mark.asyncio
    async def test_age_is_still_published_truthfully(self):
        """The true age is reported even when the list is withheld."""
        payload, record = await _get_status(
            _ScriptedClient(ok=False),
            server_config={"local_slots_max_snapshot_age_seconds": 300},
            fossil=FOSSIL,
            age_seconds=1000,
        )
        assert record is not None, "no status_request line was logged"
        assert record.slots_snapshot_age_seconds >= 1000
        assert record.slots_snapshot_source == "snapshot"

    @pytest.mark.asyncio
    async def test_default_ceiling_bounds_the_incident_age(self):
        """With no knob configured, the derived default still rejects 8 h."""
        payload, record = await _get_status(
            _ScriptedClient(ok=False),
            fossil=FOSSIL,
            age_seconds=29_825.67,
        )
        assert payload["slots_stale_reason"] == "snapshot_too_old"
        assert payload["slots"] == []


class TestSnapshotAgeIsMonotonic:
    """AC3 (LP-0MVVXGM54009TOXD): the age comes from the fetch stamp.

    A frozen backend is polled repeatedly: every poll is served the same
    last-known snapshot, so the age must grow monotonically from that one
    stamp — never be reset to "fresh" by serving the cache again, and never
    go negative. Only the handler's clock is frozen; the cache TTL machinery
    keeps the real clock.
    """

    _now = 0.0

    class _Clock:
        """Proxy the real ``time`` module, freezing only ``monotonic``."""

        def __getattr__(self, name):
            return getattr(time, name)

        @staticmethod
        def monotonic():
            return TestSnapshotAgeIsMonotonic._now

    @pytest.mark.asyncio
    async def test_age_grows_from_the_fetch_stamp_across_cache_reads(self):
        base = 500_000.0
        client = _ScriptedClient(ok=False)  # frozen backend: every fetch fails
        config = {"local_slots_max_snapshot_age_seconds": 300}
        type(self)._now = base

        def poll():
            return _get_status(client, server_config=config, fossil=FOSSIL, stamp=base)

        with patch("proxy.handlers.time", self._Clock()):
            first, _ = await poll()
            type(self)._now = base + 10.0
            second, _ = await poll()
            type(self)._now = base + 301.0
            third, _ = await poll()

        assert first["slots_snapshot_age_seconds"] == pytest.approx(0.0, abs=0.01)
        assert second["slots_snapshot_age_seconds"] == pytest.approx(10.0, abs=0.01)
        assert third["slots_snapshot_age_seconds"] == pytest.approx(301.0, abs=0.01)
        # Growing past the ceiling flips the observable — the cache read itself
        # never made the snapshot look fresh again.
        assert first["slots_stale"] is False
        assert second["slots_stale"] is False
        assert third["slots_stale"] is True
        assert third["slots_stale_reason"] == "snapshot_too_old"


class TestBelowTheCeiling:
    """Existing graceful degradation is unchanged below the ceiling."""

    @pytest.mark.asyncio
    async def test_stale_snapshot_still_served_below_the_ceiling(self):
        payload, record = await _get_status(
            _ScriptedClient(ok=False),
            server_config={"local_slots_max_snapshot_age_seconds": 300},
            fossil=FOSSIL,
            age_seconds=10,
        )
        # Slot identity survives a transient failure, as before.
        assert [s["slot_id"] for s in payload["slots"]] == [0, 1]
        assert record is not None, "no status_request line was logged"
        assert record.slots_snapshot_source == "snapshot"
        assert payload["slots_detail_stale"] is True
        # Age-derived ``slots_stale`` (LP-0MVVXGM54009TOXD): the served
        # snapshot is inside the ceiling, so the surface is fresh and publishes
        # no reason — a just-failed fetch served from cache is not staleness.
        assert payload["slots_stale"] is False
        assert payload["slots_stale_reason"] is None
        assert payload["slots_snapshot_age_seconds"] <= payload[
            "slots_max_snapshot_age_seconds"
        ]

    @pytest.mark.asyncio
    async def test_ceiling_midpoint_is_inclusive(self):
        """An age just under the ceiling is still served."""
        payload, record = await _get_status(
            _ScriptedClient(ok=False),
            server_config={"local_slots_max_snapshot_age_seconds": 300},
            fossil=FOSSIL,
            age_seconds=295,
        )
        assert payload["slots"] != []
        assert payload["slots_stale_reason"] != "snapshot_too_old"


class TestAutomaticRecovery:
    """No restart is required: a successful poll clears the condition."""

    @pytest.mark.asyncio
    async def test_successful_poll_after_the_ceiling_recovers(self):
        client = _ScriptedClient(ok=False)
        stale, _ = await _get_status(
            client,
            server_config={"local_slots_max_snapshot_age_seconds": 300},
            fossil=FOSSIL,
            age_seconds=29_825.67,
        )
        assert stale["slots_stale_reason"] == "snapshot_too_old"

        # The very next successful /slots?model=... poll restores the surface.
        client.ok = True
        obs.reset_slots_poll_cache()
        fresh, _ = await _get_status(
            client, server_config={"local_slots_max_snapshot_age_seconds": 300}
        )

        assert fresh["slots_stale"] is False
        assert fresh["slots_stale_reason"] is None
        assert [s["slot_id"] for s in fresh["slots"]] == [0, 1]
        assert fresh["available_slots"] == 2


class TestEffectiveCeilingIsPublished:
    """The applied ceiling is published so a consumer can judge severity."""

    @pytest.mark.asyncio
    async def test_payload_carries_the_applied_ceiling(self):
        payload, record = await _get_status(
            _ScriptedClient(ok=True),
            server_config={"local_slots_max_snapshot_age_seconds": 123},
        )
        assert payload["slots_max_snapshot_age_seconds"] == 123.0

    @pytest.mark.asyncio
    async def test_payload_carries_the_default_when_unset(self):
        payload, record = await _get_status(_ScriptedClient(ok=True))
        assert payload["slots_max_snapshot_age_seconds"] == (
            obs.local_slots_max_snapshot_age_seconds(config={})
        )


class TestOverCeilingGuardUnchanged:
    """AC3 (LP-0MWSD6BS1007LA9L): the withhold path the fix must not change.

    The join-stamp fix (LP-0MWSD6CEE0068T19) must not make an over-ceiling
    snapshot look fresh: its true age stays published and above the ceiling,
    the slot list and availability stay withheld, the reason is
    ``snapshot_too_old``, and the next fresh poll recovers with no restart.
    """

    @pytest.mark.asyncio
    async def test_over_ceiling_withholds_then_recovers_without_restart(self):
        client = _ScriptedClient(ok=False)
        config = {"local_slots_max_snapshot_age_seconds": 300}
        stale, record = await _get_status(
            client,
            server_config=config,
            fossil=FOSSIL,
            age_seconds=29_825.67,
        )

        # The fossil's true age is still published — never re-stamped fresh.
        assert stale["slots_snapshot_age_seconds"] > stale[
            "slots_max_snapshot_age_seconds"
        ]
        assert record is not None, "no status_request line was logged"
        assert record.slots_snapshot_age_seconds > stale[
            "slots_max_snapshot_age_seconds"
        ]

        # Availability is withheld from the over-age snapshot
        # (LP-0MW1VVKPF001ZAV5).
        assert stale["slots"] == []
        assert stale["available_slots"] == 0
        assert stale["total_slots"] == 0
        assert stale["slots_stale"] is True
        assert stale["slots_stale_reason"] == "snapshot_too_old"

        # Recovery needs no restart: the next successful poll restores a fresh
        # surface.
        client.ok = True
        obs.reset_slots_poll_cache()
        fresh, _ = await _get_status(client, server_config=config)

        assert fresh["slots_stale"] is False
        assert fresh["slots_stale_reason"] is None
        assert [s["slot_id"] for s in fresh["slots"]] == [0, 1]
        assert fresh["available_slots"] == 2
