"""
Save/restore failure-path test harness (LP-0MSI1RWLM007N367 F2).

Deterministic coverage of the slot persistence guards exercised by F3's
load-aware save gating + timeout rebalance, using a mocked llama-server
(httpx MockTransport) so no real processes or GPU are needed:

- timeout scaling: base + per-token coefficient, capped at max timeout
- circuit breaker under concurrency: 3 consecutive failures -> cooldown
  (no save/restore issued) -> retry after expiry; state resets on restart
- load gate: busy slot -> save/restore skipped, no HTTP request issued
- stalled-save no-wedge: a never-responding transport proves the breaker
  trips and the slot lock releases within a bounded window
- context gating: oversized context -> persistence skipped

Extended by LP-0MW3GKYUG007VIT5 (AC5 test-first slice): the per-slot circuit
breaker's contract is pinned directly against ``_slot_in_failure_cooldown``
(threshold from ``session_slot_max_consecutive_failures``, cooldown window,
expiry-driven retry restore, success-driven reset) and the cooldown *skip* is
proved observable — the existing ``slot persistence disabled`` warning plus a
counted ``llama_slot_persistence_cooldown_skips_total{slot}`` increment — so a
degradation to full cold re-prefill can never be silent or mistaken for a
successful save. The counter assertions are ``xfail(strict=True)`` red tests
until the implementation slice (LP-0MW3GKZDW000WSKV) lands.
"""

import asyncio
import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import proxy.metrics as metrics
import pytest
from proxy.session import (
    _build_slot_context,
    _call_slot_endpoint,
    _record_slot_failure,
    _record_slot_success,
    _slot_failure_state,
    _slot_in_failure_cooldown,
    _slot_persistence_skip_when_busy,
    slot_lock_coordinator,
)

pytestmark = pytest.mark.refactor_parity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(**overrides):
    """Base slot-persistence config for non-gate tests (gate disabled by
    default so tests don't depend on ambient global proxy state)."""
    config = {
        "session_slot_save_path": "/tmp/slot-cache",
        "session_slot_pool_size": 3,
        "session_slot_timeout_seconds": 3.0,
        "session_slot_timeout_per_token_seconds": 0.0015,
        "session_slot_max_timeout_seconds": 60.0,
        "session_slot_max_prompt_tokens": 0,
        "session_slot_max_consecutive_failures": 3,
        "session_slot_failure_cooldown_seconds": 300,
        "session_slot_skip_when_busy": False,
    }
    config.update(overrides)
    return config


def _make_gate_config(**overrides):
    """Config with the load-aware gate explicitly enabled (F3 behavior)."""
    config = _make_config(session_slot_skip_when_busy=True)
    config.update(overrides)
    return config


def _body_for_tokens(n_tokens: int) -> dict:
    """A request body whose tiktoken estimate is ≈ *n_tokens*."""
    return {"messages": [{"role": "user", "content": "x" * (n_tokens * 8)}]}


def _make_mock_srv(logger=None, **attrs):
    """Minimal server object; load state attributes are explicit ints so
    MagicMock's __int__ (which returns 1) can't leak into counters."""
    srv = MagicMock()
    srv.logger = logger or logging.getLogger("test_logger")
    srv._http_client = None
    srv.active_queries = 0
    srv.local_active_queries = 0
    srv.local_dispatch_records = {}
    for key, value in attrs.items():
        setattr(srv, key, value)
    return srv


@pytest.fixture(autouse=True)
def _clear_slot_state():
    from proxy.session import _slot_owners
    _slot_owners.clear()
    _slot_failure_state.clear()
    yield
    _slot_owners.clear()
    _slot_failure_state.clear()


# ---------------------------------------------------------------------------
# AC1: Timeout scaling (base + per-token coefficient, capped at max)
# ---------------------------------------------------------------------------

class TestTimeoutScaling:
    def test_timeout_scales_with_context(self):
        """~20K tokens at 0.0015 s/token -> 3.0 + 0.0015*20000 = 33s."""
        config = _make_config()
        _, _, timeout = _build_slot_context(config, "scale-session", _body_for_tokens(20000))
        assert timeout == pytest.approx(3.0 + 0.0015 * 20000, abs=1.0)

    def test_timeout_capped_at_max(self):
        """A huge context is capped at session_slot_max_timeout_seconds (60)."""
        config = _make_config()
        _, _, timeout = _build_slot_context(config, "cap-session", _body_for_tokens(200000))
        assert timeout == 60.0

    def test_timeout_uses_configured_coefficient(self):
        """A larger per-token coefficient yields a longer window for the
        same context (F3 rebalance 0.001 -> 0.0015)."""
        config = _make_config(session_slot_timeout_per_token_seconds=0.0015)
        _, _, t1 = _build_slot_context(config, "coef-a", _body_for_tokens(20000))
        config2 = _make_config(session_slot_timeout_per_token_seconds=0.001)
        _, _, t2 = _build_slot_context(config2, "coef-b", _body_for_tokens(20000))
        assert t1 > t2

    def test_fixed_timeout_when_per_token_disabled(self):
        """per_token=0 disables the add-on (fixed base timeout only)."""
        config = _make_config(session_slot_timeout_per_token_seconds=0.0)
        _, _, timeout = _build_slot_context(config, "fixed-session", _body_for_tokens(20000))
        assert timeout == 3.0


# ---------------------------------------------------------------------------
# AC2: Circuit breaker under concurrency
# ---------------------------------------------------------------------------

class TestCircuitBreakerConcurrency:
    def test_three_failures_trip_breaker_no_request_issued(self):
        """After 3 consecutive failures the gate returns None, so the router
        issues no save/restore HTTP request for that slot."""
        config = _make_config()
        slot_id, _, _ = _build_slot_context(config, "breaker-concurrent")
        assert slot_id is not None
        for _ in range(3):
            _record_slot_failure(slot_id)
        slot_id2, filename2, _ = _build_slot_context(config, "breaker-concurrent")
        assert slot_id2 is None
        assert filename2 is None

    def test_cooldown_expiry_allows_retry(self):
        """After the cooldown window expires, persistence is allowed again."""
        config = _make_config()
        slot_id, _, _ = _build_slot_context(config, "breaker-cooldown")
        assert slot_id is not None
        _slot_failure_state[slot_id] = (3, time.time() - 400)  # expired
        slot_id2, filename2, _ = _build_slot_context(config, "breaker-cooldown")
        assert slot_id2 is not None
        assert filename2 is not None

    def test_breaker_state_resets_on_restart(self):
        """The in-memory breaker state is cleared by a restart (module state
        wipe), so persistence resumes immediately after restart."""
        config = _make_config()
        slot_id, _, _ = _build_slot_context(config, "breaker-restart")
        assert slot_id is not None
        for _ in range(3):
            _record_slot_failure(slot_id)
        # Simulate restart: module-level state is reinitialized.
        _slot_failure_state.clear()
        slot_id2, filename2, _ = _build_slot_context(config, "breaker-restart")
        assert slot_id2 is not None
        assert filename2 is not None

    @pytest.mark.asyncio
    async def test_concurrent_failures_trip_breaker(self):
        """3 concurrent failing saves trip the breaker; the gate then
        disables persistence (no further requests issued)."""
        from proxy.session import _slot_owners
        # Force the session onto slot 2 (pool 0-2) by occupying slots 0,1.
        _slot_owners[0] = "filler-0"
        _slot_owners[1] = "filler-1"
        config = _make_config()
        slot_id, _, _ = _build_slot_context(config, "breaker-concurrent-2")
        assert slot_id == 2

        mock_srv = _make_mock_srv()
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.ReadTimeout("stalled"))
        mock_srv._http_client = mock_client

        with patch("proxy.session._srv", return_value=mock_srv):
            results = await asyncio.gather(*[
                _call_slot_endpoint(8080, 2, "save", "/tmp/s.bin", timeout=0.5)
                for _ in range(3)
            ])
        assert results == [False, False, False]
        count, _ = _slot_failure_state.get(2, (0, 0.0))
        assert count == 3
        # The slot is in cooldown -> persistence disabled.
        slot_id2, filename2, _ = _build_slot_context(config, "breaker-concurrent-2")
        assert slot_id2 is None
        assert filename2 is None


# ---------------------------------------------------------------------------
# AC3: Load gate (busy slot -> save/restore skipped, no HTTP request)
# ---------------------------------------------------------------------------

class TestLoadGate:
    def test_busy_other_session_skips_persistence(self):
        """When another local session is actively streaming, persistence is
        skipped (gate returns None -> no save/restore HTTP request)."""
        config = _make_gate_config()
        mock_srv = _make_mock_srv(
            local_dispatch_records={"other-session": {"active": True}},
        )
        with patch("proxy.session._srv", return_value=mock_srv):
            slot_id, filename, _ = _build_slot_context(
                config, "busy-session", _body_for_tokens(5000)
            )
        assert slot_id is None
        assert filename is None

    def test_idle_persistence_allowed(self):
        """No active local sessions -> persistence proceeds."""
        config = _make_gate_config()
        mock_srv = _make_mock_srv(local_dispatch_records={})
        with patch("proxy.session._srv", return_value=mock_srv):
            slot_id, filename, _ = _build_slot_context(
                config, "idle-session", _body_for_tokens(5000)
            )
        assert slot_id is not None
        assert filename is not None

    def test_gate_disabled_when_config_false(self):
        """session_slot_skip_when_busy=false disables the gate even under load."""
        config = _make_config(session_slot_skip_when_busy=False)
        mock_srv = _make_mock_srv(
            local_dispatch_records={"other-session": {"active": True}},
        )
        with patch("proxy.session._srv", return_value=mock_srv):
            slot_id, filename, _ = _build_slot_context(
                config, "gate-off-session", _body_for_tokens(5000)
            )
        assert slot_id is not None
        assert filename is not None

    def test_own_session_not_counted_as_busy(self):
        """The requesting session's own active record does not make the slot
        busy (the gate excludes the current session)."""
        config = _make_gate_config()
        mock_srv = _make_mock_srv(
            local_dispatch_records={"self-session": {"active": True}},
        )
        with patch("proxy.session._srv", return_value=mock_srv):
            slot_id, filename, _ = _build_slot_context(
                config, "self-session", _body_for_tokens(5000)
            )
        assert slot_id is not None
        assert filename is not None

    def test_skip_when_busy_helper_true_with_other_session(self):
        """_slot_persistence_skip_when_busy is True when another session is
        active and False when only the current session is active."""
        mock_srv = _make_mock_srv(
            local_dispatch_records={"other": {"active": True}},
        )
        with patch("proxy.session._srv", return_value=mock_srv):
            assert _slot_persistence_skip_when_busy(
                _make_gate_config(), slot_id=0, session_id="self"
            ) is True
            # Only the current session active -> not busy.
            mock_srv.local_dispatch_records = {"self": {"active": True}}
            assert _slot_persistence_skip_when_busy(
                _make_gate_config(), slot_id=0, session_id="self"
            ) is False

    def test_skip_when_busy_helper_respects_config_off(self):
        """The helper returns False when the gate is configured off."""
        mock_srv = _make_mock_srv(
            local_dispatch_records={"other": {"active": True}},
        )
        with patch("proxy.session._srv", return_value=mock_srv):
            assert _slot_persistence_skip_when_busy(
                _make_config(),
                slot_id=0,
                session_id="self",
            ) is False


# ---------------------------------------------------------------------------
# AC4: Stalled-save no-wedge invariant
# ---------------------------------------------------------------------------

class _HungLlamaServer:
    """A TCP server that accepts connections but never responds — simulates a
    wedged llama-server so httpx's genuine read timeout fires (MockTransport
    does NOT enforce client timeouts, so a real socket is required)."""

    def __init__(self):
        self._server = None
        self._writers: list = []
        self.port = 0

    async def __aenter__(self):
        self._server = await asyncio.start_server(
            self._handle, "localhost", 0
        )
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def _handle(self, reader, writer):
        self._writers.append(writer)
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            pass

    async def __aexit__(self, *exc):
        for writer in self._writers:
            writer.close()
        self._server.close()
        await self._server.wait_closed()


class TestStalledSaveNoWedge:
    @pytest.mark.asyncio
    async def test_stalled_save_returns_within_bounded_window(self):
        """A save to a never-responding backend returns False (not hangs)
        within a bounded window, and feeds the circuit breaker."""
        async with _HungLlamaServer() as hung:
            mock_srv = _make_mock_srv()
            with patch("proxy.session._srv", return_value=mock_srv):
                result = await asyncio.wait_for(
                    _call_slot_endpoint(hung.port, 4, "save", "/tmp/s.bin", timeout=0.3),
                    timeout=5.0,
                )
        assert result is False
        count, _ = _slot_failure_state.get(4, (0, 0.0))
        assert count == 1

    @pytest.mark.asyncio
    async def test_repeated_stalls_trip_breaker(self):
        """3 stalled saves trip the breaker: the gate then returns None so no
        further save/restore request is issued (no pile-up on the GPU)."""
        from proxy.session import _slot_owners
        _slot_owners[0] = "filler-0"
        _slot_owners[1] = "filler-1"
        config = _make_config()
        slot_id, _, _ = _build_slot_context(config, "stall-trip-session")
        assert slot_id == 2

        async with _HungLlamaServer() as hung:
            mock_srv = _make_mock_srv()
            with patch("proxy.session._srv", return_value=mock_srv):
                for _ in range(3):
                    result = await asyncio.wait_for(
                        _call_slot_endpoint(hung.port, 2, "save", "/tmp/s.bin", timeout=0.3),
                        timeout=5.0,
                    )
                    assert result is False
        slot_id2, filename2, _ = _build_slot_context(config, "stall-trip-session")
        # The stalled slot is now in cooldown -> persistence disabled.
        assert slot_id2 is None
        assert filename2 is None

    @pytest.mark.asyncio
    async def test_slot_lock_releases_after_stalled_save(self):
        """The per-slot lock held around a stalled save is released promptly,
        so the router can proceed (no GPU wedge / deadlock)."""
        async with _HungLlamaServer() as hung:
            mock_srv = _make_mock_srv()
            with patch("proxy.session._srv", return_value=mock_srv):
                guard = slot_lock_coordinator.acquire(2)
                async with guard:
                    result = await asyncio.wait_for(
                        _call_slot_endpoint(hung.port, 2, "save", "/tmp/s.bin", timeout=0.3),
                        timeout=5.0,
                    )
                    assert result is False
                # After the guarded block exits, the lock is free: re-acquiring
                # with a bound proves it released (a wedge would time out).
                guard2 = slot_lock_coordinator.acquire(2)
                async with asyncio.timeout(2.0):
                    async with guard2:
                        pass


# ---------------------------------------------------------------------------
# AC5: Context gating still applies (oversized -> skipped)
# ---------------------------------------------------------------------------

class TestContextGating:
    def test_oversized_context_skips_persistence(self):
        """A context above the derived cap disables persistence regardless of
        load state (existing clamp-derived gate preserved)."""
        config = _make_config(
            session_slot_max_prompt_tokens=0,  # dynamic derivation
            local_model_ctx_size=131072,
        )
        # ~50K tokens > derived cap (39594 for 3-slot) -> skipped.
        with patch("proxy.session._srv", return_value=_make_mock_srv()):
            slot_id, filename, _ = _build_slot_context(
                config, "oversize-session", _body_for_tokens(50000)
            )
        assert slot_id is None
        assert filename is None

    def test_undersized_context_persists(self):
        """A context within the cap persists under idle load."""
        config = _make_config(
            session_slot_max_prompt_tokens=0,
            local_model_ctx_size=131072,
        )
        with patch("proxy.session._srv", return_value=_make_mock_srv()):
            slot_id, filename, _ = _build_slot_context(
                config, "normal-session", _body_for_tokens(5000)
            )
        assert slot_id is not None
        assert filename is not None


# ---------------------------------------------------------------------------
# AC2 — the per-slot circuit breaker's stated contract (LP-0MW3GKYUG007VIT5)
# ---------------------------------------------------------------------------
#
# The breaker is the *bound* half of parent AC5: a slot whose saves keep
# failing must stop being tried, and it must start being tried again once the
# cooldown lapses. ``_slot_in_failure_cooldown`` is the single gate that
# decides this, so its contract is pinned directly rather than only through
# ``_build_slot_context``.

class TestCircuitBreakerCooldownContract:
    @pytest.mark.parametrize("max_consecutive_failures", [1, 3, 5])
    def test_threshold_comes_from_config(self, max_consecutive_failures):
        """The breaker trips on the ``max``-th consecutive failure, not before.

        The threshold is read from
        ``session_slot_max_consecutive_failures`` — never hard-coded — so the
        shipped setting is the one that governs the slot.
        """
        config = _make_config(
            session_slot_max_consecutive_failures=max_consecutive_failures
        )
        slot_id = 7
        for _ in range(max_consecutive_failures - 1):
            _record_slot_failure(slot_id)
        assert _slot_in_failure_cooldown(slot_id, config) is False

        _record_slot_failure(slot_id)
        assert _slot_in_failure_cooldown(slot_id, config) is True

    def test_expiry_restores_retries_and_drops_the_state(self):
        """Once the cooldown window lapses the slot is retried and the
        breaker state is discarded (a fresh failure count starts)."""
        config = _make_config(session_slot_failure_cooldown_seconds=60)
        slot_id = 5
        _slot_failure_state[slot_id] = (3, time.time() - 61)

        assert _slot_in_failure_cooldown(slot_id, config) is False
        assert slot_id not in _slot_failure_state

        # A fresh save decision therefore proceeds (not gated by the breaker).
        slot, filename, _ = _build_slot_context(config, "cooldown-expiry-session")
        assert slot is not None
        assert filename is not None

    def test_success_resets_the_consecutive_failure_counter(self):
        """One success clears the slot's failure count, so a later run of
        failures must build up from zero again before tripping."""
        config = _make_config()
        slot_id = 4
        _record_slot_failure(slot_id)
        _record_slot_failure(slot_id)
        assert _slot_failure_state[slot_id][0] == 2

        _record_slot_success(slot_id)
        assert slot_id not in _slot_failure_state

        # Two more failures after the reset are still below the 3-failure
        # threshold — the pre-reset pair must not count.
        _record_slot_failure(slot_id)
        _record_slot_failure(slot_id)
        assert _slot_in_failure_cooldown(slot_id, config) is False

    def test_cooldown_blocks_persistence_and_warns_once(self, caplog):
        """In cooldown no slot/file is returned and the skip is logged.

        ``slot persistence disabled`` is the existing operator-visible warning
        (``scripts/slot_persistence_harness.py`` already parses it as a
        ``persistence_cooldown`` event), so a stuck slot is visible in the log
        without raising the log level.
        """
        caplog.set_level(logging.WARNING)
        config = _make_config()

        slot_id, _, _ = _build_slot_context(config, "cooldown-warning-session")
        assert slot_id is not None
        for _ in range(3):
            _record_slot_failure(slot_id)

        with patch("proxy.session._srv", return_value=_make_mock_srv()):
            gated_slot, gated_filename, _timeout = _build_slot_context(
                config, "cooldown-warning-session"
            )

        assert gated_slot is None
        assert gated_filename is None

        disabled = [
            r for r in caplog.records
            if "slot persistence disabled" in r.getMessage()
        ]
        assert len(disabled) == 1
        message = disabled[0].getMessage()
        assert f"slot={slot_id}" in message
        assert "consecutive_failures=3" in message
        assert "cooldown_remaining=" in message
        assert disabled[0].levelname == "WARNING"


# ---------------------------------------------------------------------------
# AC3 — a cooldown skip is counted, never silently swallowed
# ---------------------------------------------------------------------------
#
# A gated save/restore leaves no ``slot_save ok``/``slot_save success`` trace,
# so without a counter the only evidence of the degradation is a warning line.
# These tests pin the counter half of the contract; the warning half is pinned
# by ``TestCircuitBreakerCooldownContract.test_cooldown_blocks_persistence_and_warns_once``.

COOLDOWN_SKIPS_TOTAL = "llama_slot_persistence_cooldown_skips_total"
ATTEMPTS_TOTAL = "llama_slot_persistence_attempts_total"


def _counter_value(name: str, **labels) -> float:
    """Read one labelled sample from :mod:`proxy.metrics`."""
    counter = getattr(metrics, name, None)
    assert counter is not None, (
        f"{name} is not registered on proxy.metrics — the implementation slice "
        "LP-0MW3GKZDW000WSKV adds it (red assertion of LP-0MW3GKYUG007VIT5)"
    )
    return float(counter.labels(**labels)._value.get())


class TestCooldownSkipObservability:
    @pytest.mark.xfail(
        strict=True,
        reason=(
            "red until LP-0MW3GKZDW000WSKV records "
            "llama_slot_persistence_cooldown_skips_total"
        ),
    )
    def test_cooldown_skip_increments_its_counter(self):
        """Each gated save/restore decision in cooldown counts one skip."""
        config = _make_config()
        slot_id, _, _ = _build_slot_context(config, "cooldown-counter-session")
        assert slot_id is not None
        for _ in range(3):
            _record_slot_failure(slot_id)

        before = _counter_value(COOLDOWN_SKIPS_TOTAL, slot=str(slot_id))
        with patch("proxy.session._srv", return_value=_make_mock_srv()):
            gated_slot, _, _ = _build_slot_context(
                config, "cooldown-counter-session"
            )
        assert gated_slot is None
        assert _counter_value(COOLDOWN_SKIPS_TOTAL, slot=str(slot_id)) == before + 1

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "red until LP-0MW3GKZDW000WSKV records attempt outcomes so a "
            "cooldown skip is distinguishable from a successful save"
        ),
    )
    def test_cooldown_skip_is_distinguishable_from_a_successful_save(self, caplog):
        """A skip produces no success attempt and no success debug line."""
        caplog.set_level(logging.DEBUG)
        config = _make_config()
        slot_id, _, _ = _build_slot_context(config, "cooldown-distinct-session")
        assert slot_id is not None
        for _ in range(3):
            _record_slot_failure(slot_id)

        successes_before = _counter_value(
            ATTEMPTS_TOTAL, action="save", outcome="success"
        )
        with patch("proxy.session._srv", return_value=_make_mock_srv()):
            gated_slot, _, _ = _build_slot_context(
                config, "cooldown-distinct-session"
            )
        assert gated_slot is None
        assert (
            _counter_value(ATTEMPTS_TOTAL, action="save", outcome="success")
            == successes_before
        )
        assert not [
            r for r in caplog.records if "slot_save ok" in r.getMessage()
        ]
