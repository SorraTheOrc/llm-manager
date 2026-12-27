"""Sustained ``/slots`` connection_error escalation (LP-0MXVV1OMS007LDKR).

The 2026-12-20 blackout was a sustained low-rate ``connection_error`` stream
(~0.3/s) against the discovered child port. The existing ``rate > 1`` alert
never fired, the stale child-port cache pinned the dead port, and the failure
was metrics-only. These tests pin the three behaviours that close that gap:

* after a windowed threshold of consecutive ``connection_error`` failures the
  child-port positive cache is invalidated (the LP-0MXVV1NUF008AZY3 hook) so
  discovery re-runs and the proxy recovers without a restart;
* escalation emits a throttled WARNING naming the sustained condition so
  ``proxy.log`` records it;
* a success (or a non-``connection_error`` failure) resets the streak, and the
  ``llama_slots_stale`` gauge exposes stale-past-ceiling for alerting.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from proxy import metrics
from proxy import observability as obs
from proxy import router_helpers as rh


def _gauge_value(gauge):
    """Read a gauge value from either prometheus_client implementation."""
    value = getattr(gauge, "_value", None)
    if value is not None and hasattr(value, "get"):
        return value.get()
    store = getattr(gauge, "_store", None)
    assert store is not None and () in store, "unreadable gauge implementation"
    return store[()]


class _RecordingLogger:
    def __init__(self):
        self.warnings: list[str] = []
        self.debugs: list[str] = []

    def warning(self, message, *args, **kwargs):
        self.warnings.append(message % args if args else message)

    def debug(self, message, *args, **kwargs):
        self.debugs.append(message % args if args else message)

    def info(self, message, *args, **kwargs):
        pass


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """Fresh tracker, fake logger and a recording invalidation hook."""
    logger = _RecordingLogger()
    srv = SimpleNamespace(logger=logger)
    monkeypatch.setattr(obs, "_srv", lambda: srv)
    invalidations: list[int | None] = []

    def _fake_invalidate(port=None, cache_key=None):
        invalidations.append(port)
        return 0

    monkeypatch.setattr(rh, "_invalidate_child_port", _fake_invalidate)
    obs.reset_sustained_connection_error_state()
    rh._child_port_cache.clear()
    rh._child_port_cache_at.clear()
    rh._child_port_miss_cache.clear()
    yield SimpleNamespace(
        logger=logger,
        invalidations=invalidations,
        srv=srv,
    )
    obs.reset_sustained_connection_error_state()
    rh._child_port_cache.clear()
    rh._child_port_cache_at.clear()
    rh._child_port_miss_cache.clear()


def _set_clock(monkeypatch, value: float = 1000.0):
    clock = [value]
    monkeypatch.setattr(obs.time, "monotonic", lambda: clock[0])
    return clock


class TestSustainedConnectionErrorEscalation:
    def test_below_threshold_does_not_warn(self, monkeypatch, _isolate):
        _set_clock(monkeypatch)
        monkeypatch.setenv("SLOTS_CONNECTION_ERROR_SUSTAINED_THRESHOLD", "3")

        obs._record_slots_query_failure("connection_error", port=41395)
        obs._record_slots_query_failure("connection_error", port=41395)

        assert _isolate.logger.warnings == []
        # One invalidation per failure is the LP-0MXVV1NUF008AZY3 hook; no
        # escalation invalidation yet.
        assert len(_isolate.invalidations) == 2

    def test_threshold_emits_throttled_warning_and_forces_rediscovery(
        self, monkeypatch, _isolate
    ):
        _set_clock(monkeypatch)
        monkeypatch.setenv("SLOTS_CONNECTION_ERROR_SUSTAINED_THRESHOLD", "3")

        for _ in range(3):
            obs._record_slots_query_failure("connection_error", port=41395)

        assert len(_isolate.logger.warnings) == 1
        warning = _isolate.logger.warnings[0]
        assert "slots_connection_error_sustained" in warning
        assert "connection_error" in warning
        assert "41395" in warning
        # 3 per-failure invalidations + 1 escalation invalidation.
        assert len(_isolate.invalidations) == 4
        assert _isolate.invalidations[-1] == 41395

    def test_warning_is_throttled_within_the_interval(self, monkeypatch, _isolate):
        clock = _set_clock(monkeypatch)
        monkeypatch.setenv("SLOTS_CONNECTION_ERROR_SUSTAINED_THRESHOLD", "2")
        monkeypatch.setenv("SLOTS_CONNECTION_ERROR_WARN_INTERVAL_SECONDS", "300")

        for _ in range(2):
            obs._record_slots_query_failure("connection_error", port=41395)
        assert len(_isolate.logger.warnings) == 1

        clock[0] += 5.0
        for _ in range(5):
            obs._record_slots_query_failure("connection_error", port=41395)
        assert len(_isolate.logger.warnings) == 1, "repeated failures must not spam"

        clock[0] += 300.0
        for _ in range(2):
            obs._record_slots_query_failure("connection_error", port=41395)
        assert len(_isolate.logger.warnings) == 2

    def test_non_connection_failure_resets_the_streak(self, monkeypatch, _isolate):
        _set_clock(monkeypatch)
        monkeypatch.setenv("SLOTS_CONNECTION_ERROR_SUSTAINED_THRESHOLD", "3")

        obs._record_slots_query_failure("connection_error", port=41395)
        obs._record_slots_query_failure("connection_error", port=41395)
        obs._record_slots_query_failure("timeout", port=41395)
        obs._record_slots_query_failure("connection_error", port=41395)
        obs._record_slots_query_failure("connection_error", port=41395)

        assert _isolate.logger.warnings == []

    def test_success_resets_the_streak(self, monkeypatch, _isolate):
        _set_clock(monkeypatch)
        monkeypatch.setenv("SLOTS_CONNECTION_ERROR_SUSTAINED_THRESHOLD", "3")

        obs._record_slots_query_failure("connection_error", port=41395)
        obs._record_slots_query_failure("connection_error", port=41395)
        obs._record_slots_query_success()
        obs._record_slots_query_failure("connection_error", port=41395)
        obs._record_slots_query_failure("connection_error", port=41395)

        assert _isolate.logger.warnings == []

    def test_escalation_invalidates_real_positive_cache_for_rediscovery(
        self, tmp_path, monkeypatch, _isolate
    ):
        """The sustained escalation removes the cached port and discovery re-runs."""
        clock = _set_clock(monkeypatch)
        # Use the real router_helpers invalidation (the LP-0MXVV1NUF008AZY3 hook).
        monkeypatch.setattr(rh, "_invalidate_child_port", _REAL_INVALIDATE)
        # Isolate the escalation from the per-failure invalidation path.
        monkeypatch.setattr(
            obs, "_invalidate_child_port_on_connection_error", lambda *a, **k: None
        )
        monkeypatch.setenv("SLOTS_CONNECTION_ERROR_SUSTAINED_THRESHOLD", "3")
        monkeypatch.setattr(rh, "_validate_child_port", lambda *a, **k: True)

        log = tmp_path / "llama-server.log"
        log.write_text(
            "srv  proxy_reques: proxying request to model Qwen on port 41395\n",
            encoding="utf-8",
        )
        srv = SimpleNamespace(
            log_dir=tmp_path,
            llama_process=SimpleNamespace(pid=41395),
            current_model="Qwen",
            config={"server": {"llama_server_port": 8080, "llama_router_mode": True}},
            logger=_isolate.logger,
        )
        rh._child_port_cache.clear()
        rh._child_port_cache_at.clear()
        rh._child_port_miss_cache.clear()
        assert rh._discover_local_child_port(srv) == 41395
        assert 41395 in set(rh._child_port_cache.values())

        # The child moved while the positive cache entry was still valid.
        log.write_text(
            "srv  proxy_reques: proxying request to model Qwen on port 46085\n",
            encoding="utf-8",
        )
        # Cache still pins the dead port before escalation.
        assert rh._discover_local_child_port(srv) == 41395

        for _ in range(3):
            obs._record_slots_query_failure("connection_error", port=41395)

        assert 41395 not in set(rh._child_port_cache.values())
        assert rh._discover_local_child_port(srv) == 46085


_REAL_INVALIDATE = rh._invalidate_child_port


class TestSlotsStaleGauge:
    def test_gauge_published_for_stale_and_recovered(self):
        assert metrics.llama_slots_stale is not None
        try:
            metrics.record_slots_stale(True)
            assert _gauge_value(metrics.llama_slots_stale) == 1.0
            metrics.record_slots_stale(False)
            assert _gauge_value(metrics.llama_slots_stale) == 0.0
        finally:
            metrics.record_slots_stale(False)
