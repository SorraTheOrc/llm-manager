"""Rotation-proof local child-port discovery (LP-0MVP7525P008RXMF AC1/AC5).

Context (F3 triage LP-0MTIHZ8M5005ZAU8, LP-0MTCMEV1G0022A35): the router
llama-server answers ``GET /slots`` with HTTP 500 whenever the poll lands while
the Qwen3 child is mid-giant-prefill, so every proxy-initiated ``/slots`` query
must target the child port directly.

The rank-1 fix added ``_discover_local_child_port()`` but it only understood the
startup spawn line (``spawning server instance with name=Qwen3 on port 58113``).
On 2026-10-26 the live ``llama-server.log`` was 9.6 MB with **zero** spawn lines
(they had been rotated away) and 38,761 live ``proxying request to model Qwen3 on
port 41395`` lines, so ``_is_sparse_log()`` said "real content", discovery
returned ``None``, and every caller silently fell back to the router — 1,754
router 500s in that window.

These tests pin the rotation-proof behaviour:

* the live ``proxying request ... on port`` signal is a discovery source;
* a miss is never pinned to ``None`` for the life of the pid (TTL-bounded);
* a positive result survives a later log mutation but is re-verified after its
  TTL so a child restart with the same parent pid cannot pin a stale port;
* model filtering (embed vs Qwen3) still applies to both sources.
"""

import gzip
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from proxy import router_helpers as rh

# Captured before the autouse fixture stubs the probe accepting for synthetic
# ports; the real-probe tests below call this directly.
_REAL_VALIDATE_CHILD_PORT = rh._validate_child_port

PRODUCTION_SHAPE = (
    # No spawn line anywhere in this file (rotated away) — exactly the shape
    # observed in /var/log/llama-proxy/llama-server.log on 2026-10-26.
    "[59947] main: model loaded\n"
    "srv  proxy_reques: proxying request to model mxbai-embed on port 59947\n"
    "srv          load: prompt processing progress, n_tokens = 49152, progress = 0.406\n"
    "srv  proxy_reques: proxying request to model Qwen3 on port 41395\n"
    "srv  proxy_reques: proxying request to model Qwen3 on port 41395\n"
    "[41395] slot update_slots: id 0 | task 4 | n_past = 49152\n"
)


@pytest.fixture(autouse=True)
def _clear_child_port_caches(monkeypatch):
    """Reset the module-level discovery caches between tests.

    Once the bounded child-port validation helper exists
    (LP-0MXVV1NUF008AZY3), default it to accepting so no test in this module
    opens a real socket for a synthetic rotated-log port. Tests that exercise
    validation override this with their own recording/rejecting probe.
    """
    # Only stub when the helper exists, so red-first tests fail on their own
    # assertions rather than at fixture setup before the helper lands.
    if hasattr(rh, "_validate_child_port"):
        monkeypatch.setattr(rh, "_validate_child_port", lambda *a, **k: True)
    rh._child_port_cache.clear()
    rh._child_port_cache_at.clear()
    rh._child_port_miss_cache.clear()
    rh._last_child_port_fallback_warn_ts = 0.0
    yield
    rh._child_port_cache.clear()
    rh._child_port_cache_at.clear()
    rh._child_port_miss_cache.clear()
    rh._last_child_port_fallback_warn_ts = 0.0


def _srv(log_dir, pid=41395, model="Qwen3"):
    return SimpleNamespace(
        log_dir=Path(log_dir),
        llama_process=SimpleNamespace(pid=pid),
        current_model=model,
        config={"server": {"llama_server_port": 8080, "llama_router_mode": True}},
        logger=SimpleNamespace(warning=lambda *a, **k: None, debug=lambda *a, **k: None),
    )


def _write_gz(path: Path, text: str) -> Path:
    """Write a gzipped rotated llama-server log and return its path."""
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(text)
    return path


def _future_mtime(path: Path, offset: int = 0) -> None:
    """Make a tmp rotated log newer than any live host log (mtime ordering)."""
    stamp = 2_000_000_000 + offset
    os.utime(path, (stamp, stamp))


class TestRotationProofDiscovery:
    """AC1/AC5 — the live ``proxying request`` line is a discovery source."""

    def test_production_shape_rotated_log_yields_child_port(self, tmp_path):
        """Regression (AC5): rotated log, no spawn line, live proxy line.

        Fails against the pre-fix helper, which only scanned the spawn line and
        therefore returned None here (falling back to the router port 8080).
        """
        (tmp_path / "llama-server.log").write_text(PRODUCTION_SHAPE)
        srv = _srv(tmp_path)

        # The old (spawn-only) source genuinely has nothing to find here —
        # this is the exact reason discovery was inert in production.
        assert rh._scan_spawn_ports(tmp_path / "llama-server.log", "Qwen3") is None
        # ... and the fixed helper still resolves the live child port.
        assert rh._discover_local_child_port(srv) == 41395

    def test_live_source_filters_by_target_model(self, tmp_path):
        """The embed child's proxy line never wins for a Qwen3 target."""
        (tmp_path / "llama-server.log").write_text(PRODUCTION_SHAPE)
        srv = _srv(tmp_path)

        assert rh._discover_local_child_port(srv, model="Qwen3") == 41395
        rh._child_port_cache.clear()
        rh._child_port_cache_at.clear()
        assert rh._discover_local_child_port(srv, model="mxbai-embed") == 59947

    def test_newest_proxy_line_wins(self, tmp_path):
        """A model reload that moves the child port is picked up (last line)."""
        (tmp_path / "llama-server.log").write_text(
            "srv  proxy_reques: proxying request to model Qwen3 on port 41395\n"
            "srv  proxy_reques: proxying request to model Qwen3 on port 46085\n"
        )
        assert rh._discover_local_child_port(_srv(tmp_path)) == 46085

    def test_fresh_spawn_line_still_works(self, tmp_path):
        """A fresh log with the startup spawn line (first poll after restart)."""
        (tmp_path / "llama-server.log").write_text(
            "srv          load: spawning server instance with name=Qwen3 on port 58113\n"
        )
        assert rh._discover_local_child_port(_srv(tmp_path)) == 58113

    def test_sparse_primary_falls_back_to_rotated_spawn_line(self, tmp_path):
        """NUL-padded current log + rotated log holding the spawn line."""
        (tmp_path / "llama-server.log").write_bytes(b"\x00" * 4096)
        (tmp_path / "llama-server.1.log").write_text(
            "srv          load: spawning server instance with name=Qwen3 on port 47779\n"
        )
        assert rh._discover_local_child_port(_srv(tmp_path)) == 47779

    def test_sparse_primary_falls_back_to_rotated_proxy_line(self, tmp_path):
        """Rotated log holding only proxy lines is still a usable source."""
        (tmp_path / "llama-server.log").write_bytes(b"\x00" * 4096)
        (tmp_path / "llama-server.1.log").write_text(
            "srv  proxy_reques: proxying request to model Qwen3 on port 52222\n"
        )
        assert rh._discover_local_child_port(_srv(tmp_path)) == 52222

    def test_missing_log_returns_none(self, tmp_path):
        """No log at all -> None (caller falls back to the router)."""
        assert rh._discover_local_child_port(_srv(tmp_path)) is None

    def test_unrelated_content_returns_none(self, tmp_path):
        """Real content without a child-port signal -> None, no global fallback."""
        (tmp_path / "llama-server.log").write_text("[58113] main: model loaded\n")
        srv = _srv(tmp_path, pid=9023)
        assert rh._discover_local_child_port(srv) is None


class TestMissIsNotPinnedForThePidLifetime:
    """The 2026-10-26 regression: a ``None`` cached for the whole pid life."""

    def test_signal_appearing_after_a_miss_is_picked_up(self, tmp_path, monkeypatch):
        """A miss is TTL-bounded, not permanent — a later signal resolves.

        Cold start: neither source exists yet. The very first proxied request
        writes the live line, and the next poll (after the miss TTL) must find
        it instead of serving ``None`` for the rest of the process lifetime.
        """
        log = tmp_path / "llama-server.log"
        log.write_text("[41395] main: model loaded\n")
        srv = _srv(tmp_path, pid=41395)
        assert rh._discover_local_child_port(srv) is None  # cached miss

        log.write_text(
            "[41395] main: model loaded\n"
            "srv  proxy_reques: proxying request to model Qwen3 on port 41395\n"
        )
        # Still cached as a miss (within the TTL)...
        monkeypatch.setenv("CHILD_PORT_MISS_TTL", "30")
        assert rh._discover_local_child_port(srv) is None
        # ...but after the TTL it re-scans and resolves the child port.
        monkeypatch.setenv("CHILD_PORT_MISS_TTL", "0")
        assert rh._discover_local_child_port(srv) == 41395

    def test_miss_ttl_avoids_rescanning_while_no_signal(self, tmp_path):
        """A cached miss does not re-read the log on every poll (cheapness)."""
        log = tmp_path / "llama-server.log"
        log.write_text("[41395] main: model loaded\n")
        srv = _srv(tmp_path, pid=41395)
        assert rh._discover_local_child_port(srv) is None

        calls = {"n": 0}
        real = rh._scan_child_port_signals

        def _counting(path, target):
            calls["n"] += 1
            return real(path, target)

        rh._scan_child_port_signals = _counting
        try:
            for _ in range(5):
                assert rh._discover_local_child_port(srv) is None
        finally:
            rh._scan_child_port_signals = real
        assert calls["n"] == 0, "a cached miss must not re-scan the log"


class TestPositiveCacheAndReverification:
    """Positives are cached, re-verified on TTL, and never regress."""

    def test_positive_is_cached(self, tmp_path):
        """Repeated calls do not re-read the log."""
        log = tmp_path / "llama-server.log"
        log.write_text(PRODUCTION_SHAPE)
        srv = _srv(tmp_path)
        assert rh._discover_local_child_port(srv) == 41395

        log.write_text("garbage\n")  # mutated after the positive was cached
        assert rh._discover_local_child_port(srv) == 41395

    def test_new_pid_reparses(self, tmp_path):
        """A llama-server restart (new pid) re-discovers the child port."""
        log = tmp_path / "llama-server.log"
        log.write_text("srv  proxy_reques: proxying request to model Qwen3 on port 41395\n")
        srv = _srv(tmp_path, pid=111)
        assert rh._discover_local_child_port(srv) == 41395

        log.write_text("srv  proxy_reques: proxying request to model Qwen3 on port 46085\n")
        srv.llama_process = SimpleNamespace(pid=222)
        assert rh._discover_local_child_port(srv) == 46085

    def test_model_change_reparses(self, tmp_path):
        """The cache is keyed by model, so a model switch re-discovers."""
        (tmp_path / "llama-server.log").write_text(PRODUCTION_SHAPE)
        srv = _srv(tmp_path)
        assert rh._discover_local_child_port(srv) == 41395
        assert rh._discover_local_child_port(srv, model="mxbai-embed") == 59947

    def test_ttl_expiry_reverifies_and_updates(self, tmp_path, monkeypatch):
        """After the TTL a moved child port is re-discovered (restart-proof)."""
        log = tmp_path / "llama-server.log"
        log.write_text("srv  proxy_reques: proxying request to model Qwen3 on port 41395\n")
        srv = _srv(tmp_path, pid=41395)
        assert rh._discover_local_child_port(srv) == 41395

        log.write_text("srv  proxy_reques: proxying request to model Qwen3 on port 46085\n")
        monkeypatch.setenv("CHILD_PORT_CACHE_TTL", "0")
        assert rh._discover_local_child_port(srv) == 46085

    def test_ttl_expiry_keeps_last_known_good_port(self, tmp_path, monkeypatch):
        """Re-verification that finds nothing keeps the cached port, never None."""
        log = tmp_path / "llama-server.log"
        log.write_text("srv  proxy_reques: proxying request to model Qwen3 on port 41395\n")
        srv = _srv(tmp_path, pid=41395)
        assert rh._discover_local_child_port(srv) == 41395

        log.write_text("[41395] main: model loaded\n")  # signal rotated away again
        monkeypatch.setenv("CHILD_PORT_CACHE_TTL", "0")
        assert rh._discover_local_child_port(srv) == 41395

    def test_positive_cache_timestamp_advances_on_reverify(self, tmp_path, monkeypatch):
        """A no-change re-verification refreshes the timestamp (no re-scan storm)."""
        (tmp_path / "llama-server.log").write_text(PRODUCTION_SHAPE)
        srv = _srv(tmp_path, pid=41395)
        assert rh._discover_local_child_port(srv) == 41395
        key = (41395, "qwen3")
        first = rh._child_port_cache_at[key]

        time.sleep(0.01)
        monkeypatch.setenv("CHILD_PORT_CACHE_TTL", "0")
        assert rh._discover_local_child_port(srv) == 41395
        assert rh._child_port_cache_at[key] > first


# ---------------------------------------------------------------------------
# 2026-12-20 logrotate rotation-window regressions (LP-0MXVV1M7S009J6R0)
#
# Red-first encoding: these tests originally failed on the code predating the
# fixes (LP-0MXVV1N0G0076VBL for gz-aware discovery / the copytruncate window,
# LP-0MXVV1NUF008AZY3 for bounded port validation and cache invalidation) and
# now pin the landed behaviour.
# ---------------------------------------------------------------------------

_DEAD_ROTATED_SPAWN = (
    "0.02.985.632 I srv load: spawning server instance with name=Qwen "
    "on port 33825\n"
)
_LIVE_GZ_SPAWN = (
    "0.02.985.632 I srv load: spawning server instance with name=Qwen "
    "on port 50381\n"
)


class TestRotationWindowRegression:
    """Parent AC4/AC5 — the 2026-12-20 logrotate child-port discovery shape."""

    def test_empty_current_log_rejects_dead_rotated_spawn_port(
        self, tmp_path, monkeypatch
    ):
        """AC1: copytruncate leaves a 0-byte current log with dead old spawns."""
        (tmp_path / "llama-server.log").write_bytes(b"")
        dead = tmp_path / "llama-server.2.log"
        dead.write_text(_DEAD_ROTATED_SPAWN, encoding="utf-8")
        _future_mtime(dead)

        calls = []

        def _reject(*args, **kwargs):
            calls.append((args, kwargs))
            return False

        monkeypatch.setattr(rh, "_validate_child_port", _reject, raising=False)
        srv = _srv(tmp_path, pid=1287310, model="Qwen")

        port = rh._discover_local_child_port(srv)
        assert port is None, (
            "an empty current log must not trust a dead rotated spawn line "
            "(must return None for router fallback or a validated cached port)"
        )
        assert 33825 not in set(rh._child_port_cache.values())

    def test_live_spawn_line_in_gzip_rotated_log_resolves_port(self, tmp_path):
        """AC2: live spawn line survives only in the gzipped rotated log."""
        (tmp_path / "llama-server.log").write_bytes(b"")
        gz = _write_gz(tmp_path / "llama-server.log-2026-12-19.gz", _LIVE_GZ_SPAWN)
        _future_mtime(gz)

        assert rh._discover_local_child_port(
            _srv(tmp_path, pid=1287310, model="Qwen")
        ) == 50381

    def test_rotated_log_candidates_include_gzip_archives_newest_first(self, tmp_path):
        """AC2: ``*.gz`` rotated candidates are listed newest-first, live excluded."""
        live = tmp_path / "llama-server.log"
        live.write_text("live\n", encoding="utf-8")
        older = _write_gz(tmp_path / "llama-server.log-2026-12-18.gz", "old\n")
        newer = _write_gz(tmp_path / "llama-server.log-2026-12-19.gz", "new\n")
        _future_mtime(older, 0)
        _future_mtime(newer, 100)

        candidates = rh._rotated_log_candidates(live)
        assert older in candidates
        assert newer in candidates
        assert live not in candidates
        assert candidates.index(newer) < candidates.index(older)

    def test_scan_child_port_signals_reads_gzip_rotated_log(self, tmp_path):
        """AC2: gz rotated logs are scanned through the gz-aware log reader."""
        gz = _write_gz(tmp_path / "llama-server.log-2026-12-19.gz", _LIVE_GZ_SPAWN)
        assert rh._scan_child_port_signals(gz, "Qwen") == 50381

    def test_rotated_port_validated_before_cached_and_dead_port_rejected(
        self, tmp_path, monkeypatch
    ):
        """AC3: a rotated-log candidate with no listener is rejected, not cached."""
        assert callable(getattr(rh, "_validate_child_port", None)), (
            "LP-0MXVV1NUF008AZY3 must add the bounded _validate_child_port helper"
        )
        # NUL-padded sparse primary log kept scoped to this validation contract.
        (tmp_path / "llama-server.log").write_bytes(b"\x00" * 4096)
        rotated = tmp_path / "llama-server.1.log"
        rotated.write_text(
            "0.02.985.632 I srv load: spawning server instance with name=Qwen "
            "on port 47779\n",
            encoding="utf-8",
        )
        _future_mtime(rotated)

        probes = []

        def _reject(*args, **kwargs):
            probes.append((args, kwargs))
            assert 47779 not in set(rh._child_port_cache.values()), (
                "validation must run before the positive cache is written"
            )
            return False

        monkeypatch.setattr(rh, "_validate_child_port", _reject)
        srv = _srv(tmp_path, pid=1287310, model="Qwen")

        assert rh._discover_local_child_port(srv) is None
        assert 47779 not in set(rh._child_port_cache.values())
        assert probes, "a rotated-log candidate must be validated before caching"
        probed_ports = []
        for args, kwargs in probes:
            probed_ports.extend(a for a in args if isinstance(a, int))
            probed_ports.extend(v for v in kwargs.values() if isinstance(v, int))
        assert 47779 in probed_ports

    def test_rotated_port_validated_before_positive_cache_write(
        self, tmp_path, monkeypatch
    ):
        """AC3: an accepted rotated-log port is probed before it is cached."""
        assert callable(getattr(rh, "_validate_child_port", None)), (
            "LP-0MXVV1NUF008AZY3 must add the bounded _validate_child_port helper"
        )
        (tmp_path / "llama-server.log").write_bytes(b"\x00" * 4096)
        rotated = tmp_path / "llama-server.1.log"
        rotated.write_text(
            "0.02.985.632 I srv load: spawning server instance with name=Qwen "
            "on port 47779\n",
            encoding="utf-8",
        )
        _future_mtime(rotated)

        cache_snapshots_at_probe = []

        def _accept(*args, **kwargs):
            cache_snapshots_at_probe.append(set(rh._child_port_cache.values()))
            return True

        monkeypatch.setattr(rh, "_validate_child_port", _accept)
        srv = _srv(tmp_path, pid=1287310, model="Qwen")

        assert rh._discover_local_child_port(srv) == 47779
        assert cache_snapshots_at_probe, "the rotated port must be probed"
        assert all(47779 not in snapshot for snapshot in cache_snapshots_at_probe)
        assert 47779 in set(rh._child_port_cache.values())

    @pytest.mark.asyncio
    async def test_connection_error_invalidates_cached_positive_child_port(
        self, tmp_path, monkeypatch
    ):
        """AC4: a dead cached port is invalidated on connection_error, not pinned."""
        from proxy import observability as obs

        log = tmp_path / "llama-server.log"
        log.write_text(
            "srv  proxy_reques: proxying request to model Qwen on port 41395\n",
            encoding="utf-8",
        )
        srv = _srv(tmp_path, pid=1287310, model="Qwen")
        assert rh._discover_local_child_port(srv) == 41395
        assert 41395 in set(rh._child_port_cache.values())

        # The child moved while the positive cache was still within its TTL.
        log.write_text(
            "srv  proxy_reques: proxying request to model Qwen on port 46085\n",
            encoding="utf-8",
        )
        obs.reset_slots_poll_cache()
        obs.reset_slots_snapshot_state()
        monkeypatch.setenv("SLOTS_POLL_TTL_SECONDS", "0")
        monkeypatch.setenv("SLOTS_POLL_FAILURE_BACKOFF_SECONDS", "0")

        class _ConnectionRefusedClient:
            async def get(self, *args, **kwargs):
                raise ConnectionError("connection refused")

        available, total = await obs._query_slots(
            _ConnectionRefusedClient(), 41395, timeout=0.5, model="Qwen"
        )
        assert (available, total) == (0, 0)

        # Invalidation forces a full re-discovery instead of serving 41395
        # until the 300 s positive-cache TTL expires.
        assert rh._discover_local_child_port(srv) == 46085

    def test_router_log_format_gap_resolves_live_spawn_line_from_gzip(
        self, tmp_path
    ):
        """AC5: this router build emits no ``proxying request`` lines.

        The production log shape is router lifecycle/progress lines only, with
        the sole live child-port signal (the startup spawn line) surviving in
        the gzipped rotated log. Discovery must resolve that gz spawn line
        instead of silently falling back to the router port.
        """
        live = tmp_path / "llama-server.log"
        live.write_text(
            "1562.10.137.994 I srv update_slots: id 0 | task 1 | prompt done\n"
            "1562.11.137.994 I srv launch: router idle, no proxied requests\n",
            encoding="utf-8",
        )
        # Pin the gap: this build's log has no proxying-request lines.
        assert rh._scan_proxy_request_ports(live, "Qwen") is None
        gz = _write_gz(tmp_path / "llama-server.log-2026-12-19.gz", _LIVE_GZ_SPAWN)
        _future_mtime(gz)

        assert rh._discover_local_child_port(
            _srv(tmp_path, pid=1287310, model="Qwen")
        ) == 50381


class TestBoundedPortValidationAndCaching:
    """LP-0MXVV1NUF008AZY3 AC1/AC4 — bounded validation and cached results."""

    def test_validate_child_port_rejects_closed_port(self):
        """A port with no listener fails validation (default real probe)."""
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
        probe.close()
        assert _REAL_VALIDATE_CHILD_PORT(closed_port) is False

    def test_validate_child_port_accepts_listening_port(self):
        """A listening local port passes validation."""
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(1)
        try:
            port = srv_sock.getsockname()[1]
            assert _REAL_VALIDATE_CHILD_PORT(port) is True
        finally:
            srv_sock.close()

    def test_validate_child_port_timeout_is_bounded(self, monkeypatch):
        """The probe uses a sub-second timeout so polls cannot stall."""
        seen = {}
        real_create = socket.create_connection

        def _capture(address, timeout=None, *args, **kwargs):
            seen["timeout"] = timeout
            return real_create(address, timeout=timeout, *args, **kwargs)

        monkeypatch.setattr(socket, "create_connection", _capture)
        _REAL_VALIDATE_CHILD_PORT(1)
        assert seen["timeout"] is not None
        assert 0 < float(seen["timeout"]) < 1.0

    def test_validation_result_is_cached_no_per_request_probe(self, tmp_path, monkeypatch):
        """Once accepted and cached, the hot path does not re-probe."""
        (tmp_path / "llama-server.log").write_text(
            "srv  proxy_reques: proxying request to model Qwen3 on port 41395\n"
        )
        probes = []

        def _accept(port, *args, **kwargs):
            probes.append(port)
            return True

        monkeypatch.setattr(rh, "_validate_child_port", _accept)
        srv = _srv(tmp_path)
        assert rh._discover_local_child_port(srv) == 41395
        for _ in range(5):
            assert rh._discover_local_child_port(srv) == 41395
        assert probes == [41395], "only the discovery miss/reverify may probe"

    def test_invalidation_then_no_live_port_returns_none(self, tmp_path, monkeypatch):
        """After invalidation, a dead-only log yields None (router fallback)."""
        log = tmp_path / "llama-server.log"
        log.write_text(
            "srv  proxy_reques: proxying request to model Qwen3 on port 41395\n"
        )
        srv = _srv(tmp_path)
        assert rh._discover_local_child_port(srv) == 41395

        rh._invalidate_child_port(41395)
        assert 41395 not in set(rh._child_port_cache.values())
        monkeypatch.setattr(rh, "_validate_child_port", lambda *a, **k: False)
        assert rh._discover_local_child_port(srv) is None
        assert rh._child_port_cache == {}


@pytest.mark.asyncio
async def test_status_with_live_idle_child_never_reports_stale_or_zero_slots(
    tmp_path, monkeypatch
):
    """Parent AC4: after logrotate the status surface stays fresh and non-zero.

    The 2026-12-20 shape: the current log is emptied by copytruncate while an
    old rotated ``llama-server.N.log`` still carries a *dead* spawn line, and
    the live child (idle) has its spawn line in the gzipped rotation. The
    status endpoint must resolve the live child (never the dead port), so its
    ``/slots`` read is live and it never reports ``slots_stale`` /
    ``snapshot_too_old`` or ``available_slots=0``.
    """
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    import httpx
    import proxy.server as server
    from proxy.server import app

    (tmp_path / "llama-server.log").write_bytes(b"")
    dead = tmp_path / "llama-server.2.log"
    dead.write_text(_DEAD_ROTATED_SPAWN, encoding="utf-8")
    _future_mtime(dead)
    gz = _write_gz(tmp_path / "llama-server.log-2026-12-19.gz", _LIVE_GZ_SPAWN)
    _future_mtime(gz, 1)

    monkeypatch.setattr(
        rh, "_validate_child_port", lambda port, *a, **k: int(port) == 50381
    )

    import time

    fake_slots = [{"slot_id": 0, "is_processing": False, "n_decoded": None}]
    fetched_at = time.time()

    async def _fake_counts(client, llama_port, **kwargs):
        prov = kwargs.get("provenance_out")
        if isinstance(prov, dict):
            prov.update(
                {"source": "upstream", "fetched_at": fetched_at, "upstream_calls": 1}
            )
        outcome = kwargs.get("status_out")
        if isinstance(outcome, dict):
            outcome.update({"status": 200, "reason": None})
        return (1, 1)

    async def _fake_detail(llama_port, **kwargs):
        prov = kwargs.get("provenance_out")
        if isinstance(prov, dict):
            prov.update(
                {"source": "upstream", "fetched_at": fetched_at, "upstream_calls": 0}
            )
        outcome = kwargs.get("status_out")
        if isinstance(outcome, dict):
            outcome.update({"status": 200, "reason": None})
        return fake_slots

    slots_detail_mock = AsyncMock(side_effect=_fake_detail)
    slots_counts_mock = AsyncMock(side_effect=_fake_counts)

    class _FakeLock:
        def locked(self):
            return False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

    async def fake_query():
        return {"llama_server_running": True}

    transport = httpx.ASGITransport(app=app)
    with patch("proxy.server.query_llama_status", side_effect=fake_query), \
            patch.object(server, "current_model", "Qwen"), \
            patch.object(server, "model_switch_refcount", 0), \
            patch.object(server, "model_switch_lock", _FakeLock()), \
            patch.object(server, "background_loads", {}), \
            patch.object(server, "local_dispatch_records", {}), \
            patch.object(server, "local_dispatch_records_lock", _FakeLock()), \
            patch.object(server, "log_dir", tmp_path), \
            patch.object(server, "llama_process", SimpleNamespace(pid=1287310)), \
            patch.object(
                server,
                "config",
                {"server": {"llama_server_port": 8080, "llama_router_mode": True}},
            ), \
            patch("proxy.observability._query_slots_detail", slots_detail_mock), \
            patch("proxy.observability._query_slots", slots_counts_mock):
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as ac:
            resp = await ac.get("/llama/local/status")

    assert resp.status_code == 200
    j = resp.json()
    # The live child was resolved (never the dead rotated port).
    assert slots_counts_mock.await_args is not None
    assert slots_counts_mock.await_args.args[1] == 50381
    assert j["slots_stale"] is False
    assert j["slots_stale_reason"] != "snapshot_too_old"
    assert j["available_slots"] > 0
