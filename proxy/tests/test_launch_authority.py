"""Launch-authority and live-backend assertions (LP-0MW3EE2ET001CJBK).

Red-first contract tests for the 2026-11-04 incident: a hand-launched
container (``--parallel 1``, no ``--slot-save-path``) held port 8080, the
proxy trusted ``.llama_server_signature.json`` alone and adopted it silently,
and the lifecycle then spawned six defunct host-side ``llama-server``
children against the occupied port.

Covered contract (phases 2, 3 and 5 of LP-0MW1VDZTC00034S7):

1. ``proxy.launch_authority.inspect_running_backend(srv)`` reports a foreign
   host listener (``source="foreign"``) with its pid, live ``--parallel`` and
   ``--slot-save-path`` (LP-0MW3EE9Y1001Q65O).
2. A container holder (podman mocked) reports the container name, init pid
   and the in-container flags read from the shared pid-namespace cmdline
   (LP-0MW3EE9Y1001Q65O).
3. No listener reports ``absent`` and raises nothing
   (LP-0MW3EE9Y1001Q65O).
4. Signature matches **and** live ``--parallel`` equals
   ``server.session_slot_pool_size``: adoption is allowed
   (LP-0MW3EEAJ9002HQMQ).
5. Signature matches but live ``--parallel`` differs from
   ``session_slot_pool_size``: mismatch verdict — the backend is not adopted,
   a sticky ``local_backend_parallel_mismatch`` flag refuses local dispatch
   (LP-0MW3EEAJ9002HQMQ).
6. Port pre-occupied by a foreign holder (host listener or container): the
   startup lifecycle never calls ``subprocess.Popen`` (zero spawn attempts,
   no defunct children) (LP-0MW3EE9Y1001Q65O).
7. Log-liveness fixture where the log stops growing:
   ``lifecycle.ensure_log_liveness`` records an error naming the watched and
   actual-writer paths and ``/health`` exposes it — never a silent
   "no samples" (LP-0MW3EEBX5008YA82).

All tests are hermetic: no test spawns or kills a real OS process, no real
podman call is made, and no network is touched (``subprocess.Popen``, podman
and the reachability probe are mocked). The log-liveness fixture (7) landed
with LP-0MW3EEBX5008YA82, so its strict xfail marker was removed.
"""

from __future__ import annotations

import asyncio
import inspect as _inspect
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import proxy.backend_rss as backend_rss
import proxy.lifecycle as lifecycle
import pytest

RED_FOREIGN = "red phase: launch_authority lands in LP-0MW3EE9Y1001Q65O"

SLOT_SAVE_PATH = "/tmp/llama-slots"


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _make_srv(**overrides) -> SimpleNamespace:
    base = dict(
        config={
            "server": {
                "llama_server_port": 8080,
                "session_slot_pool_size": 4,
                "session_slot_save_path": SLOT_SAVE_PATH,
                "llama_router_mode": False,
            }
        },
        llama_process=None,
        current_model=None,
        backend_ready=False,
        llama_log_file=None,
        log_dir=None,
        logger=MagicMock(),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    """Keep the ambient container env from leaking into the inspection."""
    monkeypatch.delenv("PODMAN_LC_CONTAINER", raising=False)


@pytest.fixture
def sig_path(tmp_path, monkeypatch):
    path = tmp_path / ".llama_server_signature.json"
    monkeypatch.setattr(lifecycle, "_llama_server_signature_path", lambda: path)
    return path


def _patch_helper(monkeypatch, owner, name, value):
    """Patch a reused helper on its defining module.

    ``launch_authority`` is expected to reuse the existing container-aware
    helpers from ``proxy.backend_rss`` and ``proxy.lifecycle``. Depending on
    whether it imports the module or binds the function directly, the patch
    must land on both the defining module and (when already imported) the
    ``launch_authority`` module attribute.
    """
    monkeypatch.setattr(owner, name, value)
    la = sys.modules.get("proxy.launch_authority")
    if la is not None and hasattr(la, name):
        monkeypatch.setattr(la, name, value)


def _install_host_listener(monkeypatch, *, pid: int, cmdline: str):
    """Mock a host ``llama-server`` listener on the configured port."""
    _patch_helper(monkeypatch, lifecycle, "_find_pid_on_port", lambda port: pid)
    _patch_helper(
        monkeypatch, backend_rss, "discover_llama_pids", lambda port=None: [pid]
    )
    _patch_helper(
        monkeypatch,
        backend_rss,
        "_cmdline",
        lambda p: cmdline if int(p) == int(pid) else "",
    )
    _patch_helper(monkeypatch, backend_rss, "container_name", lambda s: None)
    _patch_helper(monkeypatch, backend_rss, "container_init_pid", lambda name: None)


def _install_container_listener(
    monkeypatch, *, name: str, pid: int, cmdline: str, fd1_target: str | None = None
):
    """Mock a podman container holder and its shared-namespace cmdline.

    ``subprocess.run`` is replaced so ``podman inspect -f {{.State.Pid}}``
    answers *pid* without touching the real runtime; any other command fails
    the test rather than silently running.
    """
    monkeypatch.setattr(backend_rss.shutil, "which", lambda exe: "/usr/bin/podman")

    def _fake_run(argv, *args, **kwargs):
        argv = [str(a) for a in argv]
        if argv[:1] == ["/usr/bin/podman"] and "inspect" in argv and name in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=f"{pid}\n", stderr="")
        if (
            argv[:2] == ["/usr/bin/podman", "exec"]
            and name in argv
            and "readlink" in " ".join(argv)
        ):
            target = fd1_target or f"/proc/{pid}/fd/1"
            return subprocess.CompletedProcess(argv, 0, stdout=f"{target}\n", stderr="")
        raise AssertionError(f"unexpected subprocess command in hermetic test: {argv}")

    monkeypatch.setattr(backend_rss.subprocess, "run", _fake_run)
    _patch_helper(monkeypatch, lifecycle, "_find_pid_on_port", lambda port: pid)
    _patch_helper(
        monkeypatch, backend_rss, "discover_llama_pids", lambda port=None: [pid]
    )
    _patch_helper(
        monkeypatch,
        backend_rss,
        "_cmdline",
        lambda p: cmdline if int(p) == int(pid) else "",
    )


def _write_matching_signature(monkeypatch, *, model: str, parallel: int) -> None:
    """Write a lifecycle signature whose merged-config hash matches now."""
    monkeypatch.setattr(lifecycle, "_config_file_sha256", lambda: "cfg-hash")
    lifecycle._write_llama_server_signature(model, parallel, router_mode=False)


def _install_adoption_probe(monkeypatch) -> None:
    monkeypatch.setattr(
        lifecycle, "_probe_backend_reachable", AsyncMock(return_value=True)
    )
    # Hermetic: never write oom_score_adj to a pid that might exist on the host.
    monkeypatch.setattr(lifecycle, "_apply_backend_oom_protection", lambda proc: None)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Foreign host listener
# ═══════════════════════════════════════════════════════════════════════════════


def test_inspect_reports_foreign_host_listener(monkeypatch):
    from proxy.launch_authority import inspect_running_backend

    srv = _make_srv()
    _install_host_listener(
        monkeypatch,
        pid=4242,
        cmdline=(
            "/usr/bin/llama-server --model Qwen3 --port 8080 "
            f"--parallel 2 --slot-save-path {SLOT_SAVE_PATH}"
        ),
    )

    inspection = inspect_running_backend(srv)

    assert inspection.present is True
    assert inspection.source == "foreign"
    assert inspection.pids == [4242]
    assert inspection.container is None
    assert inspection.parallel == 2
    assert inspection.slot_save_path == SLOT_SAVE_PATH
    assert inspection.lifecycle_owned is False


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Container holder (podman mocked)
# ═══════════════════════════════════════════════════════════════════════════════


def test_inspect_reports_container_holder_and_in_container_flags(monkeypatch):
    from proxy.launch_authority import inspect_running_backend

    srv = _make_srv()
    srv.config["server"]["llama_container_name"] = "llama"
    _install_container_listener(
        monkeypatch,
        name="llama",
        pid=5150,
        cmdline=(
            "/usr/bin/llama-server --port 8080 --parallel 3 "
            "--slot-save-path /work/llama-slots"
        ),
    )

    inspection = inspect_running_backend(srv)

    assert inspection.present is True
    assert inspection.source == "foreign"
    assert inspection.container == "llama"
    assert inspection.pids == [5150]
    assert inspection.parallel == 3
    assert inspection.slot_save_path == "/work/llama-slots"
    assert inspection.lifecycle_owned is False


# ═══════════════════════════════════════════════════════════════════════════════
# 3. No listener
# ═══════════════════════════════════════════════════════════════════════════════


def test_inspect_reports_absent_when_nothing_listens(monkeypatch):
    from proxy.launch_authority import inspect_running_backend

    srv = _make_srv()
    _patch_helper(monkeypatch, lifecycle, "_find_pid_on_port", lambda port: None)
    _patch_helper(monkeypatch, backend_rss, "discover_llama_pids", lambda port=None: [])
    _patch_helper(monkeypatch, backend_rss, "container_name", lambda s: None)
    _patch_helper(monkeypatch, backend_rss, "container_init_pid", lambda name: None)

    inspection = inspect_running_backend(srv)

    assert inspection.present is False
    assert inspection.source == "absent"
    assert list(inspection.pids) == []
    assert inspection.container is None
    assert inspection.parallel is None
    assert inspection.slot_save_path is None
    assert inspection.lifecycle_owned is False


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Adoption allowed: signature matches and live --parallel == pool size
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_adoption_allowed_when_live_parallel_matches_slot_pool(
    sig_path, tmp_path, monkeypatch
):
    srv = _make_srv(log_dir=tmp_path / "logs")
    _write_matching_signature(monkeypatch, model="Qwen3", parallel=4)
    _install_adoption_probe(monkeypatch)
    _install_host_listener(
        monkeypatch,
        pid=4242,
        cmdline=(
            "/usr/bin/llama-server --model Qwen3 --port 8080 -np 4 "
            f"--slot-save-path {SLOT_SAVE_PATH}"
        ),
    )

    # The adoption path must consult the live inspection, not just the
    # signature file.
    import proxy.launch_authority as launch_authority

    seen = []
    real_inspect = launch_authority.inspect_running_backend

    def _recording_inspect(s):
        seen.append(s)
        return real_inspect(s)

    _patch_helper(
        monkeypatch, launch_authority, "inspect_running_backend", _recording_inspect
    )
    if hasattr(lifecycle, "inspect_running_backend"):
        monkeypatch.setattr(lifecycle, "inspect_running_backend", _recording_inspect)

    adopted = await lifecycle._try_adopt_running_llama_server(
        srv, "Qwen3", router_mode=False
    )

    assert adopted is True
    assert srv.backend_ready is True
    assert getattr(srv.llama_process, "adopted", False) is True
    assert not getattr(srv, "local_backend_parallel_mismatch", False)
    assert not getattr(srv, "local_backend_foreign", False)
    assert seen, "adoption must consult the live backend inspection"


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Parallel mismatch: signature matches but live --parallel differs
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_parallel_mismatch_refuses_adoption_and_sets_sticky_flag(
    sig_path, tmp_path, monkeypatch, caplog
):
    logger = logging.getLogger("llama-proxy")
    caplog.set_level(logging.ERROR, logger="llama-proxy")
    srv = _make_srv(log_dir=tmp_path / "logs", logger=logger)
    _write_matching_signature(monkeypatch, model="Qwen3", parallel=4)
    _install_adoption_probe(monkeypatch)
    _install_host_listener(
        monkeypatch,
        pid=4242,
        cmdline=(
            "/usr/bin/llama-server --model Qwen3 --port 8080 -np 1 "
            f"--slot-save-path {SLOT_SAVE_PATH}"
        ),
    )

    adopted = await lifecycle._try_adopt_running_llama_server(
        srv, "Qwen3", router_mode=False
    )

    assert adopted is False
    assert srv.backend_ready is False
    assert getattr(srv, "llama_process", None) is None
    assert srv.local_backend_parallel_mismatch is True

    errors = "\n".join(
        r.getMessage() for r in caplog.records if r.levelname == "ERROR"
    )
    assert errors, "the mismatch must be logged as an ERROR"
    assert "4242" in errors, "the ERROR must name the live pid"
    assert "8080" in errors, "the ERROR must name the port"
    assert "4" in errors and "1" in errors, (
        "the ERROR must name both the configured pool (4) and live --parallel (1)"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Pre-occupied port: the startup lifecycle spawns nothing
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_startup_spawns_nothing_when_port_is_held_by_foreign_backend(
    sig_path, tmp_path, monkeypatch, caplog
):
    logger = logging.getLogger("llama-proxy")
    caplog.set_level(logging.ERROR, logger="llama-proxy")
    srv = _make_srv(
        log_dir=tmp_path / "logs",
        logger=logger,
        get_local_model_name=lambda name: "Qwen3",
        model_switch_lock=asyncio.Lock(),
        background_loads={},
        broadcast_status=AsyncMock(),
        _inc_model_switch_refcount=MagicMock(),
        _dec_model_switch_refcount=MagicMock(),
        start_llama_server=MagicMock(),
        stop_llama_server=MagicMock(),
        wait_for_llama_server=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(lifecycle, "_srv", lambda: srv)
    _install_host_listener(
        monkeypatch,
        pid=4242,
        cmdline=(
            "/usr/bin/llama-server --model Qwen3 --port 8080 --parallel 2 "
            f"--slot-save-path {SLOT_SAVE_PATH}"
        ),
    )
    popen = MagicMock()
    monkeypatch.setattr(subprocess, "Popen", popen)

    ok = await lifecycle.ensure_model_loaded("Qwen3")

    assert ok is False
    assert popen.call_count == 0, "no host llama-server child may be spawned"
    srv.start_llama_server.assert_not_called()
    assert srv.local_backend_foreign is True

    errors = "\n".join(
        r.getMessage() for r in caplog.records if r.levelname == "ERROR"
    )
    assert errors, "the foreign holder must be reported as an ERROR"
    assert "8080" in errors, "the ERROR must name the port"
    assert "4242" in errors, "the ERROR must name the foreign pid"
    assert "4" in errors, "the ERROR must name the resolved slot count"
    assert "2" in errors, "the ERROR must name the live --parallel value"


@pytest.mark.asyncio
async def test_startup_spawns_nothing_when_port_is_held_by_container(
    sig_path, tmp_path, monkeypatch, caplog
):
    """The 2026-11-04 topology: a container holds the port.

    Driving the lifecycle with a container-held port must produce zero host
    spawn attempts (no defunct llama-server children) and report the holder
    explicitly, naming the container, its pid, the port, the resolved physical
    slot count and the live --parallel.
    """
    logger = logging.getLogger("llama-proxy")
    caplog.set_level(logging.ERROR, logger="llama-proxy")
    srv = _make_srv(
        log_dir=tmp_path / "logs",
        logger=logger,
        get_local_model_name=lambda name: "Qwen3",
        model_switch_lock=asyncio.Lock(),
        background_loads={},
        broadcast_status=AsyncMock(),
        _inc_model_switch_refcount=MagicMock(),
        _dec_model_switch_refcount=MagicMock(),
        start_llama_server=MagicMock(),
        stop_llama_server=MagicMock(),
        wait_for_llama_server=AsyncMock(return_value=True),
    )
    srv.config["server"]["llama_container_name"] = "llama"
    monkeypatch.setattr(lifecycle, "_srv", lambda: srv)
    _install_container_listener(
        monkeypatch,
        name="llama",
        pid=5150,
        cmdline=(
            "/usr/bin/llama-server --model Qwen3 --port 8080 --parallel 1 "
            f"--slot-save-path {SLOT_SAVE_PATH}"
        ),
    )
    popen = MagicMock()
    monkeypatch.setattr(subprocess, "Popen", popen)

    ok = await lifecycle.ensure_model_loaded("Qwen3")

    assert ok is False
    assert popen.call_count == 0, "no host llama-server child may be spawned"
    srv.start_llama_server.assert_not_called()
    assert srv.local_backend_foreign is True

    errors = "\n".join(
        r.getMessage() for r in caplog.records if r.levelname == "ERROR"
    )
    assert errors, "the foreign container holder must be reported as an ERROR"
    assert "container llama" in errors, "the ERROR must name the container"
    assert "5150" in errors, "the ERROR must name the container pid"
    assert "8080" in errors, "the ERROR must name the port"
    assert "4" in errors, "the ERROR must name the resolved slot count"
    assert "1" in errors, "the ERROR must name the live --parallel value"


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Log liveness: a frozen log is a visible error, never "no samples"
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_frozen_log_is_reported_by_liveness_check_and_exposed_in_health(
    tmp_path, monkeypatch, caplog
):
    import proxy.handlers as handlers
    import proxy.server as server

    logger = logging.getLogger("llama-proxy")
    caplog.set_level(logging.ERROR, logger="llama-proxy")

    log_path = tmp_path / "llama-server.log"
    log_path.write_text("stale line\n", encoding="utf-8")
    # The backend's output actually lands in a rotated sibling.
    actual_path = tmp_path / "llama-server.1.log"
    actual_path.write_text("live line\n", encoding="utf-8")

    srv = _make_srv(
        log_dir=tmp_path,
        logger=logger,
        llama_process=SimpleNamespace(pid=4242),
    )
    srv.config["server"]["llama_log_liveness_window_seconds"] = 0.05
    srv.llama_log_source_unhealthy = False
    srv.llama_log_source_error = ""

    monkeypatch.setattr(
        lifecycle, "_resolve_llama_log_path", lambda s: log_path
    )
    _patch_helper(
        monkeypatch, backend_rss, "discover_llama_pids", lambda port=None: [4242]
    )
    real_readlink = lifecycle.os.readlink

    def _fake_readlink(path, *args, **kwargs):
        if str(path) == "/proc/4242/fd/1":
            return str(actual_path)
        return real_readlink(path, *args, **kwargs)

    monkeypatch.setattr(lifecycle.os, "readlink", _fake_readlink)
    # Bounded wait: never actually sleep the liveness window in a unit test.
    monkeypatch.setattr(lifecycle.time, "sleep", lambda *a, **k: None)

    async def _no_sleep(_delay, *a, **k):
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    result = lifecycle.ensure_log_liveness(srv, window_seconds=0.05)
    if _inspect.isawaitable(result):
        await result

    assert srv.llama_log_source_unhealthy is True
    error = srv.llama_log_source_error
    assert isinstance(error, str) and error, (
        "a frozen log must set a non-empty llama_log_source_error"
    )
    assert str(log_path) in error, "the error must name the watched path"
    assert str(actual_path) in error, "the error must name the actual-writer path"
    assert "no samples" not in error.lower(), (
        "a frozen log must not be reported as the silent 'no samples'"
    )

    errors = "\n".join(
        r.getMessage() for r in caplog.records if r.levelname == "ERROR"
    )
    assert str(log_path) in errors
    assert str(actual_path) in errors

    # /health exposes the error string alongside the unhealthy verdict.
    class _Proc:
        def poll(self):
            return None

    monkeypatch.setattr(server, "llama_process", _Proc())
    monkeypatch.setattr(server, "backend_ready", True)
    monkeypatch.setattr(server, "current_model", "qwen")
    monkeypatch.setattr(server, "config", srv.config)
    monkeypatch.setattr(server, "log_dir", tmp_path)
    monkeypatch.setattr(server, "llama_log_source_unhealthy", True, raising=False)
    monkeypatch.setattr(server, "llama_log_source_error", error, raising=False)
    monkeypatch.setattr(
        server, "_probe_backend_reachable", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(server, "_is_self_healing_active", lambda: False)
    monkeypatch.setattr(server, "backend_signal_counts", {}, raising=False)
    monkeypatch.setattr(server, "_backend_recovery_snapshot", lambda: {}, raising=False)

    health = await handlers.health_check()
    assert health["llama_log_source_healthy"] is False
    assert health.get("llama_log_source_error") == error
    assert "no samples" not in str(health.get("llama_log_source_error", "")).lower()


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Pure slot-geometry assertion (LP-0MW3EEAJ9002HQMQ)
# ═══════════════════════════════════════════════════════════════════════════════


def _inspection(**overrides):
    from proxy.launch_authority import BackendInspection

    base = dict(
        present=True,
        pids=[4242],
        container=None,
        parallel=4,
        slot_save_path=SLOT_SAVE_PATH,
        lifecycle_owned=True,
        source="lifecycle",
        port=8080,
        physical_slot_count=4,
        virtual_slot_enabled=False,
        virtual_slot_pool_size=None,
    )
    base.update(overrides)
    return BackendInspection(**base)


def _pool_config(pool=4, **server_overrides):
    server = {"session_slot_pool_size": pool}
    server.update(server_overrides)
    return {"server": server}


def test_parallel_mismatch_is_none_when_values_agree():
    from proxy.launch_authority import parallel_mismatch

    assert parallel_mismatch(_inspection(parallel=4), _pool_config(pool=4)) is None


def test_parallel_mismatch_names_both_values_pid_and_port():
    from proxy.launch_authority import parallel_mismatch

    message = parallel_mismatch(_inspection(parallel=1), _pool_config(pool=4))
    assert message is not None
    assert "parallel=1" in message
    assert "session_slot_pool_size=4" in message
    assert "4242" in message
    assert "8080" in message


def test_parallel_mismatch_is_none_for_absent_or_unknown_live_parallel():
    from proxy.launch_authority import parallel_mismatch

    assert (
        parallel_mismatch(
            _inspection(present=False, parallel=None), _pool_config(pool=4)
        )
        is None
    )
    assert parallel_mismatch(_inspection(parallel=None), _pool_config(pool=4)) is None
    assert (
        parallel_mismatch(
            _inspection(parallel=1, physical_slot_count=None),
            _pool_config(pool=None),
        )
        is None
    )


def test_parallel_mismatch_never_compares_against_the_virtual_pool():
    """LP-0MXNUGC3H006THEC: 8 logical slots over 4 physical; ``--parallel``
    encodes only the physical pool (re-scoped 2026-12-30)."""
    from proxy.launch_authority import parallel_mismatch

    config = _pool_config(
        pool=4,
        session_virtual_slot_enabled=True,
        session_virtual_slot_pool_size=8,
    )
    aligned = _inspection(
        parallel=4, virtual_slot_enabled=True, virtual_slot_pool_size=8
    )
    assert parallel_mismatch(aligned, config) is None
    # The virtual size is never the reference: live 8 still disagrees.
    virtual_sized = _inspection(
        parallel=8, virtual_slot_enabled=True, virtual_slot_pool_size=8
    )
    message = parallel_mismatch(virtual_sized, config)
    assert message is not None and "session_slot_pool_size=4" in message


def test_parallel_mismatch_policy_defaults_to_fail_local_and_rejects_unknown():
    from proxy.launch_authority import llama_parallel_mismatch_policy

    assert llama_parallel_mismatch_policy(_pool_config(pool=4)) == "fail_local"
    assert (
        llama_parallel_mismatch_policy(
            {"server": {"llama_parallel_mismatch_policy": "abort"}}
        )
        == "abort"
    )
    # No 'adopt' value, and an invalid knob must not widen to abort.
    for invalid in ("adopt", "", None, "bogus"):
        assert (
            llama_parallel_mismatch_policy(
                {"server": {"llama_parallel_mismatch_policy": invalid}}
            )
            == "fail_local"
        )


def test_report_parallel_mismatch_sets_sticky_flag_and_logs_one_error(caplog):
    from proxy.launch_authority import parallel_mismatch, report_parallel_mismatch

    logger = logging.getLogger("llama-proxy")
    caplog.set_level(logging.ERROR, logger="llama-proxy")
    srv = _make_srv(logger=logger)
    inspection = _inspection(parallel=1)
    report_parallel_mismatch(
        srv, inspection, parallel_mismatch(inspection, srv.config)
    )

    assert srv.local_backend_parallel_mismatch is True
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    assert "parallel=1" in errors[0]
    assert "session_slot_pool_size=4" in errors[0]
    assert "4242" in errors[0] and "8080" in errors[0]


def test_check_parallel_authority_fail_local_returns_false_and_abort_raises():
    from proxy.launch_authority import check_parallel_authority

    srv = _make_srv()
    srv.config["server"]["llama_parallel_mismatch_policy"] = "fail_local"
    inspection = _inspection(parallel=1)
    import proxy.launch_authority as launch_authority

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(launch_authority, "inspect_running_backend", lambda s: inspection)
        assert check_parallel_authority(srv) is False
        assert srv.local_backend_parallel_mismatch is True

        abort_srv = _make_srv()
        abort_srv.config["server"]["llama_parallel_mismatch_policy"] = "abort"
        with pytest.raises(RuntimeError):
            check_parallel_authority(abort_srv)
        assert abort_srv.local_backend_parallel_mismatch is True


def test_check_launch_authority_refuses_lifecycle_owned_parallel_mismatch(monkeypatch):
    """The spawn gate asserts the live --parallel too, not only adoption."""
    import proxy.launch_authority as launch_authority

    srv = _make_srv()
    inspection = _inspection(parallel=1, lifecycle_owned=True, source="lifecycle")
    monkeypatch.setattr(
        launch_authority, "inspect_running_backend", lambda s: inspection
    )

    assert launch_authority.check_launch_authority(srv) is False
    assert srv.local_backend_parallel_mismatch is True
    assert not getattr(srv, "local_backend_foreign", False)


@pytest.mark.asyncio
async def test_health_exposes_parallel_mismatch_flag(tmp_path, monkeypatch):
    import proxy.handlers as handlers

    srv = _make_srv(
        log_dir=tmp_path,
        llama_process=None,
        backend_ready=True,
        current_model="qwen",
        local_backend_parallel_mismatch=True,
        tts_process=None,
        backend_signal_counts={},
        _backend_recovery_snapshot=lambda: {},
        _is_self_healing_active=lambda: False,
        _probe_backend_reachable=AsyncMock(return_value=False),
    )
    monkeypatch.setattr(handlers, "_srv", lambda: srv)

    health = await handlers.health_check()

    assert health["local_backend_parallel_mismatch"] is True
    assert health["local_backend_foreign"] is False
