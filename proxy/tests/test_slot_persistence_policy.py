"""Slot-persistence policy assertions (LP-0MW3EE2ET001CJBK).

Red-first contract tests for LP-0MW3EECKY0083S7L (phase 6 of
LP-0MW1VDZTC00034S7): keep slot persistence **enabled**, but make a backend
that cannot persist slots an explicit, one-shot, visible condition instead of
a per-request warning.

Covered matrix:

- ``slot_save`` returning 501 -> exactly one WARNING naming the remediation
  (``--slot-save-path`` must be passed at launch), ``slot_persistence_disabled``
  set, and no further save attempts.
- ``slot_save`` returning 200 -> persistence is never disabled and repeated
  saves keep working.
- A live backend launched without ``--slot-save-path`` while
  ``server.session_slot_save_path`` is configured -> persistence disabled at
  startup, one WARNING naming the expected path, saves never attempted.
- A live backend whose ``--slot-save-path`` matches the configured path ->
  persistence stays enabled (the decided behaviour).

All tests are hermetic: the HTTP client is mocked and no real llama-server is
contacted. The red-phase expectations landed green with LP-0MW3EECKY0083S7L
(the xfail markers were removed at that point).

The launch-wrapper coverage (AC3) asserts ``LLAMA_SLOT_SAVE_PATH`` stays in
the podman wrapper's forwarded env-var set and that ``start-llama.sh``
still turns it into ``--slot-save-path``, so a future edit cannot silently
drop the flag from either launch path.
"""

from __future__ import annotations

import asyncio
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import proxy.backend_rss as backend_rss
import proxy.lifecycle as lifecycle
import proxy.session as session_mod
import pytest

RED_SLOT_POLICY = "red phase: slot-persistence policy lands in LP-0MW3EECKY0083S7L"

SLOT_SAVE_PATH = "/tmp/llama-slots"


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _response(status_code: int, text: str = "") -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.text = text
    return response


def _make_srv(logger=None, client=None, **overrides) -> SimpleNamespace:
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
        logger=logger or MagicMock(),
        _http_client=client,
        slot_persistence_disabled=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    monkeypatch.delenv("PODMAN_LC_CONTAINER", raising=False)
    # Clear any process-level disable flag the implementation may keep on the
    # server/session modules so tests are order-independent.
    import proxy.server as server_mod

    for mod in (server_mod, session_mod):
        for name in ("slot_persistence_disabled", "_slot_persistence_disabled"):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, False)
    yield


@pytest.fixture
def sig_path(tmp_path, monkeypatch):
    path = tmp_path / ".llama_server_signature.json"
    monkeypatch.setattr(lifecycle, "_llama_server_signature_path", lambda: path)
    return path


def _patch_helper(monkeypatch, owner, name, value):
    monkeypatch.setattr(owner, name, value)
    la = sys.modules.get("proxy.launch_authority")
    if la is not None and hasattr(la, name):
        monkeypatch.setattr(la, name, value)


def _install_live_backend(monkeypatch, *, pid: int, cmdline: str) -> None:
    """Mock a live host llama-server listener with the given cmdline."""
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


def _write_matching_signature(monkeypatch, *, model: str = "Qwen3", parallel: int = 4) -> None:
    monkeypatch.setattr(lifecycle, "_config_file_sha256", lambda: "cfg-hash")
    lifecycle._write_llama_server_signature(model, parallel, router_mode=False)


def _install_adoption_probe(monkeypatch) -> None:
    monkeypatch.setattr(
        lifecycle, "_probe_backend_reachable", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(lifecycle, "_apply_backend_oom_protection", lambda proc: None)


# ═══════════════════════════════════════════════════════════════════════════════
# 501: exactly one WARNING, no further attempts
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_501_logs_exactly_one_warning_and_skips_further_attempts(
    monkeypatch, caplog
):
    caplog.set_level(logging.WARNING, logger="llama-proxy")
    logger = logging.getLogger("llama-proxy")
    client = AsyncMock()
    client.post = AsyncMock(
        return_value=_response(501, "slot actions not supported")
    )
    srv = _make_srv(logger=logger, client=client)
    monkeypatch.setattr(session_mod, "_srv", lambda: srv)

    first = await session_mod._call_slot_endpoint(
        8080, 0, "save", "/tmp/slot.bin", timeout=1.0
    )
    second = await session_mod._call_slot_endpoint(
        8080, 0, "save", "/tmp/slot.bin", timeout=1.0
    )

    assert first is False
    assert second is False
    assert client.post.call_count == 1, (
        "a 501 must disable further slot save attempts"
    )
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1, (
        f"expected exactly one WARNING for a 501, got "
        f"{[r.getMessage() for r in warnings]}"
    )
    text = warnings[0].getMessage()
    assert "501" in text
    assert "--slot-save-path" in text, (
        "the one-shot WARNING must carry the remediation"
    )
    assert getattr(srv, "slot_persistence_disabled", False) is True


# ═══════════════════════════════════════════════════════════════════════════════
# 200: persistence stays enabled
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_200_keeps_slot_persistence_enabled(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="llama-proxy")
    logger = logging.getLogger("llama-proxy")
    client = AsyncMock()
    client.post = AsyncMock(return_value=_response(200))
    srv = _make_srv(logger=logger, client=client)
    monkeypatch.setattr(session_mod, "_srv", lambda: srv)

    first = await session_mod._call_slot_endpoint(
        8080, 0, "save", "/tmp/slot.bin", timeout=1.0
    )
    second = await session_mod._call_slot_endpoint(
        8080, 0, "save", "/tmp/slot.bin", timeout=1.0
    )

    assert first is True
    assert second is True
    assert client.post.call_count == 2, (
        "a 200 must never disable persistence"
    )
    assert getattr(srv, "slot_persistence_disabled", False) is False
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert warnings == [], (
        f"a 200 must not log warnings, got {[r.getMessage() for r in warnings]}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Live backend without --slot-save-path: disabled at startup, never attempted
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_live_backend_without_slot_save_path_disables_saves_at_startup(
    sig_path, tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.WARNING, logger="llama-proxy")
    logger = logging.getLogger("llama-proxy")
    client = AsyncMock()
    srv = _make_srv(
        logger=logger,
        client=client,
        log_dir=tmp_path / "logs",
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
    monkeypatch.setattr(session_mod, "_srv", lambda: srv)
    _write_matching_signature(monkeypatch)
    _install_adoption_probe(monkeypatch)
    # The live server came up without the flag while the proxy expects it.
    _install_live_backend(
        monkeypatch,
        pid=4242,
        cmdline="/usr/bin/llama-server --model Qwen3 --port 8080 --parallel 4",
    )

    ok = await lifecycle.ensure_model_loaded("Qwen3")

    assert ok is True, "the matching backend is still adopted"
    assert getattr(srv, "slot_persistence_disabled", False) is True
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1, (
        f"expected exactly one WARNING, got "
        f"{[r.getMessage() for r in warnings]}"
    )
    text = warnings[0].getMessage()
    assert SLOT_SAVE_PATH in text or "--slot-save-path" in text, (
        "the WARNING must name the expected slot save path"
    )

    # Saves are never attempted for this backend generation.
    saved = await session_mod._call_slot_endpoint(
        8080, 0, "save", "/tmp/slot.bin", timeout=1.0
    )
    assert saved is False
    client.post.assert_not_called()


@pytest.mark.asyncio
async def test_live_backend_with_matching_slot_save_path_keeps_persistence_enabled(
    sig_path, tmp_path, monkeypatch
):
    logger = logging.getLogger("llama-proxy")
    client = AsyncMock()
    srv = _make_srv(
        logger=logger,
        client=client,
        log_dir=tmp_path / "logs",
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
    monkeypatch.setattr(session_mod, "_srv", lambda: srv)
    _write_matching_signature(monkeypatch)
    _install_adoption_probe(monkeypatch)
    _install_live_backend(
        monkeypatch,
        pid=4242,
        cmdline=(
            "/usr/bin/llama-server --model Qwen3 --port 8080 --parallel 4 "
            f"--slot-save-path {SLOT_SAVE_PATH}"
        ),
    )

    ok = await lifecycle.ensure_model_loaded("Qwen3")

    assert ok is True
    assert getattr(srv, "slot_persistence_disabled", False) is False


@pytest.mark.asyncio
async def test_live_backend_with_mismatched_slot_save_path_disables_saves(
    monkeypatch, caplog
):
    """A live ``--slot-save-path`` disagreeing with the configured path is
    treated like an absent flag: one WARNING naming the expected path and
    persistence disabled for that backend generation (documented
    assumption in the work item — persisting to an unexpected path is not a
    trustworthy backend generation)."""
    import proxy.launch_authority as launch_authority

    caplog.set_level(logging.WARNING, logger="llama-proxy")
    logger = logging.getLogger("llama-proxy")
    client = AsyncMock()
    srv = _make_srv(logger=logger, client=client)
    inspection = launch_authority.BackendInspection(
        present=True,
        pids=[4242],
        container=None,
        parallel=4,
        slot_save_path="/tmp/some-other-slot-dir",
        lifecycle_owned=True,
        source=launch_authority.SOURCE_LIFECYCLE,
        port=8080,
        physical_slot_count=4,
    )
    monkeypatch.setattr(
        launch_authority, "inspect_running_backend", lambda s: inspection
    )

    assert launch_authority.check_slot_persistence_authority(srv) is False
    assert getattr(srv, "slot_persistence_disabled", False) is True
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    text = warnings[0].getMessage()
    assert "--slot-save-path" in text
    assert SLOT_SAVE_PATH in text, "must name the configured expected path"

    monkeypatch.setattr(session_mod, "_srv", lambda: srv)
    saved = await session_mod._call_slot_endpoint(
        8080, 0, "save", "/tmp/slot.bin", timeout=1.0
    )
    assert saved is False
    client.post.assert_not_called()


# ═══════════════════════════════════════════════════════════════════════════
# Launch wrappers forward LLAMA_SLOT_SAVE_PATH (AC3)
# ═══════════════════════════════════════════════════════════════════════════

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_podman_wrapper_forwards_slot_save_path_env_var():
    """The container launch path must keep forwarding ``LLAMA_SLOT_SAVE_PATH``.

    A future edit that drops the variable from the wrapper's forwarded set
    would silently reproduce the 2026-11-04 incident inside the container.
    """
    script = REPO_ROOT / "scripts" / "podman_start_llama.sh"
    text = script.read_text(encoding="utf-8")
    match = re.search(r"env_vars=\(([^)]*)\)", text)
    assert match is not None, "podman wrapper must define an env_vars list"
    forwarded = match.group(1).split()
    assert "LLAMA_SLOT_SAVE_PATH" in forwarded, (
        "LLAMA_SLOT_SAVE_PATH must stay in the podman wrapper's "
        f"forwarded env-var set, got {forwarded}"
    )


def test_start_llama_wrapper_maps_slot_save_path_to_flag():
    """``start-llama.sh`` must still turn ``LLAMA_SLOT_SAVE_PATH`` into
    ``--slot-save-path`` — the host launch path the proxy relies on."""
    script = REPO_ROOT / "start-llama.sh"
    text = script.read_text(encoding="utf-8")
    assert "LLAMA_SLOT_SAVE_PATH" in text, (
        "start-llama.sh must read LLAMA_SLOT_SAVE_PATH"
    )
    assert re.search(
        r"--slot-save-path\s+\"?\$\{?LLAMA_SLOT_SAVE_PATH",
        text,
    ), "start-llama.sh must pass --slot-save-path $LLAMA_SLOT_SAVE_PATH"
