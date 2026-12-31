"""Log-liveness and log-source-naming contract tests (LP-0MW3EEB830011Z6K).

Red-first contract tests for the 2026-11-04 eight-hour observability blind
spot: the containerised llama-server wrote its log *inside* the container, so
the host's ``/var/log/llama-proxy/llama-server.log` froze at 0 bytes and the
24 h report's Decode speed / Prompt eval speed / Engine cross-check sections
silently rendered "no samples" for eight hours.

Covered contract:

1. **Growth-based liveness** (phase 5, LP-0MW3EEBX5008YA82): a log that stops
   growing fails ``lifecycle.ensure_log_liveness`` with a visible error naming
   the watched path *and* the resolved actual-writer path, ``/health`` carries
   the error string, and the condition is never the silent "no samples". A log
   that grows inside the liveness window passes on growth alone (no live
   writer required).
2. **Container-aware resolution** (phase 5, LP-0MW3EEBX5008YA82): with podman
   mocked, a container-deployed backend resolves its log to the in-container
   path (``/work/llama-server.log`` — via ``podman exec ... readlink
   /proc/<pid>/fd/1``, falling back to the repo-mount path when exec fails)
   rather than the unmounted host path.
3. **Report wording** (phase 7, LP-0MW3EED6R007NQUW): given a dead log source
   (``skipped_log_source_dead`` diagnostic), the three report sections print a
   named *log source unhealthy* block (resolved path + reason) instead of the
   unqualified "no samples" phrasing; a healthy source renders unchanged.

The slot-persistence matrix (501 → one WARNING, 200 → never disabled, absent
``--slot-save-path`` → disabled at startup) is pinned by the sibling red-first
module ``proxy/tests/test_slot_persistence_policy.py`` (LP-0MW3EE2ET001CJBK)
and is deliberately not duplicated here.

All tests are hermetic: tmp_path fixtures only, no real llama-server, no real
podman call (``subprocess.run`` mocked), no network. Red-phase expectations
are marked ``xfail(strict=True)`` so the suite stays green until the
implementation children land; the strict marker then flips to a failure,
prompting the implementer to remove it. The healthy-source control test is
expected to pass against current code and must keep passing (it pins that
phase 7 adds no noise to a healthy source).
"""

from __future__ import annotations

import asyncio
import inspect as _inspect
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import proxy.backend_rss as backend_rss
import proxy.lifecycle as lifecycle
import pytest

RED_LOG_LIVENESS = "red phase: ensure_log_liveness lands in LP-0MW3EEBX5008YA82"
RED_CONTAINER_RESOLUTION = (
    "red phase: container-aware log resolution lands in LP-0MW3EEBX5008YA82"
)
RED_REPORT_LOG_SOURCE = (
    "red phase: report log-source naming lands in LP-0MW3EED6R007NQUW"
)

# The 2026-11-04 incident paths: the unmounted host path and the in-container
# log the repo mount exposes at the project root.
HOST_LOG = "/var/log/llama-proxy/llama-server.log"
CONTAINER_LOG = "/work/llama-server.log"
CONTAINER_NAME = "llama"

# The silent phrasing the report must never fall back to when the source is
# dead (current ``_append_speed_section`` empty-window line).
SILENT_NO_SAMPLES = "_No llama-server eval timing samples in window._"


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _make_srv(**overrides) -> SimpleNamespace:
    base = dict(
        config={
            "server": {
                "llama_server_port": 8080,
                "session_slot_pool_size": 4,
                "llama_router_mode": False,
            }
        },
        llama_process=None,
        current_model=None,
        backend_ready=False,
        log_dir=None,
        logger=MagicMock(),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    """Keep the ambient container env from leaking into resolution."""
    monkeypatch.delenv("PODMAN_LC_CONTAINER", raising=False)


def _patch_helper(monkeypatch, owner, name, value):
    """Patch a helper on its defining module (and any already-bound import)."""
    monkeypatch.setattr(owner, name, value)
    for mod_name in ("proxy.launch_authority", "proxy.lifecycle"):
        mod = sys.modules.get(mod_name)
        if mod is not None and mod is not owner and hasattr(mod, name):
            monkeypatch.setattr(mod, name, value)


def _freeze(path: Path, content: str = "stale line\n") -> None:
    """Write *path* with an old mtime — a log that stopped growing."""
    path.write_text(content, encoding="utf-8")
    old = 1_762_214_760  # 2025-11-04T00:26:00Z-ish; any old epoch works
    os.utime(path, (old, old))


def _mock_no_backend(monkeypatch, pid: int | None = None):
    """Mock pid discovery so no real /proc scan decides the outcome."""
    _patch_helper(monkeypatch, lifecycle, "_find_pid_on_port", lambda port: None)
    _patch_helper(
        monkeypatch,
        backend_rss,
        "discover_llama_pids",
        lambda port=None: [pid] if pid is not None else [],
    )


async def _call_liveness(srv, window_seconds: float = 0.05):
    """Invoke ``ensure_log_liveness`` whether it lands sync or async."""
    result = lifecycle.ensure_log_liveness(srv, window_seconds=window_seconds)
    if _inspect.isawaitable(result):
        result = await result
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Growth-based liveness: a frozen log is a visible error, never "no samples"
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, reason=RED_LOG_LIVENESS)
async def test_frozen_log_fails_liveness_check_and_health_exposes_error(
    tmp_path, monkeypatch, caplog
):
    """A log that stops growing fails the liveness check with a self-explaining
    error: the watched path and the actual-writer path (the backend's
    ``/proc/<pid>/fd/1`` target), one ERROR line, and the error string on
    ``/health`` — never the silent "no samples" degradation."""
    import proxy.handlers as handlers
    import proxy.server as server

    logger = logging.getLogger("llama-proxy")
    caplog.set_level(logging.ERROR, logger="llama-proxy")

    # The watched log is frozen; the backend's output actually lands in a
    # rotated sibling (LP-0MVZ4UDF10029NDS topology).
    log_path = tmp_path / "llama-server.log"
    _freeze(log_path)
    actual_path = tmp_path / "llama-server.1.log"
    actual_path.write_text("live line\n", encoding="utf-8")
    size_before = log_path.stat().st_size

    srv = _make_srv(
        log_dir=tmp_path,
        logger=logger,
        llama_process=SimpleNamespace(pid=4242),
    )
    srv.config["server"]["llama_log_liveness_window_seconds"] = 0.05
    srv.llama_log_source_unhealthy = False
    srv.llama_log_source_error = ""

    monkeypatch.setattr(lifecycle, "_resolve_llama_log_path", lambda s: log_path)
    _mock_no_backend(monkeypatch, pid=4242)
    _patch_helper(monkeypatch, backend_rss, "container_name", lambda s: None)
    _patch_helper(monkeypatch, backend_rss, "container_init_pid", lambda name: None)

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

    await _call_liveness(srv)

    # The frozen log did not grow during the window.
    assert log_path.stat().st_size == size_before

    assert srv.llama_log_source_unhealthy is True, (
        "a frozen log must mark the llama log source unhealthy"
    )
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
    assert str(log_path) in errors, "the failure must be logged as an ERROR"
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
    monkeypatch.setattr(
        server, "llama_log_source_unhealthy", True, raising=False
    )
    monkeypatch.setattr(
        server, "llama_log_source_error", error, raising=False
    )
    monkeypatch.setattr(
        server, "_probe_backend_reachable", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(server, "_is_self_healing_active", lambda: False)
    monkeypatch.setattr(server, "backend_signal_counts", {}, raising=False)
    monkeypatch.setattr(
        server, "_backend_recovery_snapshot", lambda: {}, raising=False
    )

    health = await handlers.health_check()
    assert health["llama_log_source_healthy"] is False
    assert health.get("llama_log_source_error") == error, (
        "/health must carry the llama_log_source_error string"
    )
    assert "no samples" not in str(
        health.get("llama_log_source_error", "")
    ).lower()


@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, reason=RED_LOG_LIVENESS)
async def test_log_growing_during_window_passes_on_growth_alone(
    tmp_path, monkeypatch, caplog
):
    """Success requires *growth* or a live writer: a log that grows inside the
    liveness window passes even when no process holds it open (the direct-
    redirection design may open, write and close per line)."""
    logger = logging.getLogger("llama-proxy")
    caplog.set_level(logging.ERROR, logger="llama-proxy")

    log_path = tmp_path / "llama-server.log"
    log_path.write_text("line 1\n", encoding="utf-8")

    srv = _make_srv(log_dir=tmp_path, logger=logger)
    srv.config["server"]["llama_log_liveness_window_seconds"] = 0.05
    srv.llama_log_source_unhealthy = False
    srv.llama_log_source_error = ""

    monkeypatch.setattr(lifecycle, "_resolve_llama_log_path", lambda s: log_path)
    # No live writer at all — growth alone must be sufficient.
    _mock_no_backend(monkeypatch, pid=None)
    _patch_helper(monkeypatch, backend_rss, "container_name", lambda s: None)
    _patch_helper(monkeypatch, backend_rss, "container_init_pid", lambda name: None)

    # Simulate the backend writing during the window: every wait appends a
    # line (and, if the implementation polls until the window elapses in real
    # time, the bounded window still terminates).
    def _grow(_delay, *a, **k):
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write("growing line\n")

    monkeypatch.setattr(lifecycle.time, "sleep", _grow)

    async def _grow_async(delay, *a, **k):
        _grow(delay)

    monkeypatch.setattr(asyncio, "sleep", _grow_async)

    await _call_liveness(srv)

    assert srv.llama_log_source_unhealthy is False, (
        "a growing log must pass the liveness check without a live writer"
    )
    assert not srv.llama_log_source_error
    assert not [
        r for r in caplog.records if r.levelname == "ERROR"
    ], "a passing liveness check must not log an ERROR"


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Container-aware resolution: watch the in-container log, not the host path
# ═══════════════════════════════════════════════════════════════════════════════


def _mock_podman(monkeypatch, *, exec_ok: bool, fd1_target: str = CONTAINER_LOG):
    """Mock the podman runtime: ``which`` finds it; ``exec ... readlink``
    answers *fd1_target* when *exec_ok*, else fails. Any other command fails
    the test rather than silently running."""
    monkeypatch.setattr(backend_rss.shutil, "which", lambda exe: "/usr/bin/podman")
    calls: list[list[str]] = []

    def _fake_run(argv, *args, **kwargs):
        argv = [str(a) for a in argv]
        calls.append(argv)
        joined = " ".join(argv)
        if argv[:1] == ["/usr/bin/podman"] and "inspect" in argv:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")
        if argv[:2] == ["/usr/bin/podman", "exec"] and "readlink" in joined:
            if exec_ok:
                return subprocess.CompletedProcess(
                    argv, 0, stdout=f"{fd1_target}\n", stderr=""
                )
            return subprocess.CompletedProcess(
                argv, 1, stdout="", stderr="container exec failed"
            )
        raise AssertionError(f"unexpected subprocess command in hermetic test: {argv}")

    monkeypatch.setattr(backend_rss.subprocess, "run", _fake_run)
    return calls


def _install_container_backend(monkeypatch, tmp_path):
    """A container-deployed backend whose host-side log path is frozen."""
    host_log = tmp_path / "llama-server.log"
    _freeze(host_log)

    srv = _make_srv(log_dir=tmp_path, llama_process=SimpleNamespace(pid=4242))
    srv.config["server"]["llama_container_name"] = CONTAINER_NAME
    srv.config["server"]["llama_log_liveness_window_seconds"] = 0.05
    srv.llama_log_source_unhealthy = False
    srv.llama_log_source_error = ""

    monkeypatch.setattr(lifecycle, "_resolve_llama_log_path", lambda s: host_log)
    _mock_no_backend(monkeypatch, pid=None)
    _patch_helper(
        monkeypatch, backend_rss, "container_name", lambda s: CONTAINER_NAME
    )
    _patch_helper(
        monkeypatch, backend_rss, "container_init_pid", lambda name: 4242
    )
    # No host-side fd evidence: the backend's fds live in the container's
    # pid namespace, so the host /proc scan must resolve nothing.
    def _fake_readlink(path, *args, **kwargs):
        raise OSError("no such process")

    monkeypatch.setattr(lifecycle.os, "readlink", _fake_readlink)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda *a, **k: None)

    async def _no_sleep(_delay, *a, **k):
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    return srv, host_log


@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, reason=RED_CONTAINER_RESOLUTION)
async def test_container_backend_resolves_in_container_log_via_podman_exec(
    tmp_path, monkeypatch, caplog
):
    """With podman mocked, the resolver reports the in-container log path
    (``/work/llama-server.log``, read from ``podman exec ... readlink
    /proc/<pid>/fd/1``) rather than the unmounted host path — the exact
    2026-11-04 failure where the host log froze at 0 bytes."""
    caplog.set_level(logging.ERROR, logger="llama-proxy")
    srv, host_log = _install_container_backend(monkeypatch, tmp_path)
    calls = _mock_podman(monkeypatch, exec_ok=True)

    await _call_liveness(srv)

    assert any(
        c[:2] == ["/usr/bin/podman", "exec"] and CONTAINER_NAME in c
        for c in calls
    ), f"podman exec must be used to resolve the container's fd/1, got {calls}"

    assert srv.llama_log_source_unhealthy is True
    error = srv.llama_log_source_error
    assert CONTAINER_LOG in error, (
        "the resolved log source must be the in-container path"
    )
    assert CONTAINER_NAME in error, "the error must name the container"
    assert str(host_log) not in error, (
        "the unmounted host path must not be reported as the log source — "
        "the container path is watched instead of the host path"
    )


@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, reason=RED_CONTAINER_RESOLUTION)
async def test_container_backend_falls_back_to_repo_mount_log_path(
    tmp_path, monkeypatch, caplog
):
    """When ``podman exec`` fails, resolution falls back to the repo-mount
    log path (``/work/llama-server.log``) — never to the frozen host path."""
    caplog.set_level(logging.ERROR, logger="llama-proxy")
    srv, host_log = _install_container_backend(monkeypatch, tmp_path)
    calls = _mock_podman(monkeypatch, exec_ok=False)

    await _call_liveness(srv)

    assert any(
        c[:2] == ["/usr/bin/podman", "exec"] and CONTAINER_NAME in c
        for c in calls
    ), "the podman exec resolution must be attempted first"

    assert srv.llama_log_source_unhealthy is True
    error = srv.llama_log_source_error
    assert CONTAINER_LOG in error, (
        "the fallback must be the repo-mount in-container path, not the host "
        f"path; got error: {error}"
    )
    assert CONTAINER_NAME in error
    assert str(host_log) not in error, (
        "the unmounted host path must not be reported as the log source"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Report wording: name the dead log source instead of "no samples"
# ═══════════════════════════════════════════════════════════════════════════════

_USAGE_SCRIPTS = (
    Path(__file__).resolve().parents[2]
    / ".pi"
    / "skills"
    / "proxy-usage-analysis"
    / "scripts"
)
if str(_USAGE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_USAGE_SCRIPTS))

import llama_log_parser  # noqa: E402  (skill script, path installed above)
import reporting  # noqa: E402

DEAD_SOURCE_STATUS = "skipped_log_source_dead"
DEAD_SOURCE_REASON = (
    "no live writer; last growth 8.1 h ago (liveness window 90 s)"
)


def _empty_buckets() -> dict:
    return {
        key: llama_log_parser.SpeedBucket(0, None, None, None)
        for key in (
            llama_log_parser.TOTAL,
            llama_log_parser.FAST,
            llama_log_parser.CHEAP,
        )
    }


def _dead_source_speed_stats() -> llama_log_parser.SpeedStats:
    """A live llama-server log that is dead: present, but frozen with no live
    writer — the parser reports it under the distinct dead-source status."""
    return llama_log_parser.SpeedStats(
        decode=_empty_buckets(),
        prompt_eval=_empty_buckets(),
        files_parsed=0,
        files_skipped=0,
        log_dir=str(Path(HOST_LOG).parent),
        files_discovered=[Path(HOST_LOG).name],
        file_diagnostics=[
            llama_log_parser.FileDiagnostic(
                name=HOST_LOG,
                status=DEAD_SOURCE_STATUS,
                reason=DEAD_SOURCE_REASON,
                port=None,
                port_source="none",
                mtime="2026-11-04T00:26:00Z",
                lines_scanned=1024,
                eval_lines=0,
                eval_lines_matched=0,
                samples_in_window=0,
            )
        ],
    )


def _render(fn, *args) -> str:
    lines: list[str] = []
    fn(lambda line: lines.append(line), *args)
    return "\n".join(lines)


@pytest.mark.xfail(strict=True, reason=RED_REPORT_LOG_SOURCE)
def test_report_sections_name_dead_log_source_instead_of_no_samples():
    """When the log source is dead, ``## Decode speed``, ``## Prompt eval
    speed`` and ``## Engine cross-check`` render a named *log source
    unhealthy* block (resolved path + reason, the ``/health`` vocabulary) —
    the section text must not be the silent "no samples" phrasing."""
    speed = _dead_source_speed_stats()

    for title, kind in (
        ("Decode speed", "decode"),
        ("Prompt eval speed", "prompt_eval"),
    ):
        text = _render(
            reporting._append_speed_section, title, kind, speed
        )
        assert "log source" in text.lower(), (
            f"the {title} section must name the dead log source, got:\n{text}"
        )
        assert "unhealthy" in text.lower(), (
            f"the {title} section must report the log source as unhealthy"
        )
        assert HOST_LOG in text, (
            f"the {title} section must name the resolved log path"
        )
        assert DEAD_SOURCE_REASON in text or "no live writer" in text.lower(), (
            f"the {title} section must carry the dead-source reason"
        )
        assert SILENT_NO_SAMPLES not in text, (
            f"the {title} section must not fall back to the silent "
            "'no samples' phrasing when the source is dead"
        )

    # Engine cross-check: the same block, driven from the same synthetic
    # parse result (no real log files).
    summary = SimpleNamespace(speed=speed, busy=None)
    text = _render(reporting._append_engine_cross_check_section, summary, {})
    assert "log source" in text.lower(), (
        "the Engine cross-check section must name the dead log source"
    )
    assert "unhealthy" in text.lower()
    assert HOST_LOG in text, (
        "the Engine cross-check section must name the resolved log path"
    )


def test_healthy_speed_source_renders_table_without_log_source_block():
    """Control (green against current code, must stay green): a healthy source
    with samples renders the speed table and adds no log-source block — phase
    7 must not introduce new noise on the healthy path."""
    speed = llama_log_parser.SpeedStats(
        decode={
            llama_log_parser.TOTAL: llama_log_parser.SpeedBucket(
                3, 38.0, 41.0, 35.0
            ),
            llama_log_parser.FAST: llama_log_parser.SpeedBucket(
                0, None, None, None
            ),
            llama_log_parser.CHEAP: llama_log_parser.SpeedBucket(
                0, None, None, None
            ),
        },
        prompt_eval=_empty_buckets(),
        files_parsed=1,
        files_skipped=0,
        qwen3_ports=[8080],
    )
    text = _render(
        reporting._append_speed_section, "Decode speed", "decode", speed
    )
    assert "| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |" in text
    assert "log source" not in text.lower(), (
        "a healthy source must not render a log-source block"
    )
    assert DEAD_SOURCE_STATUS not in text
    assert SILENT_NO_SAMPLES not in text
