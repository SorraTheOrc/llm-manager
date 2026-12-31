"""
Lifecycle Module

Model start/stop/load, model loading, router-model loading, refcounting,
and background load orchestration isolated from the monolithic server.py.

Uses a lazy server import (_srv()) to access module-level state without
circular import issues.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import traceback
from datetime import datetime, timedelta
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException
from fastapi.responses import JSONResponse

import proxy.metrics as metrics
from proxy import cold_start
from proxy.backend_isolation import tracked_backend_pids
from proxy.death_capture import decode_returncode
from proxy.observability import (
    _clear_local_backend_unreachable,
    _is_connection_refused,
    _record_connection_refused_fail_fast,
)

# ---------------------------------------------------------------------------
# llama-server reuse across proxy-only restarts (LP-0MUCEFCL6001ZXYN)
# ---------------------------------------------------------------------------
# A proxy-only restart (same mode / same local model + parallel config) must
# not kill the co-located llama-server: reusing it keeps the KV / prompt
# cache warm and avoids the post-restart cold-prefill thundering-herd. The
# proxy records the running server's signature (model, parallel, router mode,
# config hash, mode label) when it starts llama-server; a new proxy process
# adopts an already-running server whose signature matches instead of
# spawning a duplicate.


def _llama_server_signature_path() -> Path:
    """Path to the recorded llama-server signature (``proxy/.llama_server_signature.json``)."""
    return Path(__file__).resolve().parent.parent / ".llama_server_signature.json"


def _read_mode_label() -> str:
    """Legacy no-op retained for signature-file compatibility.

    The persisted mode file (``proxy/.mode``) and the fast/cheap mode axis
    were removed (LP-0MVDT94F0003VHUA AC4); signatures written by older
    deployments carry a ``mode`` key that newer readers ignore. The
    signature never depends on an operating mode anymore.
    """
    return "unified"


def _config_file_sha256() -> str:
    """sha256 of the effective MERGED config (empty when unknown).

    LP-0MUJRVYQH002IEHW: the restart signature hashes the merged config
    (``config.yaml`` base + the active mode overlay) via the shared
    ``merged_config_sha256`` helper, NOT the raw overlay file — the mode
    files are overlays that omit base-inherited local-backend keys, so a
    base-only change must still change the signature and force llama-server
    to restart. Base = ``proxy/config.yaml``; overlay = ``$LLAMA_PROXY_CONFIG``
    falling back to the base when unset/missing (merged with itself).

    Backward compatibility: pre-upgrade signature files hold a raw-file hash,
    so the first ``--restart`` after upgrading sees a mismatch and
    conservatively restarts llama-server once (fail-safe direction).
    """
    try:
        from proxy.config_merge import merged_config_sha256

        proxy_dir = Path(__file__).resolve().parent.parent
        base_path = proxy_dir / "config.yaml"
        overlay = os.environ.get("LLAMA_PROXY_CONFIG")
        overlay_path = Path(overlay) if overlay else base_path
        if not overlay_path.is_file():
            overlay_path = base_path
        return merged_config_sha256(base_path, overlay_path)
    except Exception:
        return ""


def _write_llama_server_signature(
    model: str | None, parallel: int, router_mode: bool
) -> None:
    """Record the signature of the llama-server we just started.

    Best-effort: a failure must never break server startup.
    """
    try:
        payload = {
            "mode": _read_mode_label(),
            "model": "router" if router_mode else (model or ""),
            "parallel": int(parallel or 1),
            "router_mode": bool(router_mode),
            "config_sha256": _config_file_sha256(),
        }
        _llama_server_signature_path().write_text(
            json.dumps(payload), encoding="utf-8"
        )
    except Exception:
        pass


def _read_llama_server_signature() -> dict | None:
    """Read the recorded llama-server signature, or None when absent/corrupt."""
    try:
        raw = _llama_server_signature_path().read_text(encoding="utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


class _AdoptedLlamaProcess:
    """Sentinel ``llama_process`` for a llama-server adopted across a restart.

    Exposes the minimal ``poll()`` / ``pid`` interface the rest of the code
    uses to decide whether the server is alive. ``poll()`` returns None
    (running); ``stop_llama_server`` must not try to kill an adopted server
    because this proxy did not spawn it.
    """

    adopted = True

    def __init__(self, pid: int = 0, port: int = 0) -> None:
        self.pid = pid
        self.port = port

    def poll(self):
        return None


async def _try_adopt_running_llama_server(
    srv, requested_model: str | None, router_mode: bool = False
) -> bool:
    """Adopt an already-running llama-server preserved across a restart.

    Returns True when a server matching the requested signature is already
    reachable on the configured port; the caller then skips spawning a
    duplicate and (for router mode) still ensures the requested model is
    loaded. The preserved KV / prompt cache is marked warm.

    The recorded merged-config hash (``config_sha256``) must match the current
    effective merged config; a mismatch means the running server was launched
    with a different effective config and must not be adopted
    (LP-0MUPIIDPW009RMLB). Pre-upgrade signatures without the key are still
    adopted for backward compatibility.

    Returns False when there is no matching running server, in which case the
    caller proceeds with a normal start. Fail-open: any error returns False.
    """
    # LP-0MW3EEAJ9002HQMQ: assert the LIVE ``--parallel`` against the physical
    # slot pool before any adoption decision. A matching signature proves the
    # launch was recorded, not that the running server's slot geometry still
    # agrees with ``server.session_slot_pool_size``; a disagreement refuses
    # adoption with the sticky ``local_backend_parallel_mismatch`` flag (one
    # ERROR, local dispatch refused) instead of adopting a contradictory
    # backend. Checked before the signature gates so a slot-geometry
    # contradiction is reported as such, never silently reclassified.
    from proxy import launch_authority as _launch_authority_mod

    try:
        if not _launch_authority_mod.check_parallel_authority(srv):
            return False
    except RuntimeError:
        # Policy ``abort`` (operator opt-in): fail the backend startup phase
        # instead of merely disabling the local tier. Re-raised past the
        # function-wide fail-open handler below.
        raise
    except Exception:
        # Fail-open: an inspection error must never block startup.
        pass
    try:
        signature = _read_llama_server_signature()
        if not signature:
            return False
        if bool(signature.get("router_mode")) != bool(router_mode):
            return False
        recorded_model = signature.get("model") or ""
        if not router_mode and recorded_model != (requested_model or ""):
            return False
        server_config = srv.config.get("server", {}) if isinstance(srv.config, dict) else {}
        llama_port = int(server_config.get("llama_server_port", 8080) or 8080)
        if not await _probe_backend_reachable(llama_port):
            return False
        # LP-0MUPIIDPW009RMLB: reject adoption when the recorded merged-config
        # hash differs from the current effective config — prevents wrongly
        # adopting a stale-config llama-server (same bug class as the restart
        # gate fix LP-0MUJRVYQH002IEHW, but on the adoption path).
        recorded_config_sha = signature.get("config_sha256")
        if recorded_config_sha is not None:
            current_config_sha = _config_file_sha256()
            if recorded_config_sha != current_config_sha:
                try:
                    srv.logger.warning(
                        "Rejected llama-server adoption: merged-config hash "
                        "mismatch (recorded=%s current=%s) — likely stale config",
                        recorded_config_sha,
                        current_config_sha,
                    )
                except Exception:
                    pass
                return False
        # Adopt: mark ready and treat the preserved KV / prompt cache as warm
        # so cold-start admission control does not needlessly throttle the
        # first request.
        srv.llama_process = _AdoptedLlamaProcess(port=llama_port)
        if not router_mode:
            srv.current_model = requested_model
        srv.backend_ready = True
        try:
            cold_start.mark_warm()
        except Exception:
            pass
        try:
            srv.logger.info(
                "Adopted running llama-server (model=%s parallel=%s "
                "router_mode=%s); preserving warm prompt cache",
                recorded_model or "router",
                signature.get("parallel"),
                router_mode,
            )
        except Exception:
            pass
        # LP-0MVECX47Z004LJAQ: the log relay must survive the adoption. New
        # spawns redirect llama-server's stdout/stderr directly into the log
        # file (fd owned by the backend itself), so the relay is intrinsically
        # attached — nothing to re-attach. A backend spawned by a pre-fix
        # proxy still routes through the dead pipe (its reader thread died with
        # the old proxy): re-attachment is impossible, so per AC2 we detect it,
        # log a WARNING and mark the llama log source unhealthy — we do NOT
        # restart (AC5: preserve the warm prompt cache).
        try:
            _verify_adopted_log_relay(srv)
        except Exception:
            pass
        # LP-0MW3EEBX5008YA82: prove the adopted backend's log source is
        # actually receiving fresh output (container-aware). Bounded by the
        # configured window; a frozen log is a visible ERROR + /health
        # verdict, never a silent "no samples". Never restarts the backend.
        try:
            await ensure_log_liveness(srv)
        except Exception:
            pass
        # LP-0MVZ810NG008A3EW AC1: an adopted backend may predate this proxy and
        # keep score 0, so re-apply the OOM ranking to the running llama-server
        # (the sentinel handle has pid 0; the real pid is discovered from the
        # backend port). Best-effort — discovery may legitimately find nothing.
        try:
            from types import SimpleNamespace

            from proxy.backend_rss import discover_llama_pids

            for _backend_pid in discover_llama_pids(llama_port):
                _apply_backend_oom_protection(SimpleNamespace(pid=_backend_pid))
        except Exception:
            pass
        # LP-0MW3EECKY0083S7L: assert the adopted backend carries
        # --slot-save-path while server.session_slot_save_path is configured.
        # A backend launched outside the lifecycle may lack the flag; make
        # that an explicit one-shot WARNING + disabled latch instead of
        # per-request 501 warnings. Adoption itself still succeeds (the warm
        # prompt cache is deliberate); only slot save/restore are gated.
        try:
            _launch_authority_mod.check_slot_persistence_authority(srv)
        except Exception:
            # Fail-open: an inspection error must never block startup.
            pass
        return True
    except Exception:
        return False


def _apply_backend_oom_protection(proc) -> None:
    """Rank a llama-server backend above the proxy for the OOM killer (AC1).

    LP-0MVZ810NG008A3EW: on 2026-11-02 both the proxy and its backend had
    ``oom_score_adj`` 0, so a global OOM killed both (30 kill lines, one
    timestamp). Raising the backend's score is always permitted (only lowering
    below 0 needs privileges), so this half of the protection works in an
    unprivileged deployment. The score is inherited by the backend's children
    and, best-effort, never blocks a model load.

    LP-0MW3K7XJ30027RV6: applied as the spawner's ``on_spawn`` hook, i.e. right
    after ``Popen`` and *before* the 3 s quick-exit probe. That ordering is the
    point: ``start-llama.sh`` forks ``llama-server`` within milliseconds and the
    kernel copies ``oom_score_adj`` at fork time, so a write issued after the
    probe never reaches the backend (the live symptom: the wrapper scored 800,
    the router and its model child stayed at 0). ``protect_backend_process``
    scores the whole tree, so an already-forked backend is covered too.
    """
    if proc is None:
        return
    try:
        srv = _srv()
        from proxy.host_pressure import protect_backend_process

        protect_backend_process(
            proc,
            getattr(srv, "config", None),
            getattr(srv, "logger", None),
        )
    except Exception:
        pass


#: How often the watchdog re-asserts the backend OOM ranking (seconds). A router
#: child forked by a model load inherits the router's score, so this only has to
#: catch a backend that was already running when the score was written.
BACKEND_OOM_RECONCILE_SECONDS = 30.0

#: Timestamp of the last reconcile (throttle for the watchdog).
_backend_oom_reconcile_at = 0.0


def _reapply_backend_oom_protection(force: bool = False) -> dict | None:
    """Re-assert and verify the backend OOM ranking on the running tree.

    LP-0MW3K7XJ30027RV6: the spawn-time write can miss a backend the start script
    had already forked, and an adopted backend predates this proxy entirely.
    This walks from the tracked spawn handle **and** from the port discovery of
    the live ``llama-server`` (the router; its model children are found through
    the tree) and re-applies ``server.llama_server_oom_score_adj`` to each,
    returning the :meth:`proxy.host_pressure.BackendOomReport.as_dict` report.

    Best-effort and throttled to :data:`BACKEND_OOM_RECONCILE_SECONDS`; a gap is
    logged once with the operator action instead of failing a request. Never
    raises.
    """
    global _backend_oom_reconcile_at
    now = time.time()
    if not force and now - _backend_oom_reconcile_at < BACKEND_OOM_RECONCILE_SECONDS:
        return None
    _backend_oom_reconcile_at = now
    try:
        srv = _srv()
        roots: list[int] = []
        pid = getattr(getattr(srv, "llama_process", None), "pid", None)
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            pid = 0
        if pid > 0:
            roots.append(pid)
        config = getattr(srv, "config", None)
        port = 8080
        if isinstance(config, dict):
            section = config.get("server", {})
            if isinstance(section, dict):
                try:
                    port = int(section.get("llama_server_port", 8080) or 8080)
                except (TypeError, ValueError):
                    port = 8080
        try:
            from proxy.backend_rss import discover_llama_pids

            roots.extend(discover_llama_pids(port))
        except Exception:
            pass
        from proxy.host_pressure import reapply_backend_oom_protection

        report = reapply_backend_oom_protection(
            roots,
            config,
            getattr(srv, "logger", None),
            require_backend=bool(getattr(srv, "backend_ready", False)),
        )
        return report.as_dict()
    except Exception:
        return None


def _resolve_llama_log_path(srv) -> Path:
    """Resolve the llama-server log path for the given server context."""
    log_dir = getattr(srv, "log_dir", None)
    if log_dir:
        return Path(log_dir) / "llama-server.log"
    return Path(__file__).resolve().parent / "logs" / "llama-server.log"


def _log_has_live_writer(log_path: Path, exclude_pid: int | None = None) -> bool:
    """True when any live process holds ``log_path`` open for writing.

    In the direct-redirection design (LP-0MVECX47Z004LJAQ) the backend itself
    holds llama-server.log as its stdout/stderr fd, so a live *writable*
    holder proves the relay is attached and log lines will keep flowing even
    after a proxy restart. A pre-fix backend holds only the dead pipe — nobody
    holds the log file for writing, which identifies the frozen case without
    shell access.

    Read-only holders (e.g. the log-tail SSE viewers or the progress tailer)
    are ignored via the fdinfo access-mode flags, so they cannot mask a broken
    relay. ``exclude_pid`` (typically the probing proxy's own PID) removes the
    proxy's own write handle from consideration: when the proxy opened the log
    for the backend, only the backend's own hold should count as evidence that
    the relay is alive.
    """
    target = os.path.realpath(str(log_path))
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            if exclude_pid is not None and int(entry) == int(exclude_pid):
                continue
            proc_base = f"/proc/{entry}"
            fd_dir = f"{proc_base}/fd"
            try:
                names = os.listdir(fd_dir)
            except OSError:
                continue
            for name in names:
                try:
                    link = os.readlink(f"{fd_dir}/{name}")
                except OSError:
                    continue
                if os.path.realpath(link) != target:
                    continue
                # Require write access (O_WRONLY=1 / O_RDWR=2; O_RDONLY=0).
                try:
                    with open(f"{proc_base}/fdinfo/{name}", encoding="utf-8") as fh:
                        for line in fh:
                            if line.startswith("flags:"):
                                flags = int(line.split()[1], 8)
                                return (flags & 0o3) in (0o1, 0o2)
                        # fdinfo present but no flags line (rare) — fail open
                        return True
                except OSError:
                    continue
    except Exception:
        pass
    return False


def _resolve_live_backend_log_path(srv) -> str | None:
    """Resolve the file a running llama-server's stdout actually points at.

    LP-0MVZ4UDF10029NDS AC4: when the watched ``llama-server.log`` has no live
    writer, the backend may still be writing to a rotated sibling because a
    restart renamed the file *after* the backend opened it. The backend's own
    ``/proc/<pid>/fd/1`` (and fd 2) names the file its output really lands in,
    so diagnostics can point at the live inode instead of only reporting a
    boolean. Returns ``None`` when no backend fd resolves to a real file.
    """
    try:
        server_config = srv.config.get("server", {}) if isinstance(srv.config, dict) else {}
        llama_port = int(server_config.get("llama_server_port", 8080) or 8080)
    except Exception:
        llama_port = 8080
    try:
        from proxy.backend_rss import discover_llama_pids

        for pid in discover_llama_pids(llama_port):
            for fd in (1, 2):
                try:
                    target = os.readlink(f"/proc/{pid}/fd/{fd}")
                except OSError:
                    continue
                if not target.startswith("/"):
                    continue
                real = os.path.realpath(target)
                if os.path.isfile(real):
                    return real
    except Exception:
        pass
    return None


def _verify_adopted_log_relay(srv) -> None:
    """Verify the adopted backend's log relay is attached (LP-0MVECX47Z004LJAQ).

    New spawns redirect the backend's stdout directly into llama-server.log so
    the relay is intrinsic and survives the proxy. When a live writable
    holder keeps the log file open, the relay is healthy and nothing needs
    re-attaching.

    If the log file exists but nobody holds it open for writing, either the
    backend was spawned by a pre-fix proxy through a stdout pipe whose reader
    thread died with the old proxy, or a restart rotated the log out from under
    a preserved backend (LP-0MVZ4UDF10029NDS) so its output is landing in a
    ``.N.log`` sibling. Re-attachment is impossible either way: log a WARNING
    naming the watched path and the backend's real ``/proc/<pid>/fd/1`` target,
    and mark the llama log source unhealthy (visible in ``/health``) — AC2/AC4:
    no silent freeze, self-explaining diagnostics. We deliberately do NOT
    restart the backend here, which would discard the warm prompt cache (AC5).
    When the log file is absent entirely we cannot judge and leave the source
    unflagged (fail-safe).
    """
    log_path = _resolve_llama_log_path(srv)
    if not log_path.exists():
        return
    # LP-0MVECX47Z004LJAQ: re-attach prefill progress logging by (re)starting
    # the log tailer over the surviving backend's log file. This is the
    # "re-attachment" of the log sink that survives the proxy restart; it is
    # safe whether or not the backend was spawned by a pre-fix proxy.
    try:
        start_llama_log_tailer(
            srv, model_name=getattr(srv, "current_model", None) or "unknown"
        )
    except Exception:
        pass
    if _log_has_live_writer(log_path, exclude_pid=os.getpid()):
        try:
            srv.logger.info(
                "Adopted llama-server log relay attached (%s)", log_path
            )
        except Exception:
            pass
        return
    # LP-0MVZ4UDF10029NDS AC4: name the file the backend's output is *actually*
    # going to (typically a rotated sibling such as llama-server.1.log after a
    # restart rotated the watched path out from under the preserved backend),
    # so the frozen-path condition is self-explaining rather than only a
    # ``/health`` boolean. Resolved via the backend's ``/proc/<pid>/fd/1``.
    live_log_path = _resolve_live_backend_log_path(srv)
    live_log_detail = (
        live_log_path
        if live_log_path
        else "unresolved (no llama-server fd points at a regular file)"
    )
    try:
        srv.logger.warning(
            "Adopted llama-server log relay is NOT attached — no live writer "
            "on %s; the backend's output is actually going to %s. This happens "
            "when a restart rotates llama-server.log while a preserved backend "
            "still holds the pre-rotation inode. Re-attachment is impossible "
            "without restarting llama-server; more importantly, do NOT restart "
            "it merely to fix logging (the warm prompt cache is deliberate). "
            "Read the live file named above for diagnostics, or resolve it with "
            "readlink /proc/$(pgrep -f 'llama-server.*--models-preset' | head -1)/fd/1 "
            "(LP-0MVZ4UDF10029NDS).",
            log_path,
            live_log_detail,
        )
    except Exception:
        pass
    try:
        srv.llama_log_source_unhealthy = True
    except Exception:
        pass


def _llama_log_age_seconds(srv) -> float | None:
    """Age of llama-server.log in seconds, or None when the file is absent."""
    try:
        log_path = _resolve_llama_log_path(srv)
        if not log_path.exists():
            return None
        return time.time() - log_path.stat().st_mtime
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Log-path liveness check with container-aware resolution
# (LP-0MW3EEBX5008YA82, phase 5 of LP-0MW1VDZTC00034S7)
# ---------------------------------------------------------------------------
#
# After the 2026-11-04 00:26 kill the containerised llama-server wrote its
# log *inside* the container, so the host's watched
# /var/log/llama-proxy/llama-server.log froze and the 24 h report silently
# rendered "no samples" for eight hours. ``ensure_log_liveness`` proves the
# watched path is actually receiving fresh output (growth within a bounded
# window, or a live writable holder), resolves a container backend's real
# output target via ``podman exec ... readlink /proc/<pid>/fd/1`` and fails
# loudly — one ERROR plus a ``/health``-visible verdict — never silently.

DEFAULT_LOG_LIVENESS_WINDOW_SECONDS = 90.0
_LOG_LIVENESS_POLL_STEP_SECONDS = 5.0
# scripts/podman_start_llama.sh mounts the host repo at /work
# (``-v "$host_repo":/work:rw``), so the in-container fallback log path is
# exposed on the host at <host repo>/llama-server.log.
CONTAINER_MOUNT_POINT = "/work"
CONTAINER_FALLBACK_LOG_PATH = "/work/llama-server.log"


def _log_liveness_window_seconds(srv, window_seconds: float | None) -> float:
    """Resolve the bounded liveness window (argument > config > default)."""
    if window_seconds is not None:
        try:
            return max(0.0, float(window_seconds))
        except (TypeError, ValueError):
            pass
    try:
        server_cfg = (
            srv.config.get("server", {})
            if isinstance(srv.config, dict)
            else {}
        )
        return max(
            0.0,
            float(
                server_cfg.get(
                    "llama_log_liveness_window_seconds",
                    DEFAULT_LOG_LIVENESS_WINDOW_SECONDS,
                )
            ),
        )
    except Exception:
        return DEFAULT_LOG_LIVENESS_WINDOW_SECONDS


def _log_file_size(log_path: Path) -> int | None:
    """Current size of *log_path*, or None when absent/unreadable."""
    try:
        return log_path.stat().st_size
    except OSError:
        return None


async def _log_grew_within_window(log_path: Path, window_seconds: float) -> bool:
    """True when *log_path* grows within a bounded window.

    Captures the baseline size, then polls until the deadline (poll step
    capped so a long window still re-checks periodically and growth is
    noticed early). Success on growth alone — the direct-redirection design
    may open, write and close per line, so a live writer is not required.
    """
    baseline = _log_file_size(log_path)
    deadline = time.monotonic() + window_seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(remaining, _LOG_LIVENESS_POLL_STEP_SECONDS))
        current = _log_file_size(log_path)
        if current is not None and (baseline is None or current > baseline):
            return True
    current = _log_file_size(log_path)
    return current is not None and (baseline is None or current > baseline)


def _podman_readlink_container_fd1(container: str, pid: int) -> str | None:
    """``podman exec <container> readlink /proc/<pid>/fd/1`` — isolated so
    tests can mock ``subprocess.run``/``shutil.which``.

    Returns the fd/1 target when the call succeeds and names an absolute
    path, else None (podman missing, container not running, exec failure,
    timeout or a non-path answer).
    """
    podman = shutil.which("podman")
    if not podman:
        return None
    try:
        proc = subprocess.run(
            [podman, "exec", container, "readlink", f"/proc/{pid}/fd/1"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError, TypeError):
        return None
    if proc.returncode != 0:
        return None
    target = (proc.stdout or "").strip()
    return target if target.startswith("/") else None


def _container_backend_pids(srv, container: str) -> list[int]:
    """Candidate pids for the container backend's fd/1 resolution.

    The proxy's own process handle first (a fresh spawn), then the
    container init pid via ``podman inspect``. Inside a container's pid
    namespace these host pids may not resolve — the caller falls back to
    the repo-mount log path in that case.
    """
    pids: list[int] = []
    proc_pid = getattr(getattr(srv, "llama_process", None), "pid", None)
    if isinstance(proc_pid, int) and proc_pid > 0:
        pids.append(proc_pid)
    try:
        from proxy.backend_rss import container_init_pid

        init_pid = container_init_pid(container)
        if isinstance(init_pid, int) and init_pid > 0 and init_pid not in pids:
            pids.append(init_pid)
    except Exception:
        pass
    return pids


def _resolve_container_log_target(srv, container: str) -> tuple[str, int | None, bool]:
    """Resolve a container backend's real log output target.

    Returns ``(path, pid, resolved_via_podman)``: the in-container path the
    backend's fd/1 points at when ``podman exec ... readlink`` succeeds for
    any candidate pid, else the repo-mount fallback ``/work/llama-server.log``
    (which the host repo mount exposes at the project root). ``pid`` is the
    candidate that resolved (or None on the fallback).
    """
    for pid in _container_backend_pids(srv, container):
        target = _podman_readlink_container_fd1(container, pid)
        if target:
            return target, pid, True
    return CONTAINER_FALLBACK_LOG_PATH, None, False


def _container_host_watch_path(srv, resolved: str) -> Path | None:
    """Map an in-container log path to its host-visible counterpart.

    The container mounts the host repo at ``/work``
    (``scripts/podman_start_llama.sh``). The host repo is resolved from the
    ``server.llama_container_host_repo`` config key, then the
    ``LLAMA_HOST_REPO`` environment variable (the same contract the start
    script uses). None when neither is set or the resolved path is outside
    ``/work`` — the caller then watches the resolved path directly, which is
    not host-visible and reports unhealthy rather than silently passing.
    """
    host_repo = None
    try:
        server_cfg = (
            srv.config.get("server", {})
            if isinstance(srv.config, dict)
            else {}
        )
        host_repo = str(server_cfg.get("llama_container_host_repo") or "").strip()
    except Exception:
        pass
    if not host_repo:
        host_repo = str(os.environ.get("LLAMA_HOST_REPO") or "").strip()
    if not host_repo:
        return None
    prefix = CONTAINER_MOUNT_POINT + "/"
    if resolved.startswith(prefix):
        return Path(host_repo) / resolved[len(prefix):]
    if resolved == CONTAINER_MOUNT_POINT:
        return Path(host_repo)
    return None


def _set_llama_log_source_verdict(
    srv, *, unhealthy: bool, error: str = ""
) -> None:
    """Record the llama log source verdict for ``/health`` (best-effort)."""
    try:
        srv.llama_log_source_unhealthy = unhealthy
        srv.llama_log_source_error = error
    except Exception:
        pass


async def ensure_log_liveness(srv, window_seconds: float | None = None) -> None:
    """Prove the watched llama-server log is actually receiving fresh output.

    LP-0MW3EEBX5008YA82 (phase 5): a log that stops growing is a visible
    ERROR — one line naming the watched path, the resolved actual-writer
    path, the container name (when containerised) and the backend pid —
    plus the ``llama_log_source_unhealthy`` / ``llama_log_source_error``
    verdict surfaced by ``/health``. The condition is never allowed to
    degrade into the silent "no samples" report sections.

    Bounded by *window_seconds* (argument, else
    ``server.llama_log_liveness_window_seconds``, default 90 s): it never
    blocks longer than the window and never restarts llama-server (the warm
    prompt cache is deliberate). Success requires *growth* of the watched
    path within the window, or a live writable holder other than the proxy
    itself. When ``backend_rss.container_name(srv)`` is set, the backend's
    real output target is resolved via ``podman exec ... readlink
    /proc/<pid>/fd/1`` (falling back to the repo-mount ``/work/llama-server.log``)
    and watched instead of the unmounted host path.
    """
    window = _log_liveness_window_seconds(srv, window_seconds)

    container = None
    try:
        from proxy.backend_rss import container_name

        container = container_name(srv)
    except Exception:
        container = None

    if container:
        await _ensure_container_log_liveness(srv, container, window)
        return

    log_path = _resolve_llama_log_path(srv)
    grew = await _log_grew_within_window(log_path, window)
    if not grew:
        grew = _log_has_live_writer(log_path, exclude_pid=os.getpid())
    if grew:
        _set_llama_log_source_verdict(srv, unhealthy=False)
        return

    actual = _resolve_live_backend_log_path(srv)
    error = (
        f"llama log source unhealthy: watched log {log_path} showed no "
        f"growth within the {window:g}s liveness window and no live writer "
        f"holds it; the backend's output is actually going to "
        f"{actual or 'an unresolved target'} — parse reports from the "
        f"watched path would be missing or stale"
    )
    _set_llama_log_source_verdict(srv, unhealthy=True, error=error)
    try:
        srv.logger.error("%s", error)
    except Exception:
        pass


async def _ensure_container_log_liveness(
    srv, container: str, window: float
) -> None:
    """Container-aware branch of :func:`ensure_log_liveness`.

    Watches the resolved in-container target (mapped to its host-visible
    counterpart when the ``/work`` mount source is known) instead of the
    unmounted host path. On failure the verdict names the container, the
    backend pid and the resolved actual-writer path — never the unmounted
    host path, which is not the log source.
    """
    resolved, pid, via_podman = _resolve_container_log_target(srv, container)
    watch_path = _container_host_watch_path(srv, resolved) or Path(resolved)

    grew = await _log_grew_within_window(watch_path, window)
    if not grew:
        grew = _log_has_live_writer(watch_path, exclude_pid=os.getpid())
    if grew:
        _set_llama_log_source_verdict(srv, unhealthy=False)
        return

    resolution_detail = (
        f"resolved via podman exec readlink /proc/{pid}/fd/1"
        if via_podman
        else "repo-mount fallback; podman exec readlink resolution failed"
    )
    error = (
        f"llama log source unhealthy: llama-server runs in container "
        f"'{container}' (backend pid {pid if pid is not None else 'unknown'}); "
        f"its log output goes to {resolved} ({resolution_detail}); the "
        f"watched path {watch_path} showed no growth within the {window:g}s "
        f"liveness window — the in-container path is watched instead of the "
        f"unmounted host path"
    )
    _set_llama_log_source_verdict(srv, unhealthy=True, error=error)
    try:
        srv.logger.error("%s", error)
    except Exception:
        pass


def _note_model_loaded_cold_start() -> None:
    """Arm the cold-start window after a model load/switch (LP-0MUCEFCAT005NFNN).

    Best-effort: a failure here must never break model loading.
    """
    try:
        cold_start.note_model_loaded()
    except Exception:
        pass


def _forget_switched_model_measurements(
    requested_model: str | None,
    target_model: str | None,
    *,
    backend_restarted: bool = False,
) -> None:
    """Forget measured-prefill entries a model switch makes stale.

    LP-0MVT2QFAP0082BKR (AC model switch): a switch between local models tears
    down the departing model's slot pool, so any measurement captured against
    it describes prefixes that no longer exist. The store is keyed by
    ``(model, session)`` so an admission only ever reads the request's own
    model; keeping only the target model's names closes the switch-back case
    (A → B → A) as well, where the key would otherwise match again.

    Both the requested (client-facing) name and the resolved llama name are
    kept, because the store key is the name the *dispatch* used: the llama name
    in router mode, the requested alias (e.g. ``code``) in single-model mode.

    *backend_restarted* is the ``llama-server process died`` case: the restart
    discards **every** slot, including the target model's, so nothing may be
    kept.

    Best-effort and behaviour-neutral: clearing never raises and never changes
    a residency decision — it only stops a stale ratio being reported.
    """
    try:
        from proxy.measured_prefill import (
            clear_measured_prefill_for_other_models,
            reset_measured_prefill,
        )

        if backend_restarted:
            reset_measured_prefill()
            try:
                from proxy.provider import reset_divergence_feedback

                reset_divergence_feedback()
            except Exception:
                pass
            return
        clear_measured_prefill_for_other_models(requested_model, target_model)
        # LP-0MW81DS4W008DKDV AC3 (model switch): a divergence correction is
        # only meaningful while the model whose slots measured it is loaded, so
        # it is forgotten by the same keep-only-the-target rule.
        try:
            from proxy.provider import clear_divergence_feedback_for_other_models

            clear_divergence_feedback_for_other_models(requested_model, target_model)
        except Exception:
            pass
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Lazy server import — avoids circular imports when server.py imports us
# ---------------------------------------------------------------------------
def _srv():
    import proxy.server as _m
    return _m


# ===================================================================
# Backward-compatibility re-exports
#   The functions below were extracted to backend_health.py.  These
#   re-exports keep existing import chains (server.py, router.py) and
#   test monkey-patches on server.* working without modification.
# ===================================================================
from .backend_health import (  # noqa: E402, F401
    _attempt_router_self_heal,
    _attempt_tts_self_heal,
    _backend_recovery_snapshot,
    _backend_watchdog_loop,
    _get_tts_self_heal_max_attempts,
    _get_tts_watchdog_interval,
    _is_self_healing_active,
    _prune_recovery_attempts,
    _self_heal_retry_after_seconds,
    _self_healing_response,
    _tts_recovery_snapshot,
    _tts_watchdog_loop,
    _worker_process_unhealthy,
)

# ===================================================================
# Model loading and lifecycle orchestration helpers
# (extracted from monolithic server.py)
# ===================================================================

def _inc_model_switch_refcount() -> None:
    """Increment the global model_switch_refcount in a thread-safe way."""
    srv = _srv()
    try:
       with srv.model_switch_refcount_lock:
           srv.model_switch_refcount += 1
    except Exception:
       # Best-effort: swallow errors so status reporting never raises
       pass



def _dec_model_switch_refcount() -> None:
    """Decrement the global model_switch_refcount (never below zero)."""
    srv = _srv()
    try:
       with srv.model_switch_refcount_lock:
           srv.model_switch_refcount = max(0, srv.model_switch_refcount - 1)
    except Exception:
        pass


def schedule_background_load(model_name: str) -> bool:
    srv = _srv()
    """Schedule model load in background if not already running.

    Returns True if a background load was started, False if one is already in progress.
    """
    if not model_name:
       return False
    if srv.background_loads.get(model_name):
       return False

    srv.background_loads[model_name] = True

    # Increment the global refcount so status checks observe switching even
    # when the background worker runs in another thread/event loop.
    try:
       srv._inc_model_switch_refcount()
    except Exception:
       pass

    async def _bg():

       try:
           srv.logger.info(f"Background model load started: {model_name}")
           ok = await srv.ensure_model_loaded(model_name)
           if ok:
               srv.logger.info(f"Background model load succeeded: {model_name}")
           else:
               srv.logger.error(f"Background model load failed: {model_name}")
       except Exception:
           srv.logger.exception(f"Exception during background model load for {model_name}")
       finally:
           # Decrement the refcount when done so status reflects completion.
           try:
               srv._dec_model_switch_refcount()
           except Exception:
               pass
           srv.background_loads.pop(model_name, None)

    try:
       loop = asyncio.get_running_loop()
       loop.create_task(_bg())
    except RuntimeError:
       # No running loop; spawn a new thread to run background load
       def _run_sync():
           asyncio.run(_bg())
       t = threading.Thread(target=_run_sync, daemon=True)
       t.start()

    return True


# Functions extracted to handlers.py:
#   extract_progress_data, poll_slots_for_model, start_slot_polling, format_progress
# The module-level state they reference remains here.
from .handlers import (  # noqa: E402, F401
    extract_progress_data,
    format_progress,
    poll_slots_for_model,
    start_slot_polling,
)

# Polling state for /slots API (model -> latest data)
slot_polling_state: dict = {}
# Internal record of active polling tasks (model -> asyncio.Task)
_slot_polling_tasks: dict = {}

# Request counting
request_counts: dict = {}
counts_lock = asyncio.Lock()
counts_filename = "request_counts.json"
# Dirty flags and persist tasks
counts_dirty = False
counts_persist_task: asyncio.Task | None = None
periodic_broadcast_task: asyncio.Task | None = None

# Active local queries counter
active_queries: int = 0
active_queries_lock = asyncio.Lock()

# Backend resilience/observability signals
# Session restore observability




def _model_loading_response(requested_model: str | None, target_model: str, scheduled: bool, endpoint: str) -> JSONResponse:
    """Build a consistent JSON 503 payload when a model is loading."""
    srv = _srv()
    retry_after = int(srv.config.get("server", {}).get("model_loading_retry_after", 30) or 30)
    payload = {
       "error": {
           "type": "model_loading",
           "code": "model_loading",
           "message": f"Model {target_model} is loading, retry shortly"
       },
       "status": 503,
       "requested_model": requested_model,
       "target_model": target_model,
       "scheduled": bool(scheduled),
       "current_model": srv.current_model,
       "llama_server_running": srv.llama_process is not None and srv.llama_process.poll() is None,
       "retry_after": retry_after,
       "endpoint": endpoint,
    }
    return JSONResponse(
       status_code=503,
       content=payload,
       headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
    )






def _is_retryable_backend_exception(exc: Exception) -> bool:
    """Return True when an exception is a retryable backend transport failure."""
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.ReadTimeout, httpx.TimeoutException))



def _compute_retry_delay(attempt: int, base_delay: float, max_delay: float, jitter_ratio: float) -> float:
    """Compute bounded exponential backoff with jitter."""
    base = max(0.0, float(base_delay)) * (2 ** max(0, attempt - 1))
    delay = min(base, max(0.0, float(max_delay)))
    if jitter_ratio > 0 and delay > 0:
       jitter = delay * min(max(float(jitter_ratio), 0.0), 1.0)
       delay += jitter * (2 * (os.urandom(1)[0] / 255.0) - 1.0)
       delay = max(0.0, min(delay, max(0.0, float(max_delay))))
    return delay



def _count_item_chars(item: Any) -> int:
    """Count text characters in a single content item.

    Handles:
      - Plain string content
      - Array content with text parts ("text" or "input_text" types)
      - function_call items (count arguments)
      - function_call_output items (count output)
    """
    if not isinstance(item, dict):
       return 0
    # Check for Responses API item types (function_call / function_call_output)
    item_type = item.get("type", "")
    if item_type == "function_call":
       args = item.get("arguments", "")
       return len(str(args)) if args else 0
    if item_type == "function_call_output":
       output = item.get("output", "")
       return len(str(output)) if output else 0
    # Regular message: check content field
    content = item.get("content", "")
    if isinstance(content, str):
       return len(content)
    if isinstance(content, list):
       # Array content: extract text from input_text / text parts
       total = 0
       for part in content:
           if isinstance(part, dict):
               if "text" in part:
                   total += len(str(part["text"]))
               # Other part types (input_image, input_file, etc.) contribute 0
       return total
    return 0


def _estimate_prompt_tokens(body_json: dict) -> int:
    """Estimate prompt token count from request body.

    Handles both chat-completions (messages) and Responses API (input) formats.
    Uses a heuristic of ~4 bytes per token for UTF-8 text.
    """
    if not isinstance(body_json, dict):
       return 0
    total_chars = 0
    has_items = False
    # Chat-completions format: messages array
    for msg in body_json.get("messages", []):
       has_items = True
       total_chars += _count_item_chars(msg)
    # Responses API format: input array
    for item in body_json.get("input", []):
       has_items = True
       total_chars += _count_item_chars(item)
    return max(1, total_chars // 4) if has_items else 0



def _compute_adaptive_timeout(
    body_json: dict,
    base_timeout: float,
    per_token_timeout: float,
    max_timeout: float,
) -> float:
    """Compute adaptive timeout based on prompt size.

    Timeout = min(base_timeout + per_token_timeout * estimated_tokens, max_timeout)

    This allows larger prompts to have longer timeouts while keeping
    a reasonable upper bound.
    """
    estimated_tokens = _estimate_prompt_tokens(body_json)
    adaptive = base_timeout + (per_token_timeout * estimated_tokens)
    return min(adaptive, max_timeout)



async def _call_with_backend_retries(call_factory, path: str, stream: bool = False):
    """Execute backend call with bounded retries on connect/read failures."""
    srv = _srv()
    server_cfg = srv.config.get("server", {})
    max_attempts = int(server_cfg.get("backend_retry_attempts", 3) or 3)
    base_delay = float(server_cfg.get("backend_retry_base_delay_seconds", 0.25) or 0.25)
    max_delay = float(server_cfg.get("backend_retry_max_delay_seconds", 2.0) or 2.0)
    jitter_ratio = float(server_cfg.get("backend_retry_jitter_ratio", 0.25) or 0.25)

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            result = await call_factory()
            # A served dispatch proves the backend is reachable again: release
            # any pre-dispatch routing skip (LP-0MW42T6IJ006EQA3 AC3).
            _clear_local_backend_unreachable()
            return result
        except Exception as exc:
            last_exc = exc
            # Fail fast on a deterministic connection-refused backend
            # (LP-0MW42T6IJ006EQA3 AC1): nothing in the backoff horizon can
            # fix a refused connect, so retrying only burns ~28 s/request.
            if _is_connection_refused(exc):
                _record_connection_refused_fail_fast(path, stream, attempt, max_attempts, exc)
            if not srv._is_retryable_backend_exception(exc) or attempt >= max_attempts:
               srv._record_backend_signal(srv._classify_backend_exception(exc))
               try:
                   srv.backend_ready = False
               except Exception:
                   pass
               raise

            signal_name = srv._classify_backend_exception(exc)
            srv._record_backend_signal(signal_name)
            delay = srv._compute_retry_delay(attempt, base_delay, max_delay, jitter_ratio)
            srv.logger.warning(
                "backend_retry path=%s stream=%s attempt=%s/%s delay=%.3fs signal=%s error=%s",
                path,
                stream,
                attempt,
                max_attempts,
                delay,
                signal_name,
                type(exc).__name__,
            )
            await asyncio.sleep(delay)

    if last_exc is not None:
       raise last_exc
    raise RuntimeError("backend retry loop exhausted without exception")






async def _probe_backend_reachable(llama_port: int) -> bool:
    """Actively probe backend reachability so /health reflects real connectivity.

    In router mode the probe paths are ``/models`` and ``/health`` only: the
    router serialises ``GET /slots?model=...`` behind the busy child's
    generation loop and answers it with HTTP 500 when a giant prefill cancels
    the proxied poll (LP-0MVP7525P008RXMF). Because ``/health`` calls this
    probe on every request, a ``/slots`` probe path logged a router-responder
    ``/slots`` 500 per health check — 1,171 of them in the measured 48 h
    window — and could hold ``/health`` for up to the probe timeout while the
    query queued behind the child (LP-0MVVCXUDZ007XID0).

    ``/models`` and ``/health`` answer reachability from the router without
    touching the child, and the removed ``/slots`` path could not change the
    verdict anyway: a 5xx fell through to the next path, while any 2xx-4xx
    returned True. The probe therefore stays cheap — no child-port log
    discovery, no router-proxied slot query.
    """
    srv = _srv()
    if llama_port <= 0:
       return False
    server_cfg = srv.config.get("server", {}) if isinstance(srv.config, dict) else {}
    router_mode = bool(server_cfg.get("llama_router_mode", False))
    timeout_seconds = float(server_cfg.get("llama_backend_probe_timeout_seconds", 2.0) or 2.0)
    probe_paths: list[str] = []
    if router_mode:
       # No ``/slots`` here — see the docstring (LP-0MVVCXUDZ007XID0 AC1).
       probe_paths.extend(["/models", "/health"])
    else:
       probe_paths.append("/health")
    client = srv._http_client if srv._http_client else httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
    reachable = False
    try:
       for probe_path in probe_paths:
           try:
               url = f"http://localhost:{llama_port}{probe_path}"
               response = await client.get(url, timeout=timeout_seconds)
               status_code = int(getattr(response, "status_code", 0) or 0)
               if 200 <= status_code < 500:
                   reachable = True
                   break
           except Exception:
               continue
       return reachable
    finally:
       # LP-0MWCOMI160011F6C AC1/AC2: publish the probe result as reachability
       # evidence for the pre-dispatch routing gate. The gate no longer treats
       # a stale slots snapshot alone as unreachability, so it needs a recent
       # measured verdict — the ``/health`` poll (the only frequent probe) is
       # exactly that evidence source. Best-effort: a recorder fault must
       # never break the probe.
       try:
           from proxy.observability import record_local_backend_reachability

           record_local_backend_reachability(reachable)
       except Exception:
           pass
       if not srv._http_client:
           try:
               await client.aclose()
           except Exception:
               pass



def lookup_model_config(models: dict, model_name: str | None) -> dict | None:
    """
    Look up a model configuration by name or alias within an explicit
    ``models`` dict (no server state required).

    Supports wildcard patterns in aliases using fnmatch syntax:
    - '*' matches any sequence of characters
    - '?' matches any single character
    - '[seq]' matches any character in seq
    - '[!seq]' matches any character not in seq

    Examples:
    - 'gpt*' matches 'gpt-4', 'gpt-4-turbo', 'gpt-3.5-turbo'
    - 'claude-3-*' matches 'claude-3-opus', 'claude-3-sonnet'
    """
    if model_name is None:
       return None

    # Direct match
    if model_name in models:
       return models[model_name]

    model_name_lower = model_name.lower()

    # Check exact aliases first (higher priority)
    for name, model_cfg in models.items():
       aliases = model_cfg.get("aliases", [])
       for alias in aliases:
           alias_lower = alias.lower()
           # Skip wildcard patterns in first pass
           if '*' in alias or '?' in alias or '[' in alias:
               continue
           if model_name_lower == alias_lower:
               return model_cfg

    # Check wildcard patterns
    for name, model_cfg in models.items():
       aliases = model_cfg.get("aliases", [])
       for alias in aliases:
           alias_lower = alias.lower()
           # Only process wildcard patterns
           if '*' in alias or '?' in alias or '[' in alias:
               if fnmatch(model_name_lower, alias_lower):
                   return model_cfg

    return None


def get_model_config(model_name: str | None) -> dict | None:
    """
    Get model configuration by name or alias from the active server config.

    Supports wildcard patterns in aliases using fnmatch syntax:
    - '*' matches any sequence of characters
    - '?' matches any single character
    - '[seq]' matches any character in seq
    - '[!seq]' matches any character not in seq

    Examples:
    - 'gpt*' matches 'gpt-4', 'gpt-4-turbo', 'gpt-3.5-turbo'
    - 'claude-3-*' matches 'claude-3-opus', 'claude-3-sonnet'
    """
    srv = _srv()
    models = srv.config.get("models", {})
    return lookup_model_config(models, model_name)



def _should_force_full_prompt(model_cfg: dict | None) -> bool:
    if not isinstance(model_cfg, dict):
       return False
    return bool(model_cfg.get("force_full_prompt") or model_cfg.get("disable_delta"))



def get_local_model_name(model_name: str | None) -> str | None:
    """Get the llama model name for a given model.

    Supports both the legacy top-level ``type: local`` + ``llama_model`` and the
    new ``providers`` list schema where a local provider contains ``type: local``
    and ``llama_model``.
    """
    srv = _srv()
    model_cfg = srv.get_model_config(model_name)
    if not model_cfg:
       return None

    # First, prefer an explicit top-level llama_model (backwards compat)
    llama_model = model_cfg.get("llama_model")

    # If not present, inspect providers list for a local provider
    if not llama_model:
       providers = model_cfg.get("providers") or []
       if isinstance(providers, list):
           for p in providers:
               if isinstance(p, dict) and p.get("type") == "local" and p.get("llama_model"):
                   llama_model = p.get("llama_model")
                   break

    # If still not found, fall back to legacy type field where appropriate
    if not llama_model and model_cfg.get("type") == "local":
       llama_model = model_cfg.get("llama_model")

    if not isinstance(llama_model, str) or not llama_model:
       # Not a local model or missing config
       return None

    return llama_model



def _resolve_slot_model_name(
    requested_model: str | None,
    current_model: str | None,
    server_config: dict,
) -> str | None:
    """Resolve the llama model name used for slot endpoints in router mode."""
    srv = _srv()
    candidate = requested_model or current_model
    if not candidate:
       return None
    if server_config.get("llama_router_mode", False):
       try:
           return srv.get_local_model_name(candidate) or candidate
       except HTTPException:
           return candidate
    return candidate


def sanctioned_local_model_ids(config: dict | None) -> set[str]:
    """Return the sanctioned local model ids declared in *config*.

    A sanctioned id is a ``llama_model`` on a ``models:`` section (top-level or
    a ``type: local`` provider) plus the summarizer model. The set is empty when
    the config carries no ``models:`` section (minimal/test configs); callers
    treat an empty set as "allow-list unknown" and fail open.

    This allow-list is what the router is permitted to serve locally. It matters
    because the router runs ``--models-autoload``: forwarding an arbitrary
    literal model name would autoload any ``models.ini`` preset (a stray request
    naming ``Qwen3-Coder-Next`` autoloaded a second 35B model and exhausted RAM
    - LP-0MXF2VNIM008ACMI).
    """
    cfg = config if isinstance(config, dict) else {}
    ids: set[str] = set()
    models = cfg.get("models")
    if isinstance(models, dict):
        for section in models.values():
            if not isinstance(section, dict):
                continue
            name = section.get("llama_model")
            if isinstance(name, str) and name:
                ids.add(name)
            for provider in section.get("providers") or []:
                if not isinstance(provider, dict):
                    continue
                if provider.get("type") != "local":
                    continue
                name = provider.get("llama_model")
                if isinstance(name, str) and name:
                    ids.add(name)
    server = cfg.get("server")
    if isinstance(server, dict):
        summarizer = server.get("summarizer_model")
        if isinstance(summarizer, dict):
            name = summarizer.get("llama_model")
            if isinstance(name, str) and name:
                ids.add(name)
    return ids


def is_sanctioned_local_model(
    config: dict | None,
    model_name: str | None,
    current_model: str | None = None,
) -> bool:
    """True when *model_name* is a configured local model (or the loaded one).

    Fail-open: when the config declares no local ``models:`` at all the
    allow-list is unknown, so nothing is refused (this keeps minimal/test
    configs and pre-``models:`` layouts byte-compatible). The currently loaded
    ``current_model`` is always allowed because it is, by definition, already
    resident.
    """
    if not model_name:
        return True
    allowed = sanctioned_local_model_ids(config)
    if not allowed:
        return True
    if model_name in allowed:
        return True
    if current_model and model_name == current_model:
        return True
    return False


async def wait_for_llama_server(timeout: int = 300) -> bool:
    """Wait for llama-server to be ready."""
    srv = _srv()
    server_config = srv.config.get("server", {})
    llama_port = server_config.get("llama_server_port", 8080)
    health_url = f"http://localhost:{llama_port}/health"

    start_time = time.time()
    client = srv._http_client if srv._http_client else httpx.AsyncClient(timeout=httpx.Timeout(5.0))
    try:
       while time.time() - start_time < timeout:
           # Check if llama process died
           if srv.llama_process is not None and srv.llama_process.poll() is not None:
               death = decode_returncode(srv.llama_process.returncode)
               srv.logger.error(
                   "llama-server died during startup: %s", death.describe()
               )
               return False

           try:
               response = await client.get(health_url, timeout=5)
               if response.status_code == 200:
                   srv.logger.info("llama-server is ready")
                   return True
           except asyncio.CancelledError:
               srv.logger.info("Wait for llama-server cancelled")
               raise
           except Exception:
               pass
           try:
               await asyncio.sleep(2)
           except asyncio.CancelledError:
               srv.logger.info("Wait for llama-server cancelled")
               raise
    finally:
       if not srv._http_client:
           try:
               await client.aclose()
           except Exception:
               pass

    srv.logger.error(f"llama-server failed to start within {timeout} seconds")
    return False



async def router_load_model(model_name: str) -> bool:
    """Request router-mode llama-server to load a model."""
    srv = _srv()
    server_config = srv.config.get("server", {})
    llama_port = server_config.get("llama_server_port", 8080)
    url = f"http://localhost:{llama_port}/models/load"
    payload = {"model": model_name}

    client = srv._http_client if srv._http_client else httpx.AsyncClient(timeout=httpx.Timeout(30.0))
    try:
       try:
           response = await client.post(url, json=payload, timeout=30)
           if response.status_code != 200:
               body = response.text
               body_l = (body or "").lower()
               if response.status_code == 400 and ("already loaded" in body_l or "already running" in body_l):
                   srv.logger.info(f"Router model already loaded: {model_name}")
                   # update last-used timestamp when model already loaded/running
                   try:
                       srv.model_last_used[model_name] = datetime.utcnow().isoformat()
                   except Exception:
                       pass
                   return True
               srv.logger.error(f"Router load failed for {model_name}: {response.status_code} {body}")
               return False
           # Update last-used timestamp on successful load
           try:
               srv.model_last_used[model_name] = datetime.utcnow().isoformat()
           except Exception:
               pass
           try:
               metrics.record_model_loaded(model_name)
           except Exception:
               pass
           return True
       except Exception as e:
           srv.logger.error(f"Router load failed for {model_name}: {e}")
           return False
    finally:
       if not srv._http_client:
           try:
               await client.aclose()
           except Exception:
               pass



async def router_list_models() -> dict | None:
    """List models from router-mode llama-server."""
    srv = _srv()
    server_config = srv.config.get("server", {})
    llama_port = server_config.get("llama_server_port", 8080)
    url = f"http://localhost:{llama_port}/models"

    client = srv._http_client if srv._http_client else httpx.AsyncClient(timeout=5.0)
    try:
       response = await client.get(url, timeout=5.0)
       if response.status_code != 200:
           srv.logger.warning(f"Router list models failed: {response.status_code} {response.text}")
           return None
       return response.json()
    except Exception as e:
       srv.logger.warning(f"Router list models failed: {e}")
       return None
    finally:
       if not srv._http_client:
           try:
               await client.aclose()
           except Exception:
               pass



def _extract_router_model_ids(router_models: dict | None) -> list[str]:
    if not isinstance(router_models, dict):
       return []
    models_payload = router_models.get("data") or router_models.get("models") or []
    if isinstance(models_payload, list):
       return [str(m.get("id")) for m in models_payload if isinstance(m, dict) and m.get("id")]
    return []



#: ``status.value`` strings a router/llama-server build uses for a model
#: that is resident and ready to serve.
_LOADED_STATUS_VALUES = {"loaded", "ready", "running", "active"}

#: ``status.value`` strings that positively mean "not ready to serve".
_UNLOADED_STATUS_VALUES = {"loading", "unloaded", "error", "failed"}


def _model_entry_is_loaded(entry: dict) -> bool:
    """Whether one ``/models`` entry describes a loaded, ready model.

    The single source of truth for "is this model loaded" readiness, shared by
    :func:`router_is_model_loaded` (async) and the synchronous loaded-set
    snapshot in :mod:`proxy.router_helpers` (LP-0MVWBX2YT001OEYE), so the two
    views cannot disagree.

    Different llama-server/router builds expose readiness with varying
    schemas. Model **presence with no explicit status** is treated as loaded to
    avoid false negatives that can pin ``srv.background_loads`` and keep
    returning ``scheduled=False`` + 503. An unrecognised status shape/value is
    likewise treated as loaded (presence wins over an unknown vocabulary).
    """
    status = entry.get("status")
    if status is None:
        return True

    if isinstance(status, dict):
        value = str(status.get("value", "")).strip().lower()
    elif isinstance(status, str):
        value = status.strip().lower()
    else:
        # Presence with unrecognized status shape/value: consider loaded.
        return True

    if value in _LOADED_STATUS_VALUES:
        return True
    if value in _UNLOADED_STATUS_VALUES:
        return False
    # Unknown status value: fall back to presence as loaded.
    return True


async def router_is_model_loaded(model_name: str) -> bool:
    srv = _srv()
    router_models = await srv.router_list_models()
    if not isinstance(router_models, dict):
       return False
    models_payload = router_models.get("data") or router_models.get("models") or []
    if not isinstance(models_payload, list):
       return False

    for m in models_payload:
       if not (isinstance(m, dict) and m.get("id") == model_name):
           continue

       return _model_entry_is_loaded(m)

    return False



async def router_wait_for_model(model_name: str, timeout: int = 300, interval: float = 2.0) -> bool:
    srv = _srv()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
       if await srv.router_is_model_loaded(model_name):
           return True
       await asyncio.sleep(interval)
    return False



async def router_preload_models(model_names: list[str]) -> bool:
    """Preload a list of models in router mode."""
    srv = _srv()
    for model_name in model_names:
       if not await srv.router_load_model(model_name):
           return False
    return True


# ---------------------------------------------------------------------------
# Log watcher — monitors llama-server logs for unload_lru eviction events
# ---------------------------------------------------------------------------


def _parse_unload_lru(line):
    """Check if a log line contains an unload_lru event.

    Returns True if the line contains 'unload_lru', None otherwise.
    Handles both str and bytes inputs gracefully.
    """
    if not isinstance(line, str):
        try:
            line = str(line)
        except Exception:
            return None
    if not line:
        return None
    if "unload_lru" in line.lower():
        return True
    return None


class _UnloadLruTracker:
    """Tracks unload_lru events within a configurable rolling time window.

    Attributes:
        window_minutes: Rolling window duration (minutes).
        threshold: Number of events that triggers an alert.
        alerted: Whether the threshold has been breached since last reset.
    """

    def __init__(self, window_minutes: int = 5, threshold: int = 3):
        self.window_minutes = window_minutes
        self.threshold = threshold
        self._events: list[datetime] = []
        self.alerted = False

    def record(self):
        """Record an unload_lru event at the current time."""
        self._events.append(datetime.now())
        self.prune()

    def prune(self):
        """Remove events outside the rolling window."""
        cutoff = datetime.now() - timedelta(minutes=self.window_minutes)
        self._events = [e for e in self._events if e >= cutoff]

    def count(self) -> int:
        """Return the number of events in the current window."""
        self.prune()
        return len(self._events)


def _check_unload_lru_threshold(tracker: _UnloadLruTracker) -> bool:
    """Check if the tracker's event count has reached the threshold.

    Returns True if threshold is met or exceeded, False otherwise.
    Sets tracker.alerted = True when triggered.
    """
    if tracker.count() >= tracker.threshold and not tracker.alerted:
        tracker.alerted = True
        return True
    return False


# ---------------------------------------------------------------------------
# Process group helpers — ensure child processes are killed on restart
# ---------------------------------------------------------------------------


def _kill_process_group(
    proc,
    logger,
    sigterm_timeout: int = 5,
    sigkill_wait: int = 2,
    forbidden_pids: list[int] | None = None,
) -> bool:
    """Kill a process and all its children by sending SIGTERM to its process group.

    Uses ``os.killpg()`` to signal the entire process group (PID is used as PGID
    when ``start_new_session=True`` was used on spawn). Falls back to
    ``proc.terminate()`` / ``proc.kill()`` if process-group signalling is
    unavailable or fails.

    Args:
        proc: A ``subprocess.Popen`` instance (or ``None``).
        logger: Logger for diagnostic messages.
        sigterm_timeout: Seconds to wait after SIGTERM before sending SIGKILL.
        sigkill_wait: Seconds to wait after SIGKILL before giving up.
        forbidden_pids: Optional list of pids that must NOT be members of the
            target process group (LP-0MW3K7YO1005C41X). The other GPU backend's
            tree is passed here by the stop paths; when any live forbidden pid
            resolves to the same PGID as the target, the kill is REFUSED
            (returns False) so a fault in one backend cannot cascade into the
            other. Fail-closed only on positive evidence of sharing — a
            forbidden pid whose PGID cannot be resolved is skipped.

    Returns:
        ``True`` if the process was successfully stopped (or was already gone),
        ``False`` if ``proc`` was ``None`` or the kill was refused by the
        isolation guard.
    """
    if proc is None:
        return False

    pid = getattr(proc, "pid", None)
    if pid is None:
        return False

    # Signal-safety guard (LP-0MS9LJIAE008Q3AK): os.killpg(pgid, sig)
    # NEGATES the pgid, so os.killpg(1, ...) issues the syscall kill(-1, ...)
    # which broadcasts to EVERY process the caller can signal. A fake/mock
    # llama_process with pid=1 (left in module state by test fixtures) caused
    # a full pytest run to SIGTERM the entire proxy stack. Never signal
    # pgid 0 (caller's own group) or pgid 1 (broadcast via negation), and
    # never pass a non-int pid to os.killpg.
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return False

    # Check if already dead
    if proc.poll() is not None:
        return True

    # GPU-backend isolation guard (LP-0MW3K7YO1005C41X): refuse the kill when
    # a forbidden pid (the other GPU backend's tree) is a member of the target
    # process group. A cross-backend kill is exactly how a fault in one backend
    # would take down the other, and with ``start_new_session=True`` spawns the
    # two groups are disjoint by construction — this is the fail-closed backstop
    # for that invariant.
    if forbidden_pids:
        try:
            target_pgid = os.getpgid(pid)
        except (ProcessLookupError, OSError):
            target_pgid = None
        if target_pgid is not None:
            for fpid in forbidden_pids:
                if not isinstance(fpid, int) or isinstance(fpid, bool) or fpid <= 1:
                    continue
                try:
                    f_pgid = os.getpgid(fpid)
                except (ProcessLookupError, OSError):
                    continue
                if f_pgid == target_pgid:
                    logger.error(
                        "REFUSING to kill process group %s of PID %s: forbidden "
                        "pid %s (the other GPU backend) is a member of it — a "
                        "cross-backend kill would let one backend's fault take "
                        "down both (LP-0MW3K7YO1005C41X). The isolation guard "
                        "fails closed; investigate why the process groups "
                        "collapsed before stopping either backend.",
                        target_pgid,
                        pid,
                        fpid,
                    )
                    return False

    try:
        # Try process-group signalling first (handles child processes)
        logger.info(f"Killing process group for PID {pid}")
        os.killpg(pid, signal.SIGTERM)
        try:
            proc.wait(timeout=sigterm_timeout)
            return True
        except subprocess.TimeoutExpired:
            logger.warning(f"Process group PID {pid} did not die after SIGTERM, sending SIGKILL")
            try:
                os.killpg(pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                proc.wait(timeout=sigkill_wait)
            except subprocess.TimeoutExpired:
                logger.error(f"Process group PID {pid} did not die after SIGKILL")
            return True
    except (ProcessLookupError, OSError):
        # Process group not found or not supported — fall back to process-level kill
        logger.warning(f"killpg not available for PID {pid}, falling back to process terminate")
        try:
            proc.terminate()
            try:
                proc.wait(timeout=sigterm_timeout)
                return True
            except subprocess.TimeoutExpired:
                logger.warning(f"Process PID {pid} did not terminate, killing")
                proc.kill()
                try:
                    proc.wait(timeout=sigkill_wait)
                except subprocess.TimeoutExpired:
                    pass
                return True
        except Exception:
            logger.exception(f"Failed to kill process PID {pid}")
            return True
    except Exception:
        logger.exception(f"Unexpected error killing process group for PID {pid}")
        # Best-effort: try process-level kill as last resort
        try:
            proc.kill()
        except Exception:
            pass
        return True


def _wait_for_port_release(port: int, timeout: float = 10.0, interval: float = 0.5) -> bool:
    """Poll a TCP port until it is released (no longer accepting connections).

    Attempts a TCP connect to ``localhost:<port>`` at the given interval until
    the connection is refused (ECONNREFUSED), indicating the port is free.

    Other non-zero connect_ex results (e.g., EAGAIN when the accept queue is
    full) are treated as "still in use" and cause a retry.

    Args:
        port: TCP port number to check.
        timeout: Maximum seconds to wait before returning False.
        interval: Seconds between checks.

    Returns:
        ``True`` if the port became free within the timeout, ``False`` otherwise.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(interval)
        try:
            result = sock.connect_ex(("127.0.0.1", port))
            if result == errno.ECONNREFUSED:
                # Connection refused — port is free
                return True
            if result != 0:
                # Non-ECONNREFUSED error (e.g., EAGAIN) — port is still busy,
                # the accept queue is just full. Retry.
                time.sleep(interval / 2)
                continue
        finally:
            sock.close()
        time.sleep(interval)
    return False


# ---------------------------------------------------------------------------
# Spawn helper — extracted from start_llama_server() for testability
# ---------------------------------------------------------------------------

def spawn_and_capture(
    cmd: list[str],
    env: dict,
    log_file,
    logger: logging.Logger,
    model_name: str = "unknown",
    on_spawn=None,
) -> tuple:
    """Start a subprocess and capture immediate stderr/stdout if it exits quickly.

    LP-0MVECX47Z004LJAQ: when a real log file is available, llama-server's
    stdout/stderr are redirected DIRECTLY into that file (no proxy-owned pipe +)
    reader thread). The write fd is held by the backend process itself, so a
    proxy-only restart that ADOPTS the running backend keeps llama-server.log
    flowing — nothing in the relay dies with the old proxy and nothing needs
    re-attaching on adoption.

    The pipe + ``_stream_output`` reader-thread path is retained only when no
    log file exists (``DEVNULL``/``None`` — e.g. logging disabled), where there
    is no durable sink to protect.

    Args:
        cmd: Command list to execute.
        env: Environment variables.
        log_file: Log destination for streaming output. A real file object is
            passed straight to the child as its stdout/stderr; ``DEVNULL``/
            ``None`` falls back to the legacy pipe relay.
        logger: Logger instance.
        model_name: Short model name for progress display (e.g. "Qwen", "mxbai-embed").
        on_spawn: Optional ``callable(proc)`` invoked immediately after
            ``Popen`` succeeds, **before** the quick-exit probe below. A start
            script forks the real backend within milliseconds and the kernel
            copies ``oom_score_adj`` at fork time, so the OOM ranking has to be
            written here rather than after the probe returns
            (LP-0MW3K7XJ30027RV6). Best-effort: a failure is logged, never raised.

    Returns a tuple (Popen|None, captured_output_str|None).
    """
    direct_to_file = log_file not in (None, subprocess.DEVNULL)
    try:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_file if direct_to_file else subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except FileNotFoundError as e:
        logger.warning(f"Command not found when starting llama-server: {cmd[0]}: {e}")
        return None, f"Command not found: {cmd[0]}: {e}"
    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Failed to spawn command {cmd}: {e}\n{tb}")
        return None, f"Spawn failed: {e}\n{tb}"

    # LP-0MW3K7XJ30027RV6: run the spawn hook before the probe window. The child
    # (the start script) forks llama-server almost immediately, and oom_score_adj
    # is inherited at fork time only — a write after ``proc.wait(timeout=3)``
    # reaches the wrapper, not the backend.
    if on_spawn is not None:
        try:
            on_spawn(proc)
        except Exception:
            try:
                logger.warning(
                    "spawn hook failed for %s; continuing without it",
                    cmd[0],
                    exc_info=True,
                )
            except Exception:
                pass

    try:
        if direct_to_file:
            # No pipe to poll for output: wait out the quick-exit window and
            # read the startup diagnostics from the log tail instead.
            proc.wait(timeout=3)
            return None, _read_log_tail(log_file)
        outs, _ = proc.communicate(timeout=3)
        return None, outs
    except subprocess.TimeoutExpired:
        if not direct_to_file:
            try:
                if log_file and proc.stdout:
                    t = threading.Thread(target=_stream_output, args=(proc.stdout, log_file, model_name, logger), daemon=True)
                    t.start()
            except Exception:
                pass
        return proc, None


def _read_log_tail(log_file, max_bytes: int = 16384) -> str:
    """Read the tail of a log file a quick-exiting child wrote to.

    Used for startup-failure diagnostics when stdout was redirected directly
    into the log file (no pipe to capture from).
    """
    try:
        path = getattr(log_file, "name", None)
        if not path or not os.path.isfile(path):
            return ""
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


class _ProgressLogger:
    """Threshold-deduplicated logger for llama-server prefill progress lines.

    Per-slot progress thresholds are tracked in-memory so each slot
    independently triggers log entries only when crossing a new 10% boundary.
    Shared by the pipe relay (``_stream_output``) and the log tailer
    (``_llama_log_progress_tailer``) so both emit identical proxy.log lines
    (LP-0MVECX47Z004LJAQ).
    """

    def __init__(self, model_name: str = "unknown") -> None:
        # Maps slot_id -> last logged 10%-bucket index (0-10, where 0 = 0%, 10 = 100%).
        # A slot not in the dict has never been logged.
        self._last_logged_pct: dict[int, int] = {}
        self.first_progress_time: float | None = None
        self.model_name = model_name

    def handle_line(self, line_str: str, logger: logging.Logger | None) -> None:
        """Log one progress line if it crosses a new per-slot threshold."""
        if 'prompt processing' not in line_str.lower():
            return
        parsed = extract_progress_data(line_str)
        if not parsed:
            return
        slot_id, n_tokens, progress = parsed
        total_tokens = int(n_tokens / progress) if progress > 0 else n_tokens

        # Track elapsed time for average tokens/sec calculation
        now = time.monotonic()
        if self.first_progress_time is None:
            self.first_progress_time = now
        elapsed = now - self.first_progress_time
        if elapsed < 0.5:
            tokens_per_sec = None
        else:
            tokens_per_sec = n_tokens / elapsed

        # Dynamically resolve model name for router mode
        resolved_name = self.model_name
        if resolved_name == "unknown":
            try:
                srv = _srv()
                if getattr(srv, 'current_model', None):
                    resolved_name = srv.current_model
            except Exception:
                pass

        progress_str = format_progress(
            n_tokens, total_tokens, progress,
            model_name=resolved_name,
            slot_id=slot_id,
            tokens_per_sec=tokens_per_sec,
        )

        # Threshold-based logging: log at start, at each 10% milestone, and at
        # completion (progress >= 1.0).
        current_threshold = int(min(progress, 1.0) * 10)
        last = self._last_logged_pct.get(slot_id)

        if last is None:
            # First progress data for this slot — always log.
            self._last_logged_pct[slot_id] = current_threshold
            if logger:
                logger.info(progress_str)
        elif current_threshold > last:
            # Crossed a new 10% boundary.
            self._last_logged_pct[slot_id] = current_threshold
            if logger:
                logger.info(progress_str)
        elif progress >= 1.0 and last < 10:
            # Final milestone (progress >= 100%) — ensure logged.
            self._last_logged_pct[slot_id] = 10
            if logger:
                logger.info(progress_str)


def _stream_output(src, dst, model_name: str = "unknown", logger: logging.Logger | None = None):
    """Stream lines from src to dst, logging prompt progress as INFO entries.

    Legacy pipe-relay path, used only when llama-server output is NOT redirected
    directly into a log file (e.g. logging disabled). Progress lines are logged
    via ``_ProgressLogger`` at each 10% milestone per slot.

    Args:
        src: Source stream (e.g. subprocess stdout).
        dst: Destination stream (e.g. log file).
        model_name: Short model name for progress display (e.g. "Qwen", "mxbai-embed").
            When ``"unknown"`` (router mode with no initial model), the function
            will dynamically look up ``srv.current_model`` from server state.
        logger: Logger instance for progress entries.  If ``None``, progress
            entries are silently skipped (no-op).
    """
    tracker = _ProgressLogger(model_name)
    try:
        for line in src:
            try:
                dst.write(line)
                dst.flush()
            except ValueError:
                # Destination closed during restart or log rotation — stop writing.
                break
            # Parse and log prompt processing progress
            try:
                line_str = line.decode('utf-8', errors='replace') if isinstance(line, bytes) else str(line)
                tracker.handle_line(line_str, logger)
            except Exception:
                if logger:
                    logger.exception("Error processing progress line in _stream_output")
                else:
                    import traceback
                    traceback.print_exc()
    except Exception:
        if logger:
            logger.exception("Fatal error in _stream_output thread")
        else:
            import traceback
            traceback.print_exc()


# ---------------------------------------------------------------------------
# llama-server.log progress tailer (LP-0MVECX47Z004LJAQ)
#
# With direct file redirection the proxy no longer sees llama-server stdout
# through a pipe, so the prefill progress lines are recovered by tailing the
# log file instead. Tailing is also what makes "re-attachment" literal: when a
# proxy adopts a running backend it simply starts a fresh tailer over the same
# file, and progress logging resumes.
# ---------------------------------------------------------------------------
_log_tailer_lock = threading.Lock()
_log_tailer_stop: threading.Event | None = None
_log_tailer_thread: threading.Thread | None = None


def _llama_log_progress_tailer(
    log_path: Path,
    model_name: str,
    logger: logging.Logger | None,
    stop_event: threading.Event,
    poll_interval: float = 0.5,
) -> None:
    """Tail ``log_path`` from EOF, logging prefill progress lines.

    Reopens the file when it is rotated (inode change). Exits when
    ``stop_event`` is set or the path disappears persistently.
    """
    tracker = _ProgressLogger(model_name)
    fh = None
    inode = None
    try:
        while not stop_event.is_set():
            try:
                st = log_path.stat()
            except OSError:
                st = None
            if st is not None and st.st_ino != inode:
                # New file (first open or rotation) — start from the beginning
                # of the *new* file so no lines are missed.
                try:
                    if fh is not None:
                        fh.close()
                except Exception:
                    pass
                try:
                    fh = open(log_path, encoding="utf-8", errors="replace")
                    inode = st.st_ino
                except OSError:
                    fh = None
                    inode = None
            if fh is not None:
                try:
                    while not stop_event.is_set():
                        line = fh.readline()
                        if not line:
                            break
                        try:
                            tracker.handle_line(line, logger)
                        except Exception:
                            if logger:
                                logger.exception(
                                    "Error processing progress line in log tailer"
                                )
                except Exception:
                    if logger:
                        logger.exception("Error reading llama-server log tailer")
                    fh = None
                    inode = None
            stop_event.wait(poll_interval)
    finally:
        try:
            if fh is not None:
                fh.close()
        except Exception:
            pass


def start_llama_log_tailer(srv, model_name: str = "unknown") -> None:
    """(Re)start the llama-server.log progress tailer for ``srv``.

    Idempotent: any previously started tailer is stopped first, so a proxy that
    adopts a running backend can call this to re-attach progress logging
    (LP-0MVECX47Z004LJAQ). Best-effort — failures never break startup.
    """
    global _log_tailer_stop, _log_tailer_thread
    try:
        log_path = _resolve_llama_log_path(srv)
        if not log_path.exists():
            return
        stop_llama_log_tailer()
        stop_event = threading.Event()
        thread = threading.Thread(
            target=_llama_log_progress_tailer,
            args=(log_path, model_name, getattr(srv, "logger", None), stop_event),
            daemon=True,
            name="llama-log-progress-tailer",
        )
        with _log_tailer_lock:
            _log_tailer_stop = stop_event
            _log_tailer_thread = thread
        thread.start()
    except Exception:
        pass


def stop_llama_log_tailer() -> None:
    """Stop the llama-server.log progress tailer, if running."""
    global _log_tailer_stop, _log_tailer_thread
    with _log_tailer_lock:
        stop_event = _log_tailer_stop
        _log_tailer_stop = None
        _log_tailer_thread = None
    if stop_event is not None:
        try:
            stop_event.set()
        except Exception:
            pass


# Markers llama-server / llama.cpp emits when the listen socket is taken.
_PORT_BIND_CONFLICT_MARKERS = (
    "couldn't bind",
    "could not bind",
    "cannot bind",
    "address already in use",
    "eaddrinuse",
    "bind http server socket",
)


def _is_port_bind_conflict(output: str | None) -> bool:
    """True when spawn output reports a port-bind conflict.

    LP-0MVZT9L3N001XABB AC4: only a bind conflict is worth paying for the
    port-holder lookup, so the detection is a pure string match on the
    documented llama.cpp / start-script diagnostics.
    """
    text = (output or "").lower()
    return any(marker in text for marker in _PORT_BIND_CONFLICT_MARKERS)


def _describe_port_holder(port: int) -> str:
    """Name the process holding *port*, so an orphan is identifiable without ``ss``.

    LP-0MVZT9L3N001XABB AC4: the 2026-11-02 restart burst logged
    ``start: couldn't bind HTTP server socket ... port: 8080`` with no
    indication of *who* held the port, so the orphan had to be found by hand
    (``ss -ltnp``) before it could be killed.
    """
    try:
        found = _find_pid_on_port(int(port))
    except Exception:
        found = None
    if found is None:
        return "not identifiable"
    pids = found if isinstance(found, list) else [found]
    described: list[str] = []
    for pid in pids:
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            continue
        comm = ""
        try:
            comm = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip()
        except Exception:
            comm = ""
        described.append(f"pid={pid}" + (f" ({comm})" if comm else ""))
    return ", ".join(described) or "not identifiable"


def start_llama_server(model: str | None, display_name: str | None = None) -> subprocess.Popen | None:
    """Start the llama-server with the specified model.

    Args:
        model: Model name for the start script command (llama model name or None for router mode).
        display_name: Short model name for progress display (e.g. "Qwen", "mxbai-embed").
            When not provided, falls back to ``model``, then ``srv.current_model``,
            then ``"unknown"``.

    Returns a subprocess.Popen object when a long-running process is started,
    or None when startup failed after retries.
    """
    srv = _srv()
    # Resolve the display name for progress output
    _display = display_name or model or getattr(srv, 'current_model', None) or "unknown"

    server_config = srv.config.get("server", {})
    # Default to the repository root `start-llama.sh` if not specified in srv.config
    script_path = server_config.get(
       "llama_start_script",
       str(Path(__file__).parent.parent.parent / "start-llama.sh")
    )
    llama_port = server_config.get("llama_server_port", 8080)

    # Set environment variables
    env = os.environ.copy()
    env["PORT"] = str(llama_port)

    # Allow overriding which llama-server binary the start script should invoke
    llama_server_bin = server_config.get("llama_server_bin")
    if llama_server_bin:
       env["LLAMA_SERVER_BIN"] = str(llama_server_bin)
    slot_save_path = server_config.get("session_slot_save_path")
    if slot_save_path:
       env["LLAMA_SLOT_SAVE_PATH"] = str(slot_save_path)

    # Export session_slot_pool_size as LLAMA_PARALLEL so the start script can
    # align --parallel / -np with the proxy's pool size. Falls back to 1 when
    # not configured — matches the historical default in start-llama.sh.
    slot_pool_size = server_config.get("session_slot_pool_size", 1)
    env["LLAMA_PARALLEL"] = str(int(slot_pool_size or 1))

    try:
       if server_config.get("llama_no_mmap", True):
           env["LLAMA_SERVER_NO_MMAP"] = "1"
    except Exception:
       pass

    router_mode = False
    if model is None:
       router_mode = True
    elif isinstance(model, str) and model.strip().lower() == "router":
       router_mode = True

    mode_label = "router" if router_mode else f"model: {model}"
    srv.logger.info(f"Starting llama-server with {mode_label}")

    def _log_bind_conflict(source: str, output: str | None) -> None:
        """Name the conflicting listener when a spawn dies on the port (AC4)."""
        if not _is_port_bind_conflict(output):
            return
        try:
            holder = _describe_port_holder(int(llama_port))
        except Exception:
            holder = "not identifiable"
        srv.logger.error(
            "llama-server could not bind port %s (%s): conflicting listener %s — "
            "an unadopted or orphaned backend is holding the port",
            llama_port,
            source,
            holder,
        )

    # LP-0MUCEFCL6001ZXYN: record what we started so a later proxy-only
    # restart can detect an unchanged local backend and preserve it.
    _write_llama_server_signature(model, slot_pool_size, router_mode)

    # Rotate llama-server logs (keep last 15)
    if srv.log_dir:
       llama_log_path = srv.log_dir / "llama-server.log"
       rotated = srv.rotate_llama_logs(llama_log_path, keep=15)
       # LP-0MVZ4UDF10029NDS: when a preserved llama-server still holds
       # llama-server.log open, rotation is deferred (``rotated is False``) and
       # the sink must APPEND. Truncating with ``"w"`` would discard the live
       # window in place, and rotating would strand the backend's output in a
       # renamed sibling while the proxy watches this path. Appending keeps the
       # backend's pre-rotation inode as the watched path (AC3).
       append = rotated is False
       srv.llama_log_file = open(llama_log_path, "a" if append else "w")
    else:
       srv.llama_log_file = subprocess.DEVNULL

    # LP-0MVECX47Z004LJAQ: a freshly spawned backend re-establishes the log
    # relay, so any prior "unhealthy" verdict from an adopted pre-fix backend
    # is cleared (it would otherwise stick forever).
    try:
       srv.llama_log_source_unhealthy = False
    except Exception:
       pass

    # Build the command for the configured start script
    if router_mode:
       llama_models_max = server_config.get("llama_models_max")
       if llama_models_max:
           env["LLAMA_MODELS_MAX"] = str(llama_models_max)
       llama_models_preset = server_config.get("llama_models_preset")
       if llama_models_preset:
           env["LLAMA_MODELS_PRESET"] = str(llama_models_preset)

       cmd = [script_path, "router"]
    else:
       if model is None:
           msg = "Model name is required when not running in router mode"
           srv.logger.error(msg)
           srv.last_start_failure = msg
           srv.broadcast_status_sync("error", {"message": msg, "current_model": None, "llama_server_running": False})
           return None
       cmd = [script_path, model]

    # Host-first startup: if llama_allow_host_fallback is enabled AND the
    # configured start script is different from the default start-llama.sh,
    # attempt one host-start before falling back to the configured script.
    host_start_script = str(Path(__file__).parent.parent.parent / "start-llama.sh")
    allow_host_fallback = bool(server_config.get("llama_allow_host_fallback", False))

    if allow_host_fallback and script_path != host_start_script:
        host_cmd = [host_start_script]
        if router_mode:
            host_cmd.append("router")
        elif model is not None:
            host_cmd.append(model)
        else:
            host_cmd.append("router")

        srv.logger.info(f"Attempting host-first startup with: {' '.join(host_cmd)}")
        host_proc, host_out = spawn_and_capture(
            host_cmd,
            env,
            srv.llama_log_file,
            srv.logger,
            model_name=_display,
            on_spawn=_apply_backend_oom_protection,
        )

        if host_proc is not None:
            srv.logger.info(f"Host-first startup succeeded with command: {' '.join(host_cmd)}")
            # LP-0MVZ810NG008A3EW AC1: make the backend the OOM killer's first choice.
            _apply_backend_oom_protection(host_proc)
            # LP-0MVECX47Z004LJAQ: recover prefill progress lines by tailing the
            # log the backend now writes to directly.
            start_llama_log_tailer(srv, model_name=_display)
            return host_proc

        srv.logger.warning(
            f"Host-first startup failed (falling back to configured script "
            f"'{script_path}'): {host_out}"
        )
        _log_bind_conflict("host-first startup", host_out)

    # Retry loop configuration
    retries = 4
    backoff = 3  # seconds base
    tried_cmds = []

    for attempt in range(retries):
       proc, out = spawn_and_capture(
           cmd,
           env,
           srv.llama_log_file,
           srv.logger,
           model_name=_display,
           on_spawn=_apply_backend_oom_protection,
       )
       tried_cmds.append((cmd, out))
       if proc is not None:
           srv.logger.info(f"Started llama-server with command: {' '.join(cmd)}")
           # LP-0MVZ810NG008A3EW AC1: rank the backend above the proxy for the OOM killer.
           _apply_backend_oom_protection(proc)
           # LP-0MVECX47Z004LJAQ: recover prefill progress lines by tailing the
           # log the backend now writes to directly.
           start_llama_log_tailer(srv, model_name=_display)
           return proc
       srv.logger.warning(f"Attempt {attempt+1} failed quickly: {out}")
       _log_bind_conflict(f"attempt {attempt + 1}/{retries}", out)
       time.sleep(backoff * (2 ** attempt))

    # All attempts failed — assemble diagnostic
    msg_lines = ["Failed to start llama-server. Attempts:"]
    for cmd, out in tried_cmds:
       cmd_str = " ".join(cmd)
       snippet = (out or "(no immediate output)").strip()
       if len(snippet) > 1000:
           snippet = snippet[:1000] + "...[truncated]"
       msg_lines.append(f"- {cmd_str}: {snippet}")
    msg_lines.append("")
    msg_lines.append("Hints:")
    msg_lines.append(" - Ensure podman/container runtime is available and the start script is executable")
    msg_lines.append(" - Check the llama-server binary is installed and configured correctly")
    msg = "\n".join(msg_lines)
    srv.logger.error(msg)
    srv.last_start_failure = msg
    srv.broadcast_status_sync("error", {"message": msg, "current_model": None, "llama_server_running": False})
    return None



def rotate_llama_logs(current_log: Path, keep: int = 15) -> bool:
    """Rotate llama-server logs, keeping the last N copies.

    Returns ``True`` when the caller may safely create/truncate a fresh
    ``current_log`` (nothing existed, or rotation completed), and ``False``
    when rotation was deferred because a live writer still holds the file.

    LP-0MVZ4UDF10029NDS: a llama-server preserved across a proxy restart keeps
    the **pre-rotation** inode open on stdout/stderr. Renaming
    ``llama-server.log`` moves that live stream into ``llama-server.1.log``
    while the proxy watches (and later truncates) the fresh path, so the
    watched log freezes and ``/health`` reports
    ``llama_log_source_healthy=false``. Never rotate a file that a live writer
    other than this proxy still holds — the backend owns the sink, and its
    inode must remain the watched path.
    """
    srv = _srv()
    if not current_log.exists():
       return True

    if _log_has_live_writer(current_log, exclude_pid=os.getpid()):
       try:
           srv.logger.info(
               "Deferring llama-server log rotation: a live writer still "
               "holds %s (preserved backend); rotating would strand its "
               "output in a rotated sibling",
               current_log,
           )
       except Exception:
           pass
       return False

    # Find existing rotated logs
    srv.log_dir = current_log.parent
    base_name = current_log.stem
    suffix = current_log.suffix

    # Get all existing rotated logs sorted by number (descending)
    rotated_logs = []
    for f in srv.log_dir.glob(f"{base_name}.*{suffix}"):
       try:
           num = int(f.stem.split(".")[-1])
           rotated_logs.append((num, f))
       except ValueError:
           continue

    rotated_logs.sort(key=lambda x: x[0], reverse=True)

    # Delete logs beyond the keep limit (accounting for the new rotation)
    for num, f in rotated_logs:
       if num >= keep:
           f.unlink()
           srv.logger.debug(f"Deleted old llama-server log: {f}")

    # Rotate existing logs (N -> N+1)
    for num, f in rotated_logs:
       if num < keep:
           new_name = srv.log_dir / f"{base_name}.{num + 1}{suffix}"
           f.rename(new_name)

    # Rotate current log to .1
    if current_log.exists():
       current_log.rename(srv.log_dir / f"{base_name}.1{suffix}")

    return True



def _close_and_recreate_http_client(srv=None) -> None:
    """Close the shared HTTP client and create a fresh one.

    Discards stale connections in the connection pool that may have been
    established to a previous llama-server instance. After calling this,
    all internal HTTP calls will use a clean connection pool.
    """
    if srv is None:
        srv = _srv()

    old_client = getattr(srv, "_http_client", None)

    # Create a new client with the same configuration as startup.
    new_client = httpx.AsyncClient(
        timeout=httpx.Timeout(5.0),
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
    )
    srv._http_client = new_client

    # Schedule the old client for graceful close on the event loop.
    if old_client is not None:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.ensure_future(old_client.aclose())
            else:
                # No running loop — just let it be garbage collected.
                pass
        except RuntimeError:
            # No event loop at all — old client will be garbage collected.
            pass


def stop_llama_server():
    """Stop the currently running llama-server.

    Uses process-group signalling to ensure both the bash wrapper
    (``start-llama.sh``) and its child ``llama-server`` binary are killed.
    Verifies that port 8080 is released after stopping.
    """
    srv = _srv()

    # LP-0MVZVZLCS000LQNB AC3: a deliberate stop/restart abandons whatever
    # prefills are in flight. Record them as ``backend_restart`` evictions so
    # the churn is visible in the eviction accounting instead of looking like a
    # capacity problem. Idempotent per dispatch record, so the self-heal path
    # recording the same restart cannot double-count.
    try:
        from proxy.admission_events import record_backend_restart_evictions

        record_backend_restart_evictions(srv, restart_reason="manual_restart")
    except Exception:
        pass

    if srv.llama_process is not None:
       pid = getattr(srv.llama_process, 'pid', 'N/A')
       srv.logger.info(f"Stopping llama-server wrapper (PID: {pid})")
       # Only clean up process and model state if srv.llama_process looks like
       # a real subprocess (has terminate/kill/wait methods). If it's a
       # test mock or invalid object, skip process cleanup.
       is_real_process = hasattr(srv.llama_process, 'terminate') or hasattr(srv.llama_process, 'kill')
       is_adopted = bool(getattr(srv.llama_process, 'adopted', False))
       if is_adopted:
           # LP-0MUCEFCL6001ZXYN: this proxy adopted an already-running
           # llama-server. A real stop (e.g. a genuine model/parallel change)
           # must still terminate it, but state cleanup differs (we never
           # owned the Popen handle). Kill by port, then clear state.
           adopted_port = int(getattr(srv.llama_process, 'port', 0) or 0)
           if adopted_port > 0:
               try:
                   _kill_process_on_port(adopted_port, srv.logger)
               except Exception:
                   pass
           srv.llama_process = None
           srv.current_model = None
           srv.backend_ready = False
           srv.logger.info("Adopted llama-server stopped (port killed)")
       elif is_real_process:
           previous_model = srv.current_model
           # LP-0MW3K7YO1005C41X: fail closed if the TTS tree ever lands in
           # llama's process group — killing llama's group must not signal the
           # TTS server.
           _forbidden = tracked_backend_pids(srv)["tts"]
           _kill_process_group(srv.llama_process, srv.logger, forbidden_pids=_forbidden)
           srv.llama_process = None
           try:
               if previous_model:
                   metrics.record_model_unloaded(previous_model)
           except Exception:
               pass
           srv.current_model = None
           srv.backend_ready = False
           srv.logger.info("llama-server stopped (process group killed)")
       else:
           srv.llama_process = None
           srv.backend_ready = False
           srv.logger.info("llama-server stop skipped (no valid process)")

    # Close log file if open
    if srv.llama_log_file is not None and srv.llama_log_file != subprocess.DEVNULL:
       try:
           srv.llama_log_file.close()
       except Exception:
           pass
       srv.llama_log_file = None

    # Stop the llama-server.log progress tailer (LP-0MVECX47Z004LJAQ).
    try:
        stop_llama_log_tailer()
    except Exception:
        pass

    # Refresh the HTTP client to discard stale connections from the old server.
    _close_and_recreate_http_client(srv)


# ---------------------------------------------------------------------------
# TTS server lifecycle
# ---------------------------------------------------------------------------


def _kill_process_on_port(port: int, logger=None) -> bool:
    """Find and kill any process holding a TCP port.

    Uses multiple detection strategies:
    1. ``ss -ltnp`` (preferred, available on most Linux)
    2. ``fuser`` (fallback)
    3. ``/proc/net/tcp`` parsing (last resort)

    Args:
        port: TCP port number.
        logger: Optional logger for diagnostics.

    Returns:
        ``True`` if at least one process was killed, ``False`` otherwise.
    """
    pid = _find_pid_on_port(port)
    if pid is None:
        return False

    killed_any = False

    # Single PID could represent multiple children; kill them all
    for single_pid in (pid if isinstance(pid, list) else [pid]):
        if not isinstance(single_pid, int) or single_pid <= 0:
            continue
        try:
            if logger:
                logger.info(f"Killing process PID {single_pid} holding port {port}")
            os.kill(single_pid, signal.SIGTERM)
            # Give it a moment to die gracefully
            try:
                os.waitpid(single_pid, os.WNOHANG)
            except ChildProcessError:
                pass
            killed_any = True
        except (ProcessLookupError, OSError):
            # Process already gone
            continue

    if killed_any:
        # Brief wait for port release
        _wait_for_port_release(port, timeout=3.0, interval=0.3)

    return killed_any


def _find_pid_on_port(port: int) -> int | list[int] | None:
    """Find the PID(s) of process(es) holding a TCP port.

    Tries detection strategies in order:
    1. ``ss -ltnp`` (preferred)
    2. ``fuser`` (fallback)
    3. ``/proc/net/tcp`` (portable fallback)

    Args:
        port: TCP port number.

    Returns:
        A single PID (int), a list of PIDs, or ``None`` if not found.
    """
    # Strategy 1: ss -ltnp
    try:
        result = subprocess.run(
            ["ss", "-ltnp"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            pids = _extract_pids_from_ss_output(result.stdout, port)
            if pids:
                return pids[0] if len(pids) == 1 else pids
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        pass

    # Strategy 2: fuser
    try:
        result = subprocess.run(
            ["fuser", f"{port}/tcp"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            pids = []
            for token in result.stdout.strip().split():
                try:
                    pids.append(int(token))
                except ValueError:
                    pass
            if pids:
                return pids[0] if len(pids) == 1 else pids
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        pass

    # Strategy 3: /proc/net/tcp parsing
    pids = _find_pids_via_proc_net_tcp(port)
    if pids:
        return pids[0] if len(pids) == 1 else pids

    return None


def _extract_pids_from_ss_output(ss_output: str, port: int) -> list[int]:
    """Extract PIDs from ``ss -ltnp`` output for a given port.

    ``ss -ltnp`` output lines look like:
    ``LISTEN 0 128 0.0.0.0:8081 0.0.0.0:* users:(("tts-server",pid=12345,fd=5))``

    Returns a list of PIDs.
    """
    pids = []
    port_str = f":{port}"
    dot_port_str = f".{port}"
    for line in ss_output.splitlines():
        # Check if line mentions our port
        if port_str not in line and dot_port_str not in line:
            continue
        # Extract pid=N from the users: section
        pid_matches = re.findall(r"pid=(\d+)", line)
        for pid_str in pid_matches:
            try:
                pids.append(int(pid_str))
            except ValueError:
                pass
    return pids


def _find_pids_via_proc_net_tcp(port: int) -> list[int]:
    """Parse ``/proc/net/tcp`` to find process PIDs holding a port.

    Returns a list of PIDs, or an empty list if not found.
    Note: ``/proc/net/tcp`` does not directly expose PIDs; we can only
    identify that the port is in use but not which process.  For finding
    the PID we rely on ``/proc/*/fd/`` scanning as a fallback.
    """
    pids = []
    hex_port = f"{port:04x}"
    try:
        with open("/proc/net/tcp") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                # local_address is column 1 (index 1 after skipping header)
                local_addr = parts[1]
                if ":" in local_addr:
                    addr_port = local_addr.split(":")[1]
                    if addr_port == hex_port and parts[3] == "0A":
                        # Port is in LISTEN state but we need to find the PID
                        # Scan /proc for the socket inode
                        inode = parts[9] if len(parts) > 9 else ""
                        if inode and inode.isdigit():
                            pid = _find_pid_by_inode(int(inode))
                            if pid:
                                pids.append(pid)
    except (FileNotFoundError, PermissionError, Exception):
        pass
    return pids


def _find_pid_by_inode(inode: int) -> int | None:
    """Find the PID owning a given socket inode by scanning ``/proc/*/fd/``.

    Returns the PID or ``None``.
    """
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                fd_dir = f"/proc/{pid}/fd"
                for fd_entry in os.listdir(fd_dir):
                    try:
                        link = os.readlink(f"{fd_dir}/{fd_entry}")
                        if f"socket:[{inode}]" in link:
                            return pid
                    except (OSError, FileNotFoundError):
                        continue
            except (PermissionError, FileNotFoundError):
                continue
    except (FileNotFoundError, Exception):
        pass
    return None


def start_tts_server() -> subprocess.Popen | None:
    """Start the qwentts TTS server using the configured start script.

    Before spawning, any process holding the TTS port is killed (zombie
    cleanup).  After spawning, the function verifies the process stays
    alive (does not exit immediately due to port conflict).

    Returns a subprocess.Popen when successful, None on failure.
    """
    srv = _srv()

    server_cfg = srv.config.get("server", {}) if isinstance(srv.config, dict) else {}
    script_path = server_cfg.get(
        "tts_start_script",
        str(Path(__file__).parent.parent / "scripts" / "start-qwentts.sh")
    )
    # Resolve relative config paths against the repo root (Path(__file__).parent.parent.parent)
    # so they work regardless of the process working directory.
    if not os.path.isabs(script_path):
        script_path = str(Path(__file__).parent.parent.parent / script_path)
    tts_port = int(server_cfg.get("tts_server_port", 8081))
    tts_model_path = str(server_cfg.get("tts_model_path", ""))
    tts_codec_path = str(server_cfg.get("tts_codec_path", ""))

    if not os.path.isfile(script_path):
        srv.logger.warning(f"TTS start script not found: {script_path}")
        return None

    # ------------------------------------------------------------------ #
    # Pre-start zombie cleanup: kill any orphan process holding the port
    # ------------------------------------------------------------------ #
    if _kill_process_on_port(tts_port, logger=srv.logger):
        srv.logger.info(f"Cleaned up zombie process on port {tts_port}")

    env = os.environ.copy()
    env["QWTTS_PORT"] = str(tts_port)
    if tts_model_path:
        env["QWTTS_MODEL"] = tts_model_path
    if tts_codec_path:
        env["QWTTS_CODEC"] = tts_codec_path

    cmd = [script_path]
    cmd.extend(["--port", str(tts_port)])
    if tts_model_path and os.path.isfile(tts_model_path):
        cmd.extend(["--model", tts_model_path])
    if tts_codec_path and os.path.isfile(tts_codec_path):
        cmd.extend(["--codec", tts_codec_path])
    cmd.extend(["--lang", "english"])

    srv.logger.info(f"Starting TTS server: {' '.join(cmd)}")

    try:
        proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    except FileNotFoundError:
        srv.logger.warning(f"Command not found: {cmd[0]}")
        return None
    except Exception as e:
        srv.logger.error(f"Failed to start TTS server: {e}")
        return None

    # ------------------------------------------------------------------ #
    # Spawn verification: check the process didn't exit immediately.
    # This handles the case where start-qwentts.sh exits with code 1
    # because the port is still in use (e.g., old zombie not yet dead).
    # ------------------------------------------------------------------ #
    try:
        proc.wait(timeout=0.5)
        # Process exited before timeout -> it failed
        death = decode_returncode(proc.returncode)
        srv.logger.warning(
            "TTS server exited immediately: %s", death.describe()
        )
        return None
    except subprocess.TimeoutExpired:
        # Process is still running after 0.5s -> likely healthy
        pass

    srv.logger.info(f"Started TTS server (PID: {proc.pid})")
    return proc


def stop_tts_server():
    """Stop the currently running qwentts TTS server.

    Uses process-group signalling to ensure both the bash wrapper
    (``start-qwentts.sh``) and its child ``qwentts`` binary are killed.
    """
    srv = _srv()

    if srv.tts_process is not None:
        pid = getattr(srv.tts_process, 'pid', 'N/A')
        srv.logger.info(f"Stopping TTS server (PID: {pid})")
        is_real_process = hasattr(srv.tts_process, 'terminate') or hasattr(srv.tts_process, 'kill')
        if is_real_process:
            # LP-0MW3K7YO1005C41X: killing the TTS group must never reach the
            # llama-server tree (the guard refuses when any llama pid shares
            # the TTS process group).
            _forbidden = tracked_backend_pids(srv)["llama"]
            _kill_process_group(srv.tts_process, srv.logger, forbidden_pids=_forbidden)
            srv.tts_process = None
            # Reset recovery state since this is an intentional stop, not a failure
            srv.tts_recovery_state["attempt_timestamps"] = []
            srv.tts_recovery_state["last_failure"] = None
            srv.logger.info("TTS server stopped (process group killed)")
        else:
            srv.tts_process = None
            srv.logger.info("TTS server stop skipped (no valid process)")
    else:
        srv.logger.info("TTS server not running, nothing to stop")


async def wait_for_tts_server(tts_port: int = 8081, timeout: int = 30) -> bool:
    """Wait for the TTS server to become ready by polling its health endpoint."""
    srv = _srv()
    health_url = f"http://localhost:{tts_port}/v1/audio/speech"

    start_time = time.time()
    client = srv._http_client if srv._http_client else httpx.AsyncClient(timeout=httpx.Timeout(5.0))
    try:
        while time.time() - start_time < timeout:
            # Check if tts process died
            if srv.tts_process is not None and hasattr(srv.tts_process, 'poll') and srv.tts_process.poll() is not None:
                death = decode_returncode(srv.tts_process.returncode)
                srv.logger.error(
                    "TTS server died during startup: %s", death.describe()
                )
                return False

            try:
                response = await client.get(health_url, timeout=5)
                # Any response (including 4xx) means the server is running
                if int(getattr(response, 'status_code', 0) or 0) > 0:
                    srv.logger.info(f"TTS server is ready on port {tts_port}")
                    return True
            except asyncio.CancelledError:
                srv.logger.info("Wait for TTS server cancelled")
                raise
            except Exception:
                pass

            try:
                await asyncio.sleep(2)
            except asyncio.CancelledError:
                srv.logger.info("Wait for TTS server cancelled")
                raise
    finally:
        if not srv._http_client:
            try:
                await client.aclose()
            except Exception:
                pass

    srv.logger.error(f"TTS server failed to start within {timeout} seconds")
    return False


async def ensure_model_loaded(requested_model: str | None) -> bool:
    srv = _srv()
    """
    Ensure the requested model is loaded in llama-server.
    Returns True if the model is ready, False if there was an error.
    """


    llama_model = srv.get_local_model_name(requested_model)
    if llama_model is None:
       srv.backend_ready = False
       return False

    server_config = srv.config.get("server", {})
    router_mode = server_config.get("llama_router_mode", False)

    # LP-0MW3EE9Y1001Q65O: launch-authority gate — inspect the LIVE listener
    # before any adopt-or-spawn decision. A foreign backend (a container or
    # otherwise untracked listener, or a signature that cannot prove ownership)
    # is refused and reported; the proxy never spawns against it.
    _llama_process = getattr(srv, "llama_process", None)
    _needs_spawn_decision = _llama_process is None
    if not _needs_spawn_decision:
        try:
            _needs_spawn_decision = _llama_process.poll() is not None
        except Exception:
            _needs_spawn_decision = False
    if _needs_spawn_decision:
        try:
            from proxy import launch_authority

            if not launch_authority.check_launch_authority(srv):
                srv.backend_ready = False
                return False
        except Exception:
            # Fail-open: an inspection error must never block startup.
            pass

    # LP-0MUCEFCL6001ZXYN: reuse a llama-server preserved across a proxy-only
    # restart instead of spawning a duplicate (which would discard the warm
    # KV / prompt cache and risk a port-bind conflict).
    _adopted_preserved_server = False
    if srv.llama_process is None:
        _adopted_preserved_server = await _try_adopt_running_llama_server(
            srv, llama_model, router_mode
        )

    # Use a try/finally around the model switch lock so we can reliably
    # decrement the global refcount if this invocation incremented it.
    incremented_here = False
    try:
       async with srv.model_switch_lock:
           backend_restarted = False
           if srv.current_model == llama_model and srv.llama_process is not None:
               # Check if process is still running
               if srv.llama_process.poll() is None:
                   srv.backend_ready = True
                   return True
               else:
                   srv.logger.warning("llama-server process died, restarting...")
                   backend_restarted = True

           # LP-0MVT2QFAP0082BKR (AC model switch): this is a genuine switch
           # (the already-loaded early return above did not fire), so the
           # previous slot pool is torn down below. Forget the measured prefill
           # captured against it so a switch back cannot reuse a prefix size
           # that no longer exists; the store's ``(model, session)`` key remains
           # the primary guarantee.
           _forget_switched_model_measurements(
               requested_model,
               llama_model,
               backend_restarted=backend_restarted,
           )

           # If no background load marker exists for this model then this
           # synchronous path should increment the refcount so status
           # endpoints observe switching across threads/loops.
           try:
               if not srv.background_loads.get(llama_model):
                   srv._inc_model_switch_refcount()
                   incremented_here = True
           except Exception:
               # Best-effort: do not fail switching due to refcount errors
               pass

           # Broadcast that we're switching models
           await srv.broadcast_status("switching", {
               "target_model": llama_model,
               "previous_model": srv.current_model
           })

           timeout = server_config.get("llama_startup_timeout", 300)

           # Router mode: ensure server process is running and models loaded
           if router_mode:
               if srv.llama_process is None or srv.llama_process.poll() is not None:
                   try:
                       srv.llama_process = srv.start_llama_server(None, display_name=requested_model)
                   except TypeError:
                       # Backwards-compatible call for older test monkeypatches
                       srv.llama_process = srv.start_llama_server(None)

                   if srv.llama_process is None:
                       srv.logger.error("start_llama_server failed to spawn router process")
                       srv.backend_ready = False
                       return False

                   # Wait for the backend to become reachable
                   if not await srv.wait_for_llama_server(timeout):
                       await srv.broadcast_status("error", {
                           "message": "Failed to start router-mode llama-server",
                           "current_model": None,
                           "llama_server_running": False
                       })
                       srv.stop_llama_server()
                       srv.backend_ready = False
                       return False

               if not await srv.router_load_model(llama_model):
                   await srv.broadcast_status("error", {
                       "message": f"Failed to load model {llama_model} via router",
                       "current_model": None,
                       "llama_server_running": True
                   })
                   srv.backend_ready = False
                   return False

               # Enforce embeddings pinned: ensure embeddings preset remains loaded
               embeddings_preset = server_config.get("embeddings_model")
               if embeddings_preset:
                   try:
                       await srv.router_load_model(embeddings_preset)
                       await srv.router_wait_for_model(embeddings_preset, timeout=server_config.get("llama_embed_load_timeout", 30))
                   except Exception:
                       srv.logger.warning("Failed to ensure embeddings preset is loaded/pinned")

               load_timeout = server_config.get("llama_model_load_timeout", timeout)
               if not await srv.router_wait_for_model(llama_model, timeout=load_timeout):
                   await srv.broadcast_status("error", {
                       "message": f"Timed out waiting for model {llama_model} to load",
                       "current_model": None,
                       "llama_server_running": True
                   })
                   srv.backend_ready = False
                   return False

               srv.current_model = llama_model
               try:
                   metrics.record_model_loaded(llama_model)
               except Exception:
                   pass

               await srv.broadcast_status("ready", {
                   "current_model": llama_model,
                   "llama_server_running": True
               })
               srv.backend_ready = True
               if _adopted_preserved_server:
                   # LP-0MUCEFCL6001ZXYN: the adopted server's KV / prompt
                   # cache is already warm — do not arm the cold window.
                   try:
                       cold_start.mark_warm()
                   except Exception:
                       pass
               else:
                   # LP-0MUCEFCAT005NFNN: a router-mode model was just loaded
                   # — enter the cold window so concurrent large prefills are
                   # capped until the cache warms.
                   _note_model_loaded_cold_start()
               return True

           # Need to switch models or restart (single-model path)
           srv.stop_llama_server()

           # Start llama-server via the configured start script
           try:
               srv.llama_process = srv.start_llama_server(llama_model, display_name=requested_model)
           except TypeError:
               srv.llama_process = srv.start_llama_server(llama_model)

           # If starting the process failed immediately (start_llama_server returns None),
           # fail fast instead of waiting the full timeout. start_llama_server already
           # broadcasts a detailed error message.
           if srv.llama_process is None:
               srv.logger.error(f"start_llama_server failed to spawn process for model {llama_model}")
               srv.backend_ready = False
               return False

           # Wait for the backend to become reachable
           if await srv.wait_for_llama_server(timeout):
               srv.current_model = llama_model
               try:
                   metrics.record_model_loaded(llama_model)
               except Exception:
                   pass
               # Broadcast success
               await srv.broadcast_status("ready", {
                   "current_model": llama_model,
                   "llama_server_running": True
               })
               srv.backend_ready = True
               # LP-0MUCEFCAT005NFNN: single-model load complete — arm the
               # cold window.
               _note_model_loaded_cold_start()
               return True
           else:
               # Broadcast failure
               await srv.broadcast_status("error", {
                   "message": f"Failed to load model {llama_model}",
                   "current_model": None,
                   "llama_server_running": False
               })
               srv.stop_llama_server()
               srv.backend_ready = False
               return False
    finally:
       # Ensure we decrement the refcount if we incremented it above.
       if incremented_here:
           try:
               srv._dec_model_switch_refcount()
           except Exception:
               pass


# ---------------------------------------------------------------------------
# Backward-compatibility re-exports — router model health monitoring
# (moved to backend_health.py)
# ---------------------------------------------------------------------------
from .backend_health import (  # noqa: E402, F401
    _extract_model_port_from_args,
    _probe_model_instance,
    _router_model_health_loop,
)

# ---------------------------------------------------------------------------
# Slot-scheduled restart (time-based slot count transitions)
# ---------------------------------------------------------------------------


async def restart_services(
    slot_count: int | None = None,
    ctx_size: int | None = None,
    reason: str = "scheduled_slot_change",
) -> bool:
    """Gracefully restart llama-server with a new slot count.

    Called by the slot scheduler when a scheduled transition time arrives.
    The function:
    1. Updates ``session_slot_pool_size`` in the server config to match
       the new slot count.
    2. Stops the TTS server if running (so it can be restarted if needed).
    3. Stops the current llama-server process using process-group signalling
       so that child ``llama-server`` binary is also killed (not just the
       bash wrapper).
    4. Verifies port 8080 (and port 8081 if TTS was stopped) is released
       before attempting to start new server instances.
    5. Restarts llama-server via ``start_llama_server()`` or
       ``ensure_model_loaded()``, which reads the updated config value.
    6. Waits for the backend to become ready.
    7. Handles restart failure gracefully by logging diagnostics and
       leaving the system in a known safe state (``backend_ready = False``).

    Args:
        slot_count: The new ``--parallel N`` value.  When ``None``, the
            current ``session_slot_pool_size`` from config is used.
        ctx_size: Optional per-period context-size override
            (LP-0MSLNK96T0018W4D): the total context across all slots
            (llama-server's ``--ctx-size``) for the new period. When set,
            ``local_model_ctx_size`` in the in-memory config is updated (so
            the routing clamp derives thresholds from the ACTIVE period) and
            ``LLAMA_CTX_SIZE``/``LLAMA_CTX_MODEL`` are exported for
            ``start-llama.sh`` to override the models.ini value. When
            ``None``, no context override is applied.
        reason: A descriptive label for log messages (default
            ``"scheduled_slot_change"``).

    Returns:
        ``True`` if the restart succeeded, ``False`` on failure.
    """
    srv = _srv()

    # Resolve the slot count to use.
    if slot_count is not None:
        # Update the config so downstream code reads the new value.
        server_cfg = srv.config.get("server", {})
        if isinstance(server_cfg, dict):
            server_cfg["session_slot_pool_size"] = int(slot_count)
    else:
        server_cfg = srv.config.get("server", {})
        slot_count = int(server_cfg.get("session_slot_pool_size", 1) or 1)

    if ctx_size is not None:
        # Per-period context-size override (LP-0MSLNK96T0018W4D): update the
        # in-memory config so the routing clamp derives per-slot thresholds
        # from the ACTIVE period's ctx-size.
        if isinstance(server_cfg, dict):
            server_cfg["local_model_ctx_size"] = int(ctx_size)

    srv.logger.info(
        "restart_services: restarting llama-server with %d slots (reason=%s)",
        slot_count,
        reason,
    )

    server_config = srv.config.get("server", {})
    llama_port = int(server_config.get("llama_server_port", 8080))
    tts_port = int(server_config.get("tts_server_port", 8081))

    # Stop TTS server if running (proper child-process cleanup).
    tts_was_running = srv.tts_process is not None
    if tts_was_running:
        srv.logger.info("restart_services: stopping TTS server")
        srv.stop_tts_server()

    # Stop the current llama-server (kills process group including child binary).
    srv.stop_llama_server()
    srv.backend_ready = False

    # Verify ports are released before proceeding.
    if not _wait_for_port_release(llama_port, timeout=10.0):
        srv.logger.error(
            "restart_services: port %d not released after stopping llama-server, "
            "aborting restart",
            llama_port,
        )
        return False

    if tts_was_running:
        if not _wait_for_port_release(tts_port, timeout=5.0):
            srv.logger.warning(
                "restart_services: port %d not released after stopping TTS server",
                tts_port,
            )
            # Non-fatal: continue with llama restart even if TTS port is slow

    # Set the LLAMA_PARALLEL env var so the start script reads it.
    os.environ["LLAMA_PARALLEL"] = str(slot_count)
    if ctx_size is not None:
        # Per-period ctx-size override (LP-0MSLNK96T0018W4D): export the
        # new context size so start-llama.sh overrides the models.ini value
        # for the local model, plus the local model's preset name so the
        # override targets the right section.
        os.environ["LLAMA_CTX_SIZE"] = str(int(ctx_size))
        model_name = getattr(srv, "current_model", None) or server_config.get(
            "local_model_name"
        )
        if model_name:
            os.environ["LLAMA_CTX_MODEL"] = str(model_name)

    # Determine which model to reload.
    router_mode = bool(server_config.get("llama_router_mode", False))
    current_model = getattr(srv, "current_model", None)

    try:
        if router_mode:
            # Router mode: start llama-server with no specific model.
            srv.llama_process = srv.start_llama_server(None)
            if srv.llama_process is None:
                srv.logger.error(
                    "restart_services: failed to start router-mode llama-server"
                )
                return False

            timeout = int(server_config.get("llama_startup_timeout", 300) or 300)
            if not await srv.wait_for_llama_server(timeout):
                srv.logger.error(
                    "restart_services: router-mode llama-server did not become ready"
                )
                srv.stop_llama_server()
                return False

            # Reload current model if we know it.
            if current_model:
                if not await srv.router_load_model(current_model):
                    srv.logger.warning(
                        "restart_services: failed to reload model %s",
                        current_model,
                    )

            srv.backend_ready = True
            # LP-0MUCEFCAT005NFNN: a router-mode restart just reloaded the
            # model cold — arm the cold window so the post-restart
            # thundering-herd is admission-controlled.
            _note_model_loaded_cold_start()
            srv.logger.info(
                "restart_services: router-mode restart complete (%d slots)",
                slot_count,
            )
            # Restart TTS server if it was running before the restart.
            if tts_was_running:
                srv.logger.info("restart_services: restarting TTS server")
                proc = start_tts_server()
                srv.tts_process = proc
            return True
        else:
            # Single-model mode: restart with the current model.
            if current_model:
                result = await srv.ensure_model_loaded(current_model)
                srv.backend_ready = result
                if result and tts_was_running:
                    srv.logger.info("restart_services: restarting TTS server")
                    proc = start_tts_server()
                    srv.tts_process = proc
                return result
            else:
                # No model loaded yet — start fresh.
                default_model = srv.config.get("default_model", "Qwen")
                result = await srv.ensure_model_loaded(default_model)
                srv.backend_ready = result
                if result and tts_was_running:
                    srv.logger.info("restart_services: restarting TTS server")
                    proc = start_tts_server()
                    srv.tts_process = proc
                return result
    except Exception:
        srv.logger.exception(
            "restart_services: exception during restart with %d slots",
            slot_count,
        )
        srv.backend_ready = False
        return False


# ---------------------------------------------------------------------------
# Proactive quota poller (LP-0MVF7KEG7007C8MF)
# ---------------------------------------------------------------------------


def start_quota_poller(config: dict | None = None) -> asyncio.Task | None:
    """Start the background OpenCode quota poller.

    The poller periodically refreshes the per-account ``/v1/usage`` snapshot
    (see :mod:`proxy.quota_state`) so routing can consult proactive quota
    state instead of learning about exhaustion reactively from a
    ``GoUsageLimitError``. Best-effort: a failure to start (or a failed poll)
    never breaks startup. When *config* is omitted the active server config is
    used.
    """
    from proxy import quota_state

    if config is None:
        try:
            config = _srv().config
        except Exception:
            config = {}
    return quota_state.start_quota_poller(config)


async def stop_quota_poller() -> None:
    """Cancel the background OpenCode quota poller on shutdown."""
    from proxy import quota_state

    await quota_state.stop_quota_poller()


