"""Launch authority: inspect the live backend before any adopt-or-spawn.

LP-0MW3EE9Y1001Q65O (2026-11-04 incident). ``_try_adopt_running_llama_server``
decided ownership from ``proxy/.llama_server_signature.json`` alone, and
``start_llama_server`` spawned unconditionally. When a container started
outside the lifecycle held port 8080 the proxy adopted a server it did not
start and then spawned doomed host-side processes against the busy port (six
``<defunct> llama-server`` entries).

This module is the single authority check: :func:`inspect_running_backend`
reads the **live** listener (host or container) and classifies it as
``absent``, ``lifecycle`` or ``foreign``; :func:`check_launch_authority` is
the gate the adopt-or-spawn call sites consult. A *foreign* backend — a
container-launched or otherwise untracked listener, or a recorded signature /
merged-config-hash disagreement that cannot prove lifecycle ownership — is
never adopted and never taken over: the proxy refuses to spawn, logs one
ERROR naming the port, pid/container, physical slot pool and live
``--parallel``, sets the sticky ``local_backend_foreign`` flag and leaves the
running process untouched. Remote providers keep serving; the local tier
fails closed.

LP-0MW3EEAJ9002HQMQ adds the slot-geometry assertion: the live ``--parallel``
must equal the configured PHYSICAL pool ``server.session_slot_pool_size``
(never the virtual pool). A disagreement sets the sticky
``local_backend_parallel_mismatch`` flag, logs one ERROR naming both values,
the pid and the port, and refuses local dispatch; the
``server.llama_parallel_mismatch_policy`` knob selects ``fail_local``
(default) or ``abort``.

Reuses the existing container-aware helpers (``proxy.backend_rss`` and
``proxy.lifecycle._find_pid_on_port``) rather than duplicating them: the
container shares the host pid namespace, so the effective flags are read from
the process ``cmdline`` for both host and container backends.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

SOURCE_ABSENT = "absent"
SOURCE_LIFECYCLE = "lifecycle"
SOURCE_FOREIGN = "foreign"

#: ``server.llama_parallel_mismatch_policy`` values (LP-0MW3EEAJ9002HQMQ).
#: ``fail_local`` (the default, producer-confirmed 2026-11-05) fails the local
#: tier — sticky flag + one ERROR + local dispatch refused — and keeps the
#: proxy up for remote routing. ``abort`` additionally raises ``RuntimeError``
#: at the assertion site to fail the backend startup phase; it is an explicit
#: operator opt-in only. There is no ``adopt`` value: adopting a server whose
#: slot geometry contradicts the configured pool cannot be made correct at
#: runtime, so it is never offered.
POLICY_FAIL_LOCAL = "fail_local"
POLICY_ABORT = "abort"
POLICY_VALID = (POLICY_FAIL_LOCAL, POLICY_ABORT)


@dataclass
class BackendInspection:
    """Verdict of the live-listener inspection.

    ``source`` is ``"absent"`` (nothing listening on the port), ``"lifecycle"``
    (this proxy spawned it or a matching signature plus agreeing live flags
    prove ownership) or ``"foreign"`` (anything else — refused).
    """

    present: bool
    pids: list[int] = field(default_factory=list)
    container: str | None = None
    parallel: int | None = None
    slot_save_path: str | None = None
    lifecycle_owned: bool = False
    source: str = SOURCE_ABSENT
    # Reporting context (port + configured pool sizes).
    port: int | None = None
    physical_slot_count: int | None = None
    virtual_slot_enabled: bool = False
    virtual_slot_pool_size: int | None = None


def _server_config(srv) -> dict:
    config = getattr(srv, "config", None)
    if not isinstance(config, dict):
        return {}
    server = config.get("server", {})
    return server if isinstance(server, dict) else {}


def _flag_value(tokens: list[str], names: tuple[str, ...]) -> str | None:
    """Value of the first flag in *names*, supporting ``--flag value`` and
    ``--flag=value`` forms. ``None`` when absent."""
    for i, token in enumerate(tokens):
        for name in names:
            if token == name:
                if i + 1 < len(tokens):
                    return tokens[i + 1]
                return None
            if token.startswith(name + "="):
                return token[len(name) + 1 :]
    return None


def _flag_int(tokens: list[str], names: tuple[str, ...]) -> int | None:
    raw = _flag_value(tokens, names)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _discover_port_pids(port: int) -> list[int]:
    """Union of the port-holder lookup and llama-server discovery (deduped)."""
    import proxy.backend_rss as backend_rss
    import proxy.lifecycle as lifecycle

    candidates: list = []
    try:
        held = lifecycle._find_pid_on_port(port)
    except Exception:
        held = None
    if isinstance(held, list):
        candidates.extend(held)
    elif held is not None:
        candidates.append(held)
    try:
        candidates.extend(backend_rss.discover_llama_pids(port))
    except Exception:
        pass

    pids: list[int] = []
    for pid in candidates:
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            continue
        if pid not in pids:
            pids.append(pid)
    return pids


def _resolve_container(srv) -> str | None:
    try:
        import proxy.backend_rss as backend_rss

        name = backend_rss.container_name(srv)
    except Exception:
        return None
    if not name:
        return None
    name = str(name).strip()
    return name or None


def _signature_matches_live(
    server_config: dict,
    cmdline_tokens: list[str],
    parallel: int | None,
) -> bool:
    """True when a recorded signature plus agreeing live flags prove ownership.

    A signature match alone is never enough: the live process flags (model and
    ``--parallel``) must agree with the recorded launch, and the recorded
    merged-config hash must still match the effective config.
    """
    import proxy.lifecycle as lifecycle

    try:
        signature = lifecycle._read_llama_server_signature()
    except Exception:
        signature = None
    if not isinstance(signature, dict):
        return False

    router_cfg = bool(server_config.get("llama_router_mode", False))
    if bool(signature.get("router_mode")) != router_cfg:
        return False

    recorded_sha = signature.get("config_sha256")
    if recorded_sha is not None:
        try:
            current_sha = lifecycle._config_file_sha256()
        except Exception:
            return False
        if recorded_sha != current_sha:
            return False

    if parallel is None:
        return False
    try:
        recorded_parallel = int(signature.get("parallel") or 0)
    except (TypeError, ValueError):
        return False
    if recorded_parallel != parallel:
        return False

    if not router_cfg:
        recorded_model = str(signature.get("model") or "").strip()
        live_model = _flag_value(cmdline_tokens, ("--model", "--model-alias"))
        if not recorded_model or not live_model or recorded_model != live_model:
            return False
    return True


def _is_lifecycle_owned(
    srv,
    server_config: dict,
    pids: list[int],
    cmdline_tokens: list[str],
    parallel: int | None,
) -> bool:
    """Ownership is proven by the tracked handle or signature + live flags."""
    proc = getattr(srv, "llama_process", None)
    if proc is not None:
        try:
            pid = int(getattr(proc, "pid", 0) or 0)
            adopted = bool(getattr(proc, "adopted", False))
            alive = pid > 0 and not adopted and proc.poll() is None
        except Exception:
            alive = False
        if alive and pid in pids:
            return True
    return _signature_matches_live(server_config, cmdline_tokens, parallel)


def inspect_running_backend(srv) -> BackendInspection:
    """Inspect the live listener on the configured llama-server port.

    Never raises for a missing/unreadable process: an absent listener yields
    ``present=False, source="absent"``.
    """
    server_config = _server_config(srv)
    try:
        port = int(server_config.get("llama_server_port", 8080) or 8080)
    except (TypeError, ValueError):
        port = 8080
    try:
        physical = int(server_config.get("session_slot_pool_size", 1) or 1)
    except (TypeError, ValueError):
        physical = None
    virtual_enabled = bool(server_config.get("session_virtual_slot_enabled", False))
    virtual_pool = server_config.get("session_virtual_slot_pool_size")
    try:
        virtual_pool = int(virtual_pool) if virtual_pool is not None else None
    except (TypeError, ValueError):
        virtual_pool = None

    pids = _discover_port_pids(port)
    if not pids:
        return BackendInspection(
            present=False,
            pids=[],
            container=None,
            parallel=None,
            slot_save_path=None,
            lifecycle_owned=False,
            source=SOURCE_ABSENT,
            port=port,
            physical_slot_count=physical,
            virtual_slot_enabled=virtual_enabled,
            virtual_slot_pool_size=virtual_pool,
        )

    import proxy.backend_rss as backend_rss

    cmdline = ""
    try:
        cmdline = backend_rss._cmdline(pids[0]) or ""
    except Exception:
        cmdline = ""
    tokens = cmdline.split()
    parallel = _flag_int(tokens, ("--parallel", "-np"))
    slot_save_path = _flag_value(tokens, ("--slot-save-path",))
    container = _resolve_container(srv)

    lifecycle_owned = _is_lifecycle_owned(
        srv, server_config, pids, tokens, parallel
    )
    return BackendInspection(
        present=True,
        pids=pids,
        container=container,
        parallel=parallel,
        slot_save_path=slot_save_path,
        lifecycle_owned=lifecycle_owned,
        source=SOURCE_LIFECYCLE if lifecycle_owned else SOURCE_FOREIGN,
        port=port,
        physical_slot_count=physical,
        virtual_slot_enabled=virtual_enabled,
        virtual_slot_pool_size=virtual_pool,
    )


def _server_section(config) -> dict:
    """The ``server`` section of an effective config dict ({} when absent)."""
    if not isinstance(config, dict):
        return {}
    server = config.get("server", {})
    return server if isinstance(server, dict) else {}


def llama_parallel_mismatch_policy(config) -> str:
    """Resolved ``server.llama_parallel_mismatch_policy`` (default ``fail_local``).

    Unknown or missing values fall back to ``fail_local`` — an invalid knob
    must never widen the blast radius to a proxy abort.
    """
    raw = _server_section(config).get("llama_parallel_mismatch_policy")
    policy = str(raw or "").strip().lower()
    return policy if policy in POLICY_VALID else POLICY_FAIL_LOCAL


def parallel_mismatch(inspection: BackendInspection, config) -> str | None:
    """Pure check: the live ``--parallel`` vs the PHYSICAL slot pool.

    Returns a human-readable mismatch description naming the live value, the
    configured ``session_slot_pool_size``, the live pid(s) and the port — or
    ``None`` when there is nothing to assert (no listener, unknown live
    ``--parallel`` or unknown pool) or when the values agree.

    The comparison is against the **physical** pool
    ``server.session_slot_pool_size`` only: since LP-0MXNUGC3H006THEC the
    virtual-slot scheduler multiplexes 8 logical slots over the 4 physical
    ones and ``--parallel`` encodes only the physical pool — the virtual pool
    size is never compared (re-scoped 2026-12-30).
    """
    if not inspection.present or inspection.parallel is None:
        return None
    physical: int | None = None
    raw = _server_section(config).get("session_slot_pool_size")
    try:
        physical = int(raw) if raw is not None else None
    except (TypeError, ValueError):
        physical = None
    if physical is None or inspection.parallel == physical:
        return None
    pid_text = ",".join(str(p) for p in inspection.pids) or "unknown"
    port = inspection.port if inspection.port is not None else "unknown"
    return (
        f"live llama-server --parallel={inspection.parallel} (pid {pid_text}, "
        f"port {port}) differs from configured session_slot_pool_size="
        f"{physical}"
    )


def report_parallel_mismatch(
    srv, inspection: BackendInspection, message: str
) -> None:
    """Set the sticky ``local_backend_parallel_mismatch`` flag + one ERROR.

    The local tier fails closed: local dispatch is refused until the proxy is
    restarted with an agreeing backend. Remote providers keep serving
    (policy ``fail_local``, the shipped default).
    """
    try:
        srv.local_backend_parallel_mismatch = True
    except Exception:
        pass
    logger = getattr(srv, "logger", None)
    if logger is None or not hasattr(logger, "error"):
        logger = logging.getLogger("llama-proxy")
    full = (
        f"llama-server slot-geometry mismatch: {message}; sticky flag "
        "local_backend_parallel_mismatch set — local dispatch refused "
        "(launch authority)"
    )
    try:
        logger.error(full)
    except Exception:
        pass


def check_parallel_authority(srv) -> bool:
    """Assert the live backend's ``--parallel`` equals the physical pool.

    Returns True when there is nothing to assert (absent listener, unknown
    live ``--parallel`` or unknown pool) or when the values agree. On
    disagreement: one ERROR, the sticky ``local_backend_parallel_mismatch``
    flag and False (local dispatch refused). Under policy ``abort`` a
    ``RuntimeError`` is raised instead of returning False, failing the
    backend startup phase (operator opt-in). Inspection errors propagate —
    the caller decides whether to fail open.
    """
    inspection = inspect_running_backend(srv)
    message = parallel_mismatch(inspection, getattr(srv, "config", None))
    if message is None:
        return True
    report_parallel_mismatch(srv, inspection, message)
    if (
        llama_parallel_mismatch_policy(getattr(srv, "config", None))
        == POLICY_ABORT
    ):
        raise RuntimeError(message)
    return False


def check_slot_persistence_authority(srv) -> bool:
    """Assert the live backend carries ``--slot-save-path`` when configured.

    LP-0MW3EECKY0083S7L: a launch outside the lifecycle (the 2026-11-04
    container) may skip ``LLAMA_SLOT_SAVE_PATH``, so the server comes up
    without ``--slot-save-path`` and every ``slot_save`` answers 501. The
    decided behaviour keeps slot persistence **enabled** and makes a backend
    without the flag an explicit, one-shot condition instead of a
    per-request warning: when ``server.session_slot_save_path`` is configured
    and the live backend's ``--slot-save-path`` is absent (or disagrees), set
    ``srv.slot_persistence_disabled`` and log exactly one WARNING naming the
    backend and the expected path; save/restore are then never attempted for
    that backend generation. A matching flag leaves persistence enabled.

    Returns True when persistence stays enabled — nothing configured, no live
    listener yet (the spawn path forwards the env var), or a matching flag.
    Inspection errors fail open (True): an unreadable backend must never
    disable persistence on assumption.
    """
    server_config = _server_config(srv)
    configured = server_config.get("session_slot_save_path")
    if not configured:
        return True
    try:
        inspection = inspect_running_backend(srv)
    except Exception:
        return True
    if not inspection.present:
        return True
    if inspection.slot_save_path is not None and str(
        inspection.slot_save_path
    ) == str(configured):
        return True
    # Absent or mismatched flag: make the condition explicit and visible.
    try:
        srv.slot_persistence_disabled = True
    except Exception:
        pass
    pid_text = ",".join(str(p) for p in inspection.pids) or "unknown"
    holder = (
        f"container {inspection.container}"
        if inspection.container
        else "host process"
    )
    condition = (
        "was launched without --slot-save-path"
        if inspection.slot_save_path is None
        else f"was launched with --slot-save-path="
        f"{inspection.slot_save_path} (expected {configured})"
    )
    message = (
        f"slot persistence disabled: live llama-server (port={inspection.port}, "
        f"{holder}, pid {pid_text}) {condition} while "
        f"server.session_slot_save_path={configured} is configured — "
        f"--slot-save-path must be passed at llama-server launch; slot "
        f"save/restore will not be attempted for this backend generation"
    )
    logger = getattr(srv, "logger", None)
    if logger is None or not hasattr(logger, "warning"):
        logger = logging.getLogger("llama-proxy")
    try:
        logger.warning(message)
    except Exception:
        pass
    return False


def record_verdict(srv, inspection: BackendInspection) -> None:
    """Publish the latest inspection verdict on *srv* (for /health + status).

    ``local_backend_foreign`` is sticky: once a foreign backend has been
    detected it is never cleared without a proxy restart.
    """
    try:
        srv.llama_backend_source = inspection.source
        srv.llama_backend_container = inspection.container
        if inspection.source == SOURCE_FOREIGN:
            srv.local_backend_foreign = True
    except Exception:
        pass


def report_foreign_backend(srv, inspection: BackendInspection) -> None:
    """Log one ERROR naming the foreign holder and set the sticky flag."""
    record_verdict(srv, inspection)
    port = inspection.port
    if port is None:
        try:
            port = int(_server_config(srv).get("llama_server_port", 8080) or 8080)
        except (TypeError, ValueError):
            port = 8080
    holder = (
        f"container {inspection.container}"
        if inspection.container
        else "host process"
    )
    pid_text = ",".join(str(p) for p in inspection.pids) or "unknown"
    parallel_text = (
        "unknown" if inspection.parallel is None else str(inspection.parallel)
    )
    parts = [
        f"Foreign llama-server backend on port {port} ({holder}, pid {pid_text}):",
        "refusing to adopt or spawn (launch authority); local tier disabled.",
        f"physical slot pool={inspection.physical_slot_count}",
        f"live --parallel={parallel_text}",
        f"--slot-save-path={inspection.slot_save_path or 'unset'}",
    ]
    if inspection.virtual_slot_enabled:
        parts.append(
            f"virtual slot pool={inspection.virtual_slot_pool_size}"
        )
    message = " ".join(parts)
    logger = getattr(srv, "logger", None)
    if logger is None or not hasattr(logger, "error"):
        logger = logging.getLogger("llama-proxy")
    try:
        logger.error(message)
    except Exception:
        pass


def check_launch_authority(srv) -> bool:
    """Adopt-or-spawn gate. Returns True when the lifecycle may proceed.

    Inspects the live listener; records the verdict on *srv*; a foreign
    backend is reported (one ERROR, sticky flag) and refused. Fail-open only
    when the inspection itself cannot run.
    """
    try:
        inspection = inspect_running_backend(srv)
    except Exception:
        return True
    if inspection.source == SOURCE_FOREIGN:
        report_foreign_backend(srv, inspection)
        return False
    record_verdict(srv, inspection)
    # LP-0MW3EEAJ9002HQMQ: a lifecycle-owned backend must also agree with the
    # configured PHYSICAL slot pool — ownership proves the launch was recorded,
    # not that the live ``--parallel`` still matches ``session_slot_pool_size``.
    message = parallel_mismatch(inspection, getattr(srv, "config", None))
    if message is not None:
        report_parallel_mismatch(srv, inspection, message)
        return False
    return True
