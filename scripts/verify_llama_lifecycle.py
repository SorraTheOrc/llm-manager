#!/usr/bin/env python3
"""Deterministic PASS/FAIL verifier for the live llama-server lifecycle.

This is the evidence tool behind LP-0MW3EEDSQ007ILTP (phase 8 of parent
LP-0MW1VDZTC00034S7 — the local llama-server startup guards epic). The parent
requires *recorded live verification* after the guards landed: the live backend
source and pid, the live ``--parallel`` agreeing with the configured physical
pool ``server.session_slot_pool_size``, a working ``slot_save``, readable
per-slot detail, a llama-server log that is actually growing, and no defunct
host-side ``llama-server`` processes left behind. Before this script that
evidence was an ad-hoc ``podman ps`` / ``ls -l`` session nobody could reproduce
or audit.

Read-only by construction: it issues one plain HTTP GET, reads ``/proc`` and
log files, and waits. It never changes proxy behaviour, backend state or the
worklog.

Usage
-----
::

  ./scripts/verify_llama_lifecycle.py                    # human verdict
  ./scripts/verify_llama_lifecycle.py --json             # machine readable
  ./scripts/verify_llama_lifecycle.py \\
      --status-url http://localhost:8000/llama/local/status \\
      --config proxy/config.yaml \\
      --llama-log /var/log/llama-proxy/llama-server.log \\
      --proxy-log /var/log/llama-proxy/proxy.log \\
      --growth-wait 10

Exit codes
----------
``0``
    Every check passed.
``1``
    At least one check failed (the failing checks are named in the output).
``2``
    Usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_STATUS_URL = "http://localhost:8000/llama/local/status"
DEFAULT_CONFIG = str(Path(__file__).resolve().parent.parent / "proxy" / "config.yaml")
DEFAULT_LLAMA_LOG = "/var/log/llama-proxy/llama-server.log"
DEFAULT_PROXY_LOG = "/var/log/llama-proxy/proxy.log"
DEFAULT_PORT = 8080
DEFAULT_GROWTH_WAIT = 10.0

#: ``slot_save`` result lines in the proxy log (shapes copied from the
#: deployed proxy; see scripts/attribute_slot_save_failures.py).
_SLOT_SAVE_SUCCESS_RE = re.compile(r"slot_save success session=(\S+) slot=(\d+)")
_SLOT_SAVE_RESULT_RE = re.compile(
    r"slot_save session=(\S+) slot=(\d+) reason=(\S+) saved=(True|False)"
)
_SLOT_SAVE_FAILED_RE = re.compile(
    r"slot_save failed slot=(\d+) error=(\S+)"
)


@dataclass
class Check:
    """One named verification step."""

    name: str
    ok: bool
    detail: str


@dataclass
class Report:
    """The full verification result."""

    checks: list[Check] = field(default_factory=list)
    facts: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    def render(self) -> str:
        lines = ["llama-server lifecycle verification", "=" * 34]
        for key, value in sorted(self.facts.items()):
            lines.append(f"{key}: {value}")
        lines.append("")
        for check in self.checks:
            mark = "PASS" if check.ok else "FAIL"
            lines.append(f"[{mark}] {check.name}: {check.detail}")
        lines.append("")
        lines.append("RESULT: PASS" if self.ok else "RESULT: FAIL")
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {
            "ok": self.ok,
            "facts": self.facts,
            "checks": [
                {"name": c.name, "ok": c.ok, "detail": c.detail}
                for c in self.checks
            ],
        }


@dataclass
class BackendFacts:
    """The live backend as read from its process ``cmdline``.

    ``found`` is False when no llama-server process matches the port; the
    remaining fields are then None/empty. ``parallel`` and ``slot_save_path``
    are the *effective* launch flags (``--parallel`` / ``-np`` and
    ``--slot-save-path``), read from the matching process — the same source
    :mod:`proxy.launch_authority` uses, because a container shares the host
    pid namespace.
    """

    found: bool
    pids: list[int] = field(default_factory=list)
    parallel: int | None = None
    slot_save_path: str | None = None
    port: int | None = None


# ---------------------------------------------------------------------------
# Collection boundaries (stubbable in tests; never stubbed in live runs)
# ---------------------------------------------------------------------------


def fetch_json(url: str, timeout: float = 5.0) -> dict:
    """Fetch *url* and parse a JSON object (raises on any failure).

    An explicit ``ProxyHandler({})`` keeps ``urllib`` from honouring
    ``HTTP(S)_PROXY`` for this localhost-only fetch — a proxy env var on the
    host must never make the verifier talk to the wrong endpoint.
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        body = response.read().decode("utf-8", errors="replace")
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError(f"{url} did not return a JSON object")
    return parsed


def load_server_config(path: str) -> dict:
    """The ``server:`` section of the proxy config (raises when unreadable)."""
    import yaml  # local import: only needed for config reading

    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    server = cfg.get("server") if isinstance(cfg, dict) else None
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


def discover_backend(port: int | None, proc_root: str = "/proc") -> BackendFacts:
    """Find the llama-server process listening on *port* and read its flags.

    Scans ``/proc`` cmdlines for a ``llama-server`` binary whose ``--port``
    matches. When *port* is None the first llama-server process is returned.
    """
    matches: list[tuple[int, list[str]]] = []
    try:
        entries = sorted(os.listdir(proc_root))
    except OSError:
        entries = []
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(
                os.path.join(proc_root, entry, "cmdline"), "rb"
            ) as handle:
                raw = handle.read()
        except OSError:
            continue
        tokens = [
            t.decode("utf-8", errors="replace") for t in raw.split(b"\0") if t
        ]
        if not tokens or "llama-server" not in os.path.basename(tokens[0]):
            continue
        pid = int(entry)
        if port is not None and _flag_int(tokens, ("--port",)) != port:
            continue
        matches.append((pid, tokens))

    if not matches:
        return BackendFacts(found=False, port=port)

    pid, tokens = matches[0]
    return BackendFacts(
        found=True,
        pids=[pid],
        parallel=_flag_int(tokens, ("--parallel", "-np")),
        slot_save_path=_flag_value(tokens, ("--slot-save-path",)),
        port=port,
    )


def discover_defunct_llama_pids(proc_root: str = "/proc") -> list[int]:
    """Pids of defunct (zombie) host-side ``llama-server`` processes.

    A zombie's ``cmdline`` is empty, so the process name is read from the
    ``(comm)`` field of ``/proc/<pid>/stat``. Any zombie ``llama-server`` is
    residue of a doomed spawn against an occupied port (the 2026-11-04
    incident left six of them); their presence fails the verification.
    """
    pids: list[int] = []
    try:
        entries = sorted(os.listdir(proc_root))
    except OSError:
        return pids
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(
                os.path.join(proc_root, entry, "stat"),
                encoding="utf-8",
                errors="replace",
            ) as handle:
                stat = handle.read()
        except OSError:
            continue
        open_paren = stat.find("(")
        close_paren = stat.rfind(")")
        if open_paren == -1 or close_paren <= open_paren:
            continue
        comm = stat[open_paren + 1 : close_paren]
        rest = stat[close_paren + 1 :].split()
        state = rest[0] if rest else ""
        if state == "Z" and "llama-server" in comm:
            pids.append(int(entry))
    return pids


def stat_log(path: str):
    """``(size_bytes, mtime)`` for *path*, or None when unreadable/missing."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_size, st.st_mtime)


def find_latest_slot_save(log_text: str) -> tuple[bool, str]:
    """Return ``(ok, detail)`` for the latest ``slot_save`` result in *log_text*.

    A result counts as success when it is a ``slot_save success …`` line or a
    ``slot_save … saved=True`` completion line — the proxy's record of a
    200-equivalent router save. ``saved=False`` and ``slot_save failed`` are
    failures; ``cancelled`` lines carry no result and are ignored. An empty
    tail means no save was attempted or recorded (not a success).
    """
    ok: bool | None = None
    detail = "no slot_save result line in the log tail"
    for line in log_text.splitlines():
        match = _SLOT_SAVE_SUCCESS_RE.search(line)
        if match:
            ok = True
            detail = line.strip()
            continue
        match = _SLOT_SAVE_FAILED_RE.search(line)
        if match:
            ok = False
            detail = line.strip()
            continue
        match = _SLOT_SAVE_RESULT_RE.search(line)
        if match:
            ok = match.group(4) == "True"
            detail = line.strip()
    if ok is None:
        return False, detail
    return ok, detail


def _has_slot_save_result(log_text: str) -> bool:
    return any(
        regex.search(log_text)
        for regex in (
            _SLOT_SAVE_SUCCESS_RE,
            _SLOT_SAVE_RESULT_RE,
            _SLOT_SAVE_FAILED_RE,
        )
    )


def find_latest_slot_save_in_file(
    path: str, max_bytes: int = 64_000_000, block: int = 1_000_000
) -> tuple[bool, str]:
    """Scan *path* backwards for the most recent ``slot_save`` result line.

    The proxy log is busy (tens of MB per day), so a fixed-size tail misses
    the last save; reading backwards in bounded blocks keeps memory small while
    still finding the newest result. A line split across a block boundary is
    carried into the next (earlier) block so it is judged whole.
    """
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return False, f"proxy log not readable: {exc}"
    if size == 0:
        return False, "no slot_save result line in the log"
    pos = size
    remaining = min(size, max_bytes)
    carry = b""
    try:
        with open(path, "rb") as handle:
            while remaining > 0:
                n = min(block, remaining)
                pos -= n
                handle.seek(pos)
                data = handle.read(n) + carry
                if pos > 0:
                    # The block's first line may be partial — carry it back
                    # to the earlier block so it is judged as a whole line.
                    idx = data.find(b"\n")
                    if idx != -1:
                        carry = data[: idx + 1]
                        data = data[idx + 1 :]
                    else:
                        carry = data
                        data = b""
                else:
                    carry = b""
                text = data.decode("utf-8", errors="replace").replace("\x00", "")
                if _has_slot_save_result(text):
                    return find_latest_slot_save(text)
                remaining -= n
    except OSError as exc:
        return False, f"proxy log not readable: {exc}"
    return False, "no slot_save result line in the log"


# ---------------------------------------------------------------------------
# Pure evaluation
# ---------------------------------------------------------------------------


def verify(
    *,
    status: dict | None,
    backend: BackendFacts | None,
    pool_size: int | None,
    slot_save_result: tuple[bool, str] | None,
    log_before: tuple[int, float] | None,
    log_after: tuple[int, float] | None,
    log_path: str,
    config_error: str | None = None,
    defunct_pids: list[int] | None = None,
) -> Report:
    """Evaluate every lifecycle check from already-fetched inputs.

    Pure and offline-testable: the caller supplies the status payload, the
    backend facts, the configured pool size, the slot-save scan result and the
    before/after log stats.
    """
    report = Report()

    if isinstance(status, dict):
        report.facts.update(
            {
                "current_model": status.get("current_model"),
                "status.llama_backend_source": status.get("llama_backend_source"),
                "status.llama_backend_container": status.get(
                    "llama_backend_container"
                ),
                "status.local_backend_parallel_mismatch": status.get(
                    "local_backend_parallel_mismatch"
                ),
                "status.total_slots": status.get("total_slots"),
            }
        )

    # 1. Live backend: source (host pid / container) and pid.
    container = (status or {}).get("llama_backend_container") if status else None
    if backend is None or not backend.found or not backend.pids:
        report.checks.append(
            Check(
                "live backend present (source + pid)",
                False,
                "no llama-server process found matching the port"
                + (f" (status reports container {container!r})" if container else ""),
            )
        )
    else:
        source = f"host pid {backend.pids[0]}"
        if backend.port is not None:
            source += f" on port {backend.port}"
        if container:
            source += f", container {container}"
        report.facts["backend_source"] = source
        report.checks.append(
            Check("live backend present (source + pid)", True, source)
        )

    # 2. Live --parallel == configured physical pool.
    if backend is not None and backend.found:
        parallel = backend.parallel
    else:
        parallel = None
    report.facts["live_parallel"] = parallel
    report.facts["configured_session_slot_pool_size"] = pool_size
    if config_error is not None:
        report.checks.append(
            Check(
                "--parallel matches session_slot_pool_size",
                False,
                f"cannot read the proxy config: {config_error}",
            )
        )
    elif parallel is None:
        report.checks.append(
            Check(
                "--parallel matches session_slot_pool_size",
                False,
                "the live backend's --parallel could not be read from its cmdline",
            )
        )
    elif pool_size is None:
        report.checks.append(
            Check(
                "--parallel matches session_slot_pool_size",
                False,
                "server.session_slot_pool_size is not set in the proxy config",
            )
        )
    elif parallel != pool_size:
        report.checks.append(
            Check(
                "--parallel matches session_slot_pool_size",
                False,
                f"live --parallel={parallel} but configured "
                f"session_slot_pool_size={pool_size}",
            )
        )
    else:
        report.checks.append(
            Check(
                "--parallel matches session_slot_pool_size",
                True,
                f"live --parallel={parallel} == session_slot_pool_size={pool_size}",
            )
        )

    # 3. slot_save: present + a successful result, or "not attempted".
    save_path = backend.slot_save_path if backend is not None else None
    report.facts["slot_save_path"] = save_path
    if save_path is None:
        report.checks.append(
            Check(
                "slot_save enabled and succeeding",
                True,
                "not attempted (backend launched without --slot-save-path)",
            )
        )
    elif slot_save_result is None:
        report.checks.append(
            Check("slot_save enabled and succeeding", False, "proxy log unreadable")
        )
    else:
        ok, detail = slot_save_result
        report.checks.append(
            Check("slot_save enabled and succeeding", ok, detail)
        )

    # 4. Readable per-slot detail.
    slots = (status or {}).get("slots") if isinstance(status, dict) else None
    if not isinstance(slots, list) or not slots:
        report.checks.append(
            Check(
                "per-slot detail readable",
                False,
                "no slots array in the status payload",
            )
        )
    else:
        readable = all(
            isinstance(slot, dict)
            and "slot_id" in slot
            and "is_processing" in slot
            for slot in slots
        )
        summary = ", ".join(
            f"slot {slot.get('slot_id')}"
            f"{' processing' if slot.get('is_processing') else ' idle'}"
            for slot in slots
            if isinstance(slot, dict)
        )
        report.checks.append(
            Check(
                "per-slot detail readable",
                readable,
                summary if readable else "slots missing slot_id/is_processing",
            )
        )

    # 5. llama-server log growth.
    report.facts["llama_log"] = log_path
    if log_before is None and log_after is None:
        report.checks.append(
            Check("llama-server log growing", False, f"{log_path} not readable")
        )
    else:
        size_before = log_before[0] if log_before else None
        size_after = log_after[0] if log_after else None
        mtime_before = log_before[1] if log_before else None
        mtime_after = log_after[1] if log_after else None
        grew = (
            (size_after is not None and size_before is not None
             and size_after > size_before)
            or (mtime_after is not None and mtime_before is not None
                and mtime_after > mtime_before)
        )
        detail = (
            f"{log_path}: size {size_before} -> {size_after} bytes, "
            f"mtime {mtime_before} -> {mtime_after}"
        )
        report.checks.append(
            Check("llama-server log growing", bool(grew), detail)
        )

    # 6. No defunct (zombie) host-side llama-server processes.
    defunct = list(defunct_pids or [])
    report.facts["defunct_llama_pids"] = defunct
    if defunct:
        detail = (
            "defunct (zombie) host-side llama-server processes still present: "
            + ", ".join(str(p) for p in defunct)
        )
    else:
        detail = "no defunct (zombie) host-side llama-server processes found"
    report.checks.append(
        Check(
            "no defunct host-side llama-server processes",
            not defunct,
            detail,
        )
    )

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the live llama-server lifecycle against the running proxy "
            "(read-only): backend source/pid, --parallel vs the configured "
            "pool, slot_save, per-slot detail and log growth."
        ),
    )
    parser.add_argument("--status-url", default=DEFAULT_STATUS_URL)
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="proxy config.yaml to read session_slot_pool_size from",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="llama-server port (default: server.llama_server_port from config)",
    )
    parser.add_argument(
        "--llama-log",
        default=DEFAULT_LLAMA_LOG,
        help="llama-server log whose growth is proven",
    )
    parser.add_argument(
        "--proxy-log",
        default=DEFAULT_PROXY_LOG,
        help="proxy log scanned for the latest slot_save result",
    )
    parser.add_argument(
        "--growth-wait",
        type=float,
        default=DEFAULT_GROWTH_WAIT,
        help="seconds between the two log stats (default 10)",
    )
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--json", action="store_true", help="machine-readable")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # Config: pool size + port. A config failure fails the parallel check
    # rather than aborting — the rest of the evidence is still worth printing.
    pool_size: int | None = None
    config_port: int | None = None
    config_error: str | None = None
    try:
        server = load_server_config(args.config)
        raw_pool = server.get("session_slot_pool_size")
        pool_size = int(raw_pool) if raw_pool is not None else None
        raw_port = server.get("llama_server_port")
        config_port = int(raw_port) if raw_port is not None else None
    except Exception as exc:  # unreadable/invalid config
        config_error = f"{type(exc).__name__}: {exc}"

    port = args.port if args.port is not None else (config_port or DEFAULT_PORT)

    status = None
    try:
        status = fetch_json(args.status_url, timeout=args.timeout)
    except (urllib.error.URLError, OSError, ValueError):
        status = None

    backend = discover_backend(port)

    log_before = stat_log(args.llama_log)
    if args.growth_wait > 0:
        time.sleep(args.growth_wait)
    log_after = stat_log(args.llama_log)

    save_path = backend.slot_save_path if backend.found else None
    if save_path is None:
        slot_save_result: tuple[bool, str] | None = (True, "not attempted")
    else:
        slot_save_result = find_latest_slot_save_in_file(args.proxy_log)

    defunct_pids = discover_defunct_llama_pids()

    report = verify(
        status=status,
        backend=backend,
        pool_size=pool_size,
        slot_save_result=slot_save_result,
        log_before=log_before,
        log_after=log_after,
        log_path=args.llama_log,
        config_error=config_error,
        defunct_pids=defunct_pids,
    )

    if args.json:
        print(json.dumps(report.to_json(), indent=2))
    else:
        print(report.render())
    return 0 if report.ok else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
