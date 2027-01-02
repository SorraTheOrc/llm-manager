#!/usr/bin/env python3
"""Tests for ``scripts/verify_llama_lifecycle.py`` (LP-0MW3EEDSQ007ILTP).

Phase 8 of parent LP-0MW1VDZTC00034S7: the live-evidence verifier behind the
startup-guard epic. These tests drive the verifier entirely with **stubbed
inputs** — synthetic status payloads, fake ``BackendFacts`` and canned log
stats — so they never touch the live proxy, ``/proc`` or
``/var/log/llama-proxy``. They assert the observable contract the acceptance
criteria name:

* exit 0 on a healthy stack (``--parallel`` agreeing with the configured
  physical pool, a successful ``slot_save``, readable per-slot detail, a
  growing llama-server log and no defunct host-side ``llama-server``
  processes);
* exit 1 on a ``--parallel`` / ``session_slot_pool_size`` mismatch;
* exit 1 on a non-growing llama-server log;
* exit 1 when a defunct (zombie) host-side ``llama-server`` process is
  present;
* the ``slot_save`` check reporting "not attempted" (and passing) when the
  backend was launched without ``--slot-save-path``;
* exit 1 when the backend cannot be found at all or the status endpoint is
  unreachable.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "verify_llama_lifecycle.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "verify_llama_lifecycle", SCRIPT
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def vl():
    """The verifier module under test (imported once per module)."""
    return _load_module()


# ---------------------------------------------------------------------------
# Synthetic input builders
# ---------------------------------------------------------------------------


def healthy_status(*, parallel_slots: int = 4) -> dict:
    """A ``/llama/local/status`` payload from a healthy stack."""
    return {
        "current_model": "Qwen",
        "llama_server_running": True,
        "llama_backend_source": "lifecycle",
        "llama_backend_container": None,
        "local_backend_parallel_mismatch": False,
        "total_slots": parallel_slots,
        "slots": [
            {
                "slot_id": i,
                "is_processing": i == 0,
                "n_decoded": 100 if i == 0 else 0,
            }
            for i in range(parallel_slots)
        ],
    }


def healthy_backend(mod, parallel: int = 4, slot_save_path: str | None = "/srv/slot-cache"):
    return mod.BackendFacts(
        found=True,
        pids=[4242],
        parallel=parallel,
        slot_save_path=slot_save_path,
        port=8080,
    )


HEALTHY_PROXY_LOG = (
    "2026-12-31 18:16:23,621 - INFO - slot_save session=herdr-17 slot=0 "
    "reason=turn_completion saved=True source=completion\n"
    "2026-12-31 18:18:55,380 - INFO - slot_save success session=herdr-17 slot=0\n"
)

GROWING_STATS = [(1000, 100.0), (1500, 105.0)]
STALLED_STATS = [(1000, 100.0), (1000, 100.0)]


def _stub(
    mod,
    monkeypatch,
    *,
    status=None,
    backend=None,
    pool_size=4,
    proxy_log=HEALTHY_PROXY_LOG,
    stats=None,
    config_error=None,
    defunct_pids=None,
):
    """Replace every collection boundary of ``main`` with a stub.

    ``stats`` is consumed one entry per ``stat_log`` call (before, after).
    ``defunct_pids`` is the stubbed ``/proc`` zombie scan result (default []).
    """
    stats = list(stats if stats is not None else GROWING_STATS)
    status_payload = healthy_status() if status is None else status

    monkeypatch.setattr(
        mod,
        "fetch_json",
        lambda url, timeout=5.0: (
            dict(status_payload) if "status" in url else (_ for _ in ()).throw(
                OSError("unexpected url")
            )
        ),
    )

    def _load_config(path):
        if config_error is not None:
            raise config_error
        return {"session_slot_pool_size": pool_size, "llama_server_port": 8080}

    monkeypatch.setattr(mod, "load_server_config", _load_config)
    monkeypatch.setattr(
        mod,
        "discover_backend",
        lambda port: backend if backend is not None else healthy_backend(mod),
    )
    monkeypatch.setattr(
        mod,
        "find_latest_slot_save_in_file",
        lambda path, **kw: mod.find_latest_slot_save(proxy_log),
    )
    monkeypatch.setattr(
        mod, "stat_log", lambda path: stats.pop(0) if stats else None
    )
    monkeypatch.setattr(
        mod,
        "discover_defunct_llama_pids",
        lambda proc_root="/proc": list(defunct_pids or []),
    )


def _argv(**extra):
    argv = ["--status-url", "http://localhost:8000/llama/local/status",
            "--growth-wait", "0", "--json"]
    for key, value in extra.items():
        argv.append(f"--{key.replace('_', '-')}")
        if value is not None:
            argv.append(str(value))
    return argv


# ---------------------------------------------------------------------------
# CLI contract: exit codes on the acceptance-criteria scenarios
# ---------------------------------------------------------------------------


def test_healthy_stack_exits_zero(vl, monkeypatch, capsys):
    _stub(vl, monkeypatch)
    assert vl.main(_argv()) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert all(check["ok"] for check in report["checks"])


def test_parallel_mismatch_exits_nonzero(vl, monkeypatch, capsys):
    # Live backend launched with --parallel 2 while the configured physical
    # pool is 4 — the exact disagreement LP-0MW3EEAJ9002HQMQ guards against.
    _stub(vl, monkeypatch, backend=healthy_backend(vl, parallel=2))
    assert vl.main(_argv()) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    failed = [c["name"] for c in report["checks"] if not c["ok"]]
    assert any("parallel" in name for name in failed)


def test_non_growing_log_exits_nonzero(vl, monkeypatch, capsys):
    _stub(vl, monkeypatch, stats=STALLED_STATS)
    assert vl.main(_argv()) == 1
    report = json.loads(capsys.readouterr().out)
    failed = [c["name"] for c in report["checks"] if not c["ok"]]
    assert any("growing" in name for name in failed)


def test_missing_slot_save_path_reports_not_attempted(vl, monkeypatch, capsys):
    # A backend without --slot-save-path has nothing to verify: the check
    # passes as "not attempted" rather than failing the stack.
    _stub(
        vl, monkeypatch,
        backend=healthy_backend(vl, slot_save_path=None),
        proxy_log="",
    )
    assert vl.main(_argv()) == 0
    report = json.loads(capsys.readouterr().out)
    slot_check = next(
        c for c in report["checks"] if "slot_save" in c["name"]
    )
    assert slot_check["ok"] is True
    assert "not attempted" in slot_check["detail"]


def test_enabled_slot_save_without_success_exits_nonzero(
    vl, monkeypatch, capsys
):
    _stub(vl, monkeypatch, proxy_log="2026-12-31 18:00:00 - INFO - nothing here\n")
    assert vl.main(_argv()) == 1
    report = json.loads(capsys.readouterr().out)
    failed = [c["name"] for c in report["checks"] if not c["ok"]]
    assert any("slot_save" in name for name in failed)


def test_backend_not_found_exits_nonzero(vl, monkeypatch, capsys):
    _stub(
        vl, monkeypatch,
        backend=vl.BackendFacts(
            found=False, pids=[], parallel=None, slot_save_path=None, port=8080
        ),
    )
    assert vl.main(_argv()) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False


def test_unreachable_status_exits_nonzero(vl, monkeypatch, capsys):
    def _fail(url, timeout=5.0):
        raise OSError("connection refused")

    monkeypatch.setattr(vl, "fetch_json", _fail)
    monkeypatch.setattr(
        vl, "load_server_config", lambda path: {"session_slot_pool_size": 4}
    )
    monkeypatch.setattr(vl, "discover_backend", lambda port: healthy_backend(vl))
    monkeypatch.setattr(
        vl,
        "find_latest_slot_save_in_file",
        lambda path, **kw: vl.find_latest_slot_save(""),
    )
    monkeypatch.setattr(
        vl, "discover_defunct_llama_pids", lambda proc_root="/proc": []
    )
    stats = iter(GROWING_STATS)
    monkeypatch.setattr(vl, "stat_log", lambda path: next(stats))
    assert vl.main(_argv()) == 1


# ---------------------------------------------------------------------------
# Pure verify(): per-check evaluation from already-fetched inputs
# ---------------------------------------------------------------------------


def _pure_verify(mod, **overrides):
    kwargs = dict(
        status=healthy_status(),
        backend=healthy_backend(mod),
        pool_size=4,
        slot_save_result=(True, "slot_save success session=x slot=0"),
        log_before=(1000, 100.0),
        log_after=(1500, 105.0),
        log_path="/var/log/llama-proxy/llama-server.log",
        defunct_pids=[],
    )
    kwargs.update(overrides)
    return mod.verify(**kwargs)


def test_verify_all_checks_pass(vl):
    report = _pure_verify(vl)
    assert report.ok
    assert len(report.checks) == 6


def test_verify_flags_parallel_mismatch(vl):
    report = _pure_verify(vl, backend=healthy_backend(vl, parallel=2))
    assert not report.ok
    failed = {c.name for c in report.checks if not c.ok}
    assert any("parallel" in name for name in failed)


def test_verify_flags_unknown_parallel(vl):
    report = _pure_verify(vl, backend=healthy_backend(vl, parallel=None))
    assert not report.ok


def test_verify_flags_stalled_log(vl):
    report = _pure_verify(vl, log_after=(1000, 100.0))
    assert not report.ok
    failed = {c.name for c in report.checks if not c.ok}
    assert any("growing" in name for name in failed)


def test_verify_accepts_mtime_only_growth(vl):
    # The log may be rewritten in place at the same size (truncating
    # rotation aside); a newer mtime is still growth evidence.
    report = _pure_verify(vl, log_after=(1000, 200.0))
    assert report.ok


def test_verify_flags_missing_log(vl):
    report = _pure_verify(vl, log_before=None, log_after=None)
    assert not report.ok


def test_verify_flags_unreadable_slots(vl):
    status = healthy_status()
    status["slots"] = [{"slot_id": 0}]  # no is_processing
    report = _pure_verify(vl, status=status)
    assert not report.ok
    failed = {c.name for c in report.checks if not c.ok}
    assert any("slot" in name.lower() for name in failed)


def test_verify_flags_absent_backend_source(vl):
    report = _pure_verify(vl,
        backend=vl.BackendFacts(
            found=False, pids=[], parallel=None, slot_save_path=None, port=8080
        )
    )
    assert not report.ok
    failed = {c.name for c in report.checks if not c.ok}
    assert any("backend" in name for name in failed)


def test_verify_flags_defunct_llama_server_processes(vl):
    report = _pure_verify(vl, defunct_pids=[4321, 4322])
    assert not report.ok
    failed = {c.name: c.detail for c in report.checks if not c.ok}
    assert "no defunct host-side llama-server processes" in failed
    assert "4321" in failed["no defunct host-side llama-server processes"]
    assert report.facts["defunct_llama_pids"] == [4321, 4322]


def test_healthy_stack_reports_no_defunct_processes(vl, monkeypatch, capsys):
    _stub(vl, monkeypatch)
    assert vl.main(_argv()) == 0
    report = json.loads(capsys.readouterr().out)
    check = next(
        c
        for c in report["checks"]
        if c["name"] == "no defunct host-side llama-server processes"
    )
    assert check["ok"] is True
    assert "no defunct" in check["detail"]
    assert report["facts"]["defunct_llama_pids"] == []


def test_defunct_llama_server_exits_nonzero(vl, monkeypatch, capsys):
    _stub(vl, monkeypatch, defunct_pids=[4321])
    assert vl.main(_argv()) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    failed = [c["name"] for c in report["checks"] if not c["ok"]]
    assert "no defunct host-side llama-server processes" in failed


def test_discover_defunct_llama_pids_from_proc_tree(vl, tmp_path):
    proc = tmp_path / "proc"

    def _stat(pid, comm, state):
        entry = proc / str(pid)
        entry.mkdir(parents=True)
        (entry / "stat").write_text(
            f"{pid} ({comm}) {state} 1 1 1 0 -1 4194304 0 0 0 0 0 0 0 0 20 0 1 0\n",
            encoding="utf-8",
        )

    _stat(4321, "llama-server", "Z")   # defunct llama-server -> reported
    _stat(4322, "llama-server", "S")   # live llama-server -> not defunct
    _stat(4323, "bash", "Z")           # defunct non-llama -> ignored
    (proc / "4324").mkdir()              # no stat file -> skipped
    (proc / "notapid").mkdir()           # non-numeric entry -> skipped

    assert vl.discover_defunct_llama_pids(proc_root=str(proc)) == [4321]


# ---------------------------------------------------------------------------
# slot_save log scanning
# ---------------------------------------------------------------------------


def test_find_latest_slot_save_success(vl):
    ok, detail = vl.find_latest_slot_save(HEALTHY_PROXY_LOG)
    assert ok is True
    assert "success" in detail


def test_find_latest_slot_save_saved_true_line(vl):
    log = (
        "2026-12-31 18:10:44,287 - INFO - slot_save session=01a2 slot=0 "
        "reason=turn_completion saved=True source=completion\n"
    )
    ok, _ = vl.find_latest_slot_save(log)
    assert ok is True


def test_find_latest_slot_save_saved_false_is_failure(vl):
    log = (
        "2026-12-31 18:10:44,287 - INFO - slot_save session=01a2 slot=0 "
        "reason=lease_evicted saved=False source=eviction\n"
    )
    ok, detail = vl.find_latest_slot_save(log)
    assert ok is False
    assert "saved=False" in detail


def test_find_latest_slot_save_failed_line(vl):
    log = (
        "2026-12-31 01:57:19,894 - WARNING - slot_save failed slot=2 "
        "error=ReadTimeout elapsed=3.0s timeout=3.0s busy={}\n"
    )
    ok, detail = vl.find_latest_slot_save(log)
    assert ok is False
    assert "failed" in detail


def test_find_latest_slot_save_empty(vl):
    ok, detail = vl.find_latest_slot_save("")
    assert ok is False
    assert "no slot_save" in detail

# ---------------------------------------------------------------------------
# Backwards file scan: finds the newest result even in a large log
# ---------------------------------------------------------------------------


def test_find_latest_slot_save_in_file_scans_large_log(vl, tmp_path):
    log = tmp_path / "proxy.log"
    # Fill the front with a much older failure, then a newer success far
    # beyond a small block size — the backwards scan must return the newest.
    filler = "2026-12-31 18:00:00 - INFO - unrelated log line\n" * 500
    log.write_text(
        "2026-12-31 01:00:00 - WARNING - slot_save failed slot=1 error=ReadTimeout\n"
        + filler
        + "2026-12-31 18:19:12,112 - INFO - slot_save session=01a2cd52 slot=3 "
        "reason=turn_completion saved=True source=completion\n"
    )
    ok, detail = vl.find_latest_slot_save_in_file(
        str(log), block=512, max_bytes=10_000_000
    )
    assert ok is True
    assert "saved=True" in detail


def test_find_latest_slot_save_in_file_handles_split_lines(vl, tmp_path):
    log = tmp_path / "proxy.log"
    line = (
        "2026-12-31 18:19:12,112 - INFO - slot_save success session=herdr-17 "
        "slot=0\n"
    )
    # A block size that lands inside the result line forces the carry path.
    log.write_text("x" * 300 + "\n" + line)
    ok, _ = vl.find_latest_slot_save_in_file(str(log), block=32, max_bytes=10_000)
    assert ok is True


def test_find_latest_slot_save_in_file_missing_file(vl, tmp_path):
    ok, detail = vl.find_latest_slot_save_in_file(str(tmp_path / "nope.log"))
    assert ok is False
    assert "not readable" in detail
