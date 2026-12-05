"""Regression tests for the prometheus_client shadowing guard (LP-0MXAB72LA0041NM3).

Incident (2026-12-04): the proxy was restarted from the repository root, so
``python -m uvicorn`` prepended the checkout root to ``sys.path``. The tracked
pytest stub ``<checkout>/prometheus_client.py`` shadowed the installed package,
``/metrics`` served its fixed four-line payload while ``up`` stayed 1, and every
real series (``llama_slots_busy``, the slot heartbeat, ``proxy_http_errors_total``)
silently disappeared for ~19 h.

These tests pin the three defences:

* :mod:`proxy.prometheus_guard` classifies the active import and raises on a
  shadow (AC2);
* ``proxy/scripts/start-proxy.sh`` normalises cwd and fails closed, so a launch
  *from the checkout root* resolves the real package (AC1 + AC3 replay);
* with the real client, the ``/metrics`` payload carries a live series
  (``llama_slots_busy``) rather than the stub's fixed payload (AC3).

The suite often runs with the repo-root stub active (``python -m pytest`` puts
cwd first), so each replay runs in a clean subprocess and skips when no
interpreter on this host can import the genuine installed package.
"""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from proxy import prometheus_guard as guard

# <checkout> (the directory that contains the tracked prometheus_client.py stub)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# <checkout>/proxy (the proxy package root put on PYTHONPATH)
PROXY_DIR = Path(__file__).resolve().parents[1]
SCRIPT = PROXY_DIR / "scripts" / "start-proxy.sh"
GUARD_FILE = PROXY_DIR / "proxy" / "prometheus_guard.py"
STUB = PROJECT_ROOT / "prometheus_client.py"

#: The fixed sentence the stub's generate_latest() emits and the real client never does.
STUB_MARKER = b"Prometheus client library not installed"


def _fake_module(path: Path) -> ModuleType:
    module = ModuleType("prometheus_client")
    module.__file__ = str(path)
    return module


def _installed_client_file() -> Path | None:
    """The installed ``prometheus_client/__init__.py`` path, or ``None``."""
    try:
        dist = importlib.metadata.distribution("prometheus-client")
    except importlib.metadata.PackageNotFoundError:
        return None
    candidate = Path(dist.locate_file("prometheus_client/__init__.py"))
    return candidate if candidate.exists() else None


def _clean_env(**overrides: str) -> dict[str, str]:
    """Environment with any ambient PYTHONPATH removed, then overrides applied."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(overrides)
    return env


def _python_importing_real_client() -> str | None:
    """Return an interpreter that imports the real package from the proxy dir.

    Probed in a subprocess because the test process itself may have the
    repo-root stub active. Returns ``None`` when no interpreter can (the test
    then skips rather than asserting against a missing dependency).
    """
    code = (
        "import prometheus_client; "
        "print(prometheus_client.__file__)"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(PROXY_DIR),
            env=_clean_env(PYTHONPATH=str(PROXY_DIR)),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    path = Path(proc.stdout.strip())
    if path.name == "__init__.py" and path.parent.name == "prometheus_client":
        return sys.executable
    return None


def _run_metrics_payload(python: str, cwd: Path) -> str:
    code = (
        "import proxy.metrics as m; "
        "body, _ = m.generate_metrics_payload(); "
        "print(body.decode('utf-8'))"
    )
    proc = subprocess.run(
        [python, "-c", code],
        cwd=str(cwd),
        env=_clean_env(PYTHONPATH=str(PROXY_DIR)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"payload probe failed:\n{proc.stdout}\n{proc.stderr}"
    return proc.stdout


# ---------------------------------------------------------------------------
# Guard classification
# ---------------------------------------------------------------------------


def test_repo_root_stub_is_classified_shadowed():
    """The exact incident module (the checkout-root stub) is rejected."""
    status, detail = guard.inspect_prometheus_client(_fake_module(STUB))
    assert status == guard.STATUS_SHADOWED
    assert "stub" in detail
    assert str(STUB) in detail


def test_single_file_module_is_classified_shadowed(tmp_path):
    """Any single-file prometheus_client.py shadow is rejected, not just the stub."""
    shadow = tmp_path / "prometheus_client.py"
    shadow.write_text("# hostile/accidental shadow\n", encoding="utf-8")
    status, detail = guard.inspect_prometheus_client(_fake_module(shadow))
    assert status == guard.STATUS_SHADOWED
    assert "non-package" in detail


def test_installed_package_is_classified_real():
    """The genuine site-packages package is accepted."""
    real = _installed_client_file()
    if real is None:
        pytest.skip("prometheus-client is not installed on this host")
    status, detail = guard.inspect_prometheus_client(_fake_module(real))
    assert status == guard.STATUS_REAL
    assert detail == str(real.resolve())


def test_assert_raises_on_shadowed_import():
    """The startup assertion names the remedy and never silently proceeds."""
    with pytest.raises(RuntimeError, match="shadowing module"):
        guard.assert_real_prometheus_client(_fake_module(STUB))


def test_assert_distinguishes_absent_from_shadowed(monkeypatch):
    """Honest absence is allowed on request; requiring the dependency is not."""

    def _no_module(name: str):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(guard.importlib, "import_module", _no_module)

    status, _detail = guard.inspect_prometheus_client()
    assert status == guard.STATUS_ABSENT

    # The server lifespan opts into graceful absence (existing behaviour) ...
    status, _ = guard.assert_real_prometheus_client(allow_absent=True)
    assert status == guard.STATUS_ABSENT

    # ... while the launcher preflight requires the declared dependency.
    with pytest.raises(RuntimeError, match="not installed"):
        guard.assert_real_prometheus_client()


def test_cli_fails_closed_on_a_shadowing_stub(tmp_path):
    """The guard script exits non-zero on a shadow."""
    shadow = tmp_path / "prometheus_client.py"
    shadow.write_text(
        "def generate_latest():\n    return b'fake'\n", encoding="utf-8"
    )
    proc = subprocess.run(
        [sys.executable, str(GUARD_FILE), "--require-real"],
        cwd=str(tmp_path),
        env=_clean_env(PYTHONPATH=str(PROXY_DIR)),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0
    assert "shadowed" in proc.stderr.lower()
    assert "fake /metrics" not in proc.stdout


def test_cli_passes_when_the_real_client_resolves():
    """The CLI prints the resolved real path and exits 0 from the proxy dir."""
    python = _python_importing_real_client()
    if python is None:
        pytest.skip("no interpreter on this host imports the real prometheus-client")
    proc = subprocess.run(
        [python, str(GUARD_FILE), "--require-real"],
        cwd=str(PROXY_DIR),
        env=_clean_env(PYTHONPATH=str(PROXY_DIR)),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "prometheus_client OK:" in proc.stdout
    reported = Path(proc.stdout.split("prometheus_client OK:", 1)[1].strip())
    assert reported.name == "__init__.py"
    assert reported.parent.name == "prometheus_client"
    assert reported != STUB


# ---------------------------------------------------------------------------
# AC3: replay the launch import path from the checkout root
# ---------------------------------------------------------------------------


def test_start_proxy_check_from_checkout_root_resolves_real_client():
    """Launching the script from the checkout root yields the real package.

    This is the incident's exact launch directory (the one that contains the
    ``prometheus_client.py`` stub). ``start-proxy.sh`` normalises cwd to the
    proxy directory before importing, so the preflight passes and names the
    real site-packages path — never the stub.
    """
    if _python_importing_real_client() is None:
        pytest.skip("no interpreter on this host imports the real prometheus-client")

    proc = subprocess.run(
        ["bash", str(SCRIPT), "--check-prometheus-client"],
        cwd=str(PROJECT_ROOT),  # the checkout root — where the stub lives
        env=_clean_env(),  # no ambient PYTHONPATH: the script sets it
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        "start-proxy.sh --check-prometheus-client failed from the checkout "
        f"root:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "prometheus_client OK:" in proc.stdout, proc.stdout
    reported = proc.stdout.split("prometheus_client OK:", 1)[1].strip()
    assert reported.endswith("prometheus_client/__init__.py"), reported
    assert str(STUB) not in proc.stdout


def test_real_client_serves_live_slot_series_while_stub_does_not():
    """The /metrics payload distinguishes the real client from the stub.

    From the normalised proxy directory the real package registers
    ``llama_slots_busy`` (present even before a sample). From the checkout root
    the stub shadows it and the payload is its fixed four-line fake — the exact
    silent failure the guard now refuses.
    """
    python = _python_importing_real_client()
    if python is None:
        pytest.skip("no interpreter on this host imports the real prometheus-client")

    live = _run_metrics_payload(python, cwd=PROXY_DIR)
    assert "llama_slots_busy" in live, (
        "the real client must export llama_slots_busy (the workload signal the "
        "recording rule needs)"
    )
    assert "llama_slots_sample_timestamp_seconds" in live

    shadowed = _run_metrics_payload(python, cwd=PROJECT_ROOT)
    # The repo-root stub's fixed payload has neither series: this is the
    # incident's symptom, and why an up==1 target could look healthy.
    assert "llama_slots_busy" not in shadowed
    assert "llama_slots_sample_timestamp_seconds" not in shadowed


# ---------------------------------------------------------------------------
# AC5: documentation states the cwd requirement and the stub hazard
# ---------------------------------------------------------------------------


def test_readme_documents_cwd_and_stub_hazard():
    readme = (PROXY_DIR / "README.md").read_text(encoding="utf-8")
    assert "prometheus_client" in readme
    assert "working directory" in readme.lower() or "cwd" in readme.lower()
    assert "stub" in readme.lower()


def test_start_proxy_skill_documents_cwd_and_stub_hazard():
    skill = (
        PROJECT_ROOT / ".pi" / "skills" / "start-proxy" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert "prometheus_client" in skill
    assert "stub" in skill.lower()
