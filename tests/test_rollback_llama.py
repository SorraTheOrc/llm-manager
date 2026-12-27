#!/usr/bin/env python3
"""Behavioural tests for scripts/rollback-llama.sh.

Covers LP-0MXFC27G0001OXK1's operator requirement: production must be able to
return to the pre-rebuild engine WITHOUT recompiling. The script restores a
snapshot of the previous deployment (binary + sibling shared libs), stops
llama-server BEFORE restoring (the same ETXTBSY guard as rebuild-llama.sh), and
restarts the stack through the start-proxy skill's script.
"""
import json
import os
import subprocess

SCRIPT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'scripts', 'rollback-llama.sh'))


def _fake_tools(tmp_path):
    """pkill/pgrep stubs recording their calls, in order, to order.log."""
    tools = tmp_path / "tools"
    tools.mkdir()
    order = tmp_path / "order.log"
    for name in ("pkill", "pgrep"):
        (tools / name).write_text(
            "#!/usr/bin/env bash\n"
            f'echo "{name} $*" >> "{order}"\n'
            + ("exit 1\n" if name == "pgrep" else "exit 0\n"),
            encoding="utf-8",
        )
        (tools / name).chmod(0o755)
    return tools, order


def _fake_snapshot(tmp_path):
    """A snapshot dir with a fake llama-server + sibling lib + provenance."""
    snap = tmp_path / "snap"
    (snap / "build-bin").mkdir(parents=True)
    binary = snap / "build-bin" / "llama-server"
    binary.write_text(
        "#!/usr/bin/env bash\n"
        "echo 'version: 10480 (01818e495)'\n"
        "echo 'built with GNU 13.3.0 for Linux x86_64'\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    (snap / "build-bin" / "libggml-base.so.0.20.1").write_text("FAKE-ELF", encoding="utf-8")
    (snap / "snapshot.json").write_text(json.dumps({
        "engine": "llama.cpp",
        "build_tag": "b8781",
        "commit": "e97492369888f5311e4d1f3beb325a36bbed70e9",
    }), encoding="utf-8")
    (snap / "MANIFEST.sha256").write_text("dummy\n", encoding="utf-8")
    return snap


def test_restore_stops_server_then_restores_and_restarts(tmp_path):
    """Restore must stop llama-server first, then restore artifacts, then
    restart the stack; the JSON confirms the restored version and commit."""
    snap = _fake_snapshot(tmp_path)
    tools, order = _fake_tools(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir(parents=True)
    start_proxy = tmp_path / "start-proxy.sh"
    start_proxy.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "start-proxy $*" >> "{order}"\n' + "exit 0\n",
        encoding="utf-8",
    )
    start_proxy.chmod(0o755)

    proc = subprocess.run(
        [SCRIPT, "--snapshot", str(snap), "--json"],
        capture_output=True, text=True,
        env={**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
             "LLAMA_DEPLOY_BIN_DIR": str(deploy),
             "START_PROXY_SCRIPT": str(start_proxy)},
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    data = json.loads(proc.stdout)
    assert data["ok"] == 1
    assert data["commit"] == "e97492369888f5311e4d1f3beb325a36bbed70e9"
    assert "10480" in data["version"]

    # Restored artifacts in the live deploy dir
    assert (deploy / "llama-server").exists()
    assert (deploy / "libggml-base.so.0.20.1").read_text(encoding="utf-8") == "FAKE-ELF"

    # Ordering contract: pkill (by name -x) before ANY restore, and the restart
    # is the LAST recorded action.
    lines = order.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("pkill "), f"first call must be pkill: {lines[0]}"
    assert "-x" in lines[0] and "llama-server" in lines[0]
    assert lines[-1].startswith("start-proxy --restart"), f"last call must restart: {lines[-1]}"


def test_no_restart_skips_start_proxy(tmp_path):
    """--no-restart restores artifacts but does not touch the service stack."""
    snap = _fake_snapshot(tmp_path)
    tools, order = _fake_tools(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir(parents=True)
    start_proxy = tmp_path / "start-proxy.sh"
    start_proxy.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    start_proxy.chmod(0o755)

    proc = subprocess.run(
        [SCRIPT, "--snapshot", str(snap), "--no-restart", "--json"],
        capture_output=True, text=True,
        env={**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
             "LLAMA_DEPLOY_BIN_DIR": str(deploy),
             "START_PROXY_SCRIPT": str(start_proxy)},
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["restart"] is False
    assert (deploy / "llama-server").exists()
    lines = order.read_text(encoding="utf-8").strip().splitlines()
    assert not any(line.startswith("start-proxy") for line in lines)


def test_dry_run_plans_without_touching_anything(tmp_path):
    """--dry-run must neither stop the server nor write to the deploy dir."""
    snap = _fake_snapshot(tmp_path)
    tools, order = _fake_tools(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir(parents=True)

    proc = subprocess.run(
        [SCRIPT, "--snapshot", str(snap), "--dry-run", "--json"],
        capture_output=True, text=True,
        env={**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
             "LLAMA_DEPLOY_BIN_DIR": str(deploy)},
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] == 1
    assert data["restart"] is False
    assert not (deploy / "llama-server").exists()
    assert not order.exists() or order.read_text(encoding="utf-8").strip() == ""


def test_missing_snapshot_fails_fast(tmp_path):
    """An unknown snapshot directory must fail with a JSON error, exit 2."""
    tools, _ = _fake_tools(tmp_path)
    proc = subprocess.run(
        [SCRIPT, "--snapshot", str(tmp_path / "nope"), "--json"],
        capture_output=True, text=True,
        env={**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"},
    )
    assert proc.returncode == 2
    data = json.loads(proc.stdout)
    assert data["ok"] == 0
    assert "no snapshot" in data["errors"][0].lower() or "missing" in data["errors"][0].lower()
