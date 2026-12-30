#!/usr/bin/env python3
"""``start-llama.sh`` must fail fast when ``LLAMA_PARALLEL`` is unset.

LP-0MW3EEAJ9002HQMQ. The proxy lifecycle is the only launch authority and
exports ``LLAMA_PARALLEL`` from ``server.session_slot_pool_size``; the start
script used to fall back silently to ``: "${LLAMA_PARALLEL:=1}"``, producing a
1-slot server while the proxy believed it had N — slot exhaustion and restore
failures at runtime with no error anywhere.

Pinned contract (both branches — router and single-model):

* ``LLAMA_PARALLEL`` unset (or empty) → exit non-zero, a FATAL message on
  stderr explaining that the proxy lifecycle is the only launch authority and
  naming the ``LLAMA_PARALLEL_DEFAULT_OK=1`` escape hatch, and the engine
  binary is never invoked.
* ``LLAMA_PARALLEL_DEFAULT_OK=1`` with ``LLAMA_PARALLEL`` unset → the
  documented escape hatch for deliberate manual debugging: a WARNING and the
  old ``1`` default.
* ``LLAMA_PARALLEL`` set → honoured verbatim (``--parallel N`` for the router;
  both ``-np N`` and ``--parallel N`` for the single-model branch).

Hermetic: ``LLAMA_SERVER_BIN`` points at a stub engine that records its argv
and exits 0; no real llama-server is started.
"""

import os
import subprocess

import pytest

START_SCRIPT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "start-llama.sh")
)

QWEN_INI = """\
[global]
ngl = 5

[Qwen]
ctx-size = 262144
"""


def _stub_binary(tmp_path):
    """A fake llama-server: ``--help`` advertises the load-mode dialect (the
    mmap probe); other invocations record their argv to ``args.txt`` and
    exit 0."""
    stub = tmp_path / "llama-server"
    help_text = (
        "usage: llama-server [options]\\n"
        "  -lm, --load-mode MODE  model loading mode (default: auto)\\n"
    )
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "--help" ]]; then\n'
        f"  printf '%b' \"{help_text}\"\n"
        "  exit 0\n"
        "fi\n"
        f'printf "%s\\n" "$@" > "{tmp_path}/args.txt"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return stub


def _run(tmp_path, stub, model, *, llama_parallel=None, default_ok=None):
    ini = tmp_path / "models.ini"
    ini.write_text(QWEN_INI, encoding="utf-8")
    env = {
        **os.environ,
        "LLAMA_SERVER_BIN": str(stub),
        "LLAMA_MODELS_PRESET": str(ini),
        "LLAMA_MODELS_MAX": "1",
        "LLAMA_SLOT_SAVE_PATH": str(tmp_path / "slots"),
        "PORT": "18080",
    }
    # Determinism: the ambient environment must neither supply nor leak the
    # value under test.
    env.pop("LLAMA_PARALLEL", None)
    env.pop("LLAMA_PARALLEL_DEFAULT_OK", None)
    env.pop("LLAMA_NGL", None)
    if llama_parallel is not None:
        env["LLAMA_PARALLEL"] = llama_parallel
    if default_ok is not None:
        env["LLAMA_PARALLEL_DEFAULT_OK"] = default_ok
    return subprocess.run(
        ["bash", START_SCRIPT, model],
        capture_output=True,
        text=True,
        env=env,
    )


def _args(tmp_path):
    path = tmp_path / "args.txt"
    assert path.exists(), "the stub engine was never invoked"
    return path.read_text(encoding="utf-8").splitlines()


def _flag_values(args, flag):
    """All values following *flag* in argv (supports ``--flag=value`` too)."""
    values = []
    for i, token in enumerate(args):
        if token == flag and i + 1 < len(args):
            values.append(args[i + 1])
        elif token.startswith(flag + "="):
            values.append(token[len(flag) + 1 :])
    return values


BRANCHES = [
    pytest.param("router", id="router"),
    pytest.param("qwen", id="single-model"),
]


@pytest.mark.parametrize("model", BRANCHES)
def test_refuses_to_launch_when_llama_parallel_is_unset(tmp_path, model):
    """Both branches exit non-zero with an actionable FATAL message and never
    invoke the engine binary."""
    stub = _stub_binary(tmp_path)

    proc = _run(tmp_path, stub, model)

    assert proc.returncode != 0, proc.stdout + proc.stderr
    output = proc.stdout + proc.stderr
    assert "FATAL" in output
    assert "LLAMA_PARALLEL" in output
    assert "proxy lifecycle" in output, "the message must name the launch authority"
    assert "session_slot_pool_size" in output
    assert "LLAMA_PARALLEL_DEFAULT_OK=1" in output, "the escape hatch must be documented"
    assert not (tmp_path / "args.txt").exists(), (
        "the engine binary must not be invoked when LLAMA_PARALLEL is unset"
    )


@pytest.mark.parametrize("model", BRANCHES)
def test_escape_hatch_defaults_to_one_with_a_warning(tmp_path, model):
    """``LLAMA_PARALLEL_DEFAULT_OK=1`` restores the old manual-debug default
    of 1, visibly (WARNING), never silently."""
    stub = _stub_binary(tmp_path)

    proc = _run(tmp_path, stub, model, default_ok="1")

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "WARNING" in (proc.stdout + proc.stderr)
    args = _args(tmp_path)
    assert _flag_values(args, "--parallel") == ["1"]
    if model == "qwen":
        assert _flag_values(args, "-np") == ["1"]


@pytest.mark.parametrize("model", BRANCHES)
def test_explicit_llama_parallel_is_honoured(tmp_path, model):
    """An explicit ``LLAMA_PARALLEL`` is passed through verbatim with no
    warning — the lifecycle's normal path."""
    stub = _stub_binary(tmp_path)

    proc = _run(tmp_path, stub, model, llama_parallel="3")

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "WARNING" not in (proc.stdout + proc.stderr)
    args = _args(tmp_path)
    assert _flag_values(args, "--parallel") == ["3"]
    if model == "qwen":
        assert _flag_values(args, "-np") == ["3"]


@pytest.mark.parametrize("model", BRANCHES)
def test_empty_llama_parallel_is_treated_as_unset(tmp_path, model):
    """An empty string is as dangerous as unset — it must be refused too."""
    stub = _stub_binary(tmp_path)

    proc = _run(tmp_path, stub, model, llama_parallel="")

    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert "FATAL" in (proc.stdout + proc.stderr)
    assert not (tmp_path / "args.txt").exists()
