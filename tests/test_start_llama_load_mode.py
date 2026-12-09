#!/usr/bin/env python3
"""start-llama.sh must pick the mmap-disable flag spelling its engine understands.

llama.cpp master (2026-12) replaced the boolean `--mmap`/`--no-mmap` pair with
`-lm`/`--load-mode {auto,none,mmap,mlock,mmap+mlock,dio}`. Passing `--no-mmap`
to a new build aborts startup with "invalid argument: --no-mmap" (observed when
the Qwen4-capable engine b13115 replaced b8781, LP-0MXFC27G0001OXK1). The probe
must also keep the old spelling working, so a rollback to the previous engine
(scripts/rollback-llama.sh) still launches.
"""
import os
import subprocess

START_SCRIPT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'start-llama.sh'))


def _stub_binary(tmp_path, dialect):
    """A fake llama-server: --help advertises the dialect, other invocations
    record their arguments to args.txt and exit 0."""
    stub = tmp_path / "llama-server"
    if dialect == "load-mode":
        help_text = (
            "usage: llama-server [options]\\n"
            "  -lm, --load-mode MODE  model loading mode (default: auto)\\n"
        )
    else:
        help_text = (
            "usage: llama-server [options]\\n"
            "  --mmap, --no-mmap  whether to memory-map model (default: enabled)\\n"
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


def _run_router(tmp_path, stub):
    ini = tmp_path / "models.ini"
    ini.write_text("[global]\nngl = 5\n", encoding="utf-8")
    return subprocess.run(
        ["bash", START_SCRIPT, "router"],
        capture_output=True, text=True,
        env={
            **os.environ,
            "LLAMA_SERVER_BIN": str(stub),
            "LLAMA_MODELS_PRESET": str(ini),
            "LLAMA_MODELS_MAX": "1",
            "LLAMA_SLOT_SAVE_PATH": str(tmp_path / "slots"),
            "PORT": "18080",
        },
    )


def test_new_engine_gets_load_mode_none(tmp_path):
    """A --load-mode-capable engine must be launched with `--load-mode none`,
    never the retired `--no-mmap` boolean."""
    stub = _stub_binary(tmp_path, "load-mode")
    proc = _run_router(tmp_path, stub)
    assert proc.returncode == 0, proc.stderr

    args = (tmp_path / "args.txt").read_text(encoding="utf-8").splitlines()
    assert "--load-mode" in args and "none" in args, args
    assert "--no-mmap" not in args, args
    # The rest of the router command line is unchanged.
    assert "--models-preset" in args and "--models-autoload" in args


def test_old_engine_keeps_no_mmap(tmp_path):
    """Rollback path: a pre-rename engine must still get the `--no-mmap` flag."""
    stub = _stub_binary(tmp_path, "boolean")
    proc = _run_router(tmp_path, stub)
    assert proc.returncode == 0, proc.stderr

    args = (tmp_path / "args.txt").read_text(encoding="utf-8").splitlines()
    assert "--no-mmap" in args, args
    assert "--load-mode" not in args, args
