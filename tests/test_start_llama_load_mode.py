#!/usr/bin/env python3
"""start-llama.sh must request memory-mapped weights in the engine's own dialect.

llama.cpp master (2026-12) replaced the boolean `--mmap`/`--no-mmap` pair with
`-lm`/`--load-mode {auto,none,mmap,mlock,mmap+mlock,dio}`; passing `--no-mmap`
to a new build aborts startup with "invalid argument: --no-mmap" (observed when
the Qwen4-capable engine b13115 replaced b8781, LP-0MXFC27G0001OXK1).

LP-0MXFC28I70071WZQ then swapped the live preset to Qwen4-35B-A3B UD-Q8_K_XL
(58 GiB of weights plus a ~20.7 GiB Engram table that is read from SSD on
demand). A fully resident (`--load-mode none` / `--no-mmap`) launch no longer
fits the host budget, so both start paths must ENABLE mmap in the spelling the
resolved engine understands:

  * new engine  -> `--load-mode mmap`
  * old engine  -> `--mmap` (the boolean's "enabled" side, for rollback)

The probe keeps a rollback to the previous engine (scripts/rollback-llama.sh)
launchable, and the Qwen case must pass the lazy-Engram flags that keep the
per-layer embedding table out of VRAM.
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


def _run(tmp_path, stub, model="router"):
    ini = tmp_path / "models.ini"
    ini.write_text("[global]\nngl = 5\n", encoding="utf-8")
    return subprocess.run(
        ["bash", START_SCRIPT, model],
        capture_output=True, text=True,
        env={
            **os.environ,
            "LLAMA_SERVER_BIN": str(stub),
            "LLAMA_MODELS_PRESET": str(ini),
            "LLAMA_MODELS_MAX": "1",
            "LLAMA_SLOT_SAVE_PATH": str(tmp_path / "slots"),
            "PORT": "18080",
            # LP-0MW3EEAJ9002HQMQ: start-llama.sh now fails fast when
            # LLAMA_PARALLEL is unset; these tests exercise the launch flags,
            # not the launch-authority guard.
            "LLAMA_PARALLEL": "4",
        },
    )


def _args(tmp_path):
    return (tmp_path / "args.txt").read_text(encoding="utf-8").splitlines()


def test_new_engine_gets_load_mode_mmap(tmp_path):
    """A --load-mode-capable engine is launched with `--load-mode mmap`: Qwen4
    cannot be fully resident, and `none` was the old spelling."""
    stub = _stub_binary(tmp_path, "load-mode")
    proc = _run(tmp_path, stub)
    assert proc.returncode == 0, proc.stderr

    args = _args(tmp_path)
    assert "--load-mode" in args, args
    assert args[args.index("--load-mode") + 1] == "mmap", args
    assert "none" not in args, args
    assert "--no-mmap" not in args, args
    # The rest of the router command line is unchanged.
    assert "--models-preset" in args and "--models-autoload" in args


def test_old_engine_keeps_boolean_mmap(tmp_path):
    """Rollback path: a pre-rename engine gets the enabling `--mmap` spelling,
    never the retired `--load-mode` flag."""
    stub = _stub_binary(tmp_path, "boolean")
    proc = _run(tmp_path, stub)
    assert proc.returncode == 0, proc.stderr

    args = _args(tmp_path)
    assert "--mmap" in args, args
    assert "--no-mmap" not in args, args
    assert "--load-mode" not in args, args


def test_qwen_case_passes_lazy_engram_flags(tmp_path):
    """Single-model Qwen launches request the measured Qwen4 load shape."""
    stub = _stub_binary(tmp_path, "load-mode")
    proc = _run(tmp_path, stub, model="qwen")
    assert proc.returncode == 0, proc.stderr

    args = _args(tmp_path)
    assert "-hf" in args and "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL" in args, args
    assert "--lazy-mode" in args and args[args.index("--lazy-mode") + 1] == "on", args
    assert "-ot" in args and "per_layer_token_embd=CPU" in args, args
    assert "--ctx-size" in args and args[args.index("--ctx-size") + 1] == "262144", args
