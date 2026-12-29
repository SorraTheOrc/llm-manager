#!/usr/bin/env python3
"""start-llama.sh's single-model branch must launch the engine for the preset's role.

Covers AC 5 of the parent epic LP-0MXGT1PSK001B5BW via this test-first child
LP-0MY6IIY6M005NSZD. Today the single-model branch of ``start-llama.sh`` is
written from the embedder's launch path: it unconditionally appends
``--embeddings --pooling mean`` (so asking for ``[Qwen]`` produces a server
that cannot generate completions) and it passes ``-ngl "${GLOBAL_NGL:-0}"``
without ever resolving ``GLOBAL_NGL`` outside the router branch, so a
single-model launch silently gets zero GPU layers. The launcher also never
prints the resolved mode.

RED-FIRST phase
---------------
The role-driven fix is the deliverable of the sibling item
LP-0MY6IJ0JR006FGXR (blocked by this one). Every case that fails against
today's launcher carries a ``strict`` xfail marker (the convention shared with
tests/test_check_release_notes.py) and the failing-first evidence is recorded
in a work-item comment. The embedder positive case (``--embeddings --pooling
mean``) is green today because the flags are hard-coded, and stays an
unmarked permanent regression gate so the fix cannot drop it silently.

GREEN phase: when the role-driven fix lands, LP-0MY6IJ0JR006FGXR removes the
``@RED_FIRST`` markers in the same change; a strict marker XPASSes (failing
the suite) until cleared, so the markers cannot be left behind.

Pinned contract for the single-model branch
--------------------------------------------
Invocation: ``bash start-llama.sh <model>`` with ``LLAMA_SERVER_BIN`` pointing
at a stub engine and ``LLAMA_MODELS_PRESET`` at a temporary ``models.ini``:

* **Role.** The launch flags come from the preset's declared keys in
  ``models.ini`` (``embeddings = true`` / ``pooling = mean``, as ``[mxbai-embed]``
  already declares), read through the existing ``get_model_key`` helper — not
  from which branch of the script ran. A generation preset (``[Qwen]``, no
  ``embeddings`` key) launches with neither ``--embeddings`` nor ``--pooling``;
  the embedder preset launches with ``--embeddings`` and ``--pooling mean``.
* **GPU layers.** Resolution order is ``LLAMA_NGL`` env var → ``[global] ngl``
  in the preset → hard failure. ``-ngl <value>`` carries the resolved value;
  when neither source supplies one the launcher exits non-zero with a message
  naming ``models.ini [global] ngl`` and ``LLAMA_NGL``.
* **Startup output.** The launcher prints the resolved mode line —
  ``MODE=generation`` or ``MODE=embeddings`` — alongside the router branch's
  ``ROUTER_MODE=`` line.
* Diagnostics may go to stdout or stderr.
"""
import os
import subprocess

import pytest

START_SCRIPT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'start-llama.sh'))

GLOBAL_NGL = "5"

#: Mirrors the real models.ini preset shape: [global] carries ngl; [Qwen]
#: declares no embeddings key (a generation preset).
QWEN_INI = f"""\
[global]
ngl = {GLOBAL_NGL}

[Qwen]
ctx-size = 262144
"""

#: Mirrors the real [mxbai-embed] preset: the role is declared by the
#: preset's own keys.
EMBEDDER_INI = f"""\
[global]
ngl = {GLOBAL_NGL}

[mxbai-embed]
embeddings = true
pooling = mean
"""

#: No [global] ngl and no [mxbai-embed]/[Qwen] role key — the missing-ngl case.
NO_NGL_INI = """\
[Qwen]
ctx-size = 262144
"""

#: Markers stay until the role-driven fix (LP-0MY6IJ0JR006FGXR) lands, at
#: which point the sibling item removes them (see the module docstring).
RED_FIRST = pytest.mark.xfail(
    strict=True,
    reason=(
        "start-llama.sh's single-model branch hard-codes --embeddings --pooling "
        "mean and never resolves -ngl outside the router branch — the "
        "role-driven fix is the deliverable of LP-0MY6IJ0JR006FGXR; this test "
        "is red-first until that lands"
    ),
)


def _stub_binary(tmp_path):
    """A fake llama-server: --help advertises the load-mode dialect (the
    mmap probe), other invocations record their argv to args.txt and exit 0."""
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


def _run(tmp_path, stub, model, ini_text, *, llama_ngl=None):
    """Run the real start-llama.sh single-model branch against a temp models.ini."""
    ini = tmp_path / "models.ini"
    ini.write_text(ini_text, encoding="utf-8")
    env = {
        **os.environ,
        "LLAMA_SERVER_BIN": str(stub),
        "LLAMA_MODELS_PRESET": str(ini),
        "LLAMA_MODELS_MAX": "1",
        "LLAMA_SLOT_SAVE_PATH": str(tmp_path / "slots"),
        "PORT": "18080",
    }
    # Determinism: the ambient environment must not supply or leak an ngl.
    env.pop("LLAMA_NGL", None)
    if llama_ngl is not None:
        env["LLAMA_NGL"] = llama_ngl
    return subprocess.run(
        ["bash", START_SCRIPT, model],
        capture_output=True, text=True, env=env,
    )


def _args(tmp_path):
    return (tmp_path / "args.txt").read_text(encoding="utf-8").splitlines()


def _ngl_value(args):
    """The value that follows -ngl in the captured argv, or None."""
    if "-ngl" not in args:
        return None
    index = args.index("-ngl")
    return args[index + 1] if index + 1 < len(args) else None


def _assert_generation_argv(args):
    """A generation launch must omit the embeddings switches entirely."""
    assert "--embeddings" not in args, args
    assert "--pooling" not in args, args


def _assert_embeddings_argv(args):
    """An embeddings launch must carry --embeddings and --pooling mean."""
    assert "--embeddings" in args, args
    assert "--pooling" in args, args
    assert args[args.index("--pooling") + 1] == "mean", args


@RED_FIRST
def test_generation_launch_omits_embeddings_flags(tmp_path):
    """Qwen (a generation preset) must not launch as an embeddings server."""
    stub = _stub_binary(tmp_path)
    proc = _run(tmp_path, stub, "Qwen", QWEN_INI)
    assert proc.returncode == 0, proc.stderr

    _assert_generation_argv(_args(tmp_path))


def test_embedder_launch_keeps_embeddings_flags(tmp_path):
    """mxbai-embed must still launch with --embeddings and --pooling mean.

    Unmarked (not RED_FIRST): the flags are hard-coded today, so this is
    already green and is a permanent regression gate for the fix.
    """
    stub = _stub_binary(tmp_path)
    proc = _run(tmp_path, stub, "mxbai-embed", EMBEDDER_INI)
    assert proc.returncode == 0, proc.stderr

    _assert_embeddings_argv(_args(tmp_path))


@RED_FIRST
def test_ngl_resolved_from_models_ini_global(tmp_path):
    """[global] ngl in the temp models.ini is carried as -ngl <value>."""
    stub = _stub_binary(tmp_path)
    proc = _run(tmp_path, stub, "Qwen", QWEN_INI)
    assert proc.returncode == 0, proc.stderr

    assert _ngl_value(_args(tmp_path)) == GLOBAL_NGL, _args(tmp_path)


@RED_FIRST
def test_llama_ngl_env_overrides_models_ini(tmp_path):
    """LLAMA_NGL wins over the preset's [global] ngl."""
    stub = _stub_binary(tmp_path)
    proc = _run(tmp_path, stub, "Qwen", QWEN_INI, llama_ngl="7")
    assert proc.returncode == 0, proc.stderr

    assert _ngl_value(_args(tmp_path)) == "7", _args(tmp_path)


@RED_FIRST
def test_missing_ngl_fails_loudly(tmp_path):
    """No [global] ngl and no LLAMA_NGL → non-zero exit naming both."""
    stub = _stub_binary(tmp_path)
    proc = _run(tmp_path, stub, "Qwen", NO_NGL_INI)
    output = proc.stdout + proc.stderr

    assert proc.returncode != 0, (
        f"expected a non-zero exit when ngl cannot be resolved, got 0; "
        f"output:\n{output}"
    )
    assert "models.ini [global] ngl" in output, output
    assert "LLAMA_NGL" in output, output


@RED_FIRST
def test_qwen_launch_reports_generation_mode(tmp_path):
    """Startup output prints MODE=generation for the Qwen preset."""
    stub = _stub_binary(tmp_path)
    proc = _run(tmp_path, stub, "Qwen", QWEN_INI)
    assert proc.returncode == 0, proc.stderr

    assert "MODE=generation" in proc.stdout + proc.stderr


@RED_FIRST
def test_embedder_launch_reports_embeddings_mode(tmp_path):
    """Startup output prints MODE=embeddings for the mxbai-embed preset."""
    stub = _stub_binary(tmp_path)
    proc = _run(tmp_path, stub, "mxbai-embed", EMBEDDER_INI)
    assert proc.returncode == 0, proc.stderr

    assert "MODE=embeddings" in proc.stdout + proc.stderr
