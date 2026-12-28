#!/usr/bin/env python3
"""Pytest wrapper around the ``release.sh`` prelude harness.

``tests/test_release_prelude.sh`` is a standalone bash harness (the
convention shared with ``tests/test_start_proxy_detach.sh`` and
``tests/test_git_hooks.py``). No ``tests/*.sh`` file is collected by the
default pytest suite, so this thin wrapper runs the harness as a subprocess
to make the release-prelude regression test part of that suite.

Covers LP-0MY63ELWA0006UT7 AC1/AC3/AC4: the repo-local ``scripts/release.sh``
wrapper exports the keyless local-proxy LLM defaults
(``LLM_BASE_URL=http://localhost:8000/v1``, ``LLM_MODEL=author``) without
overriding explicit operator values, forwards all arguments to the shared
ship skill's ``run-release.js``, and never treats an unreachable local proxy
as a hard error (the shared LLM caller degrades to ``null`` on its own).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS = Path("tests/test_release_prelude.sh")


def test_release_prelude_harness_passes() -> None:
    """Run the sandboxed shell harness; it must exit 0 with no failures."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available, cannot run the release-prelude harness")

    result = subprocess.run(
        [bash, str(REPO_ROOT / HARNESS)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, (
        "tests/test_release_prelude.sh failed "
        f"(exit {result.returncode}):\n{result.stdout}\n{result.stderr}"
    )
