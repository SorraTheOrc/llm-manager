#!/usr/bin/env python3
"""Detection tests for the repo-local release-notes pre-check.

Covers AC 5 of the parent epic LP-0MXAYJ06B004OSYE via this test-first
child (LP-0MY63EELM009A68F): a degraded release — composed notes missing
either the project-summary (pitch) paragraph or the change-summary
(``> **Release focus:**``) paragraph — must fail an explicit pre-release
check loudly instead of publishing thin notes silently.

RED-FIRST phase
---------------
``scripts/check_release_notes.sh`` does not exist yet; it is the deliverable
of the sibling item LP-0MY63EL5U008W2BN, which this item blocks. Every
detection case below therefore carries a ``strict`` xfail marker (the
convention shared with ``tests/test_start_proxy_detach_shell.py``): the
cases fail hard against today's code — the failing-first evidence is
recorded in a work-item comment — and the marker fails the suite if the
script lands without the markers being cleared.

GREEN phase: when ``scripts/check_release_notes.sh`` lands, remove every
``@pytest.mark.xfail`` marker from this module in the same change; these
cases then become the permanent regression gate required by the sibling
item's AC ("The detection tests from the test item pass against the
script").

Pinned contract for the script (the sibling implements to this)
---------------------------------------------------------------
Usage::

    bash scripts/check_release_notes.sh --repo <dir>

* ``<dir>`` is an isolated repo fixture (or a real checkout). The script
  validates the composed release notes found there:

  1. **Change summary** — the latest ``## vX.Y.Z`` release section of
     ``<dir>/CHANGELOG.md`` must contain a ``> **Release focus:** …``
     line with non-empty text (the marker shape emitted by the shared
     ship skill's ``generate-changelog.js``, exported there as
     ``RELEASE_FOCUS_MARKER``).
  2. **Project summary (pitch)** — a non-empty pitch must resolve, in
     order: ``projectDescription`` from ``<dir>/.worklog/config.yaml``,
     then ``<dir>/.worklog/config.defaults.yaml``, then the leading
     README.md prose. No resolution → missing-pitch failure.

* Missing release focus → non-zero exit and a loud diagnostic naming the
  missing ``Release focus`` paragraph. Missing pitch → non-zero exit and
  a loud diagnostic naming the missing project summary/pitch. Both
  present → exit 0. Diagnostics go to stdout or stderr.
* The script must be deterministic and offline: no LLM API key, no
  network call, no interactivity.
* It must never write to ``<dir>`` — and above all never to the live
  checkout's ``CHANGELOG.md`` (asserted by an autouse guard below).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK_SCRIPT = REPO_ROOT / "scripts" / "check_release_notes.sh"
LIVE_CHANGELOG = REPO_ROOT / "CHANGELOG.md"

SCRIPT_MISSING = (
    "scripts/check_release_notes.sh does not exist yet — it is the "
    "deliverable of LP-0MY63EL5U008W2BN; this test is red-first until "
    "that script lands"
)

#: Markers stay until scripts/check_release_notes.sh lands, at which point
#: the sibling item removes them (see the module docstring, GREEN phase).
RED_FIRST = pytest.mark.xfail(strict=True, reason=SCRIPT_MISSING)

DEFAULT_DESCRIPTION = (
    "LLM Proxy is a local-first LLM gateway that routes requests to "
    "on-device and remote models with capacity-aware admission."
)

CONFIG_WITH_DESCRIPTION = f"""projectName: Fixture Proxy
prefix: FIX
projectDescription: {DEFAULT_DESCRIPTION}
"""

CONFIG_WITHOUT_DESCRIPTION = """projectName: Fixture Proxy
prefix: FIX
"""

#: Leading prose the pitch fallback may resolve from when no
#: ``projectDescription`` is configured.
README_PROSE = (
    "# Fixture Proxy\n\n"
    "A fixture project used only by the release-notes detection tests.\n"
)

CHANGELOG_HEADER = "# Changelog\n"

FOCUS_LINE = (
    "> **Release focus:** This fixture release focuses on detection-test "
    "coverage for the pre-release notes check."
)


def _release_section(focus: str | None) -> str:
    """Compose a fixture release section, with or without the focus marker."""
    lines = [
        "",
        "## v9.9.9 (2026-12-27)",
        "",
    ]
    if focus is not None:
        lines += [focus, ""]
    lines += [
        "### Features",
        "- Fixture feature one (LP-TEST0000000000001)",
        "- Fixture feature two (LP-TEST0000000000002)",
        "",
    ]
    return "\n".join(lines)


@pytest.fixture
def build_repo(tmp_path: Path):
    """Write an isolated temp repo fixture and return its path.

    ``description`` sets ``projectDescription`` in ``.worklog/config.yaml``;
    ``readme`` writes README.md prose (the pitch fallback); ``focus`` sets
    the ``> **Release focus:**`` line of the fixture release section (None
    omits it entirely).
    """

    def build(
        *,
        description: str | None = DEFAULT_DESCRIPTION,
        readme: bool = True,
        focus: str | None = FOCUS_LINE,
    ) -> Path:
        repo = tmp_path / "fixture-repo"
        worklog = repo / ".worklog"
        worklog.mkdir(parents=True)
        (worklog / "config.yaml").write_text(
            CONFIG_WITH_DESCRIPTION if description is not None else CONFIG_WITHOUT_DESCRIPTION,
            encoding="utf-8",
        )
        if readme:
            (repo / "README.md").write_text(README_PROSE, encoding="utf-8")
        (repo / "CHANGELOG.md").write_text(
            CHANGELOG_HEADER + _release_section(focus), encoding="utf-8"
        )
        return repo

    return build


def _run_check(repo: Path) -> subprocess.CompletedProcess:
    """Invoke the real check script against the fixture repo."""
    assert CHECK_SCRIPT.exists(), SCRIPT_MISSING
    bash = shutil.which("bash")
    assert bash is not None, "bash is not available, cannot run the check script"
    return subprocess.run(
        [bash, str(CHECK_SCRIPT), "--repo", str(repo)],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.fixture(autouse=True)
def _live_changelog_untouched():
    """The live CHANGELOG.md must survive every case byte-for-byte."""
    before = hashlib.sha256(LIVE_CHANGELOG.read_bytes()).hexdigest()
    yield
    after = hashlib.sha256(LIVE_CHANGELOG.read_bytes()).hexdigest()
    assert after == before, (
        "the live CHANGELOG.md was modified by a test run — the check "
        f"script must never mutate the live checkout (sha256 {before} → {after})"
    )


@RED_FIRST
def test_missing_release_focus_marker_fails_loudly(build_repo) -> None:
    """Case (a): notes without the focus marker → non-zero + loud report."""
    repo = build_repo(description=DEFAULT_DESCRIPTION, focus=None)

    result = _run_check(repo)

    output = result.stdout + result.stderr
    assert result.returncode != 0, (
        "check passed despite the missing '> **Release focus:**' marker:\n"
        f"{output}"
    )
    assert re.search(r"release[ _-]?focus", output, re.IGNORECASE), (
        "failure was not reported loudly: no diagnostic naming the missing "
        f"Release focus paragraph in output:\n{output}"
    )
    assert output.strip(), "failure produced no diagnostic output at all"


@RED_FIRST
def test_missing_project_summary_pitch_fails_loudly(build_repo) -> None:
    """Case (b): notes without a pitch → non-zero + loud report.

    The fixture has no ``projectDescription`` and no README prose, so the
    pitch cannot resolve under any resolution strategy.
    """
    repo = build_repo(description=None, readme=False, focus=FOCUS_LINE)

    result = _run_check(repo)

    output = result.stdout + result.stderr
    assert result.returncode != 0, (
        "check passed despite the missing project-summary pitch:\n"
        f"{output}"
    )
    assert re.search(
        r"pitch|project[ -]summary|project[ -]description", output, re.IGNORECASE
    ), (
        "failure was not reported loudly: no diagnostic naming the missing "
        f"project summary/pitch paragraph in output:\n{output}"
    )
    assert output.strip(), "failure produced no diagnostic output at all"


@RED_FIRST
def test_complete_notes_pass(build_repo) -> None:
    """Case (c): pitch + focus present → exit 0."""
    repo = build_repo(
        description=DEFAULT_DESCRIPTION, readme=True, focus=FOCUS_LINE
    )

    result = _run_check(repo)

    output = result.stdout + result.stderr
    assert result.returncode == 0, (
        "check failed despite complete notes (pitch + focus present), "
        f"exit {result.returncode}:\n{output}"
    )
