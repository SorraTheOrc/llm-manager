#!/usr/bin/env python3
"""Detection tests for the declared release-pitch project description.

Covers LP-0MY63EDV5003K33A: the Discord release announcement must compose its
project-summary (pitch) paragraph from configuration instead of a release-time
LLM call, so the paragraph has to be *declared* somewhere durable.

Why ``config.defaults.yaml`` and not ``config.yaml``
---------------------------------------------------
The AC names ``.worklog/config.yaml``, but that file is gitignored **by design**
(it carries the Discord webhook secret) and the repo's "keep defaults tracked"
negation was dead code — a ``.worklog/`` directory ignore stops git descending
into the store, so no single file inside it could ever be re-included. This
change repairs the ignore rule and declares ``projectDescription`` in the
tracked counterpart ``.worklog/config.defaults.yaml`` (``wl`` team defaults;
``config.yaml`` wins per key). The first test below is the regression gate for
that repair: if the ignore rule ever swallows the file again, the declaration
silently becomes single-machine and the release pitch regresses to an LLM call.

The last test pins the release-time contract against the installed ship skill:
with ``projectDescription`` configured, ``resolveProjectPitch`` returns the
configured paragraph and never reaches the LLM boundary (LP-0MY63EDV5003K33A
AC3). It skips when node or the skill is unavailable, so the suite stays green
on a machine without the ship skill installed.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS_FILE = REPO_ROOT / ".worklog" / "config.defaults.yaml"

SKILL_SCRIPT = (
    Path.home() / ".pi" / "agent" / "skills" / "ship" / "scripts" / "discord-notify.js"
)

#: Substrings whose presence in a *tracked* release declaration would leak a
#: secret or an internal address into public release notes.
FORBIDDEN = (
    "webhook",
    "http://",
    "https://",
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
    "192.168.",
    "10.0.",
    "localhost",
    ".lan",
)

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def _declared_description() -> str:
    """Return the ``projectDescription`` declared in the tracked defaults file."""
    parsed = yaml.safe_load(DEFAULTS_FILE.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict), "config.defaults.yaml must parse as a mapping"
    return parsed["projectDescription"]


def test_defaults_file_is_not_ignored():
    """The declaration must be committable, not silently local-only.

    Regression gate for the ``.worklog/`` → ``.worklog/*`` ignore repair: a
    directory-level ignore makes every ``!`` negation inside the store dead, so
    this asserts the file is *not* matched by git's ignore rules.
    """
    assert DEFAULTS_FILE.is_file(), f"{DEFAULTS_FILE} is missing"
    result = subprocess.run(
        ["git", "check-ignore", "-q", str(DEFAULTS_FILE)],
        cwd=REPO_ROOT,
        capture_output=True,
    )
    assert result.returncode == 1, (
        "`.worklog/config.defaults.yaml` is gitignored — the release-pitch "
        "declaration would live only on this machine. The store must be ignored "
        "as `.worklog/*` so the `!.worklog/config.defaults.yaml` negation works."
    )


def test_project_description_is_declared_as_a_plain_string():
    """AC1/AC2: the key exists and parses as a plain, non-empty string."""
    description = _declared_description()
    assert isinstance(description, str), "projectDescription must be a plain string"
    assert description.strip(), "projectDescription must not be empty"
    assert description == description.strip(), "no stray surrounding whitespace"
    # A folded/quoted multi-line value would break the simple `key: value` parse
    # the release resolver uses, so the declaration stays on one line.
    assert "\n" not in description


def test_project_description_reads_as_two_or_three_sentences():
    """AC1: a release-pitch paragraph, not a changelog line or an essay."""
    sentences = [s for s in SENTENCE_BOUNDARY.split(_declared_description().strip()) if s]
    assert 2 <= len(sentences) <= 3, (
        f"expected 2-3 sentences, found {len(sentences)}"
    )
    joined = " ".join(sentences).lower()
    assert "llm proxy" in joined, "the paragraph must name the project"


def test_project_description_carries_no_secrets_or_internal_hosts():
    """AC2: public release notes must never leak a secret or an address."""
    lowered = _declared_description().lower()
    offenders = [word for word in FORBIDDEN if word in lowered]
    assert not offenders, f"projectDescription leaks {offenders}"


def test_defaults_file_does_not_shadow_the_local_secret_config():
    """Guard: the tracked file must never grow a ``discord`` section.

    ``config.defaults.yaml`` is committed and the Discord webhook lives in the
    local ``config.yaml``; copying the local file across (the easy mistake)
    would publish the webhook.
    """
    parsed = yaml.safe_load(DEFAULTS_FILE.read_text(encoding="utf-8"))
    assert "discord" not in parsed, "never commit the Discord config"
    assert "webhook_url" not in DEFAULTS_FILE.read_text(encoding="utf-8")


@pytest.mark.skipif(
    shutil.which("node") is None or not SKILL_SCRIPT.is_file(),
    reason="node or the installed ship skill is unavailable",
)
def test_resolver_returns_the_declared_pitch_without_calling_the_llm(tmp_path):
    """AC3: with the key configured, the pitch resolver skips the LLM entirely.

    Runs the installed ship skill's ``resolveProjectPitch`` against a fixture
    project whose ``config.yaml`` carries the declared paragraph, with an LLM
    boundary that raises: returning the configured text proves no summarisation
    call was made. The global config path is redirected to a nonexistent file so
    the operator's own ``~/.pi/agent/config.yaml`` cannot satisfy the assertion.
    """
    description = _declared_description()
    project = tmp_path / "project"
    (project / ".worklog").mkdir(parents=True)
    config = project / ".worklog" / "config.yaml"
    config.write_text(
        f"projectName: LLM Proxy\nprefix: LP\nprojectDescription: {description}\n",
        encoding="utf-8",
    )

    script = (
        "import { resolveProjectPitch } from "
        f"{str(SKILL_SCRIPT)!r};\n"
        "// `node -e` puts the first extra argument at argv[1].\n"
        "const root = process.argv[1];\n"
        "const pitch = await resolveProjectPitch(root, {\n"
        "  privateConfigPath: root + '/.worklog/config.private.yaml',\n"
        "  projectConfigPath: root + '/.worklog/config.yaml',\n"
        "  globalConfigPath: root + '/.worklog/absent-global.yaml',\n"
        "  readmeContent: '# Fixture\\n\\nProse that only an LLM could summarise.',\n"
        "  llmFetchFn: async () => { throw new Error('LLM must not be called'); },\n"
        "});\n"
        "process.stdout.write(String(pitch));\n"
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(project)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == description
