#!/usr/bin/env python3
"""The live local preset surface is the chat model plus the embedder, nothing else.

LP-0MXFC29HM0015GO8 drops every preset nobody runs: ``[Qwen3-MTP]``, ``[gemma4]``
and ``[Qwen2.5-7B]`` leave ``models.ini``, and the ``gpt120``/``qwen3-mtp``/
``gemma4`` cases leave ``start-llama.sh``. Two consequences are pinned here so the
presets cannot creep back:

* ``models.ini`` declares exactly ``[global]``, the chat preset and
  ``[mxbai-embed]``, and ``start-llama.sh`` offers only those cases;
* the compaction summariser is bound to the surviving chat preset — it used to
  point at ``[Qwen2.5-7B]``, the dedicated backend this change removes, so a
  leftover binding would name a model the router can no longer load.
"""

from __future__ import annotations

import os
import re
import subprocess

import pytest
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_INI = os.path.join(REPO_ROOT, "models.ini")
START_LLAMA = os.path.join(REPO_ROOT, "start-llama.sh")
PROXY_CONFIG = os.path.join(REPO_ROOT, "proxy", "config.yaml")

#: The only surviving presets: the chat model and the embedder.
CHAT_PRESET = "Qwen3"
EMBED_PRESET = "mxbai-embed"
GLOBAL_SECTION = "global"

#: Presets deleted from ``models.ini`` and their ``start-llama.sh`` cases.
REMOVED_SECTIONS = ("Qwen3-MTP", "gemma4", "Qwen2.5-7B")
REMOVED_CASES = ("gpt120", "qwen3-mtp", "gemma4")

#: Every spelling a stale reference could use for a removed preset.
REMOVED_NAME_RE = re.compile(
    r"Qwen3-MTP|qwen3-mtp|Qwen2\.5-7B|qwen2\.5-7b|gemma4|gemma-4|gpt120"
)

#: Live runtime surface: config, launcher, proxy code, examples and the shipped
#: unit file. Dated measurement records under ``docs/`` are deliberately excluded
#: (they report what was measured then) as are test fixtures.
LIVE_SURFACE = (
    "models.ini",
    "start-llama.sh",
    "proxy/config.yaml",
    "examples/session_client.py",
    "docs/systemd/llama-proxy.service",
)


def _section_names() -> list[str]:
    """Section names declared in ``models.ini``, in file order."""
    names: list[str] = []
    with open(MODELS_INI, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                names.append(stripped[1:-1].strip())
    return names


def _case_labels() -> list[str]:
    """Top-level ``case "$model" in`` labels offered by ``start-llama.sh``."""
    with open(START_LLAMA, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    start = next(
        index for index, line in enumerate(lines) if line.startswith('case "$model" in')
    )
    labels: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("esac"):
            break
        match = re.match(r"^  ([A-Za-z0-9_.-]+)\)\s*$", line)
        if match:
            labels.append(match.group(1))
    return labels


def _proxy_config() -> dict:
    with open(PROXY_CONFIG, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_models_ini_declares_only_the_two_live_presets():
    assert _section_names() == [GLOBAL_SECTION, EMBED_PRESET, CHAT_PRESET]


@pytest.mark.parametrize("preset", REMOVED_SECTIONS)
def test_models_ini_no_longer_declares_a_removed_preset(preset):
    assert preset not in _section_names()


@pytest.mark.parametrize("preset", REMOVED_SECTIONS)
def test_models_ini_no_longer_names_a_removed_preset(preset):
    """Deleted sections leave no orphaned key or comment behind."""
    with open(MODELS_INI, encoding="utf-8") as handle:
        assert preset not in handle.read()


def test_start_llama_offers_only_the_two_live_cases():
    assert _case_labels() == [CHAT_PRESET.lower(), EMBED_PRESET]


@pytest.mark.parametrize("removed", REMOVED_CASES)
def test_start_llama_rejects_a_removed_case(removed):
    proc = subprocess.run(
        ["bash", START_LLAMA, removed],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    output = proc.stdout + proc.stderr
    assert "Unrecognized model" in output
    usage = next(line for line in output.splitlines() if "Supported models:" in line)
    offered = [item.strip() for item in usage.split("Supported models:")[1].split(",")]
    assert offered == ["Qwen3", "MXBAI-Embed", "Router"]


def test_summarizer_is_bound_to_the_surviving_chat_preset():
    """The summariser loses its dedicated backend, so it must name the chat preset."""
    server = _proxy_config()["server"]
    summarizer = server["summarizer_model"]
    assert summarizer["type"] == "local"
    assert summarizer["llama_model"] == CHAT_PRESET
    assert summarizer["llama_model"] in _section_names()


@pytest.mark.parametrize("relative_path", LIVE_SURFACE)
def test_live_surface_names_no_removed_preset(relative_path):
    path = os.path.join(REPO_ROOT, relative_path)
    with open(path, encoding="utf-8") as handle:
        matches = REMOVED_NAME_RE.findall(handle.read())
    assert matches == [], f"{relative_path} still names removed preset(s): {matches}"


def test_proxy_package_names_no_removed_preset():
    """Code defaults and docstrings must not point at a preset that will not load."""
    offenders: dict[str, list[str]] = {}
    package_dir = os.path.join(REPO_ROOT, "proxy", "proxy")
    for name in sorted(os.listdir(package_dir)):
        if not name.endswith(".py"):
            continue
        path = os.path.join(package_dir, name)
        with open(path, encoding="utf-8") as handle:
            matches = REMOVED_NAME_RE.findall(handle.read())
        if matches:
            offenders[f"proxy/proxy/{name}"] = matches
    assert offenders == {}
