#!/usr/bin/env python3
"""The live local chat identity is ``Qwen`` — version-free, everywhere.

LP-0MXFC2AGX003PAQV retires the ``Qwen3`` name used for the preset key, the
``start-llama.sh`` case, the proxy provider/model bindings, the vendored
tokeniser key and the display name. The version number is dropped deliberately
so a future model swap does not need another rename.

Historical data is explicitly out of scope: dated measurement records under
``docs/`` stay byte-identical and the parsers keep attributing already-written
``name=Qwen3`` log lines (covered by the proxy-usage-analysis parser tests).
The retained ``qwen3`` tokeniser registry entry exists only for the rollback
preset.
"""

from __future__ import annotations

import os
import re
import sys

import pytest
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "proxy"))
MODELS_INI = os.path.join(REPO_ROOT, "models.ini")
START_LLAMA = os.path.join(REPO_ROOT, "start-llama.sh")
PROXY_CONFIG = os.path.join(REPO_ROOT, "proxy", "config.yaml")

LIVE_NAME = "Qwen"
LOCAL_PROVIDER_PREFIX = "local-qwen"
LIVE_TOKENIZER = "qwen"

LOCAL_MODELS = ("private", "plan", "author", "code")


def _models_ini() -> str:
    with open(MODELS_INI, encoding="utf-8") as handle:
        return handle.read()


def _section_names() -> list[str]:
    names: list[str] = []
    for line in _models_ini().splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            names.append(stripped[1:-1].strip())
    return names


def _start_llama_case_labels() -> list[str]:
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


def _local_providers() -> list[dict]:
    providers: list[dict] = []
    for model in _proxy_config()["models"].values():
        if not isinstance(model, dict):
            continue
        for entry in model.get("providers", []):
            if isinstance(entry, dict) and entry.get("type") == "local":
                providers.append(entry)
    return providers


def test_models_ini_declares_the_version_free_chat_preset():
    assert LIVE_NAME in _section_names()
    assert "Qwen3" not in _section_names()


def test_models_ini_carries_no_old_preset_name():
    assert "[Qwen3]" not in _models_ini()


def test_start_llama_offers_the_version_free_case():
    assert "qwen" in _start_llama_case_labels()
    assert "qwen3" not in _start_llama_case_labels()


def test_chat_local_providers_use_the_version_free_identity():
    chat_providers = [
        entry for entry in _local_providers() if entry["llama_model"] != "mxbai-embed"
    ]
    assert chat_providers, "expected live chat provider entries"
    for entry in chat_providers:
        assert entry["name"].startswith(LOCAL_PROVIDER_PREFIX), entry
        assert entry["name"] != "local-qwen3", entry
        assert entry["llama_model"] == LIVE_NAME, entry


def test_live_local_models_bind_the_version_free_tokenizer():
    cfg = _proxy_config()
    for model in LOCAL_MODELS:
        entry = cfg["models"][model]
        assert entry["tokenizer"] == LIVE_TOKENIZER, (
            f"{model} must reference tokenizer: {LIVE_TOKENIZER}"
        )


def test_summarizer_binds_the_version_free_identity():
    summarizer = _proxy_config()["server"]["summarizer_model"]
    assert summarizer["llama_model"] == LIVE_NAME


def test_tokenizer_registry_exposes_live_and_legacy_entries():
    from proxy.tokenizers import TOKENIZER_REGISTRY

    assert LIVE_TOKENIZER in TOKENIZER_REGISTRY
    # Retained for the rollback preset — it is not the live binding.
    assert "qwen3" in TOKENIZER_REGISTRY


def test_proxy_code_defaults_use_the_version_free_identity():
    from proxy.provider import compaction_config

    from proxy import router_helpers

    assert router_helpers.LAST_RESORT_MODEL_ID == LIVE_NAME
    cfg = compaction_config({})
    assert cfg["summarizer_model_name"] == LIVE_NAME


@pytest.mark.parametrize(
    "relative_path",
    [
        "models.ini",
        "start-llama.sh",
        "proxy/config.yaml",
    ],
)
def test_live_surface_has_no_old_binding(relative_path):
    """The old preset/provider/model spellings cannot creep back."""
    path = os.path.join(REPO_ROOT, relative_path)
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    offenders = [
        token
        for token in ("[Qwen3]", "local-qwen3", "llama_model: Qwen3", "tokenizer: qwen4")
        if token in text
    ]
    assert offenders == [], f"{relative_path} still uses {offenders}"
