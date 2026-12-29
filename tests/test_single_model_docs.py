#!/usr/bin/env python3
"""Documentation consistency: the single-model branch is documented as shipped.

Work item LP-0MY6IJ18D00506I8 (child of LP-0MXGT1PSK001B5BW). The role-driven
single-model fix landed in LP-0MY6IJ0JR006FGXR: the launcher takes its role
from the preset's own ``embeddings`` / ``pooling`` keys, prints the resolved
``MODE=`` line, and resolves ``-ngl`` from ``LLAMA_NGL`` → ``[global] ngl`` →
loud failure (no silent ``-ngl 0``). Three documentation surfaces must state
that behaviour, and one stale claim must not survive:

1. ``docs/llama-router.md`` has a dedicated single-model section covering role
   selection, the ``MODE=`` startup line and the ``-ngl`` resolution order.
2. ``README.md``'s GPU Offload section describes ``LLAMA_NGL`` and the
   embeddings role keys instead of claiming single-model mode uses ``-ngl 99``.
3. ``models.ini`` comments name ``embeddings`` and ``pooling`` as the preset
   role keys that select embeddings mode.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ROUTER_DOC = REPO_ROOT / "docs" / "llama-router.md"
README = REPO_ROOT / "README.md"
MODELS_INI = REPO_ROOT / "models.ini"


def _section(text: str, heading_pattern: str) -> str:
    """Return the body of the first ``##`` section whose heading matches."""
    match = re.search(
        rf"^##[^\n]*{heading_pattern}[^\n]*\n(.*?)(?=^## |\Z)",
        text,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    assert match, f"no '##' section matching {heading_pattern!r} found"
    return match.group(0)


def test_router_doc_documents_single_model_branch():
    text = ROUTER_DOC.read_text()
    section = _section(text, r"[Ss]ingle-model")
    lowered = section.lower()
    # Role selection from the preset's declared keys.
    assert "embeddings" in lowered
    assert "pooling" in lowered
    # The launcher prints the resolved mode.
    assert "MODE=" in section
    # -ngl resolution order: LLAMA_NGL -> [global] ngl -> clear failure.
    assert "LLAMA_NGL" in section
    assert re.search(r"\[global\][^\n]*\bngl\b|\bngl\b[^\n]*\[global\]", section)
    assert re.search(r"fail", lowered)


def test_readme_single_model_ngl_description_matches_launcher():
    text = README.read_text()
    section = _section(text, r"GPU Offload")
    # The stale claim that single-model mode hardcodes -ngl 99 is gone.
    assert not re.search(
        r"[Ss]ingle-model mode also uses.*-ngl 99", text
    ), "README still claims single-model mode uses -ngl 99"
    # The shipped resolution order is described instead.
    assert "LLAMA_NGL" in section
    assert "embeddings" in section.lower()
    assert "pooling" in section.lower()


def test_models_ini_comments_name_role_keys():
    text = MODELS_INI.read_text()
    comment_lines = [
        line for line in text.splitlines() if line.strip().startswith("#")
    ]
    joined = "\n".join(comment_lines).lower()
    assert "embeddings" in joined, "models.ini comments never name the embeddings key"
    assert "pooling" in joined, "models.ini comments never name the pooling key"
    assert re.search(r"role", joined), (
        "models.ini comments do not present embeddings/pooling as role keys"
    )
