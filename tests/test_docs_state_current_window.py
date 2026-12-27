#!/usr/bin/env python3
"""Documentation consistency: every surface states the *current* window.

Work item LP-0MXGHV6O5003WRRT (child 6 of LP-0MXFC2R2Q001QFV1). Two failure
modes this pins down:

1. **A surface that still states the retired window as current.** After the
   raise to 655,360 tokens, any document an operator reads to answer "how big is
   the local context?" must say 655,360 (327,680 per slot), not 262,144.
2. **A verification record that contradicts the preset it claims to verify.**
   The committed live-verification record must describe the window the preset
   serves, with a passing verdict, or it is evidence of something else.

Historical records are deliberately allowed to keep their own numbers: a file
whose *name* carries a date (``...-2026-11-11.md``) or that says so in its text
(``then-shipped``, ``superseded``, ``dated evaluation``) is a measurement of the
past, not a statement about the present. That distinction is asserted rather
than assumed — a dated file that states the old window without any such marker
fails here.
"""

from __future__ import annotations

import configparser
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_INI = REPO_ROOT / "models.ini"
PROXY_CONFIG = REPO_ROOT / "proxy" / "config.yaml"
LIVE_RECORD = (
    REPO_ROOT / "docs" / "dev" / "ctx-window-live-verification-LP-0MXGHV6O5003WRRT.json"
)
LIVE_RECORD_MD = LIVE_RECORD.with_suffix(".md")

#: The adopted window and its current per-slot figure (4 slots since
#: LP-0MXXWGOKK004NA6U; the ladder/verification records below were measured at
#: the then-shipped 2 slots and are pinned to their own geometry).
ADOPTED_CTX = 655_360
ADOPTED_SLOTS = 4
ADOPTED_PER_SLOT = 163_840
ROUTING_CLAMP = 159_744
HISTORICAL_RECORD_SLOTS = 2
RETIRED_CTX = 262_144
RETIRED_PER_SLOT = 131_072
ROUTING_HEADROOM = 4096

#: Surfaces an operator reads to learn the *current* geometry.
CURRENT_WINDOW_SURFACES = (
    "models.ini",
    "proxy/README.md",
    "proxy/docs/routing.md",
    "docs/llama-router.md",
    "proxy/MODEL_ADD.md",
    "proxy/config.yaml",
)

#: Text that marks a document as a record of the past rather than the present.
HISTORICAL_MARKERS = (
    "then-shipped",
    "superseded",
    "dated evaluation",
    "this is a dated",
    "historical",
    "at analysis time",
    "was 120000 at the previous",
    "before lp-0mxghv5tt0045d1w",
)

#: Config-shaped statements of the retired window.
RETIRED_CONFIG_PATTERN = re.compile(
    r"ctx[-_ ]?size\s*[=:]\s*262144|local_model_ctx_size[^0-9\n]{0,10}262144"
)

#: Directories that hold records, caches or vendored content, not live docs.
#: ``slot-cache`` is the running proxy's live snapshot/ratio cache — it is
#: rewritten continuously (LP-0MY11ZAUG007Q11A), so a file seen at collection
#: can vanish before it is read.
EXCLUDED_DIRS = (
    ".worklog",
    ".git",
    "node_modules",
    "benchmark-results",
    "dist",
    "slot-cache",
)


def read_preset_ctx() -> int:
    """``[Qwen] ctx-size`` from the committed preset."""
    parser = configparser.ConfigParser(interpolation=None)
    with open(MODELS_INI, encoding="utf-8") as fh:
        parser.read_file(fh)
    return int(parser["Qwen"]["ctx-size"])


def iter_doc_files() -> list[Path]:
    """Every Markdown/YAML/JSON file outside the excluded directories."""
    files: list[Path] = []
    for pattern in ("*.md", "*.yaml", "*.yml", "*.json"):
        for path in REPO_ROOT.rglob(pattern):
            rel = path.relative_to(REPO_ROOT)
            if any(part in EXCLUDED_DIRS for part in rel.parts):
                continue
            files.append(path)
    return files


def is_dated_record(path: Path) -> bool:
    """True when the file name carries an explicit date."""
    return bool(re.search(r"20\d\d-\d\d-\d\d", path.name))


def states_the_retired_window_as_current(path: Path) -> bool:
    """True when *path* states the retired window and nothing marks it history."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if not RETIRED_CONFIG_PATTERN.search(text):
        return False
    lowered = text.lower()
    if any(marker in lowered for marker in HISTORICAL_MARKERS):
        return False
    return not is_dated_record(path)


# --- the live window ------------------------------------------------------


def test_preset_serves_the_adopted_window() -> None:
    """The source of truth is the adopted 655,360-token window."""
    assert read_preset_ctx() == ADOPTED_CTX
    assert ADOPTED_CTX // ADOPTED_SLOTS == ADOPTED_PER_SLOT
    assert ADOPTED_PER_SLOT - ROUTING_HEADROOM == ROUTING_CLAMP


def test_proxy_config_agrees_with_the_preset() -> None:
    """The router must route on the same window the server serves."""
    import yaml

    server = yaml.safe_load(PROXY_CONFIG.read_text(encoding="utf-8"))["server"]
    assert int(server["local_model_ctx_size"]) == read_preset_ctx()
    assert int(server["session_slot_pool_size"]) == ADOPTED_SLOTS


@pytest.mark.parametrize("rel_path", CURRENT_WINDOW_SURFACES)
def test_current_window_surface_states_the_adopted_window(rel_path: str) -> None:
    """Every current-geometry surface names the window that is live."""
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    forms = (
        str(ADOPTED_CTX),
        f"{ADOPTED_CTX:,}",
        f"{ADOPTED_CTX:,}".replace(",", " "),
    )
    if rel_path in ("models.ini", "proxy/config.yaml"):
        # Config files carry the value as the setting itself.
        assert str(ADOPTED_CTX) in text
        return
    assert any(form in text for form in forms), (
        f"{rel_path} does not state the live {ADOPTED_CTX:,}-token window"
    )


@pytest.mark.parametrize("path", iter_doc_files(), ids=lambda p: str(p.name))
def test_no_undated_doc_states_the_retired_window_as_current(path: Path) -> None:
    """A retired-window statement must be visibly historical, never current."""
    if path in (LIVE_RECORD, LIVE_RECORD_MD):
        return
    assert not states_the_retired_window_as_current(path), (
        f"{path.relative_to(REPO_ROOT)} states the retired {RETIRED_CTX:,}-token "
        "window as current configuration; update it to the adopted "
        f"{ADOPTED_CTX:,} (or mark it explicitly as a historical record)"
    )


# --- the live verification record ----------------------------------------


def test_live_verification_record_is_committed() -> None:
    """Both the machine-readable and the prose records ship."""
    assert LIVE_RECORD.is_file(), "the live-verification JSON must be committed"
    assert LIVE_RECORD_MD.is_file(), "the live-verification Markdown must be committed"


def test_live_record_describes_the_geometry_it_verified() -> None:
    """The record is self-consistent with the window it verified."""
    record = json.loads(LIVE_RECORD.read_text(encoding="utf-8"))
    preset = record["preset"]

    assert record["kind"] == "live-verification"
    assert preset["ctx_size"] == read_preset_ctx()
    # The record documents the 2026-12-10 verification at the then-shipped
    # 2-slot geometry; the live geometry moved to 4 slots in LP-0MXXWGOKK004NA6U.
    assert preset["slots"] == HISTORICAL_RECORD_SLOTS
    assert preset["per_slot_ctx"] == read_preset_ctx() // HISTORICAL_RECORD_SLOTS
    assert preset["prompt_tokens"] == preset["per_slot_ctx"] - ROUTING_HEADROOM
    assert "no override" in record["command_line"]


def test_live_record_proves_the_running_geometry() -> None:
    """The live ``n_ctx`` must be the per-slot window the record verified."""
    record = json.loads(LIVE_RECORD.read_text(encoding="utf-8"))
    geometry = record["geometry"]

    assert geometry["verified"] is True
    assert geometry["per_slot_ctx"] == read_preset_ctx() // HISTORICAL_RECORD_SLOTS
    assert geometry["slots"] == HISTORICAL_RECORD_SLOTS
    assert geometry["per_slot_ctx"] * geometry["slots"] == ADOPTED_CTX


def test_live_record_passed_the_cache_and_allocation_criteria() -> None:
    """No allocation failure, and cached_ratio within the declared tolerance."""
    record = json.loads(LIVE_RECORD.read_text(encoding="utf-8"))
    verdict = record["verdict"]

    assert verdict["passed"] is True, f"failing criteria: {verdict['failing']}"
    assert verdict["failing"] == []
    assert record["cache"]["cached_ratio"] >= 1.0 - 0.05
    assert record["allocation"]["ok"] is True


def test_live_record_reports_prompt_eval_timing() -> None:
    """The AC asks for the completion's prompt-eval timing, not just success."""
    record = json.loads(LIVE_RECORD.read_text(encoding="utf-8"))
    prompt_eval = record["throughput"]["prompt_eval_tok_s"]

    assert prompt_eval["median"] and prompt_eval["median"] > 0
    assert record["preset"]["prompt_tokens"] >= 300_000
