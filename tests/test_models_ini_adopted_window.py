#!/usr/bin/env python3
"""The live preset's adopted window, pinned to its measurement record.

Work item LP-0MXGHV50F002J7BU (child 4 of LP-0MXFC2R2Q001QFV1). The window in
``models.ini`` is now a *measured* number, so it must equal the rung the
measurement record adopted, and every constant derived from it must follow:

* ``ctx-size`` equals the adopted ``ctx_size`` in
  ``docs/dev/ctx-ladder-measurement-LP-0MXGHV4620098YTL.json``;
* the derived per-slot context (ctx-size / 2 slots) and the routing clamp
  (per-slot - 4,096 headroom) equal the figures the preset's commentary quotes;
* ``cache-ram`` is the largest whole-GiB step the adopted window's measured
  headroom permits with the floor **and** the co-tenant allowance intact, and
  the next step up would breach it (that is why the ladder stopped where it
  did);
* ``ctx-checkpoints`` is a deliberate retention: the per-prompt checkpoint cost
  at the new window is documented and the cache still holds the stated number
  of full-context prompts.

These are drift guards: an edit to one side without the other fails here rather
than silently over-committing the host.
"""

from __future__ import annotations

import configparser
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_INI = REPO_ROOT / "models.ini"
MEASUREMENT_RECORD = (
    REPO_ROOT
    / "docs"
    / "dev"
    / "ctx-ladder-measurement-LP-0MXGHV4620098YTL.json"
)

#: Geometry fixed by decision for this ladder (2 slots, q8_0 K/V).
SLOTS = 2
#: Routing-clamp headroom kept below the per-slot context.
CLAMP_HEADROOM_TOKENS = 4096
#: Measured per-checkpoint cost at the 262,144-token window (327,680 per slot
#: at the adopted window is 2.5x that, so the per-checkpoint cost scales to
#: 2.5x — see the ``ctx-checkpoints`` commentary in ``models.ini``).
MEASURED_CHECKPOINT_MIB_AT_131K_SLOT = 63.094
WINDOW_SCALE = 655_360 / 262_144


def read_preset() -> dict[str, str]:
    """Read ``[Qwen]`` from the live preset as a stripped string mapping."""
    parser = configparser.ConfigParser(interpolation=None)
    with open(MODELS_INI, encoding="utf-8") as fh:
        parser.read_file(fh)
    assert "Qwen" in parser.sections(), "models.ini has no [Qwen] section"
    return {k.strip(): v.strip() for k, v in parser["Qwen"].items()}


def read_record() -> dict:
    """Load the committed measurement record."""
    return json.loads(MEASUREMENT_RECORD.read_text(encoding="utf-8"))


def adopted_rung() -> dict:
    """The ladder rung the record adopted."""
    record = read_record()
    adopted = record["adoption"]["ctx_size"]
    return next(r for r in record["ladder"] if r["ctx_size"] == adopted)


# --- the window -----------------------------------------------------------


def test_preset_window_is_the_adopted_rung() -> None:
    """The live window must be the measured, adopted size — not a guess."""
    preset = read_preset()
    adoption = read_record()["adoption"]

    assert int(preset["ctx-size"]) == adoption["ctx_size"]
    assert int(preset["ctx-size"]) // SLOTS == adoption["per_slot_ctx"]


def test_derived_geometry_matches_the_commentary() -> None:
    """Per-slot context and the routing clamp follow from the window."""
    ctx = int(read_preset()["ctx-size"])

    assert ctx // SLOTS == 327_680
    assert ctx // SLOTS - CLAMP_HEADROOM_TOKENS == 323_584


def test_preset_comment_names_the_work_item_and_its_record() -> None:
    """A reader is pointed at the measurement, not left with a magic number."""
    text = MODELS_INI.read_text(encoding="utf-8")

    assert "LP-0MXGHV50F002J7BU" in text
    assert "ctx-ladder-measurement-LP-0MXGHV4620098YTL.md" in text


# --- cache-ram ------------------------------------------------------------


def test_cache_ram_is_the_largest_step_the_measured_headroom_allows() -> None:
    """40,960 MiB must be derived, and the next step must breach the budget."""
    record = read_record()
    preset = read_preset()
    cache_ram = int(preset["cache-ram"])
    required = record["inputs"]["required_headroom_mib"]
    headroom = adopted_rung()["mem_available_warm_mib"]
    cap = headroom - required

    assert cache_ram <= cap, (
        f"cache-ram {cache_ram} MiB exceeds the {cap:.1f} MiB the adopted "
        f"window's measured headroom permits with floor + co-tenant intact"
    )
    next_step = cache_ram + 1024
    assert next_step > cap, (
        f"a {next_step} MiB cache would still fit under {cap:.1f} MiB, so the "
        "configured 40 GiB is not the largest step the arithmetic allows"
    )
    assert cache_ram == 40 * 1024


def test_cache_ram_keeps_the_worst_case_prompt_cache_solvent() -> None:
    """Filling the cache must still leave floor + co-tenant available."""
    record = read_record()
    preset = read_preset()
    required = record["inputs"]["required_headroom_mib"]
    headroom = adopted_rung()["mem_available_warm_mib"]

    assert headroom - int(preset["cache-ram"]) >= required


# --- ctx-checkpoints ------------------------------------------------------


def test_checkpoint_retention_is_justified_by_the_documented_cost() -> None:
    """32 checkpoints stays, and the per-prompt cost at the new window holds."""
    preset = read_preset()
    checkpoints = int(preset["ctx-checkpoints"])
    cache_ram = int(preset["cache-ram"])

    assert checkpoints == 32, (
        "ctx-checkpoints is deliberately retained at 32; if it changes, the "
        "prompt-cache caveat in models.ini must be re-derived with it"
    )
    per_checkpoint = MEASURED_CHECKPOINT_MIB_AT_131K_SLOT * WINDOW_SCALE
    per_prompt = checkpoints * per_checkpoint
    full_context_prompts = cache_ram // per_prompt

    assert round(per_checkpoint, 1) == 157.7
    assert round(per_prompt) == 5048
    assert full_context_prompts == 8, (
        "the documented caveat says the cache holds ~8 full-context prompts "
        "at the adopted window"
    )


def test_commentary_documents_the_prompt_cache_caveat() -> None:
    """The larger-prompt cache caveat must be stated, not implied."""
    text = MODELS_INI.read_text(encoding="utf-8")

    assert "PROMPT-CACHE CAVEAT" in text
    assert "8 full-context prompts" in text
    assert "157.7 MiB" in text
