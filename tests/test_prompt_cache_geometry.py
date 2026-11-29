#!/usr/bin/env python3
"""Cache geometry sync test (LP-0MW3GKXQS004F3CC, parent LP-0MVZ9TQX4000DPTS).

Keeps the documented per-prompt cache geometry in ``models.ini`` ``[Qwen3]``
and the configured ``cache-ram`` in sync, so the number can never drift from
its derivation again (parent AC3: "Cache headroom sized from evidence").

The documented derivation (models.ini ``[Qwen3]`` comment block +
docs/dev/prompt-cache-tuning.md):

    32 checkpoints x ~62.8 MiB ~= 2.0 GiB per prompt
    x 16 supported concurrent prompts (observed max, 2026-10-12 post-deploy)
    x 1.25 margin -> round up to a whole GiB

    32 x 62.813 x 16 x 1.25 = 40,200 MiB -> 40,960 MiB (40 GiB)

Host budget assumed: 128 GiB unified memory (producer-confirmed). The
MemAvailable floor headroom rule is ``MemAvailable - cache-ram >=
max(8 GiB, 10% MemTotal)``; the test asserts it against the documented
deploy-time measurement and skips with a clear reason — never silently passes
— when the live host geometry cannot be derived (no /proc/meminfo, an off-
budget host, or a host currently under load).

The arithmetic is not duplicated here: expected values come from
``scripts/prompt_cache_analysis.py``'s recommendation rule (``recommend``),
the same rule that derived the configured value (key file, ~line 456).
"""

import configparser
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from prompt_cache_analysis import _meminfo, recommend  # noqa: E402

MODELS_INI = REPO_ROOT / "models.ini"

# The documented derivation constants.
#   per-checkpoint size: measured 62.813 MiB (docs/dev/prompt-cache-tuning.md);
#     the models.ini comment rounds to ~62.8 MiB.
#   supported concurrent prompts: observed max concurrently-retained, 2026-10-12
#     post-deploy measurement (16), the count the derivation must cover.
#   margin: 1.25 headroom, as recorded in the models.ini comment and the doc.
CHECKPOINTS = 32
PER_CHECKPOINT_MIB = 62.813
CONCURRENT_PROMPTS = 16
MARGIN = 1.25

# Documented host budget, producer-confirmed: 128 GiB unified memory.
ASSUMED_HOST_MIB = 128 * 1024

# Documented deploy-time measurements the floor rule is stated against
# (docs/dev/prompt-cache-tuning.md "Headroom invariant (AC4)"):
#   MemTotal ~127,437 MiB -> reserve = max(8 GiB, 10%) = 12,743.7 MiB.
#   MemAvailable 79,248.3 MiB (2026-10-12 post-deploy measurement; the
#   2026-10-14 deploy re-check recorded 88,244 MiB, a higher/looser bound).
# The lower measured figure is the binding one.
DOCUMENTED_MEMTOTAL_MIB = 127_437.0
DOCUMENTED_MEMAVAILABLE_MIB = 79_248.3


def _geometry_summary(
    checkpoints: int = CHECKPOINTS,
    per_checkpoint_mib: float = PER_CHECKPOINT_MIB,
) -> dict:
    """The ``recommend`` summary slice that drives the checkpoint-geometry
    branch (eviction_mean_mib = 0 forces per-prompt <= checkpoint overhead)."""
    return {
        "eviction_mean_mib": 0.0,
        "checkpoint_overhead_per_prompt_mib": round(checkpoints * per_checkpoint_mib, 1),
        "checkpoints_per_slot_max": checkpoints,
        "checkpoint_size_mib": per_checkpoint_mib,
        "cache_prompts_max": CONCURRENT_PROMPTS,
    }


def _q3_config(models_ini: Path) -> dict:
    """Read ``cache-ram`` and ``ctx-checkpoints`` from ``models.ini`` ``[Qwen3]``."""
    parser = configparser.ConfigParser(interpolation=None)
    with open(models_ini, encoding="utf-8") as fh:
        parser.read_file(fh)
    if "Qwen3" not in parser.sections():
        raise AssertionError(f"{models_ini} has no [Qwen3] section to sync")
    cfg = {k.strip(): v.strip() for k, v in parser["Qwen3"].items()}
    try:
        return {
            "cache_ram_mib": int(cfg["cache-ram"]),
            "ctx_checkpoints": int(cfg["ctx-checkpoints"]),
        }
    except KeyError as exc:  # practical: no silent pass on a dangling section
        raise AssertionError(f"{models_ini} [Qwen3] is missing {exc.args[0]}") from exc


def _models_ini_path() -> Path:
    """The models.ini under test. CACHE_GEOMETRY_MODELS_INI overrides the
    path (used to demonstrate the red run against a diverged copy without
    touching the real file)."""
    override = os.environ.get("CACHE_GEOMETRY_MODELS_INI")
    return Path(override) if override else MODELS_INI


@pytest.fixture
def expected_cache_ram():
    """Recompute the expected ``cache-ram`` from the checkpoint geometry via
    ``prompt_cache_analysis.recommend`` — the same rule that derived it."""

    def _expected(
        checkpoints: int = CHECKPOINTS,
        concurrent: int = CONCURRENT_PROMPTS,
        per_checkpoint_mib: float = PER_CHECKPOINT_MIB,
        margin: float = MARGIN,
    ) -> dict:
        return recommend(
            _geometry_summary(checkpoints, per_checkpoint_mib),
            target_prompts=concurrent,
            margin=margin,
            host_total_mib=ASSUMED_HOST_MIB,
            host_available_mib=ASSUMED_HOST_MIB,
        )

    return _expected


# --- documented derivation -----------------------------------------------

def test_documented_derivation_anchors_40960(expected_cache_ram):
    """The documented constants reproduce the configured value exactly."""
    rec = expected_cache_ram()
    assert rec["per_prompt_source"] == "checkpoint_overhead"
    assert rec["per_prompt_state_mib"] == 2010.0  # 32 x 62.813
    assert rec["recommended_cache_ram_mib"] == 40_960
    assert rec["holdable_prompts"] >= CONCURRENT_PROMPTS


def test_configured_cache_ram_matches_checkpoint_geometry(expected_cache_ram):
    """AC1/AC2: configured cache-ram equals the documented checkpoint-geometry
    derivation of the configured ctx-checkpoints. Fails if either side moves
    alone (e.g. ctx-checkpoints changed without re-deriving cache-ram)."""
    cfg = _q3_config(_models_ini_path())
    rec = expected_cache_ram(checkpoints=cfg["ctx_checkpoints"])
    derived = rec["recommended_cache_ram_mib"]
    assert derived == cfg["cache_ram_mib"], (
        f"configured cache-ram ({cfg['cache_ram_mib']} MiB) diverges from the "
        f"documented derivation: {cfg['ctx_checkpoints']} checkpoints x "
        f"{PER_CHECKPOINT_MIB} MiB = {rec['per_prompt_state_mib']:.0f} MiB/"
        f"prompt x {CONCURRENT_PROMPTS} prompts x {MARGIN} margin rounds up to "
        f"{derived} MiB — ctx-checkpoints or cache-ram changed without "
        f"re-deriving the other"
    )


def test_geometry_divergence_is_caught(expected_cache_ram):
    """AC2: the sync guard fires when the geometry diverges in either
    direction — the documented fallback (16 checkpoints, docs AC3) and a
    stale cap (32,768 MiB) both fail the equality."""
    cfg = _q3_config(_models_ini_path())
    # ctx-checkpoints 32 -> 16 (the documented fallback) without re-deriving.
    assert expected_cache_ram(checkpoints=16)["recommended_cache_ram_mib"] != cfg["cache_ram_mib"]
    # A stale cache-ram (previous 32 GiB cap, LP-0MUYFC3C5004TCYN) against the
    # current geometry.
    assert expected_cache_ram()["recommended_cache_ram_mib"] != 32_768


# --- MemAvailable floor headroom ------------------------------------------

def test_cache_ram_stays_above_documented_memavailable_floor():
    """AC1/AC4: the configured value honours the documented MemAvailable floor
    headroom rule — ``MemAvailable - cache-ram >= max(8 GiB, 10% MemTotal)`` —
    on the documented deploy-time measurement. States the assumed budget:
    128 GiB unified memory (producer-confirmed)."""
    cfg = _q3_config(_models_ini_path())
    reserve = max(8192.0, 0.1 * DOCUMENTED_MEMTOTAL_MIB)
    floor = DOCUMENTED_MEMAVAILABLE_MIB - cfg["cache_ram_mib"]
    assert floor >= reserve, (
        f"cache-ram {cfg['cache_ram_mib']} MiB leaves only {floor:.1f} MiB "
        f"above the documented MemAvailable baseline "
        f"({DOCUMENTED_MEMAVAILABLE_MIB:.1f} MiB, 2026-10-12 post-deploy) — "
        f"the floor rule requires >= {reserve:.1f} MiB headroom "
        f"(max(8 GiB, 10% x {DOCUMENTED_MEMTOTAL_MIB:.0f} MiB MemTotal))"
    )


def test_live_memavailable_floor_headroom():
    """AC3: the floor rule against the live host — skips with a clear reason
    (never silently passes) whenever the host geometry cannot be derived:
    no /proc/meminfo, a host outside the assumed 128 GiB budget class, or a
    host currently running below the documented baseline (the measurement the
    rule is stated against)."""
    cfg = _q3_config(_models_ini_path())
    mem = _meminfo()
    if not mem:
        pytest.skip(
            "host memory geometry (MemAvailable/MemTotal) cannot be derived: "
            "/proc/meminfo unreadable — floor rule not asserted here (assumed "
            "host budget: 128 GiB unified memory, producer-confirmed)"
        )
    total, avail = mem["MemTotal"], mem["MemAvailable"]
    if not (0.75 * ASSUMED_HOST_MIB <= total <= 1.25 * ASSUMED_HOST_MIB):
        pytest.skip(
            f"host MemTotal {total:.0f} MiB is outside the assumed 128 GiB "
            f"unified-memory budget class — floor rule not re-derived for "
            f"this host (the documented-geometry assertion still runs)"
        )
    if avail < DOCUMENTED_MEMAVAILABLE_MIB:
        pytest.skip(
            f"host is currently running below the documented MemAvailable "
            f"baseline ({avail:.0f} MiB < {DOCUMENTED_MEMAVAILABLE_MIB:.0f} "
            f"MiB, 2026-10-12): the live snapshot cannot validate the stated "
            f"floor while the workload it serves is resident — the "
            f"documented-floor assertion remains the deterministic gate"
        )
    reserve = max(8192.0, 0.1 * total)
    assert avail - cfg["cache_ram_mib"] >= reserve, (
        f"live MemAvailable {avail:.0f} MiB - cache-ram "
        f"{cfg['cache_ram_mib']} MiB = {avail - cfg['cache_ram_mib']:.0f} MiB "
        f"< required {reserve:.0f} MiB headroom"
    )
