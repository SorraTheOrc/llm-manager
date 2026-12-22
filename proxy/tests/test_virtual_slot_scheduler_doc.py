"""Doc-consistency contract for the virtual-slot scheduler decision record.

``docs/dev/virtual-slot-scheduler-LP-0MXNUGC3H006THEC.md`` carries the go/no-go
and the operational config for `LP-0MXNUGC3H006THEC` AC5. These tests keep the
record honest against the committed evidence artefact and the shipped config: a
number edited in the doc without the artefact (or vice versa), or a shipped key
dropped from `proxy/config.yaml`, fails here.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_PATH = REPO_ROOT / "docs" / "dev" / "virtual-slot-scheduler-LP-0MXNUGC3H006THEC.md"
ARTEFACT = (
    REPO_ROOT
    / "proxy"
    / "benchmarks"
    / "results"
    / "pool_bakeoff_virtual_2026_12_15"
    / "summary.json"
)
CONFIG_PATH = REPO_ROOT / "proxy" / "config.yaml"


def _doc() -> str:
    assert DOC_PATH.is_file(), f"decision record missing: {DOC_PATH}"
    return DOC_PATH.read_text(encoding="utf-8")


def _artefact() -> dict:
    return json.loads(ARTEFACT.read_text(encoding="utf-8"))


def test_record_names_the_item_and_its_evidence():
    text = _doc()
    assert "LP-0MXNUGC3H006THEC" in text
    assert "LP-0MXNUFNZM003YTA9" in text
    assert "proxy/benchmarks/results/pool_bakeoff_virtual_2026_12_15/summary.json" in text
    assert "proxy/tests/test_virtual_slot_scheduler.py" in text


def test_record_verdict_matches_the_committed_gates():
    text = _doc()
    report = _artefact()
    assert report["verdict"] == "go"
    assert report["failed_gates"] == []
    assert "verdict **GO**" in text
    candidate = report["arms"][report["candidate"]]["gates"]
    for gate in ("G1", "G2", "G3", "G4", "G5", "G6"):
        assert candidate[gate]["pass"] is True, gate


def test_record_numbers_match_the_artefact():
    text = _doc()
    report = _artefact()
    candidate = report["arms"]["virtual_slots"]
    control = report["arms"]["control_busy_fixed"]
    assert f"{candidate['calibrated']['aggregate_pct']} %" in text
    assert f"{candidate['calibrated']['median_pct_gt20k']} %" in text
    assert f"{round(candidate['raw']['disk_footprint_mib']):,}" in text
    assert f"{round(control['raw']['disk_footprint_mib']):,}" in text
    assert report["baseline_ref"]["aggregate_pct"] == 26.1
    assert report["baseline_ref"]["median_pct_gt20k"] == 15.6
    assert "26.1 % aggregate / 15.6 % median >20k" in text


def test_record_states_the_unchanged_geometry_and_the_bounded_pool():
    text = _doc()
    assert "2 x 327,680" in text
    assert "session_slot_pool_size` stayed `2`" in text
    assert "LP-0MXXWGOKK004NA6U" in text
    assert "local_model_ctx_size` stays `655360`" in text
    assert "20 GiB" in text
    assert "no orphan sidecar" in text


def test_record_documents_every_shipped_config_key():
    text = _doc()
    config = CONFIG_PATH.read_text(encoding="utf-8")
    for key, default in (
        ("session_virtual_slot_enabled", "true"),
        ("session_virtual_slot_pool_size", "8"),
        ("session_snapshot_pool_max_gib", "20"),
        ("session_snapshot_restore_min_cached_ratio", "0.05"),
        ("session_snapshot_restore_cooldown_seconds", "300"),
        ("session_snapshot_retention_priority_seconds", "900"),
    ):
        assert key in text, f"doc must document {key}"
        assert f"{key}: {default}" in config, f"config.yaml must ship {key}: {default}"


def test_record_documents_the_cleanup_story():
    text = _doc()
    assert "scripts/cleanup-slot-cache.sh" in text
    assert "sweep_orphan_sidecars" in text
    assert "enforce_snapshot_budget" in text
