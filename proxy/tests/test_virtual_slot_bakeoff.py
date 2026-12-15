"""Busy-gate-fixed pool bake-off re-run (LP-0MXNUGC3H006THEC AC5).

Pins the committed evidence for the go/no-go: the C2 §4 replay re-run with the
busy gate fixed and the per-turn virtual-slot scheduler's bounded LRU snapshot
pool as the candidate. The evidence files are compared byte-for-byte so the
decision record cannot drift from the code.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import virtual_slot_bakeoff as bakeoff  # noqa: E402


@pytest.fixture(scope="module")
def attempts():
    return bakeoff.base.unique_attempts(bakeoff.base.load_records()[1])


@pytest.fixture(scope="module")
def report(attempts):
    return bakeoff.bakeoff(attempts)


def test_replay_is_deterministic(attempts):
    first = bakeoff.bakeoff(attempts)
    second = bakeoff.bakeoff(attempts)
    assert bakeoff.bakeoff_result_to_json(first) == bakeoff.bakeoff_result_to_json(second)


def test_sentinel_and_work_item_are_recorded(report):
    assert report["sentinel"] == bakeoff.BAKEOFF_SENTINEL
    assert report["work_item"] == "LP-0MXNUGC3H006THEC"
    assert report["parent"] == "LP-0MXNUFNZM003YTA9"
    assert report["busy_gate_fixed"] is True
    assert report["unique_attempts"] == 1016


def test_committed_artefact_matches_a_fresh_run(report):
    payload = bakeoff.bakeoff_result_to_json(report)
    fresh = json.dumps(payload, sort_keys=True, indent=2)
    assert bakeoff.ARTEFACT_PATH.exists(), (
        "the re-run artefact must be committed (regenerate with "
        "python3 proxy/tests/virtual_slot_bakeoff.py --write)"
    )
    assert bakeoff.ARTEFACT_PATH.read_text(encoding="utf-8") == fresh + "\n"


def test_committed_results_note_matches_a_fresh_render(report):
    assert bakeoff.RESULTS_NOTE_PATH.exists()
    assert (
        bakeoff.RESULTS_NOTE_PATH.read_text(encoding="utf-8")
        == bakeoff.render_results_note(report)
    )


def test_verdict_is_go_with_every_gate_passing(report):
    assert report["verdict"] == "go"
    assert report["failed_gates"] == []
    gates = report["arms"][report["candidate"]]["gates"]
    for gate in ("G1", "G2", "G3", "G4", "G5", "G6"):
        assert gates[gate]["pass"] is True, gate
        assert gates[gate]["rationale"]


def test_g1_reuse_thresholds_are_cleared(report):
    candidate = report["arms"]["virtual_slots"]["calibrated"]
    assert candidate["aggregate_pct"] >= bakeoff.base.G1_AGGREGATE_PCT
    assert candidate["median_pct_gt20k"] >= bakeoff.base.G1_MEDIAN_PCT
    delta = report["arms"]["virtual_slots"]["delta_vs_baseline"]
    assert delta["aggregate_pp"] > 10
    assert delta["median_pp_gt20k"] > 0


def test_busy_gate_fix_removes_the_suppression_class(report):
    for name in ("control_busy_fixed", "virtual_slots"):
        arm = report["arms"][name]
        assert arm["config"]["skip_when_busy"] is False
        assert arm["exclusions"]["slot_busy"] == 0
        assert arm["restore_success_rate"] >= bakeoff.base.G2_RESTORE_SUCCESS


def test_geometry_is_the_live_2_slot_schedule(report):
    arm = report["arms"]["virtual_slots"]["config"]
    assert arm["live_slots"] == 2
    assert arm["clamp"] == 126_976
    assert arm["clamp"] == bakeoff.base.effective_per_slot_clamp(2)


def test_bounded_pool_holds_reuse_inside_the_disk_budget(report):
    candidate = report["arms"]["virtual_slots"]["raw"]
    control = report["arms"]["control_busy_fixed"]["raw"]
    assert candidate["disk_footprint_mib"] <= bakeoff.base.DISK_CAP_MIB
    assert candidate["retention_evictions"] > 0
    # The bound is the point: the candidate keeps the same reuse class as the
    # unbounded control in a fraction of the modelled disk footprint.
    assert candidate["disk_footprint_mib"] < 0.5 * control["disk_footprint_mib"]
    assert candidate["local_serve_share"] >= control["local_serve_share"] - 1e-9


def test_prior_busy_relaxed_diagnostic_is_carried(report):
    prior = report["baseline_ref"]["prior_busy_relaxed_diagnostic"]
    assert prior["aggregate_pct"] == pytest.approx(32.06)
    assert prior["median_pct_gt20k"] == pytest.approx(24.33)


def test_harness_is_not_imported_by_any_production_module():
    offenders = []
    for path in (REPO_ROOT / "proxy" / "proxy").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "virtual_slot_bakeoff" in text or "pool_snapshot_bakeoff" in text:
            offenders.append(str(path))
    assert offenders == [], (
        "the bake-off is an analysis tool; no production module may import it: "
        f"{offenders}"
    )


def test_cli_writes_both_artefacts(tmp_path):
    out = tmp_path / "summary.json"
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "virtual_slot_bakeoff.py"), "--write", str(out)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["sentinel"] == bakeoff.BAKEOFF_SENTINEL
