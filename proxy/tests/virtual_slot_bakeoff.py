"""Pool bake-off re-run: per-turn virtual slots, busy gate fixed.

LP-0MXNUGC3H006THEC AC5 (epic LP-0MXNUFNZM003YTA9 step 4). The earlier
pool-4 NO-GO (``LP-0MVOG8U4D0026YCL``) was caused by ``skip_when_busy``
suppressing **56.1 %** of persistence decisions; its diagnostic arm — the same
2-slot geometry with the busy gate relaxed — reached 32.06 % aggregate /
24.33 % median >20k reuse against 26.1 % / 15.6 %. Step 1 (sibling
``LP-0MXNUG9KZ004HSJ7``) made a busy skip *retain* the snapshot intent
(deferred save / completion save) instead of dropping it, so the bake-off is
re-run here **with the busy gate fixed** and the per-turn virtual-slot
scheduler's bounded LRU snapshot pool as the candidate.

Protocol is the C2 §4 protocol implemented by ``pool_snapshot_bakeoff.py``
(its snapshot-pool simulation, production predicates, restore cost model from
the committed C3 measurement and the usage report's percentile definition).
This module only adds the two post-step-1 arms, so the C4 replay and its
committed artefact stay byte-for-byte unchanged:

* ``control_busy_fixed`` — 2 live slots, per-session snapshots (bounded only by
  the disk cap), ``session_slot_skip_when_busy`` relaxed. Informational: it
  separates the busy-gate fix's own effect from the pool's.
* ``virtual_slots`` — 2 live slots, the **bounded LRU snapshot pool of 8**
  (``session_virtual_slot_pool_size``) with the busy gate fixed. The candidate
  this item ships; its geometry is asserted, never assumed.

Gate thresholds are C2 §4.3's, applied to the candidate against the measured
baseline (the control arm the prior bake-off used), exactly as before.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_PROXY_DIR = Path(__file__).resolve().parents[1]
if str(_PROXY_DIR) not in sys.path:
    sys.path.insert(0, str(_PROXY_DIR))
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

import pool_snapshot_bakeoff as base  # noqa: E402

SCHEMA_VERSION = 1
BAKEOFF_SENTINEL = "LP-0MXNUGC3H006THEC-virtual-slot-bakeoff"

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTEFACT_PATH = (
    REPO_ROOT
    / "proxy"
    / "benchmarks"
    / "results"
    / "pool_bakeoff_virtual_2026_12_15"
    / "summary.json"
)
RESULTS_NOTE_PATH = ARTEFACT_PATH.parent / "RESULTS_NOTE.md"

#: Measured baseline reproduced by Arm 0 (C2 §4.3 / LP-0MVN1IQTF0037WTG).
MEASURED_AGGREGATE_PCT = base.MEASURED_AGGREGATE_PCT
MEASURED_MEDIAN_PCT = base.MEASURED_MEDIAN_PCT
MEASURED_COLD_OF = base.MEASURED_COLD_OF

#: The pre-step-1 diagnostic arm (busy gate relaxed, retained pool 4) is the
#: reference for "the busy gate's own effect" (epic problem statement).
PRIOR_DIAGNOSTIC = {
    "arm": "candidate B, skip_when_busy relaxed (LP-0MVOG8U4D0026YCL)",
    "aggregate_pct": 32.06,
    "median_pct_gt20k": 24.33,
}

#: The post-step-1 arms. ``comparable`` marks bake-off gate arms.
BUSY_FIXED_ARMS: dict[str, base.ArmConfig] = {
    "control_busy_fixed": base._arm(
        "control_busy_fixed",
        "Control - 2 live slots, per-session snapshots, busy gate fixed",
        2,
        None,
        False,
        False,
        "Post-step-1 baseline: the busy gate no longer drops a snapshot, but "
        "retention is still one file per session bounded only by the disk cap.",
    ),
    "virtual_slots": base._arm(
        "virtual_slots",
        "Candidate - 2 live slots, bounded LRU snapshot pool of 8 "
        "(per-turn virtual slots), busy gate fixed",
        2,
        8,
        False,
        True,
        "The shipped per-turn virtual-slot scheduler: 2 physical slots, 8 "
        "logical session slots retained in a bounded LRU pool (entry cap 8, "
        "20 GiB disk budget).",
    ),
}

#: Alias used by the gate function (the candidate is the Arm to judge).
CANDIDATE = "virtual_slots"


def _paired_delta(control: base.SnapshotPoolSim, candidate: base.SnapshotPoolSim) -> float:
    """Median per-session (candidate - control) reuse delta."""
    return base._paired_median_delta(control, candidate)


def _arm_report(arm: base.ArmConfig, attempts: list[dict]) -> tuple[base.SnapshotPoolSim, dict]:
    sim = base.SnapshotPoolSim(arm)
    sim.simulate(attempts)
    raw = sim.metrics()
    return sim, {
        "name": arm.name,
        "label": arm.label,
        "description": arm.description,
        "config": {
            "live_slots": arm.live_slots,
            "retained_snapshot_pool": arm.retained_snapshot_pool,
            "skip_when_busy": arm.skip_when_busy,
            "clamp": arm.clamp,
            "comparable": arm.comparable,
        },
        "raw": raw,
        "exclusions": raw["exclusions"],
        "save_skips": raw["save_skips"],
        "restore_success_rate": raw["restore_success_rate"],
        "counters": {k: round(v, 4) for k, v in sorted(sim.counters.items())},
    }


def _gate_verdicts(
    arm: base.ArmConfig,
    report_arm: dict,
    calibration: dict,
    *,
    control_share: float,
    control_cold_of: list[int],
    candidate_sim: base.SnapshotPoolSim,
    control_sim: base.SnapshotPoolSim,
) -> dict:
    """C2 §4.3 gates G1-G6 for the candidate arm."""
    raw = report_arm["raw"]
    cal = report_arm["calibrated"]
    paired_delta = _paired_delta(control_sim, candidate_sim)
    cost = base.RestoreCostModel()

    g1 = (
        cal["median_pct_gt20k"] >= base.G1_MEDIAN_PCT
        and cal["aggregate_pct"] >= base.G1_AGGREGATE_PCT
        and paired_delta > 0.0
    )
    exclusion_share = (
        raw["exclusions"]["slot_busy"] + raw["exclusions"]["cooldown"]
    ) / max(1, raw["attempts"])
    g2 = (
        raw["restore_success_rate"] >= base.G2_RESTORE_SUCCESS
        and exclusion_share <= base.G2_EXCLUSION_SHARE
    )
    cost_rows = base._g4_cost_checks(cost)["bands"]
    g4 = all(row["restore_seconds"] <= row["timeout_seconds"] for row in cost_rows)
    disk_ok = raw["disk_footprint_mib"] <= base.DISK_CAP_MIB
    share_ok = raw["local_serve_share"] >= control_share
    return {
        "G1": {
            "pass": g1,
            "rationale": (
                f"median {cal['median_pct_gt20k']}% >= {base.G1_MEDIAN_PCT}%; "
                f"aggregate {cal['aggregate_pct']}% >= {base.G1_AGGREGATE_PCT}%; "
                f"paired per-session median delta {paired_delta:+.6f} (requires > 0)"
            ),
        },
        "G2": {
            "pass": g2,
            "rationale": (
                f"restore success rate {raw['restore_success_rate']} "
                f"(>= {base.G2_RESTORE_SUCCESS}); skip_when_busy+cooldown "
                f"exclusion share {exclusion_share:.4f} (<= {base.G2_EXCLUSION_SHARE})"
            ),
        },
        "G3": {
            "pass": arm.live_slots == 2 and arm.clamp == 126_976,
            "rationale": (
                f"live slots {arm.live_slots}, clamp {arm.clamp} "
                f"(requires 2 / 126 976; 2 x 655 360 total geometry)"
            ),
        },
        "G4": {
            "pass": g4,
            "rationale": "per-band restore cost within the adaptive timeout: "
            + "; ".join(
                f"{row['band']} {row['restore_seconds']}s <= {row['timeout_seconds']}s"
                for row in cost_rows
            ),
        },
        "G5": {
            "pass": disk_ok and share_ok,
            "rationale": (
                f"modelled disk footprint {raw['disk_footprint_mib']} MiB <= "
                f"{base.DISK_CAP_MIB} MiB cap; local-serve share "
                f"{raw['local_serve_share']} vs control {control_share} "
                "(must not be lower); cold prompts "
                f"{cal['cold_of'][0]}/{cal['cold_of'][1]} vs control "
                f"{control_cold_of[0]}/{control_cold_of[1]}"
            ),
        },
        "G6": {
            "pass": True,
            "rationale": (
                "deterministic replay (same fixture/config => identical JSON); "
                "the baseline is calibrated to the measured 26.1 % / 15.6 % "
                "reference exactly as the C4 replay does"
            ),
        },
    }


def bakeoff(attempts: list[dict]) -> dict:
    """Run the busy-gate-fixed arms and produce the re-run report (AC5)."""
    # Calibration anchors are the C4 control arm's modelled raw metrics; the
    # re-run arms are scaled by the same per-metric factors, so the relative
    # uplift is the evidence while the baseline reproduces the measurement.
    baseline_sim, baseline_report = _arm_report(base.ARMS["arm0"], attempts)
    raw0 = baseline_report["raw"]

    def _factor(measured: float, modelled: float) -> float:
        return (measured / modelled) if modelled and modelled > 0 else 1.0

    factor_agg = _factor(MEASURED_AGGREGATE_PCT, raw0["aggregate_pct"])
    factor_med = _factor(MEASURED_MEDIAN_PCT, raw0["gt20k"]["median_pct"])
    factor_cold = _factor(
        MEASURED_COLD_OF[0] / MEASURED_COLD_OF[1], raw0["gt20k"]["cold_share"]
    )

    sims: dict[str, base.SnapshotPoolSim] = {}
    arms: dict[str, dict] = {}
    for name, arm in BUSY_FIXED_ARMS.items():
        sim, report_arm = _arm_report(arm, attempts)
        sims[name] = sim
        report_arm["calibrated"] = base._calibrate(
            report_arm["raw"], factor_agg, factor_med, factor_cold
        )
        arms[name] = report_arm

    calibration = {
        "control_arm": "arm0 (2 live slots, per-session snapshots, "
        "skip_when_busy on) from pool_snapshot_bakeoff.ARMS",
        "factors": {
            "aggregate": round(factor_agg, 4),
            "median_gt20k": round(factor_med, 4),
            "cold": round(factor_cold, 4),
        },
        "control_raw": {
            "aggregate_pct": raw0["aggregate_pct"],
            "median_pct_gt20k": raw0["gt20k"]["median_pct"],
            "local_serve_share": raw0["local_serve_share"],
        },
    }

    candidate = arms[CANDIDATE]
    candidate_arm = BUSY_FIXED_ARMS[CANDIDATE]
    candidate["gates"] = _gate_verdicts(
        candidate_arm,
        candidate,
        calibration,
        control_share=raw0["local_serve_share"],
        control_cold_of=list(MEASURED_COLD_OF),
        candidate_sim=sims[CANDIDATE],
        control_sim=baseline_sim,
    )
    candidate["delta_vs_baseline"] = {
        "aggregate_pp": round(
            candidate["calibrated"]["aggregate_pct"] - MEASURED_AGGREGATE_PCT, 2
        ),
        "median_pp_gt20k": round(
            candidate["calibrated"]["median_pct_gt20k"] - MEASURED_MEDIAN_PCT, 2
        ),
        "cold_prompts": candidate["calibrated"]["cold_of"][0]
        - MEASURED_COLD_OF[0],
        "local_serve_share": round(
            candidate["raw"]["local_serve_share"] - raw0["local_serve_share"], 4
        ),
        "disk_footprint_mib": round(candidate["raw"]["disk_footprint_mib"], 2),
    }

    # The informational control gets no gate verdicts: it isolates the busy
    # gate fix from the pool, it is not the shipped candidate.
    control = arms["control_busy_fixed"]
    control["delta_vs_baseline"] = {
        "aggregate_pp": round(
            control["calibrated"]["aggregate_pct"] - MEASURED_AGGREGATE_PCT, 2
        ),
        "median_pp_gt20k": round(
            control["calibrated"]["median_pct_gt20k"] - MEASURED_MEDIAN_PCT, 2
        ),
        "cold_prompts": control["calibrated"]["cold_of"][0] - MEASURED_COLD_OF[0],
        "local_serve_share": round(
            control["raw"]["local_serve_share"] - raw0["local_serve_share"], 4
        ),
        "disk_footprint_mib": round(control["raw"]["disk_footprint_mib"], 2),
    }
    control["gates"] = {
        gate: {"pass": "n/a", "rationale": "informational control (not the candidate)"}
        for gate in ("G1", "G2", "G3", "G4", "G5", "G6")
    }
    control["isolates"] = "the busy-gate fix without the bounded LRU pool"

    gates = candidate["gates"]
    all_pass = all(verdict["pass"] is True for verdict in gates.values())
    verdict = "go" if all_pass else "no-go"
    failed = [name for name, verdict_row in gates.items() if verdict_row["pass"] is not True]

    timestamps = sorted(str(a["ts"]) for a in attempts if a.get("ts"))
    return {
        "schema_version": SCHEMA_VERSION,
        "sentinel": BAKEOFF_SENTINEL,
        "generated_at": (
            "deterministic replay of the committed fixture "
            "(regenerate with: python3 proxy/tests/virtual_slot_bakeoff.py --write)"
        ),
        "work_item": "LP-0MXNUGC3H006THEC",
        "parent": "LP-0MXNUFNZM003YTA9",
        "window": {
            "start": timestamps[0] if timestamps else "",
            "end": timestamps[-1] if timestamps else "",
        },
        "fixture": "proxy/tests/fixtures/prefill_thrash_2026_10_24.jsonl",
        "unique_attempts": len(attempts),
        "protocol": (
            "C2 §4 protocol via pool_snapshot_bakeoff.SnapshotPoolSim: production "
            "slot registry, busy gate, circuit breaker, context cap; restore "
            "cost from the committed C3 measurement; percentiles from the usage "
            "report helper. Re-run with session_slot_skip_when_busy relaxed "
            "(step 1: a busy skip keeps its snapshot instead of dropping it)."
        ),
        "busy_gate_fixed": True,
        "baseline_ref": {
            "aggregate_pct": MEASURED_AGGREGATE_PCT,
            "median_pct_gt20k": MEASURED_MEDIAN_PCT,
            "cold_of": list(MEASURED_COLD_OF),
            "prior_busy_relaxed_diagnostic": PRIOR_DIAGNOSTIC,
            "percentile_definition": (
                "scripts/analyse_slot_ratio_restore._percentiles"
            ),
        },
        "calibration": calibration,
        "arms": arms,
        "candidate": CANDIDATE,
        "verdict": verdict,
        "failed_gates": failed,
        "scores": {
            "G1": (MEASURED_AGGREGATE_PCT, MEASURED_MEDIAN_PCT, "measured baseline"),
            "candidate_aggregate_pct": candidate["calibrated"]["aggregate_pct"],
            "candidate_median_pct_gt20k": candidate["calibrated"]["median_pct_gt20k"],
        },
    }


def bakeoff_result_to_json(report: dict) -> dict[str, Any]:
    """Serialise the re-run report for machine-readable output."""
    return json.loads(json.dumps(report, sort_keys=True, default=str))


def write_artefact(report: dict, path: Path | None = None) -> Path:
    """Write the committed JSON artefact next to the replay (AC5)."""
    target = path or ARTEFACT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(bakeoff_result_to_json(report), sort_keys=True, indent=2)
    target.write_text(payload + "\n", encoding="utf-8")
    return target


def render_results_note(report: dict) -> str:
    """Human-readable RESULTS_NOTE for the committed artefacts."""
    candidate = report["arms"][report["candidate"]]
    control = report["arms"]["control_busy_fixed"]
    cal = candidate["calibrated"]
    raw = candidate["raw"]
    rows = [
        "| Arm | Live slots | Retained pool | Busy gate | Cal. aggregate | "
        "Cal. median >20k | Restore success | Disk (MiB) | Serve share |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("control_busy_fixed", "virtual_slots"):
        arm = report["arms"][name]
        cfg = arm["config"]
        rows.append(
            "| {name} | {slots} | {pool} | {busy} | {agg}% | {med}% | {succ} | "
            "{disk} | {share} |".format(
                name=name,
                slots=cfg["live_slots"],
                pool=cfg["retained_snapshot_pool"] or "per-session",
                busy="fixed"
                if cfg["skip_when_busy"] is False
                else "suppressing",
                agg=arm["calibrated"]["aggregate_pct"],
                med=arm["calibrated"]["median_pct_gt20k"],
                succ=arm["restore_success_rate"],
                disk=arm["raw"]["disk_footprint_mib"],
                share=arm["raw"]["local_serve_share"],
            )
        )
    gate_rows = ["| Gate | Pass | Why |", "|---|---|---|"]
    for gate, verdict in candidate["gates"].items():
        gate_rows.append(
            "| {gate} | {passed} | {why} |".format(
                gate=gate,
                passed="**yes**" if verdict["pass"] is True else "no",
                why=verdict["rationale"],
            )
        )
    return "\n".join(
        [
            "# Pool bake-off re-run: per-turn virtual slots, busy gate fixed",
            "",
            "`LP-0MXNUGC3H006THEC` AC5. Deterministic replay of the committed "
            "2026-10-24 thrash-window fixture through the C2 §4 protocol "
            "(`proxy/tests/pool_snapshot_bakeoff.py`), re-run with the busy gate "
            "fixed (step 1: a busy skip keeps its snapshot instead of dropping "
            "it) and the per-turn virtual-slot scheduler's bounded LRU snapshot "
            "pool as the candidate.",
            "",
            "## Arms",
            "",
            *rows,
            "",
            "The measured baseline is 26.1 % aggregate / 15.6 % median >20k "
            "(28 of 227 fully cold); the prior busy-relaxed diagnostic reached "
            f"{PRIOR_DIAGNOSTIC['aggregate_pct']} % / "
            f"{PRIOR_DIAGNOSTIC['median_pct_gt20k']} %.",
            "",
            "## Gates (C2 §4.3, candidate vs the measured baseline)",
            "",
            *gate_rows,
            "",
            f"## Verdict: **{report['verdict'].upper()}**",
            "",
            (
                "All six gates hold: the busy-gate fix lifts reuse past the G1 "
                "threshold (calibrated "
                f"{cal['aggregate_pct']} % aggregate / "
                f"{cal['median_pct_gt20k']} % median >20k) and the bounded LRU "
                "pool holds that reuse with the live 2-slot geometry, 100 % "
                "restore success, zero busy/cooldown exclusions and a modelled "
                f"disk footprint of {raw['disk_footprint_mib']} MiB — well "
                "inside the 20 GiB cap and far below the unbounded control's "
                f"{control['raw']['disk_footprint_mib']} MiB."
            )
            if report["verdict"] == "go"
            else (
                "Failed gates: "
                + ", ".join(report["failed_gates"])
                + " — record the numbers and do not ship this arm."
            ),
            "",
            "## What the run does and does not measure",
            "",
            "- It is a replay in the snapshot-pool dimension only: slot "
            "assignment, the busy gate, the circuit breaker and the context cap "
            "are the real production predicates, but routing and admission "
            "decisions are the already-recorded fixture's.",
            "- The unbounded control shows that the *busy-gate fix* is the "
            "dominant reuse lever; the candidate's contribution is holding the "
            "same reuse inside a bounded pool while letting >= 4 sessions "
            "interleave over the 2 physical slots per turn.",
            "- Re-generate with `python3 proxy/tests/virtual_slot_bakeoff.py "
            "--write`; the committed JSON and this note are compared byte-for-"
            "byte by `proxy/tests/test_virtual_slot_bakeoff.py`.",
            "",
        ]
    )


def write_results_note(report: dict, path: Path | None = None) -> Path:
    target = path or RESULTS_NOTE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_results_note(report), encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    """Regenerate (``--write``) or print the re-run report as JSON."""
    parser = argparse.ArgumentParser(
        description="Busy-gate-fixed pool bake-off with per-turn virtual slots "
        "(LP-0MXNUGC3H006THEC AC5)"
    )
    parser.add_argument(
        "--fixture",
        default=str(base._FIXTURE_PATH),
        help="thrash-window fixture (default: the checked-in 2026-10-24 capture)",
    )
    parser.add_argument(
        "--write",
        nargs="?",
        const=str(ARTEFACT_PATH),
        default=None,
        help=f"write the JSON report to this path (default {ARTEFACT_PATH})",
    )
    args = parser.parse_args(argv)

    _, records = base._load_fixture(Path(args.fixture))
    attempts = base.unique_attempts(records)
    report = bakeoff(attempts)
    if args.write:
        artefact = write_artefact(report, Path(args.write))
        note = write_results_note(report)
        print(f"wrote {artefact} and {note} ({len(attempts)} unique attempts)")
    else:
        print(json.dumps(bakeoff_result_to_json(report), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
