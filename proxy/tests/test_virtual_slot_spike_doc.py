"""Doc-consistency and traceability tests for the virtual-slot spike results.

Item LP-0MVKU4A7L0007KAO (C7 of LP-0MVGD9ZKI004ETTE). The deliverable is
``docs/virtual-slot-spike-LP-0MVGD9ZKI004ETTE.md``, which must assemble all six
measured tables from committed result artefacts, state the break-even
inequality and solved hit-rate per prompt size, give a go/no-go/conditional
verdict, rank substitutes, state every non-measured quantity explicitly, and
evidence AC5 (no production behaviour change).

These tests pin the document to the raw artefacts committed in
``proxy/benchmarks/results/``: if a number in the doc or an artefact drifts,
the corresponding assertion fails. They also require every cited result-file
path in the doc to resolve to a committed file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_PATH = REPO_ROOT / "docs/virtual-slot-spike-LP-0MVGD9ZKI004ETTE.md"
SAVE_JSON = REPO_ROOT / "proxy/benchmarks/results/save-2/save.json"
RESTORE_JSON = REPO_ROOT / "proxy/benchmarks/results/restore-3/restore.json"
INVALIDATION_JSON = (
    REPO_ROOT / "proxy/benchmarks/results/invalidation-4/invalidation.json"
)
BAKEOFF_JSON = (
    REPO_ROOT
    / "proxy/benchmarks/results/pool_bakeoff_virtual_2026_12_15/summary.json"
)

#: Break-even terms used by the doc's substitution table (tokens, C cold
#: prefill s, R restore s, S save s). 100k uses the lower (nearest-rank p50)
#: of save-2's two completion rows; 124k uses the parent's ~254 tok/s figure.
BREAKEVEN_TERMS = (
    ("38000", 44.572, 0.118, 0.133),
    ("72000", 104.105, 0.146, 0.183),
    ("100000", 172.046, 0.146, 0.581),
    ("124000", 124000 / 254, 0.146, 0.581),
)


def _doc() -> str:
    assert DOC_PATH.is_file(), f"results doc missing: {DOC_PATH}"
    return DOC_PATH.read_text(encoding="utf-8")


def _json(path: Path) -> dict:
    assert path.is_file(), f"committed result artefact missing: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Structure: all six required tables, verdict, substitutes, fidelity, AC5.
# ---------------------------------------------------------------------------


def test_doc_contains_all_six_required_table_headings():
    doc = _doc()
    for heading in (
        "Save size and time",
        "Restore time",
        "Restore hit-rate",
        "Invalidated-restore rate",
        "Memory delta",
        "End-to-end contention metrics",
    ):
        assert heading in doc, f"missing required table heading: {heading}"


def test_every_cited_result_path_resolves_to_a_committed_file():
    doc = _doc()
    for path in (SAVE_JSON, RESTORE_JSON, INVALIDATION_JSON, BAKEOFF_JSON):
        assert path.is_file(), f"artefact not committed: {path}"
        rel = str(path.relative_to(REPO_ROOT))
        assert rel in doc, f"doc does not link committed artefact {rel}"

    referenced = set(
        re.findall(r"proxy/benchmarks/results/[A-Za-z0-9_./-]+\.json", doc)
    )
    assert referenced, "doc cites no proxy/benchmarks/results/*.json files"
    for rel in referenced:
        assert (REPO_ROOT / rel).is_file(), f"cited result file missing: {rel}"


def test_verdict_is_one_of_the_three_documented_values_with_quote():
    doc = _doc()
    assert "**Verdict: `conditional`**" in doc
    restore = _json(RESTORE_JSON)
    assert restore["verdict"] in doc, "driving measurement must be quoted verbatim"
    assert "proxy/benchmarks/results/restore-3/restore.json" in doc


def test_substitutes_are_ranked_with_owning_items_and_evidence():
    doc = _doc()
    for heading in ("Substitute 1", "Substitute 2", "Substitute 3"):
        assert heading in doc
    for item_id in (
        "LP-0MRHV4UYE0013F6P",  # shorter post-stream lease (180 -> 60 s)
        "LP-0MSUO82NF002HUMC",  # lease base timeout raised 15 -> 30 s
        "LP-0MVGD9Z8Z0055Y5J",  # idle-aware admission implementation
        "LP-0MVJXGSEG0045IAF",  # idle-aware admission 24 h window
        "LP-0MVGCQ3QN009HRE8",  # keep N=2
        "LP-0MVGPEP3O000RKKD",  # N=2/N=3 quiet-window sweep
        "LP-0MVN3KPEC007WWL5",  # pool-4 bake-off parent
    ):
        assert item_id in doc, f"substitute evidence missing owning item {item_id}"


def test_fidelity_section_names_non_measured_values_explicitly():
    doc = _doc()
    assert "## Fidelity caveats" in doc
    for needle in (
        "VRAM",
        "~0.2 GB",
        "non-available",
        "not measured",
        "not re-derived",
        "live-load",
        "LP-0MXRJABY100441MH",
    ):
        assert needle in doc, f"fidelity section missing {needle!r}"


def test_no_production_behaviour_change_section_evidences_ac5():
    doc = _doc()
    assert "## No production behaviour change" in doc
    assert "proxy/proxy/" in doc  # explicitly named as untouched
    assert "67083be3c0c075b2b15983f52506279dcf136953978015dcda1efb5622315db2" in doc
    for commit in (
        "1367b939f",
        "e1be36fda",
        "4f436e2eb",
        "c437f2eb4",
        "1014602de",
        "2ada32876",
    ):
        assert commit in doc
    assert "/health" in doc


# ---------------------------------------------------------------------------
# Artefact-backed numbers.
# ---------------------------------------------------------------------------


def test_save_table_matches_save_json():
    doc = _doc()
    save = _json(SAVE_JSON)
    assert save["run_label"] == "save-2"
    assert save["attempts"] == 12
    assert save["ok"] == 12
    for tokens in ("38000", "72000", "100000"):
        row = save["by_size"][tokens]
        assert f"{row['save_s_p50']:.3f}" in doc
        assert f"{row['save_s_p90']:.3f}" in doc
        assert f"{row['snapshot_mib_mean']:.1f}" in doc
        assert f"{row['bytes_per_token']:,.2f}" in doc
    assert "124000" in doc and "not measured" in doc

    expected_bpt = 1362.7 / 131072 * 1024 * 1024
    assert f"{expected_bpt:,.1f}" in doc
    for tokens, ratio in (("38000", 1.89), ("72000", 1.59), ("100000", 1.49)):
        measured = save["by_size"][tokens]["bytes_per_token"]
        assert round(measured / expected_bpt, 2) == ratio
        assert f"{ratio:.2f}×" in doc


def test_restore_table_matches_restore_json():
    doc = _doc()
    restore = _json(RESTORE_JSON)
    assert restore["run_label"] == "restore-3"
    assert restore["hit_rate"] == 1.0
    for tokens in ("38000", "72000"):
        row = restore["by_size"][tokens]
        assert f"{row['cold_first_byte_s_p50']:.3f}" in doc
        assert f"{row['restored_first_byte_s_p50']:.3f}" in doc
        assert f"{row['speedup_factor']:.2f}" in doc
        assert f"{row['median_cached_ratio']:.4f}" in doc
    assert "100%" in doc


def test_invalidation_table_matches_json_and_corrects_aggregate():
    doc = _doc()
    inv = _json(INVALIDATION_JSON)
    assert inv["run_label"] == "invalidation-4"
    assert inv["drift_guard"]["ok"] is True
    assert inv["drift_guard"]["why"] in doc
    assert "PASS" in doc
    assert inv["unattributed_markers"] == 0
    assert "Unattributed markers: 0" in doc

    # Every shape is present and the working shapes are all 100 % hits while
    # the controls are 0 % (prefix_drift is the over-crediting guard).
    for shape in (
        "exact_replay",
        "one_turn_extension",
        "prefix_drift",
        "cold_control",
        "cross_slot",
    ):
        assert shape in doc
    for key, cell in inv["cells"].items():
        shape, tokens, relation = key.split("|")
        assert relation == cell["slot_relation"]
        if shape in ("exact_replay", "one_turn_extension", "cross_slot"):
            assert cell["hit_rate"] == 1.0
            assert "0.9999" in doc
        else:
            assert cell["hit_rate"] == 0.0

    # The historical generated sentence averaged controls into the same-slot
    # mean; the doc must not repeat it (LP-0MXKCXNRV001U271).
    assert "Cross-slot invalidation is better" not in doc
    assert "LP-0MXKCXNRV001U271" in doc
    assert "no difference" in doc


def test_memory_delta_table_reports_measured_footprint_and_unmeasured_delta():
    doc = _doc()
    save = _json(SAVE_JSON)
    assert "memory.json" in doc
    assert "MemAvailable" in doc
    # Arithmetic N=8 totals from measured per-snapshot means (labelled derived).
    for tokens, expected_mib in (
        ("38000", 5990.4),
        ("72000", 9532.0),
        ("100000", 12448.0),
    ):
        assert "8 ×" in doc or "8×" in doc
        assert f"{expected_mib:,.1f}" in doc
        assert save["by_size"][tokens]["snapshot_mib_mean"] > 0
    assert "read-back bandwidth" in doc


def test_contention_table_matches_committed_bakeoff_and_flags_live_ab_unmeasured():
    doc = _doc()
    bakeoff = _json(BAKEOFF_JSON)
    assert bakeoff["verdict"] == "go"
    baseline = bakeoff["baseline_ref"]
    assert f"{baseline['aggregate_pct']:.1f}" in doc
    assert f"{baseline['median_pct_gt20k']:.1f}" in doc
    for arm in ("control_busy_fixed", "virtual_slots"):
        a = bakeoff["arms"][arm]
        assert f"{a['calibrated']['aggregate_pct']:.2f}" in doc
        assert f"{a['calibrated']['median_pct_gt20k']:.2f}" in doc
        assert f"{a['delta_vs_baseline']['disk_footprint_mib']:,.2f}" in doc
        assert a["restore_success_rate"] == 1.0
    assert "live 8-concurrent" in doc.lower() or "live 8-concurrent-session" in doc
    assert "not measured" in doc


def test_breakeven_table_solves_hit_rate_star_per_prompt_size():
    doc = _doc()
    assert (
        "hit_rate × (cold_prefill_s − restore_s) > "
        "(1 − hit_rate) × eviction_reprefill_s + save_s_share"
    ) in doc
    assert "61.8" in doc and "269.8" in doc and "254" in doc
    for _tokens, cold, restore, save in BREAKEVEN_TERMS:
        h_star = (cold + save) / (2 * cold - restore)
        assert f"{h_star * 100:.1f}%" in doc, (
            f"break-even hit rate {h_star * 100:.1f}% for C={cold} not in doc"
        )
    assert "assumed" in doc
    assert "not measured" in doc
