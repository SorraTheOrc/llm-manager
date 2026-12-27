"""Virtual-slot prototype state machine (LP-0MVKU49VY006FVBU).

The prototype's whole value is that it measures 8-over-2 **without** touching
production. These tests pin the two properties that make its numbers meaningful:
a swap-out never destroys an unsaved prefix, and a failed save refuses the swap
instead of aliasing two sessions onto one slot.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from benchmarks import virtual_slot_prototype as vsp  # noqa: E402


def _table():
    return vsp.SlotTable([0, 1])


def test_an_unbound_session_takes_a_free_slot():
    table = _table()
    plan = vsp.plan_turn(table, "s1")

    assert plan["action"] == "admit_free_slot"
    assert plan["slot"] == 0


def test_a_bound_session_is_admitted_in_place():
    table = _table()
    table.bind("s1", 0)
    plan = vsp.plan_turn(table, "s1")

    assert plan["action"] == "admit_in_place"
    assert plan["slot"] == 0


def test_both_free_slots_are_used_before_any_swap():
    table = _table()
    table.bind("s1", 0)
    plan = vsp.plan_turn(table, "s2")

    assert plan["action"] == "admit_free_slot"
    assert plan["slot"] == 1


def test_a_full_table_plans_a_swap_that_saves_the_victim_first():
    table = _table()
    table.bind("s1", 0)
    table.bind("s2", 1)
    plan = vsp.plan_turn(table, "s3")

    assert plan["action"] == "swap_in"
    assert plan["save_victim"] == "s1"
    assert plan["slot"] == 0


def test_a_failed_victim_save_refuses_the_swap():
    """Evicting an unsaved prefix destroys the reuse being measured."""
    table = _table()
    table.bind("s1", 0)
    table.bind("s2", 1)

    plan = vsp.plan_turn(table, "s3", saved=False)

    assert plan["action"] == "refuse_victim_save_failed"
    assert plan["victim"] == "s1"


def test_bind_clears_a_previous_holder_so_no_slot_is_aliased():
    table = _table()
    table.bind("s1", 0)
    table.bind("s2", 0)

    assert table.slot_for("s1") is None
    assert table.slot_for("s2") == 0
    assert table.occupant(0) == "s2"


def test_swap_out_reports_the_evicted_session():
    table = _table()
    table.bind("s1", 0)

    assert table.swap_out(0) == "s1"
    assert table.slot_for("s1") is None
    assert table.swaps_out == 1


def test_table_rejects_an_empty_physical_set():
    with pytest.raises(ValueError):
        vsp.SlotTable([])


def test_summary_computes_an_explicit_ab_delta():
    runs = {
        vsp.BASELINE: [
            {"session": "s1", "first_byte_s": 2.0, "completed": True},
            {"session": "s2", "first_byte_s": 3.0, "completed": True},
        ],
        vsp.VIRTUAL: [
            {"session": "s3", "first_byte_s": 6.0, "completed": True, "saves": 1,
             "restores": 1},
            {"session": "s4", "first_byte_s": 9.0, "abandoned": True},
        ],
    }
    result = vsp.summarise(runs=runs, turns_total=4, quiet_window=True)

    delta = result["ab_delta"]
    assert delta["ttft_p50_delta_s"] == pytest.approx(6.0 - 2.0)
    assert delta["abandon_delta"] == 1
    assert delta["extra_saves"] == 1
    assert result["validity_caveat"] is None


def test_a_dirty_window_records_the_caveat_rather_than_a_clean_number():
    runs = {vsp.BASELINE: [{"first_byte_s": 1.0}], vsp.VIRTUAL: [{"first_byte_s": 2.0}]}
    result = vsp.summarise(runs=runs, turns_total=2, quiet_window=False)

    assert "upper bound" in result["validity_caveat"]
    assert "Validity" in vsp.verdict_line(result)


def test_prototype_declares_no_production_change():
    runs = {vsp.BASELINE: [{"first_byte_s": 1.0}], vsp.VIRTUAL: [{"first_byte_s": 2.0}]}
    result = vsp.summarise(runs=runs, turns_total=2, quiet_window=True)

    assert result["production_change"] is False


def test_verdict_refuses_to_state_a_delta_from_one_configuration():
    result = vsp.summarise(
        runs={vsp.BASELINE: [{"first_byte_s": 1.0}]}, turns_total=1, quiet_window=True
    )

    assert "no A/B delta" in vsp.verdict_line(result)


def test_markdown_prints_both_configurations_and_the_delta(tmp_path):
    runs = {
        vsp.BASELINE: [{"first_byte_s": 2.0, "completed": True}],
        vsp.VIRTUAL: [{"first_byte_s": 5.0, "completed": True, "saves": 2}],
    }
    result = vsp.summarise(runs=runs, turns_total=2, quiet_window=True)
    text = vsp.render_markdown(result)

    assert vsp.BASELINE in text and vsp.VIRTUAL in text
    assert "A/B delta" in text
    assert "no production routing" in text


def test_artifact_written(tmp_path):
    runs = {vsp.BASELINE: [{"first_byte_s": 1.0}], vsp.VIRTUAL: [{"first_byte_s": 2.0}]}
    result = vsp.summarise(runs=runs, turns_total=2, quiet_window=True)
    directory = vsp.write_artifact(result, tmp_path, "demo")

    assert (directory / "contention.json").is_file()
    assert (directory / "contention-report.md").is_file()
