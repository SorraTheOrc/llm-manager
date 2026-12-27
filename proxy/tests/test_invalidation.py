"""Restored-cache invalidation arithmetic (LP-0MVKU2J0T0023RRW).

The item's risk is a measurement that averages two different things: hybrid
invalidation and slot-affinity churn. These tests pin the properties that keep
them apart — per-(shape, slot relation) cells that are never merged, marker
attribution by byte span with unattributed markers surfaced, and the prefix-drift
guard that fails the run when a deliberately broken head is still credited.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from benchmarks import invalidation  # noqa: E402


def _attempt(shape="exact_replay", relation="same_slot", prompt_n=0, tokens=38_000,
             restore="ok", markers=None, slot_id=0):
    return {
        "shape": shape,
        "slot_relation": relation,
        "target_tokens": tokens,
        "slot_id": slot_id,
        "restore": {"outcome": restore},
        "restored": {"outcome": "ok", "prompt_total": tokens, "prompt_n": prompt_n},
        "markers": markers or [],
    }


def test_markers_parsed_with_offsets():
    markers = invalidation.parse_markers(
        "a forcing full prompt re-processing b n_past = 4096 c restored context checkpoint"
    )
    kinds = [m["kind"] for m in markers]
    assert kinds == ["full_reprocessing", "n_past", "checkpoint_restored"]
    assert markers[1]["n_past"] == 4096


def test_marker_attribution_uses_byte_spans_not_guesses():
    text = "x" * 10 + "forcing full prompt re-processing"
    markers = invalidation.parse_markers(text)
    spans = [{"attempt": 0, "start": 0, "end": 5}, {"attempt": 1, "start": 10, "end": 100}]

    out = invalidation.attribute(markers, spans)

    assert 1 in out["by_attempt"]
    assert out["by_attempt"][1][0]["kind"] == "full_reprocessing"
    assert out["unattributed"] == []


def test_marker_outside_every_span_is_unattributed():
    markers = invalidation.parse_markers("x" * 50 + "forcing full prompt re-processing")
    out = invalidation.attribute(markers, [{"attempt": 0, "start": 0, "end": 10}])

    assert out["by_attempt"] == {}
    assert len(out["unattributed"]) == 1


def test_same_slot_and_cross_slot_are_never_merged():
    attempts = [
        _attempt(shape="one_turn_extension", relation="same_slot", prompt_n=1_000),
        _attempt(shape="one_turn_extension", relation="cross_slot", prompt_n=38_000,
                 slot_id=1),
    ]
    result = invalidation.summarise(attempts)

    keys = set(result["cells"])
    assert "one_turn_extension|38000|same_slot" in keys
    assert "one_turn_extension|38000|cross_slot" in keys
    assert result["cells"]["one_turn_extension|38000|same_slot"]["hit_rate"] == 1.0
    assert result["cells"]["one_turn_extension|38000|cross_slot"]["hit_rate"] == 0.0


def test_full_reprocessing_rate_comes_from_markers():
    attempts = [
        _attempt(markers=[{"kind": "full_reprocessing", "offset": 0}]),
        _attempt(markers=[{"kind": "checkpoint_restored", "offset": 0}]),
    ]
    result = invalidation.summarise(attempts)

    cell = result["cells"]["exact_replay|38000|same_slot"]
    assert cell["full_reprocessing_rate"] == 0.5


def test_reprocessed_fraction_is_one_minus_cached_ratio():
    attempts = [_attempt(prompt_n=9_500)]  # 0.75 cached
    result = invalidation.summarise(attempts)

    cell = result["cells"]["exact_replay|38000|same_slot"]
    assert cell["median_cached_ratio"] == pytest.approx(0.75, abs=1e-3)
    assert cell["tokens_reprocessed_median"] == pytest.approx(0.25, abs=1e-3)


def test_cross_slot_shape_is_recorded_as_skipped_not_dropped():
    attempts = [_attempt(shape="cold_control"),
                {"shape": "cross_slot", "slot_relation": "skipped:no_second_slot",
                 "target_tokens": 38_000}]
    result = invalidation.summarise(attempts)

    assert result["skipped_no_second_slot"] == 1
    assert "cross_slot" in result["shapes_skipped"]


def test_drift_guard_fails_when_a_broken_head_is_still_credited():
    """AC3: a drifted head must not restore; a hit here means over-crediting."""
    good = invalidation.summarise([_attempt(shape="prefix_drift", prompt_n=38_000)])
    bad = invalidation.summarise([_attempt(shape="prefix_drift", prompt_n=0)])

    assert good["drift_guard"]["ok"] is True
    assert bad["drift_guard"]["ok"] is False
    assert "over-crediting" in bad["drift_guard"]["why"]


def test_drift_guard_reports_when_the_shape_was_not_run():
    result = invalidation.summarise([_attempt(shape="exact_replay")])

    assert result["drift_guard"]["checked"] is False
    assert "not exercised" in result["drift_guard"]["why"]


def test_slot_relation_verdict_names_the_direction_and_cost():
    attempts = [
        _attempt(relation="same_slot", prompt_n=1_000),
        _attempt(relation="cross_slot", prompt_n=38_000, slot_id=1),
    ]
    result = invalidation.summarise(attempts)
    sentence = invalidation.slot_relation_verdict(result)

    assert "Cross-slot invalidation is worse" in sentence
    assert "slot churn" in sentence


def test_verdict_refuses_to_invent_a_delta():
    result = invalidation.summarise([_attempt(relation="same_slot")])

    assert "Cannot state" in invalidation.slot_relation_verdict(result)


def test_markdown_never_merges_relations(tmp_path):
    result = invalidation.summarise(
        [_attempt(relation="same_slot"), _attempt(relation="cross_slot", slot_id=1)]
    )
    text = invalidation.render_markdown(result)

    assert "same_slot" in text and "cross_slot" in text
    assert text.count("| exact_replay |") == 2


def test_artifact_written(tmp_path):
    result = invalidation.summarise([_attempt()])
    directory = invalidation.write_artifact(result, tmp_path, "demo")

    assert (directory / "invalidation.json").is_file()
    assert (directory / "invalidation-report.md").is_file()


def test_cold_control_must_not_report_a_hit():
    """A cold replay with no snapshot in the slot cannot reuse anything.

    The first real run reported 100 % for `cold_control` because the erase was
    refused (no `model` in the payload), leaving the previous shape's prefix in
    place. The driver fix passes `model`; this pins the *interpretation*: a cold
    control that hits means the measurement is broken, not that the cache is good.
    """
    cold_hit = invalidation.summarise([_attempt(shape="cold_control", prompt_n=4)])
    cold_miss = invalidation.summarise(
        [_attempt(shape="cold_control", prompt_n=38_000)]
    )

    assert cold_hit["cells"]["cold_control|38000|same_slot"]["hit_rate"] == 1.0
    assert cold_miss["cells"]["cold_control|38000|same_slot"]["hit_rate"] == 0.0


def test_save_before_prefill_shows_up_as_a_cold_replay():
    """An empty slot saved and restored is a miss, not a 100 % hit.

    This is the signature of the missing-prefill defect: every save-bearing shape
    measured a full re-prefill (100 % re-processed) while reporting `restore: ok`.
    """
    result = invalidation.summarise([_attempt(shape="exact_replay", prompt_n=38_000)])

    cell = result["cells"]["exact_replay|38000|same_slot"]
    assert cell["restore_ok_rate"] == 1.0
    assert cell["hit_rate"] == 0.0
    assert cell["tokens_reprocessed_median"] == 1.0


# ---------------------------------------------------------------------------
# Shape construction (LP-0MXKBKR8V003QL3H)
#
# Two controls were measuring themselves: prefix_drift saved the drifted prompt
# it then replayed (no mismatch to defeat), and cold_control re-sent a prompt the
# run had already prefilled, so llama-server's prompt cache served it and the
# "cold" row read 97 % cached.
# ---------------------------------------------------------------------------


def test_a_drifted_replay_of_an_original_snapshot_is_a_miss():
    """The corrected drift shape: original saved, different head replayed."""
    attempt = _attempt(shape="prefix_drift", prompt_n=38_000)  # full re-prefill
    result = invalidation.summarise([attempt])

    cell = result["cells"]["prefix_drift|38000|same_slot"]
    assert cell["hit_rate"] == 0.0
    assert result["drift_guard"]["ok"] is True


def test_the_old_construction_is_what_the_guard_catches():
    """Saving the drifted prompt and replaying it always hits — the defect."""
    self_measuring = _attempt(shape="prefix_drift", prompt_n=4)
    result = invalidation.summarise([self_measuring])

    assert result["drift_guard"]["ok"] is False
    assert "over-crediting" in result["drift_guard"]["why"]


def test_a_cold_control_must_show_a_full_re_prefill():
    """An unseen prompt with no snapshot cannot be cached."""
    cold = invalidation.summarise([_attempt(shape="cold_control", prompt_n=38_000)])
    contaminated = invalidation.summarise([_attempt(shape="cold_control", prompt_n=1_018)])

    assert cold["cells"]["cold_control|38000|same_slot"]["hit_rate"] == 0.0
    # 1 018 / 38 000 is a 97 % "hit" with no snapshot: the signature of a
    # prompt the server had already seen.
    assert contaminated["cells"]["cold_control|38000|same_slot"]["hit_rate"] == 1.0


# ---------------------------------------------------------------------------
# The verdict must compare like with like (LP-0MXKCXNRV001U271)
#
# On the first valid run the sentence read "cross-slot is better than same-slot
# (100 % vs 50 %)" because the 50 % was the mean of four same-slot cells, two of
# which are controls that fail by design.
# ---------------------------------------------------------------------------


def _cell(shape, relation, prompt_n):
    return _attempt(shape=shape, relation=relation, prompt_n=prompt_n,
                    slot_id=1 if relation == "cross_slot" else 0)


def test_controls_do_not_enter_the_comparison():
    """The invalidation-4 mix: both relations 100 % once controls are excluded."""
    attempts = [
        _cell("exact_replay", "same_slot", 4),
        _cell("one_turn_extension", "same_slot", 4),
        _cell("prefix_drift", "same_slot", 38_000),
        _cell("cold_control", "same_slot", 38_000),
        _cell("cross_slot", "cross_slot", 4),
    ]
    result = invalidation.summarise(attempts)
    sentence = invalidation.slot_relation_verdict(result)

    assert "100% vs 100%" in sentence
    assert "no different" in sentence
    assert "better" not in sentence


def test_the_verdict_names_the_shapes_it_used():
    attempts = [
        _cell("exact_replay", "same_slot", 4),
        _cell("prefix_drift", "same_slot", 38_000),
        _cell("cross_slot", "cross_slot", 4),
    ]
    sentence = invalidation.slot_relation_verdict(invalidation.summarise(attempts))

    assert "same-slot from exact_replay" in sentence
    assert "prefix_drift" not in sentence.split("same-slot from")[1]


def test_a_both_full_reuse_run_states_that_no_limit_was_found():
    attempts = [_cell("exact_replay", "same_slot", 4), _cell("cross_slot", "cross_slot", 4)]
    sentence = invalidation.slot_relation_verdict(invalidation.summarise(attempts))

    assert "fully reusable either way" in sentence


def test_controls_only_yields_no_delta_rather_than_a_number():
    """With controls excluded there is nothing left to compare."""
    attempts = [_cell("prefix_drift", "same_slot", 38_000)]
    sentence = invalidation.slot_relation_verdict(invalidation.summarise(attempts))

    assert "Cannot state" in sentence


def test_the_driver_builds_the_cold_control_from_an_unused_salt(monkeypatch):
    """AC4/AC2: the driver's cold-control prompt uses a salt no other shape used.

    Drives `run_invalidation` with the I/O helpers stubbed so the real shape
    construction runs: the cold_control replay prompt must carry the fresh
    `-cold-unseen` salt, and it must differ from every prompt sent earlier in
    the run.
    """
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from benchmarks import slot_save_restore_benchmark as sb

    prompts: list[str] = []

    def fake_completion(client, **kw):
        prompts.append(kw["prompt"])
        return {"outcome": "ok"}

    def fake_slot_action(client, **kw):
        return {"outcome": "ok"}

    def fake_erase(client, **kw):
        return None

    monkeypatch.setattr(sb, "completion_row", fake_completion)
    monkeypatch.setattr(sb, "slot_action_row", fake_slot_action)
    monkeypatch.setattr(sb, "_erase_slot", fake_erase)
    monkeypatch.setattr(sb, "_log_size", lambda path: 0)

    band = SimpleNamespace(name="38k", target_tokens=38000)
    fixture = sb.Fixture(band=band, salt="s1", text="body", native_tokens=38000)
    result = sb.run_invalidation(
        fixtures=[fixture], client=None, slot_id=0, second_slot_id=None,
        llama_log=None,
    )

    cells = result["cells"]
    assert "cold_control|38000|same_slot" in cells
    # cold_control sends one prompt (no save_first): its replay prompt.
    cold_prompts = [p for p in prompts if "-cold-unseen" in p]
    assert len(cold_prompts) == 1
    base_prompts = [p for p in prompts if "-cold-unseen" not in p]
    assert all(cold_prompts[0] != p for p in base_prompts)
    assert cold_prompts[0] not in base_prompts
