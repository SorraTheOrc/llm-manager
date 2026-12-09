#!/usr/bin/env python3
"""Tests for the context-budget model (LP-0MXGHV2KI005HGO5).

The model turns the measured 262144 government into an arithmetic that predicts
the residency of *any* candidate window, so the ladder the measurement child
runs is chosen by arithmetic instead of by guess. These tests pin what the
prediction leans on:

- the 262144 case reproduces the measured figures exactly (2,720 MiB KV,
  680 MiB indexer, 126.19 MiB recurrent, 78,450 MiB post-load MemAvailable);
- KV and the indexer scale with the total window while the DeltaNet recurrent
  state is a per-slot constant, so residency is *affine*, not linear — a naive
  "bytes per token" extrapolation is shown to be wrong and the size of its error
  is pinned;
- the prompt-cache capacity is hyperbolic in the window (the checkpoint term is
  a fixed floor), so capacity does not halve when the window doubles;
- the helper refuses to extrapolate outside its declared validity range instead
  of silently clamping or averaging;
- the binding constraint switches between the headroom floor and the co-tenant
  reserve, and the switching window is the ladder's crossing point;
- the committed register re-derives from its own inputs, and the document stays
  in step with the register it explains.

Nothing here loads a model or reads the host: the committed registers are the
evidence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from context_budget_model import (  # noqa: E402
    LADDER,
    NATIVE_MAX_CTX,
    BudgetRangeError,
    boundary_ctx,
    build_register,
    load_inputs,
    main,
    per_prompt_state_mib,
    predict,
    prompts_held,
    verify_register,
)

DOC = REPO_ROOT / "docs" / "dev" / "context-budget-model-LP-0MXGHV2KI005HGO5.md"
REGISTER = REPO_ROOT / "docs" / "dev" / "context-budget-model-LP-0MXGHV2KI005HGO5.json"
PRESET_DOC = REPO_ROOT / "docs" / "dev" / "qwen4-chat-preset-swap-LP-0MXFC28I70071WZQ.md"
MODELS_INI = REPO_ROOT / "models.ini"


@pytest.fixture(scope="module")
def inputs() -> dict:
    return load_inputs(REPO_ROOT)


@pytest.fixture(scope="module")
def register() -> dict:
    return build_register(REPO_ROOT)


# ---------------------------------------------------------------------------
# the 262144 baseline reproduces the measurement
# ---------------------------------------------------------------------------


def test_baseline_reproduces_measured_figures(inputs: dict) -> None:
    """AC: the 262144 case is pinned to the measured figures, not to a fit."""
    got = predict(262144, inputs)
    assert got["slots"] == 2
    assert got["per_slot_ctx"] == 131072
    assert got["kv_mib"] == pytest.approx(2720.00, abs=1e-6)
    assert got["indexer_mib"] == pytest.approx(680.00, abs=1e-6)
    assert got["recurrent_mib"] == pytest.approx(126.19, abs=1e-6)
    assert got["state_mib"] == pytest.approx(3526.19, abs=1e-6)
    assert got["mem_available_mib"] == pytest.approx(78450.0, abs=1e-6)
    assert got["headroom_mib"] == pytest.approx(37490.0, abs=1e-6)


def test_state_coefficients_match_the_documented_13_3_kib_per_token(inputs: dict) -> None:
    """KV + indexer per token is the ~13.3 KiB/token the parent item quotes."""
    derived = inputs["derived"]
    assert derived["kv_mib_per_token"] == pytest.approx(2720.0 / 262144.0)
    assert derived["indexer_mib_per_token"] == pytest.approx(680.0 / 262144.0)
    kib_per_token = derived["state_mib_per_token"] * 1024.0
    assert kib_per_token == pytest.approx(13.28125, abs=1e-9)
    assert 13.0 <= kib_per_token <= 13.5


def test_fixed_inputs_come_from_the_committed_registers(inputs: dict) -> None:
    """Every measured input is traceable to a committed artefact + date."""
    for key in ("mem_total_mib", "mem_available_mib", "headroom_floor_mib", "cache_ram_mib", "checkpoint_mib"):
        entry = inputs[key]
        assert entry["kind"] == "measured", key
        assert entry["source"], key
        assert entry["date"] == "2026-12-09", key
    # The declared inputs are the ones no register carries: the co-tenant
    # allowance is the parent item's number, not a measurement.
    assert inputs["cotenant_mib"]["kind"] == "declared"
    assert inputs["cotenant_mib"]["value"] == pytest.approx(17408.0)


def test_native_max_is_the_models_declared_window(inputs: dict) -> None:
    assert inputs["native_max_ctx"] == NATIVE_MAX_CTX == 1048576
    assert predict(NATIVE_MAX_CTX, inputs)["per_slot_ctx"] == 524288


# ---------------------------------------------------------------------------
# affine, not linear: the recurrent state is a per-slot constant
# ---------------------------------------------------------------------------


def test_recurrent_state_does_not_scale_with_the_window(inputs: dict) -> None:
    small = predict(262144, inputs)
    large = predict(NATIVE_MAX_CTX, inputs)
    assert large["recurrent_mib"] == pytest.approx(small["recurrent_mib"])
    # KV and the indexer are exactly 4x at a 4x window.
    assert large["kv_mib"] == pytest.approx(4.0 * small["kv_mib"])
    assert large["indexer_mib"] == pytest.approx(4.0 * small["indexer_mib"])


def test_naive_linear_extrapolation_is_wrong_and_the_error_is_bounded(inputs: dict) -> None:
    """AC: a non-linear (affine) scaling case is reported correctly.

    Fitting one "total state MiB per token" slope through the 262144 point folds
    the constant recurrent state into the slope, so it over-predicts state at
    every larger window by exactly that constant. The helper must not do that.
    """
    baseline = predict(262144, inputs)
    naive_per_token = baseline["state_mib"] / 262144.0
    for ctx in (524288, 786432, NATIVE_MAX_CTX):
        got = predict(ctx, inputs)
        naive = naive_per_token * ctx
        ratio = ctx / 262144.0
        assert got["state_mib"] < naive
        # The naive fit folds REC into the slope, so its error is REC x (ratio - 1):
        # exactly the recurrent state at twice the window, 3x that at 4x.
        assert naive - got["state_mib"] == pytest.approx(baseline["recurrent_mib"] * (ratio - 1.0), abs=1e-9)
        # ... and the error is material at the top of the ladder.
        assert naive - got["state_mib"] > 100.0


def test_prompt_cache_capacity_is_hyperbolic_not_inverse_linear(inputs: dict) -> None:
    """The checkpoint term is a fixed floor, so capacity does not halve on 2x."""
    derived = inputs["derived"]
    # The fitted checkpoint intercept snaps to three whole checkpoints.
    assert derived["prompt_state_checkpoints_retained"] == 3
    assert derived["prompt_state_checkpoint_mib"] == pytest.approx(3 * 63.094)
    assert derived["prompt_state_fit_intercept_mib"] == pytest.approx(3 * 63.094, abs=0.01)

    base = per_prompt_state_mib(262144, inputs)
    douze = per_prompt_state_mib(524288, inputs)
    # Affine: only the per-token term doubles, the checkpoint floor does not.
    assert douze == pytest.approx(2 * base - derived["prompt_state_checkpoint_mib"])

    assert prompts_held(262144, inputs) == 21  # models.ini's ~21 full-context prompts
    assert prompts_held(524288, inputs) == 11
    # A model that scaled per-prompt state linearly with the window would say
    # 21 // 2 = 10; the constant checkpoint floor makes it 11.
    assert prompts_held(524288, inputs) != prompts_held(262144, inputs) // 2
    # At a small window the checkpoint floor dominates and the naive inverse
    # scaling is wildly optimistic.
    assert prompts_held(65536, inputs) == 66
    assert per_prompt_state_mib(65536, inputs) < base / 2


# ---------------------------------------------------------------------------
# declared validity range: refuse, never clamp or average
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ctx", [1048577, 2097152, NATIVE_MAX_CTX * 4])
def test_context_above_the_native_window_is_refused(inputs: dict, ctx: int) -> None:
    with pytest.raises(BudgetRangeError) as exc:
        predict(ctx, inputs)
    assert "validity" in str(exc.value)


@pytest.mark.parametrize("ctx", [0, -262144])
def test_non_positive_context_is_refused(inputs: dict, ctx: int) -> None:
    with pytest.raises(BudgetRangeError):
        predict(ctx, inputs)


def test_context_below_the_declared_minimum_is_refused(inputs: dict) -> None:
    with pytest.raises(BudgetRangeError):
        predict(32768, inputs)


def test_context_not_divisible_by_slots_is_refused(inputs: dict) -> None:
    with pytest.raises(BudgetRangeError) as exc:
        predict(262145, inputs)
    assert "slot" in str(exc.value)


def test_range_error_names_the_numbers_so_it_is_actionable(inputs: dict) -> None:
    with pytest.raises(BudgetRangeError) as exc:
        predict(NATIVE_MAX_CTX + 2, inputs)
    message = str(exc.value)
    assert "1048576" in message
    assert "262145" not in message


# ---------------------------------------------------------------------------
# constraints: floor vs co-tenant reserve, and where they switch
# ---------------------------------------------------------------------------


def test_the_floor_alone_never_binds_inside_the_validity_range(inputs: dict) -> None:
    for ctx in (262144, 524288, 786432, NATIVE_MAX_CTX):
        got = predict(ctx, inputs)
        assert got["floor_ok"] is True
        assert got["headroom_mib"] > got["headroom_floor_mib"]


def test_the_cotenant_reserve_is_the_binding_constraint(inputs: dict) -> None:
    baseline = predict(262144, inputs)
    assert baseline["required_headroom_mib"] == pytest.approx(32700.3, abs=0.05)
    assert baseline["binding_constraint"] == "cotenant_reserve"
    assert baseline["cotenant_reserve_ok"] is True
    # 1 GiB inside the boundary passes, the next clean rung past it fails.
    inside = predict(622592, inputs)
    outside = predict(655360, inputs)
    assert inside["cotenant_reserve_ok"] is True
    assert outside["cotenant_reserve_ok"] is False
    assert outside["floor_ok"] is True  # the floor is not what rejects it


def test_without_a_cotenant_the_floor_binds_and_native_passes(inputs: dict) -> None:
    no_cotenant = load_inputs(REPO_ROOT)
    no_cotenant["cotenant_mib"] = dict(no_cotenant["cotenant_mib"], value=0.0)
    native = predict(NATIVE_MAX_CTX, no_cotenant)
    assert native["binding_constraint"] == "headroom_floor"
    assert native["required_headroom_mib"] == pytest.approx(15292.3, abs=0.05)
    assert native["floor_ok"] is True


def test_boundary_is_the_ladder_crossing_point(inputs: dict) -> None:
    boundary = boundary_ctx(inputs)
    assert 622592 < boundary < 655360
    assert boundary == pytest.approx(631435.5, abs=1.0)
    assert predict(622592, inputs)["headroom_mib"] > predict(655360, inputs)["headroom_mib"]


def test_residency_and_headroom_account_for_the_whole_host(inputs: dict) -> None:
    """Residency (including a full cache) + headroom = MemTotal, exactly."""
    for ctx in (262144, 524288, NATIVE_MAX_CTX):
        got = predict(ctx, inputs)
        assert got["resident_mib"] + got["headroom_mib"] == pytest.approx(inputs["mem_total_mib"]["value"], abs=0.01)
        assert got["resident_mib"] == pytest.approx(
            got["non_reclaimable_mib"] + inputs["cache_ram_mib"]["value"], abs=0.01
        )


# ---------------------------------------------------------------------------
# the ladder the document names
# ---------------------------------------------------------------------------


def test_ladder_names_a_candidate_two_smaller_and_a_boundary_step(register: dict) -> None:
    ladder = register["ladder"]
    roles = [row["role"] for row in ladder]
    assert roles.count("smaller_increment") >= 2
    assert roles.count("candidate") == 1
    assert roles.count("finer_step") == 1
    assert roles.count("reject") >= 1
    candidate = next(row for row in ladder if row["role"] == "candidate")
    for row in ladder:
        if row["role"] == "smaller_increment":
            assert row["ctx_size"] < candidate["ctx_size"]
    finer = next(row for row in ladder if row["role"] == "finer_step")
    boundary = register["derived"]["boundary_ctx"]
    assert abs(finer["ctx_size"] - boundary) < 0.1 * boundary


def test_ladder_rows_carry_predictions_and_are_labelled_predictions(register: dict) -> None:
    for row in register["ladder"]:
        assert row["kind"] == "predicted"
        for key in ("ctx_size", "per_slot_ctx", "state_mib", "resident_mib", "mem_available_mib", "headroom_mib"):
            assert key in row, (row["ctx_size"], key)
        assert row["floor_ok"] is True
        assert row["cotenant_reserve_ok"] is (row["headroom_mib"] >= register["derived"]["required_headroom_mib"])
    candidate = next(row for row in register["ladder"] if row["role"] == "candidate")
    assert candidate["ctx_size"] == 524288
    assert candidate["cotenant_reserve_ok"] is True


def test_ladder_is_the_declared_sequence() -> None:
    assert [entry[1] for entry in LADDER] == sorted(entry[1] for entry in LADDER)
    assert all(entry[1] % 2 == 0 for entry in LADDER)


# ---------------------------------------------------------------------------
# the committed register
# ---------------------------------------------------------------------------


def test_committed_register_re_derives_from_its_own_inputs(register: dict) -> None:
    committed = json.loads(REGISTER.read_text(encoding="utf-8"))
    report = verify_register(committed, register)
    assert report["ok"] is True, report


def test_tampered_register_is_reported_as_drift(register: dict) -> None:
    committed = json.loads(REGISTER.read_text(encoding="utf-8"))
    committed["derived"]["boundary_ctx"] += 1.0
    report = verify_register(committed, register)
    assert report["ok"] is False
    assert "boundary_ctx" in json.dumps(report["drift"])


def test_register_labels_measurements_and_predictions(register: dict) -> None:
    assert register["work_item"] == "LP-0MXGHV2KI005HGO5"
    assert register["read_only"] is True
    assert register["measurement_date"] == "2026-12-09"
    assert register["baseline"]["kind"] == "measured"
    for row in register["ladder"]:
        assert row["kind"] == "predicted"
    assert register["open_questions"], "discrepancies must be recorded, not reconciled"
    assert len({q["id"] for q in register["open_questions"]}) == len(register["open_questions"])


def test_load_inputs_fails_loudly_on_a_missing_register(tmp_path: Path) -> None:
    with pytest.raises(Exception) as exc:
        load_inputs(tmp_path)
    assert "qwen4" in str(exc.value)


def test_load_inputs_fails_loudly_on_a_corrupt_register(tmp_path: Path) -> None:
    target = tmp_path / "docs" / "dev" / "measurements"
    target.mkdir(parents=True)
    for name in ("qwen4-validation-memory-2026-12-09.json", "qwen4-cache-analysis-2026-12-09.json"):
        (target / name).write_text("{}", encoding="utf-8")
    with pytest.raises(Exception):
        load_inputs(tmp_path)


def test_cli_check_passes_on_the_committed_register() -> None:
    assert main(["--register", str(REGISTER), "--check"]) == 0


def test_cli_json_emits_the_register(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["work_item"] == "LP-0MXGHV2KI005HGO5"
    assert payload["derived"]["boundary_ctx"] > 0


# ---------------------------------------------------------------------------
# the document stays attached to the register and to the measurements
# ---------------------------------------------------------------------------


def _squash(text: str) -> str:
    return " ".join(text.split())


def test_document_exists_and_states_the_budget_identity() -> None:
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "MemAvailable" in text
    for term in ("KV", "indexer", "recurrent", "cache-ram", "headroom floor", "co-tenant"):
        assert term in text, term
    assert "37.25 GiB" in text and "20.75 GiB" in text
    assert "15,292" in text
    assert "17,408" in text or "~17 GB" in text


def test_document_states_the_validity_range() -> None:
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "validity range" in text.lower()
    assert "1,048,576" in text
    assert "65,536" in text


def test_document_records_open_questions_rather_than_reconciling_them() -> None:
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "## Open Questions" in text
    for qid in ("Q1", "Q2", "Q3", "Q4"):
        assert qid in text
    assert "not silently reconciled" in text or "not reconciled" in text


def test_document_names_the_ladder_with_predicted_numbers(register: dict) -> None:
    text = _squash(DOC.read_text(encoding="utf-8"))
    for row in register["ladder"]:
        assert f"{row['ctx_size']:,}" in text, row["ctx_size"]
    candidate = next(row for row in register["ladder"] if row["role"] == "candidate")
    assert f"{candidate['headroom_mib']:,.1f}" in text
    assert f"{register['derived']['boundary_ctx']:,.0f}" in text


def test_document_states_which_constraint_binds(register: dict) -> None:
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "co-tenant" in text
    assert "binds" in text
    assert "headroom floor does not bind" in text or "floor never binds" in text


def test_baseline_figures_match_the_committed_measurement_records() -> None:
    """AC: the cited 262144 figures match the qwen4 records and models.ini."""
    preset = _squash(PRESET_DOC.read_text(encoding="utf-8"))
    ini = _squash(MODELS_INI.read_text(encoding="utf-8"))
    for figure in ("2,720.00", "680.00", "126.19", "78,450"):
        assert figure in preset, (figure, "preset record")
    for phrase in ("2,720 MiB", "680 MiB", "126 MiB", "78,450 MiB"):
        assert phrase in ini, (phrase, "models.ini")
    memory = json.loads(
        (REPO_ROOT / "docs" / "dev" / "measurements" / "qwen4-validation-memory-2026-12-09.json").read_text()
    )
    assert memory["host"]["mem_available_after_qwen4_load_mib"] == 78450.0
    assert memory["host"]["mem_total_mib"] == 127436.0
