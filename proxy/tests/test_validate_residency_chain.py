"""One verdict per deployed change, measured from its own deploy time.

LP-0MXNT19CK007KHUV. A deployment is not an effect: each change has a number that
decides it. These tests pin the three verdict forms and the per-deploy gating —
judging a change on a window that starts before it shipped is how a pre-deploy
population reads as a refutation.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "validate_residency_chain.py"


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("validate_chain", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _verdict(rows, item):
    return next(r for r in rows if r["item"] == item)


def test_every_deployed_change_gets_exactly_one_verdict(tmp_path):
    mod = _module()
    data = mod.collect(tmp_path, "2026-12-14 00:00:00")
    rows = mod.verdicts(data)

    assert len(rows) == len(mod.DEPLOYS)
    assert {r["item"] for r in rows} == {item for _ts, item, _name in mod.DEPLOYS}


def test_an_empty_window_is_unexercised_never_validated(tmp_path):
    """No data is not a pass: the verdict says `unexercised`."""
    mod = _module()
    rows = mod.verdicts(mod.collect(tmp_path, "2026-12-14 00:00:00"))

    assert all(r["verdict"] == "unexercised" for r in rows)
    assert all(r["deciding"] for r in rows), "every verdict must name its number"


def test_a_promotion_without_a_reason_is_refuted(tmp_path):
    mod = _module()
    (tmp_path / "proxy.log").write_text(
        "2026-12-14 20:30:00,000 - INFO - local_preference_resolved "
        "preference=local-preferred outcome=promoted reason=none session=s model=Qwen\n",
        encoding="utf-8",
    )
    rows = mod.verdicts(mod.collect(tmp_path, "2026-12-14 00:00:00"))

    assert _verdict(rows, "LP-0MXMHWQ77004W6LY")["verdict"] == "refuted"


def test_a_named_promotion_is_validated(tmp_path):
    mod = _module()
    (tmp_path / "proxy.log").write_text(
        "2026-12-14 20:30:00,000 - INFO - local_preference_resolved "
        "preference=local-preferred outcome=promoted reason=too_large session=s model=Qwen\n",
        encoding="utf-8",
    )
    rows = mod.verdicts(mod.collect(tmp_path, "2026-12-14 00:00:00"))

    assert _verdict(rows, "LP-0MXMHWQ77004W6LY")["verdict"] == "validated"


def _recorded_prefix_abort_log(tmp_path, prefix_stamp, abort_stamp):
    (tmp_path / "proxy.log").write_text(
        f"{prefix_stamp},000 - INFO - routing_resident_prefix provider=local "
        "model=Qwen decision=admit residency_source=recorded_prefix session=s1\n"
        f"{abort_stamp},000 - WARNING - measured_cache_abort session=s1 "
        "model=Qwen priced_basis=measured\n",
        encoding="utf-8",
    )


def test_recorded_prefix_attribution_is_preserved_before_the_revert(tmp_path):
    """Before LP-0MXNT9QQE009RLFE the guard did price from the rung."""
    mod = _module()
    _recorded_prefix_abort_log(
        tmp_path, "2026-12-14 22:30:00", "2026-12-14 22:31:00"
    )
    data = mod.collect(tmp_path, "2026-12-14 00:00:00")

    assert data["aborts_attributed_to_recorded_prefix"] == 1


def test_an_abort_after_the_revert_is_never_attributed_to_recorded_prefix(tmp_path):
    """LP-0MXNT9QQE009RLFE AC3: the rung can no longer be the credited source.

    The ladder still logs `residency_source=recorded_prefix` after the revert,
    but the admission guard no longer prices from it. Counting that ladder
    label would report a credited rung the guard never used.
    """
    mod = _module()
    _recorded_prefix_abort_log(
        tmp_path, "2026-12-14 23:09:00", "2026-12-14 23:10:00"
    )
    data = mod.collect(tmp_path, "2026-12-14 00:00:00")

    assert data["aborts_attributed_to_recorded_prefix"] == 0
    assert data["measured_cache_abort_since_deploy"] == 1


def test_a_signal_before_its_own_deploy_is_not_counted(tmp_path):
    """The gating that stops a pre-deploy population reading as a refutation."""
    mod = _module()
    # 19:00 is after the chain start but BEFORE this item's 20:03:05 deploy.
    (tmp_path / "proxy.log").write_text(
        "2026-12-14 19:00:00,000 - INFO - local_preference_resolved "
        "preference=local-preferred outcome=promoted reason=none session=s model=Qwen\n",
        encoding="utf-8",
    )
    rows = mod.verdicts(mod.collect(tmp_path, "2026-12-14 00:00:00"))

    assert _verdict(rows, "LP-0MXMHWQ77004W6LY")["verdict"] == "unexercised"


def test_the_free_pool_price_needs_a_budget_above_the_flat_cap(tmp_path):
    """The proof is `budget_tokens > 25000`, not a free pool alone."""
    mod = _module()
    line = (
        "2026-12-14 22:00:00,000 - INFO - local_admission_guard decision=reject "
        "reason=prefill_budget_exceeded new_tokens=30000 budget_tokens={budget} "
        "deadline_capacity_tokens={cap} busy_slots=0 in_flight_prefills=0 "
        "priority=medium eta_pricing_ratio=0.0000\n"
    )
    (tmp_path / "proxy.log").write_text(
        line.format(budget=25000, cap="unknown"), encoding="utf-8"
    )
    rows = mod.verdicts(mod.collect(tmp_path, "2026-12-14 00:00:00"))
    assert _verdict(rows, "LP-0MXMI4WQ7006KYS4")["verdict"] == "unexercised"

    (tmp_path / "proxy.log").write_text(
        line.format(budget=46153, cap="46153"), encoding="utf-8"
    )
    rows = mod.verdicts(mod.collect(tmp_path, "2026-12-14 00:00:00"))
    assert _verdict(rows, "LP-0MXMI4WQ7006KYS4")["verdict"] == "validated"


def _guard_line(**overrides):
    fields = {
        "decision": "reject",
        "reason": "prefill_budget_exceeded",
        "busy_slots": "0",
        "in_flight_prefills": "0",
        "priority": "medium",
        "new_tokens": "30000",
        "budget_tokens": "46153",
        "deadline_capacity_tokens": "46153",
        "deadline_capacity_calibrated": "true",
        "eta_pricing_ratio": "0.0000",
        "session": "s1",
    }
    fields.update(overrides)
    joined = " ".join(f"{k}={v}" for k, v in fields.items())
    return f"2026-12-14 22:00:00,000 - INFO - local_admission_guard {joined}\n"


def test_the_free_pool_proof_requires_every_ac1_condition(tmp_path):
    """AC1: every condition is required; a budget alone is not the proof."""
    mod = _module()
    log = tmp_path / "proxy.log"

    log.write_text(_guard_line(), encoding="utf-8")
    data = mod.collect(tmp_path, "2026-12-14 00:00:00")
    row = _verdict(mod.verdicts(data), "LP-0MXMI4WQ7006KYS4")
    assert row["verdict"] == "validated"
    proof = data["free_pool"]["proof"]
    assert proof["count"] == 1
    assert proof["first"]["budget_tokens"] == 46153
    assert proof["first"]["deadline_capacity_tokens"] == 46153

    # An admit decision is also a guard line and can be the proof.
    log.write_text(
        _guard_line(decision="admit", reason="eta_exceeds_budget_direct"),
        encoding="utf-8",
    )
    data = mod.collect(tmp_path, "2026-12-14 00:00:00")
    assert _verdict(mod.verdicts(data), "LP-0MXMI4WQ7006KYS4")["verdict"] == "validated"

    bad_variants = [
        {"priority": "high"},
        {"deadline_capacity_tokens": "unknown"},
        {"deadline_capacity_calibrated": "false"},
        {"new_tokens": "25000"},
        {"budget_tokens": "15000"},
        {"busy_slots": "1"},
        {"in_flight_prefills": "1"},
    ]
    for override in bad_variants:
        log.write_text(_guard_line(**override), encoding="utf-8")
        data = mod.collect(tmp_path, "2026-12-14 00:00:00")
        row = _verdict(mod.verdicts(data), "LP-0MXMI4WQ7006KYS4")
        assert row["verdict"] == "unexercised", override
        assert data["free_pool"]["proof"]["count"] == 0, override


def test_chain_metrics_are_measured_for_the_window(tmp_path):
    mod = _module()
    (tmp_path / "proxy.log").write_text(
        "\n".join(
            [
                # seed coverage: 0.4, 0.6, 0.5 -> p50 0.5
                "2026-12-22 10:10:00,000 - INFO - slot_ratio_seed_capped coverage=0.4",
                "2026-12-22 10:20:00,000 - INFO - slot_ratio_seed_capped coverage=0.6",
                "2026-12-22 10:30:00,000 - INFO - slot_ratio_seed_capped coverage=0.5",
                # achieved reuse: measured dispatches only -> median 0.7
                "2026-12-22 10:11:00,000 - INFO - dispatch_first_byte_ms=1.0 "
                "session=s1 cached_ratio=0.8 cache_ratio_basis=measured",
                "2026-12-22 10:12:00,000 - INFO - dispatch_first_byte_ms=1.0 "
                "session=s2 cached_ratio=0.6 cache_ratio_basis=measured",
                "2026-12-22 10:13:00,000 - INFO - dispatch_first_byte_ms=1.0 "
                "session=s3 cached_ratio=0.1 cache_ratio_basis=predicted",
                # local share by band: 34-64k 1/2, 64-128k 1/1
                "2026-12-22 10:14:00,000 - INFO - routing_resident_prefix "
                "decision=admit estimated_tokens=40000 residency_source=measured session=s1",
                "2026-12-22 10:15:00,000 - INFO - routing_resident_prefix "
                "decision=resident_prefix_insufficient estimated_tokens=40000 "
                "residency_source=measured session=s2",
                "2026-12-22 10:16:00,000 - INFO - routing_resident_prefix "
                "decision=admit estimated_tokens=100000 residency_source=measured session=s3",
                "2026-12-22 10:17:00,000 - INFO - local_admission_guard "
                "decision=reject reason=prefill_budget_exceeded new_tokens=30000 "
                "eta_pricing_ratio=0.0000 busy_slots=1 in_flight_prefills=1 priority=medium",
                "2026-12-22 10:17:30,000 - INFO - local_preference_resolved "
                "outcome=promoted reason=too_large session=s1",
                # a diagnostic is not an abort; a cold-priced abort is not attributed
                "2026-12-22 10:18:00,000 - WARNING - measured_cache_abort session=s1 "
                "detail=within_eta_budget → measured deficit fits the prefill budget, "
                "continuing local dispatch",
                "2026-12-22 10:19:00,000 - WARNING - measured_cache_abort session=s2 "
                "detail=deficit_over_bound priced_basis=cold → cancelling local dispatch early",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    data = mod.collect(tmp_path, "2026-12-22 10:00:00", "2026-12-22 12:00:00")

    assert data["window_hours"] == 2.0
    assert data["seed_coverage_n"] == 3
    assert data["seed_coverage_p50"] == 0.5
    assert data["achieved_reuse_n"] == 2
    assert data["achieved_reuse_p50"] == 0.7
    assert data["local_share"]["34-64k"]["total"] == 2
    assert data["local_share"]["34-64k"]["local"] == 1
    assert data["local_share"]["34-64k"]["share"] == 0.5
    assert data["local_share"]["64-128k"]["share"] == 1.0
    assert data["prefill_budget_exceeded"] == 1
    assert data["promoted_reasons"] == {"too_large": 1}
    assert data["measured_cache_abort"] == 1
    assert data["measured_cache_abort_diagnostics"] == 1
    assert data["measured_cache_abort_per_hour"] == 0.5


def test_only_a_real_abort_is_joined_to_a_rung(tmp_path):
    """The within-eta-budget diagnostic is not an abort and joins no rung."""
    mod = _module()
    (tmp_path / "proxy.log").write_text(
        "\n".join(
            [
                # Date it before the revert: the guard could still price the rung.
                "2026-12-14 22:30:00,000 - INFO - routing_resident_prefix "
                "decision=admit estimated_tokens=40000 residency_source=recorded_prefix session=s1",
                "2026-12-14 22:31:00,000 - WARNING - measured_cache_abort session=s1 "
                "detail=within_eta_budget → measured deficit fits the prefill budget, "
                "continuing local dispatch",
                "2026-12-14 22:32:00,000 - WARNING - measured_cache_abort session=s1 "
                "detail=deficit_over_bound priced_basis=measured → cancelling local dispatch early",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    data = mod.collect(tmp_path, "2026-12-14 00:00:00", "2026-12-15 00:00:00")

    assert data["measured_cache_abort_diagnostics"] == 1
    assert data["measured_cache_abort"] == 1
    assert data["aborts_attributed_to_recorded_prefix"] == 1


def test_reverted_item_keeps_its_refuted_verdict(tmp_path):
    mod = _module()
    # An empty window stays unexercised; with an abort in the window the
    # reverted bound keeps its refuted verdict.
    empty = mod.collect(tmp_path, "2026-12-14 00:00:00")
    assert _verdict(mod.verdicts(empty), "LP-0MXNCZJF3004O8VE")["verdict"] == "unexercised"

    (tmp_path / "proxy.log").write_text(
        "2026-12-22 10:02:00,000 - WARNING - measured_cache_abort session=s1 "
        "detail=deficit_over_bound priced_basis=cold → cancelling local dispatch early\n",
        encoding="utf-8",
    )
    data = mod.collect(tmp_path, "2026-12-22 10:00:00", "2026-12-22 12:00:00")
    row = _verdict(mod.verdicts(data), "LP-0MXNCZJF3004O8VE")

    assert row["verdict"] == "refuted"
    assert "reverted" in row["deciding"]
