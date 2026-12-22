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
