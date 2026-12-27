"""An abort must name the credit the guard priced, not the router's verdict.

LP-0MXNW7LT6006YC2Q. The chain validator's abort join read the session's last
residency source — what the *router* saw. After `recorded_prefix` left the guard's
evidence set the two disagree, so the join still blamed a rung the guard could no
longer use. The abort line now carries `priced_basis=` and `priced_cached_ratio=`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import router  # noqa: E402


def _measured(total):
    return SimpleNamespace(total=total, cache=0)


def _decision(priced):
    return SimpleNamespace(priced_new_tokens=priced)


def test_a_credited_price_is_named_measured():
    out = router._abort_priced_basis(_measured(30_000), _decision(3_000))

    assert "priced_basis=measured" in out
    assert "priced_cached_ratio=0.9000" in out


def test_a_whole_prompt_price_is_named_cold():
    out = router._abort_priced_basis(_measured(30_000), _decision(30_000))

    assert "priced_basis=cold" in out
    assert "priced_cached_ratio=0.0000" in out


def test_unknown_inputs_are_named_unknown_not_guessed():
    assert "priced_basis=unknown" in router._abort_priced_basis(None, _decision(1))
    assert "priced_basis=unknown" in router._abort_priced_basis(_measured(0), _decision(1))


def test_the_abort_line_carries_the_basis():
    """The field must be on the line, not only computable from it."""
    src = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()
    assert "_abort_priced_basis(" in src
    assert src.count("_abort_priced_basis(") >= 2, "the call site is missing"


def test_every_abort_emitter_carries_the_priced_basis():
    """Both emitters — continuing and cancelling — must name the priced basis.

    LP-0MXNZCOIU007W873: only the cancelling variant carried the field, and every
    abort in the window came from the continuing one. This enumerates the emitters
    so a third cannot repeat it.
    """
    import re

    src = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()
    # Every measured_cache_abort emitter is a log call whose format string starts
    # with the event name; each must be followed by a call to _abort_priced_basis
    # within its argument list.
    emitters = [m.start() for m in re.finditer(r'"measured_cache_abort ', src)]
    assert len(emitters) >= 2, f"expected both emitters, found {len(emitters)}"
    for pos in emitters:
        # the closing paren of the log call is the next `)\n` after the final
        # string; scan a bounded window for the helper call
        window = src[pos : pos + 4000]
        assert "_abort_priced_basis(" in window, (
            "a measured_cache_abort emitter does not carry priced_basis "
            f"(near offset {pos})"
        )


def _residency_chain_module():
    import importlib.util

    script = REPO_ROOT / "scripts" / "validate_residency_chain.py"
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("validate_chain_join", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_a_recorded_prefix_ladder_rung_without_guard_credit_is_not_attributed(tmp_path):
    """LP-0MXNW7LT6006YC2Q AC3: the ladder may still say `recorded_prefix`,
    but an abort the guard priced without that credit (`priced_basis=unknown`)
    must not be attributed to the rung by the validator's join."""
    mod = _residency_chain_module()
    (tmp_path / "proxy.log").write_text(
        "2026-12-14 23:09:00,000 - INFO - routing_resident_prefix provider=local "
        "model=Qwen decision=admit residency_source=recorded_prefix session=s1\n"
        "2026-12-14 23:10:00,000 - WARNING - measured_cache_abort session=s1 "
        "model=Qwen priced_basis=unknown\n",
        encoding="utf-8",
    )
    data = mod.collect(tmp_path, "2026-12-14 00:00:00")

    assert data["aborts_attributed_to_recorded_prefix"] == 0
    assert data["measured_cache_abort_since_deploy"] == 1

# Runtime observation (AC3, recorded 2026-12-27): on the fresh restart-free
# 24 h window 2026-12-23 05:00 -> 12-24 05:00 UTC the `priced_basis=` field is
# present on every `measured_cache_abort` line — 149 aborts, 149 with the
# field: priced_basis=measured 56, priced_basis=unknown 93. The post-deploy
# run is therefore exercised: the field is carried on real aborts, and the
# validator's `recorded_prefix` attribution reflects the priced basis (the
# validator join pinned in test_a_recorded_prefix_ladder_rung_without_guard_credit_is_not_attributed).


def test_unknown_and_cold_priced_basis_are_never_attributed_to_the_rung(tmp_path):
    """LP-0MXNW7LT6006YC2Q AC2: the join reads `priced_basis`, not the ladder."""
    mod = _residency_chain_module()
    for basis in ("unknown", "cold"):
        (tmp_path / "proxy.log").write_text(
            "2026-12-14 23:09:00,000 - INFO - routing_resident_prefix provider=local "
            "model=Qwen decision=admit residency_source=recorded_prefix session=s1\n"
            f"2026-12-14 23:10:00,000 - WARNING - measured_cache_abort session=s1 "
            f"model=Qwen priced_basis={basis}\n",
            encoding="utf-8",
        )
        data = mod.collect(tmp_path, "2026-12-14 00:00:00")
        assert data["aborts_attributed_to_recorded_prefix"] == 0, basis


def test_measured_basis_before_the_revert_stays_attributed(tmp_path):
    """Control: a `priced_basis=measured` abort before the revert still counts."""
    mod = _residency_chain_module()
    (tmp_path / "proxy.log").write_text(
        "2026-12-14 22:30:00,000 - INFO - routing_resident_prefix provider=local "
        "model=Qwen decision=admit residency_source=recorded_prefix session=s1\n"
        "2026-12-14 22:31:00,000 - WARNING - measured_cache_abort session=s1 "
        "model=Qwen priced_basis=measured\n",
        encoding="utf-8",
    )
    data = mod.collect(tmp_path, "2026-12-14 00:00:00")
    assert data["aborts_attributed_to_recorded_prefix"] == 1
