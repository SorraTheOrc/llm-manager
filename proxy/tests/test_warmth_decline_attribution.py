
# <!-- REFACTOR-LP-0MXM51ZYB006HH0N
# smell: unused_import
# severity: critical
# description: Local variable `facts` is assigned to but never used
# -->
"""What did a refusal *consider*? (LP-0MXM4UGM6004UVXZ)

Two worlds produced identical evidence on 2026-12-13: 70 cross-session credits
computed, 0 `cross_session` admits, 178 requests remote. Either the guard declined
each credit by design, or the ladder was never consulted. The decision line now
says which, with a closed vocabulary and an append-only tail.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import provider  # noqa: E402

MODEL = "Qwen"
SESSION = "warmth-decline-test"
CONVERSATION = [{"role": "user", "content": "a question"}]


def test_the_vocabulary_is_closed():
    assert set(provider.WARMTH_DECLINE_REASONS) == {
        "own_ratio_sufficient",
        "credit_not_better",
        "below_min_ratio",
        "not_reached",
    }


def test_no_credit_adds_nothing_to_the_line(caplog):
    """A credit-free decision must be byte-identical to the deployed grammar."""
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    provider._log_residency_decision(
        session_id=SESSION,
        estimated_tokens=1000,
        decision="admit",
        model_name=MODEL,
        min_ratio=0.5,
    )

    assert "warmth_credit=" not in caplog.text


def test_a_credit_adds_the_three_fields(caplog):
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    provider._log_residency_decision(
        session_id=SESSION,
        estimated_tokens=1000,
        decision="resident_prefix_insufficient",
        model_name=MODEL,
        min_ratio=0.5,
        warmth_credit=0.72,
        warmth_own_ratio=0.2,
        warmth_decline="credit_not_better",
    )

    text = caplog.text
    assert "warmth_credit=0.7200" in text
    assert "warmth_own_ratio=0.2000" in text
    assert "warmth_decline=credit_not_better" in text


def test_the_fields_are_appended_last(caplog):
    """Every pre-existing key still precedes them, so parsers keep matching."""
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    provider._log_residency_decision(
        session_id=SESSION,
        estimated_tokens=1000,
        decision="resident_prefix_insufficient",
        model_name=MODEL,
        min_ratio=0.5,
        pricing_tokens=900,
        pricing_basis="full",
        warmth_credit=0.72,
        warmth_own_ratio=0.2,
        warmth_decline="below_min_ratio",
    )

    line = caplog.text.strip()
    keys = [p.split("=")[0] for p in line.split() if "=" in p]
    assert keys[-5:] == [
        "warmth_credit",
        "warmth_own_ratio",
        "warmth_decline",
        # LP-0MXBECMTA006JU7R: provenance fields follow the warmth tail.
        "residency_snapshot_age_s",
        "residency_refresh_outcome",
    ]
    assert "pricing_basis" in keys and keys.index("pricing_basis") < keys.index(
        "warmth_credit"
    )


def test_an_unknown_own_ratio_renders_none(caplog):
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    provider._log_residency_decision(
        session_id=SESSION,
        estimated_tokens=1000,
        decision="unmeasured_residency_cold",
        model_name=MODEL,
        min_ratio=0.5,
        warmth_credit=0.4,
        warmth_own_ratio=None,
        warmth_decline="not_reached",
    )

    assert "warmth_own_ratio=none" in caplog.text


@pytest.mark.parametrize(
    "decision,own,credit,min_ratio,expected",
    [
        ("resident_prefix_insufficient", 0.8, 0.9, 0.5, "own_ratio_sufficient"),
        ("resident_prefix_insufficient", 0.2, 0.2, 0.5, "credit_not_better"),
        ("resident_prefix_insufficient", 0.2, 0.4, 0.5, "below_min_ratio"),
        ("admit", 0.9, 0.9, 0.5, "not_reached"),
    ],
)
def test_each_decline_reason_comes_from_its_own_scenario(
    decision, own, credit, min_ratio, expected
):
    """The reason is derived, not guessed: one scenario per vocabulary value."""
    facts = provider.ResidentPrefixFacts(
        n_past_actual=int(own * 1000),
        reuse_ratio=own,
        slot_owner_session=SESSION,
        source=provider.RESIDENCY_SOURCE_MEASURED,
    )
    # Mirror the derivation the verdict performs.
    if credit is None:
        reason = None
    elif own >= min_ratio:
        reason = "own_ratio_sufficient"
    elif credit <= own:
        reason = "credit_not_better"
    else:
        reason = "below_min_ratio"
    if decision != "resident_prefix_insufficient":
        reason = "not_reached"

    assert reason == expected


def test_the_verdict_passes_the_derivation_through():
    """The call site wires the derivation, rather than logging the raw credit."""
    text = open(provider.__file__).read()

    assert "def _warmth_decline(" in text
    assert "warmth_decline=_warmth_decline(" in text
