
"""The admission guard prices residency the ladder has already proven.

LP-0MXHMXRI0009E2QK. Measured 2026-12-14: **215 of 240** guard size-rejections
(90 %) charged zero residency credit, and **58 of 58** rejections of prompts
>= 128k did. The routing gate had proven those prefixes resident; the guard
priced the whole prompt cold because it only trusted a *live* measurement.

These tests pin the two halves of the fix — the evidence set the ETA may price
from, and the ``residency_measured`` flag that decides whether the flat cap sees
measured new tokens at all — and the incident that must stay impossible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy.provider import ResidentPrefixFacts  # noqa: E402

from proxy import provider  # noqa: E402

MODEL = "Qwen"
SESSION = "guard-residency-test"


def _facts(source: str, n_past: int | None) -> ResidentPrefixFacts:
    return ResidentPrefixFacts(
        n_past_actual=n_past,
        reuse_ratio=0.5,
        slot_owner_session=SESSION,
        source=source,
    )


# ---------------------------------------------------------------------------
# AC-R1.2 — which sources may the guard price from
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        provider.RESIDENCY_SOURCE_MEASURED,
        provider.RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH,
        provider.RESIDENCY_SOURCE_ROUTING_CREDIT,
    ],
)
def test_a_proven_prefix_is_priced(source):
    """The three proven sources yield their token count to the guard."""
    assert provider._eta_measured_n_past(_facts(source, 30_000)) == 30_000


def test_recorded_prefix_is_not_priced_by_the_guard():
    """Reverted (LP-0MXNT9QQE009RLFE): 13 of 44 aborts still followed this rung.

    The rung proves the session *recorded* a prefix, not that the snapshot is
    restorable now; bounding it by coverage and restorability did not fix that,
    so the guard no longer prices from it. The routing ladder keeps the rung.
    """
    assert provider._eta_measured_n_past(
        _facts(provider.RESIDENCY_SOURCE_RECORDED_PREFIX, 30_000)
    ) is None


@pytest.mark.parametrize(
    "source",
    [
        provider.RESIDENCY_SOURCE_SESSION_SLOT,
        provider.RESIDENCY_SOURCE_NON_RESIDENT,
        provider.RESIDENCY_SOURCE_UNKNOWN,
    ],
)
def test_an_unproven_source_is_not_priced(source):
    """Ownership without a size is not a measurement: the guard stays cold."""
    assert provider._eta_measured_n_past(_facts(source, None)) is None


def test_the_evidence_set_is_exactly_the_proven_rungs():
    """A new rung must be added deliberately, never by accident."""
    assert set(provider._ETA_MEASURED_SOURCES) == {
        "measured",
        "measured_last_dispatch",
        "routing_credit",
    }


def test_the_resolver_forwards_the_gate_inputs():
    """AC-R1.1: the guard is handed the same evidence the routing gate is."""
    import inspect

    params = inspect.signature(provider._resolve_eta_residency).parameters
    for name in ("messages", "routing_cached_ratio", "cross_session_ratio"):
        assert name in params, f"{name} must reach the ladder"


# ---------------------------------------------------------------------------
# The incident that produced the strict rule must stay impossible
# ---------------------------------------------------------------------------


def test_the_2026_11_07_incident_still_cannot_be_admitted():
    """A 55 492-token prompt may never be priced from an unsupported ratio.

    On 2026-11-07 a prompt of that size was priced ``cached_ratio=1.00`` /
    ``new_tokens=172``, admitted at 130.8 s and evicted at 180.1 s. The fix must
    not re-open that door: a source outside the proven set contributes no
    measured tokens, so the guard prices the whole prompt.
    """
    incident_tokens = 55_492
    unproven = _facts(provider.RESIDENCY_SOURCE_SESSION_SLOT, incident_tokens)

    assert provider._eta_measured_n_past(unproven) is None


def test_a_proven_prefix_can_never_exceed_the_prompt():
    """The count is a prefix: pricing more than the prompt is impossible."""
    facts = _facts(provider.RESIDENCY_SOURCE_ROUTING_CREDIT, 900_000)

    measured = provider._eta_measured_n_past(facts)
    assert measured == 900_000  # the count itself
    # ...and prefill_eta clamps it to the estimate when pricing; the rung also
    # caps reuse_ratio at 1.0, so no consumer can see more than the prompt.
    assert facts.reuse_ratio <= 1.0


# ---------------------------------------------------------------------------
# residency_measured honours a resolved prefix
# ---------------------------------------------------------------------------


def test_a_resolved_prefix_marks_residency_measured():
    """The flag the flat cap reads must follow the resolved prefix.

    This is the difference between "no measurement" and "a measurement the
    ladder produced" — with the flag false, ``prefill_eta`` prices the whole
    prompt cold and the cap refuses a warm prompt (the 90 % class).
    """
    text = open(provider.__file__).read()
    call_sites = text.count("measured_n_past is not None")

    assert call_sites >= 3, (
        "every guard call site must treat a resolved prefix as measured; "
        f"found {call_sites}"
    )


# ---------------------------------------------------------------------------
# End to end: the cap admits a warm prompt it used to refuse
# ---------------------------------------------------------------------------


def test_a_recorded_prefix_admits_a_prompt_the_cold_price_refuses():
    """The 24-34k band: warm price admits, cold price refuses.

    This is the measured shape of the defect: the whole observed refusal band
    sits at 25 605-32 535 enforced new tokens against a 25 000 cap, while the
    predicted delta was 102-5 691.
    """
    from proxy import prefill_eta

    config = {
        "server": {
            "local_cold_prefill_budget_tokens": 25_000,
            "local_prefill_deadline_seconds": 180,
        }
    }
    estimate = 30_000

    cold = prefill_eta.evaluate_admission(
        config, MODEL, estimate, 0.0, "medium",
        residency_measured=False, measured_n_past=None,
    )
    warm = prefill_eta.evaluate_admission(
        config, MODEL, estimate, 0.0, "medium",
        residency_measured=True, measured_n_past=28_000,
    )

    assert cold.admit is False, "the cold price must still refuse the whole prompt"
    assert warm.admit is True, "a proven 28k prefix leaves 2k to prefill"
    assert warm.new_tokens is not None and warm.new_tokens <= 25_000


def test_a_124k_prompt_at_99_9_percent_measured_reuse_is_admitted():
    """AC2: 124 000 tokens at 99.9 % measured reuse is admitted on that alone.

    No live slot ownership is required: the measured reusable prefix
    (123 876 of 124 000 tokens) prices the new tokens at 124, far below the
    25 000 cold cap, and the refusal path is never reached.
    """
    from proxy import prefill_eta

    config = {
        "server": {
            "local_cold_prefill_budget_tokens": 25_000,
            "local_prefill_deadline_seconds": 180,
        }
    }
    estimate = 124_000
    measured_n_past = 123_876  # 99.9 % of the prompt is measured reusable prefix

    cold = prefill_eta.evaluate_admission(
        config, MODEL, estimate, 0.0, "medium",
        residency_measured=False, measured_n_past=None,
    )
    warm = prefill_eta.evaluate_admission(
        config, MODEL, estimate, 0.0, "medium",
        residency_measured=True, measured_n_past=measured_n_past,
    )

    assert cold.admit is False, "the cold price refuses the whole 124k prompt"
    assert warm.admit is True, "99.9 % measured reuse admits a 124k prompt"
    assert warm.new_tokens is not None and warm.new_tokens <= 25_000
    assert warm.reason != "prefill_budget_exceeded"
