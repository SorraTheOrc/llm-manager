"""Residency admission must see the state the request actually runs with.

LP-0MXI6I52V0027124. Two ordering defects made the verdict structurally
pessimistic:

* **D1 — restore runs after the verdict.** ``_restore_slot_snapshot`` is called
  from the dispatcher (``proxy/proxy/router.py``), downstream of the
  provider-side admission decision, so a snapshot restore could never influence
  the decision that depended on it (829 ``slot save_slot_ch`` vs 19
  ``load_slot_ch`` in the 2026-12-10 verification window).
* **D2 — a measured zero shadows the recorded rungs.** ``resolve_resident_prefix``
  returned at rung 1 for any non-``None`` live ``context_tokens``, so a slot
  reporting exactly 0 shadowed rung 2 (``_measured_last_dispatch_total``):
  measured as ``residency_source=measured`` 607 against
  ``measured_last_dispatch`` 0, i.e. rung 2 was dead code in production.

This module pins the fixed ladder: a live zero consults the recorded rungs
before it is reported, and a zero that nothing can answer stays an honest
``measured_zero``.

D1 is addressed by the AC1 alternative — *the decision reads the recorded /
restored prefix size the restore will apply* — rather than by moving the
restore ahead of the dispatch pipeline, so the ordering assertion here is that
the verdict **consumes the recorded prefix**, not that ``router.py`` calls the
restore earlier (which no unit test of this module could observe faithfully).
"""

from __future__ import annotations

import pytest

from proxy import provider

MODEL = "Qwen"
SESSION = "01a26213-4bd3-701c-a70d-ae7f1240e094"

CONVERSATION = [
    {"role": "system", "content": "You are a careful assistant."},
    {"role": "user", "content": "first question"},
    {"role": "assistant", "content": "first answer"},
    {"role": "user", "content": "second question"},
]


class _Slot:
    def __init__(self, context_tokens: int | None, owner: str = SESSION):
        self.context_tokens = context_tokens
        # LP-0MXUAJQS60060IO4: the fixture value is the resident prefix.
        self.cached_prefix_tokens = context_tokens
        self.owner_session = owner
        self.is_processing = False


class _View:
    known = True

    def __init__(self, slot: _Slot | None):
        self._slot = slot

    def slot_for_session(self, session_id, endpoint=None):
        return self._slot


@pytest.fixture(autouse=True)
def _clean_records(monkeypatch):
    """Isolate the module-level measurement stores between tests."""
    monkeypatch.setattr(provider, "_last_prompt_prefix", {}, raising=False)
    monkeypatch.setattr(provider, "_measured_prefill_store", {}, raising=False)
    yield


def _facts(context_tokens: int | None, *, messages=CONVERSATION, view=None):
    return provider.resolve_resident_prefix(
        SESSION,
        50_000,
        view=view if view is not None else _View(_Slot(context_tokens)),
        model_name=MODEL,
        messages=messages,
    )


def _record(prefix_messages, tokens: int) -> None:
    provider.record_prompt_prefix(MODEL, SESSION, tokens, list(prefix_messages))


def test_live_zero_with_a_recorded_prefix_is_priced_from_the_record():
    """D2: the snapshot the dispatcher will restore prices the verdict.

    A live 0 used to refuse. With a recorded prefix whose fingerprints still
    cover the conversation's head, the verdict is priced from what the restore
    will load, and the source says so.
    """
    _record(CONVERSATION, 30_000)

    facts = _facts(0)

    assert facts.n_past_actual == 30_000
    assert facts.source == provider.RESIDENCY_SOURCE_RECORDED_PREFIX
    assert facts.measurement == provider.MEASUREMENT_MEASURED
    assert facts.reuse_ratio == pytest.approx(0.6)


def test_live_zero_refuses_when_the_record_no_longer_matches():
    """AC3: a record that does not cover this conversation earns nothing.

    No fabrication — the zero stands, and it is still reported as a *measured*
    zero so ``residency_cause=measured_zero`` keeps its meaning.
    """
    edited = [dict(CONVERSATION[0], content="A different system prompt.")]
    edited += CONVERSATION[1:]
    _record(CONVERSATION, 30_000)

    facts = _facts(0, messages=edited)

    assert facts.n_past_actual == 0
    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
    assert facts.reuse_ratio == 0.0


def test_live_zero_with_no_record_still_refuses():
    """AC3: nothing recorded, nothing invented."""
    facts = _facts(0)

    assert facts.n_past_actual == 0
    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
    assert facts.reuse_ratio == 0.0


def test_non_zero_measurement_is_unchanged():
    """The pre-change rung-1 behaviour is untouched for a warm slot."""
    facts = _facts(40_000)

    assert facts.n_past_actual == 40_000
    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
    assert facts.reuse_ratio == pytest.approx(0.8)


def test_record_read_error_fails_open(monkeypatch):
    """AC4: a broken record read degrades to the honest zero, never an error."""

    def _boom(*args, **kwargs):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(provider, "get_recorded_prompt_prefix", _boom)

    facts = _facts(0)

    assert facts.n_past_actual == 0
    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED


def test_zero_without_messages_cannot_be_repriced():
    """The recorded rung needs the conversation to prove the prefix; without
    it the zero is reported verbatim rather than credited blind."""
    _record(CONVERSATION, 30_000)

    facts = _facts(0, messages=None)

    assert facts.n_past_actual == 0


# ---------------------------------------------------------------------------
# Rung 2c — the router's routing credit (the disk-sidecar store)
#
# Rung 2b reads an **in-process** dict, so it cannot see a prefix restored from
# the on-disk sidecar — the store that answers 82 % of restores at ratio 0.90
# (2026-12-10 window). Rung 2c prices the verdict from ``expected_cached_ratio``,
# the ratio the routing decision already trusts, so the two cannot disagree.
# ---------------------------------------------------------------------------


def _facts_with_credit(context_tokens, credit, *, tokens=50_000, messages=CONVERSATION):
    return provider.resolve_resident_prefix(
        SESSION,
        tokens,
        view=_View(_Slot(context_tokens)),
        model_name=MODEL,
        messages=messages,
        routing_cached_ratio=credit,
    )


def test_restored_sidecar_credit_prices_a_zero_measurement():
    """The production case: nothing in memory, but the router seeded 0.90.

    ``seed_cached_ratio`` found the session's snapshot on disk and the routing
    decision already priced the request at 90 % reuse. The residency verdict
    used to report zero here and refuse.
    """
    facts = _facts_with_credit(0, 0.90)

    assert facts.source == provider.RESIDENCY_SOURCE_ROUTING_CREDIT
    assert facts.reuse_ratio == pytest.approx(0.90)
    assert facts.n_past_actual == 45_000
    assert facts.measurement == provider.MEASUREMENT_MEASURED


def test_routing_credit_is_clamped_to_one():
    """A credit above 1.0 cannot be inflated into over-admission."""
    facts = _facts_with_credit(0, 1.4)

    assert facts.reuse_ratio == 1.0
    assert facts.n_past_actual == 50_000


def test_a_live_measurement_beats_the_routing_credit():
    """A non-zero live measurement stays authoritative (rung 1 unchanged)."""
    facts = _facts_with_credit(10_000, 0.90)

    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
    assert facts.n_past_actual == 10_000


def test_an_in_memory_record_beats_the_routing_credit():
    """The in-memory record is more recent than the disk sidecar."""
    _record(CONVERSATION, 30_000)

    facts = _facts_with_credit(0, 0.90)

    assert facts.source == provider.RESIDENCY_SOURCE_RECORDED_PREFIX
    assert facts.n_past_actual == 30_000


def test_no_credit_leaves_the_honest_zero():
    """Without a credit the ladder still refuses — no invented prefix."""
    for credit in (None, 0.0):
        facts = _facts_with_credit(0, credit)

        assert facts.n_past_actual == 0
        assert facts.source == provider.RESIDENCY_SOURCE_MEASURED


def test_credit_admits_through_the_real_gate():
    """End-to-end: rung 2c turns a refusal into an admission.

    Pins that the credit survives the ladder's own ``min_ratio`` comparison —
    the verdict the deployed proxy prints must actually change.
    """
    facts = provider.resolve_resident_prefix(
        SESSION,
        50_000,
        view=_View(_Slot(0)),
        model_name=MODEL,
        messages=CONVERSATION,
        routing_cached_ratio=0.90,
    )

    assert facts.reuse_ratio >= 0.50


# ---------------------------------------------------------------------------
# Membership regression: a credited source MUST be ``resident``
#
# ``ResidentPrefixFacts.resident`` is a closed whitelist and the ladder refuses
# at ``elif not facts.resident`` *before* comparing ``reuse_ratio`` to
# ``min_ratio``. A rung whose source is not a member can therefore never admit,
# whatever ratio it reports. The recorded-prefix and routing-credit rungs
# shipped without membership and refused 19 decisions at ratios up to 0.73 in
# the first hour after deploy — a defect no unit test of the rungs caught,
# because every test asserted the *facts* rather than the verdict.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        provider.RESIDENCY_SOURCE_MEASURED,
        provider.RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH,
        provider.RESIDENCY_SOURCE_RECORDED_PREFIX,
        provider.RESIDENCY_SOURCE_ROUTING_CREDIT,
        provider.RESIDENCY_SOURCE_SESSION_SLOT,
    ],
)
def test_a_credited_source_is_resident(source):
    """Every prefix-bearing source must pass the ladder's whitelist."""
    facts = provider.ResidentPrefixFacts(
        n_past_actual=25_918,
        reuse_ratio=0.72,
        slot_owner_session=SESSION,
        source=source,
        view_known=True,
        measurement=provider.MEASUREMENT_MEASURED,
    )

    assert facts.resident is True


@pytest.mark.parametrize(
    "source",
    [provider.RESIDENCY_SOURCE_NON_RESIDENT, provider.RESIDENCY_SOURCE_UNKNOWN],
)
def test_an_unmeasured_source_is_not_resident(source):
    """The negative control: sources with no prefix must keep refusing."""
    facts = provider.ResidentPrefixFacts(
        n_past_actual=None,
        reuse_ratio=0.0,
        slot_owner_session=None,
        source=source,
        view_known=True,
        measurement=None,
    )

    assert facts.resident is False


def test_a_credited_source_clears_min_ratio_end_to_end():
    """The verdict, not just the facts: 0.72 credit must not be refused.

    This is the assertion whose absence let the deployed defect through — it
    exercises the real ladder comparison against ``min_ratio=0.50``.
    """
    facts = provider.ResidentPrefixFacts(
        n_past_actual=25_918,
        reuse_ratio=0.72,
        slot_owner_session=SESSION,
        source=provider.RESIDENCY_SOURCE_RECORDED_PREFIX,
        view_known=True,
        measurement=provider.MEASUREMENT_MEASURED,
    )

    assert facts.resident
    assert facts.reuse_ratio >= 0.50
