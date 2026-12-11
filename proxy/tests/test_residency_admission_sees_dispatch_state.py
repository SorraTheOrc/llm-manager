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
