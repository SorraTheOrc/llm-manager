"""LP-0MXHML0OJ0045WL6 AC1/AC2: proxy-side ``no_slot_cause=`` attribution lines.

``no_slot_cause=`` attribution for no-slot residency decisions.

Work item **LP-0MXHNB0N2002WBOT** (parent **LP-0MXHML0OJ0045WL6** AC1). The
parent defect: 99.1 % of unmeasured residency decisions are
``measurement=unavailable:no_slot``, and the three populations behind that
token need different fixes — a session not yet assigned a slot (first
dispatch of a turn), a pool held by other sessions (starvation/leak), and a
candidate acquired then lost within the same admission (re-assignment). None
of them was readable from the decision line; an operator had to join
``slot_owner_session=`` against ``session=`` and guess.

These tests pin the *acquisition outcome* attribution (never the decision
ordering, which the adjudication item refuted):

- ``first_dispatch`` — the session holds no slot and the pool was not full;
- ``pool_exhausted`` — every slot of the configured pool is registered as held
  (the line also names the holders and their ages);
- ``reassigned_in_turn`` — a candidate was acquired before the verdict and the
  registry no longer held it when the residency facts were resolved.

An out-of-vocabulary value is normalised to ``first_dispatch`` (the vocabulary
cannot widen silently), and a disabled ladder (no residency facts) logs no
``no_slot_cause=`` at all.
"""

from __future__ import annotations

import logging
import re
import time

import proxy.measured_prefill as measured_prefill
import proxy.observability as observability
import proxy.provider as provider
import proxy.session as session_registry
import pytest

MODEL = "Qwen3"
EST_TOKENS = 49_103
COLD_THRESHOLD = 25_000
SESSION = "sess-a"

#: The slot geometry that enables candidate assignment (the same gate
#: ``_build_slot_context`` applies): a positive pool and a configured save
#: path. ``candidate_pool_size`` reads it, so ``server_config`` must carry it
#: for the acquisition to be attempted at all.
POOL_CONFIG = {
    "session_slot_pool_size": 2,
    "session_slot_save_path": "/tmp/wl-no-slot-cause-attribution",
}

FIRST_DISPATCH = provider.NO_SLOT_CAUSE_FIRST_DISPATCH
POOL_EXHAUSTED = provider.NO_SLOT_CAUSE_POOL_EXHAUSTED
REASSIGNED = provider.NO_SLOT_CAUSE_REASSIGNED_IN_TURN


# ---------------------------------------------------------------------------
# Stubs — only the two documented residency sources are touched
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_residency_state():
    observability._last_slot_details_cache[:] = []
    observability._last_slot_details_at = 0.0
    session_registry._slot_owners.clear()
    session_registry._slot_bound_at.clear()
    session_registry._slot_last_tenant.clear()
    measured_prefill.reset_measured_prefill()
    yield
    observability._last_slot_details_cache[:] = []
    observability._last_slot_details_at = 0.0
    session_registry._slot_owners.clear()
    session_registry._slot_bound_at.clear()
    session_registry._slot_last_tenant.clear()
    measured_prefill.reset_measured_prefill()


def _slot(slot_id: int, context_tokens=None, *, processing: bool = False) -> dict:
    return {
        "slot_id": slot_id,
        "is_processing": processing,
        "n_decoded": None,
        "context_tokens": context_tokens,
        # LP-0MXUAJQS60060IO4: the residency ladder measures the cached
        # prefix; the fixtures supply the same value as the resident prefix.
        "cached_prefix_tokens": context_tokens,
    }


def _view(*, slots=(), owners=None, age: float = 0.5):
    """Build a fresh residency view from a stubbed ``/slots`` snapshot."""
    from proxy.residency import get_residency_view

    observability._last_slot_details_cache[:] = [dict(s) for s in slots]
    observability._last_slot_details_at = time.monotonic() - age
    session_registry._slot_owners.clear()
    session_registry._slot_owners.update(owners or {})
    return get_residency_view()


def _gate(
    *,
    monkeypatch: pytest.MonkeyPatch,
    view,
    session_id: str = SESSION,
    server_config=None,
):
    """Run the local admission ladder as the router does for a large prompt."""
    monkeypatch.setattr(provider, "expected_cached_ratio", lambda *a, **k: 0.99)
    return provider._should_skip_local(
        MODEL,
        session_id,
        {"messages": []},
        COLD_THRESHOLD,
        estimated_tokens=EST_TOKENS,
        resident_prefix_min_ratio=0.5,
        residency_view=view,
        server_config=server_config,
    )


def _decision_line(caplog) -> str:
    return next(
        record.getMessage()
        for record in caplog.records
        if "routing_resident_prefix" in record.getMessage()
    )


def _field(line: str, key: str) -> str | None:
    match = re.search(rf"\b{re.escape(key)}=(\S+)", line)
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# The closed vocabulary
# ---------------------------------------------------------------------------


def test_no_slot_cause_vocabulary_is_closed():
    """AC2: exactly three causes, in a stable order the report can rely on."""
    assert provider.NO_SLOT_CAUSE_VOCABULARY == (
        FIRST_DISPATCH,
        POOL_EXHAUSTED,
        REASSIGNED,
    )


@pytest.mark.parametrize(
    "candidate_acquired,pool_size,holder_count,expected",
    [
        (False, 0, 0, FIRST_DISPATCH),
        # A free slot existed (holders < pool), so the session simply had no
        # slot at decision time.
        (False, 2, 1, FIRST_DISPATCH),
        # Every slot of the configured pool is registered as held.
        (False, 2, 2, POOL_EXHAUSTED),
        (False, 2, 3, POOL_EXHAUSTED),
        # A candidate was acquired before the verdict and is no longer held.
        (True, 2, 2, REASSIGNED),
        (True, 0, 0, REASSIGNED),
    ],
)
def test_cause_is_derived_from_the_acquisition_outcome(
    candidate_acquired, pool_size, holder_count, expected
):
    """AC2: the cause is the acquisition outcome, never the decision order."""
    assert (
        provider.no_slot_cause(
            candidate_acquired=candidate_acquired,
            pool_size=pool_size,
            holder_count=holder_count,
        )
        == expected
    )


def test_out_of_vocabulary_value_is_normalised_to_first_dispatch():
    """AC2: the vocabulary cannot widen silently."""
    assert provider._closed_no_slot_cause("bogus_cause") == FIRST_DISPATCH
    assert provider._closed_no_slot_cause(None) is None
    for value in provider.NO_SLOT_CAUSE_VOCABULARY:
        assert provider._closed_no_slot_cause(value) == value


# ---------------------------------------------------------------------------
# The line — one cause on every no_slot decision
# ---------------------------------------------------------------------------


def test_first_dispatch_line_names_the_cause(caplog, monkeypatch):
    """No pool configured: no slot is held, so the cause is ``first_dispatch``."""
    view = _view(slots=[_slot(0, EST_TOKENS)], owners={("", 0): "sess-other"})
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = _gate(monkeypatch=monkeypatch, view=view)

    assert (skip, reason) == (True, "resident_prefix_insufficient")
    line = _decision_line(caplog)
    assert "measurement=unavailable:no_slot" in line
    assert _field(line, "no_slot_cause") == FIRST_DISPATCH
    # Holders are only named for an exhausted pool.
    assert _field(line, "no_slot_holders") is None


def test_pool_exhausted_line_names_holders_and_ages(caplog, monkeypatch):
    """AC2: every slot registered as held — name the holders and their ages.

    Two foreign sessions hold the whole 2-slot pool, so the admission
    acquisition returns ``None`` and the residency probe measures no slot for
    this session. The cause is ``pool_exhausted`` and the line carries the
    holders (``<session>@slot<id>:<age>s``) so starvation is attributable
    without a second log join.
    """
    view = _view(
        slots=[_slot(0), _slot(1)],
        owners={("", 0): "sess-other", ("", 1): "sess-third"},
    )
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = _gate(
            monkeypatch=monkeypatch, view=view, server_config=dict(POOL_CONFIG)
        )

    assert (skip, reason) == (True, "resident_prefix_insufficient")
    line = _decision_line(caplog)
    assert _field(line, "no_slot_cause") == POOL_EXHAUSTED
    holders = _field(line, "no_slot_holders")
    assert holders is not None
    assert "sess-other@slot0:" in holders
    assert "sess-third@slot1:" in holders


def test_free_slot_existed_is_first_dispatch(caplog, monkeypatch):
    """A configured pool with a free slot is ``first_dispatch``, not exhaustion.

    The pool is registered with one foreign holder on a 2-slot pool, so a free
    slot existed. ``candidate_pool_size`` is stubbed to ``0`` here to stand in
    for an acquisition that could not run (the ``first_dispatch`` branch): the
    line must not claim exhaustion when a slot was free.
    """
    view = _view(slots=[_slot(0)], owners={("", 0): "sess-other"})

    def _no_pool(_server_config):
        return 0

    monkeypatch.setattr(session_registry, "candidate_pool_size", _no_pool)
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = _gate(
            monkeypatch=monkeypatch, view=view, server_config=dict(POOL_CONFIG)
        )

    assert (skip, reason) == (True, "resident_prefix_insufficient")
    line = _decision_line(caplog)
    assert _field(line, "no_slot_cause") == FIRST_DISPATCH


def test_acquired_then_lost_candidate_is_reassigned_in_turn(caplog, monkeypatch):
    """AC2: a candidate acquired then lost within the admission is attributable.

    The acquisition seam is stubbed to hand back a candidate that the registry
    does not hold (the re-assignment race), so the residency probe still sees
    no slot. The line says ``reassigned_in_turn`` — neither a first dispatch
    nor an exhausted pool.
    """
    view = _view(slots=[_slot(0, EST_TOKENS)], owners={("", 0): "sess-other"})

    def _acquire(_session_id, *, endpoint=None, server_config=None):
        return session_registry.SlotCandidate(
            session_id=SESSION, slot_id=0, endpoint=endpoint or ""
        )

    monkeypatch.setattr(provider, "_acquire_admission_candidate", _acquire)
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = _gate(
            monkeypatch=monkeypatch, view=view, server_config=dict(POOL_CONFIG)
        )

    assert (skip, reason) == (True, "resident_prefix_insufficient")
    line = _decision_line(caplog)
    assert _field(line, "no_slot_cause") == REASSIGNED


def test_disabled_ladder_logs_no_no_slot_cause(caplog):
    """AC2: a disabled ladder logs no ``no_slot_cause=`` at all.

    With no residency facts the tenancy rung still logs through the same line,
    but there is nothing to attribute: the measurement is
    ``unavailable:stale_view`` and the additive field is absent rather than a
    fabricated cause.
    """
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        provider._log_residency_decision(
            session_id=SESSION,
            estimated_tokens=EST_TOKENS,
            decision=provider.SKIP_REASON_TENANT_LIMIT,
        )

    line = _decision_line(caplog)
    assert "measurement=unavailable:stale_view" in line
    assert _field(line, "no_slot_cause") is None
    assert _field(line, "no_slot_holders") is None


def test_out_of_vocabulary_derivation_is_normalised_on_the_line(
    caplog, monkeypatch
):
    """AC2: a future producer's unknown cause cannot widen the vocabulary."""
    view = _view(slots=[_slot(0, EST_TOKENS)], owners={("", 0): "sess-other"})
    monkeypatch.setattr(
        provider, "_no_slot_attribution", lambda *a, **k: ("bogus_cause", "none")
    )
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        _gate(monkeypatch=monkeypatch, view=view)

    assert _field(_decision_line(caplog), "no_slot_cause") == FIRST_DISPATCH
