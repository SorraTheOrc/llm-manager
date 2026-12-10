"""Tracer-bullet red harness for slot-ownership starvation (LP-0MXHNARJP007XGV5).

This module is the **first vertical slice** of the slot-ownership epic
(LP-0MXHML0OJ0045WL6). It reproduces, hermetically and from the real
2026-12-10 evidence recorded on the parent item, the two mechanisms that took
resident admission to zero. It changes **no production behaviour** (parent
AC5): every test drives the shipped admission ladder / registry and asserts
what the shipped code does today.

## The real evidence these tests pin

Transcribed verbatim from the parent item's log scan (2026-12-10, restart-free
window, 2 × 327 680-token geometry since the 08:08:49 restart):

* ``STORM_LINE_08_50_31`` — 08:50:31, a third session refused with no slot at
  all, held entries reported as a *different* session's::

      measurement=unavailable:no_slot ... slot_candidate=none ...
      slot_owner_session=herdr-... session=herdr-...

* ``FOREIGN_HOLDERS_11_00`` — the 11:00 hour: two sessions hold both slots
  while 295 ``no_slot`` decisions come from other sessions, and the live
  ``/slots`` snapshot reports ``occupants=0`` (the registry disagrees with
  reality)::

      01a25fbd-... 01a25fa1-...

* ``RESTART_LINE_14_08`` — 14:08 restart clears ``session._slot_owners``; the
  very next decision carries a candidate again::

      slot_candidate=1

* ``MEASURED_ZERO_LINE_14_11_03`` — 14:11:03, a session that owns its slot
  measures nothing because the dispatch was served by a slot it does not own
  (``kv_unified=false``, ``--parallel 2``)::

      residency_source=measured measurement=measured n_past_actual=0 ...
      residency_cause=measured_zero

The quoted id prefixes are truncated in the evidence, so they are used here
**verbatim** (ellipsis included) rather than replaced by a plausible-looking
invented id. A fixture is a transcription of the evidence, not a shape someone
thought a line should have.

## What each test pins, and who flips it

The tests assert the *reproduced defect* — the storm, the measured zero and
the ownership leak — so they are green on the shipped code and become the
regression target the fixing children invert:

* the storm tests (``test_storm_*``) are inverted by LP-0MXHNBSR0001E88G
  (ownership leak + slot-holder liveness), which must make the third session
  see its candidate instead of ``unavailable:no_slot``;
* ``test_registry_reset_restores_a_slot_candidate`` is the positive control
  for the 14:08 restart line — the registry, not a busy pool, is what denies;
* ``test_owned_slot_with_zero_measurement_reports_measured_zero`` is inverted
  by LP-0MXHNBJYD008YTRO (pin the served slot to the owned candidate);
* the leak tests (``test_release_with_*`` and
  ``test_leaked_release_starves_the_next_session``) are inverted by
  LP-0MXHNBSR0001E88G.

``test_end_of_turn_release_frees_the_slot_for_every_key_form`` is the one
**red** assertion: parent AC3 says the leak assertion must fail before the fix
and pass after, so it is written against the post-fix contract and marked
``xfail(strict=True)``. It turns into a strict XPASS (a failure) the moment the
leak is closed, which is the signal to drop the marker.

Sources of truth stubbed (the same two the admission rung documents): the
in-process ownership registry (``session._slot_owners``) and the cached
``/slots`` snapshot (``observability._last_slot_details_cache`` +
``_last_slot_details_at``). No HTTP, no sleeps: every cell is a pure call.
"""

from __future__ import annotations

import re
import time

import proxy.measured_prefill as measured_prefill
import proxy.observability as observability
import proxy.provider as provider
import proxy.router_helpers as router_helpers
import proxy.session as session_registry
import pytest

#: The local llama-server endpoint the live geometry serves (``config.yaml``
#: documents this host for the local provider).
ENDPOINT = "http://192.168.0.199:8080"
#: The live geometry: 2 slots × 327 680 tokens (parent item sizing reference).
POOL_SIZE = 2
#: Model the ladder is driven with; the measurement store is keyed
#: ``(model, session)``.
MODEL = "Qwen"
#: A prompt above the 38k local-dispatch floor (the report counted 272
#: requests above 130 000 estimated tokens in the window, all refused here).
ESTIMATED_TOKENS = 130_000
#: Cold threshold the ladder is held to; below it the ladder never runs.
COLD_THRESHOLD = 25_000
#: Shipped resident-prefix ratio (``server.local_resident_prefix_min_ratio``).
MIN_RATIO = 0.5

# -- transcriptions of the quoted real lines (parent item, AC4) -------------
SESSION_HELD_A = "01a25fbd-..."  # FOREIGN_HOLDERS_11_00
SESSION_HELD_B = "01a25fa1-..."  # FOREIGN_HOLDERS_11_00
SESSION_HERDR = "herdr-..."      # STORM_LINE_08_50_31 (requester and owner)
SESSION_FINISHED = "audit-WL-0MXANPQKI002I9EY-phase2_deep-..."  # 258-decision holder
REQUSTER_SESSIONS = (
    SESSION_HERDR,
    "audit-RISE-...",
    "01a25f66-...",
    "01a25f60-...",
    "audit-WL-0MX5CN1ST00631Q7-...",
)


# ---------------------------------------------------------------------------
# Fixture plumbing
# ---------------------------------------------------------------------------

def _install_pool(
    *,
    owners: dict[tuple, str],
    slots: list[dict],
    age: float = 0.5,
) -> None:
    """Install the ownership registry and the cached ``/slots`` snapshot.

    *owners* is keyed ``(endpoint, slot_id)`` exactly like
    ``session._slot_owners``; *slots* uses the cache's own shape
    (``slot_id``, ``is_processing``, ``context_tokens``). *age* keeps the
    snapshot inside the 5 s freshness bound so the view is ``known``.
    """
    session_registry._slot_owners.clear()
    session_registry._slot_owners.update(owners)
    observability._last_slot_details_cache[:] = [dict(s) for s in slots]
    observability._last_slot_details_at = time.monotonic() - age


@pytest.fixture(autouse=True)
def _reset_slot_state():
    """Isolate the two documented residency sources between tests."""
    session_registry._slot_owners.clear()
    session_registry._slot_last_tenant.clear()
    observability._last_slot_details_cache[:] = []
    observability._last_slot_details_at = 0.0
    measured_prefill.reset_measured_prefill()
    yield
    session_registry._slot_owners.clear()
    session_registry._slot_last_tenant.clear()
    observability._last_slot_details_cache[:] = []
    observability._last_slot_details_at = 0.0
    measured_prefill.reset_measured_prefill()


@pytest.fixture
def server_config(tmp_path):
    """The live slot-bookkeeping gate: pool size + a save path."""
    return {
        "session_slot_pool_size": POOL_SIZE,
        "session_slot_save_path": str(tmp_path / "slots"),
    }


def _slot(slot_id: int, context_tokens: int | None, *, processing: bool = False) -> dict:
    return {
        "slot_id": slot_id,
        "is_processing": processing,
        "n_decoded": None,
        "context_tokens": context_tokens,
    }


def _decide(session_id: str, server_config: dict) -> tuple[bool, str | None]:
    """Run the shipped local admission ladder as the router does."""
    return provider._should_skip_local(
        MODEL,
        session_id,
        {"messages": []},
        COLD_THRESHOLD,
        estimated_tokens=ESTIMATED_TOKENS,
        resident_prefix_min_ratio=MIN_RATIO,
        endpoint=ENDPOINT,
        server_config=server_config,
    )


def _decision_message(caplog) -> str:
    """The one emitted ``routing_resident_prefix`` line (never a re-format)."""
    record = next(
        r for r in caplog.records if "routing_resident_prefix" in r.getMessage()
    )
    return record.getMessage()


def _fields(message: str) -> dict[str, str]:
    """``key=value`` tokens of a decision line, as the log parser sees them."""
    return dict(re.findall(r"\b([a-z_]+)=(\S+)", message))


def _parsed_event(caplog):
    """Parse the decision line with the operator's real report parser.

    The assertion is about the operator-visible contract (``proxy-usage-
    analysis`` consumes exactly these lines), not about the format string.
    """
    import sys
    from pathlib import Path

    scripts = (
        Path(__file__).resolve().parents[2]
        / ".pi/skills/proxy-usage-analysis/scripts"
    )
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import log_parser

    line = f"2026-12-10 11:00:00,000 - INFO - {_decision_message(caplog)}"
    event = log_parser.parse_log_line(line)
    assert event is not None, f"unparseable decision line: {line!r}"
    return event


# ---------------------------------------------------------------------------
# AC1 — the storm: both slots held by finished sessions, a third session sees
#        no slot at all (08:50:31 / the 11:00 hour)
# ---------------------------------------------------------------------------

def test_storm_registry_full_of_finished_sessions_reports_no_slot(
    caplog, server_config
):
    """Pin STORM_LINE_08_50_31 and FOREIGN_HOLDERS_11_00.

    Both registry slots are held by sessions whose requests have ended (the
    live snapshot reports them idle, ``occupants=0``), so each new session's
    admission must reproduce the measured storm: no slot candidate, no
    measurement, ``unavailable:no_slot``.
    """
    _install_pool(
        owners={
            (ENDPOINT, 0): SESSION_HELD_A,
            (ENDPOINT, 1): SESSION_HELD_B,
        },
        # The live snapshot says the pool is idle: the finished holders own
        # the registry slots but nothing is processing — registry ≠ reality.
        slots=[_slot(0, 0), _slot(1, 0)],
    )

    import logging

    rejected = []
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        for requester in REQUSTER_SESSIONS:
            caplog.clear()
            verdict = _decide(requester, server_config)
            rejected.append((requester, verdict, _decision_message(caplog)))

    # Every requester was refused with the measured-no-slot rung, i.e. the
    # storm is reproduced for the whole pool rather than for one sample.
    for requester, (skip, reason), message in rejected:
        assert (skip, reason) == (True, provider.SKIP_REASON_RESIDENT_PREFIX)
        fields = _fields(message)
        assert fields["residency_source"] == provider.RESIDENCY_SOURCE_NON_RESIDENT
        assert fields["measurement"] == provider.MEASUREMENT_UNAVAILABLE_NO_SLOT
        assert fields["slot_candidate"] == "none"
        assert fields["session"] == requester

    # The 08:50:31 line names the *other* session's ownership as the cause,
    # with no live tenant (`occupants=0`): the registry, not reality, is what
    # denies the pool.
    fields = _fields(rejected[0][2])
    assert fields["slot_owner_session"] in (SESSION_HELD_A, SESSION_HELD_B)
    assert fields["residency_cause"] == provider.RESIDENCY_CAUSE_FOREIGN_LEASE
    assert fields["occupants"] == "0"


def test_registry_reset_restores_a_slot_candidate(caplog, server_config):
    """Pin RESTART_LINE_14_08 (positive control for the storm).

    The 14:08 restart reset ``session._slot_owners`` and the very next decision
    carried ``slot_candidate=<n>`` again. Same idle snapshot, same request:
    clearing the registry is what restores the candidate, so the lingering
    entries — not a busy pool — are what denied it.
    """
    _install_pool(
        owners={(ENDPOINT, 0): SESSION_HELD_A, (ENDPOINT, 1): SESSION_HELD_B},
        slots=[_slot(0, 0), _slot(1, 0)],
    )

    import logging

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, _ = _decide(SESSION_HERDR, server_config)
    assert skip is True
    assert _fields(_decision_message(caplog))["slot_candidate"] == "none"

    caplog.clear()
    # The restart-equivalent reset the 14:08 line recorded.
    session_registry._slot_owners.clear()

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        _decide(SESSION_HERDR, server_config)

    fields = _fields(_decision_message(caplog))
    # The candidate is back (the 14:08 line's signal) and the rung now measures
    # this session's own slot instead of reporting ``no_slot``; whether that
    # slot is warm enough is a separate question (here it is empty, so the
    # refusal is honestly re-attributed as a measured zero rather than a
    # foreign lease).
    assert fields["slot_candidate"] == "0"
    assert fields["measurement"] == provider.MEASUREMENT_MEASURED
    assert fields["residency_cause"] == provider.RESIDENCY_CAUSE_MEASURED_ZERO
    assert fields["session"] == SESSION_HERDR


def test_storm_line_is_parseable_by_the_usage_report(caplog, server_config):
    """The reproduced storm line carries the report's closed vocabulary."""
    _install_pool(
        owners={(ENDPOINT, 0): SESSION_HELD_A, (ENDPOINT, 1): SESSION_HELD_B},
        slots=[_slot(0, 0), _slot(1, 0)],
    )

    import logging

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, _ = _decide(SESSION_HERDR, server_config)

    assert skip is True
    event = _parsed_event(caplog)
    assert event.decision == provider.SKIP_REASON_RESIDENT_PREFIX
    assert event.residency_source == provider.RESIDENCY_SOURCE_NON_RESIDENT
    assert event.measurement == provider.MEASUREMENT_UNAVAILABLE_NO_SLOT
    assert event.n_past_actual is None
    assert event.reuse_ratio is None


# ---------------------------------------------------------------------------
# AC2 — the post-restart zero: the session owns slot N, but the dispatch chose
#        another slot, so the owned slot measures 0 (14:11:03)
# ---------------------------------------------------------------------------

def test_owned_slot_with_zero_measurement_reports_measured_zero(
    caplog, server_config
):
    """Pin MEASURED_ZERO_LINE_14_11_03.

    The session owns slot 0 in the registry, yet the slot the dispatch actually
    filled is not that slot (llama-server chooses freely: ``kv_unified=false``,
    ``--parallel 2``), so the owned slot's measured prefix is 0. The refusal
    is a *measured* insufficiency — ``residency_cause=measured_zero`` — not a
    foreign lease, which is why the two mechanisms needed separate tests.
    """
    _install_pool(
        owners={(ENDPOINT, 0): SESSION_HELD_A},
        slots=[_slot(0, 0, processing=True), _slot(1, 130_000, processing=False)],
    )

    import logging

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = _decide(SESSION_HELD_A, server_config)

    assert (skip, reason) == (True, provider.SKIP_REASON_RESIDENT_PREFIX)
    fields = _fields(_decision_message(caplog))
    assert fields["residency_source"] == provider.RESIDENCY_SOURCE_MEASURED
    assert fields["measurement"] == provider.MEASUREMENT_MEASURED
    assert fields["n_past_actual"] == "0"
    assert fields["residency_cause"] == provider.RESIDENCY_CAUSE_MEASURED_ZERO
    assert fields["session"] == SESSION_HELD_A


# ---------------------------------------------------------------------------
# AC3 — the release-path leak: a release whose key form differs from the
#        acquisition's leaves the registry entry behind
# ---------------------------------------------------------------------------

def test_release_with_empty_endpoint_leaves_the_entry_behind():
    """AC3(a): acquire on the real endpoint, release on ``endpoint=""``.

    The end-of-turn seam (:func:`proxy.session._free_slot_assignment`) compares
    the release endpoint against the key's endpoint literally, so a release
    that does not carry the acquisition's endpoint finds no assignment at all
    and silently leaves it registered — a finished session still owning a slot.
    """
    candidate = session_registry.acquire_slot_candidate(
        SESSION_HELD_A, endpoint=ENDPOINT, pool_size=POOL_SIZE
    )
    assert candidate is not None and candidate.slot_id == 0
    assert session_registry._slot_owners == {(ENDPOINT, 0): SESSION_HELD_A}

    released = session_registry._free_slot_assignment(SESSION_HELD_A, endpoint="")

    assert released is False
    # The leak: the finished session is still the registered holder.
    assert session_registry._slot_owners == {(ENDPOINT, 0): SESSION_HELD_A}


def test_release_with_dispatch_record_key_leaves_the_entry_behind():
    """AC3(b): release a dispatch-lease key (``(endpoint, session)``) as the
    session id.

    The lease registry keys records by ``(endpoint, session_id)``; a release
    seam that hands that key straight to ``_free_slot_assignment`` compares a
    tuple with the registry's session-id *value* and matches nothing.
    """
    session_registry.acquire_slot_candidate(
        SESSION_HELD_A, endpoint=ENDPOINT, pool_size=POOL_SIZE
    )
    dispatch_key = router_helpers._dispatch_lease_key(ENDPOINT, SESSION_HELD_A)
    assert dispatch_key == (ENDPOINT, SESSION_HELD_A)

    released = session_registry._free_slot_assignment(dispatch_key)

    assert released is False
    assert session_registry._slot_owners == {(ENDPOINT, 0): SESSION_HELD_A}


def test_leaked_release_starves_the_next_session(caplog, server_config):
    """AC3 → AC1: two leaked releases leave the pool starvation-resident.

    This is the causal bridge between the two mechanisms: each end-of-turn
    release misses its entry, so both slots stay owned by finished sessions and
    the next session's admission reproduces the storm.
    """
    for session_id in (SESSION_HELD_A, SESSION_HELD_B):
        session_registry.acquire_slot_candidate(
            session_id, endpoint=ENDPOINT, pool_size=POOL_SIZE
        )
    # Both requests end; both releases use a key form the registry cannot match.
    for session_id in (SESSION_HELD_A, SESSION_HELD_B):
        assert (
            session_registry._free_slot_assignment(session_id, endpoint="")
            is False
        )
    assert len(session_registry._slot_owners) == POOL_SIZE

    # The live pool is idle again (occupants=0), exactly as in the evidence.
    observability._last_slot_details_cache[:] = [_slot(0, 0), _slot(1, 0)]
    observability._last_slot_details_at = time.monotonic() - 0.5

    import logging

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, _ = _decide(SESSION_HERDR, server_config)

    fields = _fields(_decision_message(caplog))
    assert skip is True
    assert fields["measurement"] == provider.MEASUREMENT_UNAVAILABLE_NO_SLOT
    assert fields["slot_candidate"] == "none"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "The ownership leak is still open on the shipped code: this asserts "
        "the post-fix contract. LP-0MXHNBSR0001E88G closes the leak and must "
        "drop this marker (a strict XPASS is the signal)."
    ),
)
def test_end_of_turn_release_frees_the_slot_for_every_key_form(
    caplog, server_config
):
    """AC3 (red half): every end-of-turn release form frees the entry.

    Before the fix this fails — the assertion parent AC3 names: the leak
    assertion (the entry is gone) does not hold. After
    LP-0MXHNBSR0001E88G lands it passes, and the owner of that child removes
    the ``xfail`` marker.
    """
    for session_id in (SESSION_HELD_A, SESSION_HELD_B):
        session_registry.acquire_slot_candidate(
            session_id, endpoint=ENDPOINT, pool_size=POOL_SIZE
        )

    assert session_registry._free_slot_assignment(SESSION_HELD_A, endpoint="") is True
    assert (
        session_registry._free_slot_assignment(
            router_helpers._dispatch_lease_key(ENDPOINT, SESSION_HELD_B)
        )
        is True
    )
    assert session_registry._slot_owners == {}

    # With the pool genuinely free the next admission gets a candidate again —
    # the 14:08 restart line's ``slot_candidate=<n>``.
    import logging

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        _decide(SESSION_HERDR, server_config)
    assert _fields(_decision_message(caplog))["slot_candidate"] != "none"
