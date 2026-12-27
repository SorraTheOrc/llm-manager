"""Slot-ownership lifecycle: release coverage, liveness and starvation.

This module began (LP-0MXHNARJP007XGV5) as the tracer-bullet **red harness**
that reproduced, hermetically and from the real 2026-12-10 evidence of parent
LP-0MXHML0OJ0045WL6, the two mechanisms that took resident admission to zero.
LP-0MXHNBSR0001E88G closes them and **inverts** the assertions accordingly:
the leak tests now prove the release frees the entry, the storm tests prove a
stale binding is reaped instead of starving the pool, and the one strict
``xfail`` (the post-fix release contract) is unmarked.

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

* ``RESTART_LINE_14_08`` — the 14:08 *log rotation* (adjudicated as a rotation
  by LP-0MXHNBAPZ002Y9HP, not a restart) whose first decision is a denial
  again, followed by 607 more in the same hour::

      slot_candidate=none

* ``MEASURED_ZERO_LINE_14_11_03`` — 14:11:03, a session that owns its slot
  measures nothing because the dispatch was served by a slot it does not own
  (``kv_unified=false``, ``--parallel 2``)::

      residency_source=measured measurement=measured n_past_actual=0 ...
      residency_cause=measured_zero

The quoted id prefixes are truncated in the evidence, so they are used here
**verbatim** (ellipsis included) rather than replaced by a plausible-looking
invented id. A fixture is a transcription of the evidence, not a shape someone
thought a line should have.

## What each test now pins

* **AC1 — release coverage.** ``test_every_terminal_path_releases_the_slot_registry``
  drives every release path of the audited matrix
  (``test_local_active_queries_release_matrix``) with a real registry binding
  acquired alongside the dispatch lease, and asserts
  ``session._slot_owners`` is empty once the request ends. The refused-admission
  and exception paths are pinned directly below it.
* **AC2 — key-form agreement.** ``test_release_form_frees_the_binding_for_every_acquisition_form``
  is the table-driven matrix (acquire URL/empty × release URL/empty/``local``/
  unnamed × session-id/dispatch-key identity). Every cell fails before the fix
  where the forms disagree.
* **AC3 — liveness.** ``test_idle_holder_is_reaped_after_the_ttl`` and its
  neighbours: an idle binding older than ``server.slot_owner_ttl_s`` is reaped
  with a ``slot_owner_reaped`` line (session, slot, held-for seconds), a live
  dispatch record is never reaped, and the reap never raises.
* **AC4 — attributable starvation.** ``test_pool_exhaustion_is_logged_once_per_pool_state_change``
  pins one ``slot_pool_exhausted`` line per pool-state change, with holder
  names and ages, and the report parser counts it.
* **AC5 — self-healing pool.** ``test_starved_pool_recovers_after_the_ttl_without_a_restart``
  proves the pool does **not** recover before the TTL and does recover after
  it, with no process restart and no registry reset.
* ``test_owned_slot_with_zero_measurement_reports_measured_zero`` stays as the
  H3 pin for LP-0MXHNBJYD008YTRO (the served slot is still not the owned one).

Sources of truth stubbed (the same two the admission rung documents): the
in-process ownership registry (``session._slot_owners``) and the cached
``/slots`` snapshot (``observability._last_slot_details_cache`` +
``_last_slot_details_at``). No HTTP, no sleeps: every cell is a pure call.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from pathlib import Path

import proxy.measured_prefill as measured_prefill
import proxy.observability as observability
import proxy.provider as provider
import proxy.router_helpers as router_helpers
import proxy.session as session_registry
import pytest

#: The local llama-server endpoint the live geometry serves (``config.yaml``
#: documents this host for the local provider).
ENDPOINT = "http://192.168.0.199:8080"
#: A second local backend, so the per-endpoint key forms are exercised.
OTHER_ENDPOINT = "http://192.168.0.200:8080"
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
#: The shipped idle-holder TTL (``server.slot_owner_ttl_s``).
TTL_S = 900.0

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
    bind_age: float = 0.5,
) -> None:
    """Install the ownership registry and the cached ``/slots`` snapshot.

    *owners* is keyed ``(endpoint, slot_id)`` exactly like
    ``session._slot_owners``; *slots* uses the cache's own shape
    (``slot_id``, ``is_processing``, ``context_tokens``). *age* keeps the
    snapshot inside the 5 s freshness bound so the view is ``known``, and
    *bind_age* is how long each binding has been held — the input the
    idle-holder reaper judges (>= the TTL models the 2026-12-10 leak; a fresh
    age models a pool that is genuinely held right now).
    """
    session_registry._slot_owners.clear()
    session_registry._slot_owners.update(owners)
    session_registry._slot_bound_at.clear()
    now = time.monotonic()
    for key in owners:
        session_registry._slot_bound_at[key] = now - bind_age
    session_registry._slot_pool_exhausted_state.clear()
    observability._last_slot_details_cache[:] = [dict(s) for s in slots]
    observability._last_slot_details_at = time.monotonic() - age


@pytest.fixture(autouse=True)
def _reset_slot_state():
    """Isolate every residency source between tests."""
    def _clear() -> None:
        session_registry._slot_owners.clear()
        session_registry._slot_bound_at.clear()
        session_registry._slot_last_tenant.clear()
        session_registry._slot_pool_exhausted_state.clear()
        observability._last_slot_details_cache[:] = []
        observability._last_slot_details_at = 0.0
        measured_prefill.reset_measured_prefill()

    _clear()
    yield
    _clear()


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
        # LP-0MXUAJQS60060IO4: the residency ladder measures the cached
        # prefix; the fixtures supply the same value as the resident prefix.
        "cached_prefix_tokens": context_tokens,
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


def _messages(caplog, needle: str) -> list[str]:
    """Every captured line containing *needle* (formatted as the log sees it)."""
    return [r.getMessage() for r in caplog.records if needle in r.getMessage()]


def _parsed_event(caplog, needle: str = "routing_resident_prefix"):
    """Parse the captured line with the operator's real report parser.

    The assertion is about the operator-visible contract (``proxy-usage-
    analysis`` consumes exactly these lines), not about the format string.
    """
    msg = next(r.getMessage() for r in caplog.records if needle in r.getMessage())
    return _parse_log_line(msg)


def _parse_log_line(message: str):
    import sys

    scripts = (
        Path(__file__).resolve().parents[2]
        / ".pi/skills/proxy-usage-analysis/scripts"
    )
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import log_parser

    line = f"2026-12-10 11:00:00,000 - INFO - {message}"
    event = log_parser.parse_log_line(line)
    assert event is not None, f"unparseable line: {line!r}"
    return event


# ---------------------------------------------------------------------------
# AC1/AC5 — the storm: both slots bound by finished sessions, a third session
#           refused until the idle-holder TTL reaps the stale bindings
# ---------------------------------------------------------------------------

def test_finished_holders_are_reaped_so_the_pool_serves_again(caplog, server_config):
    """Invert STORM_LINE_08_50_31 and FOREIGN_HOLDERS_11_00.

    Both registry slots are held by sessions whose requests ended hours ago
    (the live snapshot reports them idle, ``occupants=0``). Before this item
    each new admission reproduced the measured storm: no candidate,
    ``unavailable:no_slot``, forever. Now the stale bindings are reaped on the
    admission path and the requester gets a candidate of its own.
    """
    _install_pool(
        owners={
            (ENDPOINT, 0): SESSION_HELD_A,
            (ENDPOINT, 1): SESSION_HELD_B,
        },
        # The live snapshot says the pool is idle: the finished holders own
        # the registry slots but nothing is processing — registry ≠ reality.
        slots=[_slot(0, 0), _slot(1, 0)],
        # The evidence window: the bindings outlived their dispatches by hours.
        bind_age=2 * 60 * 60,
    )

    reaped: list[str] = []
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        for requester in REQUSTER_SESSIONS:
            caplog.clear()
            _decide(requester, server_config)
            message = _decision_message(caplog)
            reaped.extend(_messages(caplog, "slot_owner_reaped"))
            # The 08:50:31 denial is gone: the requester now owns a candidate
            # instead of being refused on another session's stale binding.
            fields = _fields(message)
            assert fields["session"] == requester
            assert fields["slot_candidate"] != "none"
            assert fields["measurement"] == provider.MEASUREMENT_MEASURED
            # A refused (measured-zero) admission hands its candidate back, so
            # the next requester starts from the same empty registry.
            assert session_registry._slot_owners == {}

    # Each finished holder was reaped with its own attributable line, naming
    # the session, the slot and the age that made it stale.
    for session_id, slot_id in (
        (SESSION_HELD_A, 0),
        (SESSION_HELD_B, 1),
    ):
        line = next(
            (text for text in reaped if f"session={session_id}" in text), None
        )
        assert line is not None, f"{session_id} was not reaped: {reaped}"
        assert f"slot={slot_id}" in line
        held = float(re.search(r"held_s=([\d.]+)", line).group(1))
        assert held >= TTL_S


def test_starved_pool_recovers_after_the_ttl_without_a_restart(
    caplog, server_config
):
    """AC5: no recovery before the TTL; recovery after it, with no restart.

    The 14:08 log boundary was a rotation, not a restart (LP-0MXHNBAPZ002Y9HP),
    so the fix may not rely on a process reset: the pool must heal itself. A
    binding younger than the TTL is honoured (a live-but-idle session must not
    be robbed of its warm prefix); once it ages past the TTL with no dispatch
    record it is reaped on the next admission.
    """
    _install_pool(
        owners={(ENDPOINT, 0): SESSION_HELD_A, (ENDPOINT, 1): SESSION_HELD_B},
        slots=[_slot(0, 0), _slot(1, 0)],
        # Just inside the TTL: the holders may still be live.
        bind_age=TTL_S - 30.0,
    )

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        _decide(SESSION_HERDR, server_config)
    fields = _fields(_decision_message(caplog))
    assert fields["measurement"] == provider.MEASUREMENT_UNAVAILABLE_NO_SLOT
    assert fields["slot_candidate"] == "none"
    assert session_registry._slot_owners == {
        (ENDPOINT, 0): SESSION_HELD_A,
        (ENDPOINT, 1): SESSION_HELD_B,
    }

    caplog.clear()
    # Time passes with no dispatch: the bindings age past the TTL. No restart,
    # no registry reset — only the clock.
    now = time.monotonic()
    for key in list(session_registry._slot_bound_at):
        session_registry._slot_bound_at[key] = now - TTL_S - 1.0

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        _decide(SESSION_HERDR, server_config)

    fields = _fields(_decision_message(caplog))
    # The candidate is back and the rung now measures this session's own slot
    # instead of reporting ``no_slot``; the slot is empty, so the refusal is
    # honestly re-attributed as a measured zero rather than a foreign lease.
    assert fields["slot_candidate"] == "0"
    assert fields["measurement"] == provider.MEASUREMENT_MEASURED
    assert fields["residency_cause"] == provider.RESIDENCY_CAUSE_MEASURED_ZERO


def test_storm_line_is_parseable_by_the_usage_report(caplog, server_config):
    """A genuinely-held pool still produces a parseable refusal line.

    The holders here are inside the TTL, so the refusal is real rather than
    stale. The reproduced line carries the report's closed vocabulary, which is
    what makes a *current* starvation window countable.
    """
    _install_pool(
        owners={(ENDPOINT, 0): SESSION_HELD_A, (ENDPOINT, 1): SESSION_HELD_B},
        slots=[_slot(0, 0), _slot(1, 0)],
        bind_age=10.0,
    )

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
# AC2 — H3 pin (unchanged, owned by LP-0MXHNBJYD008YTRO): the session owns slot
#        N, but the dispatch chose another slot, so the owned slot measures 0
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
        bind_age=10.0,
    )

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
# AC2 — key-form agreement: the end-of-turn release frees the binding for
#        every acquisition/release form the shipped call sites use
# ---------------------------------------------------------------------------

def _acquire(session_id: str, endpoint: str | None) -> None:
    candidate = session_registry.acquire_slot_candidate(
        session_id, endpoint=endpoint, pool_size=POOL_SIZE
    )
    assert candidate is not None, "the harness must acquire a real candidate"


def _release(
    session_id: str, endpoint: str | None, identity_form: str
) -> bool:
    if identity_form == "session":
        return session_registry._free_slot_assignment(session_id, endpoint=endpoint)
    assert identity_form == "dispatch_key"
    return session_registry._free_slot_assignment(
        router_helpers._dispatch_lease_key(endpoint, session_id)
    )


@pytest.mark.parametrize("acquire_endpoint", [ENDPOINT, ""])
@pytest.mark.parametrize("release_endpoint", [ENDPOINT, "", "local", None])
@pytest.mark.parametrize("identity_form", ["session", "dispatch_key"])
def test_release_form_frees_the_binding_for_every_acquisition_form(
    acquire_endpoint, release_endpoint, identity_form
):
    """The end-of-turn release always frees, whatever form each side uses.

    Before LP-0MXHNBSR0001E88G the seam compared the release endpoint against
    the key's endpoint literally (``_free_slot_assignment``), so a release
    carrying ``""``/``"local"`` for a URL-keyed binding — or a dispatch-lease
    key tuple in place of the session id — matched nothing and left a finished
    session registered as the slot's holder. Each cell here is one of those
    combinations, and the assertion is the post-fix contract: the binding is
    gone and the release reports it released the assignment.
    """
    _acquire(SESSION_HELD_A, acquire_endpoint)
    assert len(session_registry._slot_owners) == 1

    released = _release(SESSION_HELD_A, release_endpoint, identity_form)

    assert released is True, (
        f"acquire endpoint={acquire_endpoint!r}, release "
        f"endpoint={release_endpoint!r} via {identity_form} left the binding "
        f"behind: {session_registry._slot_owners}"
    )
    assert session_registry._slot_owners == {}
    assert session_registry._slot_bound_at == {}


def test_end_of_turn_release_is_idempotent_for_every_key_form():
    """A second release of the same binding is a no-op, never a double-free."""
    _acquire(SESSION_HELD_A, ENDPOINT)
    assert session_registry._free_slot_assignment(SESSION_HELD_A, endpoint="") is True
    assert session_registry._free_slot_assignment(SESSION_HELD_A, endpoint="") is False
    assert (
        session_registry._free_slot_assignment(
            router_helpers._dispatch_lease_key(ENDPOINT, SESSION_HELD_A)
        )
        is False
    )


def test_release_never_frees_a_live_dispatch_on_another_endpoint(monkeypatch):
    """A cross-form release must not rob a dispatch that is still in flight.

    The empty/``local`` endpoint form is deliberately forgiving (it falls back
    to the session's binding on the backend the admission named), but a live
    dispatch record is a hard stop: freeing it early would hand the slot to a
    second session while the GPU is still working for the first.
    """
    _acquire(SESSION_HELD_A, ENDPOINT)
    now = time.monotonic()
    records = {
        (ENDPOINT, SESSION_HELD_A): {"active": True, "expires_at": now + 60.0}
    }
    monkeypatch.setattr(
        session_registry, "_server_dispatch_records", lambda: records
    )
    assert (
        session_registry._free_slot_assignment(SESSION_HELD_A, endpoint="") is False
    )
    assert session_registry._slot_owners == {(ENDPOINT, 0): SESSION_HELD_A}


def test_leaked_release_no_longer_starves_the_next_session(caplog, server_config):
    """AC2 → AC1: the causal bridge, now closed.

    This was the storm's combustion path: both requests ended, both releases
    used a key form the registry could not match, and the next session was
    refused with ``unavailable:no_slot``. With the forms normalised the two
    releases free the pool and the next admission gets a candidate.
    """
    for session_id in (SESSION_HELD_A, SESSION_HELD_B):
        _acquire(session_id, ENDPOINT)
    for session_id in (SESSION_HELD_A, SESSION_HELD_B):
        assert (
            session_registry._free_slot_assignment(session_id, endpoint="") is True
        )
    assert session_registry._slot_owners == {}

    # The live pool is idle again (occupants=0), exactly as in the evidence.
    observability._last_slot_details_cache[:] = [_slot(0, 0), _slot(1, 0)]
    observability._last_slot_details_at = time.monotonic() - 0.5

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        _decide(SESSION_HERDR, server_config)

    fields = _fields(_decision_message(caplog))
    assert fields["measurement"] == provider.MEASUREMENT_MEASURED
    assert fields["slot_candidate"] != "none"


# ---------------------------------------------------------------------------
# AC1 — terminal paths: refusal and exception release the candidate
# ---------------------------------------------------------------------------

def test_refused_admission_releases_the_registry(caplog, server_config):
    """A refusal hands the candidate back (no occupancy from a refusal)."""
    _install_pool(
        owners={(ENDPOINT, 0): SESSION_HERDR},
        slots=[_slot(0, 0)],
        bind_age=10.0,
    )
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = _decide(SESSION_HERDR, server_config)
    assert (skip, reason) == (True, provider.SKIP_REASON_RESIDENT_PREFIX)
    assert session_registry._slot_owners == {}
    assert session_registry._slot_bound_at == {}


def test_exception_during_the_verdict_releases_the_candidate(monkeypatch, server_config):
    """An exception inside the decision never leaves the candidate behind."""
    def _boom(*args, **kwargs):
        raise RuntimeError("verdict blew up")

    monkeypatch.setattr(provider, "_should_skip_local_verdict", _boom)
    with pytest.raises(RuntimeError):
        provider._should_skip_local(
            MODEL,
            SESSION_HERDR,
            {"messages": []},
            COLD_THRESHOLD,
            estimated_tokens=ESTIMATED_TOKENS,
            resident_prefix_min_ratio=MIN_RATIO,
            endpoint=ENDPOINT,
            server_config=server_config,
        )
    assert session_registry._slot_owners == {}
    assert session_registry._slot_bound_at == {}


def test_every_terminal_path_releases_the_slot_registry(monkeypatch):
    """AC1: every audited release path empties the ownership registry.

    The audited matrix (``test_local_active_queries_release_matrix``) drives
    each path the AC2 audit enumerated — normal/streamed completion, both
    client-disconnect windows, abandonment, eviction, orphan/terminal reap,
    watchdog, tenancy timeout, single-flight duplicates and the generic
    exception path. Each row's dispatch acquisition is mirrored into the slot
    registry exactly as the admission path does (a real candidate before the
    dispatch lease), and the row must leave no binding behind.
    """
    release_matrix = pytest.importorskip(
        "test_local_active_queries_release_matrix"
    )
    pytest.importorskip("test_local_active_queries_invariant")
    real_acquire = release_matrix._acquire

    async def _drive(row):
        ctx = await release_matrix._context(monkeypatch, f"slot-{row.id}")
        session_registry._slot_owners.clear()
        session_registry._slot_bound_at.clear()

        async def acquire_and_bind(
            ctx_, *, endpoint=None, max_local=4, session=None, request=None
        ):
            count = await real_acquire(
                ctx_,
                endpoint=endpoint,
                max_local=max_local,
                session=session,
                request=request,
            )
            lease_session = session if session is not None else ctx_.session
            lease_endpoint = endpoint if endpoint is not None else ctx_.endpoint
            candidate = session_registry.acquire_slot_candidate(
                lease_session, endpoint=lease_endpoint, pool_size=POOL_SIZE
            )
            assert candidate is not None, (
                "the admission path must have acquired a candidate before the "
                f"dispatch lease ({row.id})"
            )
            return count

        monkeypatch.setattr(release_matrix, "_acquire", acquire_and_bind)
        try:
            await row.drive(ctx)
        finally:
            monkeypatch.setattr(release_matrix, "_acquire", real_acquire)
        return ctx

    async def _run() -> None:
        failures = []
        for row in release_matrix.MATRIX:
            await _drive(row)
            if session_registry._slot_owners:
                failures.append((row.id, dict(session_registry._slot_owners)))
            session_registry._slot_owners.clear()
            session_registry._slot_bound_at.clear()
            session_registry._slot_pool_exhausted_state.clear()
        assert not failures, (
            "a terminal path left a slot binding behind: " + repr(failures)
        )

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# AC3 — holder liveness: an idle binding is reaped after the TTL, a live one
#        never is
# ---------------------------------------------------------------------------

def _age_binding(key: tuple, seconds: float) -> None:
    session_registry._slot_bound_at[key] = time.monotonic() - seconds - 1.0


def test_idle_holder_is_reaped_after_the_ttl(caplog):
    """AC3: an idle binding past the TTL is released and logged."""
    _acquire(SESSION_HELD_A, ENDPOINT)
    _age_binding((ENDPOINT, 0), TTL_S)

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        reaped = session_registry.reap_idle_slot_owners({}, records={})

    assert len(reaped) == 1
    entry = reaped[0]
    assert entry["session_id"] == SESSION_HELD_A
    assert entry["slot_id"] == 0
    assert entry["endpoint"] == ENDPOINT
    assert entry["held_s"] >= TTL_S
    assert session_registry._slot_owners == {}
    assert session_registry._slot_bound_at == {}

    line = _messages(caplog, "slot_owner_reaped")
    assert len(line) == 1
    assert f"session={SESSION_HELD_A}" in line[0]
    assert "slot=0" in line[0]
    assert f"endpoint={ENDPOINT}" in line[0]
    assert re.search(r"held_s=[\d.]+", line[0])


def test_binding_inside_the_ttl_is_never_reaped():
    """A binding younger than the TTL is honoured (a live-but-idle tenant)."""
    _acquire(SESSION_HELD_A, ENDPOINT)
    _age_binding((ENDPOINT, 0), TTL_S - 60.0)

    assert session_registry.reap_idle_slot_owners({}, records={}) == []
    assert session_registry._slot_owners == {(ENDPOINT, 0): SESSION_HELD_A}


@pytest.mark.parametrize("record_kind", ["active", "post-stream-cooldown"])
def test_live_dispatch_record_is_never_reaped(record_kind):
    """AC3: a session with a live dispatch record is never reaped."""
    _acquire(SESSION_HELD_A, ENDPOINT)
    _age_binding((ENDPOINT, 0), TTL_S * 4)
    # The cooldown timestamp is built *now*, not at collection time: a
    # collection-time value goes stale during a long full-suite run and turns
    # a live record into an expired one (the exact bug this parametrisation
    # must not reintroduce).
    if record_kind == "active":
        record = {"active": True, "expires_at": 0.0}
    else:
        record = {"active": False, "expires_at": time.monotonic() + 60.0}

    assert (
        session_registry.reap_idle_slot_owners(
            {}, records={(ENDPOINT, SESSION_HELD_A): record}
        )
        == []
    )
    assert session_registry._slot_owners == {(ENDPOINT, 0): SESSION_HELD_A}


def test_live_record_on_another_endpoint_still_protects_the_holder():
    """Liveness is per session, not per registry key."""
    _acquire(SESSION_HELD_A, "")
    _age_binding(("", 0), TTL_S * 4)

    now = time.monotonic()
    assert (
        session_registry.reap_idle_slot_owners(
            {},
            records={
                (OTHER_ENDPOINT, SESSION_HELD_A): {
                    "active": True,
                    "expires_at": now + 60.0,
                }
            },
        )
        == []
    )
    assert session_registry._slot_owners == {("", 0): SESSION_HELD_A}


def test_untimed_binding_is_adopted_not_reaped():
    """An unknown age is adopted, never read as a very old one."""
    _acquire(SESSION_HELD_A, ENDPOINT)
    session_registry._slot_bound_at.clear()

    assert session_registry.reap_idle_slot_owners({}, records={}) == []
    assert (ENDPOINT, 0) in session_registry._slot_bound_at


@pytest.mark.parametrize("bad_records", [{"x": object()}, {"x": {"expires_at": "nope"}}])
def test_reap_is_fail_open(bad_records):
    """AC6: the reap never raises on the admission path."""
    _acquire(SESSION_HELD_A, ENDPOINT)
    _age_binding((ENDPOINT, 0), TTL_S * 4)
    # Fail-open: an unreadable record is not live, so a genuinely stale
    # binding still heals instead of reproducing the starvation.
    assert len(session_registry.reap_idle_slot_owners({}, records=bad_records)) == 1
    assert session_registry._slot_owners == {}


def test_reap_swallows_a_raising_registry(monkeypatch):
    """A broken registry read degrades to "nothing reaped", never an error."""
    def _boom(*args, **kwargs):
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(session_registry, "_release_slot_locked", _boom)
    _acquire(SESSION_HELD_A, ENDPOINT)
    _age_binding((ENDPOINT, 0), TTL_S * 4)
    assert session_registry.reap_idle_slot_owners({}, records={}) == []


@pytest.mark.parametrize(
    "config,expected",
    [
        (None, TTL_S),
        ({}, TTL_S),
        ({"slot_owner_ttl_s": 30}, 30.0),
        ({"slot_owner_ttl_s": "45.5"}, 45.5),
        ({"slot_owner_ttl_s": 0}, 0.0),
        ({"slot_owner_ttl_s": -1}, 0.0),
        ({"slot_owner_ttl_s": "not-a-number"}, TTL_S),
    ],
)
def test_slot_owner_ttl_seconds_reads_the_config(config, expected):
    assert session_registry.slot_owner_ttl_seconds(config) == expected


def test_non_positive_ttl_disables_the_reaper():
    """The documented operator opt-out."""
    _acquire(SESSION_HELD_A, ENDPOINT)
    _age_binding((ENDPOINT, 0), TTL_S * 10)
    assert (
        session_registry.reap_idle_slot_owners({"slot_owner_ttl_s": 0}, records={})
        == []
    )
    assert session_registry._slot_owners == {(ENDPOINT, 0): SESSION_HELD_A}


# ---------------------------------------------------------------------------
# AC4 — registry exhaustion is logged once per pool-state change
# ---------------------------------------------------------------------------

def test_pool_exhaustion_is_logged_once_per_pool_state_change(caplog):
    """One ``slot_pool_exhausted`` line per onset/change, with names and ages."""
    _install_pool(
        owners={(ENDPOINT, 0): SESSION_HELD_A, (ENDPOINT, 1): SESSION_HELD_B},
        slots=[_slot(0, 0), _slot(1, 0)],
        bind_age=120.0,
    )

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        # Repeated denials against the same holder set: one line, not three.
        for requester in ("requester-1", "requester-2", "requester-3"):
            assert (
                session_registry.acquire_slot_candidate(
                    requester, endpoint=ENDPOINT, pool_size=POOL_SIZE
                )
                is None
            )
        lines = _messages(caplog, "slot_pool_exhausted")

    assert len(lines) == 1
    line = lines[0]
    assert "pool_size=2" in line
    assert "holder_count=2" in line
    assert f"{SESSION_HELD_A}@slot0:" in line
    assert f"{SESSION_HELD_B}@slot1:" in line
    assert f"endpoint={ENDPOINT}" in line
    ages = [float(a) for a in re.findall(r"@slot\d+:([\d.]+)s", line)]
    assert ages and min(ages) >= 120.0

    # A change of hands is a new pool state: the pool is released and rebound
    # to different sessions, then exhausted again.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        assert session_registry._free_slot_assignment(
            SESSION_HELD_A, endpoint=ENDPOINT
        )
        _acquire("new-holder-a", ENDPOINT)
        assert (
            session_registry.acquire_slot_candidate(
                "requester-4", endpoint=ENDPOINT, pool_size=POOL_SIZE
            )
            is None
        )
        lines = _messages(caplog, "slot_pool_exhausted")

    assert len(lines) == 1, (
        "freeing a slot and rebinding it is a new pool state: the next "
        f"exhaustion must be logged exactly once: {lines}"
    )
    assert "new-holder-a@slot0:" in lines[-1]


def test_pool_exhaustion_line_is_countable_in_the_usage_report(caplog):
    """AC4: the report parser counts the line and keeps its holder detail."""
    _install_pool(
        owners={(ENDPOINT, 0): SESSION_HELD_A, (ENDPOINT, 1): SESSION_HELD_B},
        slots=[_slot(0, 0), _slot(1, 0)],
        bind_age=60.0,
    )
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        session_registry.acquire_slot_candidate(
            "requester", endpoint=ENDPOINT, pool_size=POOL_SIZE
        )
    message = _messages(caplog, "slot_pool_exhausted")[0]

    event = _parse_log_line(message)
    assert event.kind == "slot_pool_exhausted"
    assert event.endpoint == ENDPOINT
    assert event.pool_size == POOL_SIZE
    assert event.holder_count == 2
    assert SESSION_HELD_A in event.holders
    assert SESSION_HELD_B in event.holders
    # The report-side counting (aggregation + ``--json`` keys) is pinned by
    # ``.pi/skills/proxy-usage-analysis/tests/test_slot_pool_exhaustion_report.py``
    # (the analysis suite owns the report pipeline).
