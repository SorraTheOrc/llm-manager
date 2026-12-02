"""Per-release-path ``local_active_queries`` regression matrix.

Red-first matrix for parent LP-0MVWF78QK0060TZH **AC3**: for every path the
AC2 audit enumerated as ending a local request, a driven release must return
``local_active_queries`` to its pre-request value **within the request's own
lifecycle** — never merely "eventually", via the self-healing clamp
(``_recover_stuck_local_active_queries``).

Why a matrix and not one test
-----------------------------

The counter has exactly two increment sites and one decrement owner
(``_decrement_local_active_queries``, called only from
``router._cleanup_after_request``), so "exactly once" is a property of the
*pair* (one increment per acquisition × one cleanup per request). A single
end-to-end test cannot show that: a fix that trades one leak for a double
decrement would still pass. Each AC2-audit row therefore gets its own driven
release, so the matrix both pins the defects and guards the paths that are
already correct against a double decrement.

Rows are named by their AC2-audit table number (comment
``LP-C0MW31NHW8004PADI`` on the parent) so a verdict can be traced straight
back to the audit.

Exactly-once encoding
---------------------

The rows the audit verdicts **missing**/leaking were pinned red with
``xfail(strict=True)`` (the repository's red-first convention, see
``test_abandoned_local_dispatch.py``) so this test-only item could land with a
green suite while the assertions stayed executable. Implementation child
LP-0MVYWLBV70018ZZB removed the markers as it fixed each path; ``strict``
guaranteed a marker could not be forgotten, and every row now runs unmarked.
Rows the audit verdicts *exactly once* (or *no decrement by design*) passed
both before and after the fix, so the matrix still catches a regression that
trades one leak for a double decrement.

Acceptance-criterion map
------------------------

- **AC1 — per-path regression matrix.**
  ``test_release_path_returns_counter_to_pre_request_value`` is parameterised
  over every release path in the AC2 table: normal completion (buffered and
  streaming share ``_cleanup_after_request``), pre-first-byte
  ``client_disconnect``, post-first-byte ``disconnect``, measured-cache-deficit
  abort, prefill deadline, no-progress watchdog, orphan cleanup,
  tenancy-lease/idle-timeout reclaim, slot-assignment free, eviction after
  acceptance and the generic exception path — plus the audit's defective rows
  (streaming single-flight duplicate/rejected, reaper cancellation with no
  disconnect verdict, cross-endpoint completion release, same-session
  re-acquisition, session eviction).
- **AC2 — the deficit-abort and eviction rows are present explicitly.**
  ``row-6-measured-cache-deficit-abort`` and
  ``row-8-eviction-after-acceptance`` (38 % / 36 % of the ante-nascent
  population) each assert the counter is not left elevated.
- **AC3 — RED on the pre-fix tree for the leaking rows.**
  ``row-4``, ``row-13``, ``row-16``, ``row-17``, ``row-19`` and ``row-20``
  carried the ``xfail(strict=True)`` marker and failed on ``dev`` before
  LP-0MVYWLBV70018ZZB; the non-leaking rows passed, which is what makes the
  matrix a check on the AC2 table's verdicts rather than a restatement of them.
  All six now pass and are unmarked, and
  ``test_double_release_of_one_lease_keeps_the_counter_at_zero`` /
  ``test_eviction_does_not_release_another_sessions_credit`` pin the AC2
  idempotence property that makes that possible.
- **AC4 — hermetic.** No network, no llama-server: the router-level rows reuse
  the in-process fake-upstream harness of
  ``test_local_active_queries_invariant.py`` and the helper-level rows drive
  the real release helpers against the real ``proxy.server`` state, with
  ``_query_slot_processing`` stubbed (no ``/slots`` probe). Interleaving is
  barrier-driven, not timed: the single-flight queue step waits on the
  coordinator's waiter counter under a bounded deadline rather than sleeping
  for a fixed interval.

Live-lease exactly-once matrix (LP-0MX6OTUL0008528M, parent LP-0MX6NKOX0009YKU8)
------------------------------------------------------------------------------

The ``local_active_queries`` rows above pin the counter; the sibling gauge
(``proxy.lease_hosts``) needs the same per-path treatment. For every release
path one acquisition must produce **exactly one** ``observe_release`` — a
missing close leaves ``live_local_leases`` cumulative (the measured 1500-live
leak), and a double close makes ``leases_closed`` outrun ``leases_opened``.
``test_release_path_closes_exactly_one_lease_per_acquisition`` therefore spies
on ``lease_hosts.observe_start`` / ``observe_release`` and asserts both the call
counts and the published counters per path.

Two paths are pinned ``xfail(strict=True)`` because they are defective on the
pre-fix tree, and the sibling fix item
(``Fix: close each lease exactly once at record retirement``) removes the
markers in the commit that makes them pass:

* ``completion`` — the measured leak: one acquisition, zero closes, so
  ``live_local_leases`` becomes cumulative.
* ``session-eviction`` — the opposite failure: the eviction path closes the
  record through ``_release_local_dispatch`` and then closes it again through
  its own ``_note_local_dispatch_release`` loop, so one acquisition reports two
  closes (``leases_closed`` > ``leases_opened``).

The remaining paths pass before and after the fix, so the matrix also catches a
fix that turns one leak into a double close on a path that was already correct.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock

import proxy.router as router
import proxy.router_helpers as helpers
import proxy.server as server
import proxy.session as session_mod
import pytest

# The router-level harness (fake upstreams, request stand-in, server install and
# the monkeypatch set that keeps a streaming local dispatch in-process) is
# shared with the AC4 contention-invariant test rather than copied: a second,
# drifting copy of that 400-line harness is exactly the duplication the test
# guidelines forbid. Both modules are collected from ``proxy/tests``, so this
# import resolves to the same module object pytest uses.
from test_local_active_queries_invariant import (
    _DONE,
    _FINISH_CHUNK,
    _BlockingUpstream,
    _drive,
    _install_server,
    _PacedUpstream,
    _patch_router,
    _Request,
    _wait,
    _warning_lines,
)

from proxy import prefill_eta

#: The implementation child that turned the pinned (red) rows green.
IMPLEMENTATION_ITEM = "LP-0MVYWLBV70018ZZB"

MODEL = "Qwen3"

#: Two distinct local endpoints: the per-endpoint record keys the
#: cross-endpoint completion row needs (LP-0MRPILSMW004T4H8).
ENDPOINT_A = "http://127.0.0.1:8091"
ENDPOINT_B = "http://127.0.0.1:8092"

#: What the counter reads before a request takes its dispatch. Every row
#: acquires at least one lease, so this is a real observation, not a constant
#: the row is compared against without evidence.
PRE_REQUEST_VALUE = 0

# ---------------------------------------------------------------------------
# Context and shared observations
# ---------------------------------------------------------------------------


@dataclass
class _Ctx:
    """One row's freshly installed server state."""

    srv: Any
    session: str
    endpoint: str | None
    monkeypatch: Any
    plans: dict = field(default_factory=dict)
    sent: list = field(default_factory=list)


async def _context(monkeypatch, session: str, endpoint: str | None = None) -> _Ctx:
    """Install the real server state plus the in-process router harness."""
    helpers._reset_prefill_thrash_cooldowns()
    _install_server(monkeypatch)
    # The single-flight coordinator is shared, module-level state: a leaked
    # lock from a previous row would silently serialise this one.
    session_mod.session_single_flight_coordinator._states.clear()
    ctx = _Ctx(srv=server, session=session, endpoint=endpoint, monkeypatch=monkeypatch)
    _patch_router(monkeypatch, ctx.plans, ctx.sent)
    # Hermetic: never probe a real llama-server for slot liveness. Phase 2 of
    # the sweep treats an unverifiable probe as "not processing", which is the
    # dead-slot shape these rows describe.
    monkeypatch.setattr(
        helpers, "_query_slot_processing", AsyncMock(return_value=False)
    )
    assert await _read_counter(ctx.srv) == PRE_REQUEST_VALUE, (
        "harness bug: the counter must start at its pre-request value"
    )
    return ctx


def _set_server_config(monkeypatch, **overrides: Any) -> None:
    """Override ``server:`` config keys for one row."""
    config = json.loads(json.dumps(server.config))
    config.setdefault("server", {}).update(overrides)
    monkeypatch.setattr(server, "config", config)


async def _read_counter(srv) -> int:
    """Read ``local_active_queries`` under its own lock."""
    async with srv.local_active_queries_lock:
        return int(srv.local_active_queries)


def _active_records(srv) -> int:
    return int(helpers._count_active_local_dispatch_records(srv) or 0)


def _only_record(srv) -> dict:
    records = getattr(srv, "local_dispatch_records", {}) or {}
    assert len(records) == 1, (
        f"expected exactly one dispatch record, got {list(records)}"
    )
    return next(iter(records.values()))


def _status(result: Any) -> int | None:
    return getattr(result, "status_code", None)


async def _drain(coro: Awaitable) -> tuple[Any, bytes]:
    """Await a dispatch, tolerating a raised exception.

    The generic-exception row is about the cleanup that follows, not about the
    error surface, so the raised value is returned rather than propagated.
    """
    try:
        result, body = await coro
        return result, body
    except BaseException as exc:  # row 15 asserts cleanup only
        return exc, b""


async def _acquire(
    ctx: _Ctx,
    *,
    endpoint: str | None = None,
    max_local: int = 4,
    session: str | None = None,
    request: Any = None,
) -> int:
    """Take a real local dispatch lease through the production choke point."""
    acquired, owner, active_count, _retry_after = (
        await helpers._try_acquire_local_dispatch(
            ctx.srv,
            max_local,
            session if session is not None else ctx.session,
            endpoint if endpoint is not None else ctx.endpoint,
            model_name=MODEL,
            request=request,
        )
    )
    assert acquired is True, (
        "the harness must acquire a real local dispatch lease, not be denied "
        f"(owner={owner})"
    )
    return int(active_count)


async def _assert_restored(ctx: _Ctx) -> None:
    """AC1: the counter is back at its pre-request value, without the clamp.

    "Within the request's lifecycle" is what is asserted: the counter must
    already be correct *before* the self-healing clamp is given a chance to
    repair it, so the clamp is run afterwards and must find nothing to repair.
    """
    counter = await _read_counter(ctx.srv)
    active = _active_records(ctx.srv)
    assert counter == PRE_REQUEST_VALUE, (
        f"local_active_queries did not return to its pre-request value: "
        f"counter={counter}, expected {PRE_REQUEST_VALUE}, "
        f"active dispatch records={active}, "
        f"records={list((ctx.srv.local_dispatch_records or {}).keys())}"
    )
    assert active == 0, (
        f"no active dispatch record may outlive the request: {active} left in "
        f"{list((ctx.srv.local_dispatch_records or {}).keys())}"
    )

    # AC1: "not merely eventually-via-clamp" — the real clamp must find
    # nothing to repair at this point.
    before = len(_warning_lines(ctx.srv.logger))
    await helpers._recover_stuck_local_active_queries(ctx.srv)
    recovered = [
        line
        for line in _warning_lines(ctx.srv.logger)[before:]
        if "counter recovered" in line
    ]
    assert not recovered, (
        "the self-healing clamp repaired the counter, so the release leaked an "
        f"increment instead of decrementing exactly once: {recovered}"
    )


# ---------------------------------------------------------------------------
# Fake upstreams used only by this module
# ---------------------------------------------------------------------------


class _CM:
    """Async context manager returning the wrapped fake response."""

    def __init__(self, response) -> None:
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *_exc):
        return False


class _RaisingUpstream:
    """A fake SSE upstream that raises from ``aiter_bytes``.

    Models the generic exception path (AC2 row 15): the dispatch has been
    accepted when the upstream body blows up, so the request must still
    release its increment.
    """

    status_code = 200
    headers = {"content-type": "text/event-stream"}

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc
        self.entered = asyncio.Event()

    def cm(self) -> _CM:
        return _CM(self)

    async def aiter_bytes(self):
        self.entered.set()
        raise self._exc

    async def aread(self) -> bytes:
        return b""


# ---------------------------------------------------------------------------
# Rows — each drives exactly one release path from the AC2 audit table
# ---------------------------------------------------------------------------


async def _row_normal_completion(ctx: _Ctx) -> None:
    """Row 1/2 — normal completion (buffered and streaming share this owner)."""
    await _acquire(ctx)
    assert await _read_counter(ctx.srv) == 1
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )


async def _row_client_disconnect_pre_first_byte(ctx: _Ctx) -> None:
    """Row 3 — client vanished while prefilling (``client_disconnect``)."""
    await _acquire(ctx)
    ctx.srv.local_prefill_in_flight[ctx.session] = True
    released = helpers._release_client_disconnect_dispatch(
        ctx.srv, ctx.session, endpoint=ctx.endpoint
    )
    assert released is True, (
        "the pre-first-byte disconnect release must pop the dispatch record"
    )
    assert ctx.session not in ctx.srv.local_prefill_in_flight, (
        "the disconnect release must drop the session's prefill marker"
    )
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        disconnected=True,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )


async def _row_client_disconnect_post_first_byte(ctx: _Ctx) -> None:
    """Row 5 — stream-end ``disconnect`` (client left after the first byte)."""
    await _acquire(ctx)
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        disconnected=True,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )


async def _row_measured_cache_deficit_abort(ctx: _Ctx) -> None:
    """Row 6 — measured-cache-deficit abort (AC2: 38 % of the population)."""
    await _acquire(ctx)
    ctx.srv.local_prefill_in_flight[ctx.session] = True
    released = await helpers._release_measured_cache_abort_dispatch(
        ctx.srv, ctx.session, endpoint=ctx.endpoint
    )
    assert released is True, "the measured-deficit abort must release the lease"
    # The release core removes the record but never the counter: the owning
    # request's cleanup is the single decrement owner.
    assert await _read_counter(ctx.srv) == 1, (
        "the deficit abort must not decrement the counter itself"
    )
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )


async def _row_prefill_deadline(ctx: _Ctx) -> None:
    """Row 7 — prefill-deadline release (the twin of row 6)."""
    await _acquire(ctx)
    released = await helpers._release_prefill_deadline_dispatch(
        ctx.srv, ctx.session, endpoint=ctx.endpoint
    )
    assert released is True, "the prefill deadline must release the lease"
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )


async def _row_no_progress_watchdog(ctx: _Ctx) -> None:
    """Row 9 — the no-progress watchdog releases a wedged active lease."""
    await _acquire(ctx)
    record = _only_record(ctx.srv)
    record["last_progress_ts"] = time.monotonic() - 10_000
    removed = await helpers._cleanup_stale_local_dispatch(ctx.srv)
    assert removed == 1, (
        "the watchdog must release the wedged record (it is the only record)"
    )


async def _row_orphan_cleanup(ctx: _Ctx) -> None:
    """Row 11 — expired *active* record whose slot is gone (orphan cleanup)."""
    # The watchdog must stay out of the way for this row (it runs first in the
    # same sweep); disabling it also disables phase 3's recent-progress
    # extension, which is what makes the dead-slot verdict reachable.
    _set_server_config(ctx.monkeypatch, local_dispatch_no_progress_timeout_seconds=0)
    await _acquire(ctx)
    record = _only_record(ctx.srv)
    now = time.monotonic()
    record["expires_at"] = now - 1
    record["last_progress_ts"] = now
    record["started_at"] = now
    removed = await helpers._cleanup_stale_local_dispatch(ctx.srv)
    assert removed == 1, "the orphan sweep must release the expired live record"


async def _row_generic_exception(ctx: _Ctx) -> None:
    """Row 15 — the request raised; its cleanup still owns the decrement."""
    ctx.plans["stream-boom"] = _RaisingUpstream(RuntimeError("upstream exploded"))
    result, _body = await _drain(_drive(_Request(ctx.session, "stream-boom")))
    assert result is not None, "the dispatch must have been attempted"


async def _row_eviction_after_acceptance(ctx: _Ctx) -> None:
    """Row 8 — the post-acceptance eviction emitters (AC2: 36 % of the pop.).

    Verdict: *n/a — never decrements, by design*. The emitters are
    observability only, so the row asserts two things: the emitters do not
    touch the counter, and the owning request's cleanup still restores it.
    """
    await _acquire(ctx)
    record = dict(_only_record(ctx.srv))
    released = helpers._record_local_eviction(
        ctx.srv, ctx.session, endpoint=ctx.endpoint, reason="lease_evicted"
    )
    helpers._emit_eviction_after_acceptance(
        ctx.srv, ctx.session, "measured_cache_deficit", record,
        endpoint=ctx.endpoint,
    )
    assert isinstance(released, bool)
    assert await _read_counter(ctx.srv) == 1, (
        "the eviction emitters must never decrement the counter themselves — "
        "the owning request's cleanup is the single decrement owner"
    )
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )


async def _row_tenancy_lease_idle_timeout(ctx: _Ctx) -> None:
    """Row 10 — tenancy-lease / idle-timeout reclaim of an inactive record.

    Verdict: *no decrement — correct*: the counter was already decremented when
    the record was marked inactive. The row therefore asserts the sweep does
    not decrement a second time (which would under-report and release another
    session's capacity).
    """
    await _acquire(ctx)
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )
    record = _only_record(ctx.srv)
    assert record["active"] is False, (
        "an explicit session keeps its lease inactive for the cooldown window"
    )
    record["expires_at"] = time.monotonic() - 1
    removed = await helpers._cleanup_stale_local_dispatch(ctx.srv)
    assert removed == 1, "the idle-timeout sweep must reclaim the inactive record"
    assert await _read_counter(ctx.srv) == PRE_REQUEST_VALUE, (
        "the idle-timeout sweep must not decrement a counter the completion "
        "path already decremented"
    )


async def _row_terminal_record_reap(ctx: _Ctx) -> None:
    """Row 12 — a completed record that somehow survived is reaped, un-counted."""
    await _acquire(ctx)
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )
    record = _only_record(ctx.srv)
    now = time.monotonic()
    record["terminal"] = True
    record["completed_at"] = now
    record["expires_at"] = now + 600
    removed = await helpers._cleanup_stale_local_dispatch(ctx.srv)
    assert removed == 1, "the terminal-record guard must reap the stale record"
    assert await _read_counter(ctx.srv) == PRE_REQUEST_VALUE, (
        "the terminal-record reap must not decrement (the completion path owns it)"
    )


async def _row_slot_assignment_free(ctx: _Ctx) -> None:
    """Row 14 — freeing the slot registry entry is not a counter path."""
    await _acquire(ctx)
    session_mod._free_slot_assignment(ctx.session, endpoint=ctx.endpoint)
    assert await _read_counter(ctx.srv) == 1, (
        "freeing a slot assignment must not move the counter"
    )
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )


async def _row_streaming_duplicate(ctx: _Ctx) -> None:
    """Row 16 — streaming single-flight duplicate (takes no credit)."""
    first = _PacedUpstream()
    ctx.plans["stream-a"] = first
    original = asyncio.create_task(_drive(_Request(ctx.session, "stream-a")))
    await _wait(first.parked, "original stream parked")

    duplicate, _body = await _drain(_drive(_Request(ctx.session, "stream-a")))
    assert _status(duplicate) == 409, (
        "an identical in-flight prompt must take the duplicate detour (409), "
        f"got {_status(duplicate)}"
    )
    # The duplicate re-used the in-flight request's lease, so it owns no
    # ``local_active_queries`` credit and must leave that lease — and its one
    # record — alone. Pre-fix this read 2/1: the duplicate took a second
    # increment and then deleted the record, stranding the original's
    # decrement (the audited ``2→1`` recovery shape).
    assert await _read_counter(ctx.srv) == 1, (
        "the duplicate took no credit: the in-flight lease keeps the counter's "
        "one unit"
    )
    assert _active_records(ctx.srv) == 1, (
        "the duplicate must not delete the in-flight request's dispatch record"
    )

    first.push(_FINISH_CHUNK)
    first.push(_DONE)
    first.end()
    result, body = await asyncio.wait_for(original, timeout=10)
    assert _status(result) == 200, "the original stream must still complete"
    assert _DONE in body, "the original stream must reach its terminator"


async def _row_streaming_rejected(ctx: _Ctx) -> None:
    """Row 17 — streaming single-flight rejection (``queue_full``)."""
    first, second, third = _PacedUpstream(), _PacedUpstream(), _PacedUpstream()
    ctx.plans.update(
        {"stream-a": first, "stream-b": second, "stream-c": third}
    )
    task_first = asyncio.create_task(_drive(_Request(ctx.session, "stream-a")))
    await _wait(first.parked, "first stream parked")

    task_second = asyncio.create_task(_drive(_Request(ctx.session, "stream-b")))
    await _wait_for_single_flight_waiter(ctx.session)

    rejected, _body = await _drain(_drive(_Request(ctx.session, "stream-c")))
    assert _status(rejected) in (429, 503), (
        "a third concurrent stream on one session must be rejected by the "
        f"single-flight queue, got {_status(rejected)}"
    )
    # Two admitted dispatches, one shared lease record: the first and second
    # acquisitions each own one credit, and the rejected third must release its
    # own credit (pre-fix this read 3 — one per request — and the rejected
    # request's increment was never released).
    assert await _read_counter(ctx.srv) == 2, (
        "the two admitted streams each own a credit; the rejection must "
        "release its own and nothing else"
    )
    assert _active_records(ctx.srv) == 1, (
        "the rejected stream must not delete the admitted streams' dispatch "
        "record"
    )

    # Let both admitted streams finish so the row settles.
    first.push(_FINISH_CHUNK)
    first.push(_DONE)
    first.end()
    second.push(_FINISH_CHUNK)
    second.push(_DONE)
    second.end()
    await asyncio.wait_for(task_first, timeout=10)
    await asyncio.wait_for(task_second, timeout=10)


async def _wait_for_single_flight_waiter(session_id: str, timeout: float = 10.0) -> None:
    """Barrier: wait until another request is queued behind *session_id*.

    Reads the coordinator's waiter counter rather than sleeping: the public
    ``queue_depth_current`` gauge is only recomputed when a guard is acquired
    or released, so it stays at 0 for the whole time a request is waiting —
    the counter itself is the state that has actually changed.
    """
    coordinator = session_mod.session_single_flight_coordinator
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = coordinator._states.get(session_id) or {}
        if int(state.get("waiters", 0)) >= 1:
            return
        await asyncio.sleep(0.005)
    raise AssertionError(
        "the second streaming request never queued behind the first "
        f"(states={coordinator._states!r})"
    )


async def _row_cancelled_without_disconnect_verdict(ctx: _Ctx) -> None:
    """Row 4 — reaper cancellation with no client-disconnect verdict."""
    hanging = _BlockingUpstream()
    ctx.plans["stream-hang"] = hanging
    task = asyncio.create_task(_drive(_Request(ctx.session, "stream-hang")))
    await _wait(hanging.entered, "prefill entered")

    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    # The request never recorded a disconnect verdict, so pre-fix the
    # ``CancelledError`` branch released nothing and the record *and* its
    # increment outlived the cancelled request. The release is now
    # unconditional: the record goes synchronously and the credit is released
    # by the detached cleanup ``_assert_restored`` observes.
    assert not ctx.srv.local_dispatch_records, (
        "a cancelled dispatch must release its record even with no recorded "
        "client-disconnect verdict"
    )
    assert ctx.session not in ctx.srv.local_prefill_in_flight, (
        "a cancelled dispatch must drop its prefill marker"
    )


async def _row_cross_endpoint_completion_release(ctx: _Ctx) -> None:
    """Row 19 — ``_release_completed_dispatch`` frees the other endpoint's lease."""
    await _acquire(ctx, endpoint=ENDPOINT_A)
    await _acquire(ctx, endpoint=ENDPOINT_B)
    assert await _read_counter(ctx.srv) == 2, (
        "one lease per local endpoint means two increments for one session"
    )
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ENDPOINT_B,
    )


async def _row_same_session_reacquisition(ctx: _Ctx) -> None:
    """Row 20 — an in-request re-acquisition takes no second credit."""
    request = _Request(ctx.session, "row-20-reacquisition")
    await _acquire(ctx, endpoint=ENDPOINT_A, request=request)
    await _acquire(ctx, endpoint=ENDPOINT_A, request=request)
    assert await _read_counter(ctx.srv) == 1, (
        "a re-acquisition by the *same* dispatch (a provider retry loop) has a "
        "single end-of-request cleanup, so it must not take a second credit"
    )
    assert len(ctx.srv.local_dispatch_records) == 1, (
        "the re-acquisition re-uses the session's single per-endpoint record"
    )
    record = _only_record(ctx.srv)
    assert record["dispatch_credits"] == [request._local_dispatch_token], (
        "one dispatch, one credit, one token"
    )
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        request=request,
        backend=ENDPOINT_A,
    )


async def _row_session_eviction(ctx: _Ctx) -> None:
    """Row 13 — session eviction releases the record *and* its credit."""
    await _acquire(ctx)
    await server._release_lease_on_session_eviction(ctx.session)
    assert not ctx.srv.local_dispatch_records, (
        "the eviction callback must release every record the session owns"
    )
    assert await _read_counter(ctx.srv) == PRE_REQUEST_VALUE, (
        "evicting a session used to strand its local_active_queries increment "
        "(no owning request cleanup remains): the eviction must release the "
        "credit along with the record"
    )


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Row:
    """One AC2-audit row: an id, the path's name, its driver and its verdict."""

    id: str
    summary: str
    drive: Callable[[_Ctx], Awaitable[None]]


MATRIX: tuple[_Row, ...] = (
    _Row(
        "row-1-2-normal-completion",
        "normal completion (buffered and streaming share _cleanup_after_request)",
        _row_normal_completion,
    ),
    _Row(
        "row-3-client-disconnect-pre-first-byte",
        "client cancel during prefill (reason=client_disconnect)",
        _row_client_disconnect_pre_first_byte,
    ),
    _Row(
        "row-5-client-disconnect-post-first-byte",
        "client disconnect after the first byte (reason=disconnect)",
        _row_client_disconnect_post_first_byte,
    ),
    _Row(
        "row-6-measured-cache-deficit-abort",
        "measured-cache-deficit abort (AC2 dominant population)",
        _row_measured_cache_deficit_abort,
    ),
    _Row(
        "row-7-prefill-deadline",
        "prefill-deadline release",
        _row_prefill_deadline,
    ),
    _Row(
        "row-8-eviction-after-acceptance",
        "post-acceptance eviction emitters (AC2 dominant population)",
        _row_eviction_after_acceptance,
    ),
    _Row(
        "row-9-no-progress-watchdog",
        "no-progress watchdog",
        _row_no_progress_watchdog,
    ),
    _Row(
        "row-10-tenancy-lease-idle-timeout",
        "tenancy-lease / idle-timeout reclaim",
        _row_tenancy_lease_idle_timeout,
    ),
    _Row(
        "row-11-orphan-cleanup",
        "orphan cleanup of an expired live record",
        _row_orphan_cleanup,
    ),
    _Row(
        "row-12-terminal-record-reap",
        "terminal-record reap",
        _row_terminal_record_reap,
    ),
    _Row(
        "row-14-slot-assignment-free",
        "slot-assignment free",
        _row_slot_assignment_free,
    ),
    _Row(
        "row-15-generic-exception",
        "generic exception path",
        _row_generic_exception,
    ),
    _Row(
        "row-4-cancelled-without-disconnect-verdict",
        "reaper cancellation with no client-disconnect verdict",
        _row_cancelled_without_disconnect_verdict,
    ),
    _Row(
        "row-13-session-eviction",
        "session eviction (record released, credit released with it)",
        _row_session_eviction,
    ),
    _Row(
        "row-16-streaming-single-flight-duplicate",
        "streaming single-flight duplicate (leases the in-flight request's credit)",
        _row_streaming_duplicate,
    ),
    _Row(
        "row-17-streaming-single-flight-rejected",
        "streaming single-flight rejection (queue_full)",
        _row_streaming_rejected,
    ),
    _Row(
        "row-19-cross-endpoint-completion-release",
        "cross-endpoint completion release",
        _row_cross_endpoint_completion_release,
    ),
    _Row(
        "row-20-same-session-reacquisition",
        "same-session re-acquisition of an already-counted lease",
        _row_same_session_reacquisition,
    ),
)


@pytest.fixture(autouse=True)
def _deterministic_prefill_eta():
    """Start every row from the uncalibrated shipped prefill-ETA fit.

    The measured-deficit row prices through the calibrated model, and every
    served dispatch records its own first-byte sample; a prior row could
    otherwise poison the ``(Qwen3, large-prompt)`` bucket.
    """
    prefill_eta.reset()
    yield
    prefill_eta.reset()


def _params() -> list:
    """Render the matrix as pytest parameters."""
    return [pytest.param(row, id=row.id) for row in MATRIX]


@pytest.mark.asyncio
@pytest.mark.parametrize("row", _params())
async def test_release_path_returns_counter_to_pre_request_value(row, monkeypatch):
    """AC1/AC2/AC3: every release path decrements exactly once."""
    ctx = await _context(monkeypatch, f"sess-{row.id}")
    await row.drive(ctx)
    await _assert_restored(ctx)


# ---------------------------------------------------------------------------
# AC2 — the release is idempotent when two mechanisms run for one request
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_double_release_of_one_lease_keeps_the_counter_at_zero(monkeypatch):
    """AC2: a second release mechanism for the same lease releases no credit.

    The shapes AC2 names are a disconnect release plus
    ``_cleanup_after_request``, a sweep plus the completion cleanup, and an
    eviction plus an orphaned request's cleanup. Each pairing reduces to "the
    owning cleanup released the credit first, then a second release ran" — and
    the counter must stay at the pre-request value instead of going below the
    active-record count.
    """
    ctx = await _context(monkeypatch, "sess-row-2-double-release")
    await _acquire(ctx)
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )
    assert await _read_counter(ctx.srv) == PRE_REQUEST_VALUE

    # Every second-release shape: the helper directly, a repeat cleanup, and the
    # completed-dispatch release. None may take the counter below zero.
    assert (
        await helpers._decrement_local_active_queries(
            ctx.srv, session_key=ctx.session, backend=ctx.endpoint
        )
        is False
    ), "the credit was already released: the helper must be a no-op"
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )
    assert await helpers._release_completed_dispatch(
        ctx.srv, ctx.session, served_endpoint=ctx.endpoint
    ) is False, "a released lease must not be released twice"
    await _assert_restored(ctx)


@pytest.mark.asyncio
async def test_eviction_does_not_release_another_sessions_credit(monkeypatch):
    """AC2: an eviction releases only the evicted session's credit.

    The guarded decrement compares the counter with the active-record count, so
    it must never consume another live session's credit to balance its own —
    that is the "counter below the active-record count" failure AC2 forbids.
    """
    ctx = await _context(monkeypatch, "sess-row-13-evicted")
    await _acquire(ctx)
    await _acquire(ctx, session="sess-row-13-live")
    assert await _read_counter(ctx.srv) == 2
    assert _active_records(ctx.srv) == 2

    await server._release_lease_on_session_eviction(ctx.session)

    assert await _read_counter(ctx.srv) == 1, (
        "the eviction must release the evicted session's credit and leave the "
        "live session's credit counted"
    )
    assert _active_records(ctx.srv) == 1


@pytest.mark.asyncio
async def test_every_ac2_release_path_has_a_matrix_row():
    """The matrix must cover each path the AC1 enum names, by name.

    Guards the matrix itself: deleting a row silently would otherwise shrink
    coverage without failing anything.
    """
    covered = {row.id for row in MATRIX}
    required = {
        "row-1-2-normal-completion",
        "row-3-client-disconnect-pre-first-byte",
        "row-5-client-disconnect-post-first-byte",
        "row-6-measured-cache-deficit-abort",
        "row-8-eviction-after-acceptance",
        "row-9-no-progress-watchdog",
        "row-10-tenancy-lease-idle-timeout",
        "row-14-slot-assignment-free",
        "row-15-generic-exception",
    }
    assert required <= covered, (
        "the matrix no longer covers every release path AC1 enumerates: "
        f"missing {sorted(required - covered)}"
    )


# ---------------------------------------------------------------------------
# Live-lease exactly-once matrix — one acquisition, one observe_release
# ---------------------------------------------------------------------------

#: The sibling fix that turns the pinned (red) completion row green.
LEASE_FIX_ITEM = "LP-0MX6NKOX0009YKU8"


@dataclass
class _LeaseLedger:
    """Count real ``observe_start`` / ``observe_release`` calls for one path."""

    module: Any
    starts: list[str] = field(default_factory=list)
    completions: list[tuple[Any, Any]] = field(default_factory=list)

    def totals(self) -> dict:
        """Aggregate the published per-host counters across every host."""
        entries = list(self.module.snapshot().values())
        return {
            "leases_opened": sum(e["leases_opened"] for e in entries),
            "leases_closed": sum(e["leases_closed"] for e in entries),
            "live_local_leases": sum(
                e["live_local_leases"] for e in entries
            ),
        }


@pytest.fixture
def lease_ledger(monkeypatch):
    """Install a clean registry plus spies on its two observation seams.

    The spy delegates to the shipped implementation, so the published counters
    still reflect real accounting: the assertions on the call count and on the
    snapshot therefore cannot disagree without a genuine double count.
    """
    module = importlib.import_module("proxy.lease_hosts")
    module.reset()
    module.configure(None)
    ledger = _LeaseLedger(module=module)
    real_start = module.observe_start
    real_release = module.observe_release

    def _observe_start(host):
        ledger.starts.append(str(host))
        return real_start(host)

    def _observe_release(host, slot_seconds):
        ledger.completions.append((str(host), slot_seconds))
        return real_release(host, slot_seconds)

    monkeypatch.setattr(module, "observe_start", _observe_start)
    monkeypatch.setattr(module, "observe_release", _observe_release)
    try:
        yield ledger
    finally:
        module.reset()
        module.configure(None)


async def _lease_path_completion(ctx: _Ctx) -> None:
    """A successful turn's end-of-request completion (explicit session)."""
    await _acquire(ctx)
    await router._cleanup_after_request(
        ctx.srv,
        ctx.session,
        decrement_local=True,
        session_explicit=True,
        model_name=MODEL,
        backend=ctx.endpoint,
    )


async def _lease_path_session_eviction(ctx: _Ctx) -> None:
    """Session eviction releases the record together with its lease."""
    await _acquire(ctx)
    await server._release_lease_on_session_eviction(ctx.session)


async def _lease_path_idle_timeout(ctx: _Ctx) -> None:
    """The reaper's idle-timeout reclaim of an inactive, expired record."""
    await _acquire(ctx)
    record = _only_record(ctx.srv)
    record["active"] = False
    record["expires_at"] = time.monotonic() - 1
    removed = await helpers._cleanup_stale_local_dispatch(ctx.srv)
    assert removed == 1, "the idle-timeout sweep must reap the inactive record"


async def _lease_path_prefill_deadline(ctx: _Ctx) -> None:
    """The prefill-ETA deadline release of an accepted, unserved dispatch."""
    await _acquire(ctx)
    released = await helpers._release_prefill_deadline_dispatch(
        ctx.srv, ctx.session, endpoint=ctx.endpoint
    )
    assert released is True, "the prefill deadline must release the lease"


async def _lease_path_stalled_watchdog(ctx: _Ctx) -> None:
    """The no-progress watchdog release of a stalled dispatch."""
    await _acquire(ctx)
    record = _only_record(ctx.srv)
    record["last_progress_ts"] = time.monotonic() - 10_000
    removed = await helpers._cleanup_stale_local_dispatch(ctx.srv)
    assert removed == 1, (
        "the no-progress watchdog must release the wedged record (it is the "
        "only record)"
    )


async def _lease_path_client_disconnect(ctx: _Ctx) -> None:
    """The pre-first-byte client-disconnect teardown."""
    await _acquire(ctx)
    released = helpers._release_client_disconnect_dispatch(
        ctx.srv, ctx.session, endpoint=ctx.endpoint
    )
    assert released is True, (
        "the pre-first-byte disconnect release must pop the dispatch record"
    )


async def _lease_path_explicit_release(ctx: _Ctx) -> None:
    """The explicit ``POST /v1/leases/release`` equivalent."""
    await _acquire(ctx)
    removed = await helpers._release_local_dispatch(
        ctx.srv, ctx.session, endpoint=ctx.endpoint
    )
    assert removed is True, "an explicit release must drop the lease record"


@dataclass(frozen=True)
class _LeasePath:
    """One release path: an id, its name, its driver and its red reason."""

    id: str
    summary: str
    drive: Callable[[_Ctx], Awaitable[None]]
    xfail_reason: str | None = None


LEASE_MATRIX: tuple[_LeasePath, ...] = (
    _LeasePath(
        "completion",
        "normal turn completion (explicit session)",
        _lease_path_completion,
        xfail_reason=f"{LEASE_FIX_ITEM}: live lease gauge leaks on completion",
    ),
    _LeasePath(
        "session-eviction",
        "session eviction",
        _lease_path_session_eviction,
        # Measured on the pre-fix tree: ``_release_lease_on_session_eviction``
        # closes the record through ``_release_local_dispatch`` and then again
        # through its own ``_note_local_dispatch_release`` loop, so one
        # acquisition reports two closes (``leases_closed`` > ``leases_opened``).
        xfail_reason=(
            f"{LEASE_FIX_ITEM}: session eviction closes one lease twice"
        ),
    ),
    _LeasePath(
        "idle-timeout",
        "reaper / idle-timeout reclaim",
        _lease_path_idle_timeout,
    ),
    _LeasePath(
        "prefill-deadline",
        "prefill ETA / deadline release",
        _lease_path_prefill_deadline,
    ),
    _LeasePath(
        "stalled-watchdog",
        "stalled / no-progress watchdog release",
        _lease_path_stalled_watchdog,
    ),
    _LeasePath(
        "client-disconnect",
        "client disconnect teardown",
        _lease_path_client_disconnect,
    ),
    _LeasePath(
        "explicit-release",
        "explicit lease release",
        _lease_path_explicit_release,
    ),
)


def _lease_params() -> list:
    """Render the lease matrix, pinning each defective path red."""
    params = []
    for path in LEASE_MATRIX:
        marks = ()
        if path.xfail_reason:
            marks = (
                pytest.mark.xfail(strict=True, reason=path.xfail_reason),
            )
        params.append(pytest.param(path, id=path.id, marks=marks))
    return params


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _lease_params())
async def test_release_path_closes_exactly_one_lease_per_acquisition(
    path, monkeypatch, lease_ledger
):
    """AC3: every release path closes exactly one lease per acquisition.

    A missing close leaves ``live_local_leases`` cumulative (the defect); a
    double close makes ``leases_closed`` outrun ``leases_opened`` and drives
    ``live`` below zero. Both fail here, so a fix that trades the leak for a
    double decrement cannot pass by satisfying the aggregate invariant alone.
    """
    ctx = await _context(monkeypatch, f"sess-lease-{path.id}")
    await path.drive(ctx)

    assert len(lease_ledger.starts) == 1, (
        f"{path.id}: the path must open exactly one lease, got "
        f"{lease_ledger.starts!r}"
    )
    assert len(lease_ledger.completions) == 1, (
        f"{path.id}: exactly one lease close must accompany the acquisition, "
        f"got {len(lease_ledger.completions)} "
        f"({lease_ledger.completions!r})"
    )

    totals = lease_ledger.totals()
    assert totals["leases_opened"] == 1, (
        f"{path.id}: one acquisition means one opened lease, got {totals!r}"
    )
    assert totals["leases_closed"] == 1, (
        f"{path.id}: one acquisition must close exactly one lease, got "
        f"{totals!r}"
    )
    assert totals["live_local_leases"] == 0, (
        f"{path.id}: no live lease may survive its release path, got "
        f"{totals!r} (snapshot={lease_ledger.module.snapshot()!r})"
    )
    assert totals["leases_opened"] == (
        totals["live_local_leases"] + totals["leases_closed"]
    ), f"{path.id}: the gauge invariant broke: {totals!r}"


def test_lease_matrix_covers_every_release_path():
    """Guard the lease matrix: deleting a path silently shrinks coverage."""
    covered = {path.id for path in LEASE_MATRIX}
    required = {
        "completion",
        "session-eviction",
        "idle-timeout",
        "prefill-deadline",
        "stalled-watchdog",
        "client-disconnect",
        "explicit-release",
    }
    assert required <= covered, (
        "the lease matrix no longer covers every release path: "
        f"missing {sorted(required - covered)}"
    )
