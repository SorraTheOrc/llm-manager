
# <!-- REFACTOR-LP-0MY7X26W6003AY8J
# smell: unused_import
# severity: critical
# description: Local variable `survivor` is assigned to but never used
# -->
"""Prune leaked dispatch credits when a turn joins an active record.

LP-0MXQ2SM1E000LW1Z (parent LP-0MXQ2S74L0063ED9).

The measured defect
-------------------

``_try_acquire_local_dispatch`` appends a new credit to an already-active
session record without verifying that the existing credits still belong to
live requests. A completed turn whose teardown was skipped (a client close
during post-stream cleanup, the ``CancelledError`` class of leak) leaves its
credit behind: the record stays ``active=True`` forever while every later
turn adds and releases only its own credit, so the record never retires and
one leaked credit poisons every subsequent turn of the session.

The fix prunes credits whose dispatch has already terminated — the credit
token is out of ``streaming_dispatch_tokens`` (its response reached the
terminal chunk) yet the credit is still held — at the moment a later turn of
the same session joins the active record. The pruned tokens are tombstoned
so the original dispatch's (late) exactly-once release becomes a no-op
instead of falling into the ``pop(0)`` fallback and consuming a live
sibling's credit.

Acceptance-criterion map
------------------------

- **AC1** — ``TestPrunesFinishedTurnCredits`` / ``TestLiveSiblingsPreserved``:
  joining an active record prunes the finished turn's credit without
  touching a live sibling's credit.
- **AC2** — ``TestLeakCannotPinRecordActive``: one leaked credit followed by
  several turns leaves the record retiring normally at the last live
  release; the counter ends at zero with no credit accumulation.
- **AC3** — ``test_prune_is_logged_with_session_key_counts``: the prune logs
  session, record key, pruned token count and remaining count.
- **AC4** — the overlapping-dispatch and exactly-once suites
  (``test_local_dispatch_counter_credit_accounting.py``,
  ``test_local_active_queries_invariant.py``) must pass unchanged;
  ``TestPrunedTokenLateReleaseIsNoOp`` pins the exactly-once guard against
  the tombstone, and ``TestLegacyRecordNotPruned`` pins the marker-less
  fallback.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import proxy.router_helpers as helpers
import pytest

SESSION = "sess-prune"
BACKEND = "local-qwen3"

pytestmark = pytest.mark.asyncio


def _server() -> SimpleNamespace:
    """Minimal but real server state for the dispatch helpers."""
    return SimpleNamespace(
        active_queries=0,
        active_queries_lock=asyncio.Lock(),
        per_model_queries={},
        per_model_queries_lock=asyncio.Lock(),
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
        local_generating_queries=0,
        local_generating_queries_lock=asyncio.Lock(),
        local_generating_sessions=set(),
        local_prefill_in_flight={},
        local_prefill_in_flight_lock=asyncio.Lock(),
        config={"server": {}},
        logger=MagicMock(),
    )


def _info_lines(srv) -> list[str]:
    """Render ``logger.info`` calls back into their formatted lines."""
    lines: list[str] = []
    for call in getattr(srv.logger, "info").call_args_list:
        template = str(call.args[0]) if call.args else ""
        args = call.args[1:]
        if args and "%" in template:
            try:
                lines.append(template % args)
                continue
            except (TypeError, ValueError):
                pass
        lines.append(
            template + (" " + " ".join(str(a) for a in args) if args else "")
        )
    return lines


async def _dispatch(srv, request=None) -> SimpleNamespace:
    """Acquire one explicit dispatch lease, returning the stamped request."""
    if request is None:
        request = SimpleNamespace()
    acquired, owner, _count, _retry = await helpers._try_acquire_local_dispatch(
        srv, 8, SESSION, BACKEND, model_name="qwen3", request=request
    )
    assert acquired is True, f"harness must acquire a real lease (owner={owner})"
    assert isinstance(request._local_dispatch_token, int)
    return request


async def _finish_stream(srv, request) -> None:
    """Simulate the terminal chunk: the token leaves the streaming set."""
    marked = await helpers._mark_local_dispatch_stream_finished(
        srv, SESSION, endpoint=BACKEND, request=request
    )
    assert marked is True


async def _release(srv, request) -> bool:
    """Release this dispatch's credit exactly once (token-scoped claim)."""
    return await helpers._decrement_local_active_queries(
        srv,
        session_key=SESSION,
        backend=BACKEND,
        dispatch_token=request._local_dispatch_token,
    )


def _records(srv) -> dict:
    return srv.local_dispatch_records


def _the_record(srv) -> dict:
    records = _records(srv)
    assert len(records) == 1, f"expected exactly one record, got {list(records)}"
    return next(iter(records.values()))


# ---------------------------------------------------------------------------
# AC1 / AC2 / AC3 — the leak-and-recover sequence
# ---------------------------------------------------------------------------


class TestPrunesFinishedTurnCredits:
    async def test_join_prunes_the_leaked_credit(self):
        srv = _server()
        leaked = await _dispatch(srv)
        await _finish_stream(srv, leaked)
        # The leak: the terminal chunk was seen but the credit was never
        # released (the teardown was skipped), so the record is still active
        # and holds the dead token.
        record = _the_record(srv)
        assert record["active"] is True
        assert len(record["dispatch_credits"]) == 1
        assert srv.local_active_queries == 1

        # A later turn of the same session joins the active record.
        turn2 = await _dispatch(srv)
        record = _the_record(srv)
        token2 = turn2._local_dispatch_token

        # AC1: the finished turn's credit is dropped; only the live one stays.
        assert record["dispatch_credits"] == [token2]
        assert record["streaming_dispatch_tokens"] == [token2]
        # The counter no longer counts the pruned credit.
        assert srv.local_active_queries == 1
        # The pruned token is tombstoned so its late release is a no-op.
        assert token2 not in record.get("pruned_dispatch_tokens", [])
        assert leaked._local_dispatch_token in record.get(
            "pruned_dispatch_tokens", []
        )

        # AC2: the turn completes normally and the record retires — the
        # earlier leak did not pin it active.
        await _finish_stream(srv, turn2)
        assert await _release(srv, turn2) is True
        record = _the_record(srv)
        assert record["active"] is False
        assert record["dispatch_credits"] == []
        assert srv.local_active_queries == 0

    async def test_several_turns_after_one_leak_do_not_accumulate(self):
        srv = _server()
        leaked = await _dispatch(srv)
        await _finish_stream(srv, leaked)  # leaked, never released

        for _ in range(4):
            turn = await _dispatch(srv)
            record = _the_record(srv)
            # Each join prunes nothing new (only the one leak existed) and
            # the record holds exactly this turn's live credit.
            assert len(record["dispatch_credits"]) == 1
            assert srv.local_active_queries == 1
            await _finish_stream(srv, turn)
            assert await _release(srv, turn) is True

        # AC2: after the last live release the record retires; the leak did
        # not keep it active, and the counter ends at zero.
        record = _the_record(srv)
        assert record["active"] is False
        assert record["dispatch_credits"] == []
        assert srv.local_active_queries == 0

    async def test_prune_tombstones_so_later_joins_stay_clean(self):
        srv = _server()
        leaked = await _dispatch(srv)
        await _finish_stream(srv, leaked)
        turn2 = await _dispatch(srv)  # prunes the leak
        record = _the_record(srv)
        assert record["dispatch_credits"] == [turn2._local_dispatch_token]
        # A third join finds nothing to prune and changes no counter.
        turn3 = await _dispatch(srv)
        record = _the_record(srv)
        assert record["dispatch_credits"] == [
            turn2._local_dispatch_token,
            turn3._local_dispatch_token,
        ]
        assert srv.local_active_queries == 2


# ---------------------------------------------------------------------------
# AC1 — live siblings are never pruned
# ---------------------------------------------------------------------------


class TestLiveSiblingsPreserved:
    async def test_join_keeps_streaming_sibling_credits(self):
        srv = _server()
        first = await _dispatch(srv)
        # A genuinely overlapping dispatch of the same session (LP-
        # 0MW0TLPOR002TAFO): both credits are live and streaming.
        second = await _dispatch(srv)
        record = _the_record(srv)
        assert record["dispatch_credits"] == [
            first._local_dispatch_token,
            second._local_dispatch_token,
        ]
        assert srv.local_active_queries == 2

        # A third turn joins while both siblings are still streaming.
        third = await _dispatch(srv)
        record = _the_record(srv)
        assert record["dispatch_credits"] == [
            first._local_dispatch_token,
            second._local_dispatch_token,
            third._local_dispatch_token,
        ]
        assert srv.local_active_queries == 3
        assert record.get("pruned_dispatch_tokens", []) == []

        # One sibling finishes and releases: the others are untouched.
        await _finish_stream(srv, first)
        assert await _release(srv, first) is True
        record = _the_record(srv)
        assert record["active"] is True
        assert record["dispatch_credits"] == [
            second._local_dispatch_token,
            third._local_dispatch_token,
        ]
        assert srv.local_active_queries == 2


# ---------------------------------------------------------------------------
# AC3 — observability
# ---------------------------------------------------------------------------


class TestPruneLogging:
    async def test_prune_is_logged_with_session_key_counts(self):
        srv = _server()
        leaked = await _dispatch(srv)
        await _finish_stream(srv, leaked)
        await _dispatch(srv)  # the joining turn prunes the leak

        record_key = helpers._dispatch_lease_key(BACKEND, SESSION)
        prune_lines = [
            line
            for line in _info_lines(srv)
            if "dispatch_credits_pruned" in line
        ]
        assert len(prune_lines) == 1
        line = prune_lines[0]
        # AC3: session, record key, pruned token count and remaining count.
        assert SESSION in line
        assert str(record_key) in line
        assert "pruned=1" in line
        # The remaining count is the record's credits *after* the prune: the
        # leak was the only one, and the joining turn's own credit is appended
        # after the prune point.
        assert "remaining=0" in line


# ---------------------------------------------------------------------------
# AC4 — exactly-once guard against the tombstone
# ---------------------------------------------------------------------------


class TestPrunedTokenLateReleaseIsNoOp:
    async def test_late_release_of_a_pruned_token_does_not_double_release(self):
        srv = _server()
        leaked = await _dispatch(srv)
        await _finish_stream(srv, leaked)
        survivor = await _dispatch(srv)  # prunes the leaked credit
        assert srv.local_active_queries == 1

        # The leaked dispatch's teardown finally runs — late. Its credit was
        # already pruned (and its counter share reclaimed), so the claim must
        # be a no-op: no second decrement, no sibling credit consumed.
        assert await _release(srv, leaked) is False
        record = _the_record(srv)
        assert record["dispatch_credits"] == [survivor._local_dispatch_token]
        assert srv.local_active_queries == 1
        assert record["active"] is True

        # The sibling's own release still works exactly once.
        await _finish_stream(srv, survivor)
        assert await _release(srv, survivor) is True
        assert srv.local_active_queries == 0

    async def test_untracked_release_never_touches_a_pruned_tombstone(self):
        srv = _server()
        leaked = await _dispatch(srv)
        await _finish_stream(srv, leaked)
        survivor = await _dispatch(srv)
        record = _the_record(srv)
        pruned = record.get("pruned_dispatch_tokens", [])
        assert leaked._local_dispatch_token in pruned

        # An untracked caller (token None) claims the oldest *real* credit
        # (pre-change semantics); it must not consume the tombstone as if it
        # were an outstanding credit.
        before = srv.local_active_queries
        released = await helpers._decrement_local_active_queries(
            srv, session_key=SESSION, backend=BACKEND, dispatch_token=None
        )
        assert released is True
        assert srv.local_active_queries == before - 1
        record = _the_record(srv)
        assert record["dispatch_credits"] == []
        # The tombstone outlives the credit list and was never claimed.
        assert leaked._local_dispatch_token in record.get(
            "pruned_dispatch_tokens", []
        )


# ---------------------------------------------------------------------------
# Legacy / marker-less records keep the pre-change behaviour
# ---------------------------------------------------------------------------


class TestLegacyRecordNotPruned:
    async def test_record_without_streaming_marker_is_never_pruned(self):
        srv = _server()
        # Hand-built legacy record: credits held, but no streaming marker, so
        # finished-vs-live is not decidable. The join must not prune.
        legacy_token = 999999
        live_token_holder = SimpleNamespace()
        acquired, owner, _count, _retry = await helpers._try_acquire_local_dispatch(
            srv, 8, SESSION, BACKEND, model_name="qwen3", request=live_token_holder
        )
        assert acquired is True
        record = _the_record(srv)
        del record["streaming_dispatch_tokens"]
        record["dispatch_credits"] = [legacy_token, record["dispatch_token"]]
        srv.local_active_queries = 2

        turn = await _dispatch(srv)
        record = _the_record(srv)
        # The legacy credit survives the join untouched.
        assert legacy_token in record["dispatch_credits"]
        assert srv.local_active_queries == 3
        assert record.get("pruned_dispatch_tokens", []) == []

        # Sanity: the same shape *with* the marker does prune.
        srv2 = _server()
        leaked = await _dispatch(srv2)
        await _finish_stream(srv2, leaked)
        await _dispatch(srv2)
        record2 = _the_record(srv2)
        assert leaked._local_dispatch_token not in record2["dispatch_credits"]
