"""Tests for contention-queue coverage of prefill-saturated dispatches.

LP-0MU498TWH008DBCI: a request denied solely by the router's prefill-aware
guard (``prefill_count >= session_slot_pool_size`` while the generating
count is 0) must wait in the bounded contention queue instead of immediately
falling back to a remote provider. The queue wake predicate must therefore
account for BOTH the generating pool and the prefill-in-flight count.

Before the fix, ``slot_free_check`` watched only the generating count, so a
prefill-saturated waiter woke immediately (``0 < max_local``), re-dispatched,
was denied again and fell through to remote as ``local_lease_active``
(fast mode: 425 such fallbacks in the 2026-09-15/16 window).
"""

import asyncio
import json
import logging
from unittest.mock import AsyncMock, patch

import proxy.provider as provider
import pytest
from fastapi import Response

from proxy import contention_queue

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

#: The contention queue is a **pin-local** surface: since
#: LP-0MVUH9PUU005HVS4 the default (``remote-ok``) never queues, so a stub that
#: exercises a queue/admission-refusal path must send the pin-local value.
PIN_LOCAL_HEADERS = {"X-Local-Preference": "local-preferred"}


class _DummyRequest:
    """Minimal request stub for use in fallback tests."""

    def __init__(self, body: bytes = b'{"model":"test"}', headers=None):
        self._body = body
        self.headers = headers or {}
        self.method = "POST"
        self.url = type("U", (), {"path": "/v1/chat/completions"})()

    async def body(self):
        return self._body


class _Concurrency:
    """Mutable stand-in for ``_get_local_concurrency_info``.

    Reports the generating-only count. Accepts the optional ``endpoint``
    kwarg so ``_local_concurrency_info`` forwards it (LP-0MRPILSMW004T4H8).
    """

    def __init__(self, active: int = 0, max_: int = 1):
        self.active = active
        self.max = max_

    def __call__(self, config, endpoint=None) -> tuple[int, int]:
        return (self.active, self.max)


def _cfg(max_wait: float = 60.0, max_depth: int = 4, slots: int = 1) -> dict:
    """Cheap-mode config with the contention-queue keys present."""
    return {
        "provider_cooldown_seconds": 60,
        "server": {
            "session_slot_pool_size": slots,
            # These tests pin the POOL-sized prefill cap semantics (N in
            # flight blocks, N-1 does not), which is now opt-in:
            # ``local_max_concurrent_prefills`` defaults to 1
            # (LP-0MVGDUUV3001XFRJ serialises prefills in production).
            "local_max_concurrent_prefills": slots,
            "contention_queue_policy": "queue",
            "contention_queue_max_wait_seconds": max_wait,
            "contention_queue_max_depth": max_depth,
        },
    }


def _ok_response() -> Response:
    return Response(
        content=json.dumps({"choices": [{"message": {"content": "ok"}}]}),
        status_code=200,
        media_type="application/json",
    )


def _lease_active_response() -> Response:
    """Synthetic 503 for a router prefill-gate denial (``local_lease_active``)."""
    return Response(
        content=json.dumps({
            "error": {
                "code": "no_slots_available",
                "type": "server_busy",
                "message": "Local dispatch lease is held by another session",
            },
            "total_slots": 1,
            "available_slots": 0,
            "reason": "local_lease_active",
        }).encode("utf-8"),
        status_code=503,
        media_type="application/json",
    )


@pytest.fixture(autouse=True)
def reset_queue():
    """Reset the cross-session queue between tests."""
    contention_queue.reset()
    yield
    contention_queue.reset()


@pytest.fixture
def prefill_state(monkeypatch):
    """Expose a mutable ``local_prefill_in_flight`` dict on proxy.server.

    A marker only counts as a *live* prefill when an ``active`` dispatch
    record backs it (LP-0MVKUKFSO008GI6O / LP-0MWM8BQ5H008N3WF), so this
    fixture keeps the backing records in step with writes to the returned
    dict: setting ``state[sid] = True`` inserts an ``active`` record for
    ``sid`` and popping/clearing removes it. The orphan case is pinned by
    ``test_orphan_marker_does_not_read_as_prefill``, which deliberately writes
    a marker with no record.
    """
    import proxy.server as srv

    records: dict = {}

    class _LiveBackedMarkers(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if value:
                records[key] = {
                    "active": True,
                    "backend": "local",
                    "expires_at": 10**12,
                }
            else:
                records.pop(key, None)

        def pop(self, key, *default):
            records.pop(key, None)
            return super().pop(key, *default)

        def clear(self):
            super().clear()
            records.clear()

    state: dict = _LiveBackedMarkers()
    monkeypatch.setattr(srv, "local_prefill_in_flight", state, raising=False)
    monkeypatch.setattr(srv, "local_dispatch_records", records, raising=False)
    return state


# ---------------------------------------------------------------------------
# AC1/AC4: the wake predicate accounts for prefill-in-flight
# ---------------------------------------------------------------------------

class TestLocalSlotSaturation:
    def test_prefill_at_cap_reports_prefill(self, prefill_state):
        """generating==0, prefill==max → prefill-saturated, NOT free."""
        prefill_state["other"] = True
        with patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 1)):
            assert provider._local_slot_saturation(_cfg(), 1) == "prefill"
            assert provider._local_slot_free(_cfg(), 1) is False

    def test_generating_at_cap_reports_generating(self, prefill_state):
        with patch("proxy.provider._get_local_concurrency_info", _Concurrency(1, 1)):
            assert provider._local_slot_saturation(_cfg(), 1) == "generating"
            assert provider._local_slot_free(_cfg(), 1) is False

    def test_both_below_cap_is_free(self, prefill_state):
        with patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 2)):
            assert provider._local_slot_saturation(_cfg(slots=2), 2) is None
            assert provider._local_slot_free(_cfg(slots=2), 2) is True

    def test_prefill_guard_not_defeated_at_higher_slot_count(self, prefill_state):
        """AC4: with N slots, N prefills block; N-1 do not."""
        for i in range(3):
            prefill_state[f"s{i}"] = True
        with patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 3)):
            assert provider._local_slot_free(_cfg(slots=3), 3) is False
        prefill_state.pop("s0")
        with patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 3)):
            assert provider._local_slot_free(_cfg(slots=3), 3) is True

    def test_orphan_marker_does_not_read_as_prefill(self, monkeypatch):
        """LP-0MWM8BQ5H008N3WF AC1: a marker with no active record is free.

        The contention-queue wake predicate prices the *live* prefill count,
        so an orphaned marker (no ``active`` dispatch record) must not read as
        ``prefill`` saturation and hold back a queued waiter.
        """
        import proxy.server as srv

        monkeypatch.setattr(
            srv, "local_prefill_in_flight", {"orphan-session": True}, raising=False
        )
        monkeypatch.setattr(srv, "local_dispatch_records", {}, raising=False)
        with patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 1)):
            assert provider._local_slot_saturation(_cfg(), 1) is None
            assert provider._local_slot_free(_cfg(), 1) is True

    def test_missing_prefill_state_fails_open(self, monkeypatch):
        """No prefill tracking attribute → generating-only behaviour."""
        import proxy.server as srv

        monkeypatch.setattr(srv, "local_prefill_in_flight", None, raising=False)
        with patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 1)):
            assert provider._local_slot_free(_cfg(), 1) is True


# ---------------------------------------------------------------------------
# AC1/AC2: _maybe_queue_for_local_slot waits on prefill
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_queue_waits_for_prefill_then_dispatches(prefill_state):
    """A prefill-saturated request waits; when the prefill completes it is
    dispatched local (elapsed wait is returned for the Q2=a budget)."""
    cfg = _cfg(max_wait=5.0)
    prefill_state["other"] = True

    async def _clear_prefill():
        await asyncio.sleep(0.05)
        prefill_state.clear()
        await contention_queue.wake_all()

    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
    ):
        asyncio.create_task(_clear_prefill())
        action, reason, elapsed = await provider._maybe_queue_for_local_slot(
            cfg, 0, 1, _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)), {}, {}, {}, "s2",
        )

    assert action == "dispatch", "prefill-saturated request must wait, not fall back"
    assert reason is None
    assert elapsed is not None and elapsed >= 0.05


@pytest.mark.asyncio
async def test_queue_cap_exceeded_when_prefill_never_clears(prefill_state):
    """A prefill that never completes exhausts the wait cap → bounded fallback."""
    cfg = _cfg(max_wait=0.1)
    prefill_state["other"] = True

    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
    ):
        action, reason, elapsed = await provider._maybe_queue_for_local_slot(
            cfg, 0, 1, _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)), {}, {}, {}, "s2",
        )

    assert action == "fallback"
    assert elapsed is not None and elapsed >= 0.1


@pytest.mark.asyncio
async def test_queue_logs_prefill_saturation(prefill_state, caplog):
    """AC5: the queue-wait log distinguishes prefill from generating waits."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    cfg = _cfg(max_wait=0.05)
    prefill_state["other"] = True

    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
    ):
        await provider._maybe_queue_for_local_slot(
            cfg, 0, 1, _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)), {}, {}, {}, "s2",
        )

    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "contention_queue_wait" in messages
    assert "saturation=prefill" in messages


@pytest.mark.asyncio
async def test_queue_logs_generating_saturation(caplog):
    """AC5: generating saturation is labelled distinctly from prefill."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    cfg = _cfg(max_wait=0.05)

    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(1, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
    ):
        await provider._maybe_queue_for_local_slot(
            cfg, 1, 1, _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)), {}, {}, {}, "s2",
        )

    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "saturation=generating" in messages


# ---------------------------------------------------------------------------
# LP-0MVV29WR0009DY1A AC2: the enqueue line carries its own request evidence
# ---------------------------------------------------------------------------

def _wait_lines(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("contention_queue_wait")
    ]


@pytest.mark.asyncio
async def test_queue_wait_log_carries_the_admission_decisions_own_pricing(caplog):
    """The guard already priced this exact prompt: log those numbers, not a
    join to some other request's admission."""
    from types import SimpleNamespace

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    cfg = _cfg(max_wait=0.05)
    decision = SimpleNamespace(
        admit=True, reason="within_budget", new_tokens=35077,
        rate_bucket="contended", eta_prefill_seconds=12.0,
    )
    request = _DummyRequest(headers=dict(PIN_LOCAL_HEADERS))

    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(1, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
        patch(
            "proxy.provider._prefill_admission_guard",
            new=AsyncMock(return_value=decision),
        ),
    ):
        await provider._maybe_queue_for_local_slot(
            cfg, 1, 1, request, {}, {}, {}, "herdr-1",
        )

    lines = _wait_lines(caplog)
    assert lines, "the enqueue line must be logged"
    line = lines[0]
    assert "session=herdr-1" in line
    assert "new_tokens=35077" in line
    assert "rate_bucket=contended" in line
    # Slice LP-0MVV29X2E004INFL split the two concepts: ``saturation=`` names
    # the local gate, ``trigger=`` names the entry path. This helper was
    # called on the default (concurrency-limit) path.
    assert "saturation=generating" in line
    assert "trigger=concurrency_limit" in line
    # The dispatch/fallback lines that end this wait read the same evidence
    # back off the request, so all three lines of one wait agree.
    assert (
        getattr(request, provider.CONTENTION_QUEUE_NEW_TOKENS_ATTR)
        == 35077
    )


@pytest.mark.asyncio
async def test_queue_wait_log_prices_an_inert_guard_from_the_routing_estimate(
    caplog,
):
    """With no guard decision the prompt is priced exactly as the dispatch
    path does it (``estimated_tokens * (1 - cached ratio)``)."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    cfg = _cfg(max_wait=0.05)
    request = _DummyRequest(headers=dict(PIN_LOCAL_HEADERS))

    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(1, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
        patch(
            "proxy.provider._prefill_admission_guard",
            new=AsyncMock(return_value=None),
        ),
        patch(
            "proxy.provider._effective_routing_tokens",
            new=AsyncMock(return_value=35077),
        ),
        patch("proxy.provider.expected_cached_ratio", return_value=0.3),
    ):
        await provider._maybe_queue_for_local_slot(
            cfg, 1, 1, request, {}, {}, {}, "s2",
        )

    line = _wait_lines(caplog)[0]
    assert "new_tokens=24554" in line  # round(35077 * 0.7)
    assert "rate_bucket=unknown" in line
    assert (
        getattr(request, provider.CONTENTION_QUEUE_NEW_TOKENS_ATTR) == 24554
    )


# ---------------------------------------------------------------------------
# AC2/AC6: end-to-end — post-dispatch lease denial queues on prefill, then
# dispatches local (instead of falling back as local_lease_active)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_prefill_denied_request_queues_and_redispatches_local(
    prefill_state, caplog
):
    """The router denies on the prefill gate; the request waits for the
    prefill to complete and is served locally — no remote dispatch."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    config = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {
                "name": "remote-ok",
                "type": "remote",
                "endpoint": "https://api.example.com/v1",
            },
        ],
    }
    local_calls = []
    remote_calls = []

    async def _mock_proxy_to_local(_req, _path):
        local_calls.append(1)
        # Deny while the prefill is in flight; succeed once it has cleared.
        # With the pre-fix predicate the queue returned immediately, so this
        # second dispatch happened while the prefill was still in flight and
        # was denied again → remote fallback.
        if prefill_state:
            return _lease_active_response()
        return _ok_response()

    async def _mock_proxy_to_remote(_req, _path, _pc):
        remote_calls.append(1)
        return _ok_response()

    async def _clear_prefill():
        await asyncio.sleep(0.05)
        prefill_state.clear()
        await contention_queue.wake_all()

    prefill_state["other"] = True

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.server.proxy_to_remote", _mock_proxy_to_remote),
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
    ):
        asyncio.create_task(_clear_prefill())
        result = await asyncio.wait_for(
            provider.proxy_with_fallback(
                _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)), "v1/chat/completions", config, _cfg(max_wait=5.0),
            ),
            timeout=5,
        )

    assert result.status_code == 200
    assert remote_calls == [], "prefill-saturated request must not fall back remote"
    assert len(local_calls) == 2, "lease denial must re-dispatch local after the wait"
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "contention_queue_dispatch" in messages


@pytest.mark.asyncio
async def test_prefill_denied_request_cap_exceeded_falls_back_to_remote(
    prefill_state, caplog
):
    """AC6: when the prefill outlasts the wait cap, the queue records
    ``fallback_after_queue`` and the pin-local client is refused.

    A pin-local client is never silently moved to a paid provider, so the
    fallback surfaces as the retryable ``429`` deferral
    (LP-0MVUH9PUU005HVS4)."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    config = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {
                "name": "remote-ok",
                "type": "remote",
                "endpoint": "https://api.example.com/v1",
            },
        ],
    }
    remote_calls = []

    async def _mock_proxy_to_local(_req, _path):
        return _lease_active_response()

    async def _mock_proxy_to_remote(_req, _path, _pc):
        remote_calls.append(1)
        return _ok_response()

    prefill_state["other"] = True  # never clears

    with (
        patch("proxy.router.proxy_to_local", _mock_proxy_to_local),
        patch("proxy.server.proxy_to_remote", _mock_proxy_to_remote),
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
    ):
        result = await asyncio.wait_for(
            provider.proxy_with_fallback(
                _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)), "v1/chat/completions", config, _cfg(max_wait=0.1),
            ),
            timeout=5,
        )

    assert result.status_code == 429
    assert remote_calls == [], "cap-exceeded prefill wait must not dispatch remote"
    assert result.headers.get("X-Local-Fallback-Reason") == "local_lease_active", (
        "the refusal names the exit that left the local route"
    )
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "contention_queue_fallback_after_queue" in messages


# ---------------------------------------------------------------------------
# LP-0MVV29X2E004INFL: entry trigger (`trigger=`) and abandon cause (`cause=`)
# are logged, not inferred from the wait duration.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_queue_wait_enqueue_line_carries_concurrency_limit_trigger(caplog):
    """AC2: the default (concurrency-limit) entry path is named on the enqueue
    line, alongside the saturation gate it must not replace."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    cfg = _cfg(max_wait=0.05)
    request = _DummyRequest(headers=dict(PIN_LOCAL_HEADERS))

    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(1, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
    ):
        action, _, _ = await provider._maybe_queue_for_local_slot(
            cfg, 1, 1, request, {}, {}, {}, "s2",
        )

    assert action == "fallback"
    lines = _wait_lines(caplog)
    assert lines, "the enqueue line must be logged"
    assert "trigger=concurrency_limit" in lines[-1]
    assert "saturation=" in lines[-1]
    assert provider._queue_trigger_from_request(request) == "concurrency_limit"


@pytest.mark.asyncio
async def test_queue_wait_enqueue_line_carries_local_lease_active_trigger(caplog):
    """AC2: the lease-active retry path names its trigger explicitly."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    cfg = _cfg(max_wait=0.05)
    request = _DummyRequest(headers=dict(PIN_LOCAL_HEADERS))

    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(1, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
    ):
        await provider._maybe_queue_for_local_slot(
            cfg, 1, 1, request, {}, {}, {}, "s2",
            trigger="local_lease_active",
        )

    assert "trigger=local_lease_active" in _wait_lines(caplog)[-1]
    assert provider._queue_trigger_from_request(request) == "local_lease_active"


def _wait_returning(cause: str):
    """A ``wait_for_local_slot`` stand-in that reports *cause* via cause_out."""

    async def _wait(*_args, cause_out=None, **_kwargs):
        if cause_out is not None:
            cause_out.append(cause)
        return None

    return _wait


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cause", ["queue_wait_expired", "queue_depth_exceeded"]
)
async def test_fallback_wait_stamps_the_explicit_abandon_cause(cause):
    """AC1: the queue's reported abandon cause is stamped on the request so the
    fallback line logs it verbatim (never re-derived from ``queued_duration``)."""
    cfg = _cfg(max_wait=0.05)
    request = _DummyRequest(headers=dict(PIN_LOCAL_HEADERS))

    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(1, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
        patch(
            "proxy.contention_queue.wait_for_local_slot",
            new=_wait_returning(cause),
        ),
    ):
        action, _, _ = await provider._maybe_queue_for_local_slot(
            cfg, 1, 1, request, {}, {}, {}, "s2",
        )

    assert action == "fallback"
    assert provider._queue_cause_from_request(request) == cause


# ---------------------------------------------------------------------------
# F3 — the contention-queue refusal releases the slot candidate
# (LP-0MW959PWL001WYSM AC2c)
#
# Candidate-first admission acquires a slot before the verdict, and the queue
# decision point runs the same ladder through ``_queue_context_bypass``. A
# refusal *here* is the contention-queue rung of the release contract: the
# queue never dispatches, so the candidate the bypass mirror acquired must be
# handed back rather than left behind as fabricated occupancy.
# ---------------------------------------------------------------------------


def _candidate_cfg(max_wait: float = 0.1) -> dict:
    """``_cfg`` plus the slot bookkeeping a candidate needs (AC2a)."""
    cfg = _cfg(max_wait=max_wait)
    cfg["server"]["session_slot_save_path"] = "/tmp/slots"
    return cfg


def _pool_size(cfg: dict) -> int:
    import proxy.session as session_registry

    return session_registry.candidate_pool_size(cfg["server"])


@pytest.mark.asyncio
async def test_queue_fallback_releases_the_refused_candidate():
    """The wait expiring is a refusal: the queued candidate is released."""
    import proxy.session as session_registry

    cfg = _candidate_cfg(max_wait=0.05)
    candidate = session_registry.acquire_slot_candidate(
        "s2", endpoint="", pool_size=_pool_size(cfg)
    )
    assert candidate is not None

    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(1, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
    ):
        action, reason, elapsed = await provider._maybe_queue_for_local_slot(
            cfg, 1, 1, _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)), {}, {}, {}, "s2",
        )

    assert action == "fallback"
    assert elapsed is not None
    assert dict(session_registry._slot_owners) == {}


@pytest.mark.asyncio
async def test_queue_admission_refusal_releases_the_refused_candidate(caplog):
    """The guard refusing admission is a refusal: the candidate is released.

    The bypass mirror admits (so a candidate is held), then the prefill-ETA
    guard refuses local — the request never dispatches, so the candidate must
    come back with the guard's reason.
    """
    import logging

    import proxy.session as session_registry

    class _Refusal:
        """A guard verdict: refused, with the reason the release must name.

        Carries the pricing fields the queue's own-evidence helper reads off a
        guard decision (``None`` = not priced, which is what an uncalibrated
        guard reports).
        """

        admit = False
        reason = "prefill_budget_exceeded"
        new_tokens = None
        budget_tokens = None
        eta_prefill_seconds = None
        rate_bucket = None

    cfg = _candidate_cfg()
    candidate = session_registry.acquire_slot_candidate(
        "s2", endpoint="", pool_size=_pool_size(cfg)
    )
    assert candidate is not None

    caplog.set_level(logging.INFO, logger="llama-proxy")
    with (
        patch("proxy.provider._get_local_concurrency_info", _Concurrency(1, 1)),
        patch(
            "proxy.provider._queue_context_bypass",
            new=AsyncMock(return_value=(False, None)),
        ),
        patch(
            "proxy.provider._prefill_admission_guard",
            new=AsyncMock(return_value=_Refusal()),
        ),
    ):
        action, reason, _elapsed = await provider._maybe_queue_for_local_slot(
            cfg, 1, 1, _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)), {}, {}, {}, "s2",
        )

    # Either queue-refusal exit ends the local route without a dispatch; the
    # stub resolves to the plain admission refusal (the pin-local 429 needs a
    # deferrable capacity verdict, which this stub does not carry).
    assert action == "admission_reject"
    assert reason == "prefill_budget_exceeded"
    assert dict(session_registry._slot_owners) == {}
    assert "candidate_released reason=prefill_budget_exceeded" in caplog.text
    assert "abandoned_slot_recorded" not in caplog.text
