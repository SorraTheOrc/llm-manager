
# <!-- REFACTOR-LP-0MWJSK4SU003JE7A
# smell: naming
# severity: medium
# description: Variable `_BUILDER_KWARGS` in function should be lowercase
# -->
"""Atomic local-admission reservations + explicit fallback intent
(LP-0MVIKPCSG002B0NL).

Covers:

- AC1: reserve returns a ticket when the occupancy-aware projected wait fits
  the budget, and a follow-up request with the ticket dispatches local without
  queueing (no ``contention_queue_wait`` log for that request).
- AC2: reserve returns 429 with ``reason``/``queue_eta_s``/``budget_s``/
  ``retry_after_s`` when the projected wait exceeds the budget; the refused
  request never enters the contention queue.
- AC3: an expired or cancelled ticket is not honoured (falls back to the
  ordinary path); a cancelled reservation releases the gate for the next
  ticket.
- AC4: ``X-Local-Preference: local-only`` turns a would-be remote fallback
  into the retryable 429, even while remote providers are available.
- AC5: ``remote-ok`` keeps the local route ("local allowed, remote
  acceptable") and never waits for it.
- AC6: route headers ``X-Local-Route: local|remote|refused`` and
  ``X-Local-Fallback-Reason``.
- AC7: the reserve verdict and the admission-guard verdict are computed by the
  same function — identical outcomes for identical inputs.
- AC8: fail-open/backcompat — unknown preference values, missing fields and a
  missing ticket behave exactly as today; an uncalibrated reserve admits.

The single-implementation contract (LP-0MVSMROLM005RO71, parent AC1) is pinned
at the end of this module: ``provider.py`` must call
``admission_reserve.local_capacity_verdict`` once per refusal — the remote-first
cycle, the local-first cycle (choke point and ``refused_local_only`` branch)
and the refusal builder all route through it — and must never re-derive the
verdict. A spy replaces the helper with a sentinel-returning wrapper, so a
second reason table in ``provider.py`` shows up as a missing call and a 429
body that does not carry the sentinel.
"""

from __future__ import annotations

import ast
import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, patch

import proxy.provider as provider
import pytest
from fastapi import Response
from starlette.datastructures import Headers

from proxy import admission_reserve, contention_queue, prefill_eta, priority

#: Tokens whose calibrated own-ETA (~56.2 s) fits the 60 s budget while the
#: projected wait with one occupant (~112.4 s) does not (same fixture as the
#: occupancy test).
_TOKENS = 12_000
_BUDGET = 60.0


class _DummyRequest:
    """Minimal request stub (matches the admission-guard test helpers)."""

    def __init__(self, body: bytes = b'{"model":"test"}', headers: dict | None = None):
        self._body = body
        self.headers = headers or {}
        self.method = "POST"
        self.url = type("U", (), {"path": "/v1/chat/completions"})()

    async def body(self):
        return self._body


class _MutableConcurrency:
    """Mutable ``_get_local_concurrency_info`` stand-in."""

    def __init__(self, active: int = 0, max_: int = 1):
        self.active = active
        self.max = max_

    def __call__(self, config, endpoint=None) -> tuple[int, int]:
        return (self.active, self.max)


def _ok_response() -> Response:
    return Response(
        content=json.dumps({"choices": [{"message": {"content": "ok"}}]}),
        status_code=200,
        media_type="application/json",
    )


def _cfg(**server_overrides) -> dict:
    server = {
        "session_slot_pool_size": 1,
        "contention_queue_policy": "queue",
        "contention_queue_max_wait_seconds": 60,
        "contention_queue_max_depth": 4,
        # This module pins the BUDGET refusal (60 s) and its payload/reason.
        # The deadline bound is occupancy-inclusive too (LP-0MVOFVCA2008DQVE),
        # so keep it clear of the ~112 s projected wait: otherwise the
        # deadline would dominate the reason and these assertions would stop
        # testing the budget path they name.
        "local_prefill_deadline_seconds": 300,
    }
    server.update(server_overrides)
    return {"provider_cooldown_seconds": 60, "server": server}


@pytest.fixture(autouse=True)
def _clean_state():
    contention_queue.reset()
    prefill_eta.reset()
    admission_reserve.reset()
    yield
    contention_queue.reset()
    prefill_eta.reset()
    admission_reserve.reset()


def _seed_calibration(
    tokens: int = _TOKENS, ms_per_token: float = 3.9, count: int = 6
) -> None:
    for _ in range(count):
        prefill_eta.record_dispatch_sample("Qwen3", tokens, 0.0, tokens * ms_per_token)
        # Q410 AC2 re-basis: cold measured sample (processed = tokens).
        prefill_eta.record_cold_measured_sample(
            "Qwen3", tokens, 0.0, tokens, tokens * ms_per_token
        )


@contextmanager
def _estimate_patches(tokens: int = _TOKENS, cached_ratio: float = 0.0):
    with (
        patch(
            "proxy.provider._estimate_effective_prompt_tokens_for_routing",
            new=AsyncMock(return_value=tokens),
        ),
        patch("proxy.provider._get_tokenizer_for_model", lambda *_: (None, 1.0)),
        patch("proxy.provider._should_skip_local", lambda *a, **k: (False, None)),
        patch("proxy.provider._get_cached_ratio", lambda *_: cached_ratio),
    ):
        yield


# ---------------------------------------------------------------------------
# AC1 — reserve end-to-end (ticket → follow-up dispatch, no queueing)
# ---------------------------------------------------------------------------

def test_reserve_returns_ticket_when_projected_wait_fits_budget():
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "session_id": "s-1"},
        _cfg(),
        model="Qwen3",
        busy_slots=0,
    )

    assert status == 200
    assert payload["admit"] is True
    assert payload["reservation_id"]
    assert payload["ttl_s"] == admission_reserve.DEFAULT_RESERVE_TTL_SECONDS


@pytest.mark.asyncio
async def test_follow_up_with_ticket_dispatches_local_without_queueing(caplog):
    """AC1 end-to-end: the ticket bypasses admission re-check and the queue."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration()
    # Gate is occupied (busy=1 ⇒ projected 112 s > budget), so without the
    # ticket this request would be refused. The ticket was reserved for an
    # idle gate (busy=0 ⇒ own ETA 56.2 s < budget) and is honoured now.
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "session_id": "s-1"},
        _cfg(),
        model="Qwen3",
        busy_slots=0,
    )
    assert status == 200

    # The reservation API is the pin-local path: a ticket asks for local, so
    # the follow-up carries the pin-local value explicitly. A headerless
    # request now resolves to ``remote-ok`` and declines before consuming the
    # ticket (LP-0MVUH9PUU005HVS4 AC1/AC21).
    request = _DummyRequest(
        headers={
            "X-Local-Reservation": payload["reservation_id"],
            "X-Local-Preference": "local-preferred",
        }
    )
    with (
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _estimate_patches(),
    ):
        action, reason, elapsed = await provider._maybe_queue_for_local_slot(
            _cfg(),
            1,
            1,
            request,
            {},
            {},
            {"name": "local-llama", "llama_model": "Qwen3"},
            "s-1",
            priority="low",
        )

    assert action == "dispatch"
    assert reason == "reserved"
    assert elapsed == 0.0
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_reserve_claimed" in messages
    assert "contention_queue_wait" not in messages, "reserved dispatch must not queue"
    # Single-use: the ticket is consumed by the honoured follow-up.
    assert admission_reserve.peek(payload["reservation_id"]) is None


@pytest.mark.asyncio
async def test_three_dispatched_panes_each_claim_their_ticket_once(caplog):
    """AC2/AC4 (LP-0MXRHA6FE004T3X6): ≥3 dispatches, one claim per ticket.

    Each dispatch reserves a ticket from the same dispatcher client (so the
    previous ticket is consumed before the next is minted) and the pane's
    first request carries it. The proxy must log exactly one
    ``local_admission_reserve_claimed`` per pane.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration()
    claimed_tickets: list[str] = []
    with (
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _estimate_patches(),
    ):
        for index in range(3):
            status, payload = admission_reserve.reserve(
                {"estimated_tokens": _TOKENS, "priority": "medium"},
                _cfg(),
                model="Qwen3",
                busy_slots=0,
                client_key="192.168.0.191",
            )
            assert status == 200, payload
            ticket = payload["reservation_id"]
            assert "reused" not in payload, "a consumed ticket must not be reused"
            session_id = f"pane-{index}"
            request = _DummyRequest(
                headers={
                    "X-Local-Reservation": ticket,
                    "X-Local-Preference": "local-preferred",
                }
            )
            action, reason, elapsed = await provider._maybe_queue_for_local_slot(
                _cfg(),
                1,
                1,
                request,
                {},
                {},
                {"name": "local-llama", "llama_model": "Qwen3"},
                session_id,
                priority="low",
            )
            assert (action, reason, elapsed) == ("dispatch", "reserved", 0.0)
            claimed_tickets.append(ticket)

    assert len(set(claimed_tickets)) == 3
    claimed_lines = [
        r.getMessage()
        for r in caplog.records
        if "local_admission_reserve_claimed" in r.getMessage()
    ]
    assert len(claimed_lines) == 3
    assert len({line.split("ticket=")[1].split()[0] for line in claimed_lines}) == 3
    assert admission_reserve.stats()["reserved_used"] == 3


# ---------------------------------------------------------------------------
# AC2 — reserve refusal (429 with reasons; never enters the queue)
# ---------------------------------------------------------------------------

def test_reserve_refuses_with_full_payload_when_wait_exceeds_budget():
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "session_id": "s-1"},
        _cfg(),
        model="Qwen3",
        busy_slots=1,  # occupied gate ⇒ projected ~112 s > 60 s budget
    )

    assert status == 429
    assert payload["admit"] is False
    assert payload["reason"] == "eta_exceeds_budget"
    assert payload["queue_eta_s"] > _BUDGET
    assert payload["budget_s"] == _BUDGET
    assert isinstance(payload["retry_after_s"], int)
    assert payload["retry_after_s"] >= 1


def test_reserve_prices_against_the_shipped_swept_budget():
    """AC2: ``/llama/local/reserve`` compares against the shipped 30 s budget.

    The same 12k-token request that fits a 60 s budget is refused once the
    shipped 30 s budget applies, so the reservation endpoint and the admission
    guard share one number (``prefill_eta.wait_budget_seconds`` reading
    ``proxy/config.yaml``) rather than a per-call default.

    The shipped config now runs with the free-gate eligibility rung enabled
    (``local_admission_guard_free_gate_deadline_budget: true``, operator
    decision LP-0MVXZWF7A002TUO1): at a FREE prefill gate the
    deadline-relative safety budget (0.95 x 120 s = 114 s, shipped) governs
    instead of the queue budget, so the same request the swept budget refuses
    is admitted — the accepted ``admitted_and_doomed`` trade. The queue-budget
    sharing invariant is therefore exercised under the rung's documented
    rollback (knob off); the shipped rung-on free-gate behaviour is asserted
    as the admit leg.
    """
    from config_test_utils import get_merged_config

    _seed_calibration()
    shipped_server = get_merged_config("fast")["server"]

    # Shipped (rung ON), free gate: the deadline-relative safety budget
    # (114 s) admits the ~56 s request — the accepted trade of
    # LP-0MVXZWF7A002TUO1.
    status_on, payload_on = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "session_id": "s-rung-on"},
        {"server": shipped_server},
        model="Qwen3",
        busy_slots=0,
    )

    assert status_on == 200, payload_on
    assert payload_on["admit"] is True

    # Rollback (rung OFF): the shipped swept 30 s budget refuses the same
    # request, so the reservation endpoint and the admission guard share one
    # config number (not a per-call default).
    rollback_server = {
        **shipped_server,
        "local_admission_guard_free_gate_deadline_budget": False,
    }
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "session_id": "s-1"},
        {"server": rollback_server},
        model="Qwen3",
        busy_slots=0,
    )

    assert status == 429, payload
    assert payload["admit"] is False
    assert payload["budget_s"] == 30.0

    # Control: the identical request admits under the pre-sweep 60 s budget,
    # so the refusal above is the swept value, not the calibration.
    status_control, payload_control = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "session_id": "s-2"},
        {
            "server": {
                **rollback_server,
                "contention_queue_max_wait_seconds": 60,
            }
        },
        model="Qwen3",
        busy_slots=0,
    )

    assert status_control == 200, payload_control
    assert payload_control["admit"] is True


@pytest.mark.asyncio
async def test_refused_reserve_request_never_enters_the_contention_queue(caplog):
    """AC2 end-to-end: a refused refund request has no queue side effects."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS}, _cfg(), model="Qwen3", busy_slots=1
    )
    assert status == 429
    assert "reservation_id" not in payload
    assert contention_queue.queue_depth() == 0
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_reserve admit=false reason=eta_exceeds_budget" in messages


# ---------------------------------------------------------------------------
# AC3 — TTL and cancellation
# ---------------------------------------------------------------------------

def test_expired_ticket_is_not_honoured(monkeypatch):
    import proxy.admission_reserve as ar_mod

    # Ticket created at monotonic 0 with a 2 s TTL.
    admission_reserve._reservations["t-expired"] = admission_reserve.Reservation(
        ticket_id="t-expired",
        estimated_tokens=_TOKENS,
        cached_ratio=0.0,
        priority=None,
        provider="Qwen3",
        session_id=None,
        created_at=0.0,
        ttl_seconds=2.0,
    )
    monkeypatch.setattr(ar_mod.time, "monotonic", lambda: 1.0)
    assert ar_mod.peek("t-expired") is not None, "ticket valid inside its TTL"

    # Fast-forward past the TTL: the ticket must not be honoured.
    monkeypatch.setattr(ar_mod.time, "monotonic", lambda: 3.0)
    assert ar_mod.peek("t-expired") is None, "expired ticket must not be honoured"
    assert ar_mod.claim("t-expired") is None, "expired claim falls back (AC3)"


def test_claim_of_expired_ticket_counts_expiry_without_raising(monkeypatch):
    """LP-0MVJXC9MK003UET8: the expired-claim branch must not raise F823.

    ``claim()`` incremented the module-global ``_expired`` without declaring
    it ``global``, so the branch made ``_expired`` a local read-before-
    assignment (``UnboundLocalError``). The race is real: a ticket can expire
    between ``_prune_expired()`` and the ``is_expired()`` check, because both
    sample ``time.monotonic()``. Drive that exact interleaving by having the
    first monotonic read (inside ``_prune_expired``) land inside the TTL and
    the second (inside ``claim``) land past it.
    """
    import proxy.admission_reserve as ar_mod

    admission_reserve._reservations["t-race"] = admission_reserve.Reservation(
        ticket_id="t-race",
        estimated_tokens=_TOKENS,
        cached_ratio=0.0,
        priority=None,
        provider="Qwen3",
        session_id=None,
        created_at=0.0,
        ttl_seconds=2.0,
    )
    before = admission_reserve.stats()["reserved_expired"]
    # monotonic() is called by _prune_expired (t=1.0, inside the 2 s TTL) and
    # then by Reservation.is_expired() inside claim (t=3.0, past it).
    readings = iter([1.0, 3.0])
    monkeypatch.setattr(ar_mod.time, "monotonic", lambda: next(readings, 3.0))

    assert admission_reserve.claim("t-race") is None, (
        "an expired claim must fall back to the ordinary path"
    )
    assert admission_reserve.stats()["reserved_expired"] == before + 1, (
        "the expiry must be counted in the reserved_expired stat"
    )


def test_cancelled_ticket_is_not_honoured_and_releases_the_gate():
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "session_id": "s-1"},
        _cfg(),
        model="Qwen3",
        busy_slots=0,
    )
    ticket = payload["reservation_id"]

    cancel_status, cancel_payload = admission_reserve.cancel(ticket)
    assert cancel_status == 200
    assert cancel_payload["cancelled"] is True
    assert admission_reserve.peek(ticket) is None

    # The next client can reserve again (the gate claim was released).
    status2, payload2 = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "session_id": "s-2"},
        _cfg(),
        model="Qwen3",
        busy_slots=0,
    )
    assert status2 == 200
    assert payload2["reservation_id"] != ticket


def test_cancel_unknown_ticket_returns_404():
    status, payload = admission_reserve.cancel("does-not-exist")
    assert status == 404
    assert payload["cancelled"] is False


# ---------------------------------------------------------------------------
# Reserve-ticket retry storm (LP-0MXRHA6FE004T3X6): pending-ticket idempotency
#
# The dispatcher retried reserve every tick while its previous ticket was
# unused, minting hundreds of 10 s tickets per hour that no pane ever claimed.
# A repeated reserve for the SAME caller and request signature must return the
# outstanding pending ticket instead of minting another, and a consumed /
# cancelled ticket must release the key so the next real dispatch gets a fresh
# ticket.
# ---------------------------------------------------------------------------

def test_repeated_reserve_from_same_client_reuses_pending_ticket(caplog):
    """AC3 (LP-0MXRHA6FE004T3X6): no new grant while a ticket is pending."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration()
    body = {"estimated_tokens": _TOKENS, "priority": "medium"}

    first_status, first = admission_reserve.reserve(
        body, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )
    assert first_status == 200, first
    issued_after_first = admission_reserve.stats()["reserved_issued"]

    second_status, second = admission_reserve.reserve(
        body, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )

    assert second_status == 200, second
    assert second["admit"] is True
    assert second["reservation_id"] == first["reservation_id"]
    assert second["reused"] is True
    # A reuse is not a new grant: the issued counter and the grant log line
    # must not grow, so ticket grants/h track real dispatches.
    assert admission_reserve.stats()["reserved_issued"] == issued_after_first
    messages = [r.getMessage() for r in caplog.records]
    assert sum("local_admission_reserve admit=true" in m for m in messages) == 1
    assert any("local_admission_reserve reused=true" in m for m in messages)


def test_repeated_reserve_after_ttl_refreshes_pending_ticket(monkeypatch):
    """A slow retry after the 10 s TTL revives the SAME pending ticket."""
    import proxy.admission_reserve as ar_mod

    _seed_calibration()
    clock = [1_000.0]
    monkeypatch.setattr(ar_mod.time, "monotonic", lambda: clock[0])
    body = {"estimated_tokens": _TOKENS, "priority": "medium"}

    first_status, first = admission_reserve.reserve(
        body, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )
    assert first_status == 200, first
    issued_after_first = admission_reserve.stats()["reserved_issued"]

    clock[0] += admission_reserve.DEFAULT_RESERVE_TTL_SECONDS + 1.0
    second_status, second = admission_reserve.reserve(
        body, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )

    assert second_status == 200, second
    assert second["reservation_id"] == first["reservation_id"]
    assert second["reused"] is True
    assert admission_reserve.stats()["reserved_issued"] == issued_after_first
    assert admission_reserve.stats()["reserved_expired"] == 0
    # The revived ticket is live again under the same id and is single-use.
    claimed = admission_reserve.claim(first["reservation_id"])
    assert claimed is not None
    assert claimed.ticket_id == first["reservation_id"]


def test_reserve_after_claim_mints_a_new_ticket():
    """A consumed ticket releases the idempotency key for the next dispatch."""
    _seed_calibration()
    body = {"estimated_tokens": _TOKENS, "priority": "medium"}

    _, first = admission_reserve.reserve(
        body, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )
    assert admission_reserve.claim(first["reservation_id"]) is not None

    status, second = admission_reserve.reserve(
        body, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )

    assert status == 200, second
    assert second["reservation_id"] != first["reservation_id"]
    assert "reused" not in second
    assert admission_reserve.stats()["reserved_issued"] == 2


def test_reserve_after_cancel_mints_a_new_ticket():
    """A cancelled ticket must not be handed back to a later real dispatch."""
    _seed_calibration()
    body = {"estimated_tokens": _TOKENS, "priority": "medium"}

    _, first = admission_reserve.reserve(
        body, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )
    cancel_status, _ = admission_reserve.cancel(first["reservation_id"])
    assert cancel_status == 200

    status, second = admission_reserve.reserve(
        body, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )

    assert status == 200, second
    assert second["reservation_id"] != first["reservation_id"]
    assert "reused" not in second
    assert admission_reserve.stats()["reserved_issued"] == 2


def test_reserve_distinct_request_signature_or_client_is_not_reused():
    """Different callers or request signatures still get their own tickets."""
    _seed_calibration()
    base = {"estimated_tokens": _TOKENS, "priority": "medium"}

    _, first = admission_reserve.reserve(
        base, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )
    _, other_client = admission_reserve.reserve(
        base, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.200"
    )
    _, other_size = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS + 100, "priority": "medium"},
        _cfg(),
        model="Qwen3",
        busy_slots=0,
        client_key="192.168.0.191",
    )

    assert other_client["reservation_id"] != first["reservation_id"]
    assert other_size["reservation_id"] != first["reservation_id"]
    assert admission_reserve.stats()["reserved_issued"] == 3


def test_pending_ticket_is_reissued_after_the_reuse_window(monkeypatch):
    """A long-idle pending key lapses instead of pinning one ticket forever."""
    import proxy.admission_reserve as ar_mod

    _seed_calibration()
    clock = [1_000.0]
    monkeypatch.setattr(ar_mod.time, "monotonic", lambda: clock[0])
    body = {"estimated_tokens": _TOKENS, "priority": "medium"}

    _, first = admission_reserve.reserve(
        body, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )
    clock[0] += admission_reserve.PENDING_REUSE_WINDOW_SECONDS + 1.0
    status, second = admission_reserve.reserve(
        body, _cfg(), model="Qwen3", busy_slots=0, client_key="192.168.0.191"
    )

    assert status == 200, second
    assert second["reservation_id"] != first["reservation_id"]
    assert "reused" not in second
    assert admission_reserve.stats()["reserved_issued"] == 2


def test_missing_ticket_header_takes_the_ordinary_path():
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS}, _cfg(), model="Qwen3", busy_slots=0
    )
    # A follow-up WITHOUT the header has no reservation.
    assert admission_reserve.claim(None) is None


# ---------------------------------------------------------------------------
# AC7 — single estimator: reserve verdict == guard verdict
# ---------------------------------------------------------------------------

def test_reserve_verdict_matches_admission_guard_for_identical_inputs():
    _seed_calibration()
    for busy in (0, 1):
        reserve_status, reserve_payload = admission_reserve.reserve(
            {"estimated_tokens": _TOKENS}, _cfg(), model="Qwen3", busy_slots=busy
        )
        guard = prefill_eta.evaluate_admission(
            _cfg(), "Qwen3", _TOKENS, 0.0, "medium", busy_slots=busy
        )
        assert reserve_status == (200 if guard.admit else 429)
        if guard.admit:
            assert reserve_payload["admit"] is True
        else:
            assert reserve_payload["reason"] == guard.reason
            assert reserve_payload["queue_eta_s"] == pytest.approx(
                guard.projected_wait_seconds, abs=0.1
            )


# ---------------------------------------------------------------------------
# AC8 — fail-open / backcompat
# ---------------------------------------------------------------------------

def test_reserve_missing_or_invalid_fields_are_400():
    status, payload = admission_reserve.reserve({}, _cfg())
    assert status == 400
    assert "estimated_tokens" in payload.get("error", "")

    status, payload = admission_reserve.reserve(
        {"estimated_tokens": -5}, _cfg()
    )
    assert status == 400


def test_uncalibrated_reserve_admits_even_with_full_occupancy():
    # No samples seeded ⇒ inert guard ⇒ admit (never reject on a guess).
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS}, _cfg(), model="Qwen3", busy_slots=8
    )
    assert status == 200
    assert payload["admit"] is True
    assert payload["reservation_id"]
    # The verdict's reason shows the guard was inert, not calibrated.
    decision = prefill_eta.evaluate_admission(
        _cfg(), "Qwen3", _TOKENS, 0.0, None, busy_slots=8
    )
    assert decision.admit is True
    assert decision.reason == "insufficient_samples"


def test_unknown_preference_value_falls_back_to_remote_ok():
    """An unknown value resolves to the default, which is ``remote-ok``.

    LP-0MVUH9PUU005HVS4 AC1/AC21: the default is no longer ``prefer-local``.
    An unknown value stays additive (no ``400``) and inherits the default's
    keep-local/no-queue behaviour.
    """
    assert (
        admission_reserve.parse_preference({"X-Local-Preference": "purple"})
        == "remote-ok"
    )
    assert (
        admission_reserve.parse_preference({"X-Local-Preference": "PURPLE"})
        == "remote-ok"
    )
    assert admission_reserve.parse_preference({}) == "remote-ok"
    assert (
        admission_reserve.parse_preference({"X-Local-Preference": "remote-ok"})
        == "remote-ok"
    )


# ---------------------------------------------------------------------------
# Preference vocabulary: local-preferred is canonical, local-only is the alias
# (LP-0MVSHWYVE005MS16)
# ---------------------------------------------------------------------------

def test_local_preferred_parses():
    """AC1: the new canonical pin-local value parses to itself."""
    assert admission_reserve.PREF_LOCAL_PREFERRED == "local-preferred"
    assert (
        admission_reserve.parse_preference(
            {"x-local-preference": "local-preferred"}
        )
        == "local-preferred"
    )
    # AC3: the *value* is case-insensitive, exactly as before the rename.
    assert (
        admission_reserve.parse_preference(
            {"X-Local-Preference": "LOCAL-PREFERRED"}
        )
        == "local-preferred"
    )


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({"x-local-preference": "local-only"}, id="lower"),
        pytest.param({"X-Local-Preference": "Local-Only"}, id="mixed-case"),
        pytest.param(
            Headers({"X-LOCAL-PREFERENCE": "LOCAL-ONLY"}), id="starlette-headers"
        ),
    ],
)
def test_retired_local_only_raises_instead_of_normalising(headers):
    """LP-0MVUH9PAZ002UAPA AC1/AC4: the withdrawn value fails closed.

    Before the retirement the value normalised to ``local-preferred`` in any
    header/value case; now it raises :class:`LocalPreferenceRetiredError` in every
    case. The two failures this pins are the ones the work item names: a silent
    demotion to ``local-preferred`` (a policy the client may not have asked for)
    and a silent resolution to the default (which lets a cost-capped client be
    billed — LP-0MVNU2KTK009D4AG).
    """
    with pytest.raises(admission_reserve.LocalPreferenceRetiredError) as excinfo:
        admission_reserve.parse_preference(headers)
    assert excinfo.value.value == "local-only", (
        "the error must name the retired value it received, got "
        f"{excinfo.value.value!r}"
    )
    assert excinfo.value.successors == ("local-preferred",), (
        "the error must name the live successor, got "
        f"{excinfo.value.successors!r}"
    )


def test_retired_local_only_body_is_stable_and_actionable():
    """The rejection body is a client contract: ``error``/``code``/``detail``.

    ``code`` is the machine-readable branch point, ``detail`` names the live
    successor *and* tells a zero-remote-spend client that the guarantee is a
    chain property rather than a preference value (parent AC1).
    """
    exc = admission_reserve.LocalPreferenceRetiredError("local-only", ("local-preferred",))
    body = admission_reserve.retired_preference_body(exc)
    assert set(body) == {"error", "code", "detail"}, sorted(body)
    assert body["code"] == admission_reserve.RETIRED_PREFERENCE_CODE
    assert "local-preferred" in body["detail"]
    assert "local-only" in body["detail"]
    assert "chain" in body["detail"]


def test_retired_table_and_canonical_set_cannot_drift():
    """The retirement is a table entry, not a stray literal (AC4)."""
    assert admission_reserve.LEGACY_PREFERENCE_ALIASES == {}, (
        "no live value is normalised any more: the last alias (local-only) is "
        f"retired; got {admission_reserve.LEGACY_PREFERENCE_ALIASES!r}"
    )
    assert admission_reserve.RETIRED_PREFERENCES == {
        "local-only": ("local-preferred",),
        "prefer-local": ("local-preferred", "remote-ok"),
    }, "the retired table is the single source of the successors"
    assert admission_reserve.VALID_PREFERENCES == ("local-preferred", "remote-ok")
    assert "local-only" not in admission_reserve.VALID_PREFERENCES, (
        "a retired value is not a canonical value"
    )
    assert "prefer-local" not in admission_reserve.VALID_PREFERENCES, (
        "the second retired value is not a canonical value either"
    )
    for successors in admission_reserve.RETIRED_PREFERENCES.values():
        assert successors, "a retired value must name at least one successor"
        assert set(successors) <= set(admission_reserve.VALID_PREFERENCES), (
            f"every successor must be live, got {successors!r}"
        )


@pytest.mark.asyncio
async def test_retired_value_logs_one_warning_per_rejection(caplog):
    """AC3: one attributable WARNING per rejection, never one per decision.

    The line names the retired value, its live successor and the session id, so
    a deployed client still on the withdrawn spelling is identifiable from
    ``proxy.log`` alone (parent AC2). The rejection is returned before the
    routing cycles run, so a request cannot produce a second line.
    """
    caplog.set_level(logging.WARNING, logger="llama-proxy")

    result = await provider.proxy_with_fallback(
        _DummyRequest(
            headers={
                "x-local-preference": "local-only",
                "X-Session-ID": "sess-retired-1",
            }
        ),
        "v1/chat/completions",
        {"providers": [], "aliases": ["hybrid*"]},
        _cfg(),
    )

    assert result.status_code == 400
    retired_lines = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert len(retired_lines) == 1, (
        "exactly one WARNING per rejection; got " f"{retired_lines!r}"
    )
    line = retired_lines[0]
    assert "local-only" in line, f"the line must name the retired value: {line!r}"
    assert "local-preferred" in line, f"the line must name the successor: {line!r}"
    assert "sess-retired-1" in line, f"the line must name the session: {line!r}"

    # The liveness half: the retired value never becomes a live preference.
    first = provider._request_local_preference(
        _DummyRequest(headers={"x-local-preference": "local-preferred"})
    )
    second = priority.local_preference_for_request(
        _DummyRequest(headers={"x-local-preference": "local-preferred"})
    )
    assert first == second == "local-preferred"


def test_canonical_preference_logs_no_warning(caplog):
    """AC3: only a retired value is rejected — live values stay quiet."""
    for value in ("local-preferred", "remote-ok"):
        request = _DummyRequest(headers={"x-local-preference": value})
        with caplog.at_level(logging.WARNING, logger="llama-proxy"):
            provider._request_local_preference(request)
        deprecations = [
            record.getMessage()
            for record in caplog.records
            if record.levelno == logging.WARNING
        ]
        assert deprecations == [], (
            f"{value!r} is canonical and must not log a deprecation; got "
            f"{deprecations!r}"
        )
        caplog.clear()


#: The preference vocabulary values that must exist in exactly one module.
_PREFERENCE_LITERALS = {
    "local-only",
    "local-preferred",
    "prefer-local",
    "remote-ok",
}

_PROXY_PACKAGE = Path(__file__).resolve().parents[1] / "proxy"


def test_single_preference_vocabulary_source():
    """AC4: one module owns the vocabulary and the parser.

    Every string constant that *is* a preference value (equality, not
    substring — log and refusal messages legitimately mention the wire values)
    must live in ``admission_reserve.py``, and no other module may define a
    second ``parse_preference``. ``test_*.py`` modules inside the package are
    fixtures, not production code (``test_home_page.py`` uses ``local-only`` as
    a *provider name*).
    """
    sources = [
        path
        for path in sorted(_PROXY_PACKAGE.glob("*.py"))
        if not path.name.startswith("test_")
    ]
    assert sources, f"no production modules found under {_PROXY_PACKAGE}"

    stray_literals: list[str] = []
    stray_parsers: list[str] = []
    for source in sources:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in _PREFERENCE_LITERALS
                and source.name != "admission_reserve.py"
            ):
                stray_literals.append(f"{source.name}:{node.lineno} {node.value!r}")
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "parse_preference"
                and source.name != "admission_reserve.py"
            ):
                stray_parsers.append(f"{source.name}:{node.lineno}")

    assert stray_literals == [], (
        "preference literals must only exist in admission_reserve.py (import "
        f"the constants instead); found {stray_literals}"
    )
    assert stray_parsers == [], (
        "admission_reserve.parse_preference() is the only parser; found a "
        f"second definition at {stray_parsers}"
    )


def test_dry_run_returns_verdict_without_claiming():
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "dry_run": True},
        _cfg(),
        model="Qwen3",
        busy_slots=0,
    )
    assert status == 200
    assert payload["dry_run"] is True
    assert "reservation_id" not in payload


# ---------------------------------------------------------------------------
# AC4 — local-only: 429 instead of remote fallback (remotes available)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("preference", ["local-preferred"], ids=["canonical"])
async def test_pin_local_refuses_429_when_guard_would_fall_back_remote(
    preference, caplog
):
    """AC4/AC5: with remotes available, a pin-local request yields 429.

    ``local-preferred`` is now the **only** pin-local spelling: the retired
    ``local-only`` is a ``400`` before routing (LP-0MVUH9PAZ002UAPA), so it can
    no longer be parametrised here — no demotion to ``prefer-local``, no silent
    remote fall-through.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration()
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    config = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {"name": "remote-fallback", "type": "remote",
             "endpoint": "https://api.example.com/v1"},
        ],
        "aliases": ["hybrid*"],
    }
    request = _DummyRequest(headers={"X-Local-Preference": preference})
    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _estimate_patches(),
    ):
        result = await provider.proxy_with_fallback(
            request, "v1/chat/completions", config, _cfg()
        )

    # Occupied gate + 20k tokens ⇒ the guard refuses; a pin-local client must
    # NOT proceed to the remote provider.
    assert calls == []
    assert result.status_code == 429
    assert result.headers.get("X-Local-Route") == "refused"
    assert result.headers.get("X-Local-Fallback-Reason") == "eta_exceeds_budget"
    assert result.headers.get("Retry-After")
    assert result.headers.get("X-Local-Admission") == "reject"
    body = json.loads(result.body)
    assert body["code"] == "local_admission_reject"
    assert body["retry_after"] >= 1
    # LP-0MVNTJJGX00375VQ AC1/AC2/AC6: a pin-local refusal is a capacity/intent
    # outcome, not chain exhaustion — the remote provider above is available
    # and was never consulted (``calls == []``), so "All providers exhausted"
    # would be factually wrong.
    assert body["error"] == "Local admission refused", (
        f"the queue-path refusal must not claim exhaustion; got {body['error']!r}"
    )
    assert b"All providers exhausted" not in result.body
    assert "local-only" in body["detail"], (
        f"detail must name the pin intent; got {body['detail']!r}"
    )
    assert "refused" in body["detail"], (
        f"detail must name the guard's refusal; got {body['detail']!r}"
    )


async def _issue_pin_local_refusal(preference: str) -> tuple:
    """Issue a pin-local request the guard refuses; return ``(response, calls)``.

    The occupied gate plus a calibrated 12k-token prompt projects past the 60 s
    wait budget, so the *only* variable between calls is the wire spelling of
    the pin-local preference.
    """
    _seed_calibration()
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    config = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {
                "name": "remote-fallback",
                "type": "remote",
                "endpoint": "https://api.example.com/v1",
            },
        ],
        "aliases": ["hybrid*"],
    }
    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _estimate_patches(),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"X-Local-Preference": preference}),
            "v1/chat/completions",
            config,
            _cfg(),
        )
    return result, calls


@pytest.mark.asyncio
async def test_retired_value_rejects_before_the_capacity_refusal(caplog):
    """The retirement outranks the local-capacity refusal (AC1/AC2).

    On the *same* fixture that produces a pin-local ``429`` for the live value,
    the retired spelling answers ``400`` with no route header, no refusal
    reason, no retry story and no dispatch: the client's intent is settled
    before capacity is even consulted, so no capacity state is written for a
    request that cannot be honoured.
    """
    caplog.set_level(logging.WARNING, logger="llama-proxy")

    canonical, canonical_calls = await _issue_pin_local_refusal("local-preferred")
    assert canonical.status_code == 429
    assert canonical_calls == []

    caplog.clear()
    retired, retired_calls = await _issue_pin_local_refusal("local-only")

    assert retired.status_code == 400, (
        f"the retired value must be a 400, got {retired.status_code}"
    )
    assert retired_calls == [], (
        f"a rejected value must not reach any provider (dispatched={retired_calls!r})"
    )
    for header in ("X-Local-Route", "X-Local-Fallback-Reason", "Retry-After"):
        assert retired.headers.get(header) is None, (
            f"a pre-routing rejection must not carry {header}="
            f"{retired.headers.get(header)!r}"
        )
    body = json.loads(retired.body)
    assert body["code"] == admission_reserve.RETIRED_PREFERENCE_CODE
    assert "retryable" not in body and "verdict" not in body, sorted(body)

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1, f"one line per rejection; got {warnings!r}"
    assert "local-only" in warnings[0] and "local-preferred" in warnings[0]


@pytest.mark.asyncio
async def test_absent_header_still_falls_back_remote_when_refused(caplog):
    """The default (``remote-ok``) keeps the remote fall-through.

    LP-0MVUH9PUU005HVS4 AC1: a headerless request is no longer the historic
    ``prefer-local``; it inherits ``remote-ok``, which keeps the local route
    but steps straight to the next provider on a busy slot.
    """
    _seed_calibration()
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    config = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {"name": "remote-fallback", "type": "remote",
             "endpoint": "https://api.example.com/v1"},
        ],
        "aliases": ["hybrid*"],
    }
    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _estimate_patches(),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", config, _cfg()
        )

    assert calls == ["remote"], "remote-ok keeps the immediate remote fallback"
    assert result.status_code == 200


# ---------------------------------------------------------------------------
# AC5 — remote-ok keeps the local route and never waits for it
#
# LP-0MVUH9OYZ007GMWF AC1: the value's name is historic. It used to strip every
# local entry from the chain; it now means "local allowed, remote acceptable",
# so a free local slot is used and a busy one falls through without queueing.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_remote_ok_attempts_the_local_route_when_a_slot_is_free(caplog):
    """AC5/AC1: a free local slot is served locally under ``remote-ok``."""
    _seed_calibration()
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):  # pragma: no cover - must never run
        calls.append("remote")
        return _ok_response()

    config = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {"name": "remote-fallback", "type": "remote",
             "endpoint": "https://api.example.com/v1"},
        ],
        "aliases": ["hybrid*"],
    }
    request = _DummyRequest(headers={"X-Local-Preference": "remote-ok"})
    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _estimate_patches(),
    ):
        result = await provider.proxy_with_fallback(
            request, "v1/chat/completions", config, _cfg()
        )

    assert calls == ["local"], (
        f"remote-ok must attempt the local route (parent AC15); got {calls}"
    )
    assert result.status_code == 200
    assert result.headers.get("X-Local-Route") == "local"
    assert "X-Local-Fallback-Reason" not in result.headers, (
        "a locally served request has nothing to fall through to"
    )


@pytest.mark.asyncio
async def test_remote_ok_on_a_remote_less_chain_is_served_locally(caplog):
    """AC5/AC3: a remote-less chain is never emptied by a preference."""
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    config = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
        ],
        "aliases": ["hybrid*"],
    }
    request = _DummyRequest(headers={"X-Local-Preference": "remote-ok"})
    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _estimate_patches(),
        patch("proxy.router_helpers.evaluate_and_apply_compaction", AsyncMock()),
    ):
        result = await provider.proxy_with_fallback(
            request, "v1/chat/completions", config, _cfg()
        )

    assert calls == ["local"], (
        f"no remote tier exists to step to; the local route serves, got {calls}"
    )
    assert result.status_code == 200, (
        f"an empty chain must never be manufactured from a preference, got "
        f"{result.status_code}"
    )
    assert result.headers.get("X-Local-Route") == "local"


# ---------------------------------------------------------------------------
# AC6 — route headers
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_local_success_carries_route_local(caplog):
    _seed_calibration()
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    config = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {"name": "remote-fallback", "type": "remote",
             "endpoint": "https://api.example.com/v1"},
        ],
        "aliases": ["hybrid*"],
    }
    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _estimate_patches(tokens=2_000),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", config, _cfg()
        )

    assert calls == ["local"]
    assert result.status_code == 200
    assert result.headers.get("X-Local-Route") == "local"


@pytest.mark.asyncio
async def test_remote_success_carries_route_remote_and_reason(caplog):
    """AC6: remote-served responses carry the recorded fallback reason."""
    _seed_calibration()
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    config = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {"name": "remote-fallback", "type": "remote",
             "endpoint": "https://api.example.com/v1"},
        ],
        "aliases": ["hybrid*"],
    }
    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        # fallback policy: local slot exhausted ⇒ fall through immediately
        _estimate_patches(),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", config,
            _cfg(contention_queue_policy="fallback"),
        )

    assert calls == ["remote"]
    assert result.status_code == 200
    assert result.headers.get("X-Local-Route") == "remote"
    assert result.headers.get("X-Local-Fallback-Reason")


# ---------------------------------------------------------------------------
# Route registration (the endpoint exists and is additive)
# ---------------------------------------------------------------------------

def test_reserve_routes_are_registered():
    from proxy.handlers import router

    paths = {route.path for route in router.routes}
    assert "/llama/local/reserve" in paths
    assert "/llama/local/reserve/{reservation_id}" in paths


# ---------------------------------------------------------------------------
# Local-capacity verdict: ``deferrable`` vs ``too_large``
# (LP-0MVSHX47F003XEIZ / LP-0MVSL7QJW006OYPB)
# ---------------------------------------------------------------------------

def _admission_decision(**overrides) -> prefill_eta.AdmissionDecision:
    """Build an ``AdmissionDecision`` row without invoking the estimator.

    Defaults reproduce the observed 2026-10-28 incident shape: the priced
    own-ETA (31.7 s) fits the 60 s budget, the projection with one occupant
    (63.4 s) does not, and the prompt (6 627 new tokens) is well inside the
    25 000-token cold-prefill budget.
    """
    fields = {
        "admit": False,
        "reason": "eta_exceeds_budget",
        "eta_prefill_seconds": 31.7,
        "budget_seconds": 60.0,
        "policy": "reject",
        "calibrated": True,
        "samples": 5,
        "projected_wait_seconds": 63.4,
        "new_tokens": 6627,
        "budget_tokens": 25000,
    }
    fields.update(overrides)
    return prefill_eta.AdmissionDecision(**fields)


def test_capacity_verdict_incident_shape_is_deferrable():
    """AC1: the observed incident shape is temporal, not a size refusal."""
    decision = _admission_decision()

    verdict = admission_reserve.local_capacity_verdict(decision)
    assert verdict.verdict == admission_reserve.CAPACITY_DEFERRABLE
    assert verdict.reason == "eta_exceeds_budget"

    # The equivalent raw-input form (the direct free-slot guard path, which
    # labels the same decision ``eta_exceeds_budget_direct``).
    raw = admission_reserve.local_capacity_verdict(
        reason="eta_exceeds_budget_direct",
        new_tokens=6627,
        budget_tokens=25000,
    )
    assert raw.verdict == admission_reserve.CAPACITY_DEFERRABLE
    assert raw.reason == "eta_exceeds_budget_direct"


#: Full classification table (AC3): ``(id, reason, new_tokens,
#: budget_tokens, estimated_tokens, context_limit, expected_verdict)``.
_CAPACITY_VERDICT_ROWS = [
    # Guard temporal reasons — waiting can help.
    ("guard-budget", "eta_exceeds_budget", 6627, 25000, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    ("guard-budget-direct", "eta_exceeds_budget_direct", 6627, 25000, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    ("guard-deadline", "prefill_eta_exceeds_deadline", 6627, 25000, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    ("guard-safety-budget", "prefill_eta_exceeds_safety_budget", 6627, 25000,
     None, None, admission_reserve.CAPACITY_DEFERRABLE),
    # Non-guard temporal exits (lease / cooldown / occupancy / queue / load).
    ("lease-active", "local_lease_active", None, None, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    ("provider-cooldown", "local_provider_cooldown", None, None, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    ("busy-slots", "slot_exhaustion", None, None, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    ("queue-expiry", "fallback_after_queue", None, None, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    ("model-loading", "model_loading", None, None, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    ("stall-cooldown", "prefill_thrash_cooldown", None, None, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    ("guard-admitted", "within_budget", 6627, 25000, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    # Too large — a property of the request; waiting cannot help.
    ("cold-prefill-cap", "prefill_budget_exceeded", 30000, 25000, None, None,
     admission_reserve.CAPACITY_TOO_LARGE),
    ("context-cap", "context_too_large", None, None, None, None,
     admission_reserve.CAPACITY_TOO_LARGE),
    ("tokens-over-budget", None, 25001, 25000, None, None,
     admission_reserve.CAPACITY_TOO_LARGE),
    ("tokens-over-budget-unknown-reason", "some_new_temporal_reason", 25001,
     25000, None, None, admission_reserve.CAPACITY_TOO_LARGE),
    ("context-over-limit", None, None, None, 40000, 32768,
     admission_reserve.CAPACITY_TOO_LARGE),
    # Disabled bounds never classify too_large (0 = cap/bound disabled).
    ("token-cap-disabled", None, 99999, 0, None, None,
     admission_reserve.CAPACITY_DEFERRABLE),
    ("context-bound-disabled", None, None, None, 99999, 0,
     admission_reserve.CAPACITY_DEFERRABLE),
]


@pytest.mark.parametrize(
    "row",
    _CAPACITY_VERDICT_ROWS,
    ids=[row[0] for row in _CAPACITY_VERDICT_ROWS],
)
def test_capacity_verdict_classification_table(row):
    """AC3: every table row asserts its own outcome and preserved reason."""
    _row_id, reason, new_tokens, budget_tokens, estimated_tokens, context_limit, expected = row

    verdict = admission_reserve.local_capacity_verdict(
        reason=reason,
        new_tokens=new_tokens,
        budget_tokens=budget_tokens,
        estimated_tokens=estimated_tokens,
        context_limit=context_limit,
    )

    assert verdict.verdict == expected
    assert verdict.reason == reason


def test_capacity_verdict_decision_form_classifies_too_large():
    """AC2: the guard decision alone classifies both too-large triggers."""
    for reason in ("prefill_budget_exceeded", "context_too_large"):
        verdict = admission_reserve.local_capacity_verdict(
            _admission_decision(reason=reason)
        )
        assert verdict.verdict == admission_reserve.CAPACITY_TOO_LARGE
        assert verdict.reason == reason


def test_capacity_verdict_raw_inputs_override_decision_fields():
    """AC2: raw values win over the decision they were derived from."""
    too_large = admission_reserve.local_capacity_verdict(
        _admission_decision(), new_tokens=30000
    )
    assert too_large.verdict == admission_reserve.CAPACITY_TOO_LARGE

    # An explicit raw reason also wins over the decision's reason.
    verdict = admission_reserve.local_capacity_verdict(
        _admission_decision(), reason="context_too_large"
    )
    assert verdict.verdict == admission_reserve.CAPACITY_TOO_LARGE
    assert verdict.reason == "context_too_large"


def test_capacity_verdict_fail_safe_defaults_to_deferrable():
    """AC4: unknown/absent reasons and missing inputs stay pin-local."""
    empty = admission_reserve.local_capacity_verdict()
    assert empty == admission_reserve.CapacityVerdict(
        verdict=admission_reserve.CAPACITY_DEFERRABLE, reason=None
    )

    unknown = admission_reserve.local_capacity_verdict(reason="never_seen_before")
    assert unknown.verdict == admission_reserve.CAPACITY_DEFERRABLE
    assert unknown.reason == "never_seen_before"

    # A value present without its bound cannot be compared: deferrable.
    incomplete = admission_reserve.local_capacity_verdict(
        new_tokens=30000, estimated_tokens=40000
    )
    assert incomplete.verdict == admission_reserve.CAPACITY_DEFERRABLE


def test_capacity_verdict_is_pure_and_never_calls_the_estimator():
    """AC5: pure helper — no estimator call, identical inputs ⇒ same verdict."""
    with patch(
        "proxy.admission_reserve.evaluate_admission",
        side_effect=AssertionError("the verdict must not re-price the prompt"),
    ):
        first = admission_reserve.local_capacity_verdict(_admission_decision())
        second = admission_reserve.local_capacity_verdict(_admission_decision())

    assert first == second
    assert first == admission_reserve.CapacityVerdict(
        verdict=admission_reserve.CAPACITY_DEFERRABLE, reason="eta_exceeds_budget"
    )


def test_capacity_verdict_vocabulary_and_module_boundary():
    """AC5: exactly two verdict values, and no import of ``provider``."""
    assert admission_reserve.CAPACITY_DEFERRABLE == "deferrable"
    assert admission_reserve.CAPACITY_TOO_LARGE == "too_large"
    assert admission_reserve.CAPACITY_VERDICTS == frozenset(
        {"deferrable", "too_large"}
    )

    source = Path(admission_reserve.__file__).read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(
                f"{node.module}.{alias.name}" for alias in node.names
            )
    providers = sorted(name for name in imported if name.split(".")[-1] == "provider")
    assert providers == [], (
        "admission_reserve must not import provider (import cycle); found "
        f"{providers}"
    )


def test_capacity_verdict_prices_the_deadline_token_capacity():
    """LP-0MW957RB3000ER79 (decision form): a decision that refused on the
    deadline token capacity classifies ``too_large`` from its own evidence.

    The capacity is a request-property bound, so it must survive even a coarse
    fallback reason recorded on the request later (LP-0MWFN1DIL002TTSP AC2):
    the pin predicate and the refusal path rebuild the verdict, and a capacity
    refusal can never be downgraded to ``deferrable`` by a reason override.
    """
    decision = _admission_decision(
        reason=prefill_eta.REASON_DEADLINE_CAPACITY,
        deadline_capacity_tokens=19230,
        deadline_capacity_calibrated=True,
        capacity_priced_tokens=38460,
    )

    # The verdict from the decision alone — the guard's own shape.
    verdict = admission_reserve.local_capacity_verdict(decision)
    assert verdict.verdict == admission_reserve.CAPACITY_TOO_LARGE
    assert verdict.reason == prefill_eta.REASON_DEADLINE_CAPACITY

    # AC2: a coarse fallback reason (``local_admission_guard``) was stamped on
    # the request after the guard refused; the capacity evidence must win —
    # the reason param names the *exit*, not a property of the prompt.
    masked = admission_reserve.local_capacity_verdict(
        decision, reason="local_admission_guard"
    )
    assert masked.verdict == admission_reserve.CAPACITY_TOO_LARGE


def test_capacity_verdict_deadline_capacity_raw_form():
    """LP-0MW957RB3000ER79 (raw form): the refusal builder prices the
    capacity before the shared helper reads the full decision, so
    ``local_capacity_verdict`` accepts the evidence as raw inputs and
    classifies it like the decision form — the single implementation serves
    both callers (LP-0MWFN1DIL002TTSP AC2)."""
    too_large = admission_reserve.local_capacity_verdict(
        deadline_capacity_tokens=19230,
        capacity_priced_tokens=38460,
        deadline_capacity_calibrated=True,
    )
    assert too_large.verdict == admission_reserve.CAPACITY_TOO_LARGE

    # Exactly-at-capacity is admitted (the comparison is ``>``).
    boundary = admission_reserve.local_capacity_verdict(
        deadline_capacity_tokens=19230,
        capacity_priced_tokens=19230,
        deadline_capacity_calibrated=True,
    )
    assert boundary.verdict == admission_reserve.CAPACITY_DEFERRABLE

    # AC5 fail-open: an uncalibrated capacity never refuses, even when the
    # priced count exceeds the (default-rate) capacity.
    uncalibrated = admission_reserve.local_capacity_verdict(
        deadline_capacity_tokens=19230,
        capacity_priced_tokens=38460,
        deadline_capacity_calibrated=False,
    )
    assert uncalibrated.verdict == admission_reserve.CAPACITY_DEFERRABLE


def test_capacity_verdict_deadline_capacity_bound_disabled():
    """A deadline disabled (``deadline_capacity_tokens`` ``None`` / ``0``) is
    not a bound: the raw form stays deferrable fail-open."""
    no_deadline = admission_reserve.local_capacity_verdict(
        deadline_capacity_tokens=None,
        capacity_priced_tokens=38460,
        deadline_capacity_calibrated=True,
    )
    assert no_deadline.verdict == admission_reserve.CAPACITY_DEFERRABLE

    zero_deadline = admission_reserve.local_capacity_verdict(
        deadline_capacity_tokens=0,
        capacity_priced_tokens=38460,
        deadline_capacity_calibrated=True,
    )
    assert zero_deadline.verdict == admission_reserve.CAPACITY_DEFERRABLE


# ---------------------------------------------------------------------------
# Single-implementation contract: one verdict call per refusal
# (LP-0MVSMROLM005RO71, child of LP-0MVSMI7JK002FKUF — parent AC1)
#
# ``provider.py`` must consume ``admission_reserve.local_capacity_verdict`` and
# never re-derive the capacity split. The spy below replaces the helper with a
# recording wrapper returning a sentinel verdict, so a re-derived verdict (or a
# second reason table in ``provider.py``) shows up as a missing call *and* a
# 429 body that fails to carry the sentinel.
#
# TDD red phase (LP-0MVSMROLM005RO71): the call-site assertions started
# ``xfail(strict=True)`` while ``provider.py`` did not consume the helper. The
# wiring child (LP-0MVSMINPR006SWT6) flipped them green in the same change that
# added the behaviour, so a red assertion now means the contract broke.
# ---------------------------------------------------------------------------

#: A verdict value from *outside* the vocabulary: only a verdict that actually
#: travelled through the helper can carry it into the 429 body.
_SPY_SENTINEL = "spy-sentinel-verdict"

_LOCAL_PROVIDER_NAME = "local-llama"
_REMOTE_PROVIDER_NAME = "remote-fallback"


class _CapacityVerdictSpy:
    """Recording stand-in for the single capacity-verdict helper."""

    def __init__(self, sentinel: str = _SPY_SENTINEL) -> None:
        self.sentinel = sentinel
        self.calls: list[dict] = []

    def __call__(self, *args, **kwargs) -> admission_reserve.CapacityVerdict:
        self.calls.append({"args": args, "kwargs": kwargs})
        return admission_reserve.CapacityVerdict(
            verdict=self.sentinel,
            reason=kwargs.get("reason"),
        )


def _spy_capacity_verdict(sentinel: str = _SPY_SENTINEL):
    """Patch the helper; return ``(spy, patcher)``.

    Patched at the module ``provider.py`` imports it from — never at the
    refusal builder, which would let the contract break while the test passes.
    """
    spy = _CapacityVerdictSpy(sentinel)
    return spy, patch("proxy.admission_reserve.local_capacity_verdict", new=spy)


def _refusal_builder_calls(spy: _CapacityVerdictSpy) -> list[dict]:
    """Return the spy calls made by the refusal builder (one per refusal).

    LP-0MVSLZY470051ZB2 added a *pre-dispatch* consultation of the same helper
    from the pin predicate (``_local_preference_pins_local``), so a pin-local
    request may now consult the helper more than once. The invariant that still
    holds — and that these tests pin — is one computation **per decision
    point**: the 429 payload's verdict comes from exactly one builder call.

    The builder's consultation is distinguishable structurally: it passes the
    refusal evidence by keyword (``reason`` / ``new_tokens`` /
    ``budget_tokens``, plus the deadline-capacity pair — LP-0MW957RB3000ER79),
    while the pin predicate passes the routing evidence positionally (the
    guard decision) or as a sub-set of the same keywords.
    """
    _builder_kwargs = frozenset(
        {
            "reason",
            "new_tokens",
            "budget_tokens",
            "deadline_capacity_tokens",
            "capacity_priced_tokens",
            "deadline_capacity_calibrated",
        }
    )
    return [
        call
        for call in spy.calls
        if call["args"] == () and set(call["kwargs"]) == _builder_kwargs
    ]


def _local_then_remote_chain() -> dict:
    return {
        "providers": [
            {"name": _LOCAL_PROVIDER_NAME, "type": "local", "llama_model": "Qwen3"},
            {
                "name": _REMOTE_PROVIDER_NAME,
                "type": "remote",
                "endpoint": "https://api.example.com/v1",
            },
        ],
        "aliases": ["hybrid*"],
    }


def _remote_only_chain() -> dict:
    return {
        "providers": [
            {
                "name": _REMOTE_PROVIDER_NAME,
                "type": "remote",
                "endpoint": "https://api.example.com/v1",
            },
        ],
        "aliases": ["hybrid*"],
    }


async def _issue_local_first_cycle(
    preference: str | None,
    *,
    tokens: int = _TOKENS,
    cooldown: bool = False,
    concurrency: tuple[int, int] = (0, 1),
) -> tuple:
    """Drive ``proxy_with_fallback`` for *preference*; return ``(response, calls)``.

    *concurrency* is the ``(active, max)`` local slot state: busy slots are what
    route the request through the contention queue (and thus the
    ``refused_local_only`` branch) instead of the free-slot direct path.
    """
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    headers = {} if preference is None else {"X-Local-Preference": preference}
    if cooldown:
        provider._provider_unavailable_until[_LOCAL_PROVIDER_NAME] = time.time() + 60
    try:
        with (
            patch("proxy.router.proxy_to_local", _local),
            patch("proxy.server.proxy_to_remote", _remote),
            patch(
                "proxy.provider._get_local_concurrency_info",
                _MutableConcurrency(*concurrency),
            ),
            patch("proxy.provider.request_priority", return_value="low"),
            _estimate_patches(tokens),
        ):
            result = await provider.proxy_with_fallback(
                _DummyRequest(headers=headers),
                "v1/chat/completions",
                _local_then_remote_chain(),
                _cfg(),
            )
    finally:
        provider._provider_unavailable_until.pop(_LOCAL_PROVIDER_NAME, None)
    return result, calls


@pytest.mark.asyncio
async def test_remote_first_cycle_routes_through_the_helper_once():
    """AC1: the remote-first cycle's refusal consults the helper exactly once.

    The pin predicate may consult the same helper pre-dispatch
    (LP-0MVSLZY470051ZB2); what AC1 pins here is that the echoed verdict comes
    from a single builder computation.
    """
    spy, patcher = _spy_capacity_verdict()
    calls: list[str] = []

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    with patcher, patch("proxy.server.proxy_to_remote", _remote):
        result = await provider.proxy_with_remote_fallback(
            _DummyRequest(headers={"X-Local-Preference": "local-preferred"}),
            "v1/chat/completions",
            _remote_only_chain(),
            _cfg(),
        )

    assert result.status_code == 429
    assert calls == [], "the refusal must precede any remote dispatch"
    assert spy.calls, "the pin predicate must consult the shared helper"
    builder_calls = _refusal_builder_calls(spy)
    assert len(builder_calls) == 1, (
        f"the refusal verdict must be computed exactly once; got {spy.calls!r}"
    )
    assert json.loads(result.body)["verdict"] == spy.sentinel


@pytest.mark.asyncio
async def test_local_first_choke_point_refusal_routes_through_the_helper_once():
    """AC1: the local-first choke point's refusal computes it exactly once."""
    spy, patcher = _spy_capacity_verdict()

    with patcher:
        result, calls = await _issue_local_first_cycle(
            "local-preferred", cooldown=True
        )

    assert result.status_code == 429
    assert calls == [], "a pin-local client is never moved to remote"
    assert result.headers["X-Local-Fallback-Reason"] == "local_provider_cooldown"
    assert spy.calls, "the pin predicate must consult the shared helper"
    builder_calls = _refusal_builder_calls(spy)
    assert len(builder_calls) == 1, (
        f"the refusal verdict must be computed exactly once; got {spy.calls!r}"
    )
    assert json.loads(result.body)["verdict"] == spy.sentinel


@pytest.mark.asyncio
async def test_refused_local_only_branch_routes_through_the_helper_once():
    """AC1: the ``refused_local_only`` branch's refusal computes it once.

    The branch keeps its historic name (the ``local_only`` token family is
    unchanged, parent AC3) but is now driven by the only live pin-local value.
    """
    spy, patcher = _spy_capacity_verdict()
    _seed_calibration(100_000)

    with patcher:
        # Busy slot + queue policy: this is the contention-queue admission
        # denial (``refused_local_only``), not the free-slot direct path that
        # deliberately keeps the exhausted response (out of scope here).
        result, calls = await _issue_local_first_cycle(
            "local-preferred", tokens=100_000, concurrency=(1, 1)
        )

    assert result.status_code == 429
    assert calls == [], "a pin-local client is never moved to remote"
    assert spy.calls, "the pin predicate must consult the shared helper"
    builder_calls = _refusal_builder_calls(spy)
    assert len(builder_calls) == 1, (
        f"the refusal verdict must be computed exactly once; got {spy.calls!r}"
    )
    assert json.loads(result.body)["verdict"] == spy.sentinel


def test_refusal_builder_routes_through_the_helper_once():
    """AC1: the builder itself calls the helper exactly once."""
    spy, patcher = _spy_capacity_verdict()

    with patcher:
        result = provider._build_local_only_refusal_response(
            {
                "reason": "eta_exceeds_budget_direct",
                "eta_prefill_seconds": 31.7,
                "budget_seconds": 60.0,
            }
        )

    assert result.status_code == 429
    assert len(spy.calls) == 1, f"exactly one helper call; got {spy.calls!r}"
    assert json.loads(result.body)["verdict"] == spy.sentinel


@pytest.mark.asyncio
@pytest.mark.parametrize("preference", ["remote-ok", None])
async def test_non_refusal_paths_never_call_the_helper(preference):
    """AC4: no verdict is produced for a request that is not refused.

    ``remote-ok`` is now the only non-pin-local value, so it carries the row
    the historic ``prefer-local`` used to: a served request never builds a
    refusal verdict. (``local-preferred`` deliberately does consult the shared
    helper pre-dispatch — LP-0MVSLZY470051ZB2 — so it is not a row here.)
    """
    spy, patcher = _spy_capacity_verdict()

    with patcher:
        result, calls = await _issue_local_first_cycle(preference)

    assert result.status_code == 200
    assert calls, "the request must be served, not refused"
    assert spy.calls == [], f"no helper call on a served request; got {spy.calls!r}"


@pytest.mark.asyncio
async def test_fall_through_on_a_size_refusal_never_calls_the_helper():
    """AC4: a fall-through (remote-ok over budget) is not a refusal."""
    spy, patcher = _spy_capacity_verdict()
    _seed_calibration(100_000)

    with patcher:
        result, calls = await _issue_local_first_cycle(
            "remote-ok", tokens=100_000
        )

    assert result.status_code == 200
    assert calls == ["remote"]
    assert spy.calls == [], f"no helper call on a fall-through; got {spy.calls!r}"


# ---------------------------------------------------------------------------
# Dispatch-class admission probe (LP-0MXAH58K7007QJD6)
#
# A backlog dispatcher asks "would you admit a dispatch of class K needing N
# free slots?" via ``POST /llama/local/reserve`` with ``dry_run: true`` and an
# optional ``kind`` / ``min_free_slots``. The ETA verdict is still produced by
# ``prefill_eta.evaluate_admission``; the floor is an additive pool-capacity
# gate that only ever defers more (never over-admits) and is applied against
# the free-slot count the caller's occupancy probe already produced.
# ---------------------------------------------------------------------------

#: Budget wide enough that the ETA guard admits even with an occupied gate, so
#: a test can isolate the dispatch-class floor from the ETA bound.
_ROOMY_CFG = dict(
    contention_queue_max_wait_seconds=1000,
    local_dispatch_kind_min_free_slots={"audit": 2},
)


def test_existing_path_verdict_unchanged_without_kind_or_floor():
    """AC1: absent ``kind`` and no ``min_free_slots`` ⇒ today's verdict.

    The dispatch-class fields are additive (AC3); the admission verdict is
    still ``prefill_eta.evaluate_admission`` from the identical inputs, so a
    caller that sends neither new field sees the same admit/reason/ETA numbers
    as before.
    """
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS}, _cfg(), model="Qwen3",
        busy_slots=1, total_slots=1,
    )
    guard = prefill_eta.evaluate_admission(
        _cfg(), "Qwen3", _TOKENS, 0.0, None, busy_slots=1,
    )

    assert status == 429
    assert payload["admit"] is guard.admit is False
    assert payload["reason"] == guard.reason == "eta_exceeds_budget"
    assert payload["queue_eta_s"] == pytest.approx(
        guard.projected_wait_seconds, abs=0.1
    )
    assert payload["budget_s"] == pytest.approx(guard.budget_seconds, abs=0.1)
    assert payload["retry_after_s"] == prefill_eta.suggested_retry_after_seconds(
        guard.eta_prefill_seconds, guard.budget_seconds
    )
    # Fail-open defaults for the additive dispatch-class fields.
    assert payload["kind_applied"] is None
    assert payload["min_free_slots_applied"] == 0
    assert payload["free_slots"] == 0


def test_probe_verdict_is_produced_by_evaluate_admission(monkeypatch):
    """AC5: the ETA verdict comes from ``evaluate_admission`` — exactly once.

    A dispatch-class probe must not introduce a second ETA implementation; the
    guard is invoked once and its decision is what the probe reports.
    """
    _seed_calibration()
    calls: list[tuple] = []
    original = prefill_eta.evaluate_admission

    def _spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(admission_reserve, "evaluate_admission", _spy)

    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "kind": "audit", "dry_run": True},
        _cfg(**_ROOMY_CFG), model="Qwen3", busy_slots=0, total_slots=2,
    )

    assert status == 200
    assert len(calls) == 1, "the guard must be the single verdict source"


def test_probe_admits_when_capacity_satisfies_kind_floor():
    """AC3/AC6: with enough free slots the probe admits and echoes the floor."""
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "kind": "audit", "dry_run": True},
        _cfg(**_ROOMY_CFG), model="Qwen3", busy_slots=0, total_slots=2,
    )

    assert status == 200
    assert payload["admit"] is True
    assert payload["free_slots"] == 2
    assert payload["min_free_slots_applied"] == 2
    assert payload["kind_applied"] == "audit"
    assert payload["admission_bound_s"] is not None


def test_probe_refuses_when_free_slots_below_kind_floor():
    """AC3/AC6: the pool is below the class floor ⇒ retryable refusal."""
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "kind": "audit", "dry_run": True},
        _cfg(**_ROOMY_CFG), model="Qwen3", busy_slots=1, total_slots=2,
    )

    assert status == 429
    assert payload["admit"] is False
    assert payload["reason"] == admission_reserve.REASON_SLOT_FLOOR
    assert payload["free_slots"] == 1
    assert payload["min_free_slots_applied"] == 2
    assert payload["kind_applied"] == "audit"
    assert payload["retry_after_s"] >= 1


def test_probe_refuses_on_eta_even_when_kind_has_a_floor():
    """AC6: the ETA bound still refuses first when the projected wait is too long."""
    _seed_calibration()
    # ``_cfg`` budget is 60 s: an occupied gate projects ~112 s, so the ETA
    # bound (not the floor) is the binding refusal.
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "kind": "audit", "dry_run": True},
        _cfg(local_dispatch_kind_min_free_slots={"audit": 2}),
        model="Qwen3", busy_slots=1, total_slots=2,
    )

    assert status == 429
    assert payload["reason"] == "eta_exceeds_budget"
    # The dispatch-class echo is still present on an ETA refusal (AC3).
    assert payload["free_slots"] == 1
    assert payload["min_free_slots_applied"] == 2


def test_unknown_kind_fails_open_with_floor_zero():
    """AC4: an unconfigured kind applies floor 0 — never a refusal, never a 400."""
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "kind": "brand-new-class", "dry_run": True},
        _cfg(**_ROOMY_CFG), model="Qwen3", busy_slots=1, total_slots=1,
    )

    assert status == 200
    assert payload["admit"] is True
    assert payload["min_free_slots_applied"] == 0
    assert payload["kind_applied"] == "brand-new-class"
    assert payload["free_slots"] == 0


def test_explicit_min_free_slots_overrides_the_kind_map():
    """AC1: a consumer with no registered kind can still ask for a floor."""
    _seed_calibration()
    config = _cfg(**_ROOMY_CFG)

    # Explicit floor raises the configured audit floor from 2 to 3.
    status, payload = admission_reserve.reserve(
        {
            "estimated_tokens": _TOKENS,
            "kind": "audit",
            "min_free_slots": 3,
            "dry_run": True,
        },
        config, model="Qwen3", busy_slots=0, total_slots=2,
    )
    assert status == 429
    assert payload["reason"] == admission_reserve.REASON_SLOT_FLOOR
    assert payload["min_free_slots_applied"] == 3

    # Explicit floor for a kind the proxy has never heard of.
    status, payload = admission_reserve.reserve(
        {
            "estimated_tokens": _TOKENS,
            "kind": "unregistered",
            "min_free_slots": 1,
            "dry_run": True,
        },
        config, model="Qwen3", busy_slots=0, total_slots=2,
    )
    assert status == 200
    assert payload["min_free_slots_applied"] == 1
    assert payload["kind_applied"] == "unregistered"


def test_dry_run_probe_claims_no_ticket():
    """AC2: ``dry_run: true`` returns the verdict and leaves the table empty."""
    _seed_calibration()
    before = admission_reserve.stats()

    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "kind": "audit", "dry_run": True},
        _cfg(**_ROOMY_CFG), model="Qwen3", busy_slots=0, total_slots=2,
    )

    assert status == 200
    assert payload["dry_run"] is True
    assert "reservation_id" not in payload
    assert admission_reserve.stats() == before
    assert admission_reserve._reservations == {}


def test_floor_refusal_claims_no_ticket():
    """AC2 for the floor path: a refused probe never claims a reservation."""
    _seed_calibration()
    before = admission_reserve.stats()

    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "kind": "audit", "dry_run": True},
        _cfg(**_ROOMY_CFG), model="Qwen3", busy_slots=1, total_slots=2,
    )

    assert status == 429
    assert payload["reason"] == admission_reserve.REASON_SLOT_FLOOR
    assert admission_reserve.stats() == before
    assert admission_reserve._reservations == {}


def test_free_slots_is_none_when_pool_size_is_unknown():
    """A missing pool size is ``None`` (never ``0``) and cannot fabricate a refusal."""
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "kind": "audit", "dry_run": True},
        _cfg(**_ROOMY_CFG), model="Qwen3", busy_slots=0, total_slots=0,
    )

    assert status == 200
    assert payload["free_slots"] is None
    assert payload["min_free_slots_applied"] == 2


@pytest.mark.parametrize("bad", [-1, "nope", "x"])
def test_invalid_min_free_slots_is_400(bad):
    """A malformed explicit floor is a 400 (not a silent fail-open)."""
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": _TOKENS, "min_free_slots": bad}, _cfg()
    )
    assert status == 400
    assert "min_free_slots" in payload["error"]


def test_floor_refusal_reason_is_classified_deferrable():
    """The floor reason is a temporal capacity verdict — waiting can help."""
    verdict = admission_reserve.local_capacity_verdict(
        reason=admission_reserve.REASON_SLOT_FLOOR
    )
    assert verdict.verdict == admission_reserve.CAPACITY_DEFERRABLE


@pytest.mark.asyncio
async def test_reserve_endpoint_forwards_pool_size_and_applies_floor(monkeypatch):
    """AC1/AC3 end-to-end: the HTTP handler forwards the pool size.

    The endpoint is a thin wrapper, so this pins that the handler passes the
    probe's pool size through (``free_slots``) and that a floor refusal surfaces
    over the wire with the echoed dispatch-class fields.
    """
    import proxy.server as server

    from proxy import handlers

    _seed_calibration()
    config = _cfg(**_ROOMY_CFG)
    monkeypatch.setattr(server, "config", config, raising=False)
    monkeypatch.setattr(server, "current_model", "Qwen3", raising=False)
    monkeypatch.setattr(
        provider, "_local_concurrency_info", lambda *a, **k: (1, 1), raising=False
    )
    monkeypatch.setattr(
        provider, "_local_gate_occupancy", lambda *a, **k: (1, 0), raising=False
    )
    monkeypatch.setattr(
        provider,
        "_local_occupant_prefill_seconds",
        lambda *a, **k: 0.0,
        raising=False,
    )

    class _Req:
        async def json(self):
            return {
                "estimated_tokens": _TOKENS,
                "kind": "audit",
                "dry_run": True,
            }

    response = await handlers.reserve_local_slot(_Req())
    body = json.loads(response.body)

    assert response.status_code == 429
    assert body["reason"] == admission_reserve.REASON_SLOT_FLOOR
    assert body["free_slots"] == 0
    assert body["min_free_slots_applied"] == 2
    assert body["kind_applied"] == "audit"


@pytest.mark.asyncio
async def test_reserve_endpoint_reuses_pending_ticket_for_same_client(monkeypatch):
    """AC3/AC4: the HTTP endpoint forwards client identity so retries reuse."""
    import proxy.server as server

    from proxy import handlers

    _seed_calibration()
    config = _cfg(**_ROOMY_CFG)
    monkeypatch.setattr(server, "config", config, raising=False)
    monkeypatch.setattr(server, "current_model", "Qwen3", raising=False)
    monkeypatch.setattr(
        provider, "_local_concurrency_info", lambda *a, **k: (1, 2), raising=False
    )
    monkeypatch.setattr(
        provider, "_local_gate_occupancy", lambda *a, **k: (1, 0), raising=False
    )
    monkeypatch.setattr(
        provider,
        "_local_occupant_prefill_seconds",
        lambda *a, **k: 0.0,
        raising=False,
    )

    class _Client:
        host = "192.168.0.191"

    class _Req:
        client = _Client()

        async def json(self):
            return {"estimated_tokens": _TOKENS, "priority": "medium"}

    first = await handlers.reserve_local_slot(_Req())
    first_body = json.loads(first.body)
    second = await handlers.reserve_local_slot(_Req())
    second_body = json.loads(second.body)

    assert first.status_code == 200, first_body
    assert second.status_code == 200, second_body
    assert second_body["reservation_id"] == first_body["reservation_id"]
    assert second_body["reused"] is True
    assert admission_reserve.stats()["reserved_issued"] == 1
