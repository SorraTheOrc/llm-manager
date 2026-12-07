"""Test-first slice: verified-idle foreign-lease reuse at the concurrency gate.

Parent ``LP-0MX4UR1ET006Q4XF`` AC3/AC7; test item ``LP-0MXB3ENLG0045B7A``;
implementation child ``LP-0MXB3EO7T0073POF``.

The 48 h window behind the parent item measured ``local_concurrency_limit`` as
the second largest refusal class — 5,693 decisions, 13.8 % of routing
decisions — because **both slots were merely leased** when the request arrived.
A lease is idle when nothing is streaming on it: either ``active: False`` (a
finished turn inside its 30 s no-preemption retention) or finished-but-not-yet-
released (``active: True`` with an empty ``streaming_dispatch_tokens`` set, the
shape ``test_local_concurrency_finished_own_record.py`` pins for the
requester's **own** record). The gate currently counts such a lease as
occupancy whenever it belongs to a *different* session, so a newcomer is
exiled while nothing is generating.

``_is_own_record_non_occupancy`` already implements the exact liveness test
("no streaming dispatch token") and returns ``False`` early for a foreign
record. This slice encodes the contract that generalises it to a foreign idle
lease — **before** any production code changes, so the change that reverses the
recorded "do not preempt verified-idle foreign leases" decision
(``LP-0MVK35UX20081BIB``) ships behind a safety net.

Contract pinned here (implementation child ``LP-0MXB3EO7T0073POF``):

1. **Counting seam.** ``_get_local_concurrency_info`` gains a keyword-only
   ``idle_reuse_admitted`` (default ``False``). ``False`` reproduces today's
   count byte-for-byte for every existing caller (the status surface, the
   queue-wake predicate, the lease path). ``True`` means *the routing gate has
   priced this request with the prefill-ETA guard and it admitted*; only then
   is a **foreign** record with an **empty** ``streaming_dispatch_tokens`` list
   non-occupancy, exactly like the requester's own record.
2. **Shape matrix.** A foreign record holding **at least one** streaming token
   keeps counting (in-flight work is never displaced, ``lease_state`` is never
   ``generating`` for a reuse candidate), a **legacy** record (no
   ``streaming_dispatch_tokens`` key) keeps the pre-change ``active``-only
   behaviour, and an **expired** record behaves exactly as today.
3. **ETA guard.** The reuse happens **only** when ``prefill_eta`` admits the
   prompt: a budget-bound (``contention_queue_max_wait_seconds``) or deadline-
   bound (``local_prefill_deadline_seconds``) refusal keeps the request remote.
4. **Attribution.** The decision is attributable from the log alone: a
   ``routing_idle_lease_reuse`` line carries ``outcome=admitted|refused``,
   ``candidates=<n>`` (verified-idle leases considered) and — on a refusal —
   ``reason=`` with the guard's own reason token (``eta_exceeds_budget`` /
   ``prefill_eta_exceeds_deadline``). The existing ``local_concurrency_limit``
   fall-through is **not** renamed or suppressed, so its 13.8 % denominator
   stays comparable (additive only).
5. **Rollback.** ``local_idle_lease_reuse_enabled: false`` restores the
   pre-change behaviour completely: a foreign idle lease counts as occupancy
   again and the request falls through with ``local_concurrency_limit``.

Pending pins are ``xfail(strict=True)`` naming the owning implementation item,
following the repository's red-first pattern (cf.
``test_local_concurrency_finished_own_record.py`` and the residency attribution
pins in ``test_local_resident_prefix_admission.py``): the tree stays green for
the dev-push gate while the behaviour is pinned, and a strict XPASS forces the
implementation child to delete the marker when its code lands. Every guard in
this module holds on the pre-change tree *and* must hold after the change, so
none of them is ``xfail``-marked.

The harness is the own-record one (``proxy_with_fallback`` with only occupancy
able to divert the request), generalised from own → foreign.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import time
from unittest.mock import AsyncMock, patch

import proxy.provider as provider
import proxy.server as server
import pytest
from starlette.responses import Response

from proxy import prefill_eta

ENDPOINT = "http://localhost:8080"
POOL = 2
ME = "session-me"
OTHER = "session-other"
OTHER2 = "session-other-2"

#: Per-dispatch credit tokens held by the fixture records below.
ME_TOKEN = 7101
OTHER_TOKEN = 7111
OTHER2_TOKEN = 7121

#: The owning implementation item for the pending reuse pins.
IMPL_ITEM = "LP-0MXB3EO7T0073POF"

#: The rollback key that restores the pre-change occupancy behaviour (AC6).
ROLLBACK_KEY = "local_idle_lease_reuse_enabled"

#: The attribution event and its closed outcome vocabulary.
REUSE_EVENT = "routing_idle_lease_reuse"
REUSE_ADMITTED = "admitted"
REUSE_REFUSED = "refused"

#: The ETA-guard reasons the two refusal paths must name. They are the guard's
#: own tokens (``prefill_eta``), never a re-spelling by the reuse path.
REASON_BUDGET = "eta_exceeds_budget"
REASON_DEADLINE = "prefill_eta_exceeds_deadline"

#: Pending pins -> owning item(s). ``test_idle_lease_reuse_pins_are_owned_and_strict``
#: audits this map, so a pin cannot be dropped, softened or left un-owned.
REUSE_PINS: dict[str, tuple[str, ...]] = {
    "test_pending_foreign_idle_lease_is_reuse_eligible": (IMPL_ITEM,),
    "test_pending_foreign_finished_record_is_reuse_eligible": (IMPL_ITEM,),
    "test_pending_idle_foreign_lease_admits_the_newcomer_locally": (IMPL_ITEM,),
    "test_pending_mixed_pool_reuses_only_the_idle_lease": (IMPL_ITEM,),
    "test_pending_eta_budget_refusal_keeps_the_request_remote": (IMPL_ITEM,),
    "test_pending_eta_deadline_refusal_keeps_the_request_remote": (IMPL_ITEM,),
}


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _config(**server_overrides) -> dict:
    server_cfg = {
        "llama_server_port": 8080,
        "session_slot_pool_size": POOL,
        "local_dispatch_lease_timeout_seconds": 30,
        "max_concurrent_queries": 8,
        # ``remote-ok`` is the default preference, so the contention queue
        # declines before it prices anything: the concurrency gate is the only
        # thing that can divert the request in these fixtures.
        "contention_queue_policy": "fallback",
        "contention_queue_max_wait_seconds": 60,
        "contention_queue_max_depth": 4,
        "local_prefill_deadline_seconds": 90,
        # Disable the flat cold-prefill cap so the *only* bounds that can
        # refuse the prompt are the ETA budget and the prefill deadline — the
        # two the parent AC3 names.
        "local_cold_prefill_budget_tokens": 1_000_000,
    }
    server_cfg.update(server_overrides)
    return {"server": server_cfg, "provider_cooldown_seconds": 60}


def _record(
    session: str,
    *,
    credits: list[int],
    streaming: list[int] | None,
    active: bool = True,
    expires_in: float = 25.0,
) -> dict:
    """A per-endpoint dispatch record in the production post-acquire shape.

    ``streaming=None`` models a **legacy** record that predates the marker,
    which must keep the pre-change ``active``-only behaviour. An **idle lease**
    is ``active=False``; a **finished-but-not-released** turn is ``active=True``
    with an empty streaming set; a **generating** slot still holds its token.
    """
    now = time.monotonic()
    record = {
        "backend": "local",
        "started_at": now,
        "active": active,
        "expires_at": now + expires_in,
        "model_name": "Qwen3",
        "endpoint": ENDPOINT,
        "session": session,
        "dispatch_token": credits[0] if credits else None,
        "dispatch_credits": list(credits),
    }
    if streaming is not None:
        record["streaming_dispatch_tokens"] = list(streaming)
    return record


def _idle_lease(session: str, token: int) -> dict:
    """A finished turn inside its no-preemption lease (``active: False``)."""
    return _record(session, credits=[token], streaming=[], active=False)


def _finished_record(session: str, token: int) -> dict:
    """Finished-but-not-yet-released: ``active`` true, empty streaming set."""
    return _record(session, credits=[token], streaming=[], active=True)


def _generating_record(session: str, token: int) -> dict:
    """Genuinely in-flight work: the slot is generating, never preemptible."""
    return _record(session, credits=[token], streaming=[token], active=True)


def _legacy_record(session: str, token: int) -> dict:
    """A record that predates ``streaming_dispatch_tokens`` (no marker)."""
    return _record(session, credits=[token], streaming=None, active=True)


@pytest.fixture(autouse=True)
def _clean_eta_state():
    """Isolate the process-global ETA calibration between tests."""
    prefill_eta.reset()
    yield
    prefill_eta.reset()


@pytest.fixture
def install_records(monkeypatch):
    """Install dispatch records and the local counters on ``proxy.server``."""

    def _install(records: dict, *, generating: int = 0) -> dict:
        monkeypatch.setattr(server, "local_dispatch_records", records, raising=False)
        monkeypatch.setattr(server, "local_generating_queries", generating, raising=False)
        monkeypatch.setattr(server, "local_active_queries", 0, raising=False)
        monkeypatch.setattr(server, "active_queries", 0, raising=False)
        monkeypatch.setattr(server, "local_generating_sessions", set(), raising=False)
        return records

    return _install


def _snapshot() -> dict:
    """Deep copy of everything the routing gate must treat as read-only."""
    return {
        "records": copy.deepcopy(getattr(server, "local_dispatch_records", {})),
        "local_active_queries": getattr(server, "local_active_queries", None),
        "local_generating_queries": getattr(server, "local_generating_queries", None),
        "active_queries": getattr(server, "active_queries", None),
        "local_generating_sessions": set(
            getattr(server, "local_generating_sessions", set())
        ),
    }


def _count(config: dict, **kwargs) -> tuple:
    """The occupancy count for *ME* at the default endpoint."""
    return provider._get_local_concurrency_info(
        config, endpoint=ENDPOINT, session_id=ME, **kwargs
    )


def _count_admitted(config: dict, admitted: bool = True) -> tuple:
    """The count the routing gate sees once the ETA guard admitted the reuse.

    The guards below expect the **same** value with and without the admission
    (that is what makes them guards rather than pins), so the helper tolerates
    the pre-change tree, where ``idle_reuse_admitted`` does not exist yet, by
    falling back to the unchanged signature — for ``False`` that is exactly the
    same request, and for ``True`` the guard's expected value must still hold
    once the keyword is honoured.
    """
    try:
        return _count(config, idle_reuse_admitted=admitted)
    except TypeError:
        return _count(config)


class _Request:
    """Minimal request stub carrying the session header the gate reads."""

    def __init__(self, session_id: str | None = ME):
        headers = {"host": "localhost"}
        if session_id:
            headers["x-session-id"] = session_id
        self.headers = headers
        self._body = json.dumps(
            {"model": "code", "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        self.method = "POST"
        self.url = type("U", (), {"path": "/v1/chat/completions"})()

    async def body(self):
        return self._body


def _model_config() -> dict:
    return {
        "providers": [
            {"name": "local-qwen3", "type": "local", "llama_model": "Qwen3"},
            {
                "name": "opencode-go-2",
                "type": "remote",
                "endpoint": "https://api.example.com/v1",
            },
        ]
    }


def _ok() -> Response:
    return Response(
        content=json.dumps({"choices": [{"message": {"content": "ok"}}]}),
        status_code=200,
        media_type="application/json",
    )


async def _route(
    monkeypatch,
    calls: list[str],
    *,
    estimated_tokens: int = 3_000,
    cached_ratio: float = 0.95,
    config: dict | None = None,
) -> Response:
    """Drive ``proxy_with_fallback`` with only occupancy able to divert it."""

    async def _local(_req, _path):
        calls.append("local")
        return _ok()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider.request_priority", return_value="low"),
        patch(
            "proxy.provider._estimate_effective_prompt_tokens_for_routing",
            new=AsyncMock(return_value=estimated_tokens),
        ),
        patch("proxy.provider._get_tokenizer_for_model", lambda *_: (None, 1.0)),
        patch("proxy.provider._get_cached_ratio", lambda *_: cached_ratio),
        patch("proxy.provider._should_skip_local", lambda *a, **k: (False, None)),
    ):
        return await provider.proxy_with_fallback(
            _Request(), "v1/chat/completions", _model_config(), config or _config()
        )


def _seed_cold_eta(tokens: int = 100_000, ms_per_token: float = 3.9) -> None:
    """Calibrate a cold bucket so the ETA guard genuinely prices the prompt.

    A 100 k-token cache-cold prompt then costs ~468 s, which exceeds both a
    1 s budget and the default 90 s deadline — the two refusal paths the
    parent AC3 names. The mixed window is seeded too so the pricing never
    depends on which window the guard selects.
    """
    for _ in range(6):
        prefill_eta.record_dispatch_sample(
            "Qwen3", tokens, 0.0, tokens * ms_per_token
        )
        prefill_eta.record_cold_measured_sample(
            "Qwen3", tokens, 0.0, tokens, tokens * ms_per_token
        )


def _reuse_lines(caplog) -> list[str]:
    """Every ``routing_idle_lease_reuse`` attribution line in the capture."""
    pattern = re.compile(rf"\b{REUSE_EVENT}\b")
    return [
        record.getMessage()
        for record in caplog.records
        if pattern.search(record.getMessage())
    ]


def _field(line: str, name: str) -> str | None:
    """The ``name=value`` token on *line* (``None`` when absent)."""
    match = re.search(rf"\b{re.escape(name)}=(\S+)", line)
    return match.group(1) if match else None


# ======================================================================
# The count itself — the own-record predicate generalised to a foreign lease
# ======================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        f"pending {IMPL_ITEM}: a foreign idle lease is still counted as "
        "occupancy even when the ETA guard admitted the reuse"
    ),
)
def test_pending_foreign_idle_lease_is_reuse_eligible(install_records):
    """AC1 — two idle leases on a 2-slot pool are not occupancy for a newcomer.

    ``ME``'s own idle lease is already non-occupancy (the own-record
    predicate); ``OTHER``'s is the foreign shape this change converts. Nothing
    is generating, so an ETA-admitted newcomer must see a free pool.
    """
    install_records(
        {
            (ENDPOINT, ME): _idle_lease(ME, ME_TOKEN),
            (ENDPOINT, OTHER): _idle_lease(OTHER, OTHER_TOKEN),
        }
    )

    assert _count(_config(), idle_reuse_admitted=True) == (0, POOL)


@pytest.mark.xfail(
    strict=True,
    reason=(
        f"pending {IMPL_ITEM}: a foreign finished-but-not-released record is "
        "still counted as occupancy even when the ETA guard admitted the reuse"
    ),
)
def test_pending_foreign_finished_record_is_reuse_eligible(install_records):
    """AC2 — finished-but-not-released is eligible on the same terms.

    The terminal chunk has left ``streaming_dispatch_tokens`` empty while
    ``active`` is still true and the credit is still held (teardown owns the
    release), so the record is idle by the same liveness test the own-record
    predicate uses.
    """
    install_records(
        {
            (ENDPOINT, ME): _idle_lease(ME, ME_TOKEN),
            (ENDPOINT, OTHER): _finished_record(OTHER, OTHER_TOKEN),
        }
    )

    assert _count(_config(), idle_reuse_admitted=True) == (0, POOL)


def test_without_an_admission_the_count_is_unchanged(install_records):
    """AC5 — the default and an explicit ``False`` keep today's count exactly.

    Every existing caller (the status surface, the queue-wake predicate, the
    lease path) does not price the prompt, so it must never see a foreign
    lease stop counting: only the routing gate, after the ETA guard admitted,
    passes ``True``.
    """
    install_records(
        {
            (ENDPOINT, ME): _idle_lease(ME, ME_TOKEN),
            (ENDPOINT, OTHER): _idle_lease(OTHER, OTHER_TOKEN),
        }
    )

    assert _count_admitted(_config()) == (1, POOL)
    assert _count_admitted(_config(), admitted=False) == (1, POOL)


def test_foreign_generating_slot_is_never_a_reuse_candidate(install_records):
    """AC3 — one streaming token keeps the record counting; KV is untouched.

    A record holding a streaming dispatch token is genuine in-flight work: the
    reuse path must never displace it, so it still counts even when the
    admission is granted, and the record (its credit list, its streaming set
    and its ``active`` flag) is never mutated — in-flight KV is never
    invalidated by this change.
    """
    records = install_records(
        {
            (ENDPOINT, ME): _idle_lease(ME, ME_TOKEN),
            (ENDPOINT, OTHER): _generating_record(OTHER, OTHER_TOKEN),
        }
    )
    before = _snapshot()

    assert _count_admitted(_config()) == (1, POOL)

    assert server.local_dispatch_records is records, "the registry must not be rebound"
    assert _snapshot() == before
    assert records[(ENDPOINT, OTHER)]["active"] is True
    assert records[(ENDPOINT, OTHER)]["dispatch_credits"] == [OTHER_TOKEN]
    assert records[(ENDPOINT, OTHER)]["streaming_dispatch_tokens"] == [OTHER_TOKEN]


def test_legacy_foreign_record_keeps_pre_change_occupancy(install_records):
    """AC5 — a record without the marker is not a reuse candidate.

    ``_dispatch_streaming_tokens`` reports ``None`` for a record that predates
    the marker, so the predicate must fall back to the pre-change behaviour:
    the record counts whether or not an admission was granted. Guessing (by
    ``active`` or by age) would let the reuse path displace real work.
    """
    install_records(
        {
            (ENDPOINT, ME): _idle_lease(ME, ME_TOKEN),
            (ENDPOINT, OTHER): _legacy_record(OTHER, OTHER_TOKEN),
        }
    )

    assert _count_admitted(_config()) == (1, POOL)
    assert _count_admitted(_config(), admitted=False) == (1, POOL)


def test_expired_foreign_idle_lease_behaves_exactly_as_today(install_records):
    """AC5 — expiry semantics are untouched by the reuse path.

    An expired record is not occupancy at all, with or without an admission:
    the reuse path must not resurrect it (subtracting it a second time would
    undercount the pool) and must never treat an expired lease as reusable
    capacity of its own.
    """
    install_records(
        {
            (ENDPOINT, ME): _idle_lease(ME, ME_TOKEN),
            (ENDPOINT, OTHER): _record(
                OTHER, credits=[OTHER_TOKEN], streaming=[], active=False, expires_in=-5.0
            ),
        }
    )

    assert _count_admitted(_config()) == (0, POOL)
    assert _count_admitted(_config(), admitted=False) == (0, POOL)


def test_rollback_key_restores_pre_change_counting(install_records):
    """AC6 — ``local_idle_lease_reuse_enabled: false`` is a complete rollback.

    With the key off the foreign idle lease counts as occupancy again even
    though the gate priced the request and the guard admitted it: the rollback
    is a single config value, not a code revert.
    """
    install_records(
        {
            (ENDPOINT, ME): _idle_lease(ME, ME_TOKEN),
            (ENDPOINT, OTHER): _idle_lease(OTHER, OTHER_TOKEN),
        }
    )

    rollback = _config(**{ROLLBACK_KEY: False})
    assert _count_admitted(rollback) == (1, POOL)
    assert _count_admitted(rollback, admitted=False) == (1, POOL)


def test_counting_is_a_pure_read(install_records):
    """AC3 — counting never mutates records, counters or the registry.

    ``_try_acquire_local_dispatch`` stays the only capacity authority and
    ``release_slot_candidate`` the only release seam: the reuse decision is a
    read, so it cannot invent a release or invalidate a tenant's measured
    prefill.
    """
    records = install_records(
        {
            (ENDPOINT, ME): _idle_lease(ME, ME_TOKEN),
            (ENDPOINT, OTHER): _idle_lease(OTHER, OTHER_TOKEN),
        }
    )
    before = _snapshot()

    _count_admitted(_config())
    _count_admitted(_config(), admitted=False)

    assert server.local_dispatch_records is records, "the registry must not be rebound"
    assert _snapshot() == before


# ======================================================================
# End-to-end through the routing gate
# ======================================================================


@pytest.mark.xfail(
    strict=True,
    reason=(
        f"pending {IMPL_ITEM}: a newcomer is refused with "
        "local_concurrency_limit even though both slots hold verified-idle "
        "foreign leases"
    ),
)
@pytest.mark.asyncio
async def test_pending_idle_foreign_lease_admits_the_newcomer_locally(
    monkeypatch, install_records, caplog
):
    """AC1/AC7 — the production shape: both slots idle-leased, newcomer local.

    This is the 5,693-refusal shape (both slots merely leased, nothing
    generating) with an ETA-admitted prompt: the newcomer must be dispatched
    locally instead of being exiled with ``local_concurrency_limit``, and the
    decision must be attributable from the log alone.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    records = install_records(
        {
            (ENDPOINT, OTHER): _idle_lease(OTHER, OTHER_TOKEN),
            (ENDPOINT, OTHER2): _idle_lease(OTHER2, OTHER2_TOKEN),
        }
    )
    before = _snapshot()
    calls: list[str] = []
    monkeypatch.setattr(provider, "_get_local_provider_endpoint", lambda *a, **k: ENDPOINT)

    result = await _route(monkeypatch, calls)

    assert result.status_code == 200
    assert calls == ["local"], f"the newcomer must be served locally, got {calls}"
    assert "local_concurrency_limit" not in caplog.text
    lines = _reuse_lines(caplog)
    assert lines, f"the reuse decision must be attributable, saw {caplog.text!r}"
    assert any(_field(line, "outcome") == REUSE_ADMITTED for line in lines), lines
    assert any(_field(line, "candidates") == "2" for line in lines), lines
    # The gate is a read: dispatching (proxy_to_local is stubbed) must leave
    # the registry and counters untouched.
    assert server.local_dispatch_records is records
    assert _snapshot() == before


@pytest.mark.xfail(
    strict=True,
    reason=(
        f"pending {IMPL_ITEM}: a pool holding one generating and one idle "
        "foreign lease is not reusable at the concurrency gate"
    ),
)
@pytest.mark.asyncio
async def test_pending_mixed_pool_reuses_only_the_idle_lease(
    monkeypatch, install_records, caplog
):
    """AC1/AC3 — only the idle lease is reusable; the generating one is not.

    Occupancy after the reuse is 1 of 2 (the generating peer), so the newcomer
    is admitted — and the generating peer keeps its streaming token, its
    credit and its KV.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    records = install_records(
        {
            (ENDPOINT, OTHER): _generating_record(OTHER, OTHER_TOKEN),
            (ENDPOINT, OTHER2): _idle_lease(OTHER2, OTHER2_TOKEN),
        }
    )
    calls: list[str] = []
    monkeypatch.setattr(provider, "_get_local_provider_endpoint", lambda *a, **k: ENDPOINT)

    result = await _route(monkeypatch, calls)

    assert result.status_code == 200
    assert calls == ["local"], f"the idle lease must be reusable, got {calls}"
    assert "local_concurrency_limit" not in caplog.text
    lines = _reuse_lines(caplog)
    assert lines, f"the reuse decision must be attributable, saw {caplog.text!r}"
    assert any(_field(line, "outcome") == REUSE_ADMITTED for line in lines), lines
    assert any(_field(line, "candidates") == "1" for line in lines), lines
    # The generating peer is untouched: never displaced, never re-leased.
    assert records[(ENDPOINT, OTHER)]["streaming_dispatch_tokens"] == [OTHER_TOKEN]
    assert records[(ENDPOINT, OTHER)]["dispatch_credits"] == [OTHER_TOKEN]


@pytest.mark.xfail(
    strict=True,
    reason=(
        f"pending {IMPL_ITEM}: the budget-bound ETA refusal is not attributed "
        "as an idle-lease reuse refusal"
    ),
)
@pytest.mark.asyncio
async def test_pending_eta_budget_refusal_keeps_the_request_remote(
    monkeypatch, install_records, caplog
):
    """AC4 — the ETA budget bound refuses the reuse and says so.

    Idle capacity is never permission to start a doomed prefill: when the
    projected wait exceeds ``contention_queue_max_wait_seconds`` the reuse is
    refused, the request stays remote, and the refusal names the guard's own
    reason. The ``local_concurrency_limit`` fall-through is unchanged, so the
    refusal denominator stays comparable.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_cold_eta()
    install_records(
        {
            (ENDPOINT, OTHER): _idle_lease(OTHER, OTHER_TOKEN),
            (ENDPOINT, OTHER2): _idle_lease(OTHER2, OTHER2_TOKEN),
        }
    )
    calls: list[str] = []
    monkeypatch.setattr(provider, "_get_local_provider_endpoint", lambda *a, **k: ENDPOINT)
    config = _config(
        local_prefill_deadline_seconds=0, contention_queue_max_wait_seconds=1
    )

    result = await _route(
        monkeypatch, calls, estimated_tokens=100_000, cached_ratio=0.0, config=config
    )

    assert result.status_code == 200
    assert calls == ["remote"], "an ETA-refused reuse must stay remote"
    assert "reason=local_concurrency_limit" in caplog.text, (
        "the existing fall-through vocabulary must be unchanged (additive only)"
    )
    lines = _reuse_lines(caplog)
    assert lines, f"the refusal must be attributable, saw {caplog.text!r}"
    refused = [line for line in lines if _field(line, "outcome") == REUSE_REFUSED]
    assert refused, lines
    assert any(_field(line, "reason") == REASON_BUDGET for line in refused), refused


@pytest.mark.xfail(
    strict=True,
    reason=(
        f"pending {IMPL_ITEM}: the deadline-bound ETA refusal is not attributed "
        "as an idle-lease reuse refusal"
    ),
)
@pytest.mark.asyncio
async def test_pending_eta_deadline_refusal_keeps_the_request_remote(
    monkeypatch, install_records, caplog
):
    """AC4 — the ``local_prefill_deadline_seconds`` bound refuses the reuse.

    This is the failure mode that justified the earlier "do not preempt"
    decision (``LP-0MVK35UX20081BIB``): a prompt that cannot reach a first byte
    inside the deadline recreates the zero-progress 120 s eviction
    (``LP-0MVO8H7VQ003B12I``). The reuse must therefore be refused with the
    guard's ``prefill_eta_exceeds_deadline`` reason and the request stays
    remote.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_cold_eta()
    install_records(
        {
            (ENDPOINT, OTHER): _idle_lease(OTHER, OTHER_TOKEN),
            (ENDPOINT, OTHER2): _idle_lease(OTHER2, OTHER2_TOKEN),
        }
    )
    calls: list[str] = []
    monkeypatch.setattr(provider, "_get_local_provider_endpoint", lambda *a, **k: ENDPOINT)
    config = _config(
        local_prefill_deadline_seconds=90, contention_queue_max_wait_seconds=600
    )

    result = await _route(
        monkeypatch, calls, estimated_tokens=100_000, cached_ratio=0.0, config=config
    )

    assert result.status_code == 200
    assert calls == ["remote"], "a deadline-refused reuse must stay remote"
    assert "reason=local_concurrency_limit" in caplog.text, (
        "the existing fall-through vocabulary must be unchanged (additive only)"
    )
    lines = _reuse_lines(caplog)
    assert lines, f"the refusal must be attributable, saw {caplog.text!r}"
    refused = [line for line in lines if _field(line, "outcome") == REUSE_REFUSED]
    assert refused, lines
    assert any(_field(line, "reason") == REASON_DEADLINE for line in refused), refused


@pytest.mark.asyncio
async def test_genuinely_saturated_pool_still_falls_through(
    monkeypatch, install_records, caplog
):
    """AC3 — two generating slots keep today's fall-through, untouched.

    Genuine concurrency is never weakened: with both slots streaming there is
    no verified-idle lease to reuse, so the request falls through with
    ``local_concurrency_limit``, no reuse line is emitted, and neither
    generating record is disturbed.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    records = install_records(
        {
            (ENDPOINT, OTHER): _generating_record(OTHER, OTHER_TOKEN),
            (ENDPOINT, OTHER2): _generating_record(OTHER2, OTHER2_TOKEN),
        }
    )
    before = _snapshot()
    calls: list[str] = []
    monkeypatch.setattr(provider, "_get_local_provider_endpoint", lambda *a, **k: ENDPOINT)

    result = await _route(monkeypatch, calls)

    assert result.status_code == 200
    assert calls == ["remote"], "a full generating pool must still fall through"
    assert "reason=local_concurrency_limit" in caplog.text
    assert not _reuse_lines(caplog), "no lease is reusable, so no reuse is attributed"
    assert server.local_dispatch_records is records
    assert _snapshot() == before


@pytest.mark.asyncio
async def test_legacy_records_still_fall_through(
    monkeypatch, install_records, caplog
):
    """AC5 — legacy records keep the pre-change fall-through exactly.

    Without the ``streaming_dispatch_tokens`` marker a record cannot be
    verified idle, so the conservative outcome is today's: it counts, the pool
    reads 2/2, and the request falls through with no reuse attribution.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    records = install_records(
        {
            (ENDPOINT, OTHER): _legacy_record(OTHER, OTHER_TOKEN),
            (ENDPOINT, OTHER2): _legacy_record(OTHER2, OTHER2_TOKEN),
        }
    )
    calls: list[str] = []
    monkeypatch.setattr(provider, "_get_local_provider_endpoint", lambda *a, **k: ENDPOINT)

    result = await _route(monkeypatch, calls)

    assert result.status_code == 200
    assert calls == ["remote"]
    assert "reason=local_concurrency_limit" in caplog.text
    assert not _reuse_lines(caplog)
    assert records[(ENDPOINT, OTHER)]["active"] is True


@pytest.mark.asyncio
async def test_rollback_key_reproduces_pre_change_behaviour(
    monkeypatch, install_records, caplog
):
    """AC6 — the rollback key restores the pre-change routing byte-for-byte.

    With ``local_idle_lease_reuse_enabled: false`` an idle foreign lease counts
    as occupancy again, so the newcomer falls through with
    ``local_concurrency_limit`` and no reuse is attributed — even though the
    ETA guard would have admitted the prompt.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    install_records(
        {
            (ENDPOINT, OTHER): _idle_lease(OTHER, OTHER_TOKEN),
            (ENDPOINT, OTHER2): _idle_lease(OTHER2, OTHER2_TOKEN),
        }
    )
    calls: list[str] = []
    monkeypatch.setattr(provider, "_get_local_provider_endpoint", lambda *a, **k: ENDPOINT)

    result = await _route(monkeypatch, calls, config=_config(**{ROLLBACK_KEY: False}))

    assert result.status_code == 200
    assert calls == ["remote"], "the rollback must restore today's fall-through"
    assert "reason=local_concurrency_limit" in caplog.text
    assert not _reuse_lines(caplog)


# ======================================================================
# Pin audit
# ======================================================================


def test_idle_lease_reuse_pins_are_owned_and_strict():
    """Audit — every pending reuse pin names its owner via a strict xfail.

    Mirrors ``test_residency_attribution_pins_are_owned_and_strict``: a pin
    cannot be softened, un-owned or silently dropped, and a shipped pin (strict
    XPASS) forces the implementation child to delete the marker rather than
    leave a skipped test.
    """
    import sys

    module = sys.modules[__name__]
    missing = [name for name in REUSE_PINS if not hasattr(module, name)]
    assert not missing, f"reuse pins missing from the module: {missing}"
    for name, owners in REUSE_PINS.items():
        fn = getattr(module, name)
        marks = list(getattr(fn, "pytestmark", []) or [])
        xfails = [
            m
            for m in marks
            if getattr(getattr(m, "mark", m), "name", None) == "xfail"
        ]
        assert xfails, f"{name}: reuse pins must be strict xfail while pending"
        kwargs = getattr(getattr(xfails[0], "mark", xfails[0]), "kwargs", {})
        assert kwargs.get("strict") is True, f"{name}: xfail must be strict"
        reason = kwargs.get("reason", "")
        assert any(owner in reason for owner in owners), (
            f"{name}: xfail reason {reason!r} must name one of {owners}"
        )
