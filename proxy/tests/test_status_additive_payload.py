"""Additive-payload contract for ``GET /llama/local/status``
(LP-0MX3VM2UA006J2AW, parent epic LP-0MX3LRGWF008CTK0).

The parent epic adds per-host lease attribution to the status payload. That
change is **additive only**: every key that existed before the epic keeps its
name, shape, type and (for the same inputs) value, and a client that ignores the
new keys behaves exactly as it did before.

This module freezes that established surface:

- ``_BASELINE_KEY_TYPES`` is the key -> type contract captured before the epic
  landed. It is intentionally a *subset* check: new keys are allowed, a missing
  or re-typed baseline key is a regression.
- The endpoint still answers ``200`` with a JSON body (status code and response
  envelope unchanged).
- ``status_schema_version`` stays an ``int`` and only ever moves forward — the
  one established value that is *expected* to change (it is the documented
  additive-version marker, bumped precisely so an old client knows a new field
  exists).
- The new per-host map is present **alongside** the unchanged keys, proving the
  two coexist: an old client reading the baseline keys sees an identical shape.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import httpx
import pytest

# ---------------------------------------------------------------------------
# Frozen status contract
# ---------------------------------------------------------------------------

#: Keys published by ``GET /llama/local/status`` before the per-host lease
#: epic, with the exact Python type each one is rendered as. ``(a, b)`` means
#: the key is documented nullable and may be either type; ``type(value)`` is
#: compared exactly, so a ``bool`` never satisfies an ``int`` expectation.
_BASELINE_KEY_TYPES: dict[str, type | tuple[type, ...]] = {
    # Core liveness / activity
    "active_query": bool,
    "local_active_query": bool,
    "model_switch_in_progress": bool,
    "current_model": (str, type(None)),
    "llama_server_running": bool,
    # Slot counts and staleness
    "available_slots": int,
    "availability_unknown": bool,
    "total_slots": int,
    "slots_stale": bool,
    "slots_detail_stale": bool,
    "slot_counts_stale": bool,
    "slots_stale_reason": (str, type(None)),
    "slots_max_snapshot_age_seconds": float,
    "slots_snapshot_source": str,
    "slots_snapshot_age_seconds": (float, type(None)),
    "slots_field_sources": dict,
    "slots_metrics_available": (bool, type(None)),
    "local_in_flight_requests": int,
    "measured_in_flight_requests": int,
    "slots": list,
    # Prefill / queue ETA
    "prefill_eta_seconds": (float, type(None)),
    "queue_eta_seconds": (float, type(None)),
    "prefill_eta_kind": (str, type(None)),
    "prefill_eta_assumed_cached_ratio": float,
    "prefill_eta_reference_tokens": (int, type(None)),
    "prefill_eta_samples": int,
    "prefill_eta_calibrated": bool,
    "prefill_budget_seconds": (float, type(None)),
    "prefill_eta_stale": bool,
    "prefill_eta_age_seconds": (float, type(None)),
    "queue_eta_stale": bool,
    "queue_eta_age_seconds": (float, type(None)),
    # Deadline capacity
    "deadline_capacity_tokens": (int, type(None)),
    "deadline_capacity_calibrated": bool,
    "deadline_capacity_cold_ms_per_token": (float, type(None)),
    # Capacity hint / abandonment / local route
    "capacity_hint": str,
    "local_abandoned_slots": int,
    "local_route_available": bool,
    "local_route_reason": (str, type(None)),
    "local_route_cooldown_remaining_s": (int, type(None)),
    # Owner / idle
    "local_owner_session_id": (str, type(None)),
    "local_owner_lease_remaining_seconds": (float, type(None)),
    "local_idle_seconds": (float, type(None)),
    "local_last_activity_at": (str, type(None)),
    "local_last_activity_source": (str, type(None)),
    # Prefill serialisation
    "local_prefills_in_flight": int,
    "local_max_concurrent_prefills": int,
    "prefill_gate_waiters": int,
    # Local-admission reservations
    "reserved_outstanding": int,
    "reserved_issued": int,
    "reserved_used": int,
    "reserved_cancelled": int,
    "reserved_expired": int,
    # Audit-admission budget (established before the per-host epic)
    "audit_leases_live": int,
    "audit_leases_issued": int,
    "audit_leases_reclaimed": int,
    "audit_leases_released": int,
    "audit_refused_saturated": int,
    "audit_refused_unavailable": int,
    "audit_leases_by_host": dict,
    # Additive payload version (an int is the contract; the value may bump)
    "status_schema_version": int,
}

#: The ``status_schema_version`` that introduced the per-host work. The epic
#: bumps it *forward*; it must never regress below this baseline.
_BASELINE_SCHEMA_VERSION = 9

#: Additive fields introduced by LP-0MXAH59SM005A8LL: the admission bound
#: (the projected wait the guard itself refuses at/above) published distinctly
#: from the queue-wait budget, with the queue budget also available under an
#: unambiguous alias and a label naming the priority it applies to. These are
#: *additions*: every baseline key above keeps its name, type and meaning.
_ADDITIVE_ADMISSION_BUDGET_KEYS: dict[str, type | tuple[type, ...]] = {
    "prefill_admission_budget_seconds": (float, type(None)),
    "prefill_queue_wait_budget_seconds": (float, type(None)),
    "budget_priority": (str, type(None)),
}


def _allowed_types(expected: type | tuple[type, ...]) -> tuple[type, ...]:
    """Normalise a contract entry to a tuple of exact Python types."""
    return expected if isinstance(expected, tuple) else (expected,)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def transport():
    """ASGI transport over the real proxy app (imported lazily)."""
    from proxy.server import app

    return httpx.ASGITransport(app=app)


@pytest.fixture(autouse=True)
def _hermetic_status_queries(monkeypatch):
    """Keep this module hermetic: no live ``/slots`` or backend calls.

    Mirrors the stubbing in ``test_status_integration.py`` so the payload is
    deterministic regardless of what a previous test left in the process
    globals or what happens to be listening on this machine.
    """
    import proxy.observability as obs
    import proxy.server as srv

    async def _fake_query_slots(
        client, port, timeout=2.0, model=None, status_out=None
    ):
        if isinstance(status_out, dict):
            status_out.update({"status": 200, "reason": None})
        return 1, 3

    async def _fake_query_detail(port, timeout=2.0, model=None, _client=None):
        return [{"slot_id": 0, "is_processing": False, "n_decoded": 0}]

    monkeypatch.setattr(obs, "_query_slots", _fake_query_slots)
    monkeypatch.setattr(obs, "_query_slots_detail", _fake_query_detail)
    monkeypatch.setattr(
        srv,
        "query_llama_status",
        AsyncMock(return_value={"llama_server_running": False}),
    )


@pytest.fixture(autouse=True)
def _reset_audit_budget():
    """The status payload includes the audit registry; start and end empty."""
    from proxy import audit_budget

    audit_budget.reset()
    yield
    audit_budget.reset()


async def _get_status(transport) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        return await client.get("/llama/local/status")


# ---------------------------------------------------------------------------
# Additive-payload assertions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_keeps_every_established_key_with_the_same_type(transport):
    """No established key is removed, renamed or re-typed by the epic."""
    resp = await _get_status(transport)
    assert resp.status_code == 200
    payload = resp.json()

    missing = sorted(set(_BASELINE_KEY_TYPES) - set(payload))
    assert not missing, f"status payload lost established keys: {missing}"

    retyped = {
        key: (type(payload[key]).__name__, [t.__name__ for t in _allowed_types(expected)])
        for key, expected in _BASELINE_KEY_TYPES.items()
        if type(payload[key]) not in _allowed_types(expected)
    }
    assert not retyped, f"status payload re-typed established keys: {retyped}"


@pytest.mark.asyncio
async def test_status_only_adds_keys_never_removes_them(transport):
    """The payload is a superset of the frozen baseline (additive only)."""
    payload = (await _get_status(transport)).json()
    added = set(payload) - set(_BASELINE_KEY_TYPES)
    # New fields are expected; the contract is only that nothing baseline was
    # dropped. Reporting ``added`` in the assertion message makes the additive
    # change visible when the test fails.
    assert set(_BASELINE_KEY_TYPES).issubset(payload), (
        f"missing={sorted(set(_BASELINE_KEY_TYPES) - set(payload))} "
        f"added={sorted(added)}"
    )


@pytest.mark.asyncio
async def test_admission_budget_fields_are_additive_beside_the_established_surface(
    transport,
):
    """AC4 (LP-0MXAH59SM005A8LL): the new budgets never disturb old readers.

    A consumer parsing only the pre-existing fields is unaffected: every
    baseline key still has its name and type, ``prefill_budget_seconds``
    keeps its value semantics (the queue-wait budget, here repeated by the
    unambiguous alias), and the admission bound is published *beside* it.
    """
    payload = (await _get_status(transport)).json()

    # The additive fields are present with the documented types.
    for key, expected in _ADDITIVE_ADMISSION_BUDGET_KEYS.items():
        assert key in payload, f"additive admission-budget key missing: {key}"
        assert type(payload[key]) in _allowed_types(expected), (
            f"{key} has type {type(payload[key]).__name__}, "
            f"expected {[t.__name__ for t in _allowed_types(expected)]}"
        )

    # The pre-existing field is untouched and the alias names the same number.
    assert "prefill_budget_seconds" in _BASELINE_KEY_TYPES
    assert payload["prefill_queue_wait_budget_seconds"] == payload[
        "prefill_budget_seconds"
    ]
    if payload["prefill_budget_seconds"] is None:
        assert payload["budget_priority"] is None
    else:
        assert payload["budget_priority"] == "default"

    # The admission bound is read from the same helper the guard compares
    # against — never a second derivation of the queue-wait budget.
    import proxy.server as srv

    from proxy import prefill_eta as eta_module

    resolved_config = srv.config if isinstance(srv.config, dict) else {}
    admission = eta_module.admission_budget_seconds(resolved_config)
    expected_admission = round(admission, 1) if admission > 0 else None
    assert payload["prefill_admission_budget_seconds"] == expected_admission

    # An old reader sees an unchanged established surface.
    retyped = {
        key: type(payload[key]).__name__
        for key, expected in _BASELINE_KEY_TYPES.items()
        if type(payload[key]) not in _allowed_types(expected)
    }
    assert not retyped, f"admission-budget fields re-typed established keys: {retyped}"
    assert set(_BASELINE_KEY_TYPES).issubset(payload)


@pytest.mark.asyncio
async def test_status_schema_version_is_an_int_and_never_regresses(transport):
    """``status_schema_version`` is the documented bump; it only moves forward."""
    payload = (await _get_status(transport)).json()
    version = payload["status_schema_version"]
    assert type(version) is int
    assert version >= _BASELINE_SCHEMA_VERSION, (
        "status_schema_version regressed below the per-host baseline "
        f"({version} < {_BASELINE_SCHEMA_VERSION})"
    )


@pytest.mark.asyncio
async def test_status_response_envelope_unchanged(transport):
    """Status code and JSON response envelope are unchanged."""
    resp = await _get_status(transport)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    # An old client parses the body as plain JSON; no wrapper/envelope was
    # introduced around the established top-level object.
    body = resp.json()
    assert isinstance(body, dict)


@pytest.mark.asyncio
async def test_status_payload_round_trips_through_json(transport):
    """The payload is plain JSON — no non-serialisable type was introduced."""
    payload = (await _get_status(transport)).json()
    assert json.loads(json.dumps(payload)) == payload


@pytest.mark.asyncio
async def test_new_per_host_map_coexists_with_unchanged_established_keys(transport):
    """The new per-host map is present *beside* the unchanged baseline keys.

    A held audit lease is attributed to its host in ``audit_leases_by_host``;
    every established key keeps its exact type and the endpoint still answers
    ``200`` — i.e. a client that ignores the new map sees an unchanged payload.
    """
    from proxy import audit_budget

    audit_budget.acquire(
        {"server": {"audit_admission": {"max_audits": 3}}},
        "audit-status-host",
        "10.0.0.42",
        client_ip_source="header",
    )

    resp = await _get_status(transport)
    assert resp.status_code == 200
    payload = resp.json()

    # The additive field is keyed by resolved host.
    assert payload["audit_leases_by_host"] == {"10.0.0.42": 1}

    # ...while the established surface is untouched.
    retyped = {
        key: type(payload[key]).__name__
        for key, expected in _BASELINE_KEY_TYPES.items()
        if type(payload.get(key)) not in _allowed_types(expected)
    }
    assert not retyped, f"new map changed established key types: {retyped}"
    assert set(_BASELINE_KEY_TYPES).issubset(payload)
