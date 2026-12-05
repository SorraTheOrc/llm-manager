"""Status publication of the per-host lease map (LP-0MX3VNP2G0011N3Z).

``GET /llama/local/status`` publishes ``local_lease_hosts``: the additive
per-host map from the bounded local-dispatch lease registry
(``proxy/lease_hosts.py``, LP-0MX3VLSBB004VPNR) merged with each host's live
audit-tier lease count (``proxy/audit_budget.per_host_live_leases()``,
LP-0MX3VN1UW002TK7V).

Contract pinned here:

- one entry per host in the *union* of the two registries, keyed by the resolved
  client IP (the explicit ``unknown`` bucket is a normal key);
- every entry carries ``live_local_leases``, ``leases_opened``,
  ``leases_closed``, ``slot_seconds`` (lease wall-clock duration) and
  ``live_audit_leases``;
- a host known to only one registry is published with zeros for the other;
- ``status_schema_version`` is bumped to ``>= 10`` and the read is fail-open —
  an internal error yields an empty map (never a 5xx) and leaves every
  established field intact.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest

pytestmark = pytest.mark.refactor_parity

#: The additive field carrying the per-host map (pinned by the test item).
STATUS_FIELD = "local_lease_hosts"

#: The schema version that introduced the per-host map (9 was current before).
SCHEMA_VERSION_WITH_HOST_MAP = 10

#: The exact entry shape published for every host.
ENTRY_KEYS = {
    "live_local_leases",
    "leases_opened",
    "leases_closed",
    "slot_seconds",
    "live_audit_leases",
}


@pytest.fixture(name="transport")
def transport():
    """ASGI transport over the real proxy app (imported lazily)."""
    from proxy.server import app

    return httpx.ASGITransport(app=app)


@pytest.fixture(autouse=True)
def _hermetic_status(monkeypatch):
    """No live backend read, and empty lease registries around every test."""
    import proxy.server as srv

    from proxy import audit_budget, lease_hosts

    monkeypatch.setattr(
        srv,
        "query_llama_status",
        AsyncMock(return_value={"llama_server_running": False}),
    )
    lease_hosts.reset()
    lease_hosts.configure(None)
    audit_budget.reset()
    yield
    audit_budget.reset()
    lease_hosts.reset()
    lease_hosts.configure(None)


async def _get_status(transport) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        return await client.get("/llama/local/status")


def _hold_audit_lease(host: str) -> None:
    """Acquire one audit lease attributed to *host*."""
    from proxy import audit_budget

    audit_budget.acquire(
        {"server": {"audit_admission": {"max_audits": 3}}},
        f"audit-status-{host}",
        host,
        client_ip_source="header",
    )


@pytest.mark.asyncio
async def test_status_publishes_host_map_and_bumps_schema(transport):
    """AC1/AC2/AC3: the map carries local counters beside live audit leases."""
    from proxy import lease_hosts

    lease_hosts.observe_start("10.0.0.9")
    lease_hosts.observe_release("10.0.0.9", 1.5)
    lease_hosts.observe_start("10.0.0.9")
    _hold_audit_lease("10.0.0.9")

    response = await _get_status(transport)

    assert response.status_code == 200
    payload = response.json()
    assert payload["status_schema_version"] >= SCHEMA_VERSION_WITH_HOST_MAP
    assert STATUS_FIELD in payload

    hosts = payload[STATUS_FIELD]
    assert "10.0.0.9" in hosts
    entry = hosts["10.0.0.9"]
    assert set(entry) == ENTRY_KEYS
    assert entry["live_local_leases"] == 1
    assert entry["leases_opened"] == 2
    assert entry["leases_closed"] == 1
    assert entry["slot_seconds"] == pytest.approx(1.5)
    assert entry["live_audit_leases"] == 1


@pytest.mark.asyncio
async def test_host_with_only_local_leases_reports_zero_audit_leases(transport):
    """AC2: a host known only to the local registry still gets an entry."""
    from proxy import lease_hosts

    lease_hosts.observe_start("10.0.0.5")

    payload = (await _get_status(transport)).json()

    entry = payload[STATUS_FIELD]["10.0.0.5"]
    assert entry["live_local_leases"] == 1
    assert entry["live_audit_leases"] == 0


@pytest.mark.asyncio
async def test_host_with_only_an_audit_lease_reports_zero_local_counters(transport):
    """AC2: a host known only to the audit registry appears with local zeros."""
    _hold_audit_lease("10.0.0.77")

    payload = (await _get_status(transport)).json()

    entry = payload[STATUS_FIELD]["10.0.0.77"]
    assert entry["live_local_leases"] == 0
    assert entry["leases_opened"] == 0
    assert entry["leases_closed"] == 0
    assert entry["slot_seconds"] == 0.0
    assert entry["live_audit_leases"] == 1


@pytest.mark.asyncio
async def test_empty_registries_publish_an_empty_map(transport):
    """AC5: an empty registry is an empty map, never a missing field."""
    payload = (await _get_status(transport)).json()

    assert payload[STATUS_FIELD] == {}


@pytest.mark.asyncio
async def test_map_is_fail_open_when_the_local_snapshot_raises(
    transport, monkeypatch
):
    """AC4/AC5: a broken local registry never breaks the status read."""
    from proxy import lease_hosts

    def _boom():
        raise RuntimeError("lease snapshot exploded")

    monkeypatch.setattr(lease_hosts, "snapshot", _boom)
    _hold_audit_lease("10.0.0.31")

    response = await _get_status(transport)

    assert response.status_code == 200
    payload = response.json()
    # Local accounting is lost, but the audit half still publishes — no 5xx.
    entry = payload[STATUS_FIELD]["10.0.0.31"]
    assert entry["live_local_leases"] == 0
    assert entry["live_audit_leases"] == 1
    # Established fields keep their names and types.
    assert type(payload["status_schema_version"]) is int
    assert isinstance(payload["slots"], list)


@pytest.mark.asyncio
async def test_map_is_empty_when_every_lease_source_fails(transport, monkeypatch):
    """AC5: both sources failing degrades to an empty map, never a 5xx."""
    import proxy.audit_budget as audit_budget

    from proxy import lease_hosts

    def _boom_local():
        raise RuntimeError("lease snapshot exploded")

    def _boom_audit():
        raise RuntimeError("audit aggregation exploded")

    monkeypatch.setattr(lease_hosts, "snapshot", _boom_local)
    monkeypatch.setattr(audit_budget, "per_host_live_leases", _boom_audit)

    response = await _get_status(transport)

    assert response.status_code == 200
    payload = response.json()
    assert payload[STATUS_FIELD] == {}
    assert type(payload["status_schema_version"]) is int


@pytest.mark.asyncio
async def test_map_is_additive_beside_the_existing_audit_map(transport):
    """AC1: the established ``audit_leases_by_host`` map is untouched."""
    _hold_audit_lease("10.0.0.42")

    payload = (await _get_status(transport)).json()

    assert payload["audit_leases_by_host"] == {"10.0.0.42": 1}
    assert payload[STATUS_FIELD]["10.0.0.42"]["live_audit_leases"] == 1
    # The baseline scalar counters keep their names and meaning.
    assert payload["audit_leases_live"] == 1
