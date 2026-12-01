"""Client-identity contract for the audit lease response endpoints
(LP-0MX3VM2UA006J2AW, parent epic LP-0MX3LRGWF008CTK0).

The epic makes the audit lease responses echo the caller's identity
additively: ``client_ip`` and ``client_ip_source`` appear in the acquire, renew
and release bodies alongside the pre-existing keys. This module pins that at the
**HTTP endpoint layer** (via the real handlers and ASGI transport), which is the
surface a herdr client actually consumes:

- acquire (``POST /llama/local/audit/lease``) echoes the request identity;
- renew (``POST /llama/local/audit/lease/renew``) echoes the caller identity;
- release (``DELETE /llama/local/audit/lease/{session_id}``) echoes the
  *released lease's* identity (falling back to the caller for a missing lease);
- an unresolved identity is reported as ``"unknown"`` — never omitted or
  fabricated;
- every pre-existing field, status code and header keeps its name, type and
  meaning (additive only).

Unit-level payload coverage lives in ``test_audit_budget.py``; this module
deliberately exercises the wire contract instead of repeating it.
"""

from __future__ import annotations

import httpx
import pytest

from proxy import audit_budget


def _cfg(max_audits: int = 3, ttl: float = 3600.0) -> dict:
    """Config dict with a ``server.audit_admission`` block."""
    return {
        "server": {
            "audit_admission": {
                "max_audits": max_audits,
                "lease_ttl_seconds": ttl,
            }
        }
    }


#: Identity fields every lease response now carries, additively.
_IDENTITY_FIELDS = ("client_ip", "client_ip_source")


@pytest.fixture(autouse=True)
def _reset_budget():
    """Isolate the process-global audit registry per test."""
    audit_budget.reset()
    yield
    audit_budget.reset()


@pytest.fixture
def transport(monkeypatch):
    """ASGI transport over the real app, with a deterministic audit config."""
    monkeypatch.setattr("proxy.server.config", _cfg(max_audits=3))
    from proxy.server import app

    return httpx.ASGITransport(app=app)


def _assert_identity(body: dict, expected_ip: str, expected_source: str) -> None:
    """Assert both identity fields are present and truthful (never omitted)."""
    for field in _IDENTITY_FIELDS:
        assert field in body, f"response omitted additive identity field {field!r}"
    assert body["client_ip"] == expected_ip
    assert body["client_ip_source"] == expected_source


def _assert_exact_type(body: dict, key: str, expected_type: type) -> None:
    """Assert ``key`` is present and has the exact expected Python type."""
    assert key in body, f"response lost established field {key!r}"
    assert type(body[key]) is expected_type, (
        f"{key!r} re-typed: {type(body[key]).__name__} != {expected_type.__name__}"
    )


# ---------------------------------------------------------------------------
# Acquire — identity echoed additively
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_acquire_response_includes_direct_client_identity(transport):
    """A direct caller's identity appears in the 200 acquire body."""
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp = await client.post(
            "/llama/local/audit/lease", json={"session_id": "audit-direct"}
        )

    assert resp.status_code == 200
    body = resp.json()
    _assert_identity(body, "127.0.0.1", "direct")


@pytest.mark.asyncio
async def test_acquire_response_includes_forwarded_client_identity(transport):
    """``X-Forwarded-For`` (reverse-proxy) identity is echoed as ``header``."""
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp = await client.post(
            "/llama/local/audit/lease",
            json={"session_id": "audit-forwarded"},
            headers={"X-Forwarded-For": "203.0.113.9, 10.0.0.1"},
        )

    assert resp.status_code == 200
    body = resp.json()
    # The first hop is the client; the proxy hops are ignored.
    _assert_identity(body, "203.0.113.9", "header")


@pytest.mark.asyncio
async def test_acquire_response_includes_real_ip_client_identity(transport):
    """``X-Real-IP`` (single-hop reverse proxy) identity is echoed as ``header``."""
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp = await client.post(
            "/llama/local/audit/lease",
            json={"session_id": "audit-real-ip"},
            headers={"X-Real-IP": "198.51.100.23"},
        )

    assert resp.status_code == 200
    _assert_identity(resp.json(), "198.51.100.23", "header")


# ---------------------------------------------------------------------------
# Renew — identity echoed additively
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_renew_response_includes_client_identity(transport):
    """An existing lease's renew response echoes the caller identity."""
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        acquired = await client.post(
            "/llama/local/audit/lease", json={"session_id": "audit-renew"}
        )
        assert acquired.status_code == 200

        renewed = await client.post(
            "/llama/local/audit/lease/renew",
            json={"session_id": "audit-renew"},
            headers={"X-Real-IP": "198.51.100.77"},
        )

    assert renewed.status_code == 200
    body = renewed.json()
    _assert_identity(body, "198.51.100.77", "header")
    # Pre-existing renew fields keep their names and types.
    assert body["renewed"] is True
    _assert_exact_type(body, "lease_id", str)
    _assert_exact_type(body, "live", int)
    _assert_exact_type(body, "cap", int)
    _assert_exact_type(body, "expires_at", str)
    _assert_exact_type(body, "expires_in_s", float)


@pytest.mark.asyncio
async def test_renew_without_a_live_lease_still_reports_identity(transport):
    """The no-op renew still echoes identity rather than dropping it."""
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp = await client.post(
            "/llama/local/audit/lease/renew",
            json={"session_id": "audit-no-such-lease"},
            headers={"X-Forwarded-For": "192.0.2.10"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["renewed"] is False
    _assert_identity(body, "192.0.2.10", "header")


# ---------------------------------------------------------------------------
# Release — echoes the released lease's identity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_release_response_includes_released_lease_identity(transport):
    """The release body echoes the released lease's identity, not the caller's.

    The acquiring host (``X-Forwarded-For``) is authoritative for the lease, so
    a release issued from a *different* direct address still reports the
    identity the lease was attributed to.
    """
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        acquired = await client.post(
            "/llama/local/audit/lease",
            json={"session_id": "audit-release"},
            headers={"X-Forwarded-For": "198.51.100.7"},
        )
        assert acquired.status_code == 200
        assert acquired.json()["client_ip"] == "198.51.100.7"

        # Release without the forwarded header: the caller resolves as direct
        # 127.0.0.1, but the lease's recorded identity must win.
        released = await client.delete("/llama/local/audit/lease/audit-release")

    assert released.status_code == 200
    body = released.json()
    assert body["released"] is True
    _assert_identity(body, "198.51.100.7", "header")
    _assert_exact_type(body, "live", int)


@pytest.mark.asyncio
async def test_release_of_missing_lease_echoes_caller_identity(transport):
    """A missing-lease no-op echoes the caller identity (truthful fallback)."""
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp = await client.delete(
            "/llama/local/audit/lease/audit-nothing-held",
            headers={"X-Forwarded-For": "192.0.2.55"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["released"] is False
    _assert_identity(body, "192.0.2.55", "header")


# ---------------------------------------------------------------------------
# Unknown identity — explicit "unknown", never omitted or fabricated
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unknown_identity_is_reported_as_unknown(monkeypatch, transport):
    """An unresolved request identity renders as ``"unknown"``, additively.

    The resolver returns ``("unknown", "direct")`` when it cannot see any client
    address (e.g. a unix-socket or test transport without ``client``). Both
    fields must still be present and must not be guessed from anything else.
    """
    import proxy.handlers as handlers

    monkeypatch.setattr(
        handlers, "_resolve_client_ip", lambda request: ("unknown", "direct")
    )

    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp = await client.post(
            "/llama/local/audit/lease", json={"session_id": "audit-unknown"}
        )

    assert resp.status_code == 200
    body = resp.json()
    _assert_identity(body, "unknown", "direct")
    # The unknown identity is recorded, not fabricated from a placeholder.
    assert body["client_ip"] != ""
    assert body["client_ip_source"] != ""


# ---------------------------------------------------------------------------
# Additive-only: established fields, status codes and headers unchanged
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_acquire_response_is_additive_only(transport):
    """Every pre-existing acquire field survives with its exact type."""
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp = await client.post(
            "/llama/local/audit/lease", json={"session_id": "audit-shape"}
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["admit"] is True
    _assert_exact_type(body, "lease_id", str)
    _assert_exact_type(body, "session_id", str)
    _assert_exact_type(body, "cap", int)
    _assert_exact_type(body, "live", int)
    _assert_exact_type(body, "available", int)
    _assert_exact_type(body, "ttl_s", float)
    _assert_exact_type(body, "expires_at", str)
    _assert_exact_type(body, "expires_in_s", float)
    _assert_identity(body, "127.0.0.1", "direct")


@pytest.mark.asyncio
async def test_lease_status_codes_and_headers_unchanged(transport):
    """The wire status codes and response headers keep their meaning."""
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        admitted = await client.post(
            "/llama/local/audit/lease", json={"session_id": "audit-a"}
        )
        # A second, different session is saturated at cap=3? No — cap is 3, so
        # fill it, then the fourth is refused. This keeps the refusal path
        # deterministic and independent of the identity assertions above.
        for session in ("audit-b", "audit-c"):
            await client.post(
                "/llama/local/audit/lease", json={"session_id": session}
            )
        refused = await client.post(
            "/llama/local/audit/lease", json={"session_id": "audit-d"}
        )

    assert admitted.status_code == 200
    assert admitted.headers["X-Audit-Admission"] == "admit"
    assert admitted.headers["Cache-Control"] == "no-store"
    # The identity fields are additive: the body is still a JSON object.
    assert admitted.headers["content-type"].startswith("application/json")

    assert refused.status_code == 429
    assert refused.headers["X-Audit-Admission"] == "reject"
    assert refused.headers["X-Audit-Admission-Reason"] == "audit-budget-saturated"
    assert "Retry-After" in refused.headers
    assert refused.json()["admit"] is False
