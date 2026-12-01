"""Doc contract for the per-host lease wire surface (LP-0MX3VOIPG009J35F).

Parent epic LP-0MX3LRGWF008CTK0 required the delivered per-host lease surface to
be documented in three places:

* ``proxy/docs/routing.md`` — § *Cross-host audit admission budget* and
  § *Dispatch-lease occupancy and the denial line* (the per-host status field,
  the lease-response identity fields and the ``local_dispatch_outcome``
  ``client_ip`` / ``client_ip_source`` evidence);
* ``proxy/README.md`` — the status payload field table, its
  ``status_schema_version`` row, and the audit-lease endpoint section;
* the ``get_llama_local_status`` docstring in ``proxy/proxy/handlers.py``.

These pins compare the prose with the delivered code — the schema version the
handler publishes, the key set ``lease_hosts.snapshot()`` renders, the audit
response identity keys, the ``unknown`` token and the cardinality cap — so a
field rename, a cap change or a vocabulary drift cannot leave the docs stale.
Mirrors ``test_slots_status_read_contract_docs.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ROUTING = REPO_ROOT / "proxy" / "docs" / "routing.md"
README = REPO_ROOT / "proxy" / "README.md"
HANDLERS = REPO_ROOT / "proxy" / "proxy" / "handlers.py"
LEASE_HOSTS = REPO_ROOT / "proxy" / "proxy" / "lease_hosts.py"
CONFIG = REPO_ROOT / "proxy" / "config.yaml"

AUDIT_HEADING = "## Cross-host audit admission budget"
DISPATCH_HEADING = "## Dispatch-lease occupancy and the denial line"
README_AUDIT_HEADING = "#### Cross-host Audit Admission Budget"
STATUS_TABLE_MARKER = "| `local_lease_hosts`"
SCHEMA_ROW_MARKER = "| `status_schema_version`"


def _text(path: Path) -> str:
    assert path.exists(), f"{path} is missing"
    return path.read_text(encoding="utf-8")


def _normalised(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _section(text: str, heading: str) -> str:
    """The body of *heading* up to the next heading of the same or higher level."""
    assert heading in text, f"heading {heading!r} is missing"
    level = heading.split(" ", 1)[0]
    after = text.split(heading, 1)[1]
    terminator = re.search(rf"\n{re.escape(level)} ", after)
    return after if terminator is None else after[: terminator.start()]


def _table_row(text: str, marker: str) -> str:
    rows = [line for line in text.splitlines() if line.startswith(marker)]
    assert rows, f"table row {marker!r} is missing"
    return _normalised(rows[0])


def _status_handler_docstring() -> str:
    source = _text(HANDLERS)
    start = source.index("async def get_llama_local_status(")
    opening = source.index('"""', start)
    closing = source.index('"""', opening + 3)
    return source[opening + 3 : closing]


def _delivered_schema_version() -> int:
    versions = {
        int(match)
        for match in re.findall(
            r'"status_schema_version": (\d+)', _text(HANDLERS)
        )
    }
    assert versions, "handlers.py publishes no status_schema_version literal"
    assert len(versions) == 1, f"inconsistent schema versions: {sorted(versions)}"
    return versions.pop()


class TestStatusPayloadDocs:
    def test_readme_schema_row_quotes_the_delivered_version(self):
        version = _delivered_schema_version()
        row = _table_row(_text(README), SCHEMA_ROW_MARKER)
        assert f"currently `{version}`" in row
        assert "local_lease_hosts" in row, "the v10 bump must name the new field"

    def test_readme_per_host_row_documents_the_rendered_entry_keys(self):
        row = _table_row(_text(README), STATUS_TABLE_MARKER)
        for key in (
            "live_local_leases",
            "leases_opened",
            "leases_closed",
            "slot_seconds",
            "live_audit_leases",
        ):
            assert key in row, f"README row omits {key!r}"
            assert key in _text(LEASE_HOSTS) or key == "live_audit_leases"
        assert "lease wall-clock" in row
        assert "process-lifetime" in row and "restart" in row
        assert "X-Forwarded-For" in row
        assert "reverse proxy" in row

    def test_readme_per_host_row_documents_the_unknown_bucket_and_cap(self):
        row = _table_row(_text(README), STATUS_TABLE_MARKER)
        assert "`unknown`" in row
        assert "local_lease_hosts_max" in row or "bounded" in row.lower()


class TestAuditLeaseDocs:
    def test_readme_audit_section_documents_response_identity(self):
        section = _normalised(_section(_text(README), README_AUDIT_HEADING))
        assert "client_ip" in section and "client_ip_source" in section
        for verb in ("acquire", "renew", "release"):
            assert verb in section.lower()
        assert '"unknown"' in section or "`unknown`" in section

    def test_documented_unknown_token_matches_the_code(self):
        from proxy.audit_budget import UNKNOWN_CLIENT

        section = _text(README) + _text(ROUTING)
        assert f'"{UNKNOWN_CLIENT}"' in section or f"`{UNKNOWN_CLIENT}`" in section

    def test_routing_audit_section_carries_identity_and_per_host_count(self):
        section = _normalised(_section(_text(ROUTING), AUDIT_HEADING))
        assert "client_ip" in section and "client_ip_source" in section
        assert "audit_leases_by_host" in section
        assert "local_lease_hosts" in section
        assert "live_audit_leases" in section
        assert "lease wall-clock" in section
        assert "process-lifetime" in section
        assert "X-Forwarded-For" in section


class TestDispatchLeaseDocs:
    def test_routing_dispatch_section_documents_status_and_log_identity(self):
        section = _normalised(_section(_text(ROUTING), DISPATCH_HEADING))
        assert "local_lease_hosts" in section
        assert "local_lease_hosts_tracked" in section
        assert "local_dispatch_outcome" in section
        assert "client_ip" in section and "client_ip_source" in section

    def test_routing_dispatch_section_defines_slot_seconds_and_lifetime(self):
        section = _normalised(_section(_text(ROUTING), DISPATCH_HEADING))
        assert "slot_seconds" in section
        assert "lease wall-clock" in section
        assert "prefill/decode" in section
        assert "process-lifetime" in section and "restart" in section

    def test_routing_dispatch_section_bounds_cardinality_and_trust(self):
        from proxy.lease_hosts import DEFAULT_MAX_HOSTS

        section = _normalised(_section(_text(ROUTING), DISPATCH_HEADING))
        assert "local_lease_hosts_max" in section
        assert f"default {DEFAULT_MAX_HOSTS}" in section
        assert "X-Forwarded-For" in section
        assert "reverse proxy" in section
        assert "local_lease_hosts_max:" in _text(CONFIG)

    def test_routing_dispatch_section_states_additive_schema_bump(self):
        version = _delivered_schema_version()
        section = _normalised(_section(_text(ROUTING), DISPATCH_HEADING))
        assert "status_schema_version" in section
        assert f"{version}" in section


class TestHandlerDocstring:
    def test_docstring_documents_the_wire_contract(self):
        docstring = _normalised(_status_handler_docstring())
        version = _delivered_schema_version()
        assert "local_lease_hosts" in docstring
        assert f"status_schema_version: {version}" in docstring
        assert "local_lease_hosts_tracked" in docstring
        assert "lease wall-clock" in docstring
        assert "process-lifetime" in docstring and "restart" in docstring
        assert "X-Forwarded-For" in docstring
        assert "reverse proxy" in docstring
