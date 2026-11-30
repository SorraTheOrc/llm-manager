"""Doc/code drift pin for the busy-engine local-status read contract.

LP-0MW3ED7MN002LXLE (child of LP-0MW10EZXX004M7BI) requires the delivered read
contract to stay documented: the authoritative occupancy path per payload
field, the measured poll budget, the degradation meaning of ``slots_stale`` /
``slot_counts_stale`` / ``slots_detail_stale``, and the ``--metrics`` decision
where llama-server launch arguments live.

Mirrors ``test_slots_stale_reason_docs.py``: the prose is compared against the
code — the budget constants, and the real payload the busy-engine harness
serves — so a vocabulary, field-set or budget change cannot leave the docs
stale.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ROUTING = REPO_ROOT / "proxy" / "docs" / "routing.md"
README = REPO_ROOT / "proxy" / "README.md"
OPERATOR = REPO_ROOT / "docs" / "local-slots-observability.md"
TRIAGE = REPO_ROOT / "docs" / "dev" / "slots-500-triage.md"
MEASUREMENT = REPO_ROOT / "docs" / "dev" / "slots-busy-engine-measurement.md"
MODELS_INI = REPO_ROOT / "models.ini"

POLICY_HEADING = "### Occupancy read policy under a busy engine"
FIELD_SET_MARKER = "one entry per occupancy field:"
FIELD_SET_TERMINATOR = "— each with"


def _text(path: Path) -> str:
    assert path.exists(), f"{path} is missing"
    return path.read_text(encoding="utf-8")


def _normalised(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _policy_section() -> str:
    """The body of the busy-engine policy section (until the next heading)."""
    after = _text(ROUTING).split(POLICY_HEADING, 1)[1]
    return after.split("### ", 1)[0]


def _documented_field_set() -> set[str]:
    """The ``slots_field_sources`` keys the routing doc names."""
    text = _normalised(_text(ROUTING))
    after = text.split(FIELD_SET_MARKER, 1)[1]
    segment = after.split(FIELD_SET_TERMINATOR, 1)[0]
    return set(re.findall(r"`([a-z_]+)`", segment))


class TestBudgetMatchesCode:
    def test_documented_budgets_match_the_code_constants(self):
        from proxy.observability import (
            PROPS_GEOMETRY_TIMEOUT_SECONDS,
            STATUS_QUERY_TIMEOUT_DEFAULT_SECONDS,
        )

        detail = STATUS_QUERY_TIMEOUT_DEFAULT_SECONDS
        props = PROPS_GEOMETRY_TIMEOUT_SECONDS
        worst = detail + props
        for name, doc in (("routing.md", _text(ROUTING)), ("README.md", _text(README))):
            assert f"{detail:.1f} s" in doc, f"{name} does not quote the detail budget"
            assert f"{props:.2f} s" in doc, f"{name} does not quote the /props budget"
            assert f"{worst:.2f} s" in doc, f"{name} does not quote the worst case"

    def test_handler_uses_the_named_default_budget(self):
        import proxy.handlers as handlers
        from proxy.observability import STATUS_QUERY_TIMEOUT_DEFAULT_SECONDS

        assert (
            handlers.STATUS_QUERY_TIMEOUT_DEFAULT_SECONDS
            == STATUS_QUERY_TIMEOUT_DEFAULT_SECONDS
        ), "the status handler must read the documented STATUS_QUERY_TIMEOUT default"


class TestFieldSetMatchesPayload:
    def test_routing_doc_names_the_field_set(self):
        assert _documented_field_set() == {"total_slots", "available_slots", "slots"}

    @pytest.mark.asyncio
    async def test_documented_field_set_matches_the_delivered_payload(self):
        from test_slots_busy_engine_policy import BusySlotsStub, call_local_status

        payload, _ = await call_local_status(
            stub=BusySlotsStub(delay=0.0, payload=[])
        )
        assert set(payload["slots_field_sources"]) == _documented_field_set()


class TestDegradationContractIsDocumented:
    def test_three_freshness_fields_are_defined(self):
        section = _policy_section()
        for field in ("slot_counts_stale", "slots_detail_stale", "slots_stale"):
            assert f"`{field}`" in section, f"{field} is not defined in the policy"
        assert "served from cache" in section, (
            "slots_stale must say it is not a cache flag"
        )
        assert "expected" in section.lower(), (
            "detail staleness during a long prefill must be described as expected"
        )

    def test_authoritative_sources_are_named(self):
        section = _policy_section()
        assert "`/props`" in section
        assert "`/slots`" in section
        assert "`/health`" in section
        assert "not adopted" in section, "/metrics must be documented as rejected"

    def test_metrics_capability_flag_is_documented(self):
        assert "slots_metrics_available" in _text(ROUTING)
        assert "slots_metrics_available" in _text(README)

    def test_readme_stale_row_is_age_derived(self):
        row = next(
            line
            for line in _text(README).splitlines()
            if line.startswith("| `slots_stale`")
        )
        assert "age-derived" in row.lower(), (
            "proxy/README.md must describe slots_stale as age-derived, not as a cache flag"
        )
        assert "slots_max_snapshot_age_seconds" in row
        assert "came from the last-known cache" not in row

    def test_status_query_timeout_commentary_documents_the_contract(self):
        import inspect

        import proxy.handlers as handlers

        doc = inspect.getdoc(handlers.get_llama_local_status)
        assert doc is not None
        for token in (
            "STATUS_QUERY_TIMEOUT",
            "slots_field_sources",
            "slot_counts_stale",
            "slots_detail_stale",
            "slots_stale",
            "/props",
            "/metrics",
        ):
            assert token in doc, f"the handler commentary does not mention {token}"


class TestRelatedDocsAreUpdated:
    def test_measurement_records_where_the_verdict_was_applied(self):
        text = _text(MEASUREMENT)
        assert "Applied in code" in text
        assert "STATUS_QUERY_TIMEOUT_DEFAULT_SECONDS" in text
        assert "test_slots_status_read_contract_docs.py" in text

    def test_triage_doc_records_the_busy_engine_policy(self):
        text = _text(TRIAGE)
        assert "Busy-engine read policy" in text
        assert "slots-busy-engine-measurement.md" in text
        assert "1.25 s" in text

    def test_operator_doc_cross_references_the_contract(self):
        assert "routing.md" in _text(OPERATOR)

    def test_metrics_launch_decision_is_recorded_with_the_launch_args(self):
        text = _text(MODELS_INI)
        assert "metrics" in text
        assert "REJECTED" in text or "rejected" in text
        assert "slots-busy-engine-measurement.md" in text
