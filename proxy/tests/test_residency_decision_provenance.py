"""Decision-time residency provenance: snapshot age + refresh outcome
(LP-0MXBECMTA006JU7R, parent LP-0MX5CMQY1005FDLM AC2).

Every ``routing_resident_prefix`` decision line carries two additive suffix
fields *after* every pre-existing key (and after the warmth tail), so no
deployed positional consumer moves:

- ``residency_snapshot_age_s=<seconds|none>`` — the age of the residency
  snapshot the decision actually used, taken from the same
  ``ResidencyView.snapshot_age`` the ladder read. ``none`` when no snapshot
  exists or the residency gate is disabled (never ``0.000``, which would read
  as a snapshot taken at decision time).
- ``residency_refresh_outcome=<fresh|aged|absent|poll_failed|poll_timeout|poll_skipped>``
  — a closed-vocabulary outcome of the most recent snapshot refresh attempt,
  derived from the small module-level record in ``proxy.observability`` that
  the refresh path (``_periodic_broadcast_loop`` / the SSE initial payload)
  updates through ``record_slots_refresh_outcome``:
  ``fresh`` (stamp advanced inside ``RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS``),
  ``aged`` (stamp older than the ceiling), ``absent`` (never sampled),
  ``poll_failed`` (empty response / failed fetch), ``poll_timeout`` (the
  poll timed out) and ``poll_skipped`` (the ``_resolve_local_slots_target``
  ``(None, None)`` skip sentinel: no ``/slots`` request issued).

No synchronous ``/slots`` query is added anywhere on the admission path and
the ``known`` gate behaviour is unchanged (an aged snapshot still reports
``known=False``, which ``test_aged_snapshot_still_reports_unknown`` pins until
the fix child changes it deliberately).
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import proxy.measured_prefill as measured_prefill
import proxy.observability as observability
import proxy.provider as provider
import proxy.session as session_registry
import pytest
from proxy.residency import get_residency_view

MODEL = "Qwen3"
SESSION = "sess-a"
EST_TOKENS = 49_103
COLD_THRESHOLD = 25_000

#: A frozen monotonic instant; stamps are installed relative to it so the
#: snapshot age is exact and the clock is never read for real.
FROZEN = 1_000_000.0

REFRESH_OUTCOME_FRESH = "fresh"
REFRESH_OUTCOME_AGED = "aged"
REFRESH_OUTCOME_ABSENT = "absent"
REFRESH_OUTCOME_POLL_FAILED = "poll_failed"
REFRESH_OUTCOME_POLL_TIMEOUT = "poll_timeout"
REFRESH_OUTCOME_POLL_SKIPPED = "poll_skipped"

DOCS_PATH = Path(__file__).resolve().parents[1] / "docs" / "routing.md"


# ---------------------------------------------------------------------------
# Stubs — only the two documented residency sources are touched
# ---------------------------------------------------------------------------

def _slot(slot_id: int, context_tokens: int | None) -> dict:
    return {
        "slot_id": slot_id,
        "is_processing": True,
        "n_decoded": None,
        "context_tokens": context_tokens,
    }


def _install_slot_state(
    *,
    slots: list[dict],
    owners: dict[tuple, str],
    stamp: float,
) -> None:
    """Install a slot snapshot (stamped at *stamp*) and an ownership registry."""
    observability._last_slot_details_cache[:] = [dict(s) for s in slots]
    observability._last_slot_details_at = stamp
    session_registry._slot_owners.clear()
    session_registry._slot_owners.update(owners)


@pytest.fixture(autouse=True)
def _reset_residency_and_refresh_state():
    """Isolate the slot snapshot, ownership registry and refresh record."""
    observability._last_slot_details_cache[:] = []
    observability._last_slot_details_at = 0.0
    observability.reset_slots_stale_reason()
    observability.reset_slots_refresh_outcome()
    session_registry._slot_owners.clear()
    session_registry._slot_last_tenant.clear()
    measured_prefill.reset_measured_prefill()
    yield
    observability._last_slot_details_cache[:] = []
    observability._last_slot_details_at = 0.0
    observability.reset_slots_stale_reason()
    observability.reset_slots_refresh_outcome()
    session_registry._slot_owners.clear()
    session_registry._slot_last_tenant.clear()
    measured_prefill.reset_measured_prefill()


@pytest.fixture
def frozen_monotonic(monkeypatch):
    """Freeze ``time.monotonic`` for the residency view and the recorder."""
    monkeypatch.setattr(time, "monotonic", lambda: FROZEN)
    return FROZEN


def _decision_line(caplog) -> str:
    return next(
        record.getMessage()
        for record in caplog.records
        if "routing_resident_prefix" in record.getMessage()
    )


def _field(line: str, key: str) -> str | None:
    match = re.search(rf"\b{re.escape(key)}=(\S+)", line)
    return match.group(1) if match else None


def _keys(line: str) -> list[str]:
    return [part.split("=", 1)[0] for part in line.split() if "=" in part]


def _gate(view=None, *, min_ratio: float = 0.5, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(
            provider, "expected_cached_ratio", lambda *a, **k: 0.0
        )
    return provider._should_skip_local(
        MODEL,
        SESSION,
        {"messages": []},
        COLD_THRESHOLD,
        estimated_tokens=EST_TOKENS,
        resident_prefix_min_ratio=min_ratio,
        residency_view=view,
    )


# ---------------------------------------------------------------------------
# Closed vocabulary
# ---------------------------------------------------------------------------

def test_refresh_outcome_vocabulary_is_closed_and_documented():
    """The field vocabulary is enumerable, closed and documented in routing.md."""
    assert observability.RESIDENCY_REFRESH_OUTCOME_VOCABULARY == (
        REFRESH_OUTCOME_FRESH,
        REFRESH_OUTCOME_AGED,
        REFRESH_OUTCOME_ABSENT,
        REFRESH_OUTCOME_POLL_FAILED,
        REFRESH_OUTCOME_POLL_TIMEOUT,
        REFRESH_OUTCOME_POLL_SKIPPED,
    )
    docs = DOCS_PATH.read_text(encoding="utf-8")
    for value in observability.RESIDENCY_REFRESH_OUTCOME_VOCABULARY:
        assert f"`{value}`" in docs, f"{value!r} is not documented in routing.md"


def test_out_of_vocabulary_refresh_outcome_is_normalised_on_the_line(
    caplog, monkeypatch
):
    """A producer outside the vocabulary cannot widen it silently."""
    monkeypatch.setattr(provider, "residency_refresh_outcome", lambda: "bogus")
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        provider._log_residency_decision(
            session_id=SESSION,
            estimated_tokens=EST_TOKENS,
            decision="tenant_limit",
            model_name=MODEL,
            facts=None,
            min_ratio=0.5,
        )
    line = _decision_line(caplog)
    assert _field(line, "residency_refresh_outcome") == REFRESH_OUTCOME_ABSENT
    assert "bogus" not in line


def test_closed_refresh_outcome_helper_normalises_unknown_values():
    assert provider._closed_refresh_outcome("not_a_value") == REFRESH_OUTCOME_ABSENT
    assert provider._closed_refresh_outcome(None) == REFRESH_OUTCOME_ABSENT
    for value in observability.RESIDENCY_REFRESH_OUTCOME_VOCABULARY:
        assert provider._closed_refresh_outcome(value) == value


# ---------------------------------------------------------------------------
# Snapshot age — the age the decision actually used
# ---------------------------------------------------------------------------

def test_age_recorded_equals_the_age_the_decision_used(
    caplog, frozen_monotonic, monkeypatch
):
    """Frozen clock + aged snapshot: the line reports that exact age.

    The decision receives a view built at the frozen instant from a snapshot
    stamped 2.5 s earlier; the line must carry ``residency_snapshot_age_s``
    equal to the view's own ``snapshot_age`` — the age the ladder read.
    """
    assert frozen_monotonic == FROZEN
    _install_slot_state(
        slots=[_slot(0, EST_TOKENS)],
        owners={("", 0): SESSION},
        stamp=FROZEN - 2.5,
    )
    view = get_residency_view()
    assert view.snapshot_age == pytest.approx(2.5)

    facts = provider.resolve_resident_prefix(
        SESSION, EST_TOKENS, view=view, model_name=MODEL
    )
    assert facts.snapshot_age == view.snapshot_age

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = _gate(view=view, monkeypatch=monkeypatch)

    assert (skip, reason) == (False, None)
    line = _decision_line(caplog)
    assert _field(line, "residency_snapshot_age_s") == "2.500"
    assert _field(line, "residency_refresh_outcome") == REFRESH_OUTCOME_FRESH


def test_no_snapshot_reports_none_never_zero(caplog, frozen_monotonic):
    """No snapshot exists ⇒ ``residency_snapshot_age_s=none`` (never ``0.000``)."""
    facts = provider.resolve_resident_prefix(
        SESSION, EST_TOKENS, model_name=MODEL
    )
    assert facts.snapshot_age is None

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        provider._log_residency_decision(
            session_id=SESSION,
            estimated_tokens=EST_TOKENS,
            decision="unmeasured_residency_cold",
            model_name=MODEL,
            facts=facts,
            min_ratio=0.5,
        )

    line = _decision_line(caplog)
    assert _field(line, "residency_snapshot_age_s") == "none"
    assert "residency_snapshot_age_s=0" not in line
    assert _field(line, "residency_refresh_outcome") == REFRESH_OUTCOME_ABSENT


def test_disabled_gate_reports_none_never_zero(caplog, frozen_monotonic):
    """Gate disabled (no residency facts) ⇒ ``none``, never a fabricated 0."""
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        provider._log_residency_decision(
            session_id=SESSION,
            estimated_tokens=EST_TOKENS,
            decision="tenant_limit",
            model_name=MODEL,
            facts=None,
            min_ratio=0.5,
        )
    line = _decision_line(caplog)
    assert _field(line, "residency_snapshot_age_s") == "none"
    assert "residency_snapshot_age_s=0" not in line


def test_aged_snapshot_still_reports_unknown(caplog, frozen_monotonic, monkeypatch):
    """AC6 — the ``known`` gate is unchanged: an aged snapshot reports unknown.

    The age is still reported (12.000 s), so a stale-view refusal is
    attributable, but the view is ``known=False`` and the decision takes the
    unmeasured-cold path exactly as before this change. The later fix child
    is the one allowed to change this deliberately.
    """
    _install_slot_state(
        slots=[_slot(0, None)],
        owners={},
        stamp=FROZEN - 12.0,
    )
    view = get_residency_view()
    assert view.known is False
    assert view.snapshot_age == pytest.approx(12.0)

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = _gate(view=view, monkeypatch=monkeypatch)

    assert (skip, reason) == (True, provider.SKIP_REASON_UNMEASURED_COLD)
    line = _decision_line(caplog)
    assert _field(line, "residency_snapshot_age_s") == "12.000"
    assert _field(line, "residency_refresh_outcome") == REFRESH_OUTCOME_AGED
    assert "measurement=unavailable:stale_view" in line


def test_every_decision_has_exactly_one_of_each_provenance_field(caplog):
    """Admit, refusal and disabled-gate lines each carry both fields once."""
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        provider._log_residency_decision(
            session_id=SESSION,
            estimated_tokens=EST_TOKENS,
            decision="admit",
            model_name=MODEL,
            facts=None,
            min_ratio=0.5,
        )
        provider._log_residency_decision(
            session_id=SESSION,
            estimated_tokens=EST_TOKENS,
            decision="resident_prefix_insufficient",
            model_name=MODEL,
            facts=None,
            min_ratio=0.5,
        )
    lines = [r.getMessage() for r in caplog.records if "routing_resident_prefix" in r.getMessage()]
    assert len(lines) == 2
    for line in lines:
        assert line.count("residency_snapshot_age_s=") == 1
        assert line.count("residency_refresh_outcome=") == 1


def test_new_fields_are_appended_after_every_existing_suffix(caplog):
    """The two fields are the last keys — after warmth, pricing and pin."""
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        provider._log_residency_decision(
            session_id=SESSION,
            estimated_tokens=EST_TOKENS,
            decision="resident_prefix_insufficient",
            model_name=MODEL,
            min_ratio=0.5,
            pricing_tokens=900,
            pricing_basis="full",
            warmth_credit=0.72,
            warmth_own_ratio=0.2,
            warmth_decline="below_min_ratio",
        )
    keys = _keys(_decision_line(caplog))
    assert keys[-5:] == [
        "warmth_credit",
        "warmth_own_ratio",
        "warmth_decline",
        "residency_snapshot_age_s",
        "residency_refresh_outcome",
    ]
    assert keys.index("pricing_basis") < keys.index("warmth_credit")


# ---------------------------------------------------------------------------
# Refresh-outcome recorder
# ---------------------------------------------------------------------------

def test_recorder_distinguishes_timeout_empty_skip_and_success(
    frozen_monotonic,
):
    """Each refresh-attempt outcome maps onto its closed-vocabulary value."""
    _install_slot_state(
        slots=[_slot(0, EST_TOKENS)],
        owners={("", 0): SESSION},
        stamp=FROZEN - 0.5,
    )

    observability.record_slots_refresh_outcome(
        observability.SLOTS_REFRESH_ATTEMPT_TIMEOUT
    )
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_POLL_TIMEOUT

    observability.record_slots_refresh_outcome(
        observability.SLOTS_REFRESH_ATTEMPT_EMPTY_RESPONSE
    )
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_POLL_FAILED

    observability.record_slots_refresh_outcome(
        observability.SLOTS_REFRESH_ATTEMPT_SKIPPED
    )
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_POLL_SKIPPED

    observability.record_slots_refresh_outcome(
        observability.SLOTS_REFRESH_ATTEMPT_SUCCESS
    )
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_FRESH


def test_success_ages_out_to_aged(frozen_monotonic):
    """A success whose stamp aged past the ceiling reports ``aged``."""
    _install_slot_state(
        slots=[_slot(0, EST_TOKENS)],
        owners={("", 0): SESSION},
        stamp=FROZEN - 12.0,
    )
    observability.record_slots_refresh_outcome(
        observability.SLOTS_REFRESH_ATTEMPT_SUCCESS
    )
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_AGED


def test_never_sampled_reports_absent(frozen_monotonic):
    """No recorded attempt and no snapshot ⇒ ``absent``."""
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_ABSENT


def test_out_of_vocabulary_attempt_is_ignored():
    """An unrecognised attempt cannot widen the record or the vocabulary."""
    observability.record_slots_refresh_outcome(
        observability.SLOTS_REFRESH_ATTEMPT_SKIPPED
    )
    observability.record_slots_refresh_outcome("bogus_attempt")
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_POLL_SKIPPED


def test_recorder_never_raises_on_bad_input(frozen_monotonic):
    """Fail-open contract: a recorder fault must never break the refresh path."""

    class _Exploding:
        __hash__ = None

        def __eq__(self, other):
            raise RuntimeError("boom")

    # Must not raise, and the outcome stays inside the closed vocabulary.
    observability.record_slots_refresh_outcome(_Exploding())
    assert (
        observability.residency_refresh_outcome()
        in observability.RESIDENCY_REFRESH_OUTCOME_VOCABULARY
    )

    class _BadMapping(dict):
        def get(self, *args, **kwargs):
            raise RuntimeError("boom")

    observability._record_slots_refresh_result(
        [], status_out=_BadMapping()
    )
    assert (
        observability.residency_refresh_outcome()
        in observability.RESIDENCY_REFRESH_OUTCOME_VOCABULARY
    )


# ---------------------------------------------------------------------------
# Refresh path — the poll result is classified, never guessed
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, status_code: int, payload):
        self.status_code = status_code
        self._payload = payload

    async def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, *, status_code: int = 200, payload=None, raises=None):
        self._status_code = status_code
        self._payload = payload
        self._raises = raises

    async def get(self, url):
        if self._raises is not None:
            raise self._raises
        return _FakeResponse(self._status_code, self._payload)


@pytest.mark.asyncio
async def test_query_timeout_is_classified_as_poll_timeout(frozen_monotonic):
    status_out: dict = {}
    detail = await observability._query_slots_detail(
        8080,
        timeout=5.0,
        model=MODEL,
        _client=_FakeClient(raises=TimeoutError()),
        status_out=status_out,
    )
    assert detail == []
    assert status_out.get("reason") == "timeout"
    observability._record_slots_refresh_result(detail, status_out=status_out)
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_POLL_TIMEOUT


@pytest.mark.asyncio
async def test_empty_or_failed_response_is_poll_failed(frozen_monotonic):
    status_out: dict = {}
    detail = await observability._query_slots_detail(
        8080,
        timeout=5.0,
        model=MODEL,
        _client=_FakeClient(status_code=500, payload={"error": "boom"}),
        status_out=status_out,
    )
    assert detail == []
    observability._record_slots_refresh_result(detail, status_out=status_out)
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_POLL_FAILED


@pytest.mark.asyncio
async def test_successful_poll_is_fresh(frozen_monotonic):
    status_out: dict = {}
    payload = [{"id": 0, "is_processing": False, "next_token": {"n_decoded": 0}}]
    detail = await observability._query_slots_detail(
        8080,
        timeout=5.0,
        model=MODEL,
        _client=_FakeClient(status_code=200, payload=payload),
        status_out=status_out,
    )
    assert detail
    observability._resolve_slot_details_for_enrichment(detail)
    observability._record_slots_refresh_result(detail, status_out=status_out)
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_FRESH


def test_skip_sentinel_is_poll_skipped(frozen_monotonic):
    observability._record_slots_refresh_result([], skipped=True)
    assert observability.residency_refresh_outcome() == REFRESH_OUTCOME_POLL_SKIPPED


# ---------------------------------------------------------------------------
# Backward compatibility — existing order preserved, shipped parser unchanged
# ---------------------------------------------------------------------------

def _load_log_parser():
    import sys

    scripts = (
        Path(__file__).resolve().parents[2]
        / ".pi/skills/proxy-usage-analysis/scripts"
    )
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import log_parser

    return log_parser


def test_pre_change_line_parses_unchanged():
    """A pre-change ``routing_resident_prefix`` line reads exactly as before."""
    log_parser = _load_log_parser()
    line = (
        "2026-12-01 14:25:00,000 - INFO - routing_resident_prefix provider=local "
        "model=Qwen3 decision=resident_prefix_insufficient n_past_actual=none "
        "estimated_tokens=19600 reuse_ratio=none slot_owner_session=herdr-0001 "
        "residency_source=non_resident measurement=unavailable:no_slot "
        "min_ratio=0.50 tenants=2 occupants=1 session=sess-returning "
        "threshold_applied=cold threshold_value=38000 admission_overhead_ms=0.412 "
        "slot_candidate=none new_tokens=none residency_cause=foreign_lease"
    )
    event = log_parser.parse_log_line(line)
    assert event is not None
    assert event.kind == "residency_decision"
    assert event.decision == "resident_prefix_insufficient"
    assert event.provider == "local"
    assert event.model == "Qwen3"
    assert event.session == "sess-returning"
    assert event.slot_owner_session == "herdr-0001"
    assert event.residency_source == "non_resident"
    assert event.measurement == "unavailable:no_slot"
    assert event.estimated_tokens == 19600
    assert event.n_past_actual is None
    assert event.reuse_ratio is None
    assert event.no_slot_cause is None


def test_new_line_keeps_every_pre_existing_field_parseable(caplog):
    """Appending the two fields leaves every parser-read field unchanged."""
    log_parser = _load_log_parser()
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        provider._log_residency_decision(
            session_id=SESSION,
            estimated_tokens=EST_TOKENS,
            decision="admit",
            model_name=MODEL,
            facts=None,
            min_ratio=0.5,
        )
    message = _decision_line(caplog)
    event = log_parser.parse_log_line(
        f"2026-12-12 10:00:00,000 - INFO - {message}"
    )
    assert event is not None
    assert event.kind == "residency_decision"
    assert event.decision == "admit"
    assert event.model == MODEL
    assert event.session == SESSION
    assert event.estimated_tokens == EST_TOKENS
    assert event.measurement == "unavailable:stale_view"


# ---------------------------------------------------------------------------
# no_slot cause split (scope update)
# ---------------------------------------------------------------------------

def test_no_slot_cause_vocabulary_distinguishes_the_three_causes():
    """The ``no_slot`` residual keeps its three documented causes.

    Each cause has a behavioural test in
    ``test_no_slot_cause_attribution.py`` (first_dispatch / pool_exhausted /
    reassigned_in_turn); this pin keeps the vocabulary aligned with the
    scope update's three definitions.
    """
    assert provider.NO_SLOT_CAUSE_VOCABULARY == (
        "first_dispatch",
        "pool_exhausted",
        "reassigned_in_turn",
    )
