"""Never-started release-mechanism classification (LP-0MX91ERJL0002ER9 AC1).

The script under test (``proxy/scripts/analyse_never_started_mechanism.py``)
classifies the never-started post-acceptance aborts of a window into the three
parent-named mechanisms, citing the ``lease_released`` →
``local_eviction_after_acceptance`` sequence plus the ``status_request``
admission view. The tests pin the *contract*, not the implementation:

- a second dispatch record in flight, another session's prefill progress, or a
  measured ``queue_wait_s`` ⇒ ``queue_wait_behind_other_prefill``;
- a withheld availability view at the release instant (``availability_unknown``
  / ``slot_counts_stale``) with no slot attribution ⇒ ``blind_progress_signal``,
  and a ``0`` under that flag must never be read as "the backend was full";
- a bound slot reported idle by ``/slots`` (``task_id_not_started``) with no
  queue evidence ⇒ ``admission_could_not_complete``;
- no status sample inside the dispatch window ⇒ ``unclassifiable`` (never
  inferred);
- the budget decision must satisfy the ordering the startup assert enforces
  (30 s < 45 s < 90 s < 840 s < 900 s) and record the producer's operational
  definition of "backend started";
- the never-started population splits into *resolved* slot ids, *countably
  unattributable* events (an explicit ``slot_id_unavailable_reason=``) and
  *blind* events (no reason emitted — a pre-change line), the three summing
  exactly to the never-started total (LP-0MXAZMDXX000OAD7);
- a re-run over the committed W4 corpus (the raw eviction lines quoted in
  ``docs/dev/never-started-mechanism-w4-24h.json``) reproduces the 78/68
  baseline with every unattributable event still blind: the pre-change corpus
  carries no reason field, so the analyser never retroactively "improves" a
  historical figure.
"""

from __future__ import annotations

import importlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

WINDOW_START = datetime(2026, 12, 1, 0, 0, 0)
WINDOW_END = datetime(2026, 12, 1, 1, 0, 0)

#: The committed W4 window (LP-0MXAZMDXX000OAD7 AC) and its published dataset.
W4_START = datetime(2026, 12, 2, 21, 45, 0)
W4_END = datetime(2026, 12, 3, 21, 45, 0)
W4_DATASET = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "dev"
    / "never-started-mechanism-w4-24h.json"
)


def _view(ts, *, available="1", unknown="false", stale="false", in_flight="1",
          measured="1", hosts="1", owner="other-holder", hint="idle") -> str:
    return (
        f"{ts} - INFO - status_request active_query=true availability_unknown={unknown} "
        f"available_slots={available} capacity_hint={hint} latency_ms=5 "
        f"llama_server_running=true local_in_flight_requests={in_flight} "
        f"local_lease_hosts_tracked={hosts} local_owner_session_id={owner} "
        f"measured_in_flight_requests={measured} slot_counts_stale={stale} "
        f"total_slots=2"
    )


FIXTURE_LINES = [
    # --- queue wait: second dispatch record in flight at release, and the
    # denied line names the other owner with a genuinely full backend.
    "2026-12-01 00:01:00,000 - INFO - lease_acquired session=u-queue endpoint=http://localhost:8080",
    _view("2026-12-01 00:01:02,000", available="0", unknown="false", in_flight="2",
          owner="other-holder"),
    "2026-12-01 00:01:05,000 - INFO - local_dispatch_denied session=u-queue owner=other-holder "
    "llama_available_slots=0 prefill_in_flight=1",
    "2026-12-01 00:02:00,000 - WARNING - lease_released session=u-queue reason=prefill_eta_exceeded "
    "elapsed_s=60.0 stalled_for_s=60.0",
    "2026-12-01 00:02:00,000 - ERROR - local_eviction_after_acceptance session=u-queue "
    "reason=prefill_eta_exceeded estimated_tokens=1000 new_tokens=1000 eta_prefill_s=10.0 "
    "elapsed_s=60.0 slot_id=unknown llama_task_id=unknown endpoint=local task_started=no "
    "progress_observed=no queue_wait_s=4.2",
    # --- blind signal: the availability view is withheld at the release instant
    # (available_slots=0 published under availability_unknown=true — *unknown*,
    # never "full"), no slot attribution, no queue evidence.
    _view("2026-12-01 00:10:00,000", available="0", unknown="true", stale="true",
          in_flight="1", owner="u-blind"),
    "2026-12-01 00:10:30,000 - WARNING - lease_released session=u-blind reason=prefill_eta_exceeded "
    "elapsed_s=30.0 stalled_for_s=30.0",
    "2026-12-01 00:10:30,000 - ERROR - local_eviction_after_acceptance session=u-blind "
    "reason=prefill_eta_exceeded estimated_tokens=1000 new_tokens=1000 eta_prefill_s=10.0 "
    "elapsed_s=30.0 slot_id=unknown llama_task_id=unknown endpoint=local task_started=no "
    "progress_observed=no queue_wait_s=unknown",
    # --- second blind signal: a free slot *was* published at the release
    # instant, so the cut cannot be a queue cut either.
    _view("2026-12-01 00:15:00,000", available="1", unknown="false", in_flight="1",
          owner="u-blind2"),
    "2026-12-01 00:15:20,000 - WARNING - lease_released session=u-blind2 reason=prefill_eta_exceeded "
    "elapsed_s=20.0 stalled_for_s=20.0",
    "2026-12-01 00:15:20,000 - ERROR - local_eviction_after_acceptance session=u-blind2 "
    "reason=prefill_eta_exceeded estimated_tokens=1200 new_tokens=1200 eta_prefill_s=9.0 "
    "elapsed_s=20.0 slot_id=unknown llama_task_id=unknown endpoint=local task_started=no "
    "progress_observed=no queue_wait_s=unknown",
    # --- admission incomplete: slot bound, /slots reported it idle
    # (task_id_not_started), a fresh free slot existed — the admission never
    # produced a task on its own slot.
    _view("2026-12-01 00:20:00,000", available="1", unknown="false", in_flight="1",
          owner="u-adm"),
    "2026-12-01 00:21:00,000 - WARNING - lease_released session=u-adm reason=prefill_stalled "
    "elapsed_s=60.0 stalled_for_s=60.0",
    "2026-12-01 00:21:00,000 - ERROR - local_eviction_after_acceptance session=u-adm "
    "reason=prefill_stalled estimated_tokens=2000 new_tokens=0 eta_prefill_s=unknown "
    "elapsed_s=60.0 slot_id=1 llama_task_id=unknown endpoint=local "
    "llama_task_id_reason=task_id_not_started task_started=no progress_observed=no "
    "queue_wait_s=unknown",
    # --- unclassifiable: 0.1 s dispatch below the poll spacing; the only status
    # sample in the window sits *before* the (unknown) dispatch start.
    _view("2026-12-01 00:30:00,000"),
    "2026-12-01 00:30:30,000 - WARNING - lease_released session=u-fast reason=measured_cache_deficit "
    "elapsed_s=0.1 stalled_for_s=0.0",
    "2026-12-01 00:30:30,001 - ERROR - local_eviction_after_acceptance session=u-fast "
    "reason=measured_cache_deficit estimated_tokens=1000 new_tokens=0 eta_prefill_s=5.0 "
    "elapsed_s=0.1 slot_id=0 llama_task_id=unknown endpoint=local "
    "llama_task_id_reason=task_id_not_started task_started=no progress_observed=no "
    "queue_wait_s=unknown",
]


#: Attribution fixture (LP-0MXAZMDXX000OAD7): one resolved slot, one
#: *countably unattributable* eviction (slot unknown **with** an explicit
#: ``slot_id_unavailable_reason=`` from the closed C3 vocabulary) and one
#: *blind* eviction (slot unknown, no reason emitted — a pre-change line).
#: The countable event's view is withheld, so only the explicit-reason
#: preference can distinguish it from the blind one in ``facts``.
ATTRIBUTION_FIXTURE_LINES = [
    _view("2026-12-01 00:05:30,000", available="1", unknown="false", in_flight="1",
          owner="u-resolved"),
    "2026-12-01 00:06:00,000 - WARNING - lease_released session=u-resolved reason=prefill_stalled "
    "elapsed_s=30.0 stalled_for_s=30.0",
    "2026-12-01 00:06:00,000 - ERROR - local_eviction_after_acceptance session=u-resolved "
    "reason=prefill_stalled estimated_tokens=1000 new_tokens=0 eta_prefill_s=unknown "
    "elapsed_s=30.0 slot_id=2 llama_task_id=unknown endpoint=local "
    "llama_task_id_reason=task_id_not_started task_started=no progress_observed=no "
    "queue_wait_s=unknown",
    _view("2026-12-01 00:10:30,000", available="0", unknown="true", stale="true",
          in_flight="1", owner="u-countable"),
    "2026-12-01 00:11:00,000 - WARNING - lease_released session=u-countable reason=prefill_eta_exceeded "
    "elapsed_s=30.0 stalled_for_s=30.0",
    "2026-12-01 00:11:00,000 - ERROR - local_eviction_after_acceptance session=u-countable "
    "reason=prefill_eta_exceeded estimated_tokens=1000 new_tokens=1000 eta_prefill_s=10.0 "
    "elapsed_s=30.0 slot_id=unknown llama_task_id=unknown endpoint=local "
    "slot_id_unavailable_reason=session_not_registered task_started=no "
    "progress_observed=no queue_wait_s=unknown",
    _view("2026-12-01 00:15:30,000", available="0", unknown="true", stale="true",
          in_flight="1", owner="u-blind3"),
    "2026-12-01 00:16:00,000 - WARNING - lease_released session=u-blind3 reason=prefill_eta_exceeded "
    "elapsed_s=30.0 stalled_for_s=30.0",
    "2026-12-01 00:16:00,000 - ERROR - local_eviction_after_acceptance session=u-blind3 "
    "reason=prefill_eta_exceeded estimated_tokens=1000 new_tokens=1000 eta_prefill_s=10.0 "
    "elapsed_s=30.0 slot_id=unknown llama_task_id=unknown endpoint=local task_started=no "
    "progress_observed=no queue_wait_s=unknown",
]


@pytest.fixture(name="script")
def _script():
    """Import the analyser from ``proxy/scripts`` (no package there)."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("analyse_never_started_mechanism")


@pytest.fixture(name="report")
def _report(script):
    evidence = script.parse_evidence(list(FIXTURE_LINES), WINDOW_START, WINDOW_END)
    log = script.residual.parse_window(list(FIXTURE_LINES), WINDOW_START, WINDOW_END)
    return script.build_report(log, evidence, WINDOW_START, WINDOW_END, ["fixture"])


@pytest.fixture(name="by_session")
def _by_session(report):
    return {row["session"]: row for row in report["events"]}


@pytest.fixture(name="attribution_report")
def _attribution_report(script):
    evidence = script.parse_evidence(
        list(ATTRIBUTION_FIXTURE_LINES), WINDOW_START, WINDOW_END
    )
    log = script.residual.parse_window(
        list(ATTRIBUTION_FIXTURE_LINES), WINDOW_START, WINDOW_END
    )
    return script.build_report(log, evidence, WINDOW_START, WINDOW_END, ["fixture"])


def test_each_fixture_event_classifies_to_its_mechanism(by_session):
    assert by_session["u-queue"]["mechanism"] == "queue_wait_behind_other_prefill"
    assert by_session["u-blind"]["mechanism"] == "blind_progress_signal"
    assert by_session["u-adm"]["mechanism"] == "admission_could_not_complete"
    assert by_session["u-fast"]["mechanism"] == "unclassifiable"


def test_queue_evidence_is_cited_from_the_log(script, by_session):
    row = by_session["u-queue"]
    facts = row["facts"]
    assert "second_dispatch_record_in_flight" in facts["queue_evidence"]
    assert facts["denied_evidence"][0]["owner"] == "other-holder"
    assert facts["available_slots_at_release"] == 0
    # measure a genuine zero only when the view is fresh
    assert facts["fresh_zero_slot_polls"] == 1
    assert row["facts"]["cites"]["lease_released"].endswith(
        "lease_released session=u-queue reason=prefill_eta_exceeded elapsed_s=60.0 stalled_for_s=60.0"
    )
    assert "task_started=no" in row["facts"]["cites"]["local_eviction_after_acceptance"]


def test_withheld_zero_is_unknown_never_full(by_session):
    facts = by_session["u-blind"]["facts"]
    assert facts["available_slots_at_release"] == 0
    assert facts["availability_unknown_at_release"] is True
    assert facts["slot_counts_stale_at_release"] is True
    # the published 0 must NOT count as a proven-no-free-slot signal
    assert facts["fresh_zero_slot_polls"] == 0
    assert facts["withheld_availability_polls"] == 1
    assert facts["blind_evidence"] == "availability_withheld"


def test_free_slot_at_release_is_also_blind(by_session):
    facts = by_session["u-blind2"]["facts"]
    assert facts["available_slots_at_release"] == 1
    assert facts["availability_unknown_at_release"] is False
    assert facts["blind_evidence"] == "free_slot_at_release"


def test_admission_incomplete_requires_bound_slot_and_no_queue(by_session):
    row = by_session["u-adm"]
    facts = row["facts"]
    assert facts["slot_id"] == 1
    assert row["task_id_reason"] == "task_id_not_started"
    assert facts["queue_evidence"] == []
    assert facts["fresh_free_slot_polls"] >= 1


def test_unclassifiable_never_inferred_on_no_sample(by_session):
    row = by_session["u-fast"]
    assert row["mechanism"] == "unclassifiable"
    assert row["facts"]["reason"] == "no_status_sample_in_dispatch_window"


def test_population_and_dominant_mechanism(report):
    population = report["population"]
    assert population["post_acceptance_aborts"] == 5
    assert population["never_started"] == 5
    assert population["evidenced_never_started"] == 2
    assert population["unattributable_never_started"] == 3
    assert report["dominant_mechanism"] == "blind_progress_signal"
    buckets = report["by_bucket"]
    # the two mechanisms split exactly along attributability in this fixture
    assert buckets["evidenced_never_started"]["dominant_mechanism"] == (
        "admission_could_not_complete"
    )
    assert buckets["unattributable_slot"]["dominant_mechanism"] == (
        "blind_progress_signal"
    )
    assert buckets["evidenced_never_started"]["residual_unclassifiable_share"] == 0.5
    assert buckets["unattributable_slot"]["residual_unclassifiable_share"] == 0.0


def test_budget_decision_ordering_holds(script, report):
    budget = report["budget_decision"]
    assert budget["knob"] == "local_dispatch_queue_wait_budget_seconds"
    assert budget["value_seconds"] == 45.0
    assert budget["ordering_holds"] is True
    ordering = budget["ordering"]
    contention = ordering["contention_queue_max_wait_seconds"]
    budget_value = ordering["local_dispatch_queue_wait_budget_seconds"]
    deadline = ordering["local_prefill_deadline_seconds_documented_default"]
    first_byte = ordering["local_dispatch_first_byte_timeout_seconds"]
    max_prefill = ordering["local_dispatch_max_prefill_seconds"]
    assert contention < budget_value < deadline < first_byte < max_prefill
    assert "occupied by a different id_task" in budget["backend_started_definition"]


def test_report_is_json_serialisable_and_commands_are_recorded(script, report):
    blob = json.dumps(report)
    assert report["command"].startswith("python3 proxy/scripts/analyse_never_started_mechanism.py")
    assert report["source"]["duplicate_lines_dropped"] == 0
    assert blob  # serialises without error


# ---------------------------------------------------------------------------
# Attributable vs countable vs blind absence (LP-0MXAZMDXX000OAD7)
# ---------------------------------------------------------------------------


def test_slot_id_resolution_block_counts_the_three_ways(script, attribution_report):
    resolution = attribution_report["slot_id_resolution"]
    assert resolution["never_started_total"] == 3
    assert resolution["resolved_slot_id"] == 1
    assert resolution["countably_unattributable"] == 1
    assert resolution["blind_no_reason_emitted"] == 1
    assert resolution["by_unavailable_reason"] == {"session_not_registered": 1}
    # the consistency assertion's contract, pinned from the outside: the three
    # ways sum exactly to the never-started total
    assert (
        resolution["resolved_slot_id"]
        + resolution["countably_unattributable"]
        + resolution["blind_no_reason_emitted"]
    ) == resolution["never_started_total"]


def test_every_event_record_carries_the_reason_field(attribution_report):
    by_session = {
        row["session"]: row for row in attribution_report["events"]
    }
    assert "slot_id_unavailable_reason" in by_session["u-countable"]
    assert by_session["u-countable"]["slot_id_unavailable_reason"] == (
        "session_not_registered"
    )
    # a resolved slot carries no reason, and a pre-change line carries none
    assert by_session["u-resolved"]["slot_id_unavailable_reason"] is None
    assert by_session["u-blind3"]["slot_id_unavailable_reason"] is None


def test_blind_classification_prefers_the_explicit_reason(attribution_report):
    by_session = {
        row["session"]: row for row in attribution_report["events"]
    }
    countable = by_session["u-countable"]
    blind = by_session["u-blind3"]
    # both are blind *mechanisms* on a withheld view, but the explicit reason
    # keeps them distinguishable in facts
    assert countable["mechanism"] == "blind_progress_signal"
    assert blind["mechanism"] == "blind_progress_signal"
    assert countable["facts"]["blind_evidence"] == (
        "explicit_unavailable_reason:session_not_registered"
    )
    assert countable["facts"]["slot_id_unavailable_reason"] == (
        "session_not_registered"
    )
    assert blind["facts"]["blind_evidence"] == "availability_withheld"
    assert blind["facts"]["slot_id_unavailable_reason"] is None


def test_unattributable_never_started_meaning_is_unchanged(attribution_report):
    # still "events whose task id could not be attributed": the countable and
    # blind events carry no task_id_reason, the resolved one does
    assert attribution_report["population"]["unattributable_never_started"] == 2
    assert attribution_report["population"]["evidenced_never_started"] == 1


def test_resolution_assertion_catches_a_reason_on_a_resolved_slot(script):
    # the proxy contract emits a reason only for slot_id=unknown; a resolved
    # line carrying one is a data anomaly the sum assertion must refuse.
    lines = [
        _view("2026-12-01 00:05:00,000", available="1", owner="u-anomaly"),
        "2026-12-01 00:06:00,000 - WARNING - lease_released session=u-anomaly "
        "reason=prefill_stalled elapsed_s=30.0 stalled_for_s=30.0",
        "2026-12-01 00:06:00,000 - ERROR - local_eviction_after_acceptance "
        "session=u-anomaly reason=prefill_stalled estimated_tokens=1000 "
        "new_tokens=0 eta_prefill_s=unknown elapsed_s=30.0 slot_id=5 "
        "llama_task_id=unknown endpoint=local "
        "slot_id_unavailable_reason=ambiguous_processing_slots "
        "llama_task_id_reason=task_id_not_started task_started=no "
        "progress_observed=no queue_wait_s=unknown",
    ]
    evidence = script.parse_evidence(lines, WINDOW_START, WINDOW_END)
    log = script.residual.parse_window(lines, WINDOW_START, WINDOW_END)
    with pytest.raises(AssertionError):
        script.build_report(log, evidence, WINDOW_START, WINDOW_END, ["fixture"])


def test_w4_corpus_rerun_reproduces_the_78_68_baseline(script):
    # The raw W4 logs have rotated out; the committed dataset is the only
    # surviving copy of the corpus, quoting every eviction line verbatim in
    # facts.cites. Re-running the parse + resolution pipeline over those lines
    # must reproduce the published baseline exactly: 78 never-started, 68
    # unattributable, 10 resolved, and — because the pre-change corpus carries
    # no reason field — all 68 still blind.
    assert W4_DATASET.is_file(), f"committed W4 dataset missing: {W4_DATASET}"
    dataset = json.loads(W4_DATASET.read_text())
    lines = [
        row["facts"]["cites"]["local_eviction_after_acceptance"]
        for row in dataset["events"]
    ]
    assert len(lines) == 78
    evidence = script.parse_evidence(lines, W4_START, W4_END)
    log = script.residual.parse_window(lines, W4_START, W4_END)
    report = script.build_report(log, evidence, W4_START, W4_END, ["w4-rerun"])
    population = report["population"]
    assert population["never_started"] == 78
    assert population["unattributable_never_started"] == 68
    resolution = report["slot_id_resolution"]
    assert resolution["never_started_total"] == 78
    assert resolution["resolved_slot_id"] == 10
    assert resolution["countably_unattributable"] == 0
    assert resolution["by_unavailable_reason"] == {}
    assert resolution["blind_no_reason_emitted"] == 68
    # and no event was retroactively given a reason it never had
    assert all(
        row["slot_id_unavailable_reason"] is None for row in report["events"]
    )


def test_empty_population_is_well_formed(script):
    report = script.build_report(
        script.residual.parse_window([], WINDOW_START, WINDOW_END),
        script.parse_evidence([], WINDOW_START, WINDOW_END),
        WINDOW_START,
        WINDOW_END,
        [],
    )
    assert report["population"]["never_started"] == 0
    assert report["slot_id_resolution"]["never_started_total"] == 0
    assert report["dominant_mechanism"] in script.MECHANISMS
    # every mechanism row is well formed on an empty population
    for name in script.MECHANISMS:
        assert report["mechanisms"][name]["events"] == 0
