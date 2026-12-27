"""Red-first contract for the residency-residual attribution classifier.

LP-0MXBECLGL001KDJH (parent LP-0MX5CMQY1005FDLM AC1/AC2). The usage report
shows two residual unmeasured shares of ``routing_resident_prefix`` decisions
— ``measurement=unavailable:stale_view`` and
``measurement=unavailable:no_prior_measurement`` — that a bare count cannot
attribute. This test-first child pins the classifier's closed vocabularies,
one synthetic fixture scenario per class, the precedence order, the
never-dropped ``unclassified`` behaviour and the JSON output shape before the
implementation exists.

Red-first ordering
------------------
The classifier behaviour landed in LP-0MXBECM5500583EP, which removed the
``xfail(strict=True)`` markers that recorded the red-first witness. Do not
weaken an assertion to keep a test green. The vocabulary and fixture-coverage
tests pin the constants and prove the fixture set reaches every class, which
is the closed contract the implementation is scored against.

Combined-corpus fixture isolation
---------------------------------
The ``status_request`` samples and ``slots_child_port_unavailable`` warnings
are *global* evidence (the log lines carry no session), so two stale_view
scenarios that share a correlation window contaminate each other: six
indistinguishable decisions at one timestamp cannot be classified into five
distinct classes. ``_write_scenarios`` therefore gives each stale_view
scenario its own 11-minute slot when several scenarios are combined; a
single-scenario file is unshifted. The no_prior evidence is session-scoped and
needs no stagger.

Fixtures
--------
Every line is built by ``tests/fixtures.py`` from a real proxy log line shape
(``routing_resident_prefix``, ``status_request ...
slots_snapshot_age_seconds=``, ``prefill_progress_measured``,
``prompt_progress_capture_skipped`` / ``prompt_progress_outbound``,
``local_dispatch_outcome``, ``slots_child_port_unavailable``,
``local_eviction`` / ``tenancy_lease_expired``, ``Stream finished ...
stream=false``), sampled from the archived 2026-11-30/12-01 post-deploy
corpus and the current proxy source.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import attribute_residency_residuals as attribution  # noqa: E402

from tests import fixtures  # noqa: E402

BASE = datetime(2026, 12, 1, 12, 0, 0)
WINDOW_START = datetime(2026, 12, 1, 11, 0, 0)
WINDOW_END = datetime(2026, 12, 1, 13, 0, 0)


class Scenario(NamedTuple):
    name: str
    kind: str  # "stale_view" | "no_prior"
    session: str
    expected_class: str
    expected_band: str | None  # stale_view only
    lines: list[str]


def _stale_view_scenarios() -> list[Scenario]:
    out: list[Scenario] = []

    # no_snapshot: the only status sample in the window reports no snapshot
    # at all (source=none, age=None) and no earlier sample carried an age.
    session = "sess-stale-no-snapshot"
    out.append(
        Scenario(
            name="stale_view_no_snapshot",
            kind="stale_view",
            session=session,
            expected_class="no_snapshot",
            expected_band="no_snapshot",
            lines=[
                fixtures.status_request_line(
                    BASE - timedelta(seconds=2),
                    snapshot_age_seconds=None,
                    snapshot_source="none",
                ),
                fixtures.residency_decision_line(BASE, session),
            ],
        )
    )

    # ttl_ceiling: a snapshot existed and its age at decision time is in the
    # 5-10 s band — the deliberate 5.0 s ceiling, not a refresh failure.
    session = "sess-stale-ttl-ceiling"
    out.append(
        Scenario(
            name="stale_view_ttl_ceiling",
            kind="stale_view",
            session=session,
            expected_class="ttl_ceiling",
            expected_band="5-10s",
            lines=[
                fixtures.status_request_line(
                    BASE - timedelta(seconds=1),
                    snapshot_age_seconds=7.0,
                    snapshot_source="snapshot",
                ),
                fixtures.residency_decision_line(BASE, session),
            ],
        )
    )

    # refresh_stalled (10-60 s band): the snapshot aged far beyond one poll.
    session = "sess-stale-refresh-stalled-mid"
    out.append(
        Scenario(
            name="stale_view_refresh_stalled_10_60",
            kind="stale_view",
            session=session,
            expected_class="refresh_stalled",
            expected_band="10-60s",
            lines=[
                fixtures.status_request_line(
                    BASE - timedelta(seconds=1),
                    snapshot_age_seconds=40.0,
                    snapshot_source="snapshot",
                ),
                fixtures.residency_decision_line(BASE, session),
            ],
        )
    )

    # refresh_stalled (>60 s band): consecutive failed/slow polls compounded.
    session = "sess-stale-refresh-stalled-long"
    out.append(
        Scenario(
            name="stale_view_refresh_stalled_over_60",
            kind="stale_view",
            session=session,
            expected_class="refresh_stalled",
            expected_band=">60s",
            lines=[
                fixtures.status_request_line(
                    BASE - timedelta(seconds=1),
                    snapshot_age_seconds=100.0,
                    snapshot_source="snapshot",
                ),
                fixtures.residency_decision_line(BASE, session),
            ],
        )
    )

    # child_port_fallback: a slots_child_port_unavailable warning coincides
    # with the decision, and the snapshot has also stalled (40 s) — the
    # documented precedence makes child_port_fallback win while the band
    # still records the stalled age.
    session = "sess-stale-child-port-fallback"
    out.append(
        Scenario(
            name="stale_view_child_port_fallback",
            kind="stale_view",
            session=session,
            expected_class="child_port_fallback",
            expected_band="10-60s",
            lines=[
                fixtures.status_request_line(
                    BASE - timedelta(seconds=1),
                    snapshot_age_seconds=40.0,
                    snapshot_source="snapshot",
                ),
                fixtures.child_port_fallback_line(BASE - timedelta(seconds=2)),
                fixtures.residency_decision_line(BASE, session),
            ],
        )
    )

    # unclassified: the nearest status sample is 10 minutes before the
    # decision (outside the 60 s correlation window) and there is no fallback
    # line — no corroborating evidence, so the observation is counted as
    # unclassified, never dropped.
    session = "sess-stale-unclassified"
    out.append(
        Scenario(
            name="stale_view_unclassified",
            kind="stale_view",
            session=session,
            expected_class="unclassified",
            expected_band="unknown",
            lines=[
                fixtures.status_request_line(
                    BASE - timedelta(minutes=10),
                    snapshot_age_seconds=3.0,
                    snapshot_source="ttl_cache",
                ),
                fixtures.residency_decision_line(BASE, session),
            ],
        )
    )

    return out


def _no_prior_decision(moment: datetime, session: str) -> str:
    return fixtures.residency_decision_line(
        moment,
        session,
        measurement="unavailable:no_prior_measurement",
        decision="admit",
        residency_source="session_slot",
        slot_owner_session=session,
        slot_candidate="0",
    )


def _no_prior_scenarios() -> list[Scenario]:
    out: list[Scenario] = []

    # first_turn_only: a single no_prior decision with no prior local
    # dispatch for the session at all.
    session = "sess-no-prior-first-turn"
    out.append(
        Scenario(
            name="no_prior_first_turn_only",
            kind="no_prior",
            session=session,
            expected_class="first_turn_only",
            expected_band=None,
            lines=[_no_prior_decision(BASE, session)],
        )
    )

    # never_streamed: every local dispatch for the session was non-streaming,
    # so inject_return_progress never armed capture.
    session = "sess-no-prior-never-streamed"
    out.append(
        Scenario(
            name="no_prior_never_streamed",
            kind="no_prior",
            session=session,
            expected_class="never_streamed",
            expected_band=None,
            lines=[
                fixtures.local_dispatch_outcome_line(
                    BASE - timedelta(seconds=10), session
                ),
                fixtures.prompt_progress_capture_skipped_line(
                    BASE - timedelta(seconds=9.9),
                    session,
                    reason="not_streaming",
                ),
                fixtures.stream_finished_local_line(
                    BASE - timedelta(seconds=9.8), session, stream=False
                ),
                _no_prior_decision(BASE, session),
            ],
        )
    )

    # no_progress_event: a streaming dispatch ran (outbound asked for
    # return_progress on a stream) but emitted no prefill_progress_measured.
    session = "sess-no-prior-no-progress-event"
    out.append(
        Scenario(
            name="no_prior_no_progress_event",
            kind="no_prior",
            session=session,
            expected_class="no_progress_event",
            expected_band=None,
            lines=[
                fixtures.local_dispatch_outcome_line(
                    BASE - timedelta(seconds=10), session
                ),
                fixtures.prompt_progress_outbound_line(
                    BASE - timedelta(seconds=9.9),
                    session,
                    pinned=False,
                    return_progress=True,
                    stream=True,
                ),
                fixtures.stream_started_local_line(
                    BASE - timedelta(seconds=9.8), session
                ),
                fixtures.stream_finished_local_line(
                    BASE - timedelta(seconds=9), session, stream=True
                ),
                _no_prior_decision(BASE, session),
            ],
        )
    )

    # cleared_by_reclaim: a measurement existed and was cleared by a reclaim
    # (local_eviction / tenancy_lease_expired) before the decision.
    session = "sess-no-prior-cleared"
    out.append(
        Scenario(
            name="no_prior_cleared_by_reclaim",
            kind="no_prior",
            session=session,
            expected_class="cleared_by_reclaim",
            expected_band=None,
            lines=[
                fixtures.local_dispatch_outcome_line(
                    BASE - timedelta(seconds=20), session
                ),
                fixtures.prompt_progress_measured_line(
                    BASE - timedelta(seconds=19.9), session
                ),
                fixtures.stream_finished_local_line(
                    BASE - timedelta(seconds=19), session, stream=True
                ),
                fixtures.local_eviction_line(
                    BASE - timedelta(seconds=15),
                    session,
                    reason="tenancy_lease_expired",
                    slot="0",
                ),
                _no_prior_decision(BASE, session),
            ],
        )
    )

    # capture_disabled: the local_measured_cache_abort_enabled rollback
    # switch is off for the session's dispatches.
    session = "sess-no-prior-capture-disabled"
    out.append(
        Scenario(
            name="no_prior_capture_disabled",
            kind="no_prior",
            session=session,
            expected_class="capture_disabled",
            expected_band=None,
            lines=[
                fixtures.local_dispatch_outcome_line(
                    BASE - timedelta(seconds=10), session
                ),
                fixtures.prompt_progress_capture_skipped_line(
                    BASE - timedelta(seconds=9.9),
                    session,
                    reason="capture_disabled",
                ),
                _no_prior_decision(BASE, session),
            ],
        )
    )

    # unclassified: a measurement existed and nothing in the evidence
    # explains its disappearance (no reclaim, no capture skip, a progress
    # event was captured) — counted as unclassified, never dropped.
    session = "sess-no-prior-unclassified"
    out.append(
        Scenario(
            name="no_prior_unclassified",
            kind="no_prior",
            session=session,
            expected_class="unclassified",
            expected_band=None,
            lines=[
                fixtures.local_dispatch_outcome_line(
                    BASE - timedelta(seconds=20), session
                ),
                fixtures.prompt_progress_measured_line(
                    BASE - timedelta(seconds=19.9), session
                ),
                fixtures.stream_finished_local_line(
                    BASE - timedelta(seconds=19), session, stream=True
                ),
                _no_prior_decision(BASE, session),
            ],
        )
    )

    return out


def all_scenarios() -> list[Scenario]:
    return _stale_view_scenarios() + _no_prior_scenarios()


def _scenario(name: str) -> Scenario:
    return next(scenario for scenario in all_scenarios() if scenario.name == name)


def _shift_line(line: str, offset: timedelta) -> str:
    """Rewrite a fixture line's ``YYYY-MM-DD HH:MM:SS,mmm`` prefix."""
    moment = datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S") + offset
    return moment.strftime("%Y-%m-%d %H:%M:%S") + ",000" + line[23:]


#: Per-scenario slot width for combined-corpus writes: the status samples and
#: child-port warnings are global evidence, so stale_view scenarios must not
#: share a correlation window (see the module docstring). 11 minutes is wider
#: than the unclassified scenario's 10-minute lookback sample, so that sample
#: can never land on the previous scenario's decision.
SCENARIO_STAGGER = timedelta(minutes=11)


def _write_scenarios(directory: Path, scenarios: list[Scenario]) -> Path:
    lines: list[str] = []
    stale_slot = 0
    for scenario in scenarios:
        if scenario.kind == "stale_view":
            offset = SCENARIO_STAGGER * stale_slot
            stale_slot += 1
        else:
            # no_prior evidence is session-scoped: no stagger needed.
            offset = timedelta(0)
        lines.extend(_shift_line(line, offset) for line in scenario.lines)
    # Log files are chronological; all fixtures share one day and the
    # timestamp prefixes sort lexicographically.
    return fixtures.write_proxy_log(directory, sorted(lines))


def _attribute(directory: Path, *, include_rows: bool = True) -> dict:
    return attribution.attribute(
        str(directory), WINDOW_START, WINDOW_END, include_rows=include_rows
    )


# ---------------------------------------------------------------------------
# Closed vocabularies and fixture coverage (green: the pinned contract)
# ---------------------------------------------------------------------------


def test_vocabularies_are_closed_and_importable() -> None:
    assert attribution.STALE_VIEW_CLASSES == (
        "no_snapshot",
        "ttl_ceiling",
        "refresh_stalled",
        "child_port_fallback",
        "unclassified",
    )
    assert attribution.NO_PRIOR_CLASSES == (
        "first_turn_only",
        "never_streamed",
        "no_progress_event",
        "cleared_by_reclaim",
        "capture_disabled",
        "unclassified",
    )
    assert attribution.UNCLASSIFIED == "unclassified"
    for vocabulary in (
        attribution.STALE_VIEW_CLASSES,
        attribution.NO_PRIOR_CLASSES,
    ):
        assert len(vocabulary) == len(set(vocabulary))
        assert attribution.UNCLASSIFIED in vocabulary


def test_stale_view_age_bands_are_closed_and_cover_the_named_bands() -> None:
    assert attribution.STALE_VIEW_AGE_BANDS == (
        "no_snapshot",
        "5-10s",
        "10-60s",
        ">60s",
        "unknown",
    )
    assert len(attribution.STALE_VIEW_AGE_BANDS) == len(
        set(attribution.STALE_VIEW_AGE_BANDS)
    )


def test_precedence_orders_are_documented_and_total() -> None:
    for precedence, vocabulary in (
        (attribution.STALE_VIEW_PRECEDENCE, attribution.STALE_VIEW_CLASSES),
        (attribution.NO_PRIOR_PRECEDENCE, attribution.NO_PRIOR_CLASSES),
    ):
        assert set(precedence) == set(vocabulary)
        assert len(precedence) == len(set(precedence))
        # The catch-all is always the last resort.
        assert precedence[-1] == attribution.UNCLASSIFIED

    # Documented stale_view order: the causal child-port fallback outranks the
    # stalled-refresh symptom, which outranks the deliberate TTL ceiling.
    stale_order = attribution.STALE_VIEW_PRECEDENCE
    assert stale_order.index("no_snapshot") < stale_order.index(
        "child_port_fallback"
    )
    assert stale_order.index("child_port_fallback") < stale_order.index(
        "refresh_stalled"
    )
    assert stale_order.index("refresh_stalled") < stale_order.index("ttl_ceiling")

    # Documented no_prior order: a global config state first, then evidence a
    # measurement was cleared, then capture-path gaps, then the benign
    # first-turn case.
    no_prior_order = attribution.NO_PRIOR_PRECEDENCE
    assert no_prior_order.index("capture_disabled") < no_prior_order.index(
        "cleared_by_reclaim"
    )
    assert no_prior_order.index("cleared_by_reclaim") < no_prior_order.index(
        "no_progress_event"
    )
    assert no_prior_order.index("no_progress_event") < no_prior_order.index(
        "never_streamed"
    )
    assert no_prior_order.index("never_streamed") < no_prior_order.index(
        "first_turn_only"
    )


def test_fixture_scenarios_cover_every_vocabulary_class() -> None:
    scenarios = all_scenarios()
    for kind, vocabulary in (
        ("stale_view", attribution.STALE_VIEW_CLASSES),
        ("no_prior", attribution.NO_PRIOR_CLASSES),
    ):
        covered = {
            scenario.expected_class
            for scenario in scenarios
            if scenario.kind == kind
        }
        assert covered == set(vocabulary), (
            f"{kind} fixture scenarios must cover every class in the "
            "vocabulary (add a fixture when the vocabulary widens)"
        )

    # Every stale_view scenario names an age band from the closed set.
    for scenario in scenarios:
        if scenario.kind != "stale_view":
            continue
        assert scenario.expected_band in attribution.STALE_VIEW_AGE_BANDS
    assert {
        scenario.expected_band
        for scenario in scenarios
        if scenario.kind == "stale_view"
    } == set(attribution.STALE_VIEW_AGE_BANDS)


# ---------------------------------------------------------------------------
# Classification behaviour (red-first: lands in LP-0MXBECM5500583EP)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario_name",
    [scenario.name for scenario in all_scenarios()],
)
def test_each_fixture_scenario_classifies_to_its_expected_class(
    tmp_path: Path, scenario_name: str
) -> None:
    scenario = _scenario(scenario_name)
    _write_scenarios(tmp_path, [scenario])

    summary = _attribute(tmp_path)
    rows = summary[scenario.kind]["rows"]
    matching = [row for row in rows if row["session"] == scenario.session]
    assert len(matching) == 1, (
        f"expected exactly one {scenario.kind} row for {scenario.session}, "
        f"got {matching!r}"
    )
    row = matching[0]
    assert row["class"] == scenario.expected_class
    assert row["class"] in (
        attribution.STALE_VIEW_CLASSES
        if scenario.kind == "stale_view"
        else attribution.NO_PRIOR_CLASSES
    )
    if scenario.kind == "stale_view":
        assert row["age_band"] == scenario.expected_band
        assert row["age_band"] in attribution.STALE_VIEW_AGE_BANDS


def test_full_fixture_corpus_emits_only_vocabulary_classes_and_reaches_every_class(
    tmp_path: Path,
) -> None:
    _write_scenarios(tmp_path, all_scenarios())
    summary = _attribute(tmp_path)

    for kind, vocabulary in (
        ("stale_view", attribution.STALE_VIEW_CLASSES),
        ("no_prior", attribution.NO_PRIOR_CLASSES),
    ):
        rows = summary[kind]["rows"]
        emitted = {row["class"] for row in rows}
        assert emitted <= set(vocabulary), (
            f"emitted {kind} classes outside the closed vocabulary: "
            f"{emitted - set(vocabulary)}"
        )
        assert emitted == set(vocabulary), (
            f"unreachable {kind} classes across the fixture set: "
            f"{set(vocabulary) - emitted}"
        )


def test_unmatched_observations_are_unclassified_and_counted(
    tmp_path: Path,
) -> None:
    stale = _scenario("stale_view_unclassified")
    no_prior = _scenario("no_prior_unclassified")
    _write_scenarios(tmp_path, [stale, no_prior])

    summary = _attribute(tmp_path)

    # Neither observation is dropped or raised: each is a row classified
    # unclassified and counted in its by_class breakdown.
    assert summary["stale_view"]["decisions"] == 1
    assert summary["stale_view"]["by_class"][attribution.UNCLASSIFIED] == 1
    assert summary["stale_view"]["rows"][0]["class"] == attribution.UNCLASSIFIED
    assert summary["no_prior"]["decisions"] == 1
    assert summary["no_prior"]["by_class"][attribution.UNCLASSIFIED] == 1
    assert summary["no_prior"]["rows"][0]["class"] == attribution.UNCLASSIFIED
    assert summary["unclassified_total"] == 2


def test_precedence_child_port_fallback_outranks_refresh_stalled(
    tmp_path: Path,
) -> None:
    scenario = _scenario("stale_view_child_port_fallback")
    _write_scenarios(tmp_path, [scenario])

    summary = _attribute(tmp_path)
    row = summary["stale_view"]["rows"][0]
    # Both signals apply (a 40 s stalled snapshot and a coinciding fallback);
    # the documented precedence picks the causal mechanism, and the age band
    # still records the magnitude.
    assert row["class"] == "child_port_fallback"
    assert row["child_port_fallback"] is True
    assert row["age_band"] == "10-60s"
    assert summary["stale_view"]["by_class"]["refresh_stalled"] == 0
    assert summary["stale_view"]["by_class"]["child_port_fallback"] == 1


def test_output_shape_is_json_serialisable_with_breakdowns(
    tmp_path: Path,
) -> None:
    scenarios = all_scenarios()
    _write_scenarios(tmp_path, scenarios)

    summary = _attribute(tmp_path)
    # Serialisable to JSON (and round-trips), so the CLI --json output is the
    # same record the tests assert.
    serialised = json.dumps(summary, sort_keys=True)
    assert json.loads(serialised) == summary

    stale = summary["stale_view"]
    assert set(stale["by_class"]) == set(attribution.STALE_VIEW_CLASSES)
    assert set(stale["by_age_band"]) == set(attribution.STALE_VIEW_AGE_BANDS)
    stale_rows = [s for s in scenarios if s.kind == "stale_view"]
    assert stale["decisions"] == len(stale_rows)
    assert sum(stale["by_class"].values()) == stale["decisions"]
    assert sum(stale["by_age_band"].values()) == stale["decisions"]
    assert len(stale["rows"]) == stale["decisions"]

    no_prior = summary["no_prior"]
    assert set(no_prior["by_class"]) == set(attribution.NO_PRIOR_CLASSES)
    no_prior_rows = [s for s in scenarios if s.kind == "no_prior"]
    assert no_prior["decisions"] == len(no_prior_rows)
    assert sum(no_prior["by_class"].values()) == no_prior["decisions"]
    assert len(no_prior["rows"]) == no_prior["decisions"]
    # Per-session breakdown: every decision session appears, and the
    # per-session class counts sum to the total.
    assert no_prior["sessions"] == len({s.session for s in no_prior_rows})
    assert set(no_prior["by_session"]) == {s.session for s in no_prior_rows}
    per_session_total = sum(
        count
        for class_counts in no_prior["by_session"].values()
        for count in class_counts.values()
    )
    assert per_session_total == no_prior["decisions"]

    # The unclassified total is the sum of both sides' unclassified counts.
    assert summary["unclassified_total"] == (
        stale["by_class"][attribution.UNCLASSIFIED]
        + no_prior["by_class"][attribution.UNCLASSIFIED]
    )


def test_cli_emits_json_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_scenarios(tmp_path, all_scenarios())

    exit_code = attribution.main(
        [
            "--log-dir",
            str(tmp_path),
            "--start",
            "2026-12-01 11:00:00",
            "--until",
            "2026-12-01 13:00:00",
            "--json",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stale_view"]["decisions"] == len(_stale_view_scenarios())
    assert payload["no_prior"]["decisions"] == len(_no_prior_scenarios())
