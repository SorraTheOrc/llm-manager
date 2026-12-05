#!/usr/bin/env python3
"""Artefact contract for the re-derived never-started regression band (AC3).

LP-0MX91FJF10023JRN has to hand V3 (`LP-0MWM0CRPQ000E2LJ`) a band that is
derived from the **deployed** code, not inherited from the group-2 window that
predates both the runaway-ETA lever and the residency-retention deploy. A band
is only usable if its inputs are the committed measurement runs and its
arithmetic is reproducible, so this module pins four properties of
``docs/dev/never-started-regression-band-2026-12-04.json`` and of the prose that
quotes it:

1. **the windows are the committed residual-analyser windows** — a band derived
   from a re-chosen span is not a derivation;
2. **the reference figures are the datasets' figures** — the never-started
   share, the `prefill_deadline` user rate and the user-class stall-weighted
   rate must match `docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.json`
   and its pre-lever control, so a hand-typed restatement fails here;
3. **the boundaries recompute** — shares use the producer's 5.00 pp tolerance
   (2026-11-08, Appendix Q2) around the post-lever anchor, rates use the
   same-day envelope, and local coverage decomposes over the recorded counts;
4. **the superseded figures stay visible and the document quotes the band** —
   AC3 requires the group-2 figures to be shown as superseded where they moved,
   and a pass/fail line the report does not print is not a contract.

No production log and no network: the committed artefacts and datasets are the
input.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs" / "dev"
ARTEFACT_PATH = DOCS_DIR / "never-started-regression-band-2026-12-04.json"
BAND_DOC_PATH = DOCS_DIR / "never-started-regression-band-2026-12-04.md"
DEPLOY_DOC_PATH = DOCS_DIR / "never-started-gate-deploy-2026-12-04.md"

#: Producer decision 2026-11-08 (Appendix Q2): a share may move this far
#: between windows without being a regression.
SHARE_TOLERANCE_PP = 5.0


def _artefact() -> dict:
    return json.loads(ARTEFACT_PATH.read_text())


def _residual(window: str) -> dict:
    path = REPO_ROOT / _artefact()["windows"][window]["residual_dataset"]
    return json.loads(path.read_text())


def _figures(window: str) -> dict:
    """The reference figures an analyser run contributes to the band."""
    dataset = _residual(window)
    never = dataset["release_context_split"]["never_started"]
    deadline = dataset["reason_split"]["prefill_deadline"]
    user = dataset["stall_cost"]["total"]["by_session_class"]["user"]
    return {
        "hours": dataset["window"]["hours"],
        "post_acceptance_evictions": dataset["evictions"]["total"],
        "never_started": {
            "events": never["events"],
            "share_pct": round(never["share"] * 100, 2),
            "stall_seconds": never["stall_seconds"],
            "stall_seconds_per_hour": never["stall_seconds_per_hour"],
        },
        "prefill_deadline_user": {
            "events": deadline["user"],
            "per_hour": deadline["user_per_hour"],
        },
        "user_class_stall": {
            "events": user["events"],
            "stall_seconds": user["stall_seconds"],
            "stall_seconds_per_hour": user["stall_seconds_per_hour"],
        },
    }


REFERENCE_WINDOWS = (
    ("post_lever", "post_lever_figures"),
    ("pre_lever_control", "pre_lever_control_figures"),
)


def test_the_two_windows_are_the_committed_analyser_windows():
    """Both reference windows are the datasets' own boundaries."""
    artefact = _artefact()
    for window, _key in REFERENCE_WINDOWS:
        committed = _residual(window)["window"]
        recorded = artefact["windows"][window]
        assert recorded["start"] == committed["start"], (
            f"{window}: artefact start {recorded['start']} is not the committed "
            f"analyser start {committed['start']}"
        )
        assert recorded["end"] == committed["end"], (
            f"{window}: artefact end {recorded['end']} is not the committed "
            f"analyser end {committed['end']}"
        )
        assert recorded["hours"] == committed["hours"], (
            f"{window}: artefact window length differs from the dataset's"
        )
        assert (REPO_ROOT / recorded["residual_dataset"]).is_file(), (
            f"{window}: the committed residual dataset the band cites is missing"
        )


def test_the_anchor_is_the_post_lever_window():
    """The band anchors on W4; the pre-lever control is only the envelope."""
    artefact = _artefact()
    assert artefact["anchor"] == "post_lever", (
        "the band must anchor on the post-lever window; the pre-lever control "
        "is the noise envelope, never the anchor"
    )
    assert artefact["windows"]["post_lever"]["loaded_build"] == "6b036f043"
    assert artefact["windows"]["pre_lever_control"]["loaded_build"] == "0121e6a26"


def test_reference_figures_are_the_datasets_figures():
    """Never-started, prefill_deadline and stall come from the analyser runs."""
    artefact = _artefact()
    for window, key in REFERENCE_WINDOWS:
        expected = _figures(window)
        recorded = artefact[key]
        assert recorded["hours"] == expected["hours"], f"{key}: wrong window length"
        assert (
            recorded["post_acceptance_evictions"]
            == expected["post_acceptance_evictions"]
        ), f"{key}: the eviction population is not the dataset's"
        for block in ("never_started", "prefill_deadline_user", "user_class_stall"):
            for field, value in expected[block].items():
                actual = recorded[block][field]
                assert actual == value, (
                    f"{key}.{block}.{field} is {actual}, but the committed "
                    f"analyser dataset says {value} — the artefact must be the "
                    "tool's output, not a hand-typed restatement"
                )


def test_local_coverage_arithmetic_decomposes_over_the_usage_counts():
    """Local share and refusals must be arithmetic over the recorded counts."""
    artefact = _artefact()
    for _window, key in REFERENCE_WINDOWS:
        row = artefact[key]["local_coverage"]
        total = row["total_requests"]
        assert row["local_requests"] + row["remote_requests"] == total, (
            f"{key}: local + remote != requests"
        )
        assert row["local_share_pct"] == round(row["local_requests"] / total * 100, 4), (
            f"{key}: local share is not local_requests / total_requests"
        )
        assert row["admission_refusal_rate_pct"] == round(
            row["admission_refusals"] / total * 100, 4
        ), f"{key}: refusal rate is not refusals / total_requests"
        assert row["remote_fallback_rate_pct"] == round(
            row["remote_fallback_events"] / total * 100, 4
        ), f"{key}: fallback rate is not fallback_events / total_requests"
        assert row["admission_refusals_per_hour"] == round(
            row["admission_refusals"] / artefact[key]["hours"], 3
        ), f"{key}: refusals per hour is not refusals / window hours"


def test_share_boundaries_recompute_from_the_anchor_with_the_producer_tolerance():
    """Floor/ceilings are the post-lever anchor +/- the agreed 5.00 pp."""
    artefact = _artefact()
    band = artefact["band"]
    anchor_coverage = artefact["post_lever_figures"]["local_coverage"]
    anchor_share = round(anchor_coverage["local_share_pct"], 2)

    assert artefact["tolerance"]["share_pp"] == SHARE_TOLERANCE_PP
    assert band["local_share_pct"]["floor_pct"] == round(
        anchor_share - SHARE_TOLERANCE_PP, 2
    ), "the local-share floor is not the post-lever share minus 5.00 pp"
    assert band["local_share_pct"]["ceiling_pct"] == round(
        anchor_share + SHARE_TOLERANCE_PP, 2
    ), "the local-share ceiling is not the post-lever share plus 5.00 pp"

    refusal_rate = round(anchor_coverage["admission_refusal_rate_pct"], 2)
    assert band["admission_refusal_rate_pct"]["ceiling_pct"] == round(
        refusal_rate + SHARE_TOLERANCE_PP, 2
    ), "the refusal ceiling is not the post-lever refusal rate plus 5.00 pp"
    assert band["admission_refusal_rate_pct"]["one_sided"] is True, (
        "a fall in refusals is not a regression — the band must be one-sided"
    )

    never_share = artefact["post_lever_figures"]["never_started"]["share_pct"]
    assert band["never_started_share_pct"]["ceiling_pct"] == round(
        never_share + SHARE_TOLERANCE_PP, 2
    ), "the never-started ceiling is not the post-lever share plus 5.00 pp"


def test_rate_boundaries_are_the_same_day_envelope():
    """Rate ceilings are the larger of the two adjacent windows."""
    artefact = _artefact()
    band = artefact["band"]
    post = artefact["post_lever_figures"]
    control = artefact["pre_lever_control_figures"]

    deadline_ceiling = max(
        post["prefill_deadline_user"]["per_hour"],
        control["prefill_deadline_user"]["per_hour"],
    )
    assert (
        band["prefill_deadline_user_per_hour"]["ceiling_per_hour"] == deadline_ceiling
    ), "the prefill_deadline ceiling is not the same-day envelope maximum"
    assert (
        deadline_ceiling
        > artefact["superseded_group2"]["prefill_deadline_user"]["group2_per_hour"]
    ), (
        "the re-derived ceiling is not above the superseded group-2 figure, so "
        "the supersession record is wrong"
    )

    stall_ceiling = max(
        post["user_class_stall"]["stall_seconds_per_hour"],
        control["user_class_stall"]["stall_seconds_per_hour"],
    )
    assert (
        band["user_class_stall_seconds_per_hour"]["ceiling_s_per_hour"] == stall_ceiling
    ), "the stall ceiling is not the same-day envelope maximum"


def test_the_tolerance_is_justified_by_the_same_day_movement():
    """The 5.00 pp tolerance must already be needed by the control window."""
    artefact = _artefact()
    post = artefact["post_lever_figures"]["local_coverage"]
    control = artefact["pre_lever_control_figures"]["local_coverage"]
    movement = abs(
        post["admission_refusal_rate_pct"] - control["admission_refusal_rate_pct"]
    )
    assert 0 < movement < SHARE_TOLERANCE_PP, (
        "the two same-day windows should differ on the refusal rate, and by "
        "less than the tolerance — otherwise the tolerance is either unused or "
        "too small and the derivation note is misleading"
    )


def test_group2_figures_are_recorded_as_superseded_where_they_moved():
    """AC3: the replaced group-2 boundaries stay visible and are flagged."""
    superseded = _artefact()["superseded_group2"]

    local = superseded["local_share"]
    assert local["group1_pct"] == 21.88
    assert local["group2_floor_pct"] == 16.88
    assert local["superseded"] is True

    deadline = superseded["prefill_deadline_user"]
    assert deadline["group2_events"] == 1
    assert deadline["group2_per_hour"] == 0.037
    assert deadline["superseded"] is True, (
        "the group-2 prefill_deadline figure sits below the deployed code's own "
        "measured level and must be shown as superseded, not silently reused"
    )

    assert superseded["admission_refusals"]["group2_threshold"] is None, (
        "group 2 recorded no refusal threshold; claiming one would be invented"
    )
    assert superseded["never_started_share"]["superseded"] is True
    assert superseded["stall_weighted"]["superseded"] is True


def test_the_document_quotes_the_band_and_the_whole_pass_fail_line():
    """The prose V3 will read must carry every boundary and P1-P7."""
    text = BAND_DOC_PATH.read_text()
    band = _artefact()["band"]

    assert band["local_share_pct"]["floor_pct"] == 14.91
    for quote in (
        "14.91 %",
        "24.91 %",
        "21.05 %",
        "15.64 %",
        "0.138/h",
        "180.692 s/h",
        "≥ 10",
        "prefill_queue_wait_exceeded",
    ):
        assert quote in text, f"the band document does not quote the boundary {quote!r}"

    for gate in ("P1", "P2", "P3", "P4", "P5", "P6", "P7"):
        assert f"**{gate}**" in text, f"the pass/fail line is missing gate {gate}"

    # AC1's literal group-2 figure must be named as superseded, with the reason.
    assert "0.037" in text, "the superseded group-2 prefill_deadline figure is not quoted"
    assert "superseded" in text.lower()
    assert "producer decision point" in text.lower(), (
        "replacing AC1's literal ceiling needs the producer decision point "
        "recorded, not implied"
    )


def test_the_deploy_record_discloses_the_second_runtime_commit():
    """AC2's proof must name the one deviation, not claim a clean delta."""
    text = DEPLOY_DOC_PATH.read_text()
    flat = " ".join(text.split())

    assert "babdafd08" in text, "the deploy record does not name the loaded build"
    assert "2026-12-04T16:25:02Z" in text, "the deploy record does not name the anchor"
    assert "2026-12-11T16:26:00Z" in text, "the deploy record does not name V3's close"
    assert "fb439a478" in text, (
        "the delta's second runtime-visible commit (the status-endpoint "
        "fail-open fix merged from another branch) must be disclosed"
    )
    assert "exactly one abort-path behaviour change" in flat, (
        "the deploy record must state the AC2 verdict it actually proves"
    )
    assert BAND_DOC_PATH.name in text, "the deploy record does not link the band"
