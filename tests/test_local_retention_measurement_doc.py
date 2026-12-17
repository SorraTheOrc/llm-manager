#!/usr/bin/env python3
"""Artefact-contract tests for the local retention before/after measurement.

LP-0MXNUGCYI004WDHM commits the measurement as
``docs/dev/local-retention-measurement-2026-12-16-to-12-17.{md,json}``. Its ACs
are numbers with explicit verdict rules, so they are pinned here instead of
trusted to prose:

1. **The measurement window is valid (AC2).** The post-change window is 24.0 h,
   restart-free for the proxy (0 in-window restart markers), log coverage
   complete with no gaps, and synthetic/test sessions are excluded from the
   measured population with the excluded volume published.
2. **The baseline is documented honestly.** 3.0 h, epic-defined, and the two
   in-window proxy restarts are reported (so the comparison is rate/share-only).
3. **The headline metrics recompute (AC1/AC3).** The doc quotes the dataset's
   completed-turn share, per-hour fallback rates, cold-priced refusal rates and
   share, restore-hit rate, cache-state shares, transition rates, queue-wait
   distribution and eviction rates; each quoted number matches the dataset.
4. **The verdict and follow-ups are linked (AC4).** Verdict, pool-4 decision,
   and the linked follow-up work items (including the two regressions) appear.

No production log is read: the committed artefacts are the record.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs" / "dev"
DOC_PATH = DOCS_DIR / "local-retention-measurement-2026-12-16-to-12-17.md"
DATASET_PATH = DOCS_DIR / "local-retention-measurement-2026-12-16-to-12-17.json"
SCRIPT_PATH = REPO_ROOT / "scripts" / "local_retention_measurement.py"

WORK_ITEM = "LP-0MXNUGCYI004WDHM"
EPIC = "LP-0MXNUFNZM003YTA9"

#: Follow-ups raised by the measurement (regressions) plus the linked existing
#: items it references.
REGRESSION_ITEMS = ("LP-0MXRJZFJJ0076UNP", "LP-0MXRJZK2A008J372")
LINKED_ITEMS = ("LP-0MXPCGOQT0080BI4", "LP-0MXHEVW72003BRZU", "LP-0MVOG8U4D0026YCL")

#: Work-item ids that make up the four landed steps measured by this window.
STEP_ITEMS = (
    "LP-0MXNUG9KZ004HSJ7",
    "LP-0MXNUGADE008126B",
    "LP-0MXNUGB970046L8P",
    "LP-0MXNUGC3H006THEC",
)


@pytest.fixture(scope="module")
def dataset() -> dict:
    return json.loads(DATASET_PATH.read_text())


@pytest.fixture(scope="module")
def doc() -> str:
    # typographic minus signs are normalised so numeric assertions match the
    # dataset's ASCII formatting
    return DOC_PATH.read_text().replace("\u2212", "-")


def _pct(value: float, digits: int = 1) -> str:
    return f"{100.0 * value:.{digits}f} %"


def _pp(delta: float) -> str:
    return f"{delta:+.2f} pp"


# ---------------------------------------------------------------------------
# Committed artefacts and reproducibility (AC1)
# ---------------------------------------------------------------------------


def test_doc_dataset_and_script_are_committed_and_linked(doc, dataset):
    assert DATASET_PATH.is_file()
    assert SCRIPT_PATH.is_file()
    assert dataset["meta"]["work_item"] == WORK_ITEM
    assert WORK_ITEM in doc
    assert EPIC in doc
    assert "local-retention-measurement-2026-12-16-to-12-17.json" in doc


def test_doc_cites_the_reproducible_commands_and_derivations(doc):
    for command in (
        "analyze_proxy_usage.py",
        "scripts/local_retention_measurement.py",
        "scripts/explain_virtual_slot_restores.py",
        "scripts/prefill_recovery_verification.py",
    ):
        assert command in doc, f"reproducible command missing from doc: {command}"
    # both windows appear with their exact bounds
    for bound in (
        "2026-12-14 18:47:00",
        "21:47:00",
        "2026-12-16 00:32:00",
        "2026-12-17 00:32:00",
    ):
        assert bound in doc
    # derivations table names the log rules for the headline metrics
    for marker in (
        "Stream finished",
        "Fallback triggered",
        "local_admission_guard",
        "queue_wait_ms=",
        "local_eviction_after_acceptance",
        "cache_state=",
        "slot_restore",
    ):
        assert marker in doc


def test_dataset_records_the_deploy_anchor_and_step_items(doc):
    for item in STEP_ITEMS:
        assert item in doc, f"measured step item missing: {item}"
    assert "2026-12-16T00:31:59" in doc
    assert "44b45e8f9" in doc


# ---------------------------------------------------------------------------
# AC2 — window validity
# ---------------------------------------------------------------------------


def test_post_change_window_is_24h_restart_free_and_covered(dataset):
    after = dataset["windows"]["after"]
    assert after["window"] == {
        "start": "2026-12-16 00:32:00",
        "end": "2026-12-17 00:32:00",
        "hours": 24.0,
    }
    assert after["restarts"]["proxy_restart_free"] is True
    assert after["restarts"]["proxy_restart_markers"] == []
    assert after["coverage"]["complete"] is True
    assert after["coverage"]["gaps"] == []
    analyzer = after["analyzer_all_sessions"]
    assert analyzer["restarts"] == {
        "proxy_restarts_in_window": 0,
        "backend_restarts_in_window": 0,
        "restart_free": True,
    }


def test_baseline_restarts_are_reported_and_documented(dataset, doc):
    before = dataset["windows"]["before"]
    assert before["window"]["hours"] == 3.0
    assert before["restarts"]["proxy_restart_free"] is False
    assert len(before["restarts"]["proxy_restart_markers"]) == 2
    assert before["coverage"]["complete"] is True
    # the doc states the baseline is not restart-free and why the comparison is
    # rate/share-based
    assert "not restart-free" in doc
    assert "rates per hour and shares" in doc
    for marker in before["restarts"]["proxy_restart_markers"]:
        assert marker["at"][11:] in doc, f"restart marker {marker['at']} not documented"


def test_synthetic_sessions_are_excluded_and_the_delta_published(dataset, doc):
    after = dataset["windows"]["after"]
    assert after["synthetic"]["excluded"] is True
    assert after["synthetic"]["prefixes"] == ["audit-"]
    assert after["synthetic"]["sessions"] > 0
    # measured population excludes the synthetic streams; unfiltered keeps them
    assert after["turns"]["local"] + after["turns"]["remote"] < (
        after["unfiltered"]["turns_local"] + after["unfiltered"]["turns_remote"]
    )
    assert after["synthetic"]["metric_lines_by_kind"]["stream_finished"] > 0
    # the doc states the exclusion rule, the volume and that analyzer figures
    # are over all sessions
    assert "excluded" in doc
    assert "audit-" in doc
    assert f"{after['synthetic']['sessions']:,}" in doc
    assert "analyzer_all_sessions" in doc or "all sessions" in doc


# ---------------------------------------------------------------------------
# AC3 — the doc quotes the dataset's headline figures
# ---------------------------------------------------------------------------


def test_headline_share_and_turn_rates_match_dataset(dataset, doc):
    before = dataset["windows"]["before"]
    after = dataset["windows"]["after"]
    comparison = dataset["comparison"]
    assert _pct(before["turns"]["local_share"]) in doc
    assert _pct(after["turns"]["local_share"]) in doc
    assert _pp(comparison["local_turn_share"]["delta_pp"]) in doc
    assert f"{before['turns']['local_per_hour']:.2f}" in doc
    assert f"{after['turns']['local_per_hour']:.2f}" in doc


def test_fallback_rates_and_reasons_match_dataset(dataset, doc):
    before = dataset["windows"]["before"]
    after = dataset["windows"]["after"]
    comparison = dataset["comparison"]
    assert f"{before['fallbacks']['per_hour']:.2f}/h" in doc
    assert f"{after['fallbacks']['per_hour']:.2f}/h" in doc
    assert f"{comparison['fallback_per_hour']['change_pct']:.1f} %" in doc
    for reason in (
        "resident_prefix_insufficient",
        "local_concurrency_limit",
        "local_admission_guard",
        "context_too_large",
    ):
        assert reason in doc
        row = comparison["fallback_by_reason"][reason]
        for key, label in (("after_per_hour", "post"), ("before_per_hour", "baseline")):
            value = row[key]
            candidates = {f"{value:.2f}", f"{value:.1f}"}
            assert any(candidate in doc for candidate in candidates), (
                f"{label} rate missing for {reason}: {sorted(candidates)}"
            )
    # the +228 % growth of resident_prefix_insufficient is stated as a regression
    assert "+228.3 %" in doc


def test_cold_priced_refusals_and_share_match_dataset(dataset, doc):
    before = dataset["windows"]["before"]
    after = dataset["windows"]["after"]
    admission_before = before["admission"]
    admission_after = after["admission"]
    assert admission_before["cold_priced_prefill_budget_rejects"] == 242
    assert admission_after["cold_priced_prefill_budget_rejects"] == 1_442
    assert f"{admission_before['cold_priced_prefill_budget_per_hour']:.2f}/h" in doc
    assert f"{admission_after['cold_priced_prefill_budget_per_hour']:.2f}/h" in doc
    assert _pct(admission_before["cold_share_of_rejects"]) in doc
    assert _pct(admission_after["cold_share_of_rejects"]) in doc
    assert "-25.5 %/h" in doc


def test_restore_hit_rate_and_cache_state_match_dataset(dataset, doc):
    before = dataset["windows"]["before"]["restores"]
    after = dataset["windows"]["after"]["restores"]
    assert before["attempts"] == 31 and before["outcomes"]["success"] == 31
    assert after["attempts"] == 323 and after["outcomes"]["success"] == 317
    assert _pct(after["hit_rate"]) in doc
    assert "317 / 323" in doc
    assert "31 / 31" in doc
    assert after["virtual_slot_turn_ends"] == 1199
    assert "1,199" in doc
    dispatch_before = dataset["windows"]["before"]["dispatch"]
    dispatch_after = dataset["windows"]["after"]["dispatch"]
    assert _pct(dispatch_after["cache_state_share"]["restored"]) in doc
    assert _pct(dispatch_before["cache_state_share"]["restored"]) in doc


def test_transitions_queue_wait_and_evictions_match_dataset(dataset, doc):
    before = dataset["windows"]["before"]
    after = dataset["windows"]["after"]
    comparison = dataset["comparison"]
    assert f"{before['sessions']['transitions_per_100_turns']:.2f}" in doc
    assert f"{after['sessions']['transitions_per_100_turns']:.2f}" in doc
    assert f"{after['sessions']['transitions_total']:,}" in doc
    # queue-wait distribution and the new tail
    queue_after = after["queue_wait_ms"]
    assert f"{queue_after['max']:,.1f}" in doc
    assert f"{queue_after['p50']} / {queue_after['p90']} / {queue_after['p99']}"[:11] in doc
    assert f"{before['queue_wait_ms']['max']:,.1f}" in doc
    # eviction rates and reasons
    assert f"{before['evictions']['after_acceptance_per_hour']:.2f}/h" in doc
    assert f"{after['evictions']['after_acceptance_per_hour']:.1f}/h" in doc
    assert f"{comparison['evictions_after_acceptance_per_hour']['change_pct']:.1f} %" in doc


def test_epic_baseline_discrepancy_is_caveated(doc):
    # the epic's initial sketch had different baseline reason counts; the doc
    # records that this re-derivation supersedes it
    assert "649" in doc and "87" in doc and "83" in doc
    assert "measurement of record" in doc


# ---------------------------------------------------------------------------
# AC4 — verdict, pool-4 decision, linked follow-ups
# ---------------------------------------------------------------------------


def test_verdict_states_partial_success_and_flat_headline(doc):
    assert "## Verdict" in doc
    assert "PARTIAL SUCCESS" in doc
    assert "local turn share" in doc.lower()


def test_pool4_is_explicitly_not_revisited(doc):
    assert "Pool-4" in doc or "pool-4" in doc
    assert "NOT revisited" in doc


def test_regressions_and_follow_ups_are_linked(doc):
    for item in REGRESSION_ITEMS + LINKED_ITEMS:
        assert item in doc, f"linked work item missing from doc: {item}"
    # the lease-fairness gate verdict is recorded, not silently dropped
    assert "NOT MET" in doc
    assert "productive_holder_denials" in doc or "productive-holder denials" in doc


def test_doc_has_no_unresolved_placeholder_markers(doc):
    for marker in ("TODO", "TBD", "FIXME", "XXX"):
        assert marker not in doc
