"""Pin the session-scoped abandoned-drain metrics (LP-0MX1T8X72005F4TO).

The parent epic LP-0MVVEQW5Y00962T2 claims that a retry is starved when *its own
session's slot* is still draining work the proxy abandoned. The analyser's
``zero_progress_while_draining`` metric used to be a pure time-window join, so
it could count a retry that belongs to another session and a retry whose drain
had already stopped (172 s before the expiry in the measured window — the two
events listed in ``docs/dev/prefill-deadline-residual-postchange.md`` §5,
which is exactly why the 2026-11-28 audit marked the claim ``partial``).

This module pins the corrected contract on the report surface:

``report["attribution"]["zero_progress_while_draining"]``

- ``definition`` — ``"same_session_drain_active_at_expiry"``: the AC3 shape;
- ``count`` — accepted dispatches that expired with no
  ``prefill_progress_measured`` for their session **and** whose own session's
  abandoned window was still open at the expiry instant;
- ``events`` — one row per counted dispatch (``ts``, ``session``, ``reason``,
  ``window_end``), so a report can list them individually;
- ``dispatch_start_count`` / ``dispatch_start_events`` — the same session scope
  with the previous *dispatch-start inside the window* definition; kept so a
  reader can see how much the looser definition inflates the count;
- ``any_session_dispatch_start_count`` — the previously emitted value (no
  session scope), preserved for continuity with older datasets;
- ``total`` — all post-acceptance lease expiries in the window;
- ``basis`` — ``"measured_stop"`` | ``"legacy_rate_estimate"``.

Fixture ground truth (window 2026-03-01 00:00:00 → 00:10:00, one bounded
window opened by ``user-a`` at 00:00:00 that stops at 00:00:16):

+----+----------+---------------------+--------------------+---------+---------------------------+
| #  | session  | release / expiry    | dispatch_start     | drain   | counted by                |
+====+==========+=====================+====================+=========+===========================+
| R1 | user-a   | 00:00:00 (the drain)| 23:57:59.9         | opens   | nothing (its own dispatch)|
+----+----------+---------------------+--------------------+---------+---------------------------+
| R2 | user-a   | 00:00:10            | 00:00:05           | active  | AC3 count (drain active)  |
+----+----------+---------------------+--------------------+---------+---------------------------+
| R3 | user-b   | 00:00:10            | 00:00:05           | active  | any-session start only    |
+----+----------+---------------------+--------------------+---------+---------------------------+
| R4 | user-a   | 00:02:05            | 00:00:05           | stopped | session-scoped start only |
+----+----------+---------------------+--------------------+---------+---------------------------+
| R5 | user-b   | 00:02:05            | 00:00:05           | stopped | any-session start only    |
+----+----------+---------------------+--------------------+---------+---------------------------+

Expected measured basis: ``count == 1`` (R2), ``dispatch_start_count == 2``
(R2, R4), ``any_session_dispatch_start_count == 4`` (R2, R3, R4, R5).

No live ``llama-server``, GPU, network or ``/var/log`` access is needed: the
tests read only the two fixture files through ``build_report(..., llama_log=…)``.
"""

from __future__ import annotations

import importlib
import sys
from datetime import datetime
from pathlib import Path

import pytest

PROXY_FIXTURE = Path(__file__).parent / "fixtures" / "abandoned_drain_scope_proxy.log"
LLAMA_FIXTURE = Path(__file__).parent / "fixtures" / "abandoned_drain_scope_llama.log"
WINDOW_START = datetime(2026, 3, 1, 0, 0, 0)
WINDOW_END = datetime(2026, 3, 1, 0, 10, 0)


@pytest.fixture(name="script")
def _script():
    """Import the analysis script from ``proxy/scripts`` (no package there)."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("analyse_prefill_deadline_residual")


def _report(script, *, llama_log: str | None):
    proxy_log = script.parse_window(
        script.read_log_lines([PROXY_FIXTURE]), WINDOW_START, WINDOW_END
    )
    return script.build_report(
        proxy_log, WINDOW_START, WINDOW_END, llama_log=llama_log
    )


@pytest.fixture(name="report")
def _measured_report(script):
    """The dataset with a backend log: the verdict basis is ``measured_stop``."""
    return _report(script, llama_log=str(LLAMA_FIXTURE))


@pytest.fixture(name="legacy_report")
def _legacy_report(script):
    """The same window with no backend log: the legacy estimate is the basis."""
    return _report(script, llama_log=None)


def _draining(report) -> dict:
    return report["attribution"]["zero_progress_while_draining"]


# ---------------------------------------------------------------------------
# AC1/AC2 — the AC3 shape: own session AND drain still active at the expiry
# ---------------------------------------------------------------------------


def test_count_is_the_own_session_drain_active_at_expiry(report):
    """Only R2 qualifies: same session as the drain AND the expiry falls inside
    the drain's measured window."""
    draining = _draining(report)
    assert draining["definition"] == "same_session_drain_active_at_expiry"
    assert draining["basis"] == "measured_stop"
    assert draining["total"] == 5
    assert draining["count"] == 1
    assert [(row["ts"], row["session"], row["reason"]) for row in draining["events"]] == [
        ("2026-03-01 00:00:10", "user-a", "prefill_deadline")
    ]
    # The listed window end is the drain's observed stop, not a re-derivation.
    assert draining["events"][0]["window_end"] == "2026-03-01 00:00:16"


def test_another_sessions_drain_is_never_counted(report):
    """R3 expires inside user-a's drain, but it is user-b's dispatch: a
    time-only join counts it, a session-scoped join must not."""
    draining = _draining(report)
    sessions = {row["session"] for row in draining["events"]}
    assert sessions == {"user-a"}
    assert not any(row["ts"] == "2026-03-01 00:00:10" and row["session"] == "user-b" for row in draining["events"])
    # The any-session loose definition still sees it, so nothing is hidden.
    assert draining["any_session_dispatch_start_count"] == 4


def test_drain_stopped_before_expiry_is_only_a_dispatch_start_overlap(report):
    """R4/R5 start inside the drain but expire 109 s after it stopped: they are
    dispatch-start overlaps, not 'expiring while the slot drains'."""
    draining = _draining(report)
    assert draining["dispatch_start_definition"] == "same_session_dispatch_start"
    assert draining["dispatch_start_count"] == 2
    assert {row["ts"] for row in draining["dispatch_start_events"]} == {
        "2026-03-01 00:00:10",
        "2026-03-01 00:02:05",
    }
    # Every dispatch-start event is also (weakly) covered by the looser
    # any-session definition.
    assert draining["any_session_dispatch_start_count"] >= draining["dispatch_start_count"]


# ---------------------------------------------------------------------------
# AC2 — the previously emitted value survives for older datasets
# ---------------------------------------------------------------------------


def test_previously_emitted_count_is_preserved_under_its_own_name(report):
    """The old ``count`` was an any-session dispatch-start overlap; it is still
    available as ``any_session_dispatch_start_count`` so older reports remain
    comparable."""
    draining = _draining(report)
    assert draining["any_session_dispatch_start_definition"] == "any_session_dispatch_start"
    assert draining["any_session_dispatch_start_count"] == 4


# ---------------------------------------------------------------------------
# AC2 — the metric is basis-aware, so the legacy estimate cannot inflate it
# ---------------------------------------------------------------------------


def test_legacy_basis_counts_the_estimates_and_says_so(legacy_report):
    """Without a backend log the windows are the legacy token/rate estimates
    (R1's runs to 00:01:58.79, R2/R3 to 00:11:46), so R2, R4 and R5 all expire
    inside their own session's estimated window. The report states the basis
    instead of mixing the two, and the count is visibly the estimate's."""
    draining = _draining(legacy_report)
    assert draining["basis"] == "legacy_rate_estimate"
    assert draining["count"] == 3
    assert {(row["ts"], row["session"]) for row in draining["events"]} == {
        ("2026-03-01 00:00:10", "user-a"),
        ("2026-03-01 00:02:05", "user-a"),
        ("2026-03-01 00:02:05", "user-b"),
    }


# ---------------------------------------------------------------------------
# AC2 — the text summary states all three definitions
# ---------------------------------------------------------------------------


def test_text_summary_states_all_three_counts(report, script):
    text = script._text_summary(report)
    assert "Zero-progress lease expiries inside an abandoned window" in text
    assert "1/5" in text  # AC3 shape (session-scoped, drain still active)
    assert "dispatch-start" in text
    assert "same-session" in text
    assert "any-session" in text


# ---------------------------------------------------------------------------
# AC3 — hermetic: no live logs, no network
# ---------------------------------------------------------------------------


def test_fixture_pair_is_hermetic(report):
    """The fixtures are read from disk only and the report is fully populated,
    so the contract needs no live llama-server and no /var/log access."""
    assert report["abandoned_prefill_windows"]["measured_available"] is True
    assert report["window"]["start"] == "2026-03-01 00:00:00"
    assert report["evictions"]["total"] == 5


# ---------------------------------------------------------------------------
# AC4 — the documentation states the definition the code emits
# ---------------------------------------------------------------------------


def test_docs_state_the_join_definition_that_the_code_emits(script, report):
    """AC4: the two records that quote this metric must name the definition the
    analyser emits, so a future edit cannot drift the code from the claim (the
    failure the 2026-11-28 audit found)."""
    definition = report["attribution"]["zero_progress_while_draining"]["definition"]
    docs_dir = Path(__file__).resolve().parents[2] / "docs" / "dev"
    for name in (
        "abandoned-prefill-release-cancel.md",
        "prefill-deadline-residual-postchange.md",
    ):
        text = (docs_dir / name).read_text(encoding="utf-8")
        assert definition in text, f"{name} does not state {definition!r}"
        assert "dispatch_start_count" in text, f"{name} does not show the looser definition"
        assert "any_session_dispatch_start_count" in text, f"{name} hides the previous value"


# ---------------------------------------------------------------------------
# LP-0MXAZWCP80004FJN — abandoned_slot_drain refusals split by class
# ---------------------------------------------------------------------------
#
# The report surface is ``report["abandoned_drain"]``. Two hermetic log slices
# pin it: a PRE-change window (no ``class=`` anywhere, so the split must be
# derived from the paired eviction / measured progress / lease evidence) and a
# POST-change window (the deployed ``class=``/``deferral=`` grammar). Neither
# test reads /var/log, so the contract is reproducible after the real logs
# rotate away.

LEGACY_SPLIT_FIXTURE = (
    Path(__file__).parent / "fixtures" / "abandoned_drain_class_split_legacy.log"
)
POST_SPLIT_FIXTURE = (
    Path(__file__).parent / "fixtures" / "abandoned_drain_class_split_postchange.log"
)
SPLIT_LEGACY_WINDOW = (datetime(2026, 4, 1, 0, 0, 0), datetime(2026, 4, 1, 1, 0, 0))
SPLIT_POST_WINDOW = (datetime(2026, 5, 1, 0, 0, 0), datetime(2026, 5, 1, 1, 0, 0))


def _split_report(script, fixture, window, *, drain_bound_seconds=None):
    log = script.parse_window(script.read_log_lines([fixture]), *window)
    kwargs = {} if drain_bound_seconds is None else {
        "drain_bound_seconds": drain_bound_seconds
    }
    return script.build_report(log, *window, **kwargs)["abandoned_drain"]


@pytest.fixture(name="legacy_split")
def _legacy_split_report(script):
    """Pre-change slice: no ``class=`` on any line."""
    return _split_report(script, LEGACY_SPLIT_FIXTURE, SPLIT_LEGACY_WINDOW)


@pytest.fixture(name="post_split")
def _post_split_report(script):
    """Post-change slice: ``class=`` on the entries and the refusals."""
    return _split_report(script, POST_SPLIT_FIXTURE, SPLIT_POST_WINDOW)


# ---------------------------------------------------------------------------
# AC1 — the split and the per-class cooldown distribution are pinned
# ---------------------------------------------------------------------------


def test_legacy_window_counts_refusals_split_by_class(legacy_split):
    """A pre-change window splits 10 refusals as genuine 3 / starved 4 /
    unclassified 3: the exact eviction evidence (user-a, user-b), the lease
    evidence (user-c, user-d) and the three that carry no evidence at all."""
    refusals = legacy_split["refusals"]
    assert refusals["total"] == 10
    assert refusals["by_class"] == {
        "genuine": 3,
        "starved": 4,
        "unclassified": 3,
    }
    # Each count names how its class was established, so a reader can see the
    # derived share instead of trusting a single opaque number.
    assert refusals["class_basis"] == {
        "legacy_eviction_evidence": 5,  # user-a (2) + user-b (3)
        "legacy_lease_evidence": 2,  # user-c (1) + user-d (1)
        "no_progress_evidence": 1,  # user-e
        "no_live_record": 2,  # user-g, user-h
    }
    assert refusals["distinct_sessions"] == {
        "genuine": 2,
        "starved": 2,
        "unclassified": 3,
    }


def test_legacy_cooldown_distribution_per_class(legacy_split):
    """count/p50/p90/max per class, matching the fixture's 890/885/895 s tails."""
    cooldown = legacy_split["cooldown_remaining_seconds"]
    assert cooldown["genuine"] == {
        "count": 3,
        "p10": 882.0,
        "p50": 890.0,
        "p90": 894.0,
        "min": 880.0,
        "max": 895.0,
        "mean": 888.333,
    }
    assert (cooldown["starved"]["count"], cooldown["starved"]["p50"],
            cooldown["starved"]["p90"], cooldown["starved"]["max"]) == (
        4, 890.0, 895.0, 895.0
    )
    assert (cooldown["unclassified"]["count"], cooldown["unclassified"]["p50"],
            cooldown["unclassified"]["p90"], cooldown["unclassified"]["max"]) == (
        3, 840.0, 884.0, 895.0
    )


def test_legacy_refusals_exceeding_the_drain_bound_are_counted_per_class(legacy_split):
    """Every pre-change refusal is a ~900 s deferral, so all but the 4 s
    starved retry exceed the 6.6 s bound — the pathology the fix removed."""
    bound = legacy_split["bound_check"]
    assert bound["bound_seconds"] == 6.6
    assert bound["by_class"]["genuine"] == {
        "count": 3, "over_bound": 3, "without_cooldown": 0
    }
    assert bound["by_class"]["starved"] == {
        "count": 4, "over_bound": 3, "without_cooldown": 0
    }
    assert bound["by_class"]["unclassified"] == {
        "count": 3, "over_bound": 3, "without_cooldown": 0
    }
    # A pre-change line carries no ``bound_s=``; nothing is invented.
    assert bound["observed_bound_s"] == []


# ---------------------------------------------------------------------------
# AC2 — reconciliation: every refusal at most once, remainder reported
# ---------------------------------------------------------------------------


def test_legacy_reconciliation_attributes_every_refusal_at_most_once(legacy_split):
    """8 of 10 refusals join a live recorded entry; the other 2 are reported,
    and the arithmetic identity holds (no double counting)."""
    reconciliation = legacy_split["reconciliation"]
    assert reconciliation["refusals_total"] == 10
    assert reconciliation["refusals_attributed_to_recorded_entry"] == 8
    assert reconciliation["refusals_unmatched"] == 2
    assert reconciliation["double_counted"] == 0
    assert reconciliation["refusals_attributed_by_class"] == {
        "genuine": 3,
        "starved": 4,
        "unclassified": 1,
    }
    assert reconciliation["refusals_unmatched_by_class"] == {
        "genuine": 0,
        "starved": 0,
        "unclassified": 2,
    }
    assert reconciliation["checks"] == {
        "refusals_attributed_at_most_once": True,
        "total_equals_attributed_plus_unmatched": True,
        "by_class_equals_attributed_plus_unmatched": True,
        "entries_by_class_equals_classified_entries": True,
    }


def test_legacy_unmatched_remainder_is_named_not_hidden(legacy_split):
    """The unmatched refusals (no entry; entry expired) and the entries that
    never deferred a retry are listed row by row, not folded into a count."""
    reconciliation = legacy_split["reconciliation"]
    assert [row["session"] for row in reconciliation["unmatched_refusals"]] == [
        "user-g",
        "user-h",
    ]
    assert all(
        row["class"] == "unclassified"
        for row in reconciliation["unmatched_refusals"]
    )
    assert reconciliation["entries_total"] == 7
    assert reconciliation["entries_with_refusals"] == 5
    assert reconciliation["entries_without_refusals"] == 2
    assert sorted(
        row["session"]
        for row in reconciliation["entries_without_refusals_detail"]
    ) == ["user-f", "user-h"]
    # The observable "deferrable" split the pre-change baseline quoted: a
    # granted refusal is attributed to an assignment entry (8); the 2
    # unmatched refusals cannot be attributed to any slot source.
    assert legacy_split["refusals"]["by_entry_slot_source"] == {
        "assignment": 8,
        "unmatched": 2,
    }


def test_legacy_recorded_entries_are_classified_with_the_same_ladder(legacy_split):
    """The entry side is classified too, so the split reconciles with
    ``abandoned_slot_recorded`` by class, not just by total."""
    entries = legacy_split["recorded_entries"]
    assert entries["total"] == 7
    assert entries["by_class"] == {
        "genuine": 2,
        "starved": 2,
        "unclassified": 3,
    }
    assert entries["class_basis"] == {
        "legacy_eviction_evidence": 2,
        "legacy_lease_evidence": 2,
        "no_progress_evidence": 3,
    }
    assert entries["by_slot_source"] == {"assignment": 6, "endpoint_wide": 1}
    assert entries["by_reason"] == {"no_progress_watchdog": 7}
    assert entries["ttl_seconds"] == [60.0, 900.0]


# ---------------------------------------------------------------------------
# AC4 — the post-change window reports an EXPLICIT zero for starved
# ---------------------------------------------------------------------------


def test_post_change_starved_refusals_are_an_explicit_zero_row(post_split):
    """Once deployed the class is skipped, not capped: the starved row is
    present with a zero count (and zero over-bound), never omitted."""
    refusals = post_split["refusals"]
    assert refusals["by_class"] == {"genuine": 3, "starved": 0, "unclassified": 0}
    starved = post_split["cooldown_remaining_seconds"]["starved"]
    assert starved == {
        "count": 0,
        "p10": None,
        "p50": None,
        "p90": None,
        "min": None,
        "max": None,
        "mean": None,
    }
    bound = post_split["bound_check"]
    assert bound["starved_refusals"] == 0
    assert bound["starved_refusals_over_bound"] == 0
    assert bound["by_class"]["starved"] == {
        "count": 0, "over_bound": 0, "without_cooldown": 0
    }
    # None of the refusal rows is a starved one: the class is absent from the
    # refusal population by construction.
    assert [row["class"] for row in refusals["events"]] == ["genuine"] * 3


def test_post_change_skips_are_counted_but_are_not_refusals(post_split):
    """``deferral=no`` lines are the fix admitting a retry; counting them as
    refusals would report the remedy as the defect."""
    skips = post_split["deferral_skips"]
    assert skips == {
        "total": 2,
        "by_class": {"genuine": 0, "starved": 2, "unclassified": 0},
    }
    # 3 refusals + 2 skips = 5 drain lines, and only the 3 are refusals.
    assert post_split["refusals"]["total"] == 3


def test_post_change_genuine_refusals_are_bounded(post_split):
    """A capped genuine deferral is short (2/6/7 s); the one 7 s line over the
    6.6 s bound is counted, and the deployed bound is read from the line."""
    cooldown = post_split["cooldown_remaining_seconds"]["genuine"]
    assert (cooldown["count"], cooldown["p50"], cooldown["p90"],
            cooldown["max"]) == (3, 6.0, 6.8, 7.0)
    bound = post_split["bound_check"]
    assert bound["by_class"]["genuine"] == {
        "count": 3, "over_bound": 1, "without_cooldown": 0
    }
    assert bound["observed_bound_s"] == [6.6]


def test_post_change_reconciliation_states_the_zero_skip_is_not_a_refusal(
    post_split,
):
    """The starved entry is a recorded entry that never refused a retry, so it
    appears in the entry remainder while its 2 skips do not touch the refusal
    counts."""
    reconciliation = post_split["reconciliation"]
    assert reconciliation["refusals_total"] == 3
    assert reconciliation["refusals_attributed_to_recorded_entry"] == 3
    assert reconciliation["refusals_unmatched"] == 0
    assert reconciliation["entries_total"] == 2
    assert reconciliation["entries_with_refusals"] == 1
    assert [
        row["session"] for row in reconciliation["entries_without_refusals_detail"]
    ] == ["post-b"]
    assert reconciliation["double_counted"] == 0


# ---------------------------------------------------------------------------
# AC1 — the bound is an explicit, overridable argument (log-only analyser)
# ---------------------------------------------------------------------------


def test_drain_bound_override_moves_only_the_over_bound_counts(script):
    """``--drain-bound-seconds`` re-derives 'longer than the bound' without
    touching a single class count."""
    strict = _split_report(
        script, POST_SPLIT_FIXTURE, SPLIT_POST_WINDOW, drain_bound_seconds=1.0
    )
    assert strict["refusals"]["by_class"] == {
        "genuine": 3,
        "starved": 0,
        "unclassified": 0,
    }
    assert strict["bound_check"]["bound_seconds"] == 1.0
    assert strict["bound_check"]["by_class"]["genuine"]["over_bound"] == 3
    assert strict["bound_check"]["starved_refusals_over_bound"] == 0


def test_cli_exposes_the_drain_bound(script):
    """The surface is the existing analyser: one new flag, defaulting to the
    shipped bound so a default run needs no extra argument."""
    args = script.parse_args(
        ["--start", "2026-05-01 00:00:00", "--end", "2026-05-01 01:00:00"]
    )
    assert args.drain_bound_seconds == script.DEFAULT_ABANDONED_DRAIN_BOUND_S == 6.6
    args = script.parse_args(
        [
            "--start", "2026-05-01 00:00:00",
            "--end", "2026-05-01 01:00:00",
            "--drain-bound-seconds", "2.5",
        ]
    )
    assert args.drain_bound_seconds == 2.5


# ---------------------------------------------------------------------------
# AC1/AC4 — the text summary states the split and the zero explicitly
# ---------------------------------------------------------------------------


def test_text_summary_states_every_class_and_the_reconciliation(
    script, legacy_split, post_split
):
    """The operator-facing summary carries the per-class numbers, the bound
    check and the reconciliation, including the explicit starved zero."""
    legacy_text = script._text_summary(
        {"window": {"start": "", "end": "", "hours": 1.0},
         "evictions": {"total": 0, "by_reason": {}},
         "reason_split": {},
         "attribution": {"totals": {}, "capture_available": True},
         "source": {},
         "abandoned_drain": legacy_split}
    )
    assert "abandoned_slot_drain refusals: genuine=3, starved=4, unclassified=3" in legacy_text
    assert "starved: cooldown_remaining_s n=4" in legacy_text
    assert "3 over the 6.6 s bound" in legacy_text
    assert "reconcile: 8/10 refusals attributed" in legacy_text
    assert "2 unmatched" in legacy_text

    post_text = script._text_summary(
        {"window": {"start": "", "end": "", "hours": 1.0},
         "evictions": {"total": 0, "by_reason": {}},
         "reason_split": {},
         "attribution": {"totals": {}, "capture_available": True},
         "source": {},
         "abandoned_drain": post_split}
    )
    assert "genuine=3, starved=0, unclassified=0" in post_text
    assert "starved: cooldown_remaining_s n=0" in post_text
    assert "0 over the 6.6 s bound" in post_text


# ---------------------------------------------------------------------------
# AC5 — hermetic, and the docs state the surface the code emits
# ---------------------------------------------------------------------------


def test_class_split_is_hermetic(script):
    """The fixtures are read from disk only: no /var/log, no llama-server."""
    log = script.parse_window(
        script.read_log_lines([LEGACY_SPLIT_FIXTURE]), *SPLIT_LEGACY_WINDOW
    )
    report = script.build_report(log, *SPLIT_LEGACY_WINDOW)
    assert report["source"]["log_dir"] is None
    assert report["source"]["files_read"] == 0
    assert report["abandoned_drain"]["refusals"]["total"] == 10


def test_docs_state_the_class_split_surface(post_split):
    """A future edit cannot drift the code from the documented surface: the
    decision record must name the report key, the zero check and the flag."""
    docs = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "dev"
        / "abandoned-prefill-release-cancel.md"
    ).read_text(encoding="utf-8")
    assert 'report["abandoned_drain"]' in docs
    assert "starved_refusals_over_bound" in docs
    assert "--drain-bound-seconds" in docs
    for cls in post_split["refusals"]["by_class"]:
        assert cls in docs
