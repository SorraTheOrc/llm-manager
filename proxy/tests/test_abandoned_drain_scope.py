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
