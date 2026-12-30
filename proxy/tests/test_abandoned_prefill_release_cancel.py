"""Pin the release→backend-cancel joiner contract (LP-0MVW8S6SR003MBP5).

The sibling implementation item LP-0MVW8S7FN001B2Y1 ("Release→cancel
accounting in the residual analyser") makes every proxy release of an accepted
local dispatch attributable to a backend task lifecycle. This module pins that
joiner's **contract** against a hermetic fixture pair (a proxy-log slice and
the matching ``llama-server.log`` slice covering the same fake window), so
"the proxy released a dispatch and llama-server kept prefilling" becomes a
measured, per-dispatch fact instead of the subtraction of two unrelated
counters.

The joiner is implemented by the sibling implementation item
LP-0MVW8S7FN001B2Y1 ("Release→cancel accounting in the residual analyser");
the assertions below were pinned as ``xfail(strict=True)`` until it landed and
the markers have been removed — the tests now assert the contract directly.
One test — ``test_fixture_pair_is_hermetic_and_covers_all_shapes`` — verifies
the fixture pair itself (AC1) rather than the joiner.

Joiner contract pinned here
---------------------------

A **release** is one ``local_eviction_after_acceptance`` line (the proxy
releasing an *accepted* local dispatch early). The ``lease_released`` and
``abandoned_slot_recorded`` lines of the same millisecond are companions of
that event, not additional releases.

The joiner emits, per window, one row per release (AC2) plus the window
aggregates (impl AC1). Row fields:

- ``session``, ``reason`` — the release's session id and eviction reason;
- ``released_at`` — the proxy release timestamp (``%Y-%m-%d %H:%M:%S``);
- ``task_id`` — the joined ``id_task``, or ``None`` when the release is
  unjoined;
- ``unjoined`` / ``unjoined_reason`` — whether no backend task could be
  joined, and a machine-readable reason (e.g. ``cancel_without_task_id``);
- ``cancel_observed`` — whether a backend cancel event lands in the
  release's segment (a ``stop: cancel task, id_task = N`` line for the joined
  task, or an operator ``http client error: Connection handling canceled``
  event that carries no task id);
- ``progress_lines_after_cancel`` — the number of ``prompt processing
  progress`` lines for the joined task **after** its cancel line;
- ``tokens_evaluated_after_cancel`` — the tokens evaluated after the cancel,
  counted from the progress lines (the last ``n_tokens`` minus the ``n_tokens``
  at the last progress before the cancel) — **never** derived from the
  hard-coded ``ABANDONED_PREFILL_RATE_TOK_S`` constant (AC5);
- ``cancel_to_stop_s`` — the cancel→``stop processing`` latency in seconds:
  ``0.0`` when nothing was evaluated after the cancel, ``None`` when no cancel
  was observed, otherwise ``> 0`` and monotone in
  ``tokens_evaluated_after_cancel`` (the seconds basis must come from observed
  data — the fixture's own ``prompt eval time`` lines — not the constant);
- ``prompt_eval_time_emitted`` — whether the joined task still emitted a
  ``prompt eval time`` line after its cancel (H1 discriminator).

Window aggregates (impl AC1): ``releases_total``,
``releases_with_observed_cancel``, ``releases_without_explained_backend_stop``
(``{count, share}`` — a release whose joined lifecycle shows the backend
stopped processing is *explained*, with or without a cancel),
``releases_unjoined`` (``{count, reasons}``), ``cancel_to_stop_seconds``
(p10/p50/p90 distribution), ``tokens_evaluated_after_cancel``
(``{total, per_release}``), and the per-release ``releases`` list.

Per-release ``interruption_class`` (LP-0MXQ2WX2L003PVEO AC1) groups the
reasons into the three abort classes the item measures — ``watchdog``
(``prefill_eta_exceeded`` / ``prefill_stalled`` / ``prefill_max_exceeded`` /
``no_progress_watchdog``), ``deadline`` (``prefill_deadline``) and
``measured_cache`` (``measured_cache_deficit``); every other reason falls into
``other``. The ``tail_by_interruption_class`` block of
``release_cancel_accounting`` publishes the post-release backend occupancy
tail for **every** class in :data:`INTERRUPTION_CLASS_ORDER`, including an
explicit zero row, so a class with no releases in a window is a stated
number rather than an omitted key.

Fixture ground truth (window 2026-01-01 00:00:00 → 00:05:00):

+---------+-------------+----------------------+---------------------+----------+---------------+------------------+--------------+--------------+------------+
| release | session     | reason               | released_at         | task_id  | cancel seen   | progress after    | tokens after  | eval emitted | unjoined?  |
|         |             |                      |                     |          |               | cancel            | cancel       |              |            |
+=========+=============+======================+=====================+==========+===============+==================+==============+==============+============+
| (a)     | user-alpha  | prefill_deadline     | 2026-01-01 00:00:00 | 41       | yes           | 2                | 10000        | no           | no         |
+---------+-------------+----------------------+---------------------+----------+---------------+------------------+--------------+--------------+------------+
| (b)     | user-bravo  | prefill_deadline     | 2026-01-01 00:01:00 | 43       | **no**        | 0                | 0            | no           | no         |
+---------+-------------+----------------------+---------------------+----------+---------------+------------------+--------------+--------------+------------+
| (c)     | user-charlie| measured_cache_deficit| 2026-01-01 00:02:00| (none)   | yes (no id)   | 0                | 0            | no           | **yes**    |
+---------+-------------+----------------------+---------------------+----------+---------------+------------------+--------------+--------------+------------+
| (d)     | user-delta  | prefill_deadline     | 2026-01-01 00:03:00 | 42       | yes           | 0                | 0            | **yes**     | no         |
+---------+-------------+----------------------+---------------------+----------+---------------+------------------+--------------+--------------+------------+
| (e)     | user-echo   | prefill_eta_exceeded | 2026-01-01 00:04:00 | 44       | yes           | 1                | 2000         | no           | no         |
+---------+-------------+----------------------+---------------------+----------+---------------+------------------+--------------+--------------+------------+

No live ``llama-server``, no GPU, no network and no ``/var/log`` access are
needed: the tests read only the two fixture files through the analyser's
existing ``build_report(..., llama_log=...)`` surface (AC6).
"""

from __future__ import annotations

import importlib
import sys
from datetime import datetime
from pathlib import Path

import pytest

PROXY_FIXTURE = (
    Path(__file__).parent / "fixtures" / "abandoned_prefill_release_cancel_proxy.log"
)
LLAMA_FIXTURE = (
    Path(__file__).parent / "fixtures" / "abandoned_prefill_release_cancel_llama.log"
)
WINDOW_START = datetime(2026, 1, 1, 0, 0, 0)
WINDOW_END = datetime(2026, 1, 1, 0, 5, 0)

#: The sibling implementation item that delivered the joiner (formerly pinned
#: here with ``xfail`` markers). See docs on the parent LP-0MVVEQW5Y00962T2 AC2.
IMPL_ITEM = "LP-0MVW8S7FN001B2Y1"


@pytest.fixture(name="script")
def _script():
    """Import the analysis script from ``proxy/scripts`` (no package there)."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("analyse_prefill_deadline_residual")


@pytest.fixture(name="report")
def _report(script):
    """The analyser dataset over the fixture pair.

    ``build_report`` already accepts ``llama_log=`` today (the optional
    backend accounting cross-check), so this fixture runs against the current
    analyser; only the ``release_cancel_accounting`` block it must carry is
    missing until the implementation item lands.
    """
    proxy_log = script.parse_window(
        script.read_log_lines([PROXY_FIXTURE]), WINDOW_START, WINDOW_END
    )
    return script.build_report(
        proxy_log, WINDOW_START, WINDOW_END, llama_log=str(LLAMA_FIXTURE)
    )


def _rows(report) -> list[dict]:
    """The per-release rows of the joiner contract (raises until impl lands)."""
    return report["release_cancel_accounting"]["releases"]


def _row_for(report, session: str) -> dict:
    rows = [row for row in _rows(report) if row["session"] == session]
    assert len(rows) == 1, f"expected exactly one release row for {session}, got {len(rows)}"
    return rows[0]


# ---------------------------------------------------------------------------
# AC1 — the fixture pair itself (not xfail: these assertions already hold)
# ---------------------------------------------------------------------------


def test_fixture_pair_is_hermetic_and_covers_all_shapes(script):
    """AC1: the committed fixture pair contains all four shapes and is parseable.

    This test verifies the *fixture artifacts* — it is deliberately not
    xfail-marked: the fixtures exist the moment their item lands. The four
    shapes are exercised behaviourally (not textually) by the joiner tests
    below.
    """
    proxy_lines = script.read_log_lines([PROXY_FIXTURE])
    llama_text = LLAMA_FIXTURE.read_text()

    # Every line in the proxy fixture parses inside the fake window, and the
    # window holds exactly the five post-acceptance releases.
    proxy_log = script.parse_window(proxy_lines, WINDOW_START, WINDOW_END)
    assert proxy_log.lines_in_window == 15
    assert len(proxy_log.evictions) == 5
    sessions = {e.session for e in proxy_log.evictions}
    assert sessions == {
        "user-alpha",
        "user-bravo",
        "user-charlie",
        "user-delta",
        "user-echo",
    }

    # Real proxy release line shapes (field order, slot_id=unknown,
    # llama_task_id=unknown).
    assert "lease_released session=user-alpha reason=prefill_deadline " in "\n".join(proxy_lines)
    assert "local_eviction_after_acceptance session=" in "\n".join(proxy_lines)
    assert "slot_id=unknown llama_task_id=unknown endpoint=http://localhost:8080" in "\n".join(
        proxy_lines
    )
    assert "abandoned_slot_recorded session=" in "\n".join(proxy_lines)

    # Shape (a): release -> backend cancel -> progress lines -> stop processing.
    assert "srv          stop: cancel task, id_task = 41" in llama_text
    assert "prompt processing progress, n_tokens = 45000" in llama_text
    assert "slot      release: id  0 | task 41 | stop processing" in llama_text
    # Shape (b): release with NO observed backend cancel for its task.
    assert "slot      release: id  1 | task 43 | stop processing" in llama_text
    assert "stop: cancel task, id_task = 43" not in llama_text
    # Shape (c): a cancel that exists but carries no joinable task id.
    assert "srv    operator(): http client error: Connection handling canceled" in llama_text
    # Shape (d): a cancelled task that still emitted prompt eval time.
    assert "srv          stop: cancel task, id_task = 42" in llama_text
    assert "prompt eval time" in llama_text
    # Shape (e): the watchdog-class shape with an explicit llama_task_id join.
    assert "srv          stop: cancel task, id_task = 44" in llama_text
    assert "session=user-echo reason=prefill_eta_exceeded" in "\n".join(proxy_lines)
    assert "llama_task_id=44" in "\n".join(proxy_lines)


# ---------------------------------------------------------------------------
# AC2 — per-release columns
# ---------------------------------------------------------------------------


def test_every_release_reports_the_required_columns(report):
    """AC2: per-release columns — reason, timestamp, task, cancel, latency."""
    expected = {
        "user-alpha": {
            "reason": "prefill_deadline",
            "released_at": "2026-01-01 00:00:00",
            "task_id": 41,
            "unjoined": False,
            "unjoined_reason": None,
            "cancel_observed": True,
            "progress_lines_after_cancel": 2,
            "tokens_evaluated_after_cancel": 10000,
            "prompt_eval_time_emitted": False,
        },
        "user-bravo": {
            "reason": "prefill_deadline",
            "released_at": "2026-01-01 00:01:00",
            "task_id": 43,
            "unjoined": False,
            "unjoined_reason": None,
            "cancel_observed": False,
            "progress_lines_after_cancel": 0,
            "tokens_evaluated_after_cancel": 0,
            "prompt_eval_time_emitted": False,
        },
        "user-charlie": {
            "reason": "measured_cache_deficit",
            "released_at": "2026-01-01 00:02:00",
            "task_id": None,
            "unjoined": True,
            "unjoined_reason": "cancel_without_task_id",
            "cancel_observed": True,
            "progress_lines_after_cancel": 0,
            "tokens_evaluated_after_cancel": 0,
            "prompt_eval_time_emitted": False,
        },
        "user-delta": {
            "reason": "prefill_deadline",
            "released_at": "2026-01-01 00:03:00",
            "task_id": 42,
            "unjoined": False,
            "unjoined_reason": None,
            "cancel_observed": True,
            "progress_lines_after_cancel": 0,
            "tokens_evaluated_after_cancel": 0,
            "prompt_eval_time_emitted": True,
        },
        "user-echo": {
            "reason": "prefill_eta_exceeded",
            "interruption_class": "watchdog",
            "released_at": "2026-01-01 00:04:00",
            "task_id": 44,
            "unjoined": False,
            "unjoined_reason": None,
            "cancel_observed": True,
            "progress_lines_after_cancel": 1,
            "tokens_evaluated_after_cancel": 2000,
            "prompt_eval_time_emitted": False,
        },
    }
    reported = {row["session"]: row for row in _rows(report)}
    assert set(reported) == set(expected)
    for session, values in expected.items():
        for column, value in values.items():
            assert reported[session][column] == value, (
                f"release {session} column {column!r}: expected {value!r}, "
                f"got {reported[session].get(column)!r}"
            )


def test_cancel_to_stop_latency_is_in_seconds_per_release(report):
    """AC2: the cancel→stop latency column — 0.0 for an immediate stop, no
    fabricated latency when no cancel was observed."""
    alpha = _row_for(report, "user-alpha")  # 10000 tokens evaluated after its cancel
    assert alpha["cancel_to_stop_s"] is not None
    assert alpha["cancel_to_stop_s"] > 0.0
    delta = _row_for(report, "user-delta")  # nothing evaluated after its cancel
    assert delta["cancel_to_stop_s"] == 0.0
    # A release with no observed cancel reports no latency at all.
    assert _row_for(report, "user-bravo")["cancel_to_stop_s"] is None
    assert _row_for(report, "user-charlie")["cancel_to_stop_s"] is None


# ---------------------------------------------------------------------------
# AC3 — nothing is dropped
# ---------------------------------------------------------------------------


def test_every_release_appears_exactly_once_unjoined_is_counted(report):
    """AC3: joined + unjoined sums to the release count; unjoined carries a
    machine-readable reason and is never dropped."""
    rows = _rows(report)
    assert len(rows) == 5
    sessions = [row["session"] for row in rows]
    assert len(set(sessions)) == len(sessions), "a release must appear exactly once"
    unjoined = [row for row in rows if row["unjoined"]]
    assert len(unjoined) == 1
    assert unjoined[0]["session"] == "user-charlie"
    assert isinstance(unjoined[0]["unjoined_reason"], str) and unjoined[0]["unjoined_reason"]
    accounting = report["release_cancel_accounting"]
    assert accounting["releases_unjoined"]["count"] == 1
    assert accounting["releases_total"] == 5
    assert accounting["releases_total"] == len(rows)
    joined = len(rows) - len(unjoined)
    assert joined + accounting["releases_unjoined"]["count"] == accounting["releases_total"]


# ---------------------------------------------------------------------------
# AC4 — no fabricated cancels
# ---------------------------------------------------------------------------


def test_release_without_backend_cancel_is_not_fabricated(report):
    """AC4: shape (b) reports no cancel. A naive time-window join that marks
    everything cancelled because a cancel line exists elsewhere in the window
    cannot pass."""
    bravo = _row_for(report, "user-bravo")
    assert bravo["cancel_observed"] is False
    assert bravo["progress_lines_after_cancel"] == 0
    accounting = report["release_cancel_accounting"]
    with_cancel = [row for row in accounting["releases"] if row["cancel_observed"]]
    assert accounting["releases_with_observed_cancel"] == 4
    assert len(with_cancel) == accounting["releases_with_observed_cancel"]


# ---------------------------------------------------------------------------
# AC5 — distributions, not point estimates
# ---------------------------------------------------------------------------


def test_cancel_to_stop_latency_is_reported_as_a_distribution(report):
    """AC5: the cancel→stop latency is p10/p50/p90 over the per-release values
    (here exactly two: 0.0 for the immediate stop and the joined (a) value)."""
    dist = report["release_cancel_accounting"]["cancel_to_stop_seconds"]
    assert dist["count"] == 3
    for point in ("p10", "p50", "p90", "min", "max"):
        assert isinstance(dist[point], (int, float))
    assert dist["min"] == 0.0
    alpha = _row_for(report, "user-alpha")["cancel_to_stop_s"]
    echo = _row_for(report, "user-echo")["cancel_to_stop_s"]
    assert dist["max"] == alpha
    assert echo > 0.0
    assert dist["p10"] <= dist["p50"] <= dist["p90"]
    assert dist["p10"] >= dist["min"]
    assert dist["p90"] <= dist["max"]


def test_tokens_after_cancel_are_counted_from_progress_lines(report):
    """AC5: tokens evaluated after the cancel come from the fixture's progress
    lines — 10000 for shape (a) (50000 − 40000) — not from the
    ``ABANDONED_PREFILL_RATE_TOK_S`` constant."""
    tokens = report["release_cancel_accounting"]["tokens_evaluated_after_cancel"]
    assert tokens["total"] == 12000
    per_release = {
        row["session"]: row["tokens_evaluated_after_cancel"]
        for row in _rows(report)
    }
    assert per_release == {
        "user-alpha": 10000,
        "user-bravo": 0,
        "user-charlie": 0,
        "user-delta": 0,
        "user-echo": 2000,
    }
    assert tokens["per_release"] == per_release


# ---------------------------------------------------------------------------
# Window aggregates (impl AC1) at the fixture ground truth — pinned so
# the sibling implementation cannot report a different fixture than this one
# ---------------------------------------------------------------------------


def test_window_aggregates_match_the_fixture_ground_truth(report):
    accounting = report["release_cancel_accounting"]
    assert accounting["releases_total"] == 5
    assert accounting["releases_with_observed_cancel"] == 4
    # Only user-charlie's release has no explained backend stop: (b)'s task was
    # stopped (a slot release line), so it is explained even without a cancel.
    assert accounting["releases_without_explained_backend_stop"] == {"count": 1, "share": 0.2}
    assert accounting["releases_unjoined"] == {"count": 1, "reasons": {"cancel_without_task_id": 1}}


# ---------------------------------------------------------------------------
# AC1 (LP-0MXQ2WX2L003PVEO) — post-release backend occupancy tail by class
# ---------------------------------------------------------------------------


def test_interruption_class_is_stamped_on_every_release_row(report):
    """AC1: each release row carries its interruption class so the tail can be
    attributed without re-deriving the mapping from the reason."""
    classes = {row["session"]: row["interruption_class"] for row in _rows(report)}
    assert classes == {
        "user-alpha": "deadline",
        "user-bravo": "deadline",
        "user-charlie": "measured_cache",
        "user-delta": "deadline",
        "user-echo": "watchdog",
    }


def test_tail_by_interruption_class_emits_every_class_including_zero_rows(report):
    """AC1: the class split always carries every class (watchdog, deadline,
    measured_cache, other); here ``other`` has no releases and still reports an
    explicit zero row."""
    by_class = report["release_cancel_accounting"]["tail_by_interruption_class"]
    assert list(by_class) == ["deadline", "watchdog", "measured_cache", "other"]
    assert by_class["other"]["releases"] == 0
    assert by_class["other"]["tail"]["tokens_evaluated_after_cancel"] == {
        "total": 0,
        "count": 0,
        "p10": None,
        "p50": None,
        "p90": None,
        "min": None,
        "max": None,
        "mean": None,
    }
    assert by_class["other"]["releases_without_explained_backend_stop"] == {
        "count": 0,
        "share": 0.0,
    }


def test_tail_by_interruption_class_matches_fixture_ground_truth(report):
    """AC1 (LP-0MXQ2WX2L003PVEO): the post-release backend occupancy tail per
    interruption class, on the fixture pair.

    - deadline: 3 releases (a, b, d), 10000 tokens evaluated after cancel (a),
      2 observed cancels, 0 unexplained backend stops (b stopped without a
      cancel but the backend stop is observed);
    - watchdog: 1 release (e), explicit task-id join, 2000 tokens after
      cancel, 1 progress line after cancel;
    - measured_cache: 1 release (c), unjoined because its cancel carries no
      task id, and the only release with no explained backend stop.
    """
    by_class = report["release_cancel_accounting"]["tail_by_interruption_class"]

    deadline = by_class["deadline"]
    assert deadline["releases"] == 3
    assert deadline["cancel_observed"] == 2
    assert deadline["unjoined"] == 0
    deadline_tokens = deadline["tail"]["tokens_evaluated_after_cancel"]
    assert deadline_tokens["total"] == 10000
    assert deadline_tokens["count"] == 3
    assert deadline_tokens["p50"] == 0.0
    assert deadline_tokens["p90"] == 8000.0
    assert deadline_tokens["max"] == 10000
    assert deadline["tail"]["progress_lines_after_cancel"]["total"] == 2
    assert deadline["tail"]["progress_lines_after_cancel"]["max"] == 2
    assert deadline["tail"]["cancel_to_stop_seconds"]["count"] == 2
    assert deadline["releases_without_explained_backend_stop"] == {
        "count": 0,
        "share": 0.0,
    }

    watchdog = by_class["watchdog"]
    assert watchdog["releases"] == 1
    assert watchdog["cancel_observed"] == 1
    assert watchdog["unjoined"] == 0
    watchdog_tokens = watchdog["tail"]["tokens_evaluated_after_cancel"]
    assert watchdog_tokens["total"] == 2000
    assert watchdog_tokens["count"] == 1
    assert watchdog_tokens["p50"] == 2000.0
    assert watchdog_tokens["max"] == 2000.0
    assert watchdog["tail"]["progress_lines_after_cancel"]["total"] == 1
    assert watchdog["tail"]["progress_lines_after_cancel"]["max"] == 1
    assert watchdog["tail"]["cancel_to_stop_seconds"]["count"] == 1
    assert watchdog["releases_without_explained_backend_stop"] == {
        "count": 0,
        "share": 0.0,
    }

    measured_cache = by_class["measured_cache"]
    assert measured_cache["releases"] == 1
    assert measured_cache["cancel_observed"] == 1
    assert measured_cache["unjoined"] == 1
    assert measured_cache["tail"]["tokens_evaluated_after_cancel"]["total"] == 0
    assert measured_cache["tail"]["tokens_evaluated_after_cancel"]["max"] == 0
    assert measured_cache["releases_without_explained_backend_stop"] == {
        "count": 1,
        "share": 1.0,
    }


def test_tail_by_class_reconciles_every_release_once(report):
    """AC1: the class split partitions the release population — no release is
    dropped or double-counted across classes."""
    accounting = report["release_cancel_accounting"]
    by_class = accounting["tail_by_interruption_class"]
    assert sum(entry["releases"] for entry in by_class.values()) == accounting["releases_total"]
    assert (
        sum(entry["tail"]["tokens_evaluated_after_cancel"]["total"] for entry in by_class.values())
        == accounting["tokens_evaluated_after_cancel"]["total"]
    )
    assert (
        sum(entry["releases_without_explained_backend_stop"]["count"] for entry in by_class.values())
        == accounting["releases_without_explained_backend_stop"]["count"]
    )
