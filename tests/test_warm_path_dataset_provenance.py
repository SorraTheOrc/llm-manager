"""Provenance check for the committed warm-path dataset (LP-0MX1T8XTE008UVY6).

`docs/dev/prefill-deadline-residual-warm-path-2026-11-06.json` is the evidence
store behind the epic's AC4/AC5 no-regression rows. The 2026-11-28 audit found
that its `postchange_full` entry declared the window
`2026-10-30 16:35:14 → 2026-11-06 14:15:56` — 165.678 h **ending at the
2026-11-06T14:15:56Z restart**, i.e. entirely pre-change — under a post-change
label. A label is the only thing that tells a reader which side of the change a
number belongs to, so the dataset is checked here rather than trusted.

Contract pinned by these tests:

* every window's ``label`` equals the key its entry is stored under;
* ``window.hours`` agrees with ``window.since``/``window.until``;
* an entry labelled ``postchange*`` starts at or after the restart boundary, and
  one labelled ``prechange*`` ends at or before it;
* a window that spans the boundary is marked as such instead of borrowing one
  side's label;
* the relabelled entry keeps its figures (the previous value stays visible) and
  carries a ``provenance.correction`` record naming its previous label, the
  reason and the work item.
"""

from __future__ import annotations

import json
import pathlib
from datetime import datetime

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "docs/dev/prefill-deadline-residual-warm-path-2026-11-06.json"

#: The controlled restart that separates pre-change from post-change time
#: (``Rotated previous proxy log aside: proxy.log.2026-11-06_141548``).
RESTART = datetime(2026, 11, 6, 14, 15, 56)

CORRECTION_WORK_ITEM = "LP-0MX1T8XTE008UVY6"


@pytest.fixture(name="dataset", scope="module")
def _dataset() -> dict:
    return json.loads(DATASET.read_text(encoding="utf-8"))


def _bounds(entry: dict) -> tuple[datetime, datetime]:
    window = entry["window"]
    since = datetime.strptime(window["since"], "%Y-%m-%d %H:%M:%S")
    until = datetime.strptime(window["until"], "%Y-%m-%d %H:%M:%S")
    return since, until


def test_every_label_matches_its_window_and_its_declared_hours(dataset):
    windows = dataset["windows"]
    assert windows, "the dataset must carry at least one window"
    for key, entry in windows.items():
        since, until = _bounds(entry)
        assert since < until, f"{key}: since must precede until"
        hours = (until - since).total_seconds() / 3600.0
        assert entry["window"]["hours"] == pytest.approx(hours, abs=0.01), (
            f"{key}: window.hours does not agree with its own since/until"
        )
        assert entry["label"] == key, (
            f"{key}: the entry's label {entry['label']!r} does not match its key"
        )


def test_change_side_labels_agree_with_the_restart_boundary(dataset):
    for key, entry in dataset["windows"].items():
        since, until = _bounds(entry)
        if key.startswith("postchange"):
            assert since >= RESTART, (
                f"{key} is labelled post-change but starts {since} before the "
                f"{RESTART} restart"
            )
        elif key.startswith("prechange"):
            assert until <= RESTART, (
                f"{key} is labelled pre-change but ends {until} after the "
                f"{RESTART} restart"
            )


def test_a_window_spanning_the_restart_says_so(dataset):
    for key, entry in dataset["windows"].items():
        since, until = _bounds(entry)
        if since < RESTART < until:
            assert entry["window"].get("crosses_restart") is True, (
                f"{key} spans the restart boundary and must declare "
                f"window.crosses_restart=true instead of borrowing a side's label"
            )


def test_relabelled_entry_keeps_its_figures_and_records_the_correction(dataset):
    provenance = dataset["provenance"]
    correction = provenance["correction"]
    assert correction["previous_label"] == "postchange_full"
    assert correction["work_item"] == CORRECTION_WORK_ITEM
    assert "postchange_full" not in dataset["windows"], (
        "the mislabelled key must be gone, not duplicated beside the corrected one"
    )
    assert correction["window"].startswith("2026-10-30 16:35:14")
    # The figures produced by that run stay visible under the corrected label.
    corrected = dataset["windows"]["prechange_week"]
    assert corrected["window"]["since"] == "2026-10-30 16:35:14"
    assert corrected["window"]["until"] == "2026-11-06 14:15:56"
    assert corrected["local_completions"]["per_hour"] == pytest.approx(62.585)
    assert corrected["large_warm"]["service_ms"]["p90"] == pytest.approx(45066.3)


# ---------------------------------------------------------------------------
# AC4 — the producer's AC4 basis decision is recorded as decided, not pending
# ---------------------------------------------------------------------------

POSTCHANGE_DOC = REPO_ROOT / "docs/dev/prefill-deadline-residual-postchange.md"
P90_FOLLOW_UP = "LP-0MX1UEHSH00163KH"


def test_ac4_basis_decision_is_recorded_as_decided():
    """LP-0MX1XNDSW002GOGB: the record must state the producer's decision (option
    A: load-normalised assessment, absolute p90 a known trade-off), so an audit
    reads a verdict rather than a proposal waiting on someone."""
    text = POSTCHANGE_DOC.read_text(encoding="utf-8")
    assert "Producer decision (2026-11-29, option A)" in text
    assert "load-normalised" in text
    assert "known, attributed trade-off" in text
    assert P90_FOLLOW_UP in text
    # No stale "still waiting" wording: the decision is no longer outstanding.
    assert "proposed AC4 amendment" not in text
    assert "producer's\ncall, not this document's" not in text
    assert "Producer decision requested" not in text


def test_ac4_summary_row_states_the_decided_verdict():
    """The result-at-a-glance row must agree with §6.1 and keep both windows."""
    text = POSTCHANGE_DOC.read_text(encoding="utf-8")
    row = [line for line in text.splitlines() if line.startswith("| warm-path / throughput (AC5) |")]
    assert len(row) == 1
    assert "**met** on the load-normalised basis" in row[0]
    assert "27 819.5" in row[0] and "38 863.0" in row[0]
    assert P90_FOLLOW_UP in row[0]
