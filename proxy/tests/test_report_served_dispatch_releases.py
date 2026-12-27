"""Contract tests for the served-vs-prefill release split (LP-0MXKAD9MS0001MOM AC5).

The work item needs a *committed, re-runnable* way to re-derive the claim that
started it: on 2026-12-12 every abortable local dispatch in the window was
released **after** it had served its first byte, i.e. the runaway-ETA cut was
pricing a prefill that had already finished. The eviction line cannot show
that, so ``proxy/scripts/report_served_dispatch_releases.py`` joins
``lease_released`` to the session's current local turn and its first byte.

The fixture below is a hand-built slice of the incident plus the two shapes a
naive join gets wrong:

* **turn rollover** — a first byte belongs to the turn it was served for, so a
  fresh ``Stream started`` must clear it (otherwise every later release in the
  session looks served);
* **unserved control** — a release with no first byte in the current turn must
  stay in the prefill class, so the report cannot report 100 % served by
  construction.
"""

from __future__ import annotations

import gzip
import importlib
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def report_mod():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    return importlib.import_module("report_served_dispatch_releases")


_SERVED_TURN = [
    # The incident: admitted warm, first byte at 480 ms, released 14.4 s later
    # while decoding (stalled_for_s=0.0 — progress was fresh).
    "2026-12-12 10:08:13,682 - INFO - Stream started: provider=local model=Qwen "
    "session=sess-served request=[...] turn=a3c8eb08",
    "2026-12-12 10:08:13,683 - INFO - dispatch_first_byte_ms=480.8 "
    "dispatch_to_first_byte_ms=480.3 queue_wait_ms=0.5 session=sess-served "
    "model=Qwen turn=a3c8eb08",
    "2026-12-12 10:08:27,574 - WARNING - lease_released session=sess-served "
    "reason=prefill_eta_exceeded endpoint=http://localhost:8080 elapsed_s=14.4 "
    "stalled_for_s=0.0",
    "2026-12-12 10:08:27,576 - WARNING - Stream error: session=sess-served "
    "provider=local model=Qwen error=ReadError turn=a3c8eb08",
]

_ROLLOVER_TURN = [
    # Turn 1 is served, then the session starts turn 2 and is released having
    # served nothing: the stale first byte must not leak across the boundary.
    "2026-12-12 10:09:00,000 - INFO - Stream started: provider=local model=Qwen "
    "session=sess-roll request=[...] turn=turn1",
    "2026-12-12 10:09:01,000 - INFO - dispatch_first_byte_ms=900.0 session=sess-roll "
    "model=Qwen turn=turn1",
    "2026-12-12 10:09:30,000 - INFO - Stream started: provider=local model=Qwen "
    "session=sess-roll request=[...] turn=turn2",
    "2026-12-12 10:09:41,000 - WARNING - lease_released session=sess-roll "
    "reason=prefill_eta_exceeded endpoint=default elapsed_s=11.0 stalled_for_s=0.0",
]

_DECODE_STALL_TURN = [
    # Post-fix shape: a served dispatch released by the decode clock. Served,
    # but outside the prefill family, so it must not be counted as a defect.
    "2026-12-12 10:10:00,000 - INFO - Stream started: provider=local model=Qwen "
    "session=sess-stall request=[...] turn=deadb33f",
    "2026-12-12 10:10:00,400 - INFO - dispatch_first_byte_ms=400.0 session=sess-stall "
    "model=Qwen turn=deadb33f",
    "2026-12-12 10:13:00,400 - WARNING - lease_released session=sess-stall "
    "reason=decode_stalled endpoint=default elapsed_s=180.4 stalled_for_s=180.0",
    "2026-12-12 10:13:00,500 - WARNING - Stream error: session=sess-stall "
    "provider=local model=Qwen error=ReadError turn=deadb33f",
]

_POST_FINISH_TURN = [
    # Measured 2026-12-27: turn finished, then a *new* dispatch on the same
    # session (no new Stream started logged yet) was released
    # prefill_eta_exceeded with elapsed_s=10.5 while the previous turn's first
    # byte was 25.8 s earlier. It must count as unserved, not as a served
    # prefill-family defect.
    "2026-12-27 02:35:13,453 - INFO - Stream started: provider=local model=Qwen "
    "session=sess-fin request=[...] turn=09bec3f3",
    "2026-12-27 02:35:14,400 - INFO - dispatch_first_byte_ms=912.5 "
    "session=sess-fin model=Qwen turn=09bec3f3",
    "2026-12-27 02:35:29,253 - INFO - Stream finished: reason=tool_calls "
    "session=sess-fin provider=local model=Qwen request=[...] turn=09bec3f3",
    "2026-12-27 02:35:40,200 - WARNING - lease_released session=sess-fin "
    "reason=prefill_eta_exceeded endpoint=default elapsed_s=10.5 stalled_for_s=10.5",
]

#: An audit-tier lease event shares the ``lease_released`` suffix but is a
#: different lease entirely (``audit_lease_released``); it must never be
#: counted as a dispatch release.
_AUDIT_LEASE = [
    "2026-12-12 10:14:27,912 - INFO - audit_lease_released "
    "lease_id=abc123 session=audit-AH-0MXCHFD8W008IS7A-lease-a5e89f48 "
    "audit_tier=True client_ip=192.168.0.191 live=0",
]

_LOG = "\n".join(
    _SERVED_TURN + _ROLLOVER_TURN + _DECODE_STALL_TURN + _AUDIT_LEASE
) + "\n"


def _write(tmp_path: Path, text: str = _LOG) -> Path:
    path = tmp_path / "proxy.log"
    path.write_text(text)
    return path


def test_served_release_is_split_from_the_prefill_class(report_mod, tmp_path):
    report = report_mod.analyse([str(_write(tmp_path))])

    releases = report["lease_releases"]
    assert releases["total"] == 3
    assert releases["by_reason"] == {
        "prefill_eta_exceeded": 2,
        "decode_stalled": 1,
    }

    served = releases["served"]
    assert served["total"] == 2, "the incident turn and the decode stall were served"
    assert served["by_reason"] == {"prefill_eta_exceeded": 1, "decode_stalled": 1}
    assert served["prefill_family"] == 1, (
        "exactly one served release sits in the prefill family — the defect"
    )

    event = next(
        e for e in releases["events"] if e["session"] == "sess-served"
    )
    assert event["turn"] == "a3c8eb08"
    assert event["first_byte_before_release_s"] == pytest.approx(13.891, abs=0.01)
    assert event["elapsed_s"] == pytest.approx(14.4)
    assert event["stalled_for_s"] == pytest.approx(0.0)


def test_turn_rollover_does_not_inherit_a_stale_first_byte(report_mod, tmp_path):
    report = report_mod.analyse([str(_write(tmp_path))])

    served_sessions = {e["session"] for e in report["lease_releases"]["events"]}
    assert "sess-roll" not in served_sessions, (
        "a release after a new Stream started has not served that turn"
    )
    # ...and the unserved release is still counted, so the split is not
    # "served by construction".
    assert report["lease_releases"]["served"]["total"] < report["lease_releases"]["total"]


def test_stale_first_byte_from_an_earlier_dispatch_is_not_counted(report_mod, tmp_path):
    path = tmp_path / "fin.log"
    path.write_text("\n".join(_POST_FINISH_TURN) + "\n")
    report = report_mod.analyse([str(path)])
    releases = report["lease_releases"]
    assert releases["served"]["prefill_family"] == 0, (
        "a first byte 25.8 s before a release whose elapsed_s is 10.5 belongs to "
        "the earlier dispatch and must not count the release as served"
    )
    assert "sess-fin" not in {e["session"] for e in releases["events"]}

    # Same shape without elapsed_s on the release line (measured 2026-12-27:
    # prefill_queue_wait_exceeded 2,602.8 s after the finished turn's first
    # byte): the post-finish prefill-family rule still classifies it unserved.
    path2 = tmp_path / "fin2.log"
    path2.write_text(
        "\n".join(
            line.replace("reason=prefill_eta_exceeded endpoint=default elapsed_s=10.5 stalled_for_s=10.5",
                         "reason=prefill_queue_wait_exceeded endpoint=default")
            for line in _POST_FINISH_TURN
        ) + "\n"
    )
    releases2 = report_mod.analyse([str(path2)])["lease_releases"]
    assert releases2["served"]["prefill_family"] == 0
    assert "sess-fin" not in {e["session"] for e in releases2["events"]}

    # A ReadError stamped after the turn finished is likewise not served.
    path3 = tmp_path / "fin3.log"
    path3.write_text(
        "\n".join(_POST_FINISH_TURN + [
            "2026-12-27 02:35:40,500 - WARNING - Stream error: session=sess-fin "
            "provider=local model=Qwen error=ReadError turn=09bec3f3",
        ]) + "\n"
    )
    read_errors = report_mod.analyse([str(path3)])["read_errors"]
    assert read_errors["served"] == 0, (
        "a ReadError after Stream finished does not belong to that served turn"
    )


def test_audit_tier_lease_events_are_not_dispatch_releases(report_mod, tmp_path):
    """``audit_lease_released`` shares a suffix but is a different lease."""
    report = report_mod.analyse([str(_write(tmp_path))])

    assert report["lease_releases"]["total"] == 3, (
        "the audit-tier lease event inflated the dispatch-release count"
    )
    assert "unknown" not in report["lease_releases"]["by_reason"]


def test_read_errors_split_by_served_and_unserved(report_mod, tmp_path):
    report = report_mod.analyse([str(_write(tmp_path))])

    read_errors = report["read_errors"]
    assert read_errors["total"] == 2
    assert read_errors["served"] == 2  # the incident turn and the decode stall
    assert read_errors["unserved"] == 0


def test_gz_siblings_are_read_transparently(report_mod, tmp_path):
    path = tmp_path / "proxy.log.2026-12-12_04.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(_LOG)

    report = report_mod.analyse([str(path)])

    assert report["lease_releases"]["total"] == 3


def test_window_filter_is_applied_per_line(report_mod, tmp_path):
    """A rotated file holds data past its rotation time: filter lines, not files."""
    path = _write(tmp_path)
    since = report_mod._parse_stamp("2026-12-12 10:09:30")

    report = report_mod.analyse([str(path)], since=since)

    # Only the rollover release and the decode stall fall inside the window.
    assert report["lease_releases"]["total"] == 2
    assert "sess-served" not in {
        e["session"] for e in report["lease_releases"]["events"]
    }


def test_cli_renders_the_split(report_mod, tmp_path, capsys):
    path = _write(tmp_path)

    assert report_mod.main([str(path)]) == 0
    printed = capsys.readouterr().out
    assert "post-first-byte releases: 2" in printed
    assert "prefill-family: 1" in printed
    assert "sess-served" in printed

    assert report_mod.main([str(path), "--json"]) == 0
    assert '"prefill_family": 1' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# LP-0MXKM6FHG003LJK1 AC5 — same-turn session_evicted cascade block
# ---------------------------------------------------------------------------


def _cascade_line(ts: str, session: str, reason: str, extra: str = "") -> str:
    return (
        f"2026-12-12 {ts} - INFO - lease_released session={session} "
        f"reason={reason}{extra}"
    )


_CASCADE_LOG = "\n".join(
    [
        # A genuine same-turn cascade: abort release → eviction 2.1 s later.
        _cascade_line("10:40:00,000", "sess-cascade", "prefill_eta_exceeded"),
        _cascade_line("10:40:02,100", "sess-cascade", "session_evicted"),
        # Control: an eviction with no predecessor release.
        _cascade_line("10:41:00,000", "sess-alone", "session_evicted"),
        # Control: predecessor outside the 60 s window (120 s).
        _cascade_line("10:42:00,000", "sess-far", "prefill_eta_exceeded"),
        _cascade_line("10:44:00,000", "sess-far", "session_evicted"),
        # Control: the same request's invalidation release, turn-less legacy
        # format — not a retry cascade.
        _cascade_line("10:45:00,000", "sess-legacy-edit", "history_mismatch"),
        _cascade_line("10:45:00,001", "sess-legacy-edit", "session_evicted"),
        # Control: same-request invalidation with the SAME turn id — excluded.
        _cascade_line(
            "10:46:00,000", "sess-edit", "history_mismatch", " turn=turnA"
        ),
        _cascade_line(
            "10:46:00,001",
            "sess-edit",
            "session_evicted",
            " mismatch_class=history_mismatch turn=turnA",
        ),
        # A turn-aware cascade: abort on turnA, eviction on the retry turnB.
        _cascade_line("10:47:00,000", "sess-turn", "decode_stalled", " turn=turnA"),
        _cascade_line(
            "10:47:04,500", "sess-turn", "session_evicted", " turn=turnB"
        ),
        # Control: a normal turn-end release is not an abort predecessor.
        _cascade_line(
            "10:48:00,000", "sess-churn", "virtual_slot_turn_end"
        ),
        _cascade_line(
            "10:48:30,000", "sess-churn", "session_evicted"
        ),
        # Control: an inactive-lease idle sweep is normal churn too.
        _cascade_line("10:49:00,000", "sess-idle", "idle_timeout"),
        _cascade_line("10:49:05,000", "sess-idle", "session_evicted"),
    ]
) + "\n"


def _write_cascade(tmp_path: Path) -> Path:
    path = tmp_path / "cascade.log"
    path.write_text(_CASCADE_LOG)
    return path


def test_cascade_block_counts_same_turn_eviction_pairs(report_mod, tmp_path):
    report = report_mod.analyse([str(_write_cascade(tmp_path))])

    cascade = report["session_evicted_cascade"]
    assert cascade["window_seconds"] == 60.0
    assert cascade["session_evicted_releases"] == 8
    assert cascade["pairs"] == 2, cascade["events"]
    assert cascade["predecessor_reasons"] == {
        "prefill_eta_exceeded": 1,
        "decode_stalled": 1,
    }
    assert cascade["gap_s"]["p50"] == pytest.approx(2.1, abs=0.01)
    assert cascade["gap_s"]["max"] == pytest.approx(4.5, abs=0.01)
    assert cascade["sessions_affected"] == 2
    pair_sessions = {e["session"] for e in cascade["events"]}
    assert pair_sessions == {"sess-cascade", "sess-turn"}


def test_cascade_block_excludes_eviction_without_predecessor(report_mod, tmp_path):
    report = report_mod.analyse([str(_write_cascade(tmp_path))])

    pair_sessions = {
        e["session"] for e in report["session_evicted_cascade"]["events"]
    }
    assert "sess-alone" not in pair_sessions
    assert "sess-far" not in pair_sessions, "predecessor outside the 60 s window"
    assert "sess-legacy-edit" not in pair_sessions, (
        "same-request invalidation release is not a retry cascade"
    )
    assert "sess-edit" not in pair_sessions, (
        "same-turn invalidation pair is not a retry cascade"
    )
    assert "sess-churn" not in pair_sessions, (
        "a normal turn-end release is not an abort predecessor"
    )
    assert "sess-idle" not in pair_sessions, (
        "an idle lease sweep is not an abort predecessor"
    )


def test_cascade_block_is_rendered(report_mod, tmp_path, capsys):
    path = _write_cascade(tmp_path)

    assert report_mod.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "same-turn session_evicted cascades: 2 of 8 evictions" in out
    assert "predecessor reasons: decode_stalled=1, prefill_eta_exceeded=1" in out
    assert "sessions affected: 2" in out

    assert report_mod.main([str(path), "--json"]) == 0
    assert '"session_evicted_cascade"' in capsys.readouterr().out
