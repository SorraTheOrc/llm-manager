#!/usr/bin/env python3
"""Tests for scripts/idle_gate_hazard_analysis.py (WL-0MXNNWDFW002O56G).

Contract for the fixture-backed idle-gate hazard analyser specified by the
sibling implementation slice WL-0MXNNWE9C005QDZO. The analyser reads synthetic
proxy-log fixtures only — no network access, no live proxy — and consumes the
shared discovery in ``scripts/lib/proxy_logs.py`` (both rotated naming schemes,
plain and ``.gz``, plus the live ``proxy.log``).

Definitions pinned here
-----------------------
* A **local turn** is delimited by a local ``Stream started: provider=local
  ... session=S`` line and the session's next ``Stream finished: ... session=S
  provider=local`` line. ``dispatch_first_byte_ms``, ``local_dispatch_outcome``
  and ``status_request`` lines are tolerated but never open or close a turn.
* A **return** is a local ``Stream finished`` for session S paired with the
  next local ``Stream started`` for the same S inside the window; the **return
  gap** is the elapsed seconds between the two. Sessions with at least one
  return are the **returning sessions**.
* The window ``[--start, --end)`` is inclusive at the start and exclusive at
  the end: a line stamped exactly at ``--start`` is in the window, one stamped
  exactly at ``--end`` is not.
* **still-quiet share at threshold T**: of all returns, the share whose gap is
  strictly greater than T seconds (at T the session has not returned yet). A
  gap exactly equal to T is *not* still quiet.
* **mid-task share at threshold T**: of the returns still quiet at T, the
  share where the owner is still mid-task — the returning turn is followed by
  at least one further local turn for the same session (a later local
  ``Stream started`` after the returning turn).
* **pool quiet-window share >= T**: the proxy pool is quiet when no local
  stream is active; a pool quiet window begins when the last active local
  stream finishes and ends at the next local ``Stream started`` (or at
  ``--end`` for the trailing window). Leading quiet before the first local
  start is not a window. The share is the count of pool quiet windows with
  duration >= T (inclusive) over all pool quiet windows.

JSON schema (``--json``)
------------------------
``{"window": {"start": ..., "end": ...},
   "thresholds_s": [...],
   "totals": {"returns": N, "returning_sessions": N,
              "pool_quiet_windows": N},
   "hazard": [{"threshold_s": T,
               "still_quiet_count": N, "still_quiet_share_pct": float,
               "mid_task_count": N, "mid_task_share_pct": float,
               "pool_quiet_windows_ge": N,
               "pool_quiet_window_share_pct": float}, ...]}``

Percentages are rounded to two decimals; a zero denominator yields 0.0.

Red-first convention
--------------------
This child is the test-first slice: the implementation lands in
WL-0MXNNWE9C005QDZO. Until that script exists each case is guarded with an
imperative ``pytest.xfail`` naming that child so the suite stays green (the
repository's established red-first convention); once the script lands the
guards disappear and the assertions run for real.
"""

import gzip
import json
import os
import subprocess
import sys

import pytest

SCRIPT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "scripts", "idle_gate_hazard_analysis.py")
)
IMPLEMENTATION_ITEM = "WL-0MXNNWE9C005QDZO"
DEFAULT_THRESHOLDS = [30, 45, 60, 90, 180]

DATE = "2026-05-01"
WINDOW_START = "2026-05-01 10:00:00"
WINDOW_END = "2026-05-01 10:10:00"


def _require_impl():
    """Red-first guard: xfail (single named reason) until the analyser lands."""
    if not os.path.exists(SCRIPT):
        pytest.xfail(
            "scripts/idle_gate_hazard_analysis.py not implemented yet "
            f"({IMPLEMENTATION_ITEM})"
        )


def _run(args, tmp_path):
    env = dict(os.environ)
    return subprocess.run(
        [sys.executable, SCRIPT] + args,
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )


# ---------------------------------------------------------------------------
# Synthetic proxy.log line builders (real log shapes)
# ---------------------------------------------------------------------------


def _line(hms, message):
    return f"{DATE} {hms},000 - INFO - {message}"


def _stream_started(hms, session):
    return _line(
        hms,
        f"Stream started: provider=local model=Qwen session={session} request=hello",
    )


def _stream_finished(hms, session, reason="stop"):
    return _line(
        hms,
        f"Stream finished: reason={reason} tokens=10/5/15 "
        f"session={session} provider=local model=Qwen",
    )


def _dispatch_outcome(hms, session, index):
    return _line(
        hms,
        f"local_dispatch_outcome session={session} prompt_fp=fp{session}{index} "
        "outcome=local_accepted endpoint=local",
    )


def _first_byte(hms, session):
    return _line(
        hms,
        "dispatch_first_byte_ms=800.0 dispatch_to_first_byte_ms=799.0 "
        f"cache_state=warm cached_ratio=0.5 queue_wait_ms=1.0 session={session} model=Qwen",
    )


def _status_request(hms, idle_seconds):
    return _line(
        hms,
        f"status_request local_idle_seconds={idle_seconds} total_slots=2 "
        "available_slots=2 local_active_query=false",
    )


def _add_second(total, seconds):
    hours, minutes, secs = (int(part) for part in total.split(":"))
    secs += seconds
    minutes += secs // 60
    secs %= 60
    hours += minutes // 60
    minutes %= 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _turn_lines(session, start, finish, index):
    """Realistic turn: outcome + stream start, first-byte line, stream finish."""
    return [
        (start, _dispatch_outcome(start, session, index)),
        (start, _stream_started(start, session)),
        (_add_second(start, 1), _first_byte(_add_second(start, 1), session)),
        (finish, _stream_finished(finish, session)),
    ]


# ---------------------------------------------------------------------------
# Canonical corpus: exact-arithmetic hazard table for all thresholds
# ---------------------------------------------------------------------------
# Turns (start -> finish), one active turn at a time:
#   A 10:00:00-10:00:10   B 10:00:20-10:00:30   A 10:00:50-10:01:00
#   B 10:01:20-10:01:30   A 10:02:00-10:02:10   C 10:02:40-10:02:50
#   A 10:04:00-10:04:10   B 10:05:00-10:05:10   A 10:06:00-10:06:10
#   C 10:07:00-10:07:10   D 10:08:00-10:08:10   C 10:09:00-10:09:10
#
# Returns (finish -> next start for the same session):
#   A: 40, 60, 110, 110   B: 50, 210   C: 250, 110   -> 8 returns, 3 sessions
# Sorted gaps: 40, 50, 60, 110, 110, 110, 210, 250
# Mid-task (returning turn has a further local turn): A 40/60/110(first),
#   B 50, C 250 -> 5 of 8.
#
# Pool quiet windows (last finish -> next start; trailing to --end = 10:10:00):
#   10, 20, 20, 30, 30, 70, 50, 50, 50, 50, 50, 50 -> 12 windows
MAIN_TURNS = [
    ("A", "10:00:00", "10:00:10"),
    ("B", "10:00:20", "10:00:30"),
    ("A", "10:00:50", "10:01:00"),
    ("B", "10:01:20", "10:01:30"),
    ("A", "10:02:00", "10:02:10"),
    ("C", "10:02:40", "10:02:50"),
    ("A", "10:04:00", "10:04:10"),
    ("B", "10:05:00", "10:05:10"),
    ("A", "10:06:00", "10:06:10"),
    ("C", "10:07:00", "10:07:10"),
    ("D", "10:08:00", "10:08:10"),
    ("C", "10:09:00", "10:09:10"),
]

MAIN_EXPECTED = {
    30: {
        "still_quiet_count": 8,
        "still_quiet_share_pct": 100.0,
        "mid_task_count": 5,
        "mid_task_share_pct": 62.5,
        "pool_quiet_windows_ge": 9,
        "pool_quiet_window_share_pct": 75.0,
    },
    45: {
        "still_quiet_count": 7,
        "still_quiet_share_pct": 87.5,
        "mid_task_count": 4,
        "mid_task_share_pct": 57.14,
        "pool_quiet_windows_ge": 7,
        "pool_quiet_window_share_pct": 58.33,
    },
    60: {
        "still_quiet_count": 5,
        "still_quiet_share_pct": 62.5,
        "mid_task_count": 2,
        "mid_task_share_pct": 40.0,
        "pool_quiet_windows_ge": 1,
        "pool_quiet_window_share_pct": 8.33,
    },
    90: {
        "still_quiet_count": 5,
        "still_quiet_share_pct": 62.5,
        "mid_task_count": 2,
        "mid_task_share_pct": 40.0,
        "pool_quiet_windows_ge": 0,
        "pool_quiet_window_share_pct": 0.0,
    },
    180: {
        "still_quiet_count": 2,
        "still_quiet_share_pct": 25.0,
        "mid_task_count": 1,
        "mid_task_share_pct": 50.0,
        "pool_quiet_windows_ge": 0,
        "pool_quiet_window_share_pct": 0.0,
    },
}


def _sorted_main_lines():
    entries = []
    for index, (session, start, finish) in enumerate(MAIN_TURNS):
        entries.extend(_turn_lines(session, start, finish, index))
    # status_request snapshots between turns must be tolerated as-is
    entries.append(("10:00:15", _status_request("10:00:15", 5.0)))
    entries.append(("10:03:00", _status_request("10:03:00", 10.0)))
    entries.append(("10:04:30", _status_request("10:04:30", 20.0)))
    entries.sort(key=lambda item: item[0])
    return [line for _, line in entries]


def _by_threshold(payload):
    return {row["threshold_s"]: row for row in payload["hazard"]}


def test_hazard_metrics_exact(tmp_path):
    """All three shares for the 30/45/60/90/180 s thresholds, exact arithmetic."""
    _require_impl()
    (tmp_path / "proxy.log").write_text(
        "\n".join(_sorted_main_lines()) + "\n", encoding="utf-8"
    )
    proc = _run(
        [
            "--log-dir",
            str(tmp_path),
            "--start",
            WINDOW_START,
            "--end",
            WINDOW_END,
            "--json",
        ],
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)

    assert payload["thresholds_s"] == DEFAULT_THRESHOLDS
    assert payload["totals"] == {
        "returns": 8,
        "returning_sessions": 3,
        "pool_quiet_windows": 12,
    }

    rows = _by_threshold(payload)
    assert sorted(rows) == DEFAULT_THRESHOLDS
    for threshold, expected in MAIN_EXPECTED.items():
        row = rows[threshold]
        assert row["threshold_s"] == threshold
        for key, value in expected.items():
            assert row[key] == value, f"threshold {threshold}.{key}"


def test_window_boundaries_inclusive_start_exclusive_end(tmp_path):
    """Lines at --start are included; lines at --end are excluded."""
    _require_impl()
    entries = []
    # W starts before the window but finishes exactly at --start (included),
    # then returns inside the window: a 20 s return gap.
    entries.append(("09:59:50", _stream_started("09:59:50", "W")))
    entries.append(("10:00:00", _stream_finished("10:00:00", "W")))
    entries.append(("10:00:20", _stream_started("10:00:20", "W")))
    entries.append(("10:00:30", _stream_finished("10:00:30", "W")))
    # X returns inside the window with a 40 s gap (not mid-task).
    entries.append(("10:00:40", _stream_started("10:00:40", "X")))
    entries.append(("10:00:50", _stream_finished("10:00:50", "X")))
    entries.append(("10:01:30", _stream_started("10:01:30", "X")))
    entries.append(("10:01:40", _stream_finished("10:01:40", "X")))
    # Z's finish is before --start, so its 10:05:00 start is not a return.
    entries.append(("09:59:00", _stream_started("09:59:00", "Z")))
    entries.append(("09:59:10", _stream_finished("09:59:10", "Z")))
    entries.append(("10:05:00", _stream_started("10:05:00", "Z")))
    entries.append(("10:05:10", _stream_finished("10:05:10", "Z")))
    # Y's return starts exactly at --end (excluded): no return for Y.
    entries.append(("10:29:40", _stream_started("10:29:40", "Y")))
    entries.append(("10:29:50", _stream_finished("10:29:50", "Y")))
    entries.append(("10:30:00", _stream_started("10:30:00", "Y")))
    entries.append(("10:30:10", _stream_finished("10:30:10", "Y")))
    entries.sort(key=lambda item: item[0])

    (tmp_path / "proxy.log").write_text(
        "\n".join(line for _, line in entries) + "\n", encoding="utf-8"
    )
    proc = _run(
        [
            "--log-dir",
            str(tmp_path),
            "--start",
            "2026-05-01 10:00:00",
            "--end",
            "2026-05-01 10:30:00",
            "--thresholds",
            "30,45",
            "--json",
        ],
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)

    # Only W (20 s) and X (40 s) return; W's finish at --start is included.
    assert payload["totals"]["returns"] == 2
    assert payload["totals"]["returning_sessions"] == 2
    rows = _by_threshold(payload)
    # At 30 s only the 40 s gap is still quiet (strict > T); at 45 s none.
    assert rows[30]["still_quiet_count"] == 1
    assert rows[30]["still_quiet_share_pct"] == 50.0
    assert rows[45]["still_quiet_count"] == 0
    assert rows[45]["still_quiet_share_pct"] == 0.0
    # Neither returned turn has a further local turn: 0 mid-task.
    assert rows[30]["mid_task_count"] == 0
    assert rows[30]["mid_task_share_pct"] == 0.0


def test_gzip_and_rotated_segment_discovery(tmp_path):
    """Both rotated naming schemes, plain and .gz, plus live proxy.log."""
    _require_impl()
    lines = _sorted_main_lines()

    # Deliberately split so file-name order is not chronological: the live
    # proxy.log sorts first but holds the latest lines, forcing timestamp sort.
    chunk_size = (len(lines) + 4) // 5
    chunks = [lines[i : i + chunk_size] for i in range(0, len(lines), chunk_size)]
    assert len(chunks) == 5

    (tmp_path / "proxy.log").write_text("\n".join(chunks[0]) + "\n", encoding="utf-8")
    with gzip.open(tmp_path / "proxy.log-2026-05-01_10.gz", "wt", encoding="utf-8") as fh:
        fh.write("\n".join(chunks[1]) + "\n")
    (tmp_path / "proxy.log-2026-05-01_11").write_text(
        "\n".join(chunks[2]) + "\n", encoding="utf-8"
    )
    (tmp_path / "proxy.log.2026-05-01_10").write_text(
        "\n".join(chunks[3]) + "\n", encoding="utf-8"
    )
    with gzip.open(tmp_path / "proxy.log.2026-05-01_11.gz", "wt", encoding="utf-8") as fh:
        fh.write("\n".join(chunks[4]) + "\n")

    # Decoys that discovery must ignore: a non-proxy file, a directory whose
    # name matches a prefix, and a compressed non-proxy log.
    decoy_turns = "\n".join(
        line
        for _, line in _turn_lines("DECOY", "10:00:05", "10:00:07", 99)
    )
    (tmp_path / "llama-server.log").write_text(decoy_turns + "\n", encoding="utf-8")
    (tmp_path / "proxy.log.d").mkdir()
    (tmp_path / "proxy.log.d" / "proxy.log").write_text(
        decoy_turns + "\n", encoding="utf-8"
    )
    with gzip.open(tmp_path / "llama-server.log-2026-05-01.gz", "wt", encoding="utf-8") as fh:
        fh.write(decoy_turns + "\n")

    proc = _run(
        [
            "--log-dir",
            str(tmp_path),
            "--start",
            WINDOW_START,
            "--end",
            WINDOW_END,
            "--json",
        ],
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)

    assert payload["totals"] == {
        "returns": 8,
        "returning_sessions": 3,
        "pool_quiet_windows": 12,
    }
    rows = _by_threshold(payload)
    for threshold, expected in MAIN_EXPECTED.items():
        for key, value in expected.items():
            assert rows[threshold][key] == value, f"threshold {threshold}.{key}"


def test_pool_quiet_window_is_pool_level(tmp_path):
    """Overlapping local streams keep the pool busy; only zero-active gaps count."""
    _require_impl()
    entries = []
    # P is active 10:00:00-10:00:20 while Q runs 10:00:10-10:00:30: P's finish
    # does NOT open a pool quiet window because Q is still active.
    entries.extend(_turn_lines("P", "10:00:00", "10:00:20", 0))
    entries.extend(_turn_lines("Q", "10:00:10", "10:00:30", 1))
    # Quiet window 10:00:30 -> 10:00:40 (10 s), then P's second turn.
    entries.extend(_turn_lines("P", "10:00:40", "10:00:50", 2))
    # Trailing quiet window 10:00:50 -> --end 10:01:00 (10 s).
    entries.sort(key=lambda item: item[0])

    (tmp_path / "proxy.log").write_text(
        "\n".join(line for _, line in entries) + "\n", encoding="utf-8"
    )
    proc = _run(
        [
            "--log-dir",
            str(tmp_path),
            "--start",
            "2026-05-01 10:00:00",
            "--end",
            "2026-05-01 10:01:00",
            "--thresholds",
            "15",
            "--json",
        ],
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)

    assert payload["thresholds_s"] == [15]
    # P returns after 20 s (still quiet at 15 s, but not mid-task); Q never does.
    assert payload["totals"]["returns"] == 1
    assert payload["totals"]["returning_sessions"] == 1
    # Two 10 s pool quiet windows — not the 20 s pseudo-window ending at P's
    # finish while Q was still active.
    assert payload["totals"]["pool_quiet_windows"] == 2
    row = _by_threshold(payload)[15]
    assert row["still_quiet_count"] == 1
    assert row["still_quiet_share_pct"] == 100.0
    assert row["mid_task_count"] == 0
    assert row["pool_quiet_windows_ge"] == 0
    assert row["pool_quiet_window_share_pct"] == 0.0


def test_markdown_output(tmp_path):
    """Default (non-JSON) output renders the hazard table for the report."""
    _require_impl()
    (tmp_path / "proxy.log").write_text(
        "\n".join(_sorted_main_lines()) + "\n", encoding="utf-8"
    )
    proc = _run(
        [
            "--log-dir",
            str(tmp_path),
            "--start",
            WINDOW_START,
            "--end",
            WINDOW_END,
        ],
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    text = proc.stdout
    assert "Threshold (s)" in text
    assert "Still quiet (%)" in text
    assert "Mid-task (%)" in text
    assert "Pool quiet" in text
    assert "| 30 |" in text
    assert "| 180 |" in text
    assert "%" in text


def test_invalid_window_rejected(tmp_path):
    """A malformed --start/--end is an input error (exit 2), not a traceback."""
    _require_impl()
    (tmp_path / "proxy.log").write_text(
        _stream_started("10:00:00", "A") + "\n", encoding="utf-8"
    )
    proc = _run(
        [
            "--log-dir",
            str(tmp_path),
            "--start",
            "not-a-timestamp",
            "--end",
            WINDOW_END,
        ],
        tmp_path,
    )
    assert proc.returncode == 2
