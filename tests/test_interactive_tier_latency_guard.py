#!/usr/bin/env python3
"""Tests for scripts/interactive_tier_latency_guard.py (AC4 guard).

The tool supplies the two figures the cheap-refusal conversion must not regress:
interactive-tier time-to-first-byte (``priority=high``, local only) and the
decode rate split into ``solo`` vs ``both-slots-generating`` turns. These tests
run it against synthetic proxy logs and pin the observable metric contract:

  * a decode turn is joined on ``(session, turn)`` and its rate is
    ``completion tokens / (finish - first-byte)``; a dispatch with no matching
    finish is not a decode turn;
  * ``solo`` vs ``both`` is decided by decode-interval overlap, so a turn
    overlapping another local decode is ``both`` and an isolated one is
    ``solo`` (the mix change cannot masquerade as a per-turn regression);
  * the interactive distribution is ``priority=high`` only, and excludes
    remote streams and ``tokens=missing`` lines;
  * window bounds are authoritative.
"""

import json
import os
import subprocess

SCRIPT = os.path.normpath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "scripts",
        "interactive_tier_latency_guard.py",
    )
)

# Turn A (high): first byte 14:00:00, finish 14:00:10, 90 completion -> 9 tok/s.
# Turn B (medium): first byte 14:00:05, finish 14:00:15, 50 completion -> 5 tok/s.
#   A and B decode intervals overlap => both are "both".
# Turn C (high): first byte 14:01:00, finish 14:01:10, 100 completion -> 10 tok/s.
#   Isolated => "solo".
# Turn D (low): dispatch only, no finish -> not a decode turn.
SYNTH = """\
2026-11-06 14:00:00,000 - INFO - dispatch_first_byte_ms=1000.0 dispatch_to_first_byte_ms=900.0 cache_state=warm cached_ratio=0.900 queue_wait_ms=100.0 session=A model=Qwen3 priority=high estimated_tokens=1000 turn=aaaaaaaa
2026-11-06 14:00:05,000 - INFO - dispatch_first_byte_ms=2000.0 dispatch_to_first_byte_ms=1800.0 cache_state=warm cached_ratio=0.900 queue_wait_ms=200.0 session=B model=Qwen3 priority=medium estimated_tokens=2000 turn=bbbbbbbb
2026-11-06 14:00:10,000 - INFO - Stream finished: reason=stop tokens=1000/90/1090 session=A provider=local model=Qwen3 request=[] turn=aaaaaaaa
2026-11-06 14:00:15,000 - INFO - Stream finished: reason=stop tokens=2000/50/2050 session=B provider=local model=Qwen3 request=[] turn=bbbbbbbb
2026-11-06 14:01:00,000 - INFO - dispatch_first_byte_ms=3000.0 dispatch_to_first_byte_ms=2990.0 cache_state=cold cached_ratio=0.000 queue_wait_ms=10.0 session=C model=Qwen3 priority=high estimated_tokens=3000 turn=cccccccc
2026-11-06 14:01:10,000 - INFO - Stream finished: reason=stop tokens=3000/100/3100 session=C provider=local model=Qwen3 request=[] turn=cccccccc
2026-11-06 14:02:00,000 - INFO - dispatch_first_byte_ms=4000.0 dispatch_to_first_byte_ms=3990.0 cache_state=warm cached_ratio=0.5 queue_wait_ms=10.0 session=D model=Qwen3 priority=low estimated_tokens=4000 turn=dddddddd
2026-11-06 14:03:00,000 - INFO - Stream finished: reason=tool_calls tokens=4000/60/4060 session=R provider=OpenCode Go 2 model=deepseek-v4.1-flash request=[{'type': 'text', 'text': 'provider=local is quoted'}] turn=eeeeeeee
2026-11-06 14:04:00,000 - INFO - Stream finished: reason=stop tokens=missing session=X provider=local model=Qwen3 request=[] turn=ffffffff
"""


def _write_logs(tmp_path, text=SYNTH, name="proxy.log"):
    log_dir = tmp_path / "logs"
    log_dir.mkdir(exist_ok=True)
    (log_dir / name).write_text(text, encoding="utf-8")
    return log_dir


def _run(log_dir, *extra):
    return subprocess.run(
        [
            "python3",
            SCRIPT,
            "--log-dir",
            str(log_dir),
            "--json",
            *extra,
        ],
        capture_output=True,
        text=True,
    )


def test_decode_solo_both_split(tmp_path):
    log_dir = _write_logs(tmp_path)
    proc = _run(log_dir, "--since", "2026-11-06 13:00:00", "--until", "2026-11-06 15:00:00")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)

    decode = data["decode"]
    # C is isolated -> solo; A and B overlap -> both.
    assert decode["solo"]["n"] == 1
    assert decode["solo"]["p50_rate"] == 10.0
    assert decode["both"]["n"] == 2
    # A rate 9.0, B rate 5.0 -> median of the two-turn group is 7.0.
    assert decode["both"]["p50_rate"] == 7.0
    # D dispatched but never finished -> not a decode turn.
    assert decode["total"]["n"] == 3


def test_interactive_first_byte_only_high_priority(tmp_path):
    log_dir = _write_logs(tmp_path)
    proc = _run(log_dir, "--since", "2026-11-06 13:00:00", "--until", "2026-11-06 15:00:00")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)

    interactive = data["first_byte_ms"]["interactive"]
    # A (1000 ms) and C (3000 ms) are priority=high; B is medium.
    assert interactive["n"] == 2
    assert interactive["p50"] == 2000.0
    # All local dispatches (A, B, C, D) are counted.
    assert data["first_byte_ms"]["all_local"]["n"] == 4
    assert data["by_priority"] == {"high": 2, "medium": 1, "low": 1}


def test_remote_and_missing_usage_excluded(tmp_path):
    log_dir = _write_logs(tmp_path)
    proc = _run(log_dir, "--since", "2026-11-06 13:00:00", "--until", "2026-11-06 15:00:00")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)

    # Remote "R" (quotes provider=local) and local "missing" X are not completions.
    assert data["decode"]["total"]["n"] == 3
    assert data["local_dispatches_joined"] == 3


def test_window_bounds_are_authoritative(tmp_path):
    log_dir = _write_logs(tmp_path)
    # Window admits A (dispatch 14:00:00, finish 14:00:10) and B's dispatch
    # (14:00:05), but not B's finish (14:00:15): B is a dispatch without a
    # completion, so only A is a decode turn.
    proc = _run(log_dir, "--since", "2026-11-06 13:59:00", "--until", "2026-11-06 14:00:11")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)

    assert data["local_dispatches"] == 2
    assert data["decode"]["total"]["n"] == 1
    assert data["decode"]["both"]["n"] == 0
    assert data["decode"]["solo"]["n"] == 1


def test_empty_window_returns_exit_2(tmp_path):
    log_dir = _write_logs(tmp_path)
    proc = _run(log_dir, "--since", "2026-11-06 12:00:00", "--until", "2026-11-06 12:30:00")
    assert proc.returncode == 2
    data = json.loads(proc.stdout)
    assert data["decode"]["total"]["n"] == 0
