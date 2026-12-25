"""Why remote? Deliberate, lost-local, capacity — or actually served.

LP-0MXMGBC3Q004XEGX. The same reason means opposite things by preference, and a
request served locally is not a remote resolution at all. Both distinctions are
pinned here because getting either wrong inverts the report.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "explain_remote_routing.py"

SINCE = dt.datetime(2026, 12, 13, 17, 0, 0)
UNTIL = dt.datetime(2026, 12, 13, 18, 0, 0)


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("remote_routing", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _line(minute, preference, outcome, reason, session="s1"):
    return (
        f"2026-12-13 17:{minute:02d}:00,000 - INFO - local_preference_resolved "
        f"preference={preference} outcome={outcome} reason={reason} session={session} "
        f"model=Qwen\n"
    )


def _run(tmp_path, lines):
    (tmp_path / "proxy.log").write_text("".join(lines), encoding="utf-8")
    return _module().collect(tmp_path, SINCE, UNTIL)


def test_the_same_reason_lands_in_different_buckets(tmp_path):
    """`resident_prefix_insufficient` is deliberate for one caller, lost for another."""
    result = _run(tmp_path, [
        _line(1, "remote-ok", "remote", "resident_prefix_insufficient"),
        _line(2, "local-preferred", "remote", "resident_prefix_insufficient"),
    ])
    buckets = {r["preference"]: r["bucket"] for r in result["rows"]}

    assert buckets["remote-ok"] == "deliberate"
    assert buckets["local-preferred"] == "lost_local"


def test_a_locally_served_request_is_not_a_remote_resolution(tmp_path):
    """`local-preferred … local` must be `served`, not a lost opportunity."""
    result = _run(tmp_path, [_line(1, "local-preferred", "local", "none")])

    assert result["rows"][0]["bucket"] == "served"
    assert result["buckets"].get("lost_local") is None


def test_capacity_reasons_are_capacity_whatever_the_preference(tmp_path):
    result = _run(tmp_path, [
        _line(1, "local-preferred", "remote", "local_admission_guard"),
        _line(2, "remote-ok", "remote", "local_concurrency_limit"),
    ])

    assert result["buckets"]["capacity"] == 2


def test_a_prompt_that_cannot_fit_is_deliberate(tmp_path):
    result = _run(tmp_path, [_line(1, "local-preferred", "remote", "context_too_large")])

    assert result["rows"][0]["bucket"] == "deliberate"


def test_sessions_are_counted_per_row(tmp_path):
    result = _run(tmp_path, [
        _line(1, "local-preferred", "remote", "resident_prefix_insufficient", "a"),
        _line(2, "local-preferred", "remote", "resident_prefix_insufficient", "a"),
        _line(3, "local-preferred", "remote", "resident_prefix_insufficient", "b"),
    ])

    assert result["rows"][0]["count"] == 3
    assert result["rows"][0]["sessions"] == 2


def test_the_verdict_names_the_largest_lost_local_cause(tmp_path):
    result = _run(tmp_path, [
        _line(1, "local-preferred", "remote", "resident_prefix_insufficient"),
        _line(2, "local-preferred", "remote", "resident_prefix_insufficient"),
        _line(3, "local-preferred", "remote", "local_admission_guard"),
    ])
    sentence = _module().verdict(result)

    assert "Largest lost-local cause" in sentence
    assert "resident_prefix_insufficient" in sentence


def test_json_carries_prior_window(tmp_path):
    """`--compare` shape: the prior window is a full result, not a diff."""
    result = _run(tmp_path, [_line(1, "remote-ok", "remote", "resident_prefix_insufficient")])
    assert result["resolutions"] == 1
    assert _module().verdict(result)


def test_a_promoted_resolution_that_ended_remote_is_lost_local():
    """AC2: any `promoted` resolution that ended remote belongs to lost-local."""
    mod = _module()
    assert mod.classify("promoted", "remote", "resident_prefix_insufficient") == mod.LOST_LOCAL
    assert mod.classify("promoted", "remote", "unknown") == mod.LOST_LOCAL
    # Served locally still wins: not a remote resolution at all.
    assert mod.classify("promoted", "local", "resident_prefix_insufficient") == mod.SERVED
