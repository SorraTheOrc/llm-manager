"""Admit-source attribution and the admit-vs-served distinction.

LP-0MXKDLVCA008GFJ9. Two properties carry the item:

* attribution is **time ordered** (the confound that produced a false finding on
  2026-12-11), and
* an **admit count is not a serving count** — a decision repeats per request and
  does not guarantee a local dispatch, so the conversion rate is reported rather
  than assumed.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "attribute_admits_by_source.py"

SINCE = dt.datetime(2026, 12, 12, 6, 0, 0)
UNTIL = dt.datetime(2026, 12, 12, 7, 0, 0)


def _line(minute, second, body):
    return f"2026-12-12 06:{minute:02d}:{second:02d},000 - INFO - {body}\n"


def _admit(minute, second, session, source="session_slot"):
    return _line(
        minute, second,
        f"routing_resident_prefix decision=admit residency_source={source} "
        f"n_past_actual=none session={session}",
    )


def _dispatch(minute, second, session, ratio=0.0, basis="measured"):
    return _line(
        minute, second,
        f"dispatch_first_byte_ms=100.0 cached_ratio={ratio} cache_ratio_basis={basis} "
        f"session={session} model=Qwen",
    )


def _evict(minute, second, session):
    return _line(
        minute, second,
        f"lease_released session={session} reason=prefill_eta_exceeded elapsed_s=9",
    )


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("admits_by_source", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _run(tmp_path, lines):
    (tmp_path / "proxy.log").write_text("".join(lines), encoding="utf-8")
    return _module().collect(tmp_path, SINCE, UNTIL)


def test_admit_is_attributed_to_its_rung(tmp_path):
    result = _run(tmp_path, [_admit(1, 0, "s1"), _dispatch(1, 5, "s1", 0.9)])

    assert result["per_source"]["session_slot"]["admits"] == 1


def test_priced_dispatches_are_excluded_from_reuse(tmp_path):
    """Only `cache_ratio_basis=measured` is evidence."""
    result = _run(tmp_path, [
        _admit(1, 0, "s1"),
        _dispatch(1, 5, "s1", 0.9, basis="predicted"),
        _dispatch(1, 6, "s1", 0.2, basis="measured"),
    ])

    assert result["measured_dispatches"] == 1
    assert result["per_source"]["session_slot"]["reuse_p50"] == 0.2


def test_an_eviction_before_the_admit_is_not_attributed_to_it(tmp_path):
    """The 2026-12-11 confound: time ordering is load-bearing."""
    result = _run(tmp_path, [_evict(2, 0, "s1"), _admit(30, 0, "s1")])

    assert result["per_source"]["session_slot"]["evictions"] == 0
    assert result["per_source"]["no_admit"]["evictions"] == 1


def test_admit_counts_are_not_serving_counts(tmp_path):
    """One session admitted many times, dispatched once."""
    lines = [_admit(1, i, "s1") for i in range(5)]
    lines += [_dispatch(2, 0, "s1", 0.8), _admit(3, 0, "s2")]
    result = _run(tmp_path, lines)

    conv = result["conversion"]
    assert result["admits"] == 6
    assert conv["admit_sessions"] == 2
    assert conv["sessions_with_any_dispatch"] == 1
    assert conv["admit_session_dispatch_rate"] == 0.5


def test_verdict_refuses_to_compare_on_a_thin_sample(tmp_path):
    result = _run(tmp_path, [_admit(1, 0, "s1"), _dispatch(1, 5, "s1", 0.9)])
    line = _module().verdict(result)

    assert "Undecidable" in line
    assert "not a serving count" in line


def test_markdown_reports_the_conversion(tmp_path):
    result = _run(tmp_path, [_admit(1, 0, "s1"), _dispatch(1, 5, "s1", 0.9)])
    text = _module().render_markdown(result)

    assert "Admit ≠ served" in text
    assert "cache_ratio_basis=measured" in text
