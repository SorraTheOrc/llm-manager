"""Restore hit-rate arithmetic (LP-0MVKU2IOR000T1OD).

The spike's load-bearing claim is "a restore avoids re-prefill". These tests pin
the definition that makes that claim falsifiable: hit is **token**-derived, a
200-OK restore that re-prefills everything is a **miss**, and a pair measured
without clearing the slot is flagged instead of counted as evidence.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from benchmarks import restore_hit  # noqa: E402


def _run(prompt_total=38000, prompt_n=0, seconds=1.0, outcome="ok", cached=None):
    row = {
        "outcome": outcome,
        "prompt_total": prompt_total,
        "prompt_n": prompt_n,
        "first_byte_s": seconds,
    }
    if cached is not None:
        row["usage_details"] = {"cached_tokens": cached}
    return row


def test_full_reuse_is_a_hit():
    out = restore_hit.classify(_run(prompt_n=0))
    assert out["class"] == restore_hit.HIT
    assert out["cached_ratio"] == 1.0


def test_ok_restore_that_reprefills_everything_is_a_miss():
    """The hybrid-attention failure mode: HTTP 200, zero reuse."""
    out = restore_hit.classify(_run(prompt_n=38_000))
    assert out["class"] == restore_hit.MISS
    assert out["cached_tokens"] == 0


def test_partial_reuse_is_partial_not_hit():
    out = restore_hit.classify(_run(prompt_n=20_000))
    assert out["class"] == restore_hit.PARTIAL
    assert out["cached_ratio"] == pytest.approx(0.4737, rel=1e-3)


def test_threshold_is_configurable():
    row = _run(prompt_n=10_000)  # 0.737 cached
    assert restore_hit.classify(row, 0.9)["class"] == restore_hit.PARTIAL
    assert restore_hit.classify(row, 0.7)["class"] == restore_hit.HIT


def test_missing_token_counts_are_undecidable_not_a_hit():
    out = restore_hit.classify({"outcome": "ok"})
    assert out["class"] == restore_hit.NO_MEASUREMENT


def test_failed_completion_is_undecidable():
    out = restore_hit.classify(_run(outcome="timeout"))
    assert out["class"] == restore_hit.NO_MEASUREMENT


def test_pair_summary_reports_speedup_and_hit_rate():
    pairs = [
        {"target_tokens": 38_000, "cold": _run(seconds=10.0, prompt_n=38_000),
         "restored": _run(seconds=2.0, prompt_n=0), "clear_proven": True},
        {"target_tokens": 38_000, "cold": _run(seconds=10.0, prompt_n=38_000),
         "restored": _run(seconds=9.5, prompt_n=38_000), "clear_proven": True},
    ]
    result = restore_hit.pair_summary(pairs)

    cell = result["by_size"]["38000"]
    assert cell["attempts"] == 2
    assert cell["hit_rate"] == 0.5
    assert cell["classes"] == {"hit": 1, "miss": 1}
    # Nearest-rank p50 of two samples is the lower one (2.0), so the speed-up is
    # 10.0 / 2.0. The point of the assertion is that a *miss* does not drag the
    # p50 the way a mean would — that is why latencies are reported as
    # percentiles beside the token hit-rate rather than averaged into it.
    assert cell["speedup_factor"] == pytest.approx(5.0, rel=1e-2)


def test_unproven_clear_is_surfaced_not_silent():
    pairs = [
        {"target_tokens": 38_000, "cold": _run(), "restored": _run(prompt_n=0),
         "clear_proven": False},
    ]
    result = restore_hit.pair_summary(pairs)

    assert result["clear_unproven_attempts"] == 1
    assert "prove nothing" in restore_hit.verdict_line(result)


def test_cross_check_disagreement_is_recorded():
    pairs = [
        {"target_tokens": 38_000, "cold": _run(),
         "restored": _run(prompt_n=0, cached=1), "clear_proven": True},
    ]
    result = restore_hit.pair_summary(pairs)

    assert result["by_size"]["38000"]["cross_check_disagreements"]


def test_verdict_says_whether_restore_avoids_prefill():
    hit_pairs = [
        {"target_tokens": 38_000, "cold": _run(seconds=10.0),
         "restored": _run(seconds=1.0, prompt_n=0), "clear_proven": True},
    ]
    miss_pairs = [
        {"target_tokens": 38_000, "cold": _run(seconds=10.0),
         "restored": _run(seconds=10.0, prompt_n=38_000), "clear_proven": True},
    ]

    assert "Restore avoids re-prefill" in restore_hit.verdict_line(
        restore_hit.pair_summary(hit_pairs)
    )
    assert "does NOT reliably avoid" in restore_hit.verdict_line(
        restore_hit.pair_summary(miss_pairs)
    )


def test_artifact_written(tmp_path):
    result = restore_hit.pair_summary(
        [{"target_tokens": 38_000, "cold": _run(), "restored": _run(prompt_n=0),
          "clear_proven": True}]
    )
    directory = restore_hit.write_artifact(result, tmp_path, "demo")

    assert (directory / "restore.json").is_file()
    assert (directory / "restore-report.md").is_file()


def test_a_pair_whose_clear_failed_is_flagged_and_never_counted_as_evidence():
    """The first real run: 100 % hit-rate, clear_proven 0/2.

    `action=erase` without `model` is refused with 400, so the slot still held
    the prefix at replay time. The hit-rate is then unproven — the verdict must
    say so rather than reporting a 392x speed-up as if it were a restore.
    """
    pairs = [
        {"target_tokens": 38_000,
         "cold": _run(seconds=44.8, prompt_n=38_000),
         "restored": _run(seconds=0.114, prompt_n=4),
         "clear_proven": False},
    ]
    result = restore_hit.pair_summary(pairs)

    assert result["clear_unproven_attempts"] == 1


def test_clear_proven_requires_both_erases():
    """Both erases must report ok; either failing voids the pair."""
    row = {"target_tokens": 38_000, "cold": _run(), "restored": _run(prompt_n=4),
           "clear_proven": False, "erase_before_cold": "http_error",
           "erase_before_restore": "ok"}
    result = restore_hit.pair_summary([row])

    assert result["by_size"]["38000"]["clear_proven"] == 0


def test_clear_proof_requires_a_positive_erased_count():
    """An HTTP 200 with `n_erased: 0` is a successful request that cleared nothing.

    Measured on this host: `{"model": ...}` erases 72 127 tokens, but adding
    `filename` returns 200 with `n_erased: 0`. Because every slot action in the
    driver carried a filename, the first two runs never cleared the slot — and the
    invalidation run's prefix-drift guard is what exposed it.
    """
    pairs = [
        {"target_tokens": 38_000, "cold": _run(seconds=44.0),
         "restored": _run(seconds=0.1, prompt_n=4), "clear_proven": True,
         "erased_cold": 38_130, "erased_mid": 38_130},
        {"target_tokens": 38_000, "cold": _run(seconds=44.0),
         "restored": _run(seconds=0.1, prompt_n=4), "clear_proven": False,
         "erased_cold": 0, "erased_mid": 0},
    ]
    result = restore_hit.pair_summary(pairs)

    assert result["clear_unproven_attempts"] == 1
    assert result["by_size"]["38000"]["clear_proven"] == 1
