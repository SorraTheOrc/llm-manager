"""Adjudicating H1/H2/H3 from logged evidence (LP-0MXHML0OJ0045WL6).

The item opened on a measured collapse (13.6 % → 0 % resident admissions) and
named three hypotheses without deciding them. A verdict is only worth recording
if the rule that produced it is mechanical and pinned, so each rule is tested
against the case that should flip it.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "residency_effectiveness_verdict.py"

SINCE = dt.datetime(2026, 12, 14, 0, 0, 0)
UNTIL = dt.datetime(2026, 12, 14, 1, 0, 0)


def _module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("residency_verdict", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _line(minute, *, decision="resident_prefix_insufficient", session="s1",
          measurement="measured", n_past=1000, cause=None, owner="s1", pinned="true"):
    parts = [
        f"2026-12-14 00:{minute:02d}:00,000 - INFO - routing_resident_prefix",
        "provider=local model=Qwen",
        f"decision={decision}",
        f"n_past_actual={n_past}",
        "estimated_tokens=1000 reuse_ratio=0.5",
        f"slot_owner_session={owner}",
        f"residency_source=measured measurement={measurement}",
        f"min_ratio=0.5 session={session}",
        f"id_slot_pinned={pinned}",
    ]
    if cause:
        parts.append(f"no_slot_cause={cause}")
    return " ".join(parts) + "\n"


def _run(tmp_path, lines):
    (tmp_path / "proxy.log").write_text("".join(lines), encoding="utf-8")
    return _module().collect(tmp_path, SINCE, UNTIL)


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------


def test_admit_share_is_denominated_on_decisions_not_sessions(tmp_path):
    result = _run(tmp_path, [
        _line(1, decision="admit"),
        _line(2, decision="admit"),
        _line(3),
        _line(4),
    ])

    assert result["decisions"] == 4
    assert result["admits"] == 2
    assert result["admit_share"] == 0.5
    assert result["decision_sessions"] == 1
    assert result["admit_sessions"] == 1


def test_n_past_is_only_read_from_measured_decisions(tmp_path):
    result = _run(tmp_path, [
        _line(1, n_past=0),
        _line(2, n_past=5000),
        _line(3, measurement="unavailable:no_slot", n_past=0, cause="pool_exhausted"),
    ])

    assert result["measured_n_past"]["n"] == 2
    assert result["measured_n_past"]["zero"] == 1


def test_an_empty_window_reports_none_rather_than_zero(tmp_path):
    result = _run(tmp_path, [])
    verdict = _module().verdicts(result)

    assert result["decisions"] == 0
    assert result["admit_share"] is None
    assert result["no_slot_share"] is None
    assert verdict["H3_no_slot_affinity"]["verdict"] == "unmeasured"


# ---------------------------------------------------------------------------
# The three rules
# ---------------------------------------------------------------------------


def test_h1_is_refuted_when_the_pool_is_held_by_others(tmp_path):
    """`pool_exhausted` is not an ordering problem, so H1 must not be accepted."""
    result = _run(tmp_path, [
        _line(1, measurement="unavailable:no_slot", cause="pool_exhausted", owner="other"),
        _line(2, measurement="unavailable:no_slot", cause="pool_exhausted", owner="other"),
        _line(3, measurement="unavailable:no_slot", cause="first_dispatch", owner="none"),
    ])

    assert _module().verdicts(result)["H1_order_of_operations"]["verdict"] == "refuted"


def test_h1_is_accepted_when_first_dispatch_dominates(tmp_path):
    result = _run(tmp_path, [
        _line(1, measurement="unavailable:no_slot", cause="first_dispatch", owner="none"),
        _line(2, measurement="unavailable:no_slot", cause="first_dispatch", owner="none"),
        _line(3, measurement="unavailable:no_slot", cause="pool_exhausted", owner="other"),
    ])

    assert _module().verdicts(result)["H1_order_of_operations"]["verdict"] == "accepted"


def test_h2_separates_a_monopoly_from_contention(tmp_path):
    """Long tenancy names ONE holder; many holders is contention, not tenancy."""
    monopoly = _run(tmp_path, [
        _line(1, measurement="unavailable:no_slot", cause="pool_exhausted", owner="hog"),
        _line(2, measurement="unavailable:no_slot", cause="pool_exhausted", owner="hog"),
        _line(3, measurement="unavailable:no_slot", cause="pool_exhausted", owner="hog"),
        _line(4, measurement="unavailable:no_slot", cause="pool_exhausted", owner="other"),
    ])
    assert _module().verdicts(monopoly)["H2_long_tenancy"]["verdict"] == "accepted"

    contended = _run(tmp_path, [
        _line(1, measurement="unavailable:no_slot", cause="pool_exhausted", owner="a"),
        _line(2, measurement="unavailable:no_slot", cause="pool_exhausted", owner="b"),
        _line(3, measurement="unavailable:no_slot", cause="pool_exhausted", owner="c"),
        _line(4, measurement="unavailable:no_slot", cause="pool_exhausted", owner="d"),
    ])
    assert _module().verdicts(contended)["H2_long_tenancy"]["verdict"] == "partial"


def test_h3_is_refuted_when_measured_prefixes_are_real(tmp_path):
    """Slot affinity works if measured decisions read a non-zero prefix."""
    result = _run(tmp_path, [
        _line(1, n_past=0),
        _line(2, n_past=20_000),
        _line(3, n_past=30_000),
        _line(4, n_past=40_000),
    ])

    verdict = _module().verdicts(result)["H3_no_slot_affinity"]
    assert verdict["verdict"] == "refuted"
    assert verdict["evidence"]["n_past_p50"] == 25_000


def test_h3_is_accepted_when_measured_lookups_read_zero(tmp_path):
    result = _run(tmp_path, [
        _line(1, n_past=0),
        _line(2, n_past=0),
        _line(3, n_past=0),
        _line(4, n_past=100),
    ])

    assert _module().verdicts(result)["H3_no_slot_affinity"]["verdict"] == "accepted"


def test_every_verdict_carries_its_rule(tmp_path):
    """A verdict a reader cannot re-derive is an assertion, not evidence."""
    result = _run(tmp_path, [_line(1, decision="admit")])
    for payload in _module().verdicts(result).values():
        assert payload["rule"]
        assert payload["evidence"]


# ---------------------------------------------------------------------------
# Per-cause shares and the ownership contract (LP-0MXHML0OJ0045WL6 AC1/AC2)
# ---------------------------------------------------------------------------


def test_per_cause_counts_and_shares_are_emitted(tmp_path):
    """AC1: per-cause counts, shares and the pool-exhaustion share are output.

    Out-of-vocabulary causes normalise to ``first_dispatch`` so the closed
    vocabulary cannot widen silently.
    """
    result = _run(tmp_path, [
        _line(1, decision="admit"),
        _line(2, measurement="unavailable:no_slot", cause="pool_exhausted", n_past=0),
        _line(3, measurement="unavailable:no_slot", cause="pool_exhausted", n_past=0),
        _line(4, measurement="unavailable:no_slot", cause="first_dispatch", n_past=0),
        _line(5, measurement="unavailable:no_slot", cause="bogus_vocab", n_past=0),
    ])

    assert result["no_slot_causes"] == {
        "first_dispatch": 2,
        "pool_exhausted": 2,
        "reassigned_in_turn": 0,
    }
    assert result["no_slot_cause_shares"]["pool_exhausted"] == 0.5
    assert result["no_slot_cause_shares"]["first_dispatch"] == 0.5
    assert result["slot_pool_exhaustion_share"] == 0.5


def test_owned_dispatch_measures_its_slot_and_unowned_reports_the_cause(tmp_path):
    """AC2: an owned-slot dispatch measures a prefix, never ``no_slot``.

    A session that owns slot N is admitted on a measured prefix; a session
    with no ownership reports ``unavailable:no_slot`` carrying the new cause
    label.
    """
    result = _run(tmp_path, [
        _line(1, decision="admit", measurement="measured", n_past=40_000,
              owner="s-owner", session="s-owner", pinned="true"),
        _line(2, decision="resident_prefix_insufficient",
              measurement="unavailable:no_slot", cause="pool_exhausted",
              owner="s-owner", session="s-other", pinned="false", n_past=0),
    ])

    assert result["admits"] == 1
    assert result["measurement"]["measured"] == 1
    assert result["measurement"]["unavailable:no_slot"] == 1
    assert result["no_slot_causes"]["pool_exhausted"] == 1


def test_frozen_baseline_fixture_reproduces_the_13_6_percent_admit_share(tmp_path):
    """AC2: the recorded pre-change baseline (217 of 1,596 = 13.6 %) fixture."""
    admits = 217
    total = 1_596
    lines = [
        _line(i % 60, decision="admit", session=f"a{i % 10}", n_past=30_000)
        for i in range(admits)
    ]
    lines += [
        _line(i % 60, measurement="unavailable:no_slot", cause="pool_exhausted",
              n_past=0, session=f"s{i % 50}", owner="")
        for i in range(total - admits)
    ]

    result = _run(tmp_path, lines)

    assert result["decisions"] == total
    assert round(result["admit_share"] * 100, 1) == 13.6
