"""Tests for the prefill-ETA eviction attribution (LP-0MXIW5Y69002FRRC).

The tool's whole value is that an eviction is joined to **one** admitting
decision. These tests pin the join, both classification branches, and the two
ways the join must refuse to guess — no decision in range, and a decision
without a prediction to compare against.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "prefill_eta_eviction_attribution.py"

SINCE = dt.datetime(2026, 12, 11, 10, 0, 0)
UNTIL = dt.datetime(2026, 12, 11, 11, 0, 0)

def _line(minute: int, second: int, body: str) -> str:
    return f"2026-12-11 10:{minute:02d}:{second:02d},000 - INFO - {body}\n"


def _eviction(minute: int, second: int, session: str, elapsed: float) -> str:
    return _line(
        minute,
        second,
        f"lease_released session={session} reason=prefill_eta_exceeded "
        f"endpoint=http://localhost:8080 elapsed_s={elapsed} stalled_for_s=0.0",
    )


def _guard_admit(minute: int, second: int, session: str, eta: float, deadline: float) -> str:
    return _line(
        minute,
        second,
        f"local_admission_guard decision=admit reason=inert_admit enforced=false "
        f"eta_prefill_s={eta} deadline_s={deadline} new_tokens=5000 session={session}",
    )


@pytest.fixture(scope="module")
def module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("eta_attribution", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _run(module, tmp_path: Path, lines: list[str]):
    log = tmp_path / "proxy.log"
    log.write_text("".join(lines), encoding="utf-8")
    return module.analyse(tmp_path, SINCE, UNTIL)


def test_eviction_is_attributed_to_the_nearest_prior_admission(module, tmp_path):
    result = _run(
        module,
        tmp_path,
        [
            _guard_admit(1, 0, "s1", eta=5.0, deadline=180.0),
            _guard_admit(2, 0, "s1", eta=6.0, deadline=180.0),
            _eviction(3, 0, "s1", 42.0),
        ],
    )

    assert result["evictions"] == 1
    detail = result["detail"][0]
    assert detail["admission_rule"].startswith("admission_guard:")
    assert detail["eta_prefill_s"] == "6.0"


def test_eta_overran_is_classified_eta_error(module, tmp_path):
    """Prediction said it would finish; it did not. That is calibration."""
    result = _run(
        module,
        tmp_path,
        [
            _guard_admit(1, 0, "s1", eta=12.0, deadline=180.0),
            _eviction(3, 0, "s1", 190.0),
        ],
    )

    assert result["by_classification"]["eta_error"] == 1


def test_prediction_over_deadline_is_classified_oversized(module, tmp_path):
    """Admitted knowing it could not finish. That is an admission-rule defect."""
    result = _run(
        module,
        tmp_path,
        [
            _guard_admit(1, 0, "s1", eta=400.0, deadline=180.0),
            _eviction(3, 0, "s1", 190.0),
        ],
    )

    assert result["by_classification"]["oversized"] == 1


def test_no_prior_decision_is_reported_as_unattributed(module, tmp_path):
    """Never guess: an eviction with no join is ``unattributed``."""
    result = _run(module, tmp_path, [_eviction(3, 0, "orphan", 20.0)])

    assert result["evictions"] == 1
    assert result["detail"][0]["admission_rule"] is None
    assert result["by_classification"]["unattributed"] == 1


def test_a_decision_outside_the_lookback_is_not_used(module, tmp_path):
    """A decision 20 minutes earlier belongs to different work."""
    lines = [
        _guard_admit(1, 0, "s1", eta=5.0, deadline=180.0),
        _eviction(21, 0, "s1", 30.0),
    ]
    result = _run(module, tmp_path, lines)

    assert result["detail"][0]["admission_rule"] is None


def test_a_decision_without_a_prediction_is_no_prediction(module, tmp_path):
    """Rule known, price unknown — a weaker statement than ``unattributed``."""
    result = _run(
        module,
        tmp_path,
        [
            _line(1, 0, "routing_economic_bypass_local estimated_tokens=5000 session=s1"),
            _eviction(3, 0, "s1", 30.0),
        ],
    )

    detail = result["detail"][0]
    assert detail["admission_rule"] == "economic_bypass"
    assert detail["classification"] == "no_prediction"


def test_residency_refusal_is_not_called_an_admission(module, tmp_path):
    """The interesting case: the ladder refused and the work ran anyway."""
    result = _run(
        module,
        tmp_path,
        [
            _line(
                1,
                0,
                "routing_resident_prefix decision=resident_prefix_insufficient "
                "residency_cause=measured_zero session=s1",
            ),
            _eviction(3, 0, "s1", 30.0),
        ],
    )

    assert result["detail"][0]["admission_rule"] == "refused:measured_zero"


def test_evictions_outside_the_window_are_ignored(module, tmp_path):
    result = _run(
        module,
        tmp_path,
        [
            _line(1, 0, "lease_released session=s1 reason=prefill_eta_exceeded elapsed_s=9"),
            # 12:00 is outside SINCE..UNTIL
            "2026-12-11 12:00:00,000 - INFO - lease_released session=s2 "
            "reason=prefill_eta_exceeded elapsed_s=9\n",
        ],
    )

    assert result["evictions"] == 1
    assert result["detail"][0]["session"] == "s1"


def test_other_release_reasons_are_not_counted(module, tmp_path):
    result = _run(
        module,
        tmp_path,
        [
            _line(1, 0, "lease_released session=s1 reason=completed elapsed_s=9"),
            _line(2, 0, "lease_released session=s2 reason=no_progress_watchdog elapsed_s=9"),
        ],
    )

    assert result["evictions"] == 0
    assert result["by_admission_rule"] == {}


def test_markdown_reports_a_row_per_rule(module, tmp_path):
    result = _run(
        module,
        tmp_path,
        [
            _guard_admit(1, 0, "s1", eta=5.0, deadline=180.0),
            _eviction(2, 0, "s1", 30.0),
            _guard_admit(3, 0, "s2", eta=5.0, deadline=180.0),
            _eviction(4, 0, "s2", 50.0),
        ],
    )
    text = module.markdown(result)

    assert "admitting rule" in text
    assert "admission_guard:inert_admit" in text
    assert "| 2 |" in text


# ---------------------------------------------------------------------------
# The time-ordering guard (LP-0MXJ28XA6005N055)
#
# A session-to-session join without time ordering attributes an eviction that
# happened BEFORE a session was ever admitted to that later admission. That
# mistake produced a false "60 % of recorded_prefix admits are evicted" finding
# on 2026-12-11; the time-ordered join shows 0 of 164 evictions follow a
# residency admit at all. These tests make the confound impossible to
# reintroduce silently.
# ---------------------------------------------------------------------------


def _residency_admit(minute: int, second: int, session: str, source: str) -> str:
    return _line(
        minute,
        second,
        f"routing_resident_prefix decision=admit residency_source={source} "
        f"n_past_actual=39685 session={session}",
    )


def test_an_eviction_before_the_admit_is_not_attributed_to_it(module, tmp_path):
    """The exact bug: eviction at :05, admit at :20 → unattributed, not admitted."""
    result = _run(
        module,
        tmp_path,
        [
            _eviction(5, 0, "s1", 30.0),
            _residency_admit(20, 0, "s1", "recorded_prefix"),
        ],
    )

    assert result["detail"][0]["admission_rule"] is None
    assert result["by_classification"]["unattributed"] == 1


def test_an_eviction_after_the_admit_names_the_admit_source(module, tmp_path):
    """AC2: rung 2b and rung 2c must be separable in the report."""
    result = _run(
        module,
        tmp_path,
        [
            _residency_admit(5, 0, "s1", "recorded_prefix"),
            _eviction(6, 0, "s1", 30.0),
            _residency_admit(10, 0, "s2", "routing_credit"),
            _eviction(11, 0, "s2", 40.0),
        ],
    )

    rules = {d["admission_rule"] for d in result["detail"]}
    assert rules == {"residency_admit:recorded_prefix", "residency_admit:routing_credit"}


def test_a_stale_admit_beyond_the_lookback_does_not_claim_the_eviction(module, tmp_path):
    """Eleven minutes later is a different dispatch, even for the same session.

    The lookback is 600 s, so 600 s would still be attributed — the boundary is
    deliberate and this test pins the far side of it.
    """
    result = _run(
        module,
        tmp_path,
        [
            _residency_admit(1, 0, "s1", "recorded_prefix"),
            _eviction(12, 0, "s1", 30.0),
        ],
    )

    assert result["detail"][0]["admission_rule"] is None


def _routing_check(minute: int, second: int, session: str) -> str:
    return _line(
        minute,
        second,
        f"routing_check provider=local model=Qwen estimated_tokens=5000 "
        f"new_tokens=5000 cached_ratio=0.00 cache_state=cold session={session}",
    )


def test_the_predicted_ratio_rung_is_named_for_a_plain_routing_check(module, tmp_path):
    """AC1: the ordinary predicted-ratio admission rung is attributable."""
    result = _run(
        module,
        tmp_path,
        [
            _routing_check(5, 0, "s1"),
            _eviction(6, 0, "s1", 30.0),
        ],
    )

    assert result["detail"][0]["admission_rule"] == "predicted_ratio"


def test_a_same_second_specific_rule_beats_routing_check(module, tmp_path):
    """The routing_check is emitted 1 ms before the guard line, same second."""
    result = _run(
        module,
        tmp_path,
        [
            _routing_check(5, 10, "s1"),
            _guard_admit(5, 10, "s1", eta=6.0, deadline=120.0),
            _eviction(6, 0, "s1", 30.0),
        ],
    )

    assert result["detail"][0]["admission_rule"].startswith("admission_guard:")


def test_eta_error_stats_are_reported_for_the_evicted_population(module, tmp_path):
    """AC3: predicted-vs-observed prefill error for the evicted population."""
    result = _run(
        module,
        tmp_path,
        [
            _guard_admit(5, 0, "s1", eta=2.0, deadline=120.0),
            _eviction(6, 0, "s1", 10.0),
            _guard_admit(7, 0, "s2", eta=4.0, deadline=120.0),
            _eviction(8, 0, "s2", 20.0),
        ],
    )

    stats = result["eta_error_stats"]
    assert stats["samples"] == 2
    assert stats["median_error_s"] == 12.0
    assert set(result["eta_error_by_prompt_shape"]) == {"lt_10k"}


def test_eviction_rate_per_admitted_session_by_rule(module, tmp_path):
    """AC2: rate per admitted session split by admit source."""
    result = _run(
        module,
        tmp_path,
        [
            _guard_admit(1, 0, "s1", eta=6.0, deadline=120.0),
            _guard_admit(2, 0, "s2", eta=6.0, deadline=120.0),
            _eviction(6, 0, "s1", 30.0),
        ],
    )
    assert result["admitted_sessions_by_rule"]["admission_guard:inert_admit"] == 2
    assert result["evicted_sessions_by_rule"]["admission_guard:inert_admit"] == 1
    rate = result["eviction_rate_by_rule"]["admission_guard:inert_admit"]
    assert rate == 0.5


def test_restore_outcome_is_reported_for_an_eviction(module, tmp_path):
    """AC1: the restore outcome of the evicted dispatch is reported."""
    log = tmp_path / "proxy.log"
    log.write_text(
        "".join(
            [
                _guard_admit(5, 0, "s1", eta=6.0, deadline=120.0),
                _line(
                    5,
                    1,
                    "slot_ratio_seed outcome=found session=s1 model=Qwen "
                    "stored_messages=3 incoming_messages=5 cached_ratio=0.5 slot=a.bin",
                ),
                _eviction(6, 0, "s1", 30.0),
            ]
        ),
        encoding="utf-8",
    )
    result = module.analyse(tmp_path, SINCE, UNTIL)
    assert result["detail"][0]["restore_outcome"] == "found"


def test_recorded_prefix_eviction_reports_missing_restore(module, tmp_path):
    """AC1: a credited recorded_prefix admit evicted without a restore shows none."""
    log = tmp_path / "proxy.log"
    log.write_text(
        "".join(
            [
                _line(
                    5,
                    0,
                    "routing_resident_prefix provider=local model=Qwen "
                    "decision=admit residency_source=recorded_prefix session=s1",
                ),
                _eviction(6, 0, "s1", 30.0),
            ]
        ),
        encoding="utf-8",
    )
    result = module.analyse(tmp_path, SINCE, UNTIL)
    d = result["detail"][0]
    assert d["admission_rule"] == "residency_admit:recorded_prefix"
    assert d["restore_outcome"] is None
    assert result["recorded_prefix_restore_outcomes"] == {"none": 1}
