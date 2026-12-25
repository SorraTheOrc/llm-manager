"""Credited bucket in the usage report's ETA pricing basis split.

LP-0MWRWBPFV00339XP AC7: an admission priced from a cross-session measured
prefix (``cache_ratio_source=measured_prefix`` on the guard record) is counted
in its own ``credited`` bucket, distinct from ``measured`` (per-session
residency) and ``predicted``; a line without the additive field never lands
there; existing measured/predicted counts and shares are unchanged when a
corpus has no credited dispatches.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / ".pi/skills/proxy-usage-analysis/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregation  # noqa: E402


def _ev(eta="5.0", basis="predicted", source=None, enforced="false"):
    kw = {"eta_prefill_s": eta, "eta_pricing_basis": basis, "enforced": enforced}
    if source is not None:
        kw["cache_ratio_source"] = source
    return SimpleNamespace(**kw)


def _split(events):
    return aggregation.prefill_eta_basis_share(
        SimpleNamespace(local_admission_events=events)
    )


def test_credited_is_its_own_bucket_distinct_from_measured_and_predicted():
    s = _split(
        [
            _ev(basis="measured", source="measured_prefix"),
            _ev(basis="measured", source="live"),
            _ev(basis="predicted", source="predicted"),
            _ev(basis="predicted", source=None),
        ]
    )
    assert s["credited"] == 1
    assert s["measured"] == 1
    assert s["predicted"] == 2
    assert s["unknown"] == 0
    assert s["measured_share_pct"] == 33.3
    assert s["credited_share_pct"] == 25.0


def test_no_credited_dispatches_leaves_measured_predicted_unchanged():
    s = _split(
        [
            _ev(basis="measured", source="live"),
            _ev(basis="predicted", source="predicted"),
            _ev(basis="predicted", source=None),
        ]
    )
    assert s["credited"] == 0
    assert s["measured_share_pct"] == 33.3
    assert s["credited_share_pct"] == 0.0


def test_missing_field_never_counts_as_credited():
    s = _split([_ev(basis=None, source=None), _ev(basis="predicted", source=None)])
    assert s["credited"] == 0
    assert s["unknown"] == 1
    assert s["predicted"] == 1


def test_empty_window_has_none_shares():
    s = _split([])
    assert s["measured_share_pct"] is None
    assert s["credited_share_pct"] is None
    assert s["credited"] == 0


def test_enforced_refusals_are_not_counted():
    s = _split([_ev(basis="measured", source="measured_prefix", enforced="true")])
    assert s["credited"] == 0 and s["total"] == 0
