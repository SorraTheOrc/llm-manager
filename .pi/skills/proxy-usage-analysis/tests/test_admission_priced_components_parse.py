"""The usage-analysis parsers still read the extended guard line
(LP-0MWLZGI7B0097D15 AC4).

The admission-guard line gained three additive priced-component fields
(``coded_tokens``, ``coded_ms_per_token``, ``prefill_ms_per_token``, plus
``base_prefill_ms``) after every pre-existing field. Every consumer must keep
working unchanged:

- ``log_parser.parse_log_line`` extracts by key, so the new keys are simply
  ignored and every pre-existing field keeps its value — in particular
  ``coded_tokens`` must never shadow ``new_tokens``.
- ``attribute_prefill_deadline.collect`` splits the line by generic
  ``key=value`` pairs, so the new keys ride along without disturbing the
  fields the attribution classes read.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import attribute_prefill_deadline as attribution  # noqa: E402
import log_parser  # noqa: E402

TS = "2026-11-30 10:00:00,123"
SESSION = "sess-components"

#: The line exactly as ``prefill_eta.record_guard_decision`` now emits it: every
#: pre-existing field in place, the priced components appended.
GUARD_LINE = (
    f"{TS} - INFO - local_admission_guard decision=reject "
    "reason=eta_exceeds_budget enforced=true eta_prefill_s=25.0 "
    "eta_occupancy_s=25.0 occupant_hold_s=0.0 projected_wait_s=50.0 "
    "budget_s=10.0 bound_s=10.0 deadline_s=180.0 deadline_budget_s=171.0 "
    "new_tokens=5000 budget_tokens=25000 deadline_capacity_tokens=46153 "
    "capacity_basis=cold cold_ms_per_token=3.9000 capacity_priced_tokens=5000 "
    "rate_bucket=solitary contended_samples=0 cold_samples=6 busy_slots=1 "
    "in_flight_prefills=1 gate_occupancy=1 free_slot=false priority=low "
    "policy=reject model=Qwen3 samples=6 provider=local-qwen3 "
    f"session={SESSION} eta_pricing_basis=predicted eta_pricing_ratio=0.1000 "
    "coded_tokens=95000.0 coded_ms_per_token=0.0500 "
    "prefill_ms_per_token=4.0000 base_prefill_ms=200.0000"
)


def test_log_parser_reads_every_pre_existing_field_of_the_extended_line():
    event = log_parser.parse_log_line(GUARD_LINE)

    assert event is not None
    assert event.kind == "local_admission_guard"
    assert event.decision == "reject"
    assert event.enforced == "true"
    assert event.reason == "eta_exceeds_budget"
    assert event.eta_prefill_s == "25.0"
    assert event.eta_occupancy_s == "25.0"
    assert event.occupant_hold_s == "0.0"
    assert event.budget_s == "10.0"
    assert event.busy_slots == 1
    assert event.in_flight_prefills == 1
    assert event.free_slot == "false"
    assert event.rate_bucket == "solitary"
    assert event.contended_samples == 0
    assert event.eta_pricing_basis == "predicted"
    assert event.policy == "reject"


def test_coded_tokens_never_shadows_new_tokens():
    """The new key contains ``tokens``; the parser must keep ``new_tokens``."""
    event = log_parser.parse_log_line(GUARD_LINE)

    assert event is not None
    assert event.new_tokens == 5000, (
        "the priced ``coded_tokens`` field must not be mistaken for the "
        "uncached ``new_tokens`` count"
    )


def test_pre_change_lines_stay_parseable():
    """A line emitted before this change still parses (fields are additive)."""
    pre_change = GUARD_LINE.split(" coded_tokens=")[0]

    event = log_parser.parse_log_line(pre_change)

    assert event is not None
    assert event.eta_prefill_s == "25.0"
    assert event.new_tokens == 5000


def test_prefill_deadline_attribution_still_collects_the_guard(tmp_path):
    """The attribution scanner reads the extended line unchanged.

    The new keys are carried in the collected field map (so a future report can
    use them) and the fields the attribution classes read are untouched.
    """
    log = tmp_path / "proxy.log"
    log.write_text(GUARD_LINE + "\n", encoding="utf-8")

    guards, overrides, priorities, evictions = attribution.collect(
        str(tmp_path),
        datetime(2026, 11, 30, 0, 0, 0),
        datetime(2026, 12, 1, 0, 0, 0),
    )

    assert overrides == {}
    assert priorities == {}
    assert evictions == []
    decisions = guards[SESSION]
    assert len(decisions) == 1
    fields = decisions[0]
    assert fields["verdict"] == "reject"
    assert fields["reason"] == "eta_exceeds_budget"
    assert fields["eta_prefill_s"] == "25.0"
    assert fields["budget_s"] == "10.0"
    # The priced components ride along without touching the read fields.
    assert fields["new_tokens"] == "5000"
    assert fields["coded_tokens"] == "95000.0"
    assert fields["coded_ms_per_token"] == "0.0500"
    assert fields["prefill_ms_per_token"] == "4.0000"
    assert fields["base_prefill_ms"] == "200.0000"
    # The identity the new fields exist for is evaluable from the collected map.
    rebuilt = (
        attribution._num(fields, "base_prefill_ms")
        + attribution._num(fields, "coded_tokens")
        * attribution._num(fields, "coded_ms_per_token")
        + attribution._int(fields, "new_tokens")
        * attribution._num(fields, "prefill_ms_per_token")
    ) / 1000.0
    # 200 ms + 95 000 x 0.05 ms + 5 000 x 4.0 ms = 24 950 ms, logged as 25.0 s.
    assert rebuilt == pytest.approx(25.0, abs=0.1)
