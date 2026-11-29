r"""Pinned pre-change baseline for the residency-retention effectiveness report.

Work item **LP-0MW3GK8MX003LLMH** (test-first slice for parent
**LP-0MVZ9TQX4000DPTS** AC7 and AC9). Every number below is the *pre-change*
measurement the new ``## Residency retention effectiveness`` report section
renders in its baseline column, so a later window can be read against it
without hunting through archived reports.

Reference window
----------------

``2026-11-01 11:09:07 → 2026-11-02 11:09:07`` (24.0 h) — the window the parent
item's AC9 baseline was captured from.

Source of truth
---------------

The raw proxy logs for this window have rotated out of retention, so the
figures are pinned from the archived report that the nightly run produced from
them::

    /home/rgardler/proxy-usage-reports/2026-11-03/report.md
    # generated 2026-11-02 11:09:54, window 2026-11-01 11:09:07 → 2026-11-02 11:09:07

That report is deterministic evidence: it is the only surviving artefact of
the window, and the commands below re-derive every figure from it. No CI test
reads a live log or the archived file — this module pins the derived values so
the report tests run anywhere.

The pinned **field data** (labels, canonical baseline renderings, the
by-cause eviction split and the machine-readable baseline block) lives in
``scripts/residency_baseline.py`` and is re-exported below: the renderer, the
``summary_to_json`` block and the tests read one copy, so the baseline column
and the asserted numbers can never disagree.

How each figure is reproduced
-----------------------------

Run these against the archived report (``R`` is the path above):

.. code-block:: bash

    R=/home/rgardler/proxy-usage-reports/2026-11-03/report.md

    # measured-ratio share: 93 measured of 14,043 decisions (0.7 %)
    grep -n 'Residency decisions: \*\*14043\*\*' "$R"

    # unmeasured split: 8,090 no_slot (58.0 %), 5,469 stale_view (39.2 %)
    grep -n '| `unavailable:no_slot` | 8090 | 58.0% |' "$R"
    grep -n '| `unavailable:stale_view` | 5469 | 39.2% |' "$R"

    # resident admits / evicted denials / tenant limit
    grep -n 'Resident admissions (ratio at/above threshold): \*\*49\*\*' "$R"
    grep -n 'Evicted denials (`resident_prefix_insufficient`): \*\*44\*\*' "$R"
    grep -n 'Tenant-limit denials (`tenant_limit`): \*\*42\*\*' "$R"

    # post-acceptance evictions, ERROR: 254 by cause
    grep -n '`local_eviction_after_acceptance`): 254\*\*' "$R"

    # within-budget ETA/deadline refusals: 142 + 139 + 106 + 42 = 429
    grep -n 'Guard reason split (attributed denials):' "$R"

    # resident_prefix_insufficient routing skips: 7,764
    grep -n '^| resident_prefix_insufficient | 7764 |' "$R"

    # wasted prefill tokens: 796,993
    grep -n '| Wasted prefill tokens | 796993 |' "$R"

    # local tokens processed: 37,954,924 (local Qwen3 row)
    grep -n '| local | Qwen3 | 37,517,955 |' "$R"

    # GPU busy: 15h 56m of 24h = 66.4 %
    grep -n 'GPU busy — power-based (hardware) | 15h 56m (66.4%)' "$R"

To regenerate the whole report from the (now rotated) raw logs, for
provenance::

    python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
      --hours 24 --output-dir /home/rgardler/proxy-usage-reports/2026-11-03

Reading the fields
------------------

- **Measured-ratio share** — residency decisions carrying a numeric
  ``reuse_ratio`` (93 of 14,043 = 0.66 %, reported as ``0.7 %``). The
  unmeasured remainder is attributable by ``measurement=``; ``no_slot`` 58.0 %
  and ``stale_view`` 39.2 % dominate, i.e. mostly genuine non-residency plus a
  stale ``/slots`` view, not an unrecorded field.
- **Resident admits** — measured decisions with ``decision=admit`` (49).
- **Evicted denials** — every measured decision with
  ``decision=resident_prefix_insufficient`` (44 with a measured prefix) plus the
  8,090 no-slot denials, i.e. **8,134** decisions whose session held no usable
  resident prefix.
- **Post-acceptance evictions** — ``local_eviction_after_acceptance`` events
  (254), broken down by cause. This is a defect signal, not churn.
- **Within-budget ETA/deadline refusals** — admission-guard refusals attributed
  to the ETA/deadline checks rather than the token budget: ``eta_exceeds_budget``
  142 + ``prefill_eta_exceeds_deadline`` 139 + ``eta_exceeds_budget_direct`` 106
  + ``prefill_eta_exceeds_safety_budget`` 42 = **429**.
- **``resident_prefix_insufficient`` skips** — ``routing_skip_local`` events
  with that reason (**7,764**). This is emitted once per skip and is a
  different counter from the per-decision evicted denials above, so the two do
  not sum.
- **Wasted prefill tokens** — tokens computed then discarded by deadline
  cancellations (**796,993**).
- **Local tokens processed** — measured local prompt + completion tokens
  (input 37,517,955 + output 436,969 = **37,954,924**).
- **GPU busy** — power-based hardware activity, 15 h 56 m of the 24 h window
  (**66.4 %**). Hardware telemetry, not the log-derived ``local_busy`` figure.
"""

from __future__ import annotations

import sys
from pathlib import Path

#: Re-export the frozen field data from the skill's scripts package — the
#: single source of truth shared with the renderer
#: (:func:`reporting._append_residency_effectiveness_section`) and the
#: ``summary_to_json`` ``residency_effectiveness`` block. The module docstring
#: above stays the provenance and reproduction guide.
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from residency_baseline import (  # noqa: E402,F401 — re-exported for tests
    BASELINE_FIELDS,
    POST_ACCEPTANCE_EVICTIONS_BY_REASON,
    REFERENCE_REPORT,
    REFERENCE_WINDOW_END,
    REFERENCE_WINDOW_START,
    SECTION_HEADING,
    BaselineField,
)

# --- Measured-ratio share ---------------------------------------------------

TOTAL_RESIDENCY_DECISIONS = 14_043
MEASURED_RESIDENCY_DECISIONS = 93
UNMEASURED_RESIDENCY_DECISIONS = 13_950
#: 93 / 14,043 = 0.66 %, reported to one decimal as 0.7 %.
MEASURED_RATIO_SHARE = 0.007

#: Raw ``measurement=`` values on the unmeasured decisions (58.0 % / 39.2 %).
UNMEASURED_REASONS = {
    "unavailable:no_slot": 8_090,
    "unavailable:stale_view": 5_469,
    "unavailable:no_prior_measurement": 391,
}
UNMEASURED_NO_SLOT_SHARE = 0.580
UNMEASURED_STALE_VIEW_SHARE = 0.392

# --- Resident admits vs evicted denials -------------------------------------

RESIDENT_ADMITS = 49
EVICTED_DENIALS_WITH_MEASURED_PREFIX = 44
EVICTED_DENIALS_WITHOUT_SLOT = 8_090
#: Every ``resident_prefix_insufficient`` decision: measured + no-slot.
EVICTED_DENIALS = (
    EVICTED_DENIALS_WITH_MEASURED_PREFIX + EVICTED_DENIALS_WITHOUT_SLOT
)
TENANT_LIMIT_DENIALS = 42

# --- Post-acceptance evictions by cause -------------------------------------

POST_ACCEPTANCE_EVICTIONS = 254
#: Per-cause split re-exported from ``scripts/residency_baseline.py`` (see the
#: import block above).

# --- Admission-guard refusals ----------------------------------------------

#: Guard reasons that refuse a *within-token-budget* prompt on ETA/deadline
#: grounds. ``prefill_budget_exceeded`` is a token-budget refusal and is
#: deliberately excluded.
WITHIN_BUDGET_ETA_DEADLINE_REFUSALS_BY_REASON = {
    "eta_exceeds_budget": 142,
    "prefill_eta_exceeds_deadline": 139,
    "eta_exceeds_budget_direct": 106,
    "prefill_eta_exceeds_safety_budget": 42,
}
WITHIN_BUDGET_ETA_DEADLINE_REFUSALS = sum(
    WITHIN_BUDGET_ETA_DEADLINE_REFUSALS_BY_REASON.values()
)

#: ``routing_skip_local reason=resident_prefix_insufficient`` (per skip, not
#: per residency decision — see the module docstring).
RESIDENT_PREFIX_INSUFFICIENT_SKIPS = 7_764

# --- Loss and throughput ----------------------------------------------------

WASTED_PREFILL_TOKENS = 796_993
LOCAL_TOKENS_PROCESSED = 37_954_924
LOCAL_INPUT_TOKENS = 37_517_955
LOCAL_OUTPUT_TOKENS = 436_969

#: Power-based GPU busy over the 24 h window (15 h 56 m).
GPU_BUSY_SHARE = 0.664

#: ``summary_to_json`` top-level keys immediately before this slice. The
#: renderer may only *add* keys; renaming or removing any of these is a
#: breaking change for downstream consumers (parent AC9).
PRE_CHANGE_SUMMARY_KEYS = frozenset(
    {
        "capacity_signals",
        "compaction",
        "contention_dispatch",
        "contention_fallback_after_queue",
        "contention_queued_duration_seconds",
        "context_at_fallback_by_percentile",
        "decode_speed",
        "denial_attribution",
        "dispatch_denied",
        "engine_cross_check",
        "errors",
        "errors_by_provider_model",
        "errors_by_root_cause",
        "errors_by_type",
        "fallback_attribution",
        "fallback_events",
        "fallback_rate",
        "fallback_sessions",
        "gpu_busy",
        "hold_cycle_routing_skip_events",
        "hourly_activity",
        "hourly_session_classification",
        "local_admission_admit",
        "local_admission_by_rate_bucket",
        "local_admission_by_token_band",
        "local_admission_inert_admit",
        "local_admission_reject",
        "local_admission_reject_enforced",
        "local_busy",
        "local_evictions",
        "local_evictions_after_acceptance",
        "local_evictions_after_acceptance_by_reason",
        "local_idle_admit",
        "local_only_sessions",
        "local_prefill",
        "local_requests",
        "local_turn_coverage",
        "low_priority_sessions",
        "performance_metrics",
        "performance_metrics_counts",
        "prefill_budget_refusals",
        "prefill_deadline_events",
        "prefill_deadline_events_by_class",
        "prefill_eta_error",
        "prompt_eval_speed",
        "provider_context_skips",
        "provider_exhausted_errors",
        "recommendations",
        "remote_only_sessions",
        "remote_requests",
        "residency_decisions",
        "residency_evicted_denials",
        "residency_measured_decisions",
        "residency_resident_admits",
        "residency_tenant_limit_denials",
        "residency_unmeasured_reasons",
        "sessions",
        "standard_sessions",
        "status_capacity_hint",
        "streams_with_usage",
        "streams_without_usage",
        "streams_without_usage_by_provider",
        "total_requests",
        "ttft",
        "unattributed_events",
        "upstream_status_503_errors",
        "wasted_compute",
        "wasted_prefill_tokens",
        "window_end",
        "window_start",
    }
)

#: Types of the pre-change keys that must not change. Only the stable,
#: data-independent keys are pinned; the ``None``-or-container keys
#: (``gpu_busy``, ``local_busy``, ``ttft``, ...) are covered by the key-set
#: superset assertion instead.
PRE_CHANGE_KEY_TYPES = {
    "window_start": "str",
    "window_end": "str",
    "fallback_rate": "float",
    "residency_decisions": "int",
    "residency_resident_admits": "int",
    "residency_evicted_denials": "int",
    "residency_tenant_limit_denials": "int",
    "residency_measured_decisions": "int",
    "residency_unmeasured_reasons": "dict",
    "local_evictions": "int",
    "local_evictions_after_acceptance": "int",
    "local_evictions_after_acceptance_by_reason": "dict",
    "prefill_deadline_events": "int",
    "prefill_budget_refusals": "int",
    "local_admission_reject": "int",
    "wasted_prefill_tokens": "int",
}
