"""Residency-retention effectiveness section — red-first contract.

Work item **LP-0MW3GK8MX003LLMH** (test-first slice for parent
**LP-0MVZ9TQX4000DPTS** AC7 and AC9). This module is the **definition of done**
for the report-renderer slice that follows: it pins the
``## Residency retention effectiveness`` section and the pre-change baseline
captured in :mod:`tests.residency_retention_baseline`.

Two specs, two roles:

- :func:`test_report_renders_the_residency_retention_effectiveness_section` is
  **red today** (the section does not exist) and is marked
  ``xfail(strict=True)`` naming this work item — the repository's red-first
  encoding. ``strict`` matters twice: the renderer slice cannot land without
  removing the marker, and a later regression that deletes the section cannot
  pass silently (an xfail that starts passing is a failure, not a warning).
- :func:`test_summary_json_key_set_is_additive` is a **guard**: it holds today
  and must keep holding across the change, so the renderer may only *add*
  ``summary_to_json`` keys. The parent AC9 comparison reads that JSON, so a
  renamed/removed/retyped key is a broken handoff even if the Markdown looks
  right.

The numbers asserted here are the pinned baseline values, not a live window.
No test reads a proxy log or the archived report — CI has neither.
"""

from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregation  # noqa: E402
import bucketing  # noqa: E402
import log_parser  # noqa: E402
import reporting  # noqa: E402

from tests import residency_retention_baseline as baseline  # noqa: E402

WINDOW_START = datetime(2026, 11, 1, 11, 9, 7)
WINDOW_END = datetime(2026, 11, 2, 11, 9, 7)

#: The slot geometry the analysed window ran; only used for the report's
#: config-driven sections and never asserted on here.
CONFIG = {"session_slot_pool_size": 2, "local_model_ctx_size": 262144}

TS = "2026-11-01 12:00:00,000"

# --- Residency decisions (one per class the section must distinguish) -------

RESIDENT_ADMIT = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=admit n_past_actual=49103 estimated_tokens=49103 "
    "reuse_ratio=1.0000 measurement=measured slot_owner_session=sess-a "
    "residency_source=measured_last_dispatch min_ratio=0.50 tenants=2 "
    "occupants=1 session=sess-a"
)
EVICTED_WITH_PREFIX = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=resident_prefix_insufficient n_past_actual=738 "
    "estimated_tokens=49103 reuse_ratio=0.0150 measurement=measured "
    "slot_owner_session=sess-b residency_source=measured_last_dispatch "
    "min_ratio=0.50 tenants=2 occupants=2 session=sess-b"
)
EVICTED_NO_SLOT = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=resident_prefix_insufficient n_past_actual=none "
    "estimated_tokens=49103 reuse_ratio=none measurement=unavailable:no_slot "
    "slot_owner_session=sess-b residency_source=non_resident min_ratio=0.50 "
    "tenants=2 occupants=2 session=sess-c"
)
UNMEASURED_STALE_VIEW = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=admit n_past_actual=none estimated_tokens=49103 "
    "reuse_ratio=none measurement=unavailable:stale_view "
    "slot_owner_session=sess-b residency_source=unknown min_ratio=0.50 "
    "tenants=2 occupants=2 session=sess-d"
)
TENANT_LIMIT = (
    f"{TS} - INFO - routing_resident_prefix provider=local model=Qwen3 "
    "decision=tenant_limit n_past_actual=none estimated_tokens=49103 "
    "reuse_ratio=none measurement=unavailable:no_slot "
    "slot_owner_session=sess-b residency_source=non_resident min_ratio=0.50 "
    "tenants=2 occupants=2 session=sess-e"
)

# --- Post-acceptance evictions (both a defect and a waste signal) -----------

POST_ACCEPTANCE_PREFILL_DEADLINE = (
    f"{TS} - ERROR - local_eviction_after_acceptance session=sess-a "
    "reason=prefill_deadline estimated_tokens=40000 new_tokens=39500 "
    "eta_prefill_s=148.1 elapsed_s=92.4 slot_id=1 llama_task_id=unknown "
    "endpoint=default"
)
POST_ACCEPTANCE_WATCHDOG = (
    f"{TS} - ERROR - local_eviction_after_acceptance session=sess-a "
    "reason=no_progress_watchdog estimated_tokens=40000 new_tokens=39500 "
    "eta_prefill_s=unknown elapsed_s=181.0 slot_id=1 llama_task_id=unknown "
    "endpoint=default"
)
#: Every baseline cause is present in this window, so a renderer that lists only
#: the window's causes still has to name each one the baseline compares against.
POST_ACCEPTANCE_CACHED_DEFICIT = (
    f"{TS} - ERROR - local_eviction_after_acceptance session=sess-a "
    "reason=measured_cache_deficit estimated_tokens=40000 new_tokens=150 "
    "eta_prefill_s=148.1 elapsed_s=12.0 slot_id=1 llama_task_id=unknown "
    "endpoint=default"
)
POST_ACCEPTANCE_IDLE_TIMEOUT = (
    f"{TS} - ERROR - local_eviction_after_acceptance session=sess-a "
    "reason=idle_timeout estimated_tokens=40000 new_tokens=39500 "
    "eta_prefill_s=unknown elapsed_s=300.0 slot_id=1 llama_task_id=unknown "
    "endpoint=default"
)
POST_ACCEPTANCE_LEASE_EVICTED = (
    f"{TS} - ERROR - local_eviction_after_acceptance session=sess-a "
    "reason=lease_evicted estimated_tokens=40000 new_tokens=39500 "
    "eta_prefill_s=unknown elapsed_s=0.0 slot_id=1 llama_task_id=unknown "
    "endpoint=default"
)

# --- Admission guard and routing-skip evidence ------------------------------

GUARD_ETA_REFUSAL = (
    f"{TS} - INFO - local_admission_guard decision=reject "
    "reason=eta_exceeds_budget enforced=true eta_prefill_s=468.0 "
    "budget_s=120.0 priority=low policy=reject model=Qwen3 samples=12 "
    "provider=local-qwen3 session=sess-a"
)
ROUTING_SKIP_INSUFFICIENT = (
    f"{TS} - INFO - routing_skip_local provider=local-qwen3 model=Qwen3 "
    "estimated_tokens=50000 cold_threshold=39594 warm_threshold=39594 "
    "new_tokens=50000 cached_ratio=0.02 reason=resident_prefix_insufficient "
    "→ skipping local, routing to next remote provider session=sess-b"
)

# --- Local throughput -------------------------------------------------------

LOCAL_STREAM_STARTED = (
    f"{TS} - INFO - Stream started: provider=local model=Qwen3 session=sess-a "
    "request=[{'type': 'text', 'text': 'warm the slot'}]"
)
LOCAL_STREAM_FINISHED = (
    f"{TS} - INFO - Stream finished: reason=stop tokens=30000/200/30200 "
    "session=sess-a provider=local model=Qwen3 "
    "request=[{'type': 'text', 'text': 'warm the slot'}]"
)

LINES = [
    RESIDENT_ADMIT,
    EVICTED_WITH_PREFIX,
    EVICTED_NO_SLOT,
    UNMEASURED_STALE_VIEW,
    TENANT_LIMIT,
    POST_ACCEPTANCE_PREFILL_DEADLINE,
    POST_ACCEPTANCE_WATCHDOG,
    POST_ACCEPTANCE_CACHED_DEFICIT,
    POST_ACCEPTANCE_IDLE_TIMEOUT,
    POST_ACCEPTANCE_LEASE_EVICTED,
    GUARD_ETA_REFUSAL,
    ROUTING_SKIP_INSUFFICIENT,
    LOCAL_STREAM_STARTED,
    LOCAL_STREAM_FINISHED,
]


def _summary() -> aggregation.AnalysisResult:
    events = [
        event
        for event in (log_parser.parse_log_line(line) for line in LINES)
        if event is not None
    ]
    schedule = bucketing.schedule_from_entries([("23:59", 8), ("10:00", 6)])
    return aggregation.aggregate(events, WINDOW_START, WINDOW_END, schedule)


def _section(report: str, heading: str) -> str:
    """Return the lines under *heading*, up to the next level-2 heading."""
    lines = report.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.strip() == heading), None
    )
    assert start is not None, f"{heading!r} section is missing from the report"
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return "\n".join(lines[start:end])


def _normalise_label(text: str) -> str:
    """Compare labels regardless of markup: code spans, ``_`` and ``-``."""
    text = re.sub(r"[`_]", " ", text).replace("-", " ").lower()
    return " ".join(text.split())


def _row_for(section: str, label: str) -> str | None:
    wanted = _normalise_label(label)
    for line in section.splitlines():
        if line.lstrip().startswith("|") and wanted in _normalise_label(line):
            return line
    return None


def _digits(text: str) -> str:
    """Drop thousands separators and whitespace so token matching is shape-free."""
    return re.sub(r"[\s,]", "", text)


def _has_token(text: str, token: str) -> bool:
    return re.search(
        rf"(?<![\d.]){re.escape(token)}(?![\d.])", _digits(text)
    ) is not None


@pytest.mark.xfail(
    strict=True,
    reason=(
        "LP-0MW3GK8MX003LLMH: test-first slice — the "
        "'## Residency retention effectiveness' renderer does not exist yet; "
        "the report-renderer slice turns this green and must remove this marker."
    ),
)
def test_report_renders_the_residency_retention_effectiveness_section(tmp_path):
    """AC9: the report renders every field against the pinned baseline.

    The nine fields (measured-ratio share, resident admits, evicted denials,
    post-acceptance evictions by cause, within-budget ETA/deadline refusals,
    ``resident_prefix_insufficient`` skips, wasted prefill tokens, local tokens
    processed, GPU busy) each carry a **baseline column**, and the
    post-acceptance causes stay individually addressable.
    """
    assert len(baseline.BASELINE_FIELDS) == 9, "nine AC9 fields must be pinned"

    report = reporting.build_report(
        _summary(),
        CONFIG,
        metrics_state=tmp_path / "performance_metrics_state.yaml",
    )
    section = _section(report, baseline.SECTION_HEADING)

    assert re.search(r"baseline", section, re.I), (
        "the section must carry a baseline column"
    )

    for field in baseline.BASELINE_FIELDS:
        row = _row_for(section, field.label)
        assert row is not None, f"no table row renders the {field.label!r} field"
        for token in field.tokens:
            assert _has_token(row, token), (
                f"the {field.label!r} row is missing baseline "
                f"{field.baseline!r}: {row!r}"
            )

    for reason in baseline.POST_ACCEPTANCE_EVICTIONS_BY_REASON:
        assert reason in section, (
            f"post-acceptance evictions must be broken down by cause; "
            f"{reason!r} is missing from the section"
        )


def test_summary_json_key_set_is_additive():
    """AC9/additive: the JSON summary only ever grows.

    The downstream comparison (LP-0MVZ9U8E7007AXPL) reads ``summary_to_json``,
    so the renderer slice may add keys but must not rename, remove or retype
    any pre-change key. A Markdown-only change is not enough.
    """
    payload = reporting.summary_to_json(_summary())

    missing = baseline.PRE_CHANGE_SUMMARY_KEYS - set(payload)
    assert not missing, f"pre-change summary key(s) disappeared: {sorted(missing)}"

    for key, expected_type in baseline.PRE_CHANGE_KEY_TYPES.items():
        assert key in payload, f"pre-change key {key!r} disappeared"
        assert type(payload[key]).__name__ == expected_type, (
            f"pre-change key {key!r} was retyped: "
            f"expected {expected_type}, got {type(payload[key]).__name__}"
        )
