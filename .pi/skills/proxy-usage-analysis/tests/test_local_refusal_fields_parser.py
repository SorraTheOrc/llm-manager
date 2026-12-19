"""Parser compatibility for the additive local-refusal attribution fields.

LP-0MXUAJQ0I0089QB8: ``Fallback triggered`` lines now carry
``governing_reason=`` plus the token counts the local refusal compared
(``estimated_tokens=`` / ``new_tokens=`` / ``budget_tokens=``) after the
existing ``session=`` / ``attempt=`` evidence. Pre-change lines must keep
parsing with the new fields ``None``; the guard line's additive
``estimated_tokens=`` must parse too.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import log_parser  # noqa: E402


def test_fallback_line_parses_governing_reason_and_token_counts():
    line = (
        "2026-12-19 12:00:00,000 - INFO - Fallback triggered for "
        "model=v1/chat/completions, from=local-qwen, to=remote-fallback, "
        "reason=local_admission_guard session=sess-a attempt=1 "
        "governing_reason=prefill_budget_exceeded estimated_tokens=34219 "
        "new_tokens=34215 budget_tokens=25000 turn=abcd1234"
    )
    event = log_parser.parse_log_line(line)
    assert event is not None
    assert event.kind == "fallback"
    assert event.reason == "local_admission_guard"
    assert event.governing_reason == "prefill_budget_exceeded"
    assert event.estimated_tokens == 34219
    assert event.new_tokens == 34215
    assert event.budget_tokens == 25000
    assert event.session == "sess-a"
    assert event.attempt_index == 1
    assert event.turn == "abcd1234"


def test_legacy_fallback_line_keeps_parsing_with_new_fields_absent():
    line = (
        "2026-12-19 12:00:00,000 - INFO - Fallback triggered for "
        "model=v1/chat/completions, from=local-qwen, to=remote-fallback, "
        "reason=local_admission_guard session=sess-legacy attempt=2"
    )
    event = log_parser.parse_log_line(line)
    assert event is not None
    assert event.kind == "fallback"
    assert event.reason == "local_admission_guard"
    assert event.governing_reason is None
    assert event.estimated_tokens is None
    assert event.new_tokens is None
    assert event.budget_tokens is None
    assert event.session == "sess-legacy"
    assert event.attempt_index == 2


def test_guard_line_parses_additive_estimated_tokens():
    line = (
        "2026-12-19 12:00:00,000 - INFO - local_admission_guard "
        "decision=reject reason=prefill_budget_exceeded enforced=true "
        "eta_prefill_s=0.0 budget_s=60.0 new_tokens=34215 "
        "estimated_tokens=34219 budget_tokens=25000 provider=local-qwen "
        "model=Qwen session=sess-a"
    )
    event = log_parser.parse_log_line(line)
    assert event is not None
    assert event.kind == "local_admission_guard"
    assert event.reason == "prefill_budget_exceeded"
    assert event.estimated_tokens == 34219
    assert event.new_tokens == 34215
    assert event.budget_tokens == 25000
