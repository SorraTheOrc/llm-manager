"""Precise local-refusal attribution on the outcome and fallback lines.

LP-0MXUAJQ0I0089QB8: a local refusal that falls back remote must be readable
from one log line. The per-request ``local_preference_resolved`` line and the
``Fallback triggered`` line keep the coarse ``reason=local_admission_guard``
token (byte-compatible for existing consumers) and add the precise
``governing_reason=`` plus the token counts the refusal compared
(``estimated_tokens=``, ``new_tokens=``, ``budget_tokens=``).

Covers:
- the recorded-case formatting fixture (a guard decision carrying
  ``estimated_tokens=34219``, ``new_tokens=34215``, ``budget_tokens=25000``);
- end-to-end ``prefill_budget_exceeded`` and ``eta_exceeds_budget_direct``
  guard refusals;
- an end-to-end non-guard skip (``resident_prefix_insufficient``);
- isolation: a remote-to-remote fallback never inherits the local refusal
  fields recorded earlier in the same turn.
"""

from __future__ import annotations

import logging
import re
from unittest.mock import patch

import proxy.provider as provider
import pytest
from test_local_admission_guard import (
    _DummyRequest,
    _guard_patches,
    _MutableConcurrency,
    _ok_response,
    _parse_verdict_kv,
    _queue_cfg,
    _seed_calibration,
)

from proxy import prefill_eta

MODEL_CONFIG = {
    "name": "Qwen",
    "providers": [
        {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
        {
            "name": "remote-fallback",
            "type": "remote",
            "endpoint": "https://api.example.com/v1",
        },
    ],
}

_KV_RE = re.compile(r"(\w+)=(\S+)")


def _messages(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def _line_starting(caplog, prefix: str) -> str:
    lines = [m for m in _messages(caplog) if m.startswith(prefix)]
    assert len(lines) == 1, f"expected exactly one {prefix!r} line; got {lines!r}"
    return lines[0]


def _fallback_line(caplog, *, to: str) -> str:
    lines = [
        m
        for m in _messages(caplog)
        if m.startswith("Fallback triggered ") and f"to={to}," in m
    ]
    assert len(lines) == 1, (
        f"expected exactly one fallback line to {to}; got {lines!r}"
    )
    return lines[0]


def _assert_attribution(
    fields: dict[str, str],
    *,
    reason: str | None = None,
    governing_reason: str,
    estimated_tokens: int,
    new_tokens: int,
    budget_tokens: int | None = None,
) -> None:
    if reason is not None:
        assert fields.get("reason") == reason, (
            f"the coarse reason token must stay for existing consumers; got {fields!r}"
        )
    assert fields.get("governing_reason") == governing_reason, (
        f"expected governing_reason={governing_reason}; got {fields!r}"
    )
    assert fields.get("estimated_tokens") == str(estimated_tokens), (
        f"the current context size must be on the line; got {fields!r}"
    )
    assert fields.get("new_tokens") == str(new_tokens), (
        f"the estimated new tokens must be on the line; got {fields!r}"
    )
    if budget_tokens is not None:
        assert fields.get("budget_tokens") == str(budget_tokens), (
            f"the budget bound must be on the line; got {fields!r}"
        )


def test_recorded_case_guard_decision_reports_governing_reason_and_numbers(caplog):
    """Recorded-case fixture: all three numbers on the guard, outcome and fallback lines."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    decision = prefill_eta.AdmissionDecision(
        admit=False,
        reason="prefill_budget_exceeded",
        eta_prefill_seconds=None,
        budget_seconds=60.0,
        policy="reject",
        calibrated=False,
        samples=0,
        new_tokens=34215,
        estimated_tokens=34219,
        budget_tokens=25000,
    )
    prefill_eta.record_guard_decision(
        decision, provider="local-qwen", session_id="sess-recorded", model="Qwen"
    )
    guard = _parse_verdict_kv(_line_starting(caplog, "local_admission_guard "))
    assert guard.get("reason") == "prefill_budget_exceeded"
    assert guard.get("estimated_tokens") == "34219"
    assert guard.get("new_tokens") == "34215"
    assert guard.get("budget_tokens") == "25000"

    request = _DummyRequest(headers={"x-session-id": "sess-recorded"})
    request._local_admission_decision = decision
    provider._note_local_fallback_reason(request, "local_admission_guard")
    provider._stamp_local_routing_outcome(
        request, provider.LOCAL_ROUTING_OUTCOME_REMOTE
    )
    response = _ok_response()
    response.headers["X-Provider"] = "remote-fallback"
    provider._log_local_preference_resolved(response, request, MODEL_CONFIG)

    outcome = _parse_verdict_kv(
        _line_starting(caplog, "local_preference_resolved ")
    )
    _assert_attribution(
        outcome,
        reason="local_admission_guard",
        governing_reason="prefill_budget_exceeded",
        estimated_tokens=34219,
        new_tokens=34215,
        budget_tokens=25000,
    )

    evidence = provider._fallback_evidence(
        "sess-recorded", "local_admission_guard", request=request
    )
    fallback_fields = {
        match.group(1): match.group(2) for match in _KV_RE.finditer(evidence)
    }
    _assert_attribution(
        fallback_fields,
        governing_reason="prefill_budget_exceeded",
        estimated_tokens=34219,
        new_tokens=34215,
        budget_tokens=25000,
    )
    assert fallback_fields.get("session") == "sess-recorded"


def test_recorded_case_fallback_line_carries_reason_and_attribution(caplog):
    """The full ``Fallback triggered`` line names the coarse reason plus the precise evidence."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    decision = prefill_eta.AdmissionDecision(
        admit=False,
        reason="prefill_budget_exceeded",
        eta_prefill_seconds=None,
        budget_seconds=60.0,
        policy="reject",
        calibrated=False,
        samples=0,
        new_tokens=34215,
        estimated_tokens=34219,
        budget_tokens=25000,
    )
    request = _DummyRequest(headers={"x-session-id": "sess-recorded"})
    request._local_admission_decision = decision
    provider._note_local_fallback_reason(request, "local_admission_guard")
    provider._record_attempt(
        [], provider="local-qwen", type="local", status="local_admission_reject",
        reason="prefill_budget_exceeded",
    )
    provider._build_fallback_success_response(
        _ok_response(),
        "remote-fallback",
        "remote",
        [],
        "local-qwen",
        "local_admission_guard",
        "v1/chat/completions",
        session_id="sess-recorded",
        request=request,
    )
    fields = _parse_verdict_kv(_fallback_line(caplog, to="remote-fallback"))
    _assert_attribution(
        fields,
        reason="local_admission_guard",
        governing_reason="prefill_budget_exceeded",
        estimated_tokens=34219,
        new_tokens=34215,
        budget_tokens=25000,
    )


def test_remote_to_remote_fallback_does_not_inherit_local_refusal_fields():
    """Only a fallback whose reason matches the recorded local refusal gets the fields."""
    request = _DummyRequest(headers={"x-session-id": "sess-remote"})
    request._local_admission_decision = prefill_eta.AdmissionDecision(
        admit=False,
        reason="prefill_budget_exceeded",
        eta_prefill_seconds=None,
        budget_seconds=60.0,
        policy="reject",
        calibrated=False,
        samples=0,
        new_tokens=34215,
        estimated_tokens=34219,
        budget_tokens=25000,
    )
    provider._note_local_fallback_reason(request, "local_admission_guard")

    evidence = provider._fallback_evidence("sess-remote", "HTTP 502", request=request)
    assert "governing_reason=" not in evidence
    assert "estimated_tokens=" not in evidence
    assert "new_tokens=" not in evidence
    assert "budget_tokens=" not in evidence


@pytest.mark.asyncio
async def test_prefill_budget_exceeded_fallback_logs_governing_reason_and_tokens(caplog):
    """End-to-end guard refusal -> remote fallback names the precise bound and numbers."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=34_219),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"x-session-id": "sess-budget"}),
            "v1/chat/completions",
            MODEL_CONFIG,
            _queue_cfg(local_cold_prefill_budget_tokens=25_000),
        )

    assert result.status_code == 200
    assert calls == ["remote"]

    guard = _parse_verdict_kv(_line_starting(caplog, "local_admission_guard "))
    assert guard.get("reason") == "prefill_budget_exceeded"
    assert guard.get("estimated_tokens") == "34219"
    assert guard.get("budget_tokens") == "25000"
    new_tokens = int(guard["new_tokens"])

    outcome = _parse_verdict_kv(
        _line_starting(caplog, "local_preference_resolved ")
    )
    _assert_attribution(
        outcome,
        reason="local_admission_guard",
        governing_reason="prefill_budget_exceeded",
        estimated_tokens=34219,
        new_tokens=new_tokens,
        budget_tokens=25000,
    )

    fallback = _parse_verdict_kv(_fallback_line(caplog, to="remote-fallback"))
    _assert_attribution(
        fallback,
        reason="local_admission_guard",
        governing_reason="prefill_budget_exceeded",
        estimated_tokens=34219,
        new_tokens=new_tokens,
        budget_tokens=25000,
    )


@pytest.mark.asyncio
async def test_eta_exceeds_budget_direct_fallback_logs_precise_governing_reason(caplog):
    """The direct-guard label ``eta_exceeds_budget_direct`` survives onto both lines."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration(tokens=100_000, ms_per_token=3.9)
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=100_000),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"x-session-id": "sess-direct"}),
            "v1/chat/completions",
            MODEL_CONFIG,
            _queue_cfg(),
        )

    assert result.status_code == 200
    assert calls == ["remote"]

    guard = _parse_verdict_kv(_line_starting(caplog, "local_admission_guard "))
    assert guard.get("reason") == "eta_exceeds_budget_direct"
    assert guard.get("estimated_tokens") == "100000"
    new_tokens = int(guard["new_tokens"])

    outcome = _parse_verdict_kv(
        _line_starting(caplog, "local_preference_resolved ")
    )
    _assert_attribution(
        outcome,
        reason="local_admission_guard",
        governing_reason="eta_exceeds_budget_direct",
        estimated_tokens=100_000,
        new_tokens=new_tokens,
    )

    fallback = _parse_verdict_kv(_fallback_line(caplog, to="remote-fallback"))
    _assert_attribution(
        fallback,
        reason="local_admission_guard",
        governing_reason="eta_exceeds_budget_direct",
        estimated_tokens=100_000,
        new_tokens=new_tokens,
    )


@pytest.mark.asyncio
async def test_non_guard_skip_logs_precise_reason_and_token_counts(caplog):
    """A non-guard skip (``resident_prefix_insufficient``) carries both token counts."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(
            tokens=20_000,
            cached_ratio=0.5,
            skip_reason="resident_prefix_insufficient",
        ),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"x-session-id": "sess-prefix"}),
            "v1/chat/completions",
            MODEL_CONFIG,
            _queue_cfg(),
        )

    assert result.status_code == 200
    assert calls == ["remote"]

    outcome = _parse_verdict_kv(
        _line_starting(caplog, "local_preference_resolved ")
    )
    _assert_attribution(
        outcome,
        reason="resident_prefix_insufficient",
        governing_reason="resident_prefix_insufficient",
        estimated_tokens=20_000,
        new_tokens=10_000,
    )

    fallback = _parse_verdict_kv(_fallback_line(caplog, to="remote-fallback"))
    _assert_attribution(
        fallback,
        reason="resident_prefix_insufficient",
        governing_reason="resident_prefix_insufficient",
        estimated_tokens=20_000,
        new_tokens=10_000,
    )
