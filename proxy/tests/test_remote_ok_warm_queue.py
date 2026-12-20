"""Warm-cache ``remote-ok`` waits for local capacity before remote fallback.

LP-0MXW0AKJB000VA4E. A ``remote-ok`` request whose session has measured warm
local-cache evidence enters the contention queue and waits up to
``remote_ok_warm_queue_max_wait_seconds`` (shipped default 45 s) before
falling back remote. Cold, unmeasured, oversized and queue-depth-exempt rows
keep their existing behaviour.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from unittest.mock import AsyncMock, patch

import local_preference_v2_support as support
import proxy.provider as provider
import proxy.router as router
import pytest
import yaml
from proxy.measured_prefill import MeasuredPrefill

from proxy import contention_queue, measured_prefill, prefill_eta

MODEL = "Qwen3"
LOCAL_PREFERRED = "local-preferred"
REMOTE_OK = "remote-ok"
WARM_WAIT_KEY = "remote_ok_warm_queue_max_wait_seconds"

_KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")
_QUEUED_DURATION_RE = re.compile(r"queued_duration=([\d.]+)s")


@pytest.fixture(autouse=True)
def _isolated_warm_state():
    """Isolate the measured-prefill and cached-ratio stores per test."""
    support.reset_state()
    saved_ratios = dict(provider._last_cached_ratio)
    saved_sources = dict(provider._cached_ratio_source)
    saved_measured = dict(measured_prefill._measured_prefill)
    try:
        yield
    finally:
        provider._last_cached_ratio.clear()
        provider._last_cached_ratio.update(saved_ratios)
        provider._cached_ratio_source.clear()
        provider._cached_ratio_source.update(saved_sources)
        measured_prefill._measured_prefill.clear()
        measured_prefill._measured_prefill.update(saved_measured)
        support.reset_state()


def _seed_measured_warm(
    session_id: str,
    *,
    total: int = 37_987,
    cache: int = 35_788,
    model: str = MODEL,
) -> None:
    measured_prefill.set_measured_prefill(
        model,
        session_id,
        MeasuredPrefill(
            total=total,
            cache=cache,
            processed=total - cache,
            time_ms=1200.0,
        ),
    )


def _seed_cached_ratio(session_id: str, ratio: float, *, source: str = "usage") -> None:
    provider.set_cached_ratio(MODEL, session_id, ratio, source=source)


def _messages(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def _line_starting(caplog, prefix: str) -> dict[str, str]:
    lines = [m for m in _messages(caplog) if m.startswith(prefix)]
    assert len(lines) == 1, f"expected exactly one {prefix!r} line, got {lines!r}"
    return dict(_KV_RE.findall(lines[0]))


def _queue_fallback_line(caplog) -> str:
    lines = [
        m
        for m in _messages(caplog)
        if m.startswith("contention_queue_fallback_after_queue ")
    ]
    assert len(lines) == 1, f"expected one queue fallback line, got {lines!r}"
    return lines[0]


def _row(trigger: str):
    return support.matrix._row(trigger)


def _busy_row(trigger: str = "queue_wait_expiry"):
    return _row(trigger)


def _config(row, **server_overrides):
    return support.config_for(row, server_overrides=server_overrides)


@pytest.mark.asyncio
async def test_warm_remote_ok_wait_then_local_serves_locally(caplog):
    """AC1: a slot freed inside the budget serves the warm request locally."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = "sess-warm-wait-then-local"
    _seed_measured_warm(session)
    controller = support.matrix._MutableConcurrency(1, 1)
    cfg = _config(row, **{WARM_WAIT_KEY: 2.0})

    with patch.object(support.matrix, "_MutableConcurrency", lambda *a: controller):
        task = asyncio.create_task(
            support.issue(
                row,
                preference=REMOTE_OK,
                session_id=session,
                config=cfg,
                priority="high",
            )
        )
        for _ in range(200):
            if contention_queue.queue_depth() > 0:
                break
            await asyncio.sleep(0.005)
        assert contention_queue.queue_depth() == 1, "warm remote-ok must queue"
        controller.active = 0
        await contention_queue.wake_all()
        result, calls, request = await asyncio.wait_for(task, timeout=5)

    assert result.status_code == 200
    assert calls == ["local"], f"expected local serve, got {calls}"
    assert support.route_of(result) == "local"
    assert support.queue_wait_of(request) > 0.0


@pytest.mark.asyncio
async def test_warm_remote_ok_wait_expiry_falls_remote_without_429(caplog):
    """AC1/AC2/AC3: expiry goes remote as remote-ok, never a local-capacity 429."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = "sess-warm-expiry"
    _seed_measured_warm(session)
    cfg = _config(row, **{WARM_WAIT_KEY: 0.05})

    result, calls, _request = await support.issue(
        row,
        preference=REMOTE_OK,
        session_id=session,
        config=cfg,
        priority="high",
    )

    assert result.status_code == 200, (
        "a remote-ok expiry must fall through remote, never return a 429; "
        f"got {result.status_code}"
    )
    assert calls == ["remote"]
    assert support.route_of(result) == "remote"

    fallback = _queue_fallback_line(caplog)
    fallback_fields = dict(_KV_RE.findall(fallback))
    assert fallback_fields["preference"] == REMOTE_OK
    assert "queued_duration" in fallback_fields
    measured_s = float(_QUEUED_DURATION_RE.search(fallback).group(1))

    resolved = _line_starting(caplog, "local_preference_resolved ")
    assert resolved["preference"] == REMOTE_OK
    assert resolved["outcome"] == "remote"
    assert resolved["queued"] == "true"
    assert abs(float(resolved["queued_duration_s"]) - measured_s) < 0.011


@pytest.mark.asyncio
async def test_cold_or_unmeasured_remote_ok_steps_remote_without_queued_claim(caplog):
    """AC3/AC5: no measured warmth -> immediate remote, no queued logging."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    cfg = _config(row, **{WARM_WAIT_KEY: 1.0})

    result, calls, _request = await support.issue(
        row,
        preference=REMOTE_OK,
        session_id="sess-unmeasured",
        config=cfg,
        priority="high",
    )

    assert result.status_code == 200
    assert calls == ["remote"]
    assert not any(
        m.startswith("contention_queue_fallback_after_queue ")
        for m in _messages(caplog)
    ), "a non-warm remote-ok must not enter the contention queue"
    resolved = _line_starting(caplog, "local_preference_resolved ")
    assert "queued" not in resolved
    assert "queued_duration_s" not in resolved


@pytest.mark.asyncio
async def test_measured_cold_and_predicted_only_ratios_are_not_warm(caplog):
    """AC5/AC6: measured cold and predicted/restored ratios are not warm."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    cfg = _config(row, **{WARM_WAIT_KEY: 1.0})

    _seed_measured_warm("sess-measured-cold", total=37_987, cache=0)
    _seed_cached_ratio("sess-restored", 0.98, source="restored")
    _seed_cached_ratio("sess-saved", 0.98, source="save")
    _seed_cached_ratio("sess-usage-zero", 0.0, source="usage")

    for session in (
        "sess-measured-cold",
        "sess-restored",
        "sess-saved",
        "sess-usage-zero",
    ):
        caplog.clear()
        result, calls, _request = await support.issue(
            row,
            preference=REMOTE_OK,
            session_id=session,
            config=cfg,
            priority="high",
        )
        assert result.status_code == 200 and calls == ["remote"]
        assert not any(
            m.startswith("contention_queue_fallback_after_queue ")
            for m in _messages(caplog)
        ), f"{session}: non-measured/cold evidence must not queue"
        resolved = _line_starting(caplog, "local_preference_resolved ")
        assert "queued" not in resolved


@pytest.mark.asyncio
async def test_warm_prompt_growing_two_k_tokens_is_eligible(caplog):
    """AC6: a measured warm 35k->37k prefix is eligible to wait."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = "sess-warm-35k-37k"
    _seed_measured_warm(session, total=37_987, cache=35_788)
    cfg = _config(row, **{WARM_WAIT_KEY: 0.05})

    result, calls, _request = await support.issue(
        row,
        preference=REMOTE_OK,
        session_id=session,
        config=cfg,
        priority="medium",
    )

    assert result.status_code == 200 and calls == ["remote"]
    resolved = _line_starting(caplog, "local_preference_resolved ")
    assert resolved.get("queued") == "true"
    assert _queue_fallback_line(caplog)


@pytest.mark.asyncio
async def test_cached_ratio_usage_evidence_is_warm(caplog):
    """AC6: existing measured cached-ratio (usage source) proves warmth."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = "sess-warm-cached-ratio"
    _seed_cached_ratio(session, 0.96, source="usage")
    cfg = _config(row, **{WARM_WAIT_KEY: 0.05})

    result, calls, _request = await support.issue(
        row,
        preference=REMOTE_OK,
        session_id=session,
        config=cfg,
        priority="medium",
    )

    assert result.status_code == 200 and calls == ["remote"]
    resolved = _line_starting(caplog, "local_preference_resolved ")
    assert resolved.get("queued") == "true"


@pytest.mark.asyncio
async def test_warm_high_priority_waits_but_cold_high_steps_remote(caplog):
    """AC7: warm high queues; non-warm high keeps immediate remote."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    cfg = _config(row, **{WARM_WAIT_KEY: 0.05})
    _seed_measured_warm("sess-high-warm")

    result, calls, _request = await support.issue(
        row,
        preference=REMOTE_OK,
        session_id="sess-high-warm",
        config=cfg,
        priority="high",
    )
    assert result.status_code == 200 and calls == ["remote"]
    assert _line_starting(caplog, "local_preference_resolved ").get("queued") == "true"

    caplog.clear()
    result, calls, _request = await support.issue(
        row,
        preference=REMOTE_OK,
        session_id="sess-high-cold",
        config=cfg,
        priority="high",
    )
    assert result.status_code == 200 and calls == ["remote"]
    assert not any(
        m.startswith("contention_queue_fallback_after_queue ")
        for m in _messages(caplog)
    )
    assert "queued" not in _line_starting(caplog, "local_preference_resolved ")


@pytest.mark.asyncio
async def test_warm_remote_ok_waits_even_when_queue_depth_is_full(caplog):
    """AC8: a full depth cap does not bounce a warm remote-ok immediately."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _row("queue_depth_cap")
    session = "sess-warm-full-depth"
    _seed_measured_warm(session)
    cfg = _config(row, **{WARM_WAIT_KEY: 0.05})

    result, calls, _request = await support.issue(
        row,
        preference=REMOTE_OK,
        session_id=session,
        config=cfg,
        priority="medium",
    )

    assert result.status_code == 200 and calls == ["remote"]
    fallback = _queue_fallback_line(caplog)
    assert "cause=queue_depth_exceeded" not in fallback, (
        "warm remote-ok must not be refused by the depth cap"
    )
    assert "queued_duration=0.00s" not in fallback, (
        "full depth must still let the warm request wait its budget"
    )
    resolved = _line_starting(caplog, "local_preference_resolved ")
    assert resolved.get("queued") == "true"


@pytest.mark.asyncio
async def test_zero_config_disables_warm_queue(caplog):
    """AC4: 0 restores today's immediate remote-ok fall-through."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = "sess-warm-disabled"
    _seed_measured_warm(session)
    cfg = _config(row, **{WARM_WAIT_KEY: 0})

    result, calls, _request = await support.issue(
        row,
        preference=REMOTE_OK,
        session_id=session,
        config=cfg,
        priority="high",
    )

    assert result.status_code == 200 and calls == ["remote"]
    assert not any(
        m.startswith("contention_queue_fallback_after_queue ")
        for m in _messages(caplog)
    )
    assert "queued" not in _line_starting(caplog, "local_preference_resolved ")


def test_warm_queue_config_default_custom_zero_and_docs():
    """AC4: default 45, custom bound, zero disable, documented + restart."""
    assert (
        router._get_remote_ok_warm_queue_max_wait_seconds({}) == 45.0
    )
    assert router._get_remote_ok_warm_queue_max_wait_seconds({WARM_WAIT_KEY: 12.5}) == 12.5
    assert router._get_remote_ok_warm_queue_max_wait_seconds({WARM_WAIT_KEY: 0}) == 0.0

    root = Path(__file__).resolve().parents[2]
    shipped = yaml.safe_load((root / "proxy" / "config.yaml").read_text())
    assert shipped["server"][WARM_WAIT_KEY] == 45
    docs = (root / "proxy" / "docs" / "routing.md").read_text()
    lowered = docs.lower()
    for token in (WARM_WAIT_KEY, "45", "restart", "rollback", "high"):
        assert token in lowered


def test_warm_budget_is_independent_of_global_queue_wait_cap():
    """Warm remote-ok budget is not capped by the 30 s global queue cap."""
    cfg = {
        "server": {
            "contention_queue_max_wait_seconds": 30,
            WARM_WAIT_KEY: 45,
        }
    }
    assert provider._remote_ok_warm_queue_budget_seconds(cfg, 0.0) == 45.0
    assert provider._remote_ok_warm_queue_budget_seconds(cfg, 10.0) == 35.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason", ["prefill_budget_exceeded", "prefill_eta_exceeds_capacity"]
)
async def test_too_large_admission_verdicts_do_not_wait(reason, caplog):
    """AC5: too_large admission verdicts keep immediate remote fallback."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = f"sess-too-large-{reason}"
    _seed_measured_warm(session)
    cfg = _config(row, **{WARM_WAIT_KEY: 1.0})

    decision = prefill_eta.AdmissionDecision(
        admit=False,
        reason=reason,
        eta_prefill_seconds=99.0,
        budget_seconds=30.0,
        policy="reject",
        calibrated=True,
        samples=10,
        new_tokens=50_000,
        estimated_tokens=37_987,
        budget_tokens=25_000,
    )
    with patch(
        "proxy.provider._prefill_admission_guard",
        new=AsyncMock(return_value=decision),
    ):
        result, calls, _request = await support.issue(
            row,
            preference=REMOTE_OK,
            session_id=session,
            config=cfg,
            priority="high",
        )

    assert result.status_code == 200 and calls == ["remote"]
    assert not any(
        m.startswith("contention_queue_fallback_after_queue ")
        for m in _messages(caplog)
    )
    assert "queued" not in _line_starting(caplog, "local_preference_resolved ")


@pytest.mark.asyncio
async def test_context_too_large_keeps_immediate_remote_fallback(caplog):
    """AC5: context_too_large never queues even with measured warmth."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = "sess-warm-context-too-large"
    _seed_measured_warm(session)
    cfg = _config(row, **{WARM_WAIT_KEY: 1.0})

    with patch(
        "proxy.provider._should_skip_local",
        lambda *a, **k: (True, "context_too_large"),
    ):
        result, calls, _request = await support.issue(
            row,
            preference=REMOTE_OK,
            session_id=session,
            config=cfg,
            priority="high",
        )

    assert result.status_code == 200 and calls == ["remote"]
    assert not any(
        m.startswith("contention_queue_fallback_after_queue ")
        for m in _messages(caplog)
    )
    assert "queued" not in _line_starting(caplog, "local_preference_resolved ")


def test_priority_profile_exposes_warm_remote_ok_exception():
    """AC7: the high priority profile exposes the warm remote-ok exception."""
    from proxy.priority import priority_routing_profile

    prof = priority_routing_profile("high", {})
    assert prof["queue"] is False
    assert prof.get("warm_remote_ok_queue") is True
