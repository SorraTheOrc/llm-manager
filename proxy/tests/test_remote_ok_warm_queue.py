"""Warm-cache ``remote-ok`` waits for local capacity before remote fallback.

LP-0MXW0AKJB000VA4E. A ``remote-ok`` request whose session has measured warm
local-cache evidence enters the contention queue and waits up to
``remote_ok_warm_queue_max_wait_seconds`` (shipped default 45 s) before
falling back remote. Cold, unmeasured, oversized and queue-depth-exempt rows
keep their existing behaviour.

**Mode-dependent budgets** (parent LP-0MXW1GQPZ004MCRN, test child
LP-0MXZASPYG003QBNC): the wait budget is selected at warm-queue entry from
the existing cheap-window determination — standard mode (outside
``server.priority_window``) keeps the shipped 45 s
``remote_ok_warm_queue_max_wait_seconds`` budget, low mode (inside the
window) uses the shipped 300 s ``remote_ok_warm_queue_max_wait_seconds_low``
budget. The mode and budget are fixed at first entry: a wait that crosses a
window boundary keeps the entry-selected budget.

Red-first encoding (the repository convention — see
``test_abandoned_local_dispatch.py``): every assertion pinning behaviour that
does not exist yet is marked ``pytest.mark.xfail(strict=True)`` so this
test-only item lands on ``dev`` with a green suite. ``strict`` makes the
assertion fail the suite the moment it starts passing, so the paired
implementation items (LP-0MXZASTRD000SYOG budget/config keys,
LP-0MXZASXZQ003I6QM log attribution) cannot forget to remove the marker.
Controls that already hold run unmarked and keep the never-wait / regression
rows green.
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

from proxy import contention_queue, measured_prefill, prefill_eta, priority

MODEL = "Qwen3"
LOCAL_PREFERRED = "local-preferred"
REMOTE_OK = "remote-ok"
WARM_WAIT_KEY = "remote_ok_warm_queue_max_wait_seconds"
LOW_WARM_WAIT_KEY = "remote_ok_warm_queue_max_wait_seconds_low"

#: The mode labels the attribution contract logs (LP-0MXZASXZQ003I6QM).
MODE_STANDARD = "standard"
MODE_LOW = "low"

#: The explicit window every mode test configures (the shipped default is
#: the same 01:00-10:00 window, but the boundary cases pin it explicitly).
_WINDOW_01_10 = {"priority_window": {"start": "01:00", "end": "10:00"}}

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


@pytest.fixture(autouse=True)
def _standard_mode_clock():
    """Freeze the cheap-window clock at 12:00 (standard mode) for every test.

    The mode-dependent warm-queue budget reads ``proxy.priority``'s clock
    (``in_cheap_window``, shipped window 01:00-10:00 local). Tests that assume
    the standard 45 s key must not flip to the low-mode 300 s budget depending
    on when the suite runs; the mode/window tests override this with their own
    ``support.frozen_window_clock(...)`` (nested patches restore cleanly).
    """
    with support.frozen_window_clock(12, 0):
        yield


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
    """AC4: both keys, both defaults, zero disable, documented + restart.

    LP-0MXZAT28K004EK7O extends the single-mode docs contract to the
    two-mode budget: both keys and defaults pinned in config.yaml, the
    mode predicate, the entry-fixed budget and both rollback paths
    documented in routing.md and the config comments.
    """
    assert (
        router._get_remote_ok_warm_queue_max_wait_seconds({}) == 45.0
    )
    assert router._get_remote_ok_warm_queue_max_wait_seconds({WARM_WAIT_KEY: 12.5}) == 12.5
    assert router._get_remote_ok_warm_queue_max_wait_seconds({WARM_WAIT_KEY: 0}) == 0.0

    root = Path(__file__).resolve().parents[2]
    config_text = (root / "proxy" / "config.yaml").read_text()
    shipped = yaml.safe_load(config_text)
    assert shipped["server"][WARM_WAIT_KEY] == 45
    assert shipped["server"][LOW_WARM_WAIT_KEY] == 300
    docs = (root / "proxy" / "docs" / "routing.md").read_text()
    lowered = docs.lower()
    for token in (
        WARM_WAIT_KEY,
        LOW_WARM_WAIT_KEY,
        "45",
        "300",
        "restart",
        "rollback",
        "high",
        # Mode predicate: the cheap window, its half-open semantics and
        # the entry-fixed budget (LP-0MXZASTRD000SYOG).
        "priority_window",
        "half-open",
        "fixed at",
        # A daytime ``X-Priority: low`` header does not select the low
        # budget — only the window does.
        "x-priority: low",
    ):
        assert token in lowered
    # Both rollback paths are documented, in the config comments and in
    # the routing docs.
    for rollback in (
        f"Rollback: {WARM_WAIT_KEY}: 0",
        f"Rollback: {LOW_WARM_WAIT_KEY}: 0",
    ):
        assert rollback in config_text
    for rollback in (f"{WARM_WAIT_KEY}: 0", f"{LOW_WARM_WAIT_KEY}: 0"):
        assert rollback in lowered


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


# ═════════════════════════════════════════════════════════════════════════════
# Mode-dependent warm-queue budgets — parent LP-0MXW1GQPZ004MCRN AC1-AC6
#
# The assertions below pin the mode selection, the boundary semantics, the
# low-mode config keys and the mode/budget attribution that LP-0MXZASTRD000SYOG
# (budget + config) and LP-0MXZASXZQ003I6QM (logging) land. Both children have
# landed, so all markers are off and every assertion is pinned green.
# ═════════════════════════════════════════════════════════════════════════════

class _FreeSlots:
    """``_get_local_concurrency_info`` stand-in with a free local slot."""

    def __call__(self, config, endpoint=None):
        return (0, 1)


def _warm_queue_entry_line(caplog) -> dict:
    """The ``contention_queue_wait`` entry line's ``key=value`` fields."""
    lines = [
        m for m in _messages(caplog) if m.startswith("contention_queue_wait ")
    ]
    assert len(lines) == 1, (
        f"expected exactly one warm-queue entry line, got {lines!r}"
    )
    return dict(_KV_RE.findall(lines[0]))


def _assert_warm_attribution(fields: dict, *, mode: str, budget_s: float) -> None:
    """Pin the two attribution fields a warm-queue line must carry."""
    assert fields.get("warm_queue_mode") == mode, (
        f"expected warm_queue_mode={mode!r}, got {fields!r}"
    )
    assert "warm_queue_budget_s" in fields, f"missing warm_queue_budget_s: {fields!r}"
    assert abs(float(fields["warm_queue_budget_s"]) - budget_s) < 0.011, (
        f"expected warm_queue_budget_s≈{budget_s}, got {fields!r}"
    )


async def _issue_warm_wait_then_local(row, session: str, cfg: dict, *, priority: str = "high"):
    """Issue a warm remote-ok request; free the slot once it has queued.

    The request enters the contention queue (depth 1), then the busy slot is
    released, so the wait-then-local path serves it without spending the
    budget — the mode/budget selection is observable on the entry line at
    any budget size.
    """
    controller = support.matrix._MutableConcurrency(1, 1)
    with patch.object(support.matrix, "_MutableConcurrency", lambda *a: controller):
        task = asyncio.create_task(
            support.issue(
                row,
                preference=REMOTE_OK,
                session_id=session,
                config=cfg,
                priority=priority,
            )
        )
        for _ in range(200):
            if contention_queue.queue_depth() > 0:
                break
            await asyncio.sleep(0.005)
        assert contention_queue.queue_depth() == 1, "warm remote-ok must queue"
        controller.active = 0
        await contention_queue.wake_all()
        return await asyncio.wait_for(task, timeout=10)


# ── Window-boundary controls (existing in_cheap_window semantics) ────────────
# These pin the half-open ``[start, end)`` / overnight-wrap semantics the
# warm-queue mode selection must reuse — green today, unchanged by the mode
# children (parent assumption: "the wait budget is chosen from the proxy's
# existing low-mode determination; no second clock/window mechanism").


@pytest.mark.parametrize(
    ("hour", "minute", "second", "in_window"),
    [
        (0, 59, 59, False),  # just before window start
        (1, 0, 0, True),  # at window start (inclusive)
        (5, 30, 0, True),  # inside the window
        (9, 59, 59, True),  # just before window end
        (10, 0, 0, False),  # at window end (exclusive)
    ],
)
def test_cheap_window_boundary_semantics_are_half_open(hour, minute, second, in_window):
    # ``in_cheap_window`` takes the server section directly, the same shape
    # the warm-queue mode selection will pass it.
    server_cfg = dict(_WINDOW_01_10)
    with support.frozen_window_clock(hour, minute, second):
        assert priority.in_cheap_window(server_cfg) is in_window


def test_cheap_window_wraps_across_midnight():
    server_cfg = {"priority_window": {"start": "22:00", "end": "06:00"}}
    with support.frozen_window_clock(23, 0) as clock:
        assert priority.in_cheap_window(server_cfg) is True
        clock.move_to(3, 0)
        assert priority.in_cheap_window(server_cfg) is True
        clock.move_to(6, 0)
        assert priority.in_cheap_window(server_cfg) is False
        clock.move_to(21, 59)
        assert priority.in_cheap_window(server_cfg) is False


def test_cheap_window_disabled_never_selects_low_mode():
    server_cfg = {
        "priority_window": {"enabled": False, "start": "01:00", "end": "10:00"}
    }
    with support.frozen_window_clock(5, 0):
        assert priority.in_cheap_window(server_cfg) is False


# ── Config contract: the low-mode key ────────────────────────────────────────


def test_low_mode_warm_queue_config_default_custom_zero_and_clamp():
    """AC3: low key default 300, custom bound, 0 disables, guardrail clamp."""
    resolve_low = router._get_remote_ok_warm_queue_max_wait_seconds_low
    assert resolve_low({}) == 300.0
    assert resolve_low({LOW_WARM_WAIT_KEY: 120.0}) == 120.0
    assert resolve_low({LOW_WARM_WAIT_KEY: 0}) == 0.0
    assert resolve_low({LOW_WARM_WAIT_KEY: -5}) == 0.0
    # Same parse/clamp rules as the standard key: bounded to the session
    # guardrail ceiling.
    assert (
        resolve_low(
            {LOW_WARM_WAIT_KEY: 99_999, "session_guardrail_max_runtime_seconds": 600}
        )
        == 600.0
    )


def test_shipped_config_carries_the_low_mode_key():
    """AC3: config.yaml ships the low-mode key beside the standard one."""
    root = Path(__file__).resolve().parents[2]
    shipped = yaml.safe_load((root / "proxy" / "config.yaml").read_text())
    assert shipped["server"][WARM_WAIT_KEY] == 45
    assert shipped["server"][LOW_WARM_WAIT_KEY] == 300


# ── Mode budget defaults: 45 s standard, 300 s low ───────────────────────────


def test_mode_budget_defaults_are_45_standard_and_300_low():
    """AC1/AC2: the resolved budget follows the window mode.

    Standard mode (outside the window) keeps the shipped 45 s budget —
    including the already-spent remainder deduction — and low mode (inside)
    uses the shipped 300 s budget.
    """
    cfg = {"server": {}}
    with support.frozen_window_clock(12, 0):
        assert provider._remote_ok_warm_queue_budget_seconds(cfg, 0.0) == 45.0
        assert provider._remote_ok_warm_queue_budget_seconds(cfg, 10.0) == 35.0
    with support.frozen_window_clock(5, 0):
        assert provider._remote_ok_warm_queue_budget_seconds(cfg, 0.0) == 300.0
        assert provider._remote_ok_warm_queue_budget_seconds(cfg, 10.0) == 290.0


# ── End-to-end mode selection through the dispatch path ──────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hour", "minute", "request_priority", "expected_mode", "expected_budget"),
    [
        # Shipped defaults: 45 s outside the window, 300 s inside it.
        (12, 0, "high", MODE_STANDARD, 45.0),
        (5, 0, "high", MODE_LOW, 300.0),
        # A daytime ``low`` header does not select the low budget: the mode
        # comes from the window, not the request priority.
        (12, 0, "low", MODE_STANDARD, 45.0),
    ],
)
async def test_warm_remote_ok_default_budget_follows_the_window_mode(
    caplog, hour, minute, request_priority, expected_mode, expected_budget
):
    """AC1/AC2: wait-then-local serve with the shipped per-mode default."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = f"sess-mode-{expected_mode}-{request_priority}-{hour:02d}"
    _seed_measured_warm(session)
    cfg = _config(row)  # shipped defaults for both keys

    with support.frozen_window_clock(hour, minute):
        result, calls, request = await _issue_warm_wait_then_local(
            row, session, cfg, priority=request_priority
        )

    assert result.status_code == 200
    assert calls == ["local"], f"expected local serve, got {calls}"
    assert support.route_of(result) == "local"
    assert support.queue_wait_of(request) > 0.0
    _assert_warm_attribution(
        _warm_queue_entry_line(caplog),
        mode=expected_mode,
        budget_s=expected_budget,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hour", "minute", "second", "expected_mode"),
    [
        (0, 59, 59, MODE_STANDARD),  # just before window start
        (1, 0, 0, MODE_LOW),  # at window start (inclusive)
        (5, 30, 0, MODE_LOW),  # inside the window
        (9, 59, 59, MODE_LOW),  # just before window end
        (10, 0, 0, MODE_STANDARD),  # at window end (exclusive)
    ],
)
async def test_warm_queue_mode_boundary_selection(
    caplog, hour, minute, second, expected_mode
):
    """AC2: the entry instant selects the mode at the window boundaries.

    Distinct per-mode budgets (1.5 s standard / 2.5 s low) make the selected
    mode observable on the entry line's ``warm_queue_budget_s``.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = f"sess-boundary-{hour:02d}{minute:02d}{second:02d}"
    _seed_measured_warm(session)
    cfg = _config(
        row,
        **_WINDOW_01_10,
        **{WARM_WAIT_KEY: 1.5, LOW_WARM_WAIT_KEY: 2.5},
    )
    expected_budget = 1.5 if expected_mode == MODE_STANDARD else 2.5

    with support.frozen_window_clock(hour, minute, second):
        result, calls, _request = await _issue_warm_wait_then_local(
            row, session, cfg
        )

    assert result.status_code == 200 and calls == ["local"]
    _assert_warm_attribution(
        _warm_queue_entry_line(caplog),
        mode=expected_mode,
        budget_s=expected_budget,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "entry_time",
        "cross_time",
        "entry_mode",
        "entry_budget",
        "budgets",
    ),
    [
        # Standard entry crosses *into* the window: the 0.5 s standard budget
        # must expire, never extend to the 300 s low budget.
        (
            (0, 59, 30),
            (1, 0, 30),
            MODE_STANDARD,
            0.5,
            {WARM_WAIT_KEY: 0.5, LOW_WARM_WAIT_KEY: 300.0},
        ),
        # Low entry crosses *out of* the window: the 0.5 s low budget must
        # expire, never extend to the 300 s standard budget.
        (
            (9, 59, 30),
            (10, 0, 30),
            MODE_LOW,
            0.5,
            {WARM_WAIT_KEY: 300.0, LOW_WARM_WAIT_KEY: 0.5},
        ),
    ],
)
async def test_warm_queue_wait_crossing_a_window_boundary_keeps_the_entry_budget(
    caplog, entry_time, cross_time, entry_mode, entry_budget, budgets
):
    """AC2: the mode/budget are fixed at first entry, not re-chosen mid-wait."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = f"sess-cross-{entry_time[0]:02d}{entry_time[1]:02d}"
    _seed_measured_warm(session)
    cfg = _config(row, **_WINDOW_01_10, **budgets)

    controller = support.matrix._MutableConcurrency(1, 1)
    with support.frozen_window_clock(*entry_time) as clock, patch.object(
        support.matrix, "_MutableConcurrency", lambda *a: controller
    ):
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
        # The window changes *while* the request waits. A re-evaluating
        # implementation would swap budgets here and this wait would hang;
        # the entry-selected budget must expire instead.
        clock.move_to(*cross_time)
        result, calls, _request = await asyncio.wait_for(task, timeout=5)

    assert result.status_code == 200
    assert calls == ["remote"], (
        "the entry-selected budget must expire to remote, not extend to the "
        f"other mode's budget ({calls!r})"
    )
    _assert_warm_attribution(
        _warm_queue_entry_line(caplog), mode=entry_mode, budget_s=entry_budget
    )
    resolved = _line_starting(caplog, "local_preference_resolved ")
    _assert_warm_attribution(resolved, mode=entry_mode, budget_s=entry_budget)


@pytest.mark.asyncio
async def test_low_mode_expiry_falls_remote_without_429(caplog):
    """AC1/AC3: low-mode expiry falls through remote as remote-ok, never 429."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = "sess-low-expiry"
    _seed_measured_warm(session)
    cfg = _config(
        row,
        **_WINDOW_01_10,
        **{WARM_WAIT_KEY: 0.05, LOW_WARM_WAIT_KEY: 0.06},
    )

    with support.frozen_window_clock(5, 0):
        result, calls, _request = await support.issue(
            row,
            preference=REMOTE_OK,
            session_id=session,
            config=cfg,
            priority="high",
        )

    assert result.status_code == 200, (
        "a low-mode expiry must fall through remote, never return a 429; "
        f"got {result.status_code}"
    )
    assert calls == ["remote"]
    assert support.route_of(result) == "remote"
    _assert_warm_attribution(
        _warm_queue_entry_line(caplog), mode=MODE_LOW, budget_s=0.06
    )
    resolved = _line_starting(caplog, "local_preference_resolved ")
    assert resolved.get("queued") == "true"
    assert _queue_fallback_line(caplog)


@pytest.mark.asyncio
async def test_low_mode_zero_disables_the_warm_queue_in_low_mode_only(caplog):
    """AC3: ``0`` in the active mode disables the warm queue there only."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = "sess-low-zero"
    _seed_measured_warm(session)
    cfg = _config(
        row,
        **_WINDOW_01_10,
        **{WARM_WAIT_KEY: 0.05, LOW_WARM_WAIT_KEY: 0},
    )

    # Inside the window the low budget is 0: no warm queue entry at all.
    with support.frozen_window_clock(5, 0):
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
        m.startswith("contention_queue_wait ") for m in _messages(caplog)
    ), "a low-mode 0 budget must not enter the warm queue"
    assert "queued" not in _line_starting(caplog, "local_preference_resolved ")

    # Outside the window the same config still uses the standard budget.
    caplog.clear()
    with support.frozen_window_clock(12, 0):
        result, calls, _request = await support.issue(
            row,
            preference=REMOTE_OK,
            session_id=session,
            config=cfg,
            priority="high",
        )
    assert result.status_code == 200 and calls == ["remote"]
    assert (
        _line_starting(caplog, "local_preference_resolved ").get("queued")
        == "true"
    )


# ── Regression controls (parent AC6): unchanged by the mode children ────────


@pytest.mark.asyncio
async def test_warm_remote_ok_free_slot_serves_local_without_queue(caplog):
    """AC6: a free local slot serves the warm request directly, unqueued."""
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = "sess-warm-free-slot"
    _seed_measured_warm(session)
    cfg = _config(row, **{WARM_WAIT_KEY: 1.0})

    with patch.object(
        support.matrix, "_MutableConcurrency", lambda *a: _FreeSlots()
    ):
        result, calls, _request = await support.issue(
            row,
            preference=REMOTE_OK,
            session_id=session,
            config=cfg,
            priority="high",
        )

    assert result.status_code == 200
    assert calls == ["local"]
    assert support.route_of(result) == "local"
    assert not any(
        m.startswith("contention_queue_wait ") for m in _messages(caplog)
    ), "a free slot must not pull the request through the contention queue"
    assert "queued" not in _line_starting(caplog, "local_preference_resolved ")


@pytest.mark.asyncio
async def test_local_preferred_warm_request_never_claims_remote_ok_attribution(caplog):
    """AC6: the warm remote-ok attribution never leaks to pin-local clients.

    A ``local-preferred`` request with measured warmth follows the ordinary
    pin/deferral rules (pinned in their own suites — the own-record exclusion
    lives in ``test_own_record_non_occupancy_predicate.py`` and the
    ``test_local_concurrency_own_record_guards.py`` family); the remote-ok
    queued attribution must stay exclusive to ``remote-ok`` requests.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    row = _busy_row()
    session = "sess-local-preferred-warm"
    _seed_measured_warm(session)
    cfg = _config(row, **{WARM_WAIT_KEY: 0.05})

    result, calls, _request = await support.issue(
        row,
        preference=LOCAL_PREFERRED,
        session_id=session,
        config=cfg,
        priority="medium",
    )

    assert result.status_code in (200, 429), (
        f"unexpected status {result.status_code}; a pin-local client is "
        "served locally or deferred, never an error"
    )
    resolved = _line_starting(caplog, "local_preference_resolved ")
    assert resolved.get("preference") == LOCAL_PREFERRED
    assert "queued" not in resolved, (
        "the remote-ok queued attribution must never appear on a "
        "local-preferred request"
    )
    assert "queued_duration_s" not in resolved
