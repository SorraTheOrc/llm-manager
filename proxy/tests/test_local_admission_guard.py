
"""Prefill-ETA admission guard wiring (LP-0MVGDUV5E005UWBQ).

The guard sits at the contention-queue decision point (``provider.py``): when
the projected prefill cannot finish inside the caller's wait budget the request
is refused *immediately* and falls through to the next provider instead of
parking in the queue for up to the full budget.

Covered acceptance criteria:

- AC3: ETA above budget ⇒ immediate refusal (no queueing) + retryable status
  with ``Retry-After`` when the chain is exhausted; ETA within budget ⇒ the
  queue behaves exactly as today; ``high`` priority still never queues;
  missing calibration ⇒ today's behaviour unchanged.
- AC5: a 90 %-cached 100k prompt is still admitted (and queued) because its
  ``new_tokens`` term is small.

Also pins the per-reason retry contract for ``reason=prefill_budget_exceeded``
(LP-0MVQ239VQ001RXZ0, AC1 of LP-0MVNTT4X8009IO2X): a prompt that is
permanently over the flat cold-prefill cap must NOT advertise ``Retry-After``.

The ETA/occupancy reasons take the opposite treatment (LP-0MVQ23A6S007DVDM,
AC2/AC4 of LP-0MVNTT4X8009IO2X): waiting *does* help, so each refusal must
advertise ``ceil(projected_wait_seconds - budget_seconds)`` (min 1 s, capped)
as ``Retry-After`` together with an absolute ``retry_at`` and the admission
token evidence.

The final section (LP-0MVQ23AGI006JNH4, AC6/AC7 of LP-0MVNTT4X8009IO2X) pins
the same contract as a single table across **every** refusal reason — status,
``Retry-After``/``retry_at`` presence-or-absence, reason naming and the token
evidence — plus a dedicated cooldown case whose timer must come from the real
cooldown remainder rather than the ETA formula.

Both builders resolve their retry story through the single reason→timing
decision ``provider._refusal_retry_timing()`` (LP-0MVQ23API001UOET), so the two
refusal paths cannot drift apart.

The capacity-verdict slice (LP-0MVSMRSU5001JTMT, parent AC2/AC3/AC4) extends
that contract to the *kind* of refusal: the 429 body and the single
``local_only_refused`` line must both name the verdict from
``admission_reserve.local_capacity_verdict`` — ``deferrable`` when waiting can
help, ``too_large`` when the request exceeds the local serving envelope — while
retry timing and every pre-existing field stay untouched.

The free-slot over-budget slice (LP-0MVT3TB6800010XO) pins what a client
observes on the **direct** path: a prompt above the flat cold-prefill cap is
refused without a timer (``retryable: false``, compaction guidance, token
evidence) even when a local slot is free, and a too-large pin-local request on
a hybrid chain is promoted to the remote tier instead of refused.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import proxy.observability as observability
import proxy.provider as provider
import proxy.session as session_registry
import pytest
from fastapi import Response
from test_prefill_eta_warm_fit import (
    PINNED_CACHED_RATIO,
    PINNED_NEW_TOKENS,
    PINNED_TOKENS,
    _seed_failure_mode_window,
    _seed_sub_second_warm_window,
)

from proxy import admission_reserve, contention_queue, prefill_eta


class _DummyRequest:
    """Minimal request stub (matches the contention-queue test helpers)."""

    def __init__(self, body: bytes = b'{"model":"test"}', headers=None):
        self._body = body
        self.headers = headers or {}
        self.method = "POST"
        self.url = type("U", (), {"path": "/v1/chat/completions"})()

    async def body(self):
        return self._body


#: The pin-local wire value. The admission guard (queueing, ETA refusal,
#: deferral) is reachable only for this value: since LP-0MVUH9PUU005HVS4 the
#: default is ``remote-ok``, which never waits and whose refusal outcome is
#: therefore unreachable.
PIN_LOCAL_HEADERS = {"X-Local-Preference": "local-preferred"}


class _MutableConcurrency:
    """Mutable ``_get_local_concurrency_info`` stand-in."""

    def __init__(self, active: int = 1, max_: int = 1):
        self.active = active
        self.max = max_

    def __call__(self, config, endpoint=None) -> tuple[int, int]:
        return (self.active, self.max)


def _ok_response() -> Response:
    return Response(
        content=json.dumps({"choices": [{"message": {"content": "ok"}}]}),
        status_code=200,
        media_type="application/json",
    )


def _queue_cfg(**server_overrides) -> dict:
    server = {
        "session_slot_pool_size": 1,
        "contention_queue_policy": "queue",
        "contention_queue_max_wait_seconds": 60,
        "contention_queue_max_depth": 4,
        # Isolate the BUDGET bound in this file: the deadline bound
        # (LP-0MVKUKEU80022C3U) is covered by tests/test_prefill_eta_deadline.py.
        "local_prefill_deadline_seconds": 0,
    }
    server.update(server_overrides)
    return {"provider_cooldown_seconds": 60, "server": server}


@pytest.fixture(autouse=True)
def _clean_state():
    contention_queue.reset()
    prefill_eta.reset()
    yield
    contention_queue.reset()
    prefill_eta.reset()


@pytest.fixture
def mixed_model_config():
    return {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {
                "name": "remote-fallback",
                "type": "remote",
                "endpoint": "https://api.example.com/v1",
            },
        ],
        "aliases": ["hybrid*"],
    }


def _seed_calibration(tokens: int = 100_000, ms_per_token: float = 3.9) -> None:
    for _ in range(6):
        prefill_eta.record_dispatch_sample(
            "Qwen3", tokens, 0.0, tokens * ms_per_token
        )
        # Q410 AC2 re-basis: the seeded profile is a genuinely-cold dispatch,
        # so it also feeds the cold window (processed = tokens) — a cold large
        # prompt is priced from the cold window only.
        prefill_eta.record_cold_measured_sample(
            "Qwen3", tokens, 0.0, tokens, tokens * ms_per_token
        )


@contextmanager
def _guard_patches(
    tokens: int,
    cached_ratio: float = 0.0,
    skip_reason: str | None = None,
    measured_n_past: int | None = None,
):
    """Patch the estimate pipeline so the guard costs a known prompt size.

    *skip_reason* forces the local-eligibility gate to skip the local entry
    with that reason (used to reach the non-admission skip paths), and leaves
    today's ``(False, None)`` admission untouched when omitted.

    *measured_n_past* stubs the residency resolver with a measured resident
    prefix for this prompt (LP-0MWM0CT2J006H0RX): without it an unmeasured
    prompt is priced conservatively whole-cold, so a warm-ETA fixture must
    supply measured residency for the warm price it is asserting.
    """
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "proxy.provider._estimate_effective_prompt_tokens_for_routing",
                new=AsyncMock(return_value=tokens),
            )
        )
        stack.enter_context(
            patch("proxy.provider._get_tokenizer_for_model", lambda *_: (None, 1.0))
        )
        stack.enter_context(
            patch(
                "proxy.provider._should_skip_local",
                lambda *a, **k: (skip_reason is not None, skip_reason),
            )
        )
        stack.enter_context(
            patch("proxy.provider._get_cached_ratio", lambda *_: cached_ratio)
        )
        if measured_n_past is not None:
            stack.enter_context(
                patch(
                    "proxy.provider._resolve_eta_residency",
                    return_value=(measured_n_past, None),
                )
            )
        yield


# ---------------------------------------------------------------------------
# AC3: ETA above the budget ⇒ immediate refusal
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_eta_above_budget_refuses_immediately_without_queueing(
    mixed_model_config, caplog
):
    """A pin-local request over the budget is refused, never queued.

    Since LP-0MVUH9PUU005HVS4 the *fall-through* variant of this shape belongs
    to the ``remote-ok`` default (which never waits); the guard's refusal is
    reachable only for a pin-local client, and it is an immediate ``429`` with
    no dispatch and no queue state.
    """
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
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=100_000),
    ):
        started = time.monotonic()
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
            "v1/chat/completions",
            mixed_model_config,
            _queue_cfg(),
        )
        elapsed = time.monotonic() - started

    assert result.status_code == 429, "a pin-local refusal is a retryable 429"
    assert calls == [], "a refused request must never dispatch or wait local"
    assert elapsed < 2.0, "the refusal must be immediate (no queue wait)"
    assert contention_queue.queue_depth() == 0

    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard decision=reject" in messages
    assert "eta_prefill_s=" in messages
    assert "budget_s=" in messages
    assert "contention_queue_wait" not in messages, "must not enter the queue"
    assert "contention_queue_fallback_after_queue" not in messages


@pytest.mark.asyncio
async def test_refused_request_records_eta_diagnostics(mixed_model_config):
    """The refusal is visible in the exhaustion diagnostics (ETA + budget).

    The guard refusal is a pin-local outcome (``refused_local_only``): the
    value holds the request local rather than moving it remote.
    """
    _seed_calibration(tokens=100_000, ms_per_token=3.9)

    with (
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=100_000),
    ):
        action, reason, elapsed = await provider._maybe_queue_for_local_slot(
            _queue_cfg(),
            1,
            1,
            _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
            {},
            {},
            {"name": "local-llama", "llama_model": "Qwen3"},
            "session-1",
            priority="low",
        )

    assert action == "refused_local_only"
    assert reason == "eta_exceeds_budget"
    assert elapsed is None


# ---------------------------------------------------------------------------
# AC3: ETA within the budget ⇒ today's queue behaviour
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_eta_within_budget_still_queues_and_dispatches_local(
    mixed_model_config, caplog
):
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration(tokens=2_000, ms_per_token=3.9)
    concurrency = _MutableConcurrency(1, 1)
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    import asyncio

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", concurrency),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=2_000),
    ):
        task = asyncio.create_task(
            provider.proxy_with_fallback(
                _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
                "v1/chat/completions",
                mixed_model_config,
                _queue_cfg(),
            )
        )
        for _ in range(200):
            if contention_queue.queue_depth() > 0:
                break
            await asyncio.sleep(0.005)
        assert contention_queue.queue_depth() == 1, "admissible request should queue"

        concurrency.active = 0
        await contention_queue.wake_all()
        result = await asyncio.wait_for(task, timeout=5)

    assert result.status_code == 200
    assert calls == ["local"]
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard decision=admit" in messages
    assert "contention_queue_dispatch" in messages


@pytest.mark.asyncio
async def test_warm_cache_prompt_is_admitted_and_queued(mixed_model_config, caplog):
    """AC5 (LP-0MVGDUV5E005UWBQ) under occupancy: a cache-warm prompt stays
    queueable even when the prefill gate is fully occupied (own ETA ~17 s,
    projected wait ~34 s — inside the 60 s budget). With the 120 s budget
    the original fixture (40k tokens) was also admissible; LP-0MVIQ0EXV00673HO
    halved the budget so the prompt was reduced to stay under the new cap."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration(tokens=40_000, ms_per_token=3.9)
    concurrency = _MutableConcurrency(1, 1)
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    import asyncio

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", concurrency),
        patch("proxy.provider.request_priority", return_value="low"),
        # A cache-warm prompt has a measured resident prefix (90 %); an
        # unmeasured prompt is priced conservatively whole-cold instead
        # (LP-0MWM0CT2J006H0RX).
        _guard_patches(tokens=20_000, cached_ratio=0.9, measured_n_past=18_000),
    ):
        task = asyncio.create_task(
            provider.proxy_with_fallback(
                _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
                "v1/chat/completions",
                mixed_model_config,
                _queue_cfg(),
            )
        )
        for _ in range(200):
            if contention_queue.queue_depth() > 0:
                break
            await asyncio.sleep(0.005)
        assert contention_queue.queue_depth() == 1, (
            "a cache-warm prompt must stay admissible under occupancy"
        )

        concurrency.active = 0
        await contention_queue.wake_all()
        result = await asyncio.wait_for(task, timeout=5)

    assert result.status_code == 200
    assert calls == ["local"]
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard decision=admit" in messages


@pytest.mark.asyncio
async def test_missing_calibration_keeps_queueing_unchanged(
    mixed_model_config, caplog
):
    """AC3: with no calibration the guard is inert and today's queue applies.

    LP-0MVZF4SU10032OZH AC1: the inert admit is now LOGGED
    (``reason=inert_admit reason_inert=insufficient_samples``) so a later
    ``prefill_deadline`` eviction is attributable from the log, but the
    verdict and the queueing behaviour are unchanged.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    concurrency = _MutableConcurrency(1, 1)
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    import asyncio

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", concurrency),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=100_000),
    ):
        task = asyncio.create_task(
            provider.proxy_with_fallback(
                _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
                "v1/chat/completions",
                mixed_model_config,
                _queue_cfg(),
            )
        )
        for _ in range(200):
            if contention_queue.queue_depth() > 0:
                break
            await asyncio.sleep(0.005)
        assert contention_queue.queue_depth() == 1, "uncalibrated guard must not refuse"

        concurrency.active = 0
        await contention_queue.wake_all()
        result = await asyncio.wait_for(task, timeout=5)

    assert result.status_code == 200
    assert calls == ["local"]
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "decision=admit" in messages
    assert "reason=inert_admit" in messages
    assert "reason_inert=insufficient_samples" in messages
    assert "decision=reject" not in messages, "an inert guard must never refuse"


@pytest.mark.asyncio
async def test_observe_policy_never_refuses(mixed_model_config, caplog):
    """``observe`` logs the refusal verdict but keeps queueing."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration(tokens=100_000, ms_per_token=3.9)
    concurrency = _MutableConcurrency(1, 1)
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    import asyncio

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", concurrency),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=100_000),
    ):
        task = asyncio.create_task(
            provider.proxy_with_fallback(
                _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
                "v1/chat/completions",
                mixed_model_config,
                _queue_cfg(local_admission_guard_policy="observe"),
            )
        )
        for _ in range(200):
            if contention_queue.queue_depth() > 0:
                break
            await asyncio.sleep(0.005)
        queued = contention_queue.queue_depth()

        concurrency.active = 0
        await contention_queue.wake_all()
        result = await asyncio.wait_for(task, timeout=5)

    assert queued == 1
    assert result.status_code == 200
    assert calls == ["local"], "observe must keep today's queue-then-dispatch path"
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard decision=reject" in messages
    assert "enforced=false" in messages
    assert "reason=eta_exceeds_budget" in messages


# ---------------------------------------------------------------------------
# AC3 regression guard: high priority never queues
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_high_priority_never_queues_or_waits(mixed_model_config):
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
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="high"),
        _guard_patches(tokens=100_000),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config, _queue_cfg()
        )

    assert result.status_code == 200
    assert calls == ["remote"]
    assert contention_queue.queue_depth() == 0


# ---------------------------------------------------------------------------
# AC3: retryable status when the refused request finds no remote provider
# ---------------------------------------------------------------------------

def test_exhausted_chain_after_refusal_returns_retryable_429_with_retry_after():
    diagnostics = [
        {
            "provider": "local-llama",
            "type": "local",
            "status": "local_admission_reject",
            "reason": "eta_exceeds_budget",
            "eta_prefill_seconds": 468.0,
            "budget_seconds": 60.0,  # halved from 120 (LP-0MVIQ0EXV00673HO)
        }
    ]
    response = provider._build_exhausted_response(
        all_local_slot_exhaustion=False,
        unavailable_providers={},
        diagnostics=diagnostics,
        config=_queue_cfg(),
    )

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "408"  # 468 - 60 = 408
    assert response.headers["X-Local-Admission"] == "reject"
    assert response.headers["X-Local-Admission-Eta"] == "468.0"
    assert response.headers["X-Local-Admission-Budget"] == "60.0"

    payload = json.loads(response.body)
    assert payload["code"] == provider.EXHAUSTION_CODE_LOCAL_ADMISSION
    assert payload["eta_prefill_seconds"] == 468.0
    assert payload["budget_seconds"] == 60.0
    assert payload["retry_after"] == 408
    assert payload["diagnostics"] == diagnostics


def test_generic_exhaustion_is_unchanged_without_a_refusal():
    """Regression: a chain that never hit the guard keeps the generic 503."""
    response = provider._build_exhausted_response(
        all_local_slot_exhaustion=False,
        unavailable_providers={},
        diagnostics=[{"provider": "remote", "status": "HTTP 500"}],
        config=_queue_cfg(),
    )

    assert response.status_code == 503
    assert "X-Local-Admission" not in response.headers
    assert json.loads(response.body)["code"] == provider.EXHAUSTION_CODE_ALL


# ---------------------------------------------------------------------------
# The shipped swept budget is the one the guard refuses against
# (LP-0MVT1146V007WXA4 AC2)
# ---------------------------------------------------------------------------

def test_shipped_swept_budget_drives_the_guard_refusal_payload():
    """The 429 a client sees is priced against the shipped 30 s budget.

    The budget is read from the shipped ``proxy/config.yaml`` through the one
    resolver (``prefill_eta.wait_budget_seconds`` →
    ``_get_contention_queue_config``), so neither the decision nor the
    ``X-Local-Admission-Budget`` header can carry a second, test-local
    constant.
    """
    from config_test_utils import get_merged_config

    # Cache-cold 6k prompt at ~3.9 ms/token ≈ 23.4 s own prefill; behind one
    # occupied gate the projection is ~46.8 s — inside the shipped 120 s
    # deadline and the 25k cold-prefill budget, but past the 30 s wait budget.
    _seed_calibration(tokens=6_000, ms_per_token=3.9)
    config = {
        "provider_cooldown_seconds": 60,
        "server": get_merged_config("fast")["server"],
    }

    decision = prefill_eta.evaluate_admission(
        config, "Qwen3", 6_000, 0.0, "medium", busy_slots=1
    )

    assert decision.reason == "eta_exceeds_budget"
    assert decision.budget_seconds == 30.0

    response = provider._build_exhausted_response(
        all_local_slot_exhaustion=False,
        unavailable_providers={},
        diagnostics=[
            {
                "provider": "local-llama",
                "type": "local",
                "status": "local_admission_reject",
                "reason": decision.reason,
                **provider._local_admission_evidence(decision),
            }
        ],
        config=config,
    )

    assert response.status_code == 429
    assert response.headers["X-Local-Admission"] == "reject"
    assert response.headers["X-Local-Admission-Budget"] == "30.0"
    assert json.loads(response.body)["budget_seconds"] == 30.0


# ---------------------------------------------------------------------------
# Direct (free-slot) dispatch guard (LP-0MVIQ0F8T002FS42)
#
# The queue-entry guard above only runs when every local slot is busy. A
# request that finds a FREE slot used to dispatch with no ETA ceiling, so a
# 40-80k-token prefill that could not finish inside the budget was started
# anyway and abandoned by the caller (baseline: 48 of 606 local dispatches
# had a first byte after >120 s). These tests cover the same decision applied
# one step earlier, on the free-slot path.
# ---------------------------------------------------------------------------

def _free_slot_cfg(**server_overrides) -> dict:
    """Config for the direct-dispatch path: a slot is free (cur < max).

    The deadline bound (LP-0MVKUKEU80022C3U) is disabled here to isolate the
    budget bound — the deadline bound is covered by
    tests/test_prefill_eta_deadline.py.
    """
    return _queue_cfg(**server_overrides)


@pytest.mark.asyncio
async def test_direct_dispatch_refused_when_projected_prefill_exceeds_budget(
    mixed_model_config, caplog
):
    """AC1: a request whose projected prefill exceeds the budget is NEVER
    dispatched locally, including when a local slot is free."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    # Cache-cold 100k prompt at ~3.9 ms/token ≈ 468 s ≫ 60 s budget.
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
        # Free slot: 0 active of 1 — the direct-dispatch path, not the queue.
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=100_000),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config,
            _free_slot_cfg(),
        )

    assert result.status_code == 200
    assert calls == ["remote"], (
        "a free slot must NOT bypass the ETA ceiling: over-budget local "
        "dispatches must fall through to remote"
    )
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard decision=reject" in messages
    assert "reason=eta_exceeds_budget_direct" in messages
    assert "eta_prefill_s=" in messages
    assert "budget_s=" in messages
    assert "contention_queue_wait" not in messages, "must not enter the queue"


@pytest.mark.asyncio
async def test_direct_dispatch_admitted_when_projected_prefill_fits_budget(
    mixed_model_config,
):
    """AC2: a request whose projected prefill fits the budget is still
    dispatched locally on a free slot — no regression for the common case."""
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
        # 10k cold ≈ 47 s < 60 s budget ⇒ admit.
        _guard_patches(tokens=10_000),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config,
            _free_slot_cfg(),
        )

    assert result.status_code == 200
    assert calls == ["local"], "within-budget free-slot dispatch must stay local"


@pytest.mark.asyncio
async def test_direct_dispatch_inert_without_calibration(mixed_model_config, caplog):
    """AC3: cold start — with no estimator samples the guard is inert and the
    free-slot dispatch behaves exactly as today (conservative fail-open)."""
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
        _guard_patches(tokens=100_000),  # no calibration seeded
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config,
            _free_slot_cfg(),
        )

    assert result.status_code == 200
    assert calls == ["local"], "an uncalibrated guard must not refuse local work"
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "reason=eta_exceeds_budget_direct" not in messages


@pytest.mark.asyncio
async def test_direct_dispatch_uses_the_single_wait_budget(mixed_model_config, caplog):
    """AC3/AC4: the direct guard compares against the SAME budget source as
    the queue guard (``contention_queue_max_wait_seconds``) — no second knob.
    Raising the budget admits work the 60 s budget refused."""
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
            _DummyRequest(), "v1/chat/completions", mixed_model_config,
            _free_slot_cfg(contention_queue_max_wait_seconds=600),
        )

    assert result.status_code == 200
    assert calls == ["local"], (
        "the same budget knob must govern the direct path: a 600 s budget "
        "admits the 468 s projection"
    )


@pytest.mark.asyncio
async def test_direct_dispatch_logs_one_labelled_guard_line(mixed_model_config, caplog):
    """AC4: the direct refusal emits exactly ONE guard line, labelled
    ``reason=eta_exceeds_budget_direct free_slot=true`` — it must not be
    double-counted as a queue-entry refusal, and it must carry the ETA and
    budget that drove the decision."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration(tokens=100_000, ms_per_token=3.9)

    async def _local(_req, _path):
        return _ok_response()

    async def _remote(_req, _path, _pc):
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=100_000),
    ):
        await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config,
            _free_slot_cfg(),
        )

    guard_lines = [
        r.getMessage() for r in caplog.records
        if "local_admission_guard decision=" in r.getMessage()
    ]
    assert len(guard_lines) == 1, (
        f"expected exactly one guard line, got {len(guard_lines)}: {guard_lines}"
    )
    line = guard_lines[0]
    assert "decision=reject" in line
    assert "reason=eta_exceeds_budget_direct" in line
    assert "free_slot=true" in line
    assert "eta_prefill_s=" in line
    assert "budget_s=" in line
    # The fallback target is recorded for the operator (AC4): the refusal
    # names the reason and the chain records which provider serves instead.
    assert any(
        "local_admission_guard_direct_fallback" in r.getMessage()
        and "free_slot=true" in r.getMessage()
        for r in caplog.records
    ), "the direct refusal must name its reason at the dispatch point"
    assert any(
        "Fallback triggered" in r.getMessage()
        and "to=remote-fallback" in r.getMessage()
        and "reason=local_admission_guard" in r.getMessage()
        # LP-0MVMBMSWR0036RES: the line now carries session/attempt evidence
        # after ``reason=`` so the fallback is attributable to a session.
        and "session=" in r.getMessage()
        and "attempt=" in r.getMessage()
        for r in caplog.records
    ), "the chosen fallback provider must be logged"


# ---------------------------------------------------------------------------
# AC1 (LP-0MVNTT4X8009IO2X): ``prefill_budget_exceeded`` is NOT time-retryable
#
# Regression pin for the 2026-10-25 11:57:09 UTC refusal: a prompt of 31 246
# new (uncached) tokens against the flat 25 000-token cold-prefill cap was
# answered with ``Retry-After: 1`` / ``"retry_after": 1``. Waiting cannot help
# — the prompt is permanently over a flat cap — so the client backed off seven
# times (up to 2 m 8 s) and then reported the 429 as non-retryable. Both
# refusal builders are covered because either can answer a refused client:
# ``_build_local_only_refusal_response()`` (local-only intent, remote still
# available) and ``_build_local_admission_reject_response()`` (the chain is
# exhausted as well).
#
# TDD red phase removed by LP-0MVQ23API001UOET (reason-aware retry timing) and
# LP-0MVQ23AYQ000CGTW (token evidence): both builders now resolve their retry
# story through ``provider._refusal_retry_timing()``, so these tests fail
# loudly instead of silently xfailing.
# ---------------------------------------------------------------------------

#: The 2026-10-25 incident verdict, verbatim.
INCIDENT_NEW_TOKENS = 31_246
INCIDENT_BUDGET_TOKENS = 25_000


def _cold_budget_cfg(**server_overrides) -> dict:
    """Shipped post-incident admission config: flat 25k cold-prefill cap."""
    return _queue_cfg(
        local_cold_prefill_budget_tokens=INCIDENT_BUDGET_TOKENS,
        **server_overrides,
    )


async def _issue_local_only_prefill_budget_refusal(mixed_model_config) -> tuple:
    """Issue the 2026-10-25 shape: a local-only client over the cold cap.

    A remote provider is available, so falling through to it would silently
    break the client's ``local-only`` intent. Returns ``(response, calls)``.
    """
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
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=INCIDENT_NEW_TOKENS),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"x-local-preference": "local-preferred"}),
            "v1/chat/completions",
            mixed_model_config,
            _cold_budget_cfg(),
        )

    return result, calls


def _assert_prefill_budget_refusal_contract(result) -> dict:
    """Assert the AC1 contract shared by both refusal paths; return the body.

    A refusal whose cause is a permanent over-budget prompt must be explicit
    about the fact that time does not heal it: no ``Retry-After``, an explicit
    ``retryable: false`` / ``retry_after: null``, the token evidence the client
    needs to size a compaction, and a remedy that names compaction.
    """
    assert result.status_code == 429
    assert result.headers.get("Retry-After") is None, (
        "an over-budget prompt is not time-retryable: advertising a delay "
        "invites the retry storm observed on 2026-10-25"
    )

    body = json.loads(result.body)
    assert body.get("retryable") is False
    assert body.get("retry_after") is None
    # AC4 / LP-0MVQ23AYQ000CGTW AC1: even a NOT-time-retryable refusal must
    # carry the token evidence on headers AND body, so a client can decide to
    # compact rather than hammer the proxy (LP-0MVNTT4X8009IO2X AC4 on both
    # refusal builders).
    assert (
        int(result.headers["X-Local-Admission-New-Tokens"]) == INCIDENT_NEW_TOKENS
    ), "the token headers must be present on the over-budget refusal too"
    assert (
        int(result.headers["X-Local-Admission-Budget-Tokens"]) == INCIDENT_BUDGET_TOKENS
    )
    assert body.get("new_tokens") == INCIDENT_NEW_TOKENS, (
        "the refusal must carry the token evidence the client compacts against"
    )
    assert body.get("budget_tokens") == INCIDENT_BUDGET_TOKENS
    assert "compact" in str(body.get("suggested_action") or "").lower(), (
        "the suggested action must name compaction as the remedy"
    )
    return body


@pytest.mark.asyncio
async def test_prefill_budget_exceeded_pin_local_is_promoted_not_refused(
    mixed_model_config,
):
    """The 2026-10-25 shape: a too-large pin-local request is promoted.

    The incident prompt outgrows the local serving envelope, so waiting cannot
    help: the pin is declined and the remote tiers serve the request — no 429,
    no ``Retry-After``, no local-capacity refusal body (LP-0MVSLZY470051ZB2
    AC4; parent AC5). The no-timer contract for this reason still holds on the
    exhaustion path, asserted by
    ``test_prefill_budget_exceeded_exhaustion_refusal_is_not_time_retryable``.
    """
    result, calls = await _issue_local_only_prefill_budget_refusal(
        mixed_model_config
    )

    assert calls == ["remote"], (
        f"a too-large pin-local request must be served by the remote tier; "
        f"got dispatches={calls}"
    )
    assert result.status_code == 200, f"got {result.status_code}"
    assert result.headers.get("X-Local-Route") == "remote"
    assert result.headers.get("Retry-After") is None, (
        "waiting cannot help; the promoted response must not advertise a delay"
    )
    body = json.loads(result.body)
    assert body.get("code") != provider.EXHAUSTION_CODE_LOCAL_ADMISSION, (
        "promotion must not produce a local-capacity refusal"
    )


@pytest.mark.asyncio
async def test_prefill_budget_exceeded_exhaustion_refusal_is_not_time_retryable():
    """The chain is exhausted too: same contract on the exhaustion refusal."""
    local_only_chain = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"}
        ],
        "aliases": ["hybrid*"],
    }

    async def _local(_req, _path):
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=INCIDENT_NEW_TOKENS),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
            "v1/chat/completions",
            local_only_chain,
            _cold_budget_cfg(),
        )

    body = _assert_prefill_budget_refusal_contract(result)
    assert body["code"] == provider.EXHAUSTION_CODE_LOCAL_ADMISSION
    assert body["error"] == "All providers exhausted"
    # AC8 on the queue path: the permanent cold-budget bound keeps its own
    # token here too (the free-slot path is pinned by
    # ``test_direct_free_slot_budget_refusal_keeps_its_reason``).
    assert body["reason"] == "prefill_budget_exceeded"
    assert (
        result.headers.get("X-Local-Fallback-Reason")
        == "prefill_budget_exceeded"
    )


# ---------------------------------------------------------------------------
# LP-0MVQ23AYQ000CGTW: admission token evidence is threaded, never recomputed
#
# AC1 of this item: ``X-Local-Admission-New-Tokens`` /
# ``X-Local-Admission-Budget-Tokens`` must appear on every refusal from both
# builders, and their body equivalents too. AC3: those numbers must be the
# guard decision's own (threaded verbatim from ``_local_admission_decision``
# via ``_local_admission_evidence``), never recomputed by the refusal code.
# The end-to-end cases above show the values equal the priced prompt, which a
# recomputation could reproduce; these builder-level pins hand each builder an
# attempt whose token evidence is deliberately unrelated to its ETA/budget
# fields, so only a threaded value can be echoed — and an evidence-less
# attempt must not fabricate fields (additive contract).
# ---------------------------------------------------------------------------

#: Token evidence deliberately unrelated to the attempt's ETA/budget/projected
#: fields, so a refactor that "recomputed" from the refusal's own inputs could
#: never reproduce it.
_THREADED_NEW_TOKENS = 12_345
_THREADED_BUDGET_TOKENS = 6_789


def _evidence_attempt(
    reason: str = "eta_exceeds_budget",
    *,
    new_tokens: int | None = _THREADED_NEW_TOKENS,
    budget_tokens: int | None = _THREADED_BUDGET_TOKENS,
) -> dict:
    """An admission attempt record shaped like ``_local_admission_evidence``."""
    attempt: dict = {
        "status": "local_admission_reject",
        "reason": reason,
        "eta_prefill_seconds": 100.0,
        "budget_seconds": 60.0,
        "projected_wait_seconds": 150.0,
    }
    if new_tokens is not None:
        attempt["new_tokens"] = new_tokens
    if budget_tokens is not None:
        attempt["budget_tokens"] = budget_tokens
    return attempt


def _assert_threaded_token_evidence(
    result, new_tokens: int, budget_tokens: int
) -> dict:
    """The refusal advertises *exactly* the threaded numbers, headers and body."""
    assert result.status_code == 429
    body = json.loads(result.body)
    assert int(result.headers["X-Local-Admission-New-Tokens"]) == new_tokens
    assert int(result.headers["X-Local-Admission-Budget-Tokens"]) == budget_tokens
    assert body.get("new_tokens") == new_tokens
    assert body.get("budget_tokens") == budget_tokens
    return body


def test_local_admission_reject_refusal_echoes_the_threaded_evidence():
    """Exhaustion-path builder returns the decision's numbers verbatim (AC3)."""
    result = provider._build_local_admission_reject_response(
        _evidence_attempt()
    )
    body = _assert_threaded_token_evidence(
        result, _THREADED_NEW_TOKENS, _THREADED_BUDGET_TOKENS
    )
    # The values echo neither the ETA nor the budget seconds, proving the
    # builder read the attempt's evidence rather than deriving a token count.
    assert body["new_tokens"] not in (100, 60, 150)


def test_local_only_refusal_echoes_the_threaded_evidence():
    """Local-only builder returns the decision's numbers verbatim (AC3)."""
    result = provider._build_local_only_refusal_response(_evidence_attempt())
    _assert_threaded_token_evidence(
        result, _THREADED_NEW_TOKENS, _THREADED_BUDGET_TOKENS
    )


def test_refusal_without_token_evidence_fabricates_none():
    """No evidence in the thread ⇒ no token headers/fields on either builder.

    Pins the additive contract: the builders must never invent a token count
    when the admission decision carries none (AC3 — sourced, not computed).
    """
    for builder in (
        provider._build_local_admission_reject_response,
        provider._build_local_only_refusal_response,
    ):
        result = builder(_evidence_attempt(new_tokens=None, budget_tokens=None))
        assert "X-Local-Admission-New-Tokens" not in result.headers
        assert "X-Local-Admission-Budget-Tokens" not in result.headers
        body = json.loads(result.body)
        assert "new_tokens" not in body
        assert "budget_tokens" not in body


# ---------------------------------------------------------------------------
# AC2/AC4 (LP-0MVNTT4X8009IO2X): ETA/occupancy refusals advertise a truthful
# retry time
#
# Every ETA/occupancy refusal describes a *wait the client can outlast*, so the
# refusal must advertise:
#
# - ``Retry-After`` = ``ceil(projected_wait_seconds - budget_seconds)``, never
#   below 1 s and capped by ``server.max_retry_after_seconds`` (AC2);
# - ``retry_at`` — the same instant as an RFC 3339 UTC timestamp, so a
#   scheduler need not trust its own clock (AC2);
# - ``X-Local-Admission-New-Tokens`` / ``X-Local-Admission-Budget-Tokens`` (and
#   the body equivalents) so a client can decide to compact instead of retrying
#   (AC4).
#
# Both refusal builders are pinned, because either can answer a refused
# client: ``_build_local_only_refusal_response()`` (a local-only client, remote
# still available) and ``_build_local_admission_reject_response()`` (the chain
# is exhausted as well, reached via ``_build_exhausted_response()``). The
# projected wait is pinned per case so the advertised arithmetic is exactly
# checkable — the estimator itself is covered by ``test_prefill_eta_*``.
#
# TDD red phase removed by LP-0MVQ23API001UOET (reason-aware retry timing) and
# LP-0MVQ23AYQ000CGTW (token evidence): both builders now derive
# ``Retry-After``/``retry_at`` from the projected wait and emit the token
# evidence, so the cases assert the real contract rather than xfailing.
# ---------------------------------------------------------------------------

#: Prompt size priced by every case. Unecached, so ``new_tokens`` == this.
PROMPT_NEW_TOKENS = 20_000
#: Flat cold-prefill cap configured for every case: above the prompt, so the
#: ``prefill_budget_exceeded`` bound never pre-empts an occupancy bound.
COLD_PREFILL_BUDGET_TOKENS = 25_000
#: Tolerance (seconds) on the absolute ``retry_at`` instant.
RETRY_AT_TOLERANCE_SECONDS = 5


@dataclass(frozen=True)
class _OccupancyRefusalCase:
    """One reason→timing row of the ETA/occupancy refusal contract table."""

    reason: str
    #: ``"queue"`` = every local slot is busy, ``"direct"`` = a slot is free.
    path: str
    eta_prefill_seconds: float
    projected_wait_seconds: float
    budget_seconds: float
    expected_retry_after: int
    #: ``"hybrid"`` = a remote provider is available (local-only refusal) or
    #: ``"local_only"`` = the chain has no fallback (exhaustion refusal).
    chain: str = "hybrid"
    #: Whether the request is a pin-local client (``local-preferred``). A
    #: headerless request now resolves to the ``remote-ok`` default, whose
    #: guard refusal is unreachable: it falls through instead of pinning.
    pinned: bool = True
    #: Extra ``server`` config for this case.
    server: dict = field(default_factory=dict)


#: Refusal whose *wait budget* is the binding bound, behind an occupied gate:
#: own prefill 100 s + 50 s of occupant service = 150 s projected wait.
_ETA_EXCEEDS_BUDGET_CASE = dict(
    reason="eta_exceeds_budget",
    path="queue",
    eta_prefill_seconds=100.0,
    projected_wait_seconds=150.0,
    budget_seconds=60.0,
    expected_retry_after=90,  # ceil(150 - 60)
)

#: The same bound applied one step earlier, on the free-slot dispatch path.
_ETA_EXCEEDS_BUDGET_DIRECT_CASE = dict(
    reason="eta_exceeds_budget_direct",
    path="direct",
    eta_prefill_seconds=150.0,
    projected_wait_seconds=150.0,
    budget_seconds=60.0,
    expected_retry_after=90,  # ceil(150 - 60)
)

#: Deadline refusal: the *deadline* binds, not the wait budget, so the honest
#: hint is the 1 s floor rather than "wait 540 s".
_PREFILL_DEADLINE_CASE = dict(
    reason="prefill_eta_exceeds_deadline",
    path="queue",
    eta_prefill_seconds=150.0,
    projected_wait_seconds=150.0,
    budget_seconds=600.0,
    expected_retry_after=1,  # wait < budget ⇒ never below 1 s
    server={"local_prefill_deadline_seconds": 120},
)

#: Deadline-relative safety budget: a 115 s ETA fits the 120 s deadline but not
#: ``0.9 x 120 s = 108 s``, so the safety bound is the binding one.
_PREFILL_SAFETY_BUDGET_CASE = dict(
    reason="prefill_eta_exceeds_safety_budget",
    path="queue",
    eta_prefill_seconds=115.0,
    projected_wait_seconds=115.0,
    budget_seconds=60.0,
    expected_retry_after=55,  # ceil(115 - 60)
    server={
        "local_prefill_deadline_seconds": 120,
        "local_admission_guard_budget_safety_fraction": 0.9,
    },
)

#: The deadline refusal on the **free-slot** (direct) dispatch path: the same
#: governing decision applied one step earlier, so the advertised reason and
#: timer must not change with the path (AC1/AC6).
_PREFILL_DEADLINE_DIRECT_CASE = dict(_PREFILL_DEADLINE_CASE, path="direct")

#: The deadline-relative safety-budget refusal on the free-slot path; the
#: binding bound is still the safety budget, never the ETA/budget label.
_PREFILL_SAFETY_BUDGET_DIRECT_CASE = dict(
    _PREFILL_SAFETY_BUDGET_CASE, path="direct"
)

#: The advertised duration is capped by ``server.max_retry_after_seconds``.
_CAPPED_CASE = dict(
    reason="eta_exceeds_budget",
    path="queue",
    eta_prefill_seconds=4_000.0,
    projected_wait_seconds=5_000.0,
    budget_seconds=60.0,
    expected_retry_after=120,  # ceil(5000 - 60) = 4940, capped at 120
    server={"max_retry_after_seconds": 120},
)


_OCCUPANCY_REFUSAL_CASES = [
    pytest.param(
        _OccupancyRefusalCase(**_ETA_EXCEEDS_BUDGET_CASE),
        id="eta_exceeds_budget-local-only",
    ),
    pytest.param(
        _OccupancyRefusalCase(**_ETA_EXCEEDS_BUDGET_CASE, chain="local_only"),
        id="eta_exceeds_budget-exhausted",
    ),
    pytest.param(
        _OccupancyRefusalCase(**_ETA_EXCEEDS_BUDGET_DIRECT_CASE),
        id="eta_exceeds_budget_direct-local-only",
    ),
    pytest.param(
        _OccupancyRefusalCase(**_PREFILL_DEADLINE_CASE),
        id="prefill_eta_exceeds_deadline-local-only",
    ),
    pytest.param(
        _OccupancyRefusalCase(**_PREFILL_DEADLINE_CASE, chain="local_only"),
        id="prefill_eta_exceeds_deadline-exhausted",
    ),
    pytest.param(
        _OccupancyRefusalCase(**_PREFILL_DEADLINE_DIRECT_CASE),
        id="prefill_eta_exceeds_deadline-direct",
    ),
    pytest.param(
        _OccupancyRefusalCase(**_PREFILL_SAFETY_BUDGET_CASE),
        id="prefill_eta_exceeds_safety_budget-local-only",
    ),
    pytest.param(
        _OccupancyRefusalCase(**_PREFILL_SAFETY_BUDGET_CASE, chain="local_only"),
        id="prefill_eta_exceeds_safety_budget-exhausted",
    ),
    pytest.param(
        _OccupancyRefusalCase(**_PREFILL_SAFETY_BUDGET_DIRECT_CASE),
        id="prefill_eta_exceeds_safety_budget-direct",
    ),
    pytest.param(
        _OccupancyRefusalCase(**_CAPPED_CASE),
        id="eta_exceeds_budget-capped",
    ),
]


def _case_cfg(case: _OccupancyRefusalCase) -> dict:
    """Merge the case's server overrides onto the queue-admission fixture."""
    return _queue_cfg(
        local_cold_prefill_budget_tokens=COLD_PREFILL_BUDGET_TOKENS,
        contention_queue_max_wait_seconds=case.budget_seconds,
        **case.server,
    )


def _local_only_model_config() -> dict:
    """A chain with no fallback: the local provider only (AC4 exhaustion path)."""
    return {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"}
        ],
        "aliases": ["hybrid*"],
    }


@contextmanager
def _fixed_wait_projection(case: _OccupancyRefusalCase):
    """Pin the guard's occupancy-aware projection to the case's numbers.

    The advertised timing must be derived from the *projected wait* (own
    prefill plus the occupied gate), not from the own-prefill ETA, so the
    projection is fixed here and the arithmetic in the assertions is exact.
    """
    wait = prefill_eta.ProjectedWait(
        own_prefill_seconds=case.eta_prefill_seconds,
        occupancy_seconds=max(
            0.0, case.projected_wait_seconds - case.eta_prefill_seconds
        ),
        projected_seconds=case.projected_wait_seconds,
        busy_slots=(
            1 if case.projected_wait_seconds > case.eta_prefill_seconds else 0
        ),
        coefficients=prefill_eta.Coefficients(
            coded_ms_per_token=1.0,
            prefill_ms_per_token=1.0,
            samples=6,
            calibrated=True,
        ),
    )
    with patch("proxy.prefill_eta.projected_wait_seconds", lambda *a, **k: wait):
        yield


def _parse_rfc3339_utc(value) -> datetime:
    """Parse an RFC 3339 UTC timestamp, failing loudly for anything else."""
    assert value, "the refusal body must carry an absolute retry_at"
    text = str(value)
    assert text.endswith(("Z", "+00:00")), (
        f"retry_at must be RFC 3339 UTC, got {text!r}"
    )
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    assert parsed.utcoffset() == timedelta(0), (
        f"retry_at must be UTC, got {text!r}"
    )
    return parsed


def _assert_occupancy_refusal_contract(result, case: _OccupancyRefusalCase) -> dict:
    """Assert the AC2/AC4 contract shared by both refusal builders."""
    assert result.status_code == 429
    assert result.headers["X-Local-Route"] == "refused"
    assert result.headers.get("X-Local-Fallback-Reason") == case.reason, (
        "the refusal must name the occupancy reason that refused it"
    )

    # AC2: Retry-After is ceil(projected wait - budget), min 1 s, capped.
    assert result.headers.get("Retry-After") == str(case.expected_retry_after), (
        "Retry-After must be ceil(projected_wait_seconds - budget_seconds), "
        "never below 1 s and capped by server.max_retry_after_seconds"
    )

    body = json.loads(result.body)
    # AC2: the body names the same governing reason as the header. Asserting
    # only ``X-Local-Fallback-Reason`` would let the two surfaces drift apart.
    assert body.get("reason") == case.reason, (
        "the refusal body must name the same reason as "
        "X-Local-Fallback-Reason, not only restate it in a header"
    )
    assert body.get("retryable") is True, "a wait the client can outlast is retryable"
    assert body.get("retry_after") == case.expected_retry_after, (
        "the body must carry the same seconds as the Retry-After header"
    )

    # AC2: an absolute instant so the client need not trust its own clock.
    retry_at = _parse_rfc3339_utc(body.get("retry_at"))
    expected_at = datetime.now(UTC) + timedelta(seconds=case.expected_retry_after)
    assert abs((retry_at - expected_at).total_seconds()) <= RETRY_AT_TOLERANCE_SECONDS, (
        f"retry_at {retry_at.isoformat()} must be now + "
        f"{case.expected_retry_after}s, got {expected_at.isoformat()}"
    )

    # AC4: the token evidence a client compacts against, on headers and body.
    assert int(result.headers["X-Local-Admission-New-Tokens"]) == PROMPT_NEW_TOKENS
    assert (
        int(result.headers["X-Local-Admission-Budget-Tokens"])
        == COLD_PREFILL_BUDGET_TOKENS
    )
    assert body.get("new_tokens") == PROMPT_NEW_TOKENS
    assert body.get("budget_tokens") == COLD_PREFILL_BUDGET_TOKENS
    return body


def test_occupancy_refusal_case_table_matches_the_advertised_formula():
    """Every table row's expectation *is* the AC2 formula (cap applied)."""
    for param in _OCCUPANCY_REFUSAL_CASES:
        case = param.values[0]
        cap = int(case.server.get("max_retry_after_seconds", 3_600))
        expected = max(
            1,
            min(
                cap,
                math.ceil(case.projected_wait_seconds - case.budget_seconds),
            ),
        )
        assert case.expected_retry_after == expected, (
            f"{param.id}: expected_retry_after={case.expected_retry_after} "
            f"!= ceil({case.projected_wait_seconds} - {case.budget_seconds}) "
            f"capped at {cap} = {expected}"
        )


async def _issue_occupancy_refusal(case: _OccupancyRefusalCase, mixed_model_config):
    """Issue one ETA/occupancy-refused request; return ``(response, dispatches)``."""
    dispatched: list[str] = []

    async def _local(_req, _path):
        dispatched.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        dispatched.append("remote")
        return _ok_response()

    model_config = (
        mixed_model_config if case.chain == "hybrid" else _local_only_model_config()
    )
    # Both refusal builders answer a *pin-local* client: the hybrid chain
    # produces the local-only refusal, the remote-less chain its own variant.
    # A headerless request now resolves to ``remote-ok``, whose guard refusal
    # is unreachable — it falls through instead (LP-0MVUH9PUU005HVS4 AC21).
    headers = {"x-local-preference": "local-preferred"} if case.pinned else {}
    concurrency = _MutableConcurrency(1 if case.path == "queue" else 0, 1)

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", concurrency),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=PROMPT_NEW_TOKENS),
        _fixed_wait_projection(case),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers=headers),
            "v1/chat/completions",
            model_config,
            _case_cfg(case),
        )

    return result, dispatched


@pytest.mark.parametrize("case", _OCCUPANCY_REFUSAL_CASES)
@pytest.mark.asyncio
async def test_occupancy_refusal_advertises_a_truthful_retry_time(
    case: _OccupancyRefusalCase, mixed_model_config
):
    """Each ETA/occupancy reason → Retry-After + retry_at + token evidence."""
    result, dispatched = await _issue_occupancy_refusal(case, mixed_model_config)

    assert dispatched == [], (
        "a refused ETA/occupancy request must never dispatch or move remote"
    )
    body = _assert_occupancy_refusal_contract(result, case)
    assert body["code"] == provider.EXHAUSTION_CODE_LOCAL_ADMISSION


# ---------------------------------------------------------------------------
# Direct-path reason pass-through (LP-0MVRO3AHN002UM1Q AC1/AC3/AC4)
#
# The free-slot branch already records the governing decision reason verbatim
# for the deadline, deadline-relative safety-budget and flat cold-budget
# refusals (commit ``0466f5db``), but nothing pinned it on the direct path. The
# rows below drive each reason through a FREE local slot end-to-end, so a
# regression that relabels a non-ETA bound as ``eta_exceeds_budget_direct``
# whenever a slot happens to be free fails here.
#
# The cases run without a fallback provider and without an
# ``X-Local-Preference`` header: the request therefore really falls through
# (emitting the ``local_admission_guard_direct_fallback`` line) and the chain
# exhaustion surfaces the recorded ``local_admission_reject`` attempt in the
# response body, so both AC7 surfaces are asserted from production output
# rather than re-derived in the test.
# ---------------------------------------------------------------------------

#: Governing reasons pinned on the free-slot path by the AC7 tests. The cold
#: prefill budget needs a prompt above the flat cap, so it has its own test.
_DIRECT_GOVERNING_REASON_CASES = [
    pytest.param(
        _OccupancyRefusalCase(
            **_PREFILL_DEADLINE_DIRECT_CASE, chain="local_only", pinned=False
        ),
        id="prefill_eta_exceeds_deadline-direct",
    ),
    pytest.param(
        _OccupancyRefusalCase(
            **_PREFILL_SAFETY_BUDGET_DIRECT_CASE, chain="local_only", pinned=False
        ),
        id="prefill_eta_exceeds_safety_budget-direct",
    ),
]

#: Reasons whose refusal must never be relabelled as the free-slot ETA/budget
#: token (AC8); each has a queue row and a direct row in the case table.
_NON_ETA_GUARD_REASONS = frozenset(
    {
        "prefill_eta_exceeds_deadline",
        "prefill_eta_exceeds_safety_budget",
    }
)

_NON_ETA_GUARD_CASES = [
    param
    for param in _OCCUPANCY_REFUSAL_CASES
    if param.values[0].reason in _NON_ETA_GUARD_REASONS
]


def _direct_fallback_lines(caplog) -> list[str]:
    """Every ``local_admission_guard_direct_fallback`` line in *caplog*."""
    return [
        record.getMessage()
        for record in caplog.records
        if "local_admission_guard_direct_fallback" in record.getMessage()
    ]


def _guard_decision_lines(caplog) -> list[str]:
    """Every ``local_admission_guard decision=`` line in *caplog*."""
    return [
        record.getMessage()
        for record in caplog.records
        if "local_admission_guard decision=" in record.getMessage()
    ]


def _recorded_admission_rejections(body: dict) -> list[dict]:
    """The ``local_admission_reject`` attempts the refusal body reports."""
    return [
        attempt
        for attempt in (body.get("diagnostics") or [])
        if isinstance(attempt, dict)
        and attempt.get("status") == "local_admission_reject"
    ]


@pytest.mark.parametrize("case", _DIRECT_GOVERNING_REASON_CASES)
@pytest.mark.asyncio
async def test_direct_path_names_the_governing_reason_end_to_end(
    case: _OccupancyRefusalCase, mixed_model_config, caplog
):
    """AC7/AC8: header, body, attempt diagnostics and dispatch log agree."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    result, dispatched = await _issue_occupancy_refusal(case, mixed_model_config)

    assert dispatched == [], "a refused free-slot request must never dispatch"
    assert result.status_code == 429
    assert result.headers.get("X-Local-Fallback-Reason") == case.reason
    body = json.loads(result.body)
    assert body.get("reason") == case.reason

    attempts = _recorded_admission_rejections(body)
    assert [attempt["reason"] for attempt in attempts] == [case.reason], (
        "the recorded local_admission_reject attempt must name the governing "
        "decision reason, not the free-slot dispatch label"
    )

    lines = _direct_fallback_lines(caplog)
    assert len(lines) == 1, f"expected one direct fallback line, got {lines}"
    assert f"reason={case.reason}" in lines[0]
    assert "free_slot=true" in lines[0]
    assert "reason=eta_exceeds_budget_direct" not in lines[0], (
        "a non-ETA bound must never be relabelled as the ETA/budget reason"
    )

    guard_lines = _guard_decision_lines(caplog)
    assert len(guard_lines) == 1, (
        f"expected exactly one guard line, got {guard_lines}"
    )
    assert f"reason={case.reason}" in guard_lines[0]
    assert "free_slot=true" in guard_lines[0]
    assert "reason=eta_exceeds_budget_direct" not in guard_lines[0]


@pytest.mark.asyncio
async def test_direct_free_slot_budget_refusal_keeps_its_reason(
    mixed_model_config, caplog
):
    """AC6/AC7: a free-slot ``prefill_budget_exceeded`` refusal keeps its token.

    The prompt is above the flat cold-prefill cap, so the guard refuses even
    with a free local slot. The full no-timer / compaction contract for this
    reason is pinned by LP-0MVT3TB6800010XO; here the pin is the label: the
    attempt diagnostics and the dispatch log must both say
    ``prefill_budget_exceeded``.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")

    async def _local(_req, _path):
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=INCIDENT_NEW_TOKENS),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(),
            "v1/chat/completions",
            _local_only_model_config(),
            _cold_budget_cfg(),
        )

    assert result.status_code == 429
    assert (
        result.headers.get("X-Local-Fallback-Reason")
        == "prefill_budget_exceeded"
    )
    body = json.loads(result.body)
    assert body.get("reason") == "prefill_budget_exceeded"
    assert result.headers.get("Retry-After") is None, (
        "waiting cannot heal a permanently over-budget prompt"
    )

    attempts = _recorded_admission_rejections(body)
    assert [attempt["reason"] for attempt in attempts] == [
        "prefill_budget_exceeded"
    ]

    lines = _direct_fallback_lines(caplog)
    assert len(lines) == 1, f"expected one direct fallback line, got {lines}"
    assert "reason=prefill_budget_exceeded" in lines[0]
    assert "free_slot=true" in lines[0]
    assert "reason=eta_exceeds_budget_direct" not in lines[0]

    guard_lines = _guard_decision_lines(caplog)
    assert len(guard_lines) == 1, (
        f"expected exactly one guard line, got {guard_lines}"
    )
    assert "reason=prefill_budget_exceeded" in guard_lines[0]
    assert "free_slot=true" in guard_lines[0]
    assert "reason=eta_exceeds_budget_direct" not in guard_lines[0]


# ---------------------------------------------------------------------------
# LP-0MVT3TB6800010XO (parent AC2): the free-slot over-budget refusal the
# client observes
#
# The unit-level pin in ``test_cold_prefill_budget.py``
# (``test_direct_free_slot_guard_refuses_an_over_budget_request``) asserts only
# the guard's decision. These cases pin what a client actually receives on the
# free-slot (direct) path: the no-timer refusal with compaction evidence, and
# the promotion of a too-large pin-local request.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_direct_free_slot_over_budget_refusal_is_not_time_retryable():
    """AC1/AC3/AC4/AC6: the free-slot refusal carries the no-timer contract.

    A free local slot is not permission to start a prefill that can never fit
    the flat cold-prefill cap: with no fallback provider the client gets the
    ``prefill_budget_exceeded`` 429, and its retry story — no
    ``Retry-After``, ``retryable: false``, compaction guidance, token
    evidence on headers and body — is the one
    ``_refusal_retry_timing`` decides for that reason.
    """

    async def _local(_req, _path):
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=INCIDENT_NEW_TOKENS),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(),
            "v1/chat/completions",
            _local_only_model_config(),
            _cold_budget_cfg(),
        )

    body = _assert_prefill_budget_refusal_contract(result)
    assert body["reason"] == "prefill_budget_exceeded"
    assert result.headers.get("X-Local-Fallback-Reason") == body["reason"], (
        "the header and the body must name the same governing reason"
    )

    # AC3: the recorded attempt carries the governing reason, never the
    # free-slot dispatch label.
    attempts = _recorded_admission_rejections(body)
    assert [attempt["reason"] for attempt in attempts] == [
        "prefill_budget_exceeded"
    ]
    assert "eta_exceeds_budget_direct" not in {
        attempt["reason"] for attempt in attempts
    }

    # AC4: the timer story is asserted through the shared decision instead of
    # re-deriving its arithmetic or copying its reason table here.
    assert "prefill_budget_exceeded" in provider.NOT_TIME_RETRYABLE_REFUSAL_REASONS
    timing = provider._refusal_retry_timing(
        body["reason"],
        eta_prefill_seconds=body["eta_prefill_seconds"],
        budget_seconds=body["budget_seconds"],
        config=_cold_budget_cfg(),
    )
    assert timing.retryable is False
    assert timing.retry_after is None
    assert timing.retry_at is None
    assert body["retryable"] is timing.retryable
    assert body["retry_after"] == timing.retry_after
    assert body.get("retry_at") == timing.retry_at


@pytest.mark.asyncio
async def test_direct_free_slot_over_budget_pin_local_is_promoted(
    mixed_model_config,
):
    """AC2: a free-slot too-large pin-local request is promoted, not refused.

    The prompt outgrows the local serving envelope, so waiting cannot help and
    the pin is declined (LP-0MVSLZY470051ZB2 AC4): with a remote provider on
    the chain the request is served remotely — 200, ``X-Local-Route: remote``,
    no ``Retry-After``, no local-capacity refusal body.
    """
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
        _guard_patches(tokens=INCIDENT_NEW_TOKENS),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"x-local-preference": "local-preferred"}),
            "v1/chat/completions",
            mixed_model_config,
            _cold_budget_cfg(),
        )

    assert calls == ["remote"], (
        "a free-slot too-large pin-local request must be served remotely; "
        f"got dispatches={calls}"
    )
    assert result.status_code == 200, f"got {result.status_code}"
    assert result.headers.get("X-Local-Route") == "remote"
    assert result.headers.get("Retry-After") is None, (
        "waiting cannot help; the promoted response must not advertise a delay"
    )
    body = json.loads(result.body)
    assert body.get("code") != provider.EXHAUSTION_CODE_LOCAL_ADMISSION, (
        "promotion must not produce a local-capacity refusal"
    )


@pytest.mark.parametrize(
    "case", _NON_ETA_GUARD_CASES, ids=[param.id for param in _NON_ETA_GUARD_CASES]
)
@pytest.mark.asyncio
async def test_a_non_eta_bound_is_never_relabelled_on_either_path(
    case: _OccupancyRefusalCase, mixed_model_config
):
    """AC8: the free-slot ETA/budget token covers only the ETA/budget bound.

    Both dispatch paths are covered because the case table holds a queue row
    and a direct row for each of these reasons; a regression that relabels
    either one fails here.
    """
    result, _ = await _issue_occupancy_refusal(case, mixed_model_config)
    advertised = {
        result.headers.get("X-Local-Fallback-Reason"),
        json.loads(result.body).get("reason"),
    }
    assert advertised == {case.reason}, (
        "a non-ETA refusal must be named by its governing reason on both the "
        f"header and the body; got {advertised!r}"
    )
    assert "eta_exceeds_budget_direct" not in advertised


# ---------------------------------------------------------------------------
# A local-only refusal is a capacity/intent outcome, never chain exhaustion
# (LP-0MVNTJJGX00375VQ AC1/AC2/AC6)
#
# The 2026-10-25 incident: a client pinned ``X-Local-Preference: local-only``
# was refused by the admission guard while ``opencode-go`` still reported 62 %
# effective headroom, yet the response said ``error: "All providers exhausted"``
# — factually wrong (no remote provider was ever consulted), and unrecoverable-
# looking to a client retry loop. Both local-only refusal paths — the
# queue/lease one and the direct free-slot one — must answer with the *one*
# refusal shape, and the exhaustion prose stays reserved for a chain that
# really did exhaust (``_build_exhausted_response``).
# ---------------------------------------------------------------------------

#: The truthful prose of a pin-local refusal, and the exhaustion prose it must
#: never borrow: a pinned request never consulted the rest of the chain.
LOCAL_ONLY_REFUSAL_ERROR = "Local admission refused"
CHAIN_EXHAUSTION_ERROR = "All providers exhausted"

#: Headers both local-only refusal paths must carry (AC1). ``Retry-After`` and
#: the token headers depend on the *reason*, so they are pinned per row above;
#: this tuple is the routing/admission shape that must be identical whichever
#: path refused.
_SHARED_REFUSAL_HEADERS = (
    "X-Local-Route",
    "X-Local-Fallback-Reason",
    "X-Local-Admission",
    "X-Local-Admission-Eta",
    "X-Local-Admission-Budget",
    "Cache-Control",
)


def _assert_not_chain_exhaustion(result) -> dict:
    """AC1/AC2/AC6: the refusal must not claim the chain is exhausted."""
    assert result.status_code == 429, f"got {result.status_code}"
    assert result.headers.get("X-Local-Route") == "refused"
    body = json.loads(result.body)
    assert body["code"] == provider.EXHAUSTION_CODE_LOCAL_ADMISSION
    assert body["error"] == LOCAL_ONLY_REFUSAL_ERROR, (
        "a pin-local refusal is a capacity/intent outcome: remote providers "
        f"are available, so the body must not read as exhaustion; got {body!r}"
    )
    assert CHAIN_EXHAUSTION_ERROR not in result.body.decode(), (
        "the exhaustion prose is reserved for a genuinely exhausted chain; a "
        "pinned request never consults one"
    )
    # AC2: the detail states the pin intent and the guard's refusal, so a human
    # reading ``detail`` alone learns why no remote provider was used.
    assert "local-only" in body["detail"], (
        f"detail must name the pin intent; got {body['detail']!r}"
    )
    assert "refused" in body["detail"], (
        f"detail must say the local guard refused the request; got {body['detail']!r}"
    )
    return body


@pytest.mark.asyncio
async def test_direct_local_only_refusal_is_not_chain_exhaustion(
    mixed_model_config,
):
    """AC1/AC2/AC6: the free-slot (direct) refusal never reports exhaustion.

    A remote provider is in the chain and available throughout; the guard
    refused local admission on a free slot, so the honest answer is the
    pin-local refusal — never the chain-exhaustion prose the incident showed.
    """
    result, dispatched = await _issue_occupancy_refusal(
        _OccupancyRefusalCase(**_ETA_EXCEEDS_BUDGET_DIRECT_CASE),
        mixed_model_config,
    )

    assert dispatched == [], (
        "a pinned-local request must never be dispatched locally or moved "
        f"remote (dispatched={dispatched})"
    )
    body = _assert_not_chain_exhaustion(result)
    for header in _SHARED_REFUSAL_HEADERS:
        assert result.headers.get(header) is not None, (
            f"the direct refusal must carry {header}; got {dict(result.headers)!r}"
        )
    assert body["verdict"] == admission_reserve.CAPACITY_DEFERRABLE


@pytest.mark.asyncio
async def test_both_local_only_refusal_paths_answer_with_one_shape(
    mixed_model_config,
):
    """AC1: the queue/lease and direct free-slot refusals are one contract.

    Same status, same body keys, same ``error``/``code`` prose and the same
    header set — only the reason token and its numbers differ, because they
    describe *which* exit refused the request.
    """
    queue_result, queue_calls = await _issue_occupancy_refusal(
        _OccupancyRefusalCase(**_ETA_EXCEEDS_BUDGET_CASE), mixed_model_config
    )
    direct_result, direct_calls = await _issue_occupancy_refusal(
        _OccupancyRefusalCase(**_ETA_EXCEEDS_BUDGET_DIRECT_CASE),
        mixed_model_config,
    )

    assert queue_calls == direct_calls == []
    queue_body = _assert_not_chain_exhaustion(queue_result)
    direct_body = _assert_not_chain_exhaustion(direct_result)

    assert set(queue_body) == set(direct_body), (
        "both local-only refusal paths must return the same body shape; "
        f"queue-only={sorted(set(queue_body) - set(direct_body))} "
        f"direct-only={sorted(set(direct_body) - set(queue_body))}"
    )
    assert {k: queue_body[k] for k in ("error", "code", "detail")} == {
        k: direct_body[k] for k in ("error", "code", "detail")
    }, "the truthful prose and the stable code must not depend on the path"
    assert set(queue_result.headers) == set(direct_result.headers), (
        "both paths must carry the same refusal headers; "
        f"queue-only={sorted(set(queue_result.headers) - set(direct_result.headers))} "
        f"direct-only={sorted(set(direct_result.headers) - set(queue_result.headers))}"
    )
    for header in ("X-Local-Route", "X-Local-Admission"):
        assert direct_result.headers[header] == queue_result.headers[header]


@pytest.mark.asyncio
async def test_exhausted_chain_keeps_the_exhaustion_prose(mixed_model_config):
    """AC3/AC6 regression: a genuinely exhausted chain is unchanged.

    The pin-local path carries the truthful refusal prose; a request the guard
    refused that then finds **no** remaining provider still answers with the
    retained ``All providers exhausted`` prose and the shipped
    ``local_admission_reject`` code (LP-0MVGDUV5E005UWBQ AC3), so older clients
    keep parsing exactly what they parse today.

    Since LP-0MVUH9PUU005HVS4 that shape is the *default* (``remote-ok``)
    client's: a pin-local request is refused on the spot (``refused_local_only``
    — its prose is asserted above), while a non-pinned request the guard
    declined really does walk the rest of the chain, so it is the one that can
    still report genuine exhaustion. The free-slot path is used because the
    queue path returns before the guard for a never-waiting preference.
    """
    result, dispatched = await _issue_occupancy_refusal(
        _OccupancyRefusalCase(
            **_ETA_EXCEEDS_BUDGET_DIRECT_CASE,
            chain="local_only",
            pinned=False,
        ),
        mixed_model_config,
    )

    assert dispatched == []
    assert result.status_code == 429
    body = json.loads(result.body)
    assert body["error"] == CHAIN_EXHAUSTION_ERROR, (
        "a genuinely exhausted chain keeps its byte-compatible prose; got "
        f"{body['error']!r}"
    )
    assert body["code"] == provider.EXHAUSTION_CODE_LOCAL_ADMISSION
    assert LOCAL_ONLY_REFUSAL_ERROR not in result.body.decode(), (
        "the pin-local prose must not leak onto the exhaustion surface"
    )


# ---------------------------------------------------------------------------
# AC6/AC7 (LP-0MVNTT4X8009IO2X): the refusal contract as ONE table
#
# The sections above pin each family in depth. This section pins the
# *cross-reason* contract in a single table, so a refusal reason cannot ship
# with an inconsistent retry story:
#
# - every refusal is a 429, is stamped ``X-Local-Route: refused`` and names the
#   reason that refused it (AC6);
# - ``Retry-After`` / ``retry_at`` are present exactly when waiting helps —
#   the ETA/occupancy reasons and a real cooldown — and absent exactly when it
#   cannot (``prefill_budget_exceeded``, ``context_too_large``) (AC2/AC6);
# - the admission token evidence is present on *every* refusal (AC2);
# - a refused request is never dispatched, and never moved to a remote provider
#   behind a ``local-only`` client's back (AC6).
#
# ``reason=cooldown`` (the local entry cooling down while a remote provider is
# available) is the one reason whose timer must come from *real* state instead
# of the ETA formula, so it gets a dedicated test as well (AC7): the advertised
# remainder is the cooldown's, not ``suggested_retry_after_seconds()``'s.
#
# Non-admission skips: ``cooldown`` and ``context_too_large`` are pinned here
# because their contract is already decided (a real cooldown remainder, and
# "compact, do not wait"). The lease-held and contention-queue-expiry causes
# are pinned by ``test_local_non_admission_retry_timing.py``
# (LP-0MVQ23B80009OZ9V), which also pins this file's non-admission rows green.
#
# Every row is green: the AC1/AC2 rows since LP-0MVQ23API001UOET (reason-aware
# timing) and LP-0MVQ23AYQ000CGTW (token evidence); the two non-admission rows
# (``cooldown`` and ``context_too_large``) since LP-0MVQ23B80009OZ9V
# (non-admission retry timing). A red row is a real regression.
# ---------------------------------------------------------------------------

#: Real cooldown remaining for the cooldown-refusal cases. Kept far enough above
#: the 1 s ``Retry-After`` floor that an ETA-formula answer is distinguishable.
COOLDOWN_REMAINDER_SECONDS = 90
#: What ``suggested_retry_after_seconds()`` is stubbed to return while the
#: cooldown cases run, so an ETA-derived answer can never masquerade as (or be
#: mistaken for) the cooldown remainder.
ETA_FORMULA_SENTINEL_SECONDS = 999
#: Local entry used by every case in this file.
LOCAL_PROVIDER_NAME = "local-llama"


@contextmanager
def _local_entry_in_cooldown(seconds: float = COOLDOWN_REMAINDER_SECONDS):
    """Put the local entry into a *real* cooldown for the current request.

    The expiry is set half a second beyond *seconds* so ``int(remaining)`` —
    what ``_provider_cooldown_remaining()`` reports and what a truthful
    refusal must advertise — is exactly *seconds*.
    """
    previous = provider._provider_unavailable_until.get(LOCAL_PROVIDER_NAME)
    provider._provider_unavailable_until[LOCAL_PROVIDER_NAME] = (
        time.time() + seconds + 0.5
    )
    try:
        yield
    finally:
        if previous is None:
            provider._provider_unavailable_until.pop(LOCAL_PROVIDER_NAME, None)
        else:
            provider._provider_unavailable_until[LOCAL_PROVIDER_NAME] = previous


@dataclass(frozen=True)
class _RefusalContractRow:
    """One reason row of the cross-reason refusal contract table."""

    reason: str
    #: How the row reaches its refusal: ``"occupancy"`` (guard refusal, case
    #: taken from the AC2 table), ``"prefill_budget"`` (2026-10-25 shape),
    #: ``"context_bypass"`` (physical context cap) or ``"cooldown"``.
    trigger: str
    #: ``True`` when waiting helps, so the refusal must advertise a timer.
    time_retryable: bool
    #: ``True`` when the reason is ``too_large`` and the pin is therefore
    #: declined (LP-0MVSLZY470051ZB2 AC4): the request is promoted to the
    #: remote tiers rather than refused, so the row asserts the promotion
    #: shape (no 429, no timer) instead of the refusal shape.
    promoted: bool = False
    #: The AC2 occupancy case that reaches this reason, when applicable.
    occupancy_case: _OccupancyRefusalCase | None = None
    #: Dispatch path the row drives (``"queue"`` / ``"direct"``). Together
    #: with *reason* it identifies the row (AC3): the occupancy table pins the
    #: same governing reason on both paths, while this contract table keeps
    #: exactly one row per reason.
    path: str | None = None
    #: ``new_tokens`` the refusal must advertise. Defaults to the shared
    #: ``PROMPT_NEW_TOKENS``; the ``prefill_budget_exceeded`` row reproduces the
    #: 2026-10-25 incident verbatim, so it advertises that prompt's size.
    expected_new_tokens: int = PROMPT_NEW_TOKENS


def _occupancy_row(reason: str, path: str) -> _RefusalContractRow:
    """Row for an ETA/occupancy reason, reusing the AC2 case table verbatim.

    The row is identified by ``(reason, path)`` (AC3): the same governing
    reason is pinned on both the queue and the free-slot path, so the case
    must be selected by the path it drives rather than by reason alone.
    """
    case = next(
        param.values[0]
        for param in _OCCUPANCY_REFUSAL_CASES
        if param.values[0].reason == reason
        and param.values[0].path == path
        and param.values[0].chain == "hybrid"
    )
    return _RefusalContractRow(
        reason=reason,
        trigger="occupancy",
        time_retryable=True,
        occupancy_case=case,
        path=path,
    )


#: The contract table: exactly one row per refusal reason, verbatim from the
#: per-reason contract of LP-0MVNTT4X8009IO2X (AC1/AC2/AC3) and the docs item
#: LP-0MVQ23BH7006HLKB (wait / compact / refuse).
_REFUSAL_CONTRACT_ROWS = [
    _occupancy_row("eta_exceeds_budget", path="queue"),
    # Only the free-slot ETA/budget bound keeps this token; the rows below it
    # are driven through the free-slot path too, so a relabel regression is
    # observable on the contract table itself (LP-0MVRO3AHN002UM1Q AC1/AC8).
    _occupancy_row("eta_exceeds_budget_direct", path="direct"),
    _occupancy_row("prefill_eta_exceeds_deadline", path="direct"),
    _occupancy_row("prefill_eta_exceeds_safety_budget", path="direct"),
    # Permanently over the flat cold-prefill cap: time cannot heal it. The
    # pin is declined for a too-large verdict (LP-0MVSLZY470051ZB2 AC4), so
    # the row asserts promotion to the remote tiers — the no-timer contract
    # still holds because waiting cannot help.
    _RefusalContractRow(
        reason="prefill_budget_exceeded",
        trigger="prefill_budget",
        time_retryable=False,
        promoted=True,
        expected_new_tokens=INCIDENT_NEW_TOKENS,
    ),
    # Cannot fit a KV slot: the remedy is compaction, not a wait. Same
    # promotion boundary as the row above.
    _RefusalContractRow(
        reason="context_too_large",
        trigger="context_bypass",
        time_retryable=False,
        promoted=True,
    ),
    # A real, finite unavailability: waiting helps, for the cooldown's length.
    _RefusalContractRow(
        reason="cooldown", trigger="cooldown", time_retryable=True
    ),
]

#: Every row is asserted green: the choke point refuses every exit, the
#: reason-token child records the per-branch tokens, and the non-admission
#: rows (cooldown, ``context_too_large``) advertise their real expiry/no-timer
#: contract since LP-0MVQ23B80009OZ9V. A future red row is a real failure.
_REFUSAL_CONTRACT_PARAMS = [
    pytest.param(row, id=row.reason) for row in _REFUSAL_CONTRACT_ROWS
]


async def _issue_cooldown_refusal(mixed_model_config) -> tuple:
    """A local-only client while its local entry cools down; remote available.

    Returns ``(response, dispatches)``. The ETA formula's answer is stubbed to
    a sentinel so a test can prove the advertised timer is not derived from it.
    """
    dispatched: list[str] = []

    async def _local(_req, _path):
        dispatched.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        dispatched.append("remote")
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        patch(
            "proxy.prefill_eta.suggested_retry_after_seconds",
            lambda *a, **k: ETA_FORMULA_SENTINEL_SECONDS,
        ),
        _guard_patches(tokens=PROMPT_NEW_TOKENS),
        _local_entry_in_cooldown(),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"x-local-preference": "local-preferred"}),
            "v1/chat/completions",
            mixed_model_config,
            _cold_budget_cfg(),
        )

    return result, dispatched


async def _issue_refusal(row: _RefusalContractRow, mixed_model_config) -> tuple:
    """Issue the request that must be refused for *row*; ``(response, calls)``."""
    if row.trigger == "occupancy":
        assert row.occupancy_case is not None
        return await _issue_occupancy_refusal(row.occupancy_case, mixed_model_config)
    if row.trigger == "prefill_budget":
        return await _issue_local_only_prefill_budget_refusal(mixed_model_config)
    if row.trigger == "context_bypass":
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
            patch(
                "proxy.provider._get_local_concurrency_info",
                _MutableConcurrency(0, 1),
            ),
            patch("proxy.provider.request_priority", return_value="low"),
            _guard_patches(tokens=PROMPT_NEW_TOKENS, skip_reason=row.reason),
        ):
            result = await provider.proxy_with_fallback(
                _DummyRequest(headers={"x-local-preference": "local-preferred"}),
                "v1/chat/completions",
                mixed_model_config,
                _cold_budget_cfg(),
            )
        return result, calls
    if row.trigger == "cooldown":
        return await _issue_cooldown_refusal(mixed_model_config)
    raise AssertionError(f"unknown refusal trigger {row.trigger!r}")


def test_refusal_contract_table_has_exactly_one_row_per_reason():
    """The table is the contract: one row per reason, no silent drop.

    A reason that disappears from the table would silently lose its retry
    story, so the reason set is pinned here (and only here — the per-reason
    expectations live in the rows themselves).
    """
    reasons = [row.reason for row in _REFUSAL_CONTRACT_ROWS]
    assert len(reasons) == len(set(reasons)), f"duplicate reason rows: {reasons}"
    # A row is identified by ``(reason, path)`` (AC3): the occupancy table
    # holds both paths for the same reason, so a duplicate identity would let
    # one of them silently go unpinned.
    identities = [(row.reason, row.path) for row in _REFUSAL_CONTRACT_ROWS]
    assert len(identities) == len(set(identities)), (
        f"duplicate (reason, path) rows: {identities}"
    )
    assert set(reasons) == {
        "eta_exceeds_budget",
        "eta_exceeds_budget_direct",
        "prefill_eta_exceeds_deadline",
        "prefill_eta_exceeds_safety_budget",
        "prefill_budget_exceeded",
        "context_too_large",
        "cooldown",
    }, "a refusal reason is missing from (or unexpected in) the contract table"

    not_time_retryable = {
        row.reason for row in _REFUSAL_CONTRACT_ROWS if not row.time_retryable
    }
    assert not_time_retryable == {"prefill_budget_exceeded", "context_too_large"}, (
        "only the causes waiting cannot fix may omit Retry-After/retry_at"
    )

    for row in _REFUSAL_CONTRACT_ROWS:
        if row.trigger == "occupancy":
            assert row.occupancy_case is not None
            assert row.occupancy_case.reason == row.reason, (
                "an occupancy row must reuse the AC2 case table, not restate "
                "its numbers"
            )
            assert row.occupancy_case.path == row.path, (
                "an occupancy row must drive the (reason, path) it names"
            )


@pytest.mark.parametrize(
    "row",
    _REFUSAL_CONTRACT_PARAMS,
    ids=[row.reason for row in _REFUSAL_CONTRACT_ROWS],
)
@pytest.mark.asyncio
async def test_refusal_reason_follows_the_contract_table(
    row: _RefusalContractRow, mixed_model_config
):
    """Per reason: status, timer presence/absence, reason naming, token evidence.

    A ``too_large`` row (``promoted=True``) asserts the promotion shape
    instead: remote serves the request with no refusal and no timer, because
    waiting cannot help and the pin is declined (LP-0MVSLZY470051ZB2 AC4).
    """
    result, dispatched = await _issue_refusal(row, mixed_model_config)

    if row.promoted:
        assert dispatched == ["remote"], (
            f"{row.reason}: a too-large pin-local request must reach the "
            f"remote tiers (dispatched={dispatched})"
        )
        assert result.status_code == 200, (
            f"{row.reason}: too-large must not be refused for local capacity, "
            f"got {result.status_code}"
        )
        headers = result.headers
        body = json.loads(result.body)
        assert headers.get("X-Local-Route") == "remote", (
            f"{row.reason}: promotion reports the remote route"
        )
        # Waiting cannot help: even a promoted request never advertises a
        # delay header it would not honour (parent retry contract).
        assert headers.get("Retry-After") is None, (
            f"{row.reason}: waiting cannot help a too-large request"
        )
        assert body.get("retryable") is not True, (
            f"{row.reason}: no retryable flag on a promoted request"
        )
        assert body.get("code") != provider.EXHAUSTION_CODE_LOCAL_ADMISSION, (
            f"{row.reason}: promotion is not a local-capacity refusal"
        )
        return

    assert dispatched == [], (
        f"{row.reason}: a refused request must never be dispatched locally or "
        "moved to a remote provider"
    )
    assert result.status_code == 429, (
        f"{row.reason}: every admission refusal answers 429"
    )
    headers = result.headers
    body = json.loads(result.body)

    assert headers.get("X-Local-Route") == "refused"
    advertised = " ".join(
        str(value or "")
        for value in (headers.get("X-Local-Fallback-Reason"), body.get("reason"))
    ).lower()
    assert row.reason.lower() in advertised, (
        f"{row.reason}: the refusal must name the reason that refused it, "
        f"got header={headers.get('X-Local-Fallback-Reason')!r} "
        f"body={body.get('reason')!r}"
    )

    # AC2/AC6: the timer is present exactly when waiting helps.
    assert (headers.get("Retry-After") is not None) is row.time_retryable, (
        f"{row.reason}: Retry-After must be "
        f"{'present' if row.time_retryable else 'absent'}"
    )
    assert (bool(body.get("retry_at"))) is row.time_retryable, (
        f"{row.reason}: retry_at must be "
        f"{'an RFC 3339 UTC instant' if row.time_retryable else 'absent'}"
    )
    assert (body.get("retry_after") is not None) is row.time_retryable, (
        f"{row.reason}: body retry_after must mirror the header presence"
    )
    assert body.get("retryable") is row.time_retryable, (
        f"{row.reason}: the body must say whether a retry can help"
    )
    if row.time_retryable:
        assert headers["Retry-After"] == str(body["retry_after"]), (
            f"{row.reason}: the header and the body must advertise one delay"
        )
        _parse_rfc3339_utc(body["retry_at"])

    # AC2: the admission token evidence is present on *every* refusal.
    assert (
        int(headers["X-Local-Admission-New-Tokens"]) == row.expected_new_tokens
    ), f"{row.reason}: the client needs the token evidence to size a compaction"
    assert (
        int(headers["X-Local-Admission-Budget-Tokens"]) == COLD_PREFILL_BUDGET_TOKENS
    )
    assert body.get("new_tokens") == row.expected_new_tokens
    assert body.get("budget_tokens") == COLD_PREFILL_BUDGET_TOKENS


@pytest.mark.asyncio
async def test_cooldown_refusal_advertises_the_cooldown_remainder(
    mixed_model_config,
):
    """AC7: a cooldown refusal advertises the cooldown, not the ETA formula.

    The local entry is cooling down for :data:`COOLDOWN_REMAINDER_SECONDS` and
    ``suggested_retry_after_seconds()`` is stubbed to
    :data:`ETA_FORMULA_SENTINEL_SECONDS`, so the advertised delay can only be
    the real cooldown remainder.
    """
    result, dispatched = await _issue_cooldown_refusal(mixed_model_config)

    assert dispatched == [], (
        "X-Local-Preference: local-only means refuse, not fall through to remote"
    )
    assert result.status_code == 429
    assert result.headers.get("X-Local-Route") == "refused"

    body = json.loads(result.body)
    advertised_reason = " ".join(
        str(value or "")
        for value in (
            result.headers.get("X-Local-Fallback-Reason"),
            body.get("reason"),
        )
    ).lower()
    assert "cooldown" in advertised_reason, (
        "the refusal must attribute the refusal to the cooldown, got "
        f"{advertised_reason!r}"
    )

    retry_after = int(result.headers["Retry-After"])
    assert retry_after == body["retry_after"], (
        "the Retry-After header and the body must advertise one delay"
    )
    assert retry_after != ETA_FORMULA_SENTINEL_SECONDS, (
        "the cooldown remainder must come from real availability state, not "
        "from the ETA formula"
    )
    assert COOLDOWN_REMAINDER_SECONDS - 2 <= retry_after <= COOLDOWN_REMAINDER_SECONDS, (
        f"Retry-After must be the cooldown remainder "
        f"(~{COOLDOWN_REMAINDER_SECONDS}s), got {retry_after}s"
    )

    retry_at = _parse_rfc3339_utc(body["retry_at"])
    expected_at = datetime.now(UTC) + timedelta(seconds=retry_after)
    assert abs((retry_at - expected_at).total_seconds()) <= RETRY_AT_TOLERANCE_SECONDS, (
        f"retry_at {retry_at.isoformat()} must be the advertised instant, got "
        f"{expected_at.isoformat()}"
    )
    assert body.get("retryable") is True, "a cooldown is a wait the client can outlast"


# ---------------------------------------------------------------------------
# Capacity verdict in the refusal body and the single verdict log line
# (LP-0MVSMRSU5001JTMT, child of LP-0MVSMI7JK002FKUF)
#
# The pin-local refusal must say whether waiting can help: ``deferrable`` for a
# temporal exit (stay local, retry later) or ``too_large`` when the request
# itself exceeds the local serving envelope. Both surfaces are pinned here:
#
# - the 429 body gains exactly one field — ``verdict`` — beside ``reason``;
# - the ``local_only_refused`` line gains exactly one key — ``verdict`` — and
#   still names the parsed ``preference`` and the recorded ``reason``.
#
# TDD red phase: these assertions started ``xfail(strict=True)`` while the
# wiring child (LP-0MVSMINPR006SWT6) had not landed. That child removed the
# markers in the same change that added the behaviour, so a failure here now
# means the contract broke rather than that the wiring is pending.
# ---------------------------------------------------------------------------

#: Reused ``key=value`` parser shape (same as the log-grep tooling).
_VERDICT_KV_RE = re.compile(r"(\w+)=(\S+)")


def _parse_verdict_kv(line: str) -> dict[str, str]:
    """Parse a log line's ``key=value`` pairs (the operator grep shape)."""
    return {match.group(1): match.group(2) for match in _VERDICT_KV_RE.finditer(line)}


def _local_only_refusal_lines(caplog) -> list[str]:
    """Every ``local_only_refused`` line captured in *caplog*."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("local_only_refused ")
    ]


#: The observed 2026-10-28 incident shape: the priced own-ETA (31.7 s) fits the
#: 60 s budget, the projection with one occupant (63.4 s) does not, and the
#: prompt (6 627 new tokens) is far inside the 25 000-token cold-prefill cap.
_INCIDENT_ATTEMPT: dict = {
    "status": "local_admission_reject",
    "reason": "eta_exceeds_budget_direct",
    "eta_prefill_seconds": 31.7,
    "budget_seconds": 60.0,
    "projected_wait_seconds": 63.4,
    "new_tokens": 6_627,
    "budget_tokens": 25_000,
}

#: Body keys the local-only refusal carries today (before ``verdict``). Pinned
#: literally so a rename or a silent removal fails the additive-only guard.
_BODY_KEYS_BEFORE_VERDICT = frozenset(
    {
        "error",
        "code",
        "detail",
        "reason",
        "eta_prefill_seconds",
        "budget_seconds",
        "retryable",
        "retry_after",
        "suggested_action",
        "projected_wait_seconds",
        "retry_at",
        "new_tokens",
        "budget_tokens",
    }
)

def test_incident_refusal_body_carries_the_deferrable_verdict():
    """AC1: the incident shape is temporal, and nothing else about it moves."""
    result = provider._build_local_only_refusal_response(dict(_INCIDENT_ATTEMPT))

    assert result.status_code == 429
    body = json.loads(result.body)
    assert body["verdict"] == "deferrable"
    assert body["reason"] == "eta_exceeds_budget_direct"

    # The retry story stays exactly what ``_refusal_retry_timing`` produced —
    # recomputed here so a timing change could never ride along with the
    # verdict (re-specified, not re-implemented).
    expected = provider._refusal_retry_timing(
        "eta_exceeds_budget_direct",
        eta_prefill_seconds=31.7,
        budget_seconds=60.0,
        projected_wait_seconds=63.4,
    )
    assert body["retryable"] is expected.retryable
    assert body["retry_after"] == expected.retry_after
    # ``retry_at`` is stamped from ``now`` inside the builder, so a recomputed
    # expectation taken microseconds later cannot be string-equal — compare the
    # absolute instants within a tolerance instead of re-specifying the value.
    delta = abs(
        _parse_rfc3339_utc(body["retry_at"])
        - _parse_rfc3339_utc(expected.retry_at)
    )
    assert delta <= timedelta(seconds=2), (
        f"retry_at must be the recomputed instant (now + retry_after); "
        f"body={body['retry_at']!r} expected≈{expected.retry_at!r}"
    )
    assert result.headers["Retry-After"] == str(expected.retry_after)

    # Existing fields and headers are untouched.
    assert body["projected_wait_seconds"] == 63.4
    assert body["new_tokens"] == 6_627
    assert body["budget_tokens"] == 25_000
    assert result.headers["X-Local-Route"] == "refused"
    assert (
        result.headers["X-Local-Fallback-Reason"] == "eta_exceeds_budget_direct"
    )
    assert result.headers["X-Local-Admission"] == "reject"


def test_refusal_body_keys_are_additive_only():
    """AC6: exactly one new key — nothing renamed, nothing removed."""
    result = provider._build_local_only_refusal_response(dict(_INCIDENT_ATTEMPT))
    body = json.loads(result.body)

    assert set(body) == _BODY_KEYS_BEFORE_VERDICT | {"verdict"}


@pytest.mark.parametrize(
    "reason", ["prefill_budget_exceeded", "context_too_large"]
)
def test_too_large_refusals_carry_the_too_large_verdict(reason):
    """AC2: both permanent size exits are ``too_large`` with no retry timer."""
    result = provider._build_local_only_refusal_response(
        {
            "status": "local_admission_reject",
            "reason": reason,
            "eta_prefill_seconds": 0.0,
            "budget_seconds": 60.0,
            "new_tokens": 31_246,
            "budget_tokens": 25_000,
        }
    )

    assert result.status_code == 429
    body = json.loads(result.body)
    assert body["verdict"] == "too_large"
    assert body["reason"] == reason
    assert "Retry-After" not in result.headers
    assert "retry_at" not in body
    assert body["retryable"] is False


def test_one_verdict_log_line_per_refusal(caplog):
    """AC3: one line per refusal, naming preference + verdict + reason."""
    caplog.set_level(logging.INFO, logger="llama-proxy")

    provider._build_local_only_refusal_response(dict(_INCIDENT_ATTEMPT))

    lines = _local_only_refusal_lines(caplog)
    assert len(lines) == 1, f"one line per refusal; got {lines!r}"
    fields = _parse_verdict_kv(lines[0])
    assert fields.get("reason") == "eta_exceeds_budget_direct"
    assert fields.get("verdict") == "deferrable"
    assert fields.get("preference"), (
        f"the line must name the intent that produced the refusal; got {fields!r}"
    )


# ---------------------------------------------------------------------------
# The 2026-10-28 incident, end-to-end (LP-0MVSHXTX1007D58Z AC2)
#
# The refusal body contract above is pinned at builder level. This section
# replays the *whole* request through ``proxy_with_fallback`` with the numbers
# the incident log line recorded, because the regression that mattered was not
# the payload but the routing: a fits-local, ``local-preferred`` request was
# handed to a paid provider.
#
# Only this section pins literal numbers (taken from the log line); every other
# row in the suite derives its expectations from config plus the projection.
# ---------------------------------------------------------------------------

#: The priced own-ETA of the incident request: it fits the 60 s wait budget.
INCIDENT_DEFERRAL_ETA_SECONDS = 31.7
#: The projection with one occupant ahead of it: it does not.
INCIDENT_DEFERRAL_PROJECTED_WAIT_SECONDS = 63.4
#: The wait budget the caller allowed.
INCIDENT_DEFERRAL_BUDGET_SECONDS = 60.0
#: New (uncached) tokens the guard priced — far inside the cold-prefill cap.
INCIDENT_DEFERRAL_NEW_TOKENS = 6_627
#: The flat cold-prefill cap in force, so the cap cannot be what refused it.
INCIDENT_DEFERRAL_BUDGET_TOKENS = 25_000
#: ``ceil(63.4 - 60.0)``: how much longer than the budget the wait was.
INCIDENT_DEFERRAL_RETRY_AFTER = 4

_INCIDENT_DEFERRAL_CASE = _OccupancyRefusalCase(
    reason="eta_exceeds_budget",
    path="queue",
    eta_prefill_seconds=INCIDENT_DEFERRAL_ETA_SECONDS,
    projected_wait_seconds=INCIDENT_DEFERRAL_PROJECTED_WAIT_SECONDS,
    budget_seconds=INCIDENT_DEFERRAL_BUDGET_SECONDS,
    expected_retry_after=INCIDENT_DEFERRAL_RETRY_AFTER,
)


async def _issue_2026_10_28_incident(mixed_model_config) -> tuple:
    """Replay the incident request; return ``(response, dispatches)``.

    One occupied local slot (the request queued behind a single in-flight
    prefill), one remote provider available, and a ``local-preferred`` client.
    """
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    config = _queue_cfg(
        local_cold_prefill_budget_tokens=INCIDENT_DEFERRAL_BUDGET_TOKENS,
        contention_queue_max_wait_seconds=INCIDENT_DEFERRAL_BUDGET_SECONDS,
    )
    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=INCIDENT_DEFERRAL_NEW_TOKENS),
        _fixed_wait_projection(_INCIDENT_DEFERRAL_CASE),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"x-local-preference": "local-preferred"}),
            "v1/chat/completions",
            mixed_model_config,
            config,
        )
    return result, calls


@pytest.mark.asyncio
async def test_2026_10_28_incident_is_deferred_and_never_moved_remote(
    mixed_model_config,
):
    """AC2: the incident numbers defer and refuse, with **zero** remote dispatch.

    ``eta_prefill_s=31.7`` fits the 60 s budget, so the request is genuinely
    fits-local: waiting can help, the verdict is ``deferrable``, and a
    ``local-preferred`` client must be deferred rather than promoted to a paid
    provider. The refusal is the retryable 429, timed from the *projection*
    (``ceil(63.4 - 60) = 4 s``) and echoing the incident's own token evidence —
    the numbers a client needs to decide between retrying and compacting.
    """
    result, calls = await _issue_2026_10_28_incident(mixed_model_config)

    assert calls == [], (
        "the incident request is fits-local and local-preferred: it must never "
        f"be dispatched anywhere (dispatched={calls})"
    )
    assert result.status_code == 429, f"got {result.status_code}"
    assert result.headers.get("X-Local-Route") == "refused"
    assert result.headers.get("X-Local-Fallback-Reason") == (
        _INCIDENT_DEFERRAL_CASE.reason
    )

    body = json.loads(result.body)
    # The verdict comes from the production classifier, never a literal: a
    # rename in the owning item fails here instead of drifting.
    assert (
        admission_reserve.local_capacity_verdict(reason=body["reason"]).verdict
        == admission_reserve.CAPACITY_DEFERRABLE
    ), f"a temporal wait is never too_large; got reason={body['reason']!r}"
    assert body["verdict"] == admission_reserve.CAPACITY_DEFERRABLE
    assert body["verdict"] in admission_reserve.CAPACITY_VERDICTS

    # Retryable, with the incident's own arithmetic and an absolute instant.
    assert body["retryable"] is True
    assert body["retry_after"] == INCIDENT_DEFERRAL_RETRY_AFTER
    assert result.headers.get("Retry-After") == str(INCIDENT_DEFERRAL_RETRY_AFTER)
    retry_at = _parse_rfc3339_utc(body["retry_at"])
    expected_at = datetime.now(UTC) + timedelta(
        seconds=INCIDENT_DEFERRAL_RETRY_AFTER
    )
    assert abs((retry_at - expected_at).total_seconds()) <= (
        RETRY_AT_TOLERANCE_SECONDS
    ), "retry_at must be now + Retry-After"

    # The incident's own evidence, echoed unchanged (never recomputed).
    assert body["new_tokens"] == INCIDENT_DEFERRAL_NEW_TOKENS
    assert body["budget_tokens"] == INCIDENT_DEFERRAL_BUDGET_TOKENS
    assert body["projected_wait_seconds"] == pytest.approx(
        INCIDENT_DEFERRAL_PROJECTED_WAIT_SECONDS
    )
    assert body["budget_seconds"] == pytest.approx(INCIDENT_DEFERRAL_BUDGET_SECONDS)


@pytest.mark.asyncio
async def test_2026_10_28_incident_is_pinned_not_reported_as_a_dead_end(
    mixed_model_config, caplog
):
    """AC2: the incident is reported as a pin refusal, not as chain exhaustion.

    The incident surfaced as an exhaustion error, which reads as a dead end to
    an operator and to a client's retry logic. This refusal is produced *before*
    the queue (the projection already exceeds the budget), so the pin held and
    the single per-request outcome line reports ``outcome=pinned`` — the queue
    exits that spend the wait budget report ``outcome=deferred`` instead. Either
    way the refusal is attributable in ``proxy.log`` and is explicitly not a
    genuinely exhausted chain.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")

    result, _calls = await _issue_2026_10_28_incident(mixed_model_config)

    body = json.loads(result.body)
    assert body["error"] == "Local admission refused", (
        f"the incident was a local pin refusal, not chain exhaustion; got "
        f"error={body['error']!r}"
    )
    assert body["code"] == provider.EXHAUSTION_CODE_LOCAL_ADMISSION
    assert b"All providers exhausted" not in result.body

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("local_preference_resolved ")
    ]
    assert len(lines) == 1, f"one outcome line per request; got {lines!r}"
    fields = _parse_verdict_kv(lines[0])
    assert fields.get("outcome") == provider.LOCAL_ROUTING_OUTCOME_PINNED, (
        f"the pin held, so the outcome line must say so; got {lines[0]!r}"
    )
    assert fields.get("outcome") in provider.LOCAL_ROUTING_OUTCOMES
    assert fields.get("reason") == _INCIDENT_DEFERRAL_CASE.reason


async def _issue_guard_refusal(
    preference: str | None, *, tokens: int = INCIDENT_NEW_TOKENS
) -> tuple:
    """Drive the end-to-end over-budget refusal for *preference*.

    Returns ``(response, provider_calls)``; a non-pin-local request
    (``remote-ok``, or the absent-header default) falls through to remote with
    no refusal, a pin-local one is refused locally.
    *tokens* is the priced prompt size — the default is the incident shape
    (over the cold-prefill cap), a smaller one keeps the sole blocking signal
    temporal so a temporal exit can be asserted as ``deferrable``.
    """
    model_config = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {
                "name": "remote-fallback",
                "type": "remote",
                "endpoint": "https://api.example.com/v1",
            },
        ],
        "aliases": ["hybrid*"],
    }
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    headers = {"x-local-preference": preference} if preference else {}
    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=tokens),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers=headers),
            "v1/chat/completions",
            model_config,
            _cold_budget_cfg(),
        )
    return result, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("preference", ["remote-ok", None])
async def test_non_refusal_paths_log_no_verdict_line(preference, caplog):
    """AC3: only a refusal produces a verdict; fall-through logs none."""
    caplog.set_level(logging.INFO, logger="llama-proxy")

    result, calls = await _issue_guard_refusal(preference)

    assert result.status_code == 200, "the default client keeps the remote answer"
    assert calls == ["remote"]
    assert _local_only_refusal_lines(caplog) == []


@pytest.mark.asyncio
async def test_choke_point_refusal_logs_one_verdict_line(caplog):
    """AC3: the chain-cooldown choke-point refusal logs exactly one line."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    provider._provider_unavailable_until["local-llama"] = time.time() + 60
    try:
        # A prompt that fits the cold-prefill cap: the cooldown is then the
        # *only* blocking signal, so the verdict must be ``deferrable``
        # (waiting helps) rather than ``too_large`` (the prompt never fits).
        result, calls = await _issue_guard_refusal(
            "local-preferred", tokens=INCIDENT_BUDGET_TOKENS // 2
        )
    finally:
        provider._provider_unavailable_until.pop("local-llama", None)

    assert result.status_code == 429
    assert calls == [], "a pin-local client must never be moved remote"
    assert result.headers["X-Local-Fallback-Reason"] == "local_provider_cooldown"

    lines = _local_only_refusal_lines(caplog)
    assert len(lines) == 1, f"one line per refusal; got {lines!r}"
    fields = _parse_verdict_kv(lines[0])
    assert fields.get("reason") == "local_provider_cooldown"
    assert fields.get("verdict") == "deferrable"


@pytest.mark.asyncio
async def test_too_large_pin_local_promotes_instead_of_refusing(caplog):
    """Pin AC4: a too-large pin-local request must not be refused for capacity.

    The incident shape (``prefill_budget_exceeded``) outgrows the local
    serving envelope; waiting cannot help, so the pin is declined and the
    remote tiers serve the request — no 429, no refusal line, no promotion of
    a fits-local request either (LP-0MVSLZY470051ZB2 AC4; the chain-level
    strip belongs to LP-0MVSM06LB001PRU4).
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")

    result, calls = await _issue_guard_refusal("local-preferred")

    assert result.status_code == 200, (
        f"a too-large request must fall through to remote, got "
        f"{result.status_code}"
    )
    assert calls == ["remote"], f"the remote tiers must serve; got {calls!r}"
    assert _local_only_refusal_lines(caplog) == [], (
        "a too-large request must not produce a pin-local refusal line"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("preference", ["local-preferred"])
async def test_pin_local_with_a_free_slot_is_served_locally(
    mixed_model_config, preference
):
    """Pin AC2: a pin-local request that fits and finds a slot is served locally.

    The pin only ever removes the *remote* option; a request local can serve
    right now must be served locally with no refusal, no queueing and a single
    ``X-Local-Route: local`` stamp (parent AC2 / AC6). Only the live spelling is
    parametrised: the retired ``local-only`` is a ``400`` before routing
    (LP-0MVUH9PAZ002UAPA), pinned by ``test_local_preference_vocabulary_v2.py``.
    """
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
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"x-local-preference": preference}),
            "v1/chat/completions",
            mixed_model_config,
            _queue_cfg(),
        )

    assert result.status_code == 200, f"got {result.status_code}"
    assert calls == ["local"], f"the local route must serve; got {calls!r}"
    assert result.headers.get("X-Local-Route") == "local"
    assert contention_queue.queue_depth() == 0


# ---------------------------------------------------------------------------
# AC4/AC5 (LP-0MVSM06BK008FZUE): queue invariants of the deferral refusal
#
# A deferral ends at a contention-queue exit: the wait budget expired, the
# depth cap refused to enqueue the request, or the held lease outlived the
# lease queue. For a ``local-preferred`` request whose verdict is
# ``deferrable`` each of those exits must produce the retryable 429 exactly
# once, without leaving queue or lease state behind:
#
# - enqueued at most once (one ``wait_for_local_slot()`` call per request);
# - the queue depth back to its pre-request value (a seeded holder untouched);
# - no dispatch/lease record and no lease grant registered for the session;
# - ``X-Local-Route`` stamped exactly once by the refusal builder.
#
# The rows are driven through the real queue where the exit is a queue
# decision (a seeded holder reaches the depth cap deterministically) and by a
# stubbed expiry where the point is the bookkeeping, not the wait itself.
# ---------------------------------------------------------------------------

PIN_LOCAL = "local-preferred"


def _lease_active_response() -> Response:
    """The router's lease-held 503 (``no_slots_available``)."""
    return Response(
        content=json.dumps(
            {
                "error": {
                    "type": "server_busy",
                    "code": "no_slots_available",
                    "message": "Local backend busy. Owner session holds the lease.",
                },
                "status": 503,
                "reason": "local_lease_active",
                "local_owner_session_id": "owner-session",
            }
        ),
        status_code=503,
        media_type="application/json",
    )


async def _issue_deferral_exit(
    model_config: dict, trigger: str, extra_patches: list | None = None
) -> tuple:
    """Drive one deferral exit; return ``(response, dispatches, wait_calls)``.

    ``wait_calls`` records every ``contention_queue.wait_for_local_slot()``
    invocation, which is the enqueue-once invariant's observable evidence: a
    refused request may enter the queue at most once.
    """
    dispatches: list[str] = []
    wait_calls: list[int] = []
    real_wait = contention_queue.wait_for_local_slot

    async def _counting_wait(**kwargs):
        wait_calls.append(1)
        if trigger in ("queue_wait_expiry", "lease_active_fallback"):
            # Budget already spent and no slot freed within it (no real
            # sleeping in this test); the depth-cap row below exercises the
            # real cap check instead.
            return None
        return await real_wait(**kwargs)

    async def _local(_req, _path):
        dispatches.append("local")
        if trigger == "lease_active_fallback":
            return _lease_active_response()
        return _ok_response()

    async def _remote(_req, _path, _pc):  # pragma: no cover - must never run
        dispatches.append("remote")
        return _ok_response()

    if trigger == "queue_depth_cap":
        # One concurrent waiter holds the queue's only depth slot.
        contention_queue._waiters.append((0.0, None, "queue-holder", False, None))

    config = _queue_cfg(
        contention_queue_max_depth=1 if trigger == "queue_depth_cap" else 4,
    )
    concurrency = (1, 1) if trigger != "lease_active_fallback" else (0, 1)

    with ExitStack() as stack:
        stack.enter_context(patch("proxy.router.proxy_to_local", _local))
        stack.enter_context(patch("proxy.server.proxy_to_remote", _remote))
        stack.enter_context(
            patch(
                "proxy.provider._get_local_concurrency_info",
                _MutableConcurrency(*concurrency),
            )
        )
        stack.enter_context(
            patch("proxy.provider.request_priority", return_value="low")
        )
        stack.enter_context(
            patch("proxy.contention_queue.wait_for_local_slot", _counting_wait)
        )
        for ctx in extra_patches or []:
            stack.enter_context(ctx)
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"X-Local-Preference": PIN_LOCAL}),
            "v1/chat/completions",
            model_config,
            config,
        )
    return result, dispatches, wait_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trigger", "expected_reason", "expected_dispatches", "seeded"),
    [
        ("queue_depth_cap", "fallback_after_queue", [], 1),
        ("queue_wait_expiry", "fallback_after_queue", [], 0),
        ("lease_active_fallback", "local_lease_active", ["local"], 0),
    ],
    ids=["queue_depth_cap", "queue_wait_expiry", "lease_active_fallback"],
)
async def test_deferral_exit_refusal_leaks_no_queue_slot_or_lease(
    mixed_model_config, trigger, expected_reason, expected_dispatches, seeded
):
    """Every deferral exit: one enqueue attempt, no queue/lease leak, one stamp."""
    import proxy.server as proxy_server

    depth_before = contention_queue.queue_depth()
    records_before = dict(proxy_server.local_dispatch_records)
    grants_before = dict(contention_queue._local_grant_times)

    result, dispatches, wait_calls = await _issue_deferral_exit(
        mixed_model_config, trigger
    )

    assert dispatches == expected_dispatches, (
        f"{trigger}: a deferred pin-local request is refused, never promoted "
        f"(dispatched={dispatches})"
    )
    # Enqueue-once: the request is offered to the queue exactly once, never in
    # a loop (a second attempt would mean the refusal re-entered the queue).
    assert wait_calls == [1], (
        f"{trigger}: expected exactly one queue attempt, got {len(wait_calls)}"
    )
    # Depth restored: only the deliberately seeded holder remains.
    assert contention_queue.queue_depth() == depth_before + seeded, (
        f"{trigger}: the refusal leaked a queue slot "
        f"(depth {contention_queue.queue_depth()}, seeded {seeded})"
    )
    # No lease was taken for a request that is being refused.
    assert proxy_server.local_dispatch_records == records_before, (
        f"{trigger}: a refused request must not leave a dispatch/lease record"
    )
    assert contention_queue._local_grant_times == grants_before, (
        f"{trigger}: a refused request must not be registered as a lease owner"
    )

    assert result.status_code == 429, f"{trigger}: got {result.status_code}"
    assert result.headers.getlist("x-local-route") == ["refused"], (
        f"{trigger}: X-Local-Route must be stamped exactly once, got "
        f"{result.headers.getlist('x-local-route')!r}"
    )
    body = json.loads(result.body)
    assert body.get("reason") == expected_reason, (
        f"{trigger}: the refusal must name {expected_reason!r}, got "
        f"{body.get('reason')!r}"
    )
    assert result.headers.get("X-Local-Fallback-Reason") == expected_reason
    assert body.get("retryable") is True, (
        f"{trigger}: a bounded local-capacity wait is retryable"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["queue_depth_cap", "queue_wait_expiry"])
async def test_deferral_exit_refuses_before_resolving_a_remote_candidate(
    mixed_model_config, trigger
):
    """The queue exit refuses *where it happens*, not after a remote lookup.

    Deliverable: the refusal is returned before any other candidate is
    resolved — so the chain is resolved exactly once (the local entry) and a
    remote provider is never even considered for a request that is being
    refused. A regression to the loop-head-only refusal would resolve twice.
    """
    resolutions: list = []
    real_resolve = provider._resolve_provider_with_exclusions

    def _spy(*args, **kwargs):
        resolved = real_resolve(*args, **kwargs)
        resolutions.append((resolved or {}).get("name"))
        return resolved

    result, _dispatches, _waits = await _issue_deferral_exit(
        mixed_model_config,
        trigger,
        extra_patches=[
            patch.object(provider, "_resolve_provider_with_exclusions", _spy)
        ],
    )

    assert result.status_code == 429, f"{trigger}: got {result.status_code}"
    assert resolutions == ["local-llama"], (
        f"{trigger}: the refusal must come from the queue exit itself, before "
        f"the next candidate is resolved (resolved={resolutions})"
    )


# ---------------------------------------------------------------------------
# Truthful fallback accounting + attributable refusal context
# (LP-0MVNTJQVB007QWEZ)
#
# The 2026-10-25 diagnosis of session ``herdr-1792897705-4039879-16152``
# needed to tell "local refused the request by design" from "the chain really
# ran out". Two things broke that:
#
# - the ``local_admission_guard_direct_fallback … → routing to next provider``
#   line was emitted *before* the pin-local branch returned the 429, so the
#   log claimed routing that never happened (AC1);
# - the refusal line named the reason and the intent but not the dispatch
#   context or the decision evidence, so counting refusals per session /
#   provider / priority needed other lines (AC2).
#
# Every test below greps the same public log contract an operator does: one
# ``local_only_refused`` line per refused request, no false fallback line.
# ---------------------------------------------------------------------------

#: The 2026-10-25 refusal's session id — the AC5 reproduction case.
INCIDENT_REFUSAL_SESSION = "herdr-1792897705-4039879-16152"

#: The operator-facing doc that shows the incident's worked-example log output
#: (AC5). The reproduction below asserts the example *is* the line it emits, so
#: the runbook can never show output no build produces.
_ROUTING_DOC = Path(__file__).resolve().parents[1] / "docs" / "routing.md"


def _documented_incident_refusal_line() -> str:
    """The ``local_only_refused`` line the docs show for the incident session."""
    documented = [
        line.strip()
        for line in _ROUTING_DOC.read_text().splitlines()
        if line.strip().startswith("local_only_refused ")
        and f"session={INCIDENT_REFUSAL_SESSION}" in line
    ]
    assert len(documented) == 1, (
        "proxy/docs/routing.md must show exactly one worked-example refusal "
        f"line for session {INCIDENT_REFUSAL_SESSION}; got {documented!r}"
    )
    return documented[0]


def _log_messages(caplog) -> list[str]:
    """Every captured message, in emission order."""
    return [record.getMessage() for record in caplog.records]


async def _issue_direct_guard_refusal(
    mixed_model_config, preference: str
) -> tuple:
    """Drive the direct (free-slot) guard path for *preference*.

    A 100k-token cache-cold prompt is priced at ~468 s against the 60 s wait
    budget while a local slot is free, so the direct guard refuses. A
    pin-local client gets the 429; ``remote-ok`` falls through to remote.
    Returns ``(response, dispatches)``.
    """
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    # Cache-cold 100k prompt at ~3.9 ms/token ≈ 468 s ≫ 60 s budget.
    _seed_calibration(tokens=100_000, ms_per_token=3.9)
    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=100_000),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(
                headers={
                    "x-local-preference": preference,
                    "x-session-id": INCIDENT_REFUSAL_SESSION,
                }
            ),
            "v1/chat/completions",
            mixed_model_config,
            _free_slot_cfg(),
        )
    return result, calls


@pytest.mark.asyncio
async def test_direct_guard_pin_refusal_is_attributable_and_claims_no_fallback(
    mixed_model_config, caplog
):
    """AC1/AC2/AC5: the 2026-10-25 refusal, reproduced end-to-end.

    The refused ``local-preferred`` request must leave exactly one greppable
    ``local_only_refused`` line carrying the dispatch context (session,
    provider, priority, ``route=refused``) and the admission decision's own
    evidence (tokens, ETA, budget) — and the log must not claim it routed to
    the next provider, because it did not.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")

    result, calls = await _issue_direct_guard_refusal(
        mixed_model_config, "local-preferred"
    )

    assert result.status_code == 429, (
        f"a pin-local refusal is the retryable 429, got {result.status_code}"
    )
    assert calls == [], (
        f"a refused pin-local request never dispatches, got {calls}"
    )

    messages = _log_messages(caplog)
    # AC2: exactly one countable refusal line, and it names everything the
    # operator needs to attribute the 429 from the log alone.
    lines = [m for m in messages if m.startswith("local_only_refused ")]
    assert len(lines) == 1, f"exactly one refusal line per request; got {lines!r}"
    fields = _parse_verdict_kv(lines[0])
    assert fields.get("reason") == "eta_exceeds_budget_direct"
    assert fields.get("preference") == "local-preferred"
    assert fields.get("session") == INCIDENT_REFUSAL_SESSION, (
        f"the refusal must name the session it refused; got {fields!r}"
    )
    assert fields.get("provider") == "local-llama", (
        f"the refusal must name the provider it refused; got {fields!r}"
    )
    assert fields.get("priority") == "low"
    assert fields.get("route") == "refused"
    # The numbers are the admission decision's own (never re-derived here).
    assert int(fields.get("new_tokens", -1)) == 100_000
    assert int(fields.get("budget_tokens", -1)) == (
        provider._cold_prefill_budget_tokens(_free_slot_cfg())
    )
    assert float(fields.get("eta_prefill_seconds", 0.0)) > 0.0
    assert float(fields.get("budget_seconds", 0.0)) > 0.0

    # AC5: the worked example in proxy/docs/routing.md is *this* line — the
    # runbook must show output the build really produces, and the doc is what
    # makes the incident verifiable outside the work item.
    assert lines[0] == _documented_incident_refusal_line(), (
        "the documented worked example must be the refusal line this "
        "reproduction emits; update proxy/docs/routing.md with the emitted line"
    )

    # AC1: nothing was routed, so nothing may claim it was.
    assert [
        m
        for m in messages
        if m.startswith("local_admission_guard_direct_fallback")
    ] == [], (
        "a refused local-only request must not log '→ routing to next "
        f"provider'; got {messages!r}"
    )


@pytest.mark.asyncio
async def test_non_pinned_direct_fall_through_keeps_the_fallback_line(
    mixed_model_config, caplog
):
    """AC1/AC4: the truthful half — a real fall-through still says so.

    Regression guard: moving the line behind the pin check must not silence it
    for the ``remote-ok`` client that genuinely moves to the next provider.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")

    result, calls = await _issue_direct_guard_refusal(
        mixed_model_config, "remote-ok"
    )

    assert result.status_code == 200, "remote-ok keeps the remote answer"
    assert calls == ["remote"], f"remote-ok falls through; got {calls}"

    messages = _log_messages(caplog)
    fallback = [
        m for m in messages if m.startswith("local_admission_guard_direct_fallback")
    ]
    assert len(fallback) == 1, (
        f"a real fall-through logs the line exactly once; got {fallback!r}"
    )
    assert "→ routing to next provider" in fallback[0]
    assert "reason=eta_exceeds_budget_direct" in fallback[0]
    assert f"session={INCIDENT_REFUSAL_SESSION}" in fallback[0], (
        f"the fall-through line names its session; got {fallback[0]!r}"
    )
    assert [m for m in messages if m.startswith("local_only_refused ")] == [], (
        "a served request is not a refusal"
    )


@pytest.mark.asyncio
async def test_contention_queue_pin_refusal_carries_dispatch_context(
    mixed_model_config, caplog
):
    """AC2/AC4: the contention-queue refusal path logs the same context.

    Every slot is busy, so the request reaches the queue-entry guard, which
    refuses a ``local-preferred`` client with a deferrable verdict. The
    refusal line must name the session, provider, priority and route exactly as
    the direct path does.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    case = _OccupancyRefusalCase(**_ETA_EXCEEDS_BUDGET_CASE)

    dispatched: list[str] = []

    async def _local(_req, _path):
        dispatched.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):  # pragma: no cover - must never run
        dispatched.append("remote")
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=PROMPT_NEW_TOKENS),
        _fixed_wait_projection(case),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(
                headers={
                    "x-local-preference": "local-preferred",
                    "x-session-id": INCIDENT_REFUSAL_SESSION,
                }
            ),
            "v1/chat/completions",
            mixed_model_config,
            _case_cfg(case),
        )

    assert result.status_code == 429, f"got {result.status_code}"
    assert dispatched == [], f"a refused request never dispatches; got {dispatched}"

    lines = [m for m in _log_messages(caplog) if m.startswith("local_only_refused ")]
    assert len(lines) == 1, f"exactly one refusal line per request; got {lines!r}"
    fields = _parse_verdict_kv(lines[0])
    assert fields.get("reason") == case.reason
    assert fields.get("session") == INCIDENT_REFUSAL_SESSION
    assert fields.get("provider") == "local-llama"
    assert fields.get("priority") == "low"
    assert fields.get("route") == "refused"
    assert int(fields.get("new_tokens", -1)) == PROMPT_NEW_TOKENS
    assert float(fields.get("eta_prefill_seconds", 0.0)) == pytest.approx(
        case.eta_prefill_seconds, abs=0.1
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "trigger",
    ["queue_depth_cap", "queue_wait_expiry", "lease_active_fallback"],
)
async def test_deferral_exit_pin_refusal_logs_the_dispatch_context(
    mixed_model_config, caplog, trigger
):
    """AC2/AC4: the queue exits and the lease path log the same context.

    Both the spent-deferral exits and the ``local_lease_active`` exit refuse a
    ``local-preferred`` client; each must leave exactly one countable refusal
    line naming the session, the provider, the priority and the refused route.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")

    result, _dispatches, _waits = await _issue_deferral_exit(
        mixed_model_config, trigger
    )

    assert result.status_code == 429, f"{trigger}: got {result.status_code}"
    lines = [m for m in _log_messages(caplog) if m.startswith("local_only_refused ")]
    assert len(lines) == 1, (
        f"{trigger}: exactly one refusal line per request; got {lines!r}"
    )
    fields = _parse_verdict_kv(lines[0])
    assert fields.get("session") == "unknown", (
        f"{trigger}: the refusal names the session (``unknown`` when the "
        f"request carried none); got {fields!r}"
    )
    assert fields.get("provider") == "local-llama", (
        f"{trigger}: the refusal must name the provider; got {fields!r}"
    )
    assert fields.get("priority") == "low"
    assert fields.get("route") == "refused"


# ---------------------------------------------------------------------------
# AC2 (LP-0MW0KZR7A003UFQK): never bounce a request onto a chain that cannot
# serve it. On 2026-11-03 08:49:40 the guard refused a ``remote-ok`` request on
# an enforced ETA bound and routed it to a chain where every entry was
# deterministically skipped; at 08:50:41 the identical prompt was admitted and
# produced a first byte in 6 s.
# ---------------------------------------------------------------------------


def _dead_remote_chain() -> dict:
    """A hybrid chain whose only remote entry is outside its window right now."""
    now = datetime.now(UTC)
    start = (now.hour + 6) % 24
    end = (start + 1) % 24
    return {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"},
            {
                "name": "remote-asleep",
                "type": "remote",
                "endpoint": "https://api.example.com/v1",
                "available_times": [f"{start:02d}:00-{end:02d}:00"],
            },
        ],
        "aliases": ["hybrid*"],
    }


@pytest.mark.asyncio
async def test_direct_eta_refusal_admits_locally_when_no_remote_can_serve(caplog):
    """AC2: an ETA-bound refusal is only taken when a remote provider can take it.

    With every remote entry deterministically skipped (outside its window) the
    request must stay local and wait for its own prefill, not be handed to a
    chain that cannot serve it.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration(tokens=100_000, ms_per_token=3.9)  # ~390 s ≫ 60 s budget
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
            _DummyRequest(), "v1/chat/completions", _dead_remote_chain(),
            _free_slot_cfg(),
        )

    assert result.status_code == 200
    assert calls == ["local"], (
        "a request refused locally on an ETA bound must not be bounced onto a "
        "remote chain that cannot serve it"
    )
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard_local_wait" in messages
    assert "→ routing to next provider" not in messages
    assert "local_admission_guard_direct_fallback" not in messages


@pytest.mark.asyncio
async def test_dead_remote_chain_makes_the_eta_verdict_irrelevant(caplog):
    """AC4 (LP-0MW0KZR7A003UFQK): the 08:49:40 / 08:50:41 pairing is deterministic.

    Same prompt, same estimator, one run over the budget (which used to be
    refused and routed remote) and one within it (which was admitted). With a
    dead remote chain BOTH runs are served locally: flipping the enforcement
    must not flip the routing outcome.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration(tokens=100_000, ms_per_token=3.9)
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok_response()

    async def _run(tokens: int):
        with (
            patch("proxy.router.proxy_to_local", _local),
            patch("proxy.server.proxy_to_remote", _remote),
            patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
            patch("proxy.provider.request_priority", return_value="low"),
            _guard_patches(tokens=tokens),
        ):
            return await provider.proxy_with_fallback(
                _DummyRequest(), "v1/chat/completions", _dead_remote_chain(),
                _free_slot_cfg(),
            )

    over_budget = await _run(100_000)   # enforced: guard would have refused
    within_budget = await _run(10_000)  # occupancy cleared: guard admits

    assert over_budget.status_code == within_budget.status_code == 200
    assert calls == ["local", "local"], (
        f"the same prompt must get a single routing decision, got {calls}"
    )


# ---------------------------------------------------------------------------
# Deadline token capacity at admission (LP-0MW957QPH004644X AC2/AC4/AC5)
#
# The unit rows in ``test_deadline_token_capacity.py`` pin the decision, the
# published payload and the log line. These rows drive the same bound through
# the provider helpers on the direct/free-slot admission path so the shipped
# routing outcome is pinned too: a cold-basis prompt above the capacity is
# refused with its own reason, falls through to the remote tier and never
# queues, while the boundary and the rollbacks keep the old routing.
#
# The queue-entry guard is reachable only for a pin-local request (a
# ``remote-ok`` request falls back as soon as the slots are busy), and since
# LP-0MWFN1DIL002TTSP such a capacity refusal keeps its capacity reason and is
# promoted (served by the remote tier) instead of returning the retryable 429
# it used to — pinned by the ``test_pin_local_capacity_refusal_*`` rows below.
# ---------------------------------------------------------------------------

def _capacity_cfg(**server_overrides) -> dict:
    """A queue config with the deadline ENABLED, so the capacity bound exists.

    The seeded cold window prices a 40k-token prompt at 3.9 * 1.2 = 4.68
    ms/token, so the capacity for the 90 s deadline is ~19 230 tokens —
    derived in each row, never hard-coded.

    ``local_admission_guard_eta_percentile_min_tokens`` is raised above every
    fixture prompt so the ETA uses the fast solitary calibration while the
    capacity keeps the slow cold rate (LP-0MWM0CT2J006H0RX): with unmeasured
    residency the conservative whole-cold price otherwise exceeds the deadline
    on every capacity row, and the distinct capacity reason could not be
    isolated.
    """
    return _queue_cfg(
        local_prefill_deadline_seconds=90,
        local_admission_guard_eta_percentile_min_tokens=1_000_000,
        **server_overrides,
    )


def _seed_capacity_windows(
    tokens: int = 40_000,
    cold_ms_per_token: float = 3.9,
    solitary_ms_per_token: float = 1.0,
) -> None:
    """Calibrate the cold (capacity) and solitary (ETA) windows apart.

    The cold window sets the capacity (slow, 3.9 * 1.2 = 4.68 ms/token); the
    solitary window prices the ETA (1.0 * 1.2 = 1.2 ms/token), so a prompt
    above the capacity but inside the deadline isolates the capacity bound.
    """
    for _ in range(6):
        prefill_eta.record_cold_measured_sample(
            "Qwen3", tokens, 0.0, tokens, tokens * cold_ms_per_token
        )
        prefill_eta.record_dispatch_sample(
            "Qwen3", tokens, 0.0, tokens * solitary_ms_per_token
        )


def _capacity_tokens(config: dict, tokens: int = 40_000) -> int:
    capacity = prefill_eta.deadline_capacity("Qwen3", tokens, config)
    assert capacity.calibrated is True
    assert capacity.tokens is not None
    return capacity.tokens


@pytest.mark.asyncio
async def test_direct_dispatch_capacity_refusal_falls_through_to_remote(
    mixed_model_config, caplog
):
    """AC2: on the DIRECT (free-slot) path a prompt whose cold basis exceeds
    the capacity is refused with its own reason, never dispatched locally and
    never queued; the remote tier serves it. The reason is the capacity one,
    not ``prefill_eta_exceeds_deadline``, because the predicted-warm ETA alone
    would have admitted it."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_capacity_windows()
    config = _capacity_cfg()
    capacity = _capacity_tokens(config)
    prompt = capacity * 2  # still inside the same (16 384–65 536) bucket
    assert prompt < 65_536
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
        # The predicted-warm ETA is well inside every time bound; only the
        # cold-basis capacity refuses this prompt.
        _guard_patches(tokens=prompt, cached_ratio=0.95),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config, config,
        )

    assert result.status_code == 200
    assert calls == ["remote"], (
        "a capacity refusal must fall through to the remote tier, not "
        "dispatch or wait locally"
    )
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard decision=reject" in messages
    assert "reason=prefill_eta_exceeds_capacity" in messages
    assert "reason=prefill_eta_exceeds_deadline" not in messages
    assert f"deadline_capacity_tokens={capacity}" in messages
    assert "capacity_basis=cold" in messages
    assert "contention_queue_wait" not in messages, "must not enter the queue"


@pytest.mark.asyncio
async def test_direct_dispatch_admits_exactly_the_capacity(
    mixed_model_config, caplog
):
    """AC2 boundary at admission: exactly ``deadline_capacity_tokens`` on the
    cold basis is admitted and dispatched locally (the comparison is ``>``),
    so an off-by-one cannot start refusing feasible prompts."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_capacity_windows()
    config = _capacity_cfg()
    capacity = _capacity_tokens(config)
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
        _guard_patches(tokens=capacity, cached_ratio=0.95),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config, config,
        )

    assert result.status_code == 200
    assert calls == ["local"]
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard decision=admit" in messages
    assert "reason=prefill_eta_exceeds_capacity" not in messages


@pytest.mark.asyncio
async def test_free_pool_deadline_price_applies_with_a_decoder_only_neighbour(
    mixed_model_config, caplog
):
    """LP-0MXUAJS6G005RHW3 AC1/AC2: the production alternating-line pattern.

    On 2026-12-19 session 01a28d18-33e6-7208-9768-b8710c745ea9 was admitted on
    `busy_slots=0` lines with `budget_tokens=46153` and refused on
    `busy_slots=1 in_flight_prefills=0 gate_occupancy=0` lines with
    `budget_tokens=25000 deadline_capacity_tokens=unknown` for 30 869-38 451
    new-token prompts. A slot running a decode is not a busy prefill gate, so
    the cap is raised to the deadline capacity and the guard line says both
    the cap it used and why.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    config = _queue_cfg(
        local_prefill_deadline_seconds=180,
        contention_queue_max_wait_seconds=120,
        local_admission_guard_eta_percentile_min_tokens=1_000_000,
        local_cold_prefill_budget_tokens=25_000,
        local_free_pool_deadline_price=True,
    )
    _seed_capacity_windows()
    prompt = 30_000
    capacity = _capacity_tokens(config, tokens=prompt)
    assert 25_000 < prompt < capacity, (
        "fixture must sit between the flat cap and the deadline capacity"
    )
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
        # One free slot, one decoder occupying another; no prefill in flight.
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(1, 2)),
        patch("proxy.provider._local_gate_occupancy", return_value=(1, 0)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=prompt),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config, config,
        )

    assert result.status_code == 200
    assert calls == ["local"], (
        "a decoder-only neighbour blocks no prefill gate; the deadline cap must "
        f"admit a {prompt}-token prompt, got {calls}"
    )
    line = next(
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("local_admission_guard decision=")
    )
    assert "busy_slots=1 in_flight_prefills=0 gate_occupancy=0" in line
    assert f"budget_tokens={capacity}" in line
    assert f"deadline_capacity_tokens={capacity}" in line
    assert "free_pool_deadline_price=true" in line
    assert "budget_cap_reason=free_pool_deadline_price" in line


@pytest.mark.asyncio
async def test_observe_policy_admits_the_capacity_refusal(
    mixed_model_config, caplog
):
    """AC4 rollback (admission path): ``local_admission_guard_policy:
    observe`` logs the would-be capacity refusal (``decision=reject``,
    ``enforced=false``) and still dispatches locally — restoring today's
    routing while the number is validated in the log."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_capacity_windows()
    config = _capacity_cfg(local_admission_guard_policy="observe")
    capacity = _capacity_tokens(config)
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
        _guard_patches(tokens=capacity * 2, cached_ratio=0.95),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config, config,
        )

    assert result.status_code == 200
    assert calls == ["local"], "observe must never change the routing outcome"
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "reason=prefill_eta_exceeds_capacity" in messages
    assert "decision=reject" in messages
    assert "enforced=false" in messages


@pytest.mark.asyncio
async def test_uncalibrated_cold_window_never_refuses_at_admission(
    mixed_model_config, caplog
):
    """AC5 fail-open (admission path): with no cold calibration the capacity
    is not enforceable, so a large prompt is dispatched locally exactly as an
    uncalibrated guard does today."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    config = _capacity_cfg()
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
        _guard_patches(tokens=40_000, cached_ratio=0.95),  # no calibration
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config, config,
        )

    assert result.status_code == 200
    assert calls == ["local"], "an uncalibrated capacity must not refuse local work"
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "reason=prefill_eta_exceeds_capacity" not in messages

# ---------------------------------------------------------------------------
# Pin-local capacity refusal keeps the pin / advertises a retryable 429
# (LP-0MWFN1DIL002TTSP AC1/AC2/AC3)
#
# Observed before the fix: with ``X-Local-Preference: local-preferred`` and a
# prompt whose COLD basis exceeds the deadline token capacity (but is inside
# the flat cap), the pre-loop promotion adjudged the request ``deferrable``
# (it never prices the deadline capacity) and the direct/queue guard refusal
# kept the pin: the fall-through stamped the coarse ``local_admission_guard``
# on the request and the pin predicate rebuilt the verdict from that coarse
# token — ``429`` with ``"reason": "local_admission_guard"``, ``"verdict":
# "deferrable"``, ``"retryable": true`` and ``calls == []``.
#
# The fix prices the deadline token capacity (1) in the pre-loop promotion,
# so the too-large request is promoted exactly like the flat-cap one, and
# (2) in the single verdict implementation, so a capacity refusal can never be
# downgraded to ``deferrable`` — the verdict reads the decision's deadline
# capacity evidence even when a coarse fallback token is recorded. Finally the
# guard fall-through keeps the specific capacity reason instead of clobbering
# it with ``local_admission_guard``, so any refusal still produced carries the
# capacity reason and no retry timer (AC2).
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "concurrency", [(0, 1), (1, 1)],
    ids=["free-slot-direct", "busy-slot-queue"],
)
async def test_pin_local_capacity_refusal_is_promoted_not_refused(
    mixed_model_config, concurrency
):
    """AC1: pin-local + a cold basis above ``deadline_capacity_tokens`` is
    promoted — the local entry is stripped pre-loop and the remote tier serves
    it — exactly as a flat-cap ``prefill_budget_exceeded`` request is. Both
    the direct (free-slot) and the queue (busy-slot) paths that used to return
    the retryable deferrable 429 now serve remotely: ``200``, ``calls ==
    ["remote"]``, no local-admission refusal body and no retry timer."""
    _seed_capacity_windows()
    config = _capacity_cfg()
    capacity = _capacity_tokens(config)
    prompt = capacity * 2
    assert prompt < 65_536, "must stay inside the same calibration bucket"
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
        patch(
            "proxy.provider._get_local_concurrency_info",
            _MutableConcurrency(*concurrency),
        ),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=prompt, cached_ratio=0.95),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
            "v1/chat/completions",
            mixed_model_config,
            config,
        )

    assert result.status_code == 200, f"got {result.status_code}"
    assert calls == ["remote"], (
        "a capacity-exceeding pin-local request must be served by the remote "
        f"tier, never refused for local capacity; got dispatches={calls}"
    )
    assert result.headers.get("X-Local-Route") == "remote"
    assert result.headers.get("Retry-After") is None, (
        "waiting cannot help; a promoted request must not advertise a delay"
    )
    body = json.loads(result.body)
    assert body.get("code") != provider.EXHAUSTION_CODE_LOCAL_ADMISSION, (
        "promotion must not produce a local-capacity refusal"
    )
    assert body.get("verdict") != admission_reserve.CAPACITY_DEFERRABLE


@pytest.mark.asyncio
async def test_capacity_refusal_not_downgraded_by_coarse_fallback_reason(
    mixed_model_config, caplog
):
    """AC2: the pin predicate never rebuilds a capacity refusal as
    ``deferrable`` from the coarse ``local_admission_guard`` fallback token.

    This reproduces the exact observed condition: the direct guard refused with
    ``prefill_eta_exceeds_capacity`` (a ``too_large`` decision on the request)
    and the fall-through then stamped ``local_admission_guard``, which
    previously masked the capacity reason so the pin stayed and the refusal
    answered ``deferrable`` with a retry timer."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_capacity_windows()
    config = _capacity_cfg()
    capacity = _capacity_tokens(config)
    prompt = capacity * 2

    # The guard refusal exactly as ``_prefill_admission_guard`` builds it for
    # a predicted-warm (unmeasured residency) prompt whose cold basis exceeds
    # the deadline capacity.
    decision = prefill_eta.evaluate_admission(
        config,
        "Qwen3",
        prompt,
        0.95,
        "low",
        busy_slots=0,
        in_flight_prefills=0,
        residency_measured=False,
    )
    assert decision.reason == "prefill_eta_exceeds_capacity"
    assert decision.capacity_priced_tokens > decision.deadline_capacity_tokens

    request = _DummyRequest(headers=dict(PIN_LOCAL_HEADERS))
    request._local_admission_decision = decision
    # The guard fall-through clobbered the request reason with the coarse
    # token (LP-0MWFN1DIL002TTSP AC2 — this was the masking defect).
    provider._note_local_fallback_reason(request, "local_admission_guard")

    verdict = provider._local_capacity_verdict_for_request(request)
    assert verdict.verdict == admission_reserve.CAPACITY_TOO_LARGE, (
        "the decision's deadline-capacity evidence must win over the coarse "
        f"umbrella token; got {verdict}"
    )

    # The pin predicate therefore declines the pin: the request is never
    # refused for local capacity.
    assert (
        provider._local_preference_pins_local(request, "local-preferred")
        is False
    ), "a too-large capacity refusal must not hold the pin"


@pytest.mark.asyncio
async def test_capacity_refusal_payload_keeps_reason_and_no_timer():
    """AC2: a refusal that is still produced (a remote-less chain cannot be
    promoted) keeps ``reason=prefill_eta_exceeds_capacity``, a ``too_large``
    verdict and no retry timer — the payload contract the observed 429
    violated (it answered ``local_admission_guard`` / ``deferrable`` /
    ``retryable``)."""
    _seed_capacity_windows()
    config = _capacity_cfg()
    capacity = _capacity_tokens(config)
    prompt = capacity * 2
    remote_less_chain = {
        "providers": [
            {"name": "local-llama", "type": "local", "llama_model": "Qwen3"}
        ],
        "aliases": ["hybrid*"],
    }

    async def _local(_req, _path):
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch(
            "proxy.provider._get_local_concurrency_info",
            _MutableConcurrency(0, 1),
        ),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=prompt, cached_ratio=0.95),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers=dict(PIN_LOCAL_HEADERS)),
            "v1/chat/completions",
            remote_less_chain,
            config,
        )

    body = json.loads(result.body)
    assert result.status_code == 429, f"got {result.status_code}"
    assert body.get("reason") == "prefill_eta_exceeds_capacity", (
        "a capacity refusal must keep its own reason, never the coarse "
        f"local_admission_guard; got {body.get('reason')!r}"
    )
    assert (
        result.headers.get("X-Local-Fallback-Reason")
        == "prefill_eta_exceeds_capacity"
    )
    assert body.get("retryable") is False
    assert body.get("retry_after") is None
    assert result.headers.get("Retry-After") is None, (
        "waiting cannot help; a capacity refusal must not advertise a delay"
    )


# ---------------------------------------------------------------------------
# Warm follow-up admission parity and log attribution
# (LP-0MWLZGH1M001DO8T, parent AC4/AC6)
#
# The 18:19:10 regression: a pin-local warm follow-up (7.9 k tokens, 49 new,
# ``cached_ratio`` ~0.994) was priced at its cold rate (own prefill 22.6 s), so
# behind a 22.4 s occupant the projected wait was 45.2 s against the 30 s
# budget and the guard refused it (``eta_exceeds_budget_direct`` on the path
# that recorded it). With the intercept fit (LP-0MWLZGHN50003SKC) the pinned
# shape prices at ~0.52 s, so the same occupant leaves the projection at
# ~22.9 s — inside the budget — and the request is admitted.
#
# Both directions are pinned: the same entry point the router uses is driven
# with an occupant whose measured hold is under the budget (admit) and above it
# (still refuse), so the fix narrows the own-prefill term without widening any
# bound. The calibration window is the sibling warm-calibration item's own
# fixture (LP-0MWLZGGH30032K4E), reused rather than duplicated.
# ---------------------------------------------------------------------------

#: The 18:19:10 wait budget (shipped ``contention_queue_max_wait_seconds``) and
#: the occupant's measured hold recorded in that decision.
WARM_PARITY_BUDGET_S = 30.0
WARM_PARITY_OCCUPANT_HOLD_S = 22.4


def _warm_parity_cfg(**server_overrides) -> dict:
    """The 18:19:10 admission config: the queue budget is the binding bound."""
    return _queue_cfg(
        contention_queue_max_wait_seconds=WARM_PARITY_BUDGET_S,
        **server_overrides,
    )


def _assert_pinned_warm_shape(decision: prefill_eta.AdmissionDecision) -> None:
    """The decision priced the pinned warm shape, not an accidental proxy."""
    assert decision.new_tokens == PINNED_NEW_TOKENS
    assert decision.new_tokens <= 100
    assert decision.eta_pricing_ratio is not None
    assert decision.eta_pricing_ratio >= 0.99


def test_warm_follow_up_is_admitted_behind_a_within_budget_occupant():
    """Parent AC4 (18:19:10): the pinned warm follow-up is admitted.

    Replays the recorded decision inputs through the same
    ``evaluate_admission`` entry point the router uses: ``busy_slots=1`` and
    the occupant's **measured** hold of 22.4 s, against the 30 s budget. The
    post-fix own prefill is ~0.52 s, so the projection is ~22.9 s — inside the
    bound — and the verdict is an admit rather than ``eta_exceeds_budget``.
    """
    _seed_sub_second_warm_window()

    decision = prefill_eta.evaluate_admission(
        _warm_parity_cfg(),
        "Qwen3",
        PINNED_TOKENS,
        PINNED_CACHED_RATIO,
        "low",
        busy_slots=1,
        occupant_prefill_seconds=WARM_PARITY_OCCUPANT_HOLD_S,
    )

    assert decision.admit is True, f"expected an admit, got {decision.reason}"
    assert decision.reason == "within_budget"
    # The regression reason must not be reachable for this shape.
    assert decision.reason != "eta_exceeds_budget"
    _assert_pinned_warm_shape(decision)
    # The own-prefill term is the warm price, not the 22.6 s cold-rate figure.
    assert decision.eta_prefill_seconds is not None
    assert decision.eta_prefill_seconds < 5.0
    # The occupancy term is the occupant's own measured hold, and the
    # projection stays inside the budget.
    assert decision.occupant_hold_seconds == WARM_PARITY_OCCUPANT_HOLD_S
    assert decision.projected_wait_seconds is not None
    assert decision.projected_wait_seconds <= WARM_PARITY_BUDGET_S


def test_warm_follow_up_still_refused_when_the_occupant_exceeds_the_budget():
    """The bound was not widened: an over-budget occupant still refuses.

    Same warm prompt, same 30 s budget, but the occupant's measured hold is
    above the budget on its own (40 s). The projection (~40.5 s) is over the
    bound, so the guard still refuses with ``eta_exceeds_budget`` — the warm
    fix only narrows the own-prefill term, never the comparator.
    """
    _seed_sub_second_warm_window()
    occupant_hold_s = WARM_PARITY_BUDGET_S + 10.0

    decision = prefill_eta.evaluate_admission(
        _warm_parity_cfg(),
        "Qwen3",
        PINNED_TOKENS,
        PINNED_CACHED_RATIO,
        "low",
        busy_slots=1,
        occupant_prefill_seconds=occupant_hold_s,
    )

    assert decision.admit is False
    assert decision.reason == "eta_exceeds_budget"
    _assert_pinned_warm_shape(decision)
    # The refusal is the occupant's measured hold, not an inflated own ETA.
    assert decision.eta_prefill_seconds is not None
    assert decision.eta_prefill_seconds < 5.0
    assert decision.projected_wait_seconds is not None
    assert decision.projected_wait_seconds > WARM_PARITY_BUDGET_S


def _logged_field(line: str, field: str) -> float:
    """Read a numeric ``field=`` from a guard log line."""
    match = re.search(rf"\b{re.escape(field)}=([\d.]+)", line)
    assert match is not None, f"{field} missing from: {line}"
    return float(match.group(1))


@pytest.mark.asyncio
async def test_warm_guard_line_attributes_an_over_priced_eta(
    mixed_model_config, caplog
):
    """Parent AC6: one ``local_admission_guard`` line attributes the ETA.

    The failure-mode window (LP-0MWLZGGH30032K4E) pushes the cached rate to the
    revised ceiling, so the pinned follow-up is priced at ~4.1 s — still far
    above its 436 ms measured service, i.e. an over-priced ETA. Driving the
    real direct-dispatch path through ``proxy_with_fallback`` captures the
    single guard line; because it carries ``coded_tokens``,
    ``coded_ms_per_token`` and ``prefill_ms_per_token`` next to
    ``new_tokens``, the over-price is attributable from that line alone: a
    tiny ``new_tokens`` and a ``coded_ms_per_token`` pinned at the ceiling.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_failure_mode_window()

    async def _local(_req, _path):
        return _ok_response()

    async def _remote(_req, _path, _pc):
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        # Free slot: the direct-dispatch guard is the one that emits the line.
        patch("proxy.provider._get_local_concurrency_info", _MutableConcurrency(0, 1)),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(
            tokens=PINNED_TOKENS,
            cached_ratio=PINNED_CACHED_RATIO,
            # Measured resident prefix: the warm price is pinned on evidence,
            # not on the predicted ratio (LP-0MWM0CT2J006H0RX).
            measured_n_past=PINNED_TOKENS - PINNED_NEW_TOKENS,
        ),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(),
            "v1/chat/completions",
            mixed_model_config,
            _warm_parity_cfg(),
        )

    assert result.status_code == 200

    guard_lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("local_admission_guard decision=")
    ]
    assert len(guard_lines) == 1, f"expected one guard line, got {guard_lines}"
    line = guard_lines[0]

    # The priced components travel on the one line, alongside ``new_tokens``.
    # NB: not named ``field`` — that would shadow the ``dataclasses.field``
    # import used by the fixtures above (ruff F402).
    for field_name in (
        "new_tokens=",
        "coded_tokens=",
        "coded_ms_per_token=",
        "prefill_ms_per_token=",
        "base_prefill_ms=",
    ):
        assert field_name in line, f"{field_name} missing from: {line}"

    new_tokens = _logged_field(line, "new_tokens")
    coded_tokens = _logged_field(line, "coded_tokens")
    coded_ms = _logged_field(line, "coded_ms_per_token")
    prefill_ms = _logged_field(line, "prefill_ms_per_token")
    base_ms = _logged_field(line, "base_prefill_ms")
    eta_s = _logged_field(line, "eta_prefill_s")

    # The logged components rebuild the logged ETA — attribution, not a
    # re-derivation from the calibration.
    rebuilt_s = (
        base_ms + coded_tokens * coded_ms + new_tokens * prefill_ms
    ) / 1000.0
    assert rebuilt_s == pytest.approx(eta_s, abs=0.1)

    # The over-price is attributable: the ETA is dominated by the cached term
    # at the revised ceiling while the prompt has only 49 new tokens.
    assert new_tokens == PINNED_NEW_TOKENS
    assert coded_tokens > 1_000
    assert coded_ms == pytest.approx(
        prefill_eta.MAX_CODED_MS_PER_TOKEN, abs=1e-3
    )
    assert coded_tokens * coded_ms / 1000.0 > 0.8 * eta_s

# ---------------------------------------------------------------------------
# Recorded warm-prompt regression (LP-0MXUB6XBL009R0HK, parent
# LP-0MXUAIZFZ004KO2E)
#
# 2026-12-18 18:36:09 session herdr-1797618818-2668634-11120:
#   routing_check provider=local-qwen model=Qwen estimated_tokens=34219
#     new_tokens=4 cached_ratio=1.00 cache_state=warm
#   local_admission_guard decision=reject reason=prefill_budget_exceeded
#     new_tokens=34215 budget_tokens=25000 capacity_basis=cold
#     deadline_capacity_tokens=unknown eta_pricing_basis=measured
#     eta_pricing_ratio=0.0001
#   local_admission_guard_direct_fallback ... reason=prefill_budget_exceeded
#     free_slot=true → routing to next provider
#
# The deployed llama.cpp /slots snapshot reports no n_past and carries the
# cached prefix separately: n_prompt_tokens=34219,
# n_prompt_tokens_cache=34215, n_prompt_tokens_processed=4. Reading the
# processed count as the resident prefix priced 34215 new tokens against the
# 25 000 flat cap and bounced a warm prompt remote. This test replays the
# provider path end-to-end with that exact payload, built through the real
# derive_slots_from_payload() snapshot derivation: the recorded warm case must
# dispatch locally, never remote.
#
# LP-0MXUAJQS60060IO4: the misread fix (the cached prefix is the resident
# prefix, never n_prompt_tokens_processed) landed, so this regression is now a
# plain green test; the xfail marker that named the fix children is removed.
# ---------------------------------------------------------------------------

RECORDED_WARM_SESSION = "herdr-1797618818-2668634-11120"
RECORDED_WARM_TOKENS = 34_219
RECORDED_WARM_NEW_TOKENS = 4
RECORDED_WARM_CACHED_TOKENS = RECORDED_WARM_TOKENS - RECORDED_WARM_NEW_TOKENS


@pytest.mark.asyncio
async def test_recorded_warm_prompt_slot_snapshot_dispatches_local(
    mixed_model_config, caplog
):
    """End-to-end replay of the recorded 18:36:09 warm prompt.

    A warm ``routing_check`` (estimated 34219, new_tokens 4, cache_state=warm)
    paired with the deployed ``/slots`` shape (``n_prompt_tokens=34219``,
    ``n_prompt_tokens_cache=34215``, ``n_prompt_tokens_processed=4``) must be
    admitted locally by the admission guard — no ``prefill_budget_exceeded``
    refusal and no remote dispatch.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):  # pragma: no cover - must never run
        calls.append("remote")
        return _ok_response()

    payload = [
        {
            "id": 0,
            "is_processing": True,
            "n_prompt_tokens": RECORDED_WARM_TOKENS,
            "n_prompt_tokens_cache": RECORDED_WARM_CACHED_TOKENS,
            "n_prompt_tokens_processed": RECORDED_WARM_NEW_TOKENS,
        }
    ]
    derived = observability.derive_slots_from_payload(payload)
    assert derived is not None
    _available, _total, slots = derived

    previous_cache = list(observability._last_slot_details_cache)
    previous_at = observability._last_slot_details_at
    previous_owners = dict(session_registry._slot_owners)
    try:
        observability._last_slot_details_cache[:] = [dict(s) for s in slots]
        observability._last_slot_details_at = time.monotonic() - 0.5
        session_registry._slot_owners.clear()
        session_registry._slot_owners[("", 0)] = RECORDED_WARM_SESSION
        with (
            patch("proxy.router.proxy_to_local", _local),
            patch("proxy.server.proxy_to_remote", _remote),
            # Free slot: the direct-dispatch admission guard is the one the
            # recorded case hit.
            patch(
                "proxy.provider._get_local_concurrency_info",
                _MutableConcurrency(0, 1),
            ),
            patch("proxy.provider.request_priority", return_value="low"),
            _guard_patches(
                tokens=RECORDED_WARM_TOKENS,
                cached_ratio=RECORDED_WARM_CACHED_TOKENS
                / RECORDED_WARM_TOKENS,
            ),
        ):
            result = await provider.proxy_with_fallback(
                _DummyRequest(
                    headers={
                        "X-Local-Preference": "local-preferred",
                        "x-session-id": RECORDED_WARM_SESSION,
                    }
                ),
                "v1/chat/completions",
                mixed_model_config,
                # The recorded refusal carried the flat 25 000 cap
                # (budget_tokens=25000), so the deadline raise is off.
                _queue_cfg(
                    local_cold_prefill_budget_tokens=25_000,
                    local_free_pool_deadline_price=False,
                ),
            )
    finally:
        observability._last_slot_details_cache[:] = previous_cache
        observability._last_slot_details_at = previous_at
        session_registry._slot_owners.clear()
        session_registry._slot_owners.update(previous_owners)

    assert result.status_code == 200, f"got {result.status_code}"
    assert calls == ["local"], (
        "a warm 34219-token prompt whose /slots snapshot reports "
        f"n_prompt_tokens_cache={RECORDED_WARM_CACHED_TOKENS} and only "
        f"{RECORDED_WARM_NEW_TOKENS} new tokens must dispatch locally, not "
        f"remote; got {calls}"
    )
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "routing_check " in messages
    assert "cache_state=warm" in messages
    assert "new_tokens=4 " in messages
    assert "reason=prefill_budget_exceeded" not in messages


# ---------------------------------------------------------------------------
# LP-0MXUAJQS60060IO4 — the resident prefix is the cached prefix, never
# n_prompt_tokens_processed
#
# The deployed llama.cpp build reports the prompt state as
# ``n_prompt_tokens`` / ``n_prompt_tokens_cache`` / ``n_prompt_tokens_processed``
# and no ``n_past``. Reading ``n_prompt_tokens_processed`` (newly prefilled
# tokens) as the resident prefix priced a warm 34 219-token prompt at 34 215
# cold tokens; the ladder must read ``n_prompt_tokens_cache`` (falling back to
# ``n_past`` on older builds) and treat unknown as unknown. Prefill-progress
# reporting keeps its own field, unchanged.
# ---------------------------------------------------------------------------

DEPLOYED_WARM_PAYLOAD = [
    {
        "id": 0,
        "is_processing": True,
        "n_prompt_tokens": RECORDED_WARM_TOKENS,
        "n_prompt_tokens_cache": RECORDED_WARM_CACHED_TOKENS,
        "n_prompt_tokens_processed": RECORDED_WARM_NEW_TOKENS,
    }
]


@pytest.fixture
def _isolate_slot_snapshot():
    """Save/restore the cached ``/slots`` snapshot and ownership registry."""
    previous_cache = list(observability._last_slot_details_cache)
    previous_at = observability._last_slot_details_at
    previous_owners = dict(session_registry._slot_owners)
    try:
        yield
    finally:
        observability._last_slot_details_cache[:] = previous_cache
        observability._last_slot_details_at = previous_at
        session_registry._slot_owners.clear()
        session_registry._slot_owners.update(previous_owners)


def _install_slots_snapshot(payload: list, owner_session: str) -> dict:
    """Derive *payload* through the real snapshot path and install it."""
    derived = observability.derive_slots_from_payload(payload)
    assert derived is not None
    _available, _total, slots = derived
    observability._last_slot_details_cache[:] = [dict(s) for s in slots]
    observability._last_slot_details_at = time.monotonic() - 0.5
    session_registry._slot_owners.clear()
    session_registry._slot_owners[("", 0)] = owner_session
    return slots[0]


def test_derived_snapshot_separates_cached_prefix_from_progress(
    _isolate_slot_snapshot,
):
    """AC1/AC2: the snapshot carries the cached prefix as its own field.

    ``cached_prefix_tokens`` is ``n_prompt_tokens_cache`` (34 215), while
    ``context_tokens`` keeps the prefill-progress semantics (4) — the two
    quantities are no longer overloaded onto one field.
    """
    slot = _install_slots_snapshot(DEPLOYED_WARM_PAYLOAD, RECORDED_WARM_SESSION)
    assert slot["cached_prefix_tokens"] == RECORDED_WARM_CACHED_TOKENS
    assert slot["context_tokens"] == RECORDED_WARM_NEW_TOKENS


def test_resolve_resident_prefix_prices_cached_prefix_not_processed(
    _isolate_slot_snapshot,
):
    """AC1/AC3: the ladder returns the cached-prefix count, not the
    processed count, and the recorded case prices ~4 new tokens.
    """
    _install_slots_snapshot(DEPLOYED_WARM_PAYLOAD, RECORDED_WARM_SESSION)

    facts = provider.resolve_resident_prefix(
        RECORDED_WARM_SESSION, RECORDED_WARM_TOKENS
    )

    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
    assert facts.n_past_actual == RECORDED_WARM_CACHED_TOKENS, (
        "the resident prefix must be n_prompt_tokens_cache "
        f"({RECORDED_WARM_CACHED_TOKENS}), not n_prompt_tokens_processed "
        f"({RECORDED_WARM_NEW_TOKENS})"
    )
    assert facts.reuse_ratio == pytest.approx(
        RECORDED_WARM_CACHED_TOKENS / RECORDED_WARM_TOKENS
    )
    # The recorded regression's price: ~4 new tokens, never 34 215.
    priced_new_tokens = RECORDED_WARM_TOKENS - min(
        facts.n_past_actual, RECORDED_WARM_TOKENS
    )
    assert priced_new_tokens == RECORDED_WARM_NEW_TOKENS


def test_resolve_resident_prefix_eta_pricing_uses_cached_prefix(
    _isolate_slot_snapshot,
):
    """The admission guard's ETA prices from the cached-prefix measurement."""
    _install_slots_snapshot(DEPLOYED_WARM_PAYLOAD, RECORDED_WARM_SESSION)

    measured_n_past, facts = provider._resolve_eta_residency(
        None, RECORDED_WARM_SESSION, RECORDED_WARM_TOKENS
    )

    assert measured_n_past == RECORDED_WARM_CACHED_TOKENS
    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED


def test_unknown_cached_prefix_stays_unknown(_isolate_slot_snapshot):
    """A build reporting only ``n_prompt_tokens_processed`` leaves the
    prefix **unknown**: rung 1 must not fire on the processed count.
    """
    _install_slots_snapshot(
        [
            {
                "id": 0,
                "is_processing": True,
                "n_prompt_tokens": RECORDED_WARM_TOKENS,
                "n_prompt_tokens_processed": RECORDED_WARM_NEW_TOKENS,
            }
        ],
        RECORDED_WARM_SESSION,
    )

    facts = provider.resolve_resident_prefix(
        RECORDED_WARM_SESSION, RECORDED_WARM_TOKENS
    )

    # Unknown size + live ownership: the restore-path rung, never a measured
    # 4-token prefix.
    assert facts.source == provider.RESIDENCY_SOURCE_SESSION_SLOT
    assert facts.n_past_actual is None


def test_cached_prefix_falls_back_to_n_past(_isolate_slot_snapshot):
    """An older build with ``n_past`` and no cache field still measures."""
    _install_slots_snapshot([{"id": 0, "n_past": 500}], "sess-old-build")

    facts = provider.resolve_resident_prefix("sess-old-build", 1_000)

    assert facts.source == provider.RESIDENCY_SOURCE_MEASURED
    assert facts.n_past_actual == 500


def test_prefill_progress_source_semantics_unchanged():
    """AC2: the progress consumer keeps ``max(n_past, n_prompt_tokens_processed)``."""
    assert (
        observability._slot_context_tokens(
            {"n_past": 10, "n_prompt_tokens_processed": 4}
        )
        == 10
    )
    # Deployed shape: progress is the processed count, as before.
    assert (
        observability._slot_context_tokens(
            {
                "n_prompt_tokens": RECORDED_WARM_TOKENS,
                "n_prompt_tokens_cache": RECORDED_WARM_CACHED_TOKENS,
                "n_prompt_tokens_processed": RECORDED_WARM_NEW_TOKENS,
            }
        )
        == RECORDED_WARM_NEW_TOKENS
    )
    assert observability._slot_context_tokens({}) is None


def test_cached_prefix_source_preference():
    """AC1: the cached-prefix source prefers the cache field, then ``n_past``,
    and never the processed count.
    """
    assert (
        observability._slot_cached_prefix_tokens(
            {"n_prompt_tokens_cache": 7, "n_past": 3}
        )
        == 7
    )
    assert observability._slot_cached_prefix_tokens({"n_past": 3}) == 3
    assert (
        observability._slot_cached_prefix_tokens(
            {"n_prompt_tokens_processed": 4}
        )
        is None
    )
    assert observability._slot_cached_prefix_tokens({}) is None


def test_admission_reserve_live_pricing_uses_cached_prefix(_isolate_slot_snapshot):
    """The reservation path prices the reusable prefix from the cached prefix."""
    _install_slots_snapshot(DEPLOYED_WARM_PAYLOAD, RECORDED_WARM_SESSION)

    ratio, source = admission_reserve._resolve_cached_ratio(
        0.0, RECORDED_WARM_SESSION, RECORDED_WARM_TOKENS
    )

    assert source == "live"
    assert ratio == pytest.approx(
        RECORDED_WARM_CACHED_TOKENS / RECORDED_WARM_TOKENS
    )


# ---------------------------------------------------------------------------
# Gate/guard pricing reconciliation (LP-0MXUAJRHO005ROMN)
#
# The routing gate can prove a prompt warm (`cached_ratio=1.00`,
# `new_tokens=4`) while the admission guard's own measured prefix is
# implausibly small (the recorded 4-token/34 215-cold split). Reconciliation
# prices from the gate's warm evidence when that evidence is concrete
# (`cached_ratio >= 0.9`) AND the guard resolved a measured prefix; a
# genuinely unmeasured prompt still prices whole-cold (LP-0MWM0CT2J006H0RX).
# ---------------------------------------------------------------------------

def _gate_guard_config():
    return _queue_cfg(
        local_cold_prefill_budget_tokens=25_000,
        local_free_pool_deadline_price=False,
    )


def test_gate_warm_reconciles_implausibly_small_guard_measured_prefix(caplog):
    """AC1/AC3: gate-confirmed warm cache overrides a tiny measured prefix."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_calibration(tokens=RECORDED_WARM_TOKENS, ms_per_token=3.9)

    decision = prefill_eta.evaluate_admission(
        _gate_guard_config(),
        "Qwen3",
        RECORDED_WARM_TOKENS,
        1.0,
        "low",
        residency_measured=True,
        measured_n_past=RECORDED_WARM_NEW_TOKENS,
        gate_cached_ratio=1.0,
        gate_new_tokens=RECORDED_WARM_NEW_TOKENS,
    )

    assert decision.admit is True
    assert decision.reason != "prefill_budget_exceeded"
    assert decision.new_tokens == RECORDED_WARM_NEW_TOKENS
    # Both estimators' prices stay on the decision.
    assert decision.guard_new_tokens == RECORDED_WARM_CACHED_TOKENS
    assert decision.gate_new_tokens == RECORDED_WARM_NEW_TOKENS
    assert decision.new_tokens_source == prefill_eta.NEW_TOKENS_SOURCE_GATE

    prefill_eta.record_guard_decision(decision, model="Qwen3", priority="low")
    line = "\n".join(
        r.getMessage()
        for r in caplog.records
        if "local_admission_guard" in r.getMessage()
    )
    assert "new_tokens=4 " in line
    assert f"gate_new_tokens={RECORDED_WARM_NEW_TOKENS}" in line
    assert f"guard_new_tokens={RECORDED_WARM_CACHED_TOKENS}" in line
    assert "new_tokens_source=gate" in line
    assert "gate_cached_ratio=1.0000" in line


def test_unmeasured_residency_still_prices_cold_despite_warm_gate():
    """AC2: unmeasured residency keeps the LP-0MWM0CT2J006H0RX cold price."""
    _seed_calibration(tokens=RECORDED_WARM_TOKENS, ms_per_token=3.9)

    decision = prefill_eta.evaluate_admission(
        _gate_guard_config(),
        "Qwen3",
        RECORDED_WARM_TOKENS,
        1.0,
        "low",
        residency_measured=False,
        measured_n_past=None,
        gate_cached_ratio=1.0,
        gate_new_tokens=RECORDED_WARM_NEW_TOKENS,
    )

    assert decision.admit is False
    assert decision.reason == "prefill_budget_exceeded"
    assert decision.new_tokens == RECORDED_WARM_TOKENS
    assert decision.pricing_basis == prefill_eta.PRICING_BASIS_COLD_ASSUMED
    assert decision.guard_new_tokens == RECORDED_WARM_TOKENS
    assert decision.gate_new_tokens == RECORDED_WARM_NEW_TOKENS
    assert decision.new_tokens_source == prefill_eta.NEW_TOKENS_SOURCE_GUARD


def test_gate_ratio_below_the_warm_threshold_does_not_reconcile():
    """A weak gate ratio is not concrete warmth evidence (bare guess guard)."""
    _seed_calibration(tokens=RECORDED_WARM_TOKENS, ms_per_token=3.9)

    decision = prefill_eta.evaluate_admission(
        _gate_guard_config(),
        "Qwen3",
        RECORDED_WARM_TOKENS,
        0.89,
        "low",
        residency_measured=True,
        measured_n_past=RECORDED_WARM_NEW_TOKENS,
        gate_cached_ratio=0.89,
        gate_new_tokens=int(RECORDED_WARM_TOKENS * 0.11),
    )

    assert decision.admit is False
    assert decision.reason == "prefill_budget_exceeded"
    assert decision.guard_new_tokens == RECORDED_WARM_CACHED_TOKENS
    assert decision.new_tokens_source == prefill_eta.NEW_TOKENS_SOURCE_GUARD


@pytest.mark.asyncio
async def test_gate_warm_with_tiny_guard_measured_prefix_dispatches_local(
    mixed_model_config, caplog
):
    """Recorded warm prompt end-to-end with a tiny guard measurement still local."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok_response()

    async def _remote(_req, _path, _pc):  # pragma: no cover - must never run
        calls.append("remote")
        return _ok_response()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch(
            "proxy.provider._get_local_concurrency_info",
            _MutableConcurrency(0, 1),
        ),
        patch("proxy.provider.request_priority", return_value="low"),
        # The gate trusts the recorded warm ratio, while the guard's own
        # measured prefix covers only 4 tokens of the 34 219-token prompt.
        _guard_patches(
            tokens=RECORDED_WARM_TOKENS,
            cached_ratio=RECORDED_WARM_CACHED_TOKENS / RECORDED_WARM_TOKENS,
            measured_n_past=RECORDED_WARM_NEW_TOKENS,
        ),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(
                headers={
                    "X-Local-Preference": "local-preferred",
                    "x-session-id": RECORDED_WARM_SESSION,
                }
            ),
            "v1/chat/completions",
            mixed_model_config,
            _gate_guard_config(),
        )

    assert result.status_code == 200, f"got {result.status_code}"
    assert calls == ["local"], (
        "a gate-confirmed warm prompt with an implausibly small guard "
        f"measurement must dispatch locally, not remote; got {calls}"
    )
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "reason=prefill_budget_exceeded" not in messages
    assert "new_tokens_source=gate" in messages
