"""Deadline-aware local admission bound (LP-0MVKUKEU80022C3U).

Verifies that the prefill-ETA guard refuses local dispatch when the projected
first-byte ETA exceeds ``local_prefill_deadline_seconds`` (default 90 s).

Acceptance criteria tested:

- AC1: Projected ETA >= deadline is refused on both the queue and direct
  paths with ``reason=prefill_eta_exceeds_deadline``.
- AC2: Projected ETA < deadline keeps today's admission behaviour (no new
  refusals; existing guard tests unchanged).
- AC3: Boundary (ETA == deadline) refuses; ``local_prefill_deadline_seconds: 0``
  disables the bound and is covered by a test.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

import pytest

from proxy import prefill_eta


@pytest.fixture(autouse=True)
def _clean_calibration():
    prefill_eta.reset()
    yield
    prefill_eta.reset()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cfg(**server_overrides) -> dict:
    server = {
        "session_slot_pool_size": 1,
        "contention_queue_policy": "queue",
        "contention_queue_max_wait_seconds": 60,
        "contention_queue_max_depth": 8,
    }
    server.update(server_overrides)
    return {"server": server}


def _seed_samples(
    model: str = "Qwen3",
    tokens: int = 100_000,
    ratio: float = 0.0,
    ms_per_token: float = 3.9,
    count: int = 6,
) -> None:
    """Record *count* synthetic dispatches at *ms_per_token*."""
    for _ in range(count):
        prefill_eta.record_dispatch_sample(
            model, tokens, ratio, tokens * ms_per_token
        )


def _seed_cold(
    model: str = "Qwen3",
    tokens: int = 100_000,
    ratio: float = 0.0,
    ms_per_token: float = 3.9,
    count: int = 6,
) -> None:
    """Record *count* synthetic genuinely-cold MEASURED samples (Q410).

    Q410 AC2 re-basis: a large prompt (>= the percentile floor) is priced
    from the genuinely-cold window only, so the deadline rows seed the cold
    window the way the measured-prefill capture feeds it.
    """
    for _ in range(count):
        prefill_eta.record_cold_measured_sample(
            model, tokens, ratio, tokens, tokens * ms_per_token
        )


# ---------------------------------------------------------------------------
# AC3: configuration resolution
# ---------------------------------------------------------------------------

def test_default_deadline_is_90_seconds():
    """AC3: default prefill deadline is 90 s."""
    cfg = prefill_eta.resolve_config(_cfg())
    assert cfg.prefill_deadline_seconds == 90.0


def test_deadline_overridden_by_config():
    """AC3: a config value overrides the default."""
    cfg = prefill_eta.resolve_config(_cfg(local_prefill_deadline_seconds=45))
    assert cfg.prefill_deadline_seconds == 45.0


def test_disabled_deadline_is_zero():
    """AC3: 0 disables the bound."""
    cfg = prefill_eta.resolve_config(_cfg(local_prefill_deadline_seconds=0))
    assert cfg.prefill_deadline_seconds == 0.0


def test_malformed_deadline_falls_back_to_default():
    """A non-numeric value falls back to the default, never raises."""
    cfg = prefill_eta.resolve_config(
        _cfg(local_prefill_deadline_seconds="not-a-number")
    )
    assert cfg.prefill_deadline_seconds == 90.0


def test_none_deadline_uses_default():
    """None is treated as missing — default 90 s."""
    cfg = prefill_eta.resolve_config(
        _cfg(local_prefill_deadline_seconds=None)
    )
    assert cfg.prefill_deadline_seconds == 90.0


# ---------------------------------------------------------------------------
# AC1: deadline refusal on the queue path
# ---------------------------------------------------------------------------

def test_deadline_refuses_when_eta_exceeds_deadline():
    """AC1: projected ETA >= deadline ⇒ refused with reason=prefill_eta_exceeds_deadline."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is False
    assert decision.reason == "prefill_eta_exceeds_deadline"
    assert decision.calibrated is True
    assert decision.budget_seconds is not None
    assert decision.budget_seconds > 0
    # The deadline field is populated on the decision.
    assert decision.prefill_deadline_seconds == 90.0
    # The own-prefill ETA exceeds the deadline.
    assert decision.eta_prefill_seconds is not None
    assert decision.eta_prefill_seconds >= decision.prefill_deadline_seconds


def test_deadline_refusal_has_active_true():
    """The deadline refusal is an active decision (logged by usage analysis)."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 100_000, 0.0, "low")

    assert decision.active is True
    assert decision.reason == "prefill_eta_exceeds_deadline"


def test_deadline_dominates_when_both_bounds_fire():
    """When both bounds fire the deadline is the reason: it is the binding
    constraint (that prefill will be cancelled at the deadline regardless)."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    # Tight budget (30 s) + default deadline: both fire for a 390 s ETA.
    cfg = _cfg(contention_queue_max_wait_seconds=30, local_prefill_deadline_seconds=90)
    decision = prefill_eta.evaluate_admission(cfg, "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is False
    assert decision.reason == "prefill_eta_exceeds_deadline"


# ---------------------------------------------------------------------------
# AC2: deadline < admission → no new refusals (existing behaviour preserved)
# ---------------------------------------------------------------------------

def test_eta_within_deadline_is_admitted():
    """AC2: projected ETA < deadline keeps today's admission (no new refusals)."""
    # Calibrate a 60k bucket cache-cold at 3.9 ms/token (same bucket as the
    # request below) — prefill_ms becomes 3.9 * 1.2 = 4.68 ms/token. The
    # request is 95 %-cached (warm), so it keeps the pre-change mixed path
    # (Q410 AC2 warm-prompt guardrail): the mixed window must be calibrated
    # too.
    _seed_cold(tokens=60_000, ratio=0.0, ms_per_token=3.9, count=6)
    _seed_samples(tokens=60_000, ratio=0.0, ms_per_token=3.9, count=6)
    # A 95 %-cached 60k prompt: 57k coded at 0.5 ms + 3k new at 4.68 ms
    # ≈ 42.5 s < 60 s budget and < 90 s deadline ⇒ admitted exactly as today.
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 60_000, 0.95, "low")

    assert decision.admit is True
    assert decision.reason == "within_budget"
    assert decision.eta_prefill_seconds is not None
    assert decision.eta_prefill_seconds < decision.prefill_deadline_seconds


def test_uncalibrated_bucket_still_admits_even_with_deadline():
    """When calibration is absent the guard is inert — today's behaviour unchanged."""
    decision = prefill_eta.evaluate_admission(_cfg(), "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is True
    assert decision.active is False
    assert decision.reason == "insufficient_samples"


# ---------------------------------------------------------------------------
# AC3: boundary (ETA == deadline) refuses
# ---------------------------------------------------------------------------

def test_boundary_eta_equals_deadline_refuses():
    """AC3: boundary case — ETA == deadline is a refusal (the check is >=).

    Calibration is clamped so the effective prefill cost is at least
    ``MIN_PREFILL_MS_PER_TOKEN * CONSERVATISM_FACTOR`` = 1.2 ms/token.
    A 75k-token cache-cold prompt at the clamped minimum therefore costs
    exactly 75_000 * 1.2 / 1000 = 90 s — the default deadline, the boundary.
    """
    for _ in range(6):
        prefill_eta.record_cold_measured_sample("Qwen3", 75_000, 0.0, 75_000, 75_000 * 1.0)

    cfg = _cfg(local_prefill_deadline_seconds=90)
    decision = prefill_eta.evaluate_admission(cfg, "Qwen3", 75_000, 0.0, "low")

    assert decision.calibrated is True
    assert decision.eta_prefill_seconds == pytest.approx(90.0, rel=1e-6)
    assert decision.reason == "prefill_eta_exceeds_deadline"
    assert decision.admit is False


def test_disabled_deadline_does_not_refuse():
    """AC3: 0 disables the deadline bound — the deadline adds nothing on top of
    the budget bound.  A prompt within budget but far beyond the deadline is
    admitted exactly as today when the deadline is 0."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    # Effective ETA = 468 s (100k × 4.68 ms).  Budget 600 s > ETA: only the
    # deadline could refuse this.
    cfg = _cfg(
        contention_queue_max_wait_seconds=600,
        local_prefill_deadline_seconds=0,
    )
    decision = prefill_eta.evaluate_admission(cfg, "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is True
    assert decision.reason == "within_budget"
    assert decision.prefill_deadline_seconds == 0.0
    assert decision.reason != "prefill_eta_exceeds_deadline"


# ---------------------------------------------------------------------------
# observe mode: deadline refusal is logged but not enforced
# ---------------------------------------------------------------------------

def test_observe_mode_logs_deadline_refusal():
    """In observe mode the deadline refusal is logged but not enforced."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    cfg = _cfg(
        local_admission_guard_policy="observe",
        local_prefill_deadline_seconds=90,
    )
    decision = prefill_eta.evaluate_admission(cfg, "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is True  # observe mode never enforces
    assert decision.reason == "prefill_eta_exceeds_deadline"
    assert decision.policy == "observe"


def test_off_mode_skips_all_guards():
    """Policy off: guard is inert regardless of deadline."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    cfg = _cfg(
        local_admission_guard_policy="off",
        local_prefill_deadline_seconds=90,
    )
    decision = prefill_eta.evaluate_admission(cfg, "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is True
    assert decision.reason == "policy_off"
    assert decision.active is False


# ---------------------------------------------------------------------------
# record_guard_decision: deadline refusal is logged correctly
# ---------------------------------------------------------------------------

def test_record_guard_decision_logs_deadline_refusal(caplog):
    """The log line carries the deadline reason and the deadline value."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    cfg = _cfg()
    decision = prefill_eta.evaluate_admission(cfg, "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is False
    assert decision.reason == "prefill_eta_exceeds_deadline"

    prefill_eta.record_guard_decision(decision)

    line = next(
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("local_admission_guard")
    )
    assert "prefill_eta_exceeds_deadline" in line
    assert "deadline_s=90.0" in line
    assert "decision=reject" in line


# ---------------------------------------------------------------------------
# record_guard_decision: inert admits are logged (LP-0MVZF4SU10032OZH AC1)
# ---------------------------------------------------------------------------

def test_record_guard_decision_logs_inert_admit_insufficient_samples(caplog):
    """An inert (uncalibrated-bucket) admit is logged, verdict unchanged.

    AC1 AC1: the inert path admitting a dispatch must be established from the
    log. The line carries ``reason=inert_admit reason_inert=insufficient_samples``
    while the verdict stays ``admit`` and ``enforced=false`` — an inert guard
    never refuses, so today's behaviour is unchanged.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_cold(count=2)  # below min_samples -> the guard is inert
    cfg = _cfg()
    decision = prefill_eta.evaluate_admission(cfg, "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is True
    assert decision.active is False
    assert decision.reason == "insufficient_samples"

    prefill_eta.record_guard_decision(decision, session_id="s-inert")

    line = next(
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("local_admission_guard")
    )
    assert "decision=admit" in line
    assert "reason=inert_admit" in line
    assert "reason_inert=insufficient_samples" in line
    assert "enforced=false" in line
    assert "samples=2" in line


def test_record_guard_decision_logs_inert_admit_no_budget(caplog):
    """A nothing-priced ``no_budget`` inert admit is logged too.

    ``high`` priority with every time bound disabled returns ``no_budget``
    (nothing priced); the line must carry the underlying reason so the
    prefill-deadline attribution CLI can class the eviction, and it must not
    leak the caller's direct-dispatch ``reason_label``.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)  # calibrated
    cfg = _cfg(local_prefill_deadline_seconds=0)
    decision = prefill_eta.evaluate_admission(cfg, "Qwen3", 100_000, 0.0, "high")

    assert decision.admit is True
    assert decision.active is False
    assert decision.reason == "no_budget"

    prefill_eta.record_guard_decision(
        decision, session_id="s-nb", reason_label="eta_exceeds_budget_direct"
    )

    line = next(
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("local_admission_guard")
    )
    assert "decision=admit" in line
    assert "reason=inert_admit" in line
    assert "reason_inert=no_budget" in line
    assert "enforced=false" in line
    assert "eta_exceeds_budget_direct" not in line


def test_record_guard_decision_logs_inert_admit_policy_off(caplog):
    """An inert ``policy_off`` admit is logged when it reaches the recorder.

    The production provider short-circuits ``policy: off`` before the guard is
    consulted, so this path is exercised directly; the line stays an admit.
    """
    caplog.set_level(logging.INFO, logger="llama-proxy")
    cfg = _cfg(local_admission_guard_policy="off")
    decision = prefill_eta.evaluate_admission(cfg, "Qwen3", 100_000, 0.0, "low")

    assert decision.admit is True
    assert decision.active is False
    assert decision.reason == "policy_off"

    prefill_eta.record_guard_decision(decision, session_id="s-policy-off")

    line = next(
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("local_admission_guard")
    )
    assert "decision=admit" in line
    assert "reason=inert_admit" in line
    assert "reason_inert=policy_off" in line


@pytest.mark.asyncio
async def test_direct_path_logs_inert_admit(caplog):
    """The production guard logs the inert admit and still returns ``None``.

    AC1 via the real call path: an uncalibrated bucket emits
    ``reason=inert_admit reason_inert=insufficient_samples`` while the guard
    stays inert (``None``) so today's queueing behaviour is unchanged.
    """
    from unittest.mock import patch

    import proxy.provider as provider

    caplog.set_level(logging.INFO, logger="llama-proxy")
    # No calibration: the bucket is uncalibrated (insufficient_samples).
    with (
        patch("proxy.provider._get_local_concurrency_info", _FreeConcurrency()),
        patch("proxy.provider._local_occupant_prefill_seconds", lambda *a, **k: 0.0),
        _guard_patches(tokens=100_000),
    ):
        decision = await provider._prefill_admission_guard(
            _cfg(),
            {"name": "local-llama", "llama_model": "Qwen3"},
            100_000,
            "session-direct",
            priority="low",
            max_local=1,
            reason_label=_DIRECT_REASON_LABEL,
            free_slot=True,
        )

    assert decision is None, "an uncalibrated guard stays inert (None)"
    lines = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("local_admission_guard decision=")
    ]
    assert len(lines) == 1
    assert "decision=admit" in lines[0]
    assert "reason=inert_admit" in lines[0]
    assert "reason_inert=insufficient_samples" in lines[0]
    assert "free_slot=true" in lines[0]


# ---------------------------------------------------------------------------
# Direct dispatch path: the production guard owns the label mapping
# ---------------------------------------------------------------------------

#: The label the direct (free-slot) dispatch passes to the guard
#: (LP-0MVIQ0F8T002FS42).
_DIRECT_REASON_LABEL = "eta_exceeds_budget_direct"


async def _drive_direct_guard(cfg: dict, tokens: int, caplog) -> str:
    """Drive ``provider._prefill_admission_guard`` exactly as the direct path.

    The free-slot dispatch calls the one guard implementation with
    ``reason_label="eta_exceeds_budget_direct"`` and ``free_slot=True``, and
    that call is the only place the log label is decided. Driving it — instead
    of re-deriving the ``startswith(…)`` rule in the test body — makes a
    broken mapping in the guard fail these tests (LP-0MVT3TBGD007HWHK
    AC1/AC2/AC4/AC6).

    Occupancy is pinned to an idle gate so each case isolates the label
    mapping; the occupancy-aware bounds have their own module
    (``test_prefill_eta_occupancy``).

    Returns the single emitted ``local_admission_guard`` line.
    """
    from unittest.mock import patch

    import proxy.provider as provider

    caplog.set_level(logging.INFO, logger="llama-proxy")
    with (
        patch("proxy.provider._get_local_concurrency_info", _FreeConcurrency()),
        patch("proxy.router_helpers._get_live_prefill_in_flight_count", lambda _srv: 0),
        patch("proxy.provider._local_occupant_prefill_seconds", lambda *a, **k: 0.0),
        _guard_patches(tokens=tokens),
    ):
        decision = await provider._prefill_admission_guard(
            cfg,
            {"name": "local-llama", "llama_model": "Qwen3"},
            tokens,
            "session-direct",
            priority="low",
            max_local=1,
            reason_label=_DIRECT_REASON_LABEL,
            free_slot=True,
        )

    assert decision is not None, "the free-slot guard must reach a decision"
    lines = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("local_admission_guard decision=")
    ]
    assert len(lines) == 1, f"expected exactly one guard line, got {lines}"
    return lines[0]


@pytest.mark.asyncio
async def test_direct_path_uses_deadline_reason_in_log(caplog):
    """AC1: the direct guard logs ``prefill_eta_exceeds_deadline`` — never
    the generic ``eta_exceeds_budget_direct`` label — when the deadline is the
    cause."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)

    line = await _drive_direct_guard(_cfg(), 100_000, caplog)

    assert "decision=reject" in line
    assert "reason=prefill_eta_exceeds_deadline" in line
    assert "free_slot=true" in line
    assert _DIRECT_REASON_LABEL not in line


@pytest.mark.asyncio
async def test_direct_path_budget_refusal_keeps_original_label(caplog):
    """AC2: when the budget (not the deadline) fires, the direct guard keeps
    the ``eta_exceeds_budget_direct`` label."""
    # A 15k cache-cold prompt costs 15k * 4.68 ms ≈ 70.2 s: above the 60 s
    # budget but below the 90 s deadline ⇒ ONLY the budget bound fires and
    # the direct path keeps its ``…_direct`` log label.
    _seed_samples(tokens=15_000, ratio=0.0, ms_per_token=3.9, count=6)
    cfg = _cfg(
        contention_queue_max_wait_seconds=60,
        local_prefill_deadline_seconds=90,
    )

    line = await _drive_direct_guard(cfg, 15_000, caplog)

    assert "decision=reject" in line
    assert f"reason={_DIRECT_REASON_LABEL}" in line
    assert "free_slot=true" in line
    assert "prefill_eta_exceeds_deadline" not in line


@pytest.mark.asyncio
async def test_direct_path_safety_budget_keeps_own_reason(caplog):
    """AC3/AC6: the deadline-relative cold-prefill safety budget keeps its own
    reason on the direct path.

    72 500 cold tokens at the clamped 1.2 ms/token floor cost ≈ 87 s: above
    the 85.5 s safety budget (0.95 × 90 s) but below the 90 s deadline, so the
    safety bound is the reason that fires.
    """
    _seed_cold(tokens=72_500, ratio=0.0, ms_per_token=1.0, count=6)
    cfg = _cfg(
        local_prefill_deadline_seconds=90,
        local_admission_guard_budget_safety_fraction=0.95,
    )

    line = await _drive_direct_guard(cfg, 72_500, caplog)

    assert "decision=reject" in line
    assert "reason=prefill_eta_exceeds_safety_budget" in line
    assert "free_slot=true" in line
    assert _DIRECT_REASON_LABEL not in line


@pytest.mark.asyncio
async def test_direct_path_cold_prefill_budget_keeps_own_reason(caplog):
    """AC3/AC6: the flat cold-prefill token cap keeps its own reason on the
    direct path. The cap is calibration-independent, so no samples are seeded.
    """
    cfg = _cfg(
        local_cold_prefill_budget_tokens=25_000,
        # Below the cap so the percentile-pricing warning cannot fire: this
        # case isolates the flat token-cap label, not the band guard.
        local_admission_guard_eta_percentile_min_tokens=20_000,
    )

    line = await _drive_direct_guard(cfg, 40_000, caplog)

    assert "decision=reject" in line
    assert "reason=prefill_budget_exceeded" in line
    assert "free_slot=true" in line
    assert _DIRECT_REASON_LABEL not in line


# ---------------------------------------------------------------------------
# AC1 end-to-end: both dispatch paths refuse and reach the next provider
# ---------------------------------------------------------------------------

class _BusyConcurrency:
    """All slots busy ⇒ the queue-entry guard runs."""

    def __call__(self, config, endpoint=None) -> tuple[int, int]:
        return (1, 1)


class _FreeConcurrency:
    """A free slot ⇒ the direct/free-slot guard runs."""

    def __call__(self, config, endpoint=None) -> tuple[int, int]:
        return (0, 1)


def _ok():
    import json

    from fastapi import Response

    return Response(
        content=json.dumps({"choices": [{"message": {"content": "ok"}}]}),
        status_code=200,
        media_type="application/json",
    )


class _DummyRequest:
    def __init__(self, body: bytes = b'{"model":"test"}', headers=None):
        self._body = body
        self.headers = headers or {}
        self.method = "POST"
        self.url = type("U", (), {"path": "/v1/chat/completions"})()

    async def body(self):
        return self._body


def _integration_cfg(deadline: float = 90, **server_overrides) -> dict:
    server = {
        "session_slot_pool_size": 1,
        "contention_queue_policy": "queue",
        "contention_queue_max_wait_seconds": 60,
        "contention_queue_max_depth": 4,
        "local_prefill_deadline_seconds": deadline,
    }
    server.update(server_overrides)
    return {"provider_cooldown_seconds": 60, "server": server}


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


@contextmanager
def _guard_patches(tokens: int):
    from unittest.mock import AsyncMock, patch

    with (
        patch(
            "proxy.provider._estimate_effective_prompt_tokens_for_routing",
            new=AsyncMock(return_value=tokens),
        ),
        patch("proxy.provider._get_tokenizer_for_model", lambda *_: (None, 1.0)),
        patch("proxy.provider._should_skip_local", lambda *a, **k: (False, None)),
        patch("proxy.provider._get_cached_ratio", lambda *_: 0.0),
    ):
        yield


@pytest.mark.asyncio
async def test_queue_path_refuses_on_deadline_before_the_queue(
    mixed_model_config, caplog
):
    """AC1 (queue path): slots busy ⇒ the guard refuses with the deadline
    reason before a queue slot is taken.

    The queue entry is reachable only for a pin-local client, and a pinned
    client is never moved to a paid provider (LP-0MVUH9PUU005HVS4): the bound
    surfaces as the retryable ``429`` deferral instead of a remote dispatch.
    The non-pinned default never queues, so it cannot reach this exit at all.
    """
    from unittest.mock import patch

    import proxy.provider as provider

    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _BusyConcurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=100_000),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(headers={"X-Local-Preference": "local-preferred"}),
            "v1/chat/completions",
            mixed_model_config,
            _integration_cfg(deadline=90),
        )

    assert result.status_code == 429, "the pinned client gets the retryable deferral"
    assert calls == [], "a deadline-refused request must not dispatch or wait"
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard decision=reject" in messages
    assert "reason=prefill_eta_exceeds_deadline" in messages
    assert "free_slot=false" in messages, "the queue-entry guard must be the one refusing"


@pytest.mark.asyncio
async def test_direct_path_refuses_on_deadline_and_reaches_next_provider(
    mixed_model_config, caplog
):
    """AC1 (direct/free-slot path): a free slot does not bypass the deadline."""
    from unittest.mock import patch

    import proxy.provider as provider

    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    calls: list[str] = []

    async def _local(_req, _path):
        calls.append("local")
        return _ok()

    async def _remote(_req, _path, _pc):
        calls.append("remote")
        return _ok()

    with (
        patch("proxy.router.proxy_to_local", _local),
        patch("proxy.server.proxy_to_remote", _remote),
        patch("proxy.provider._get_local_concurrency_info", _FreeConcurrency()),
        patch("proxy.provider.request_priority", return_value="low"),
        _guard_patches(tokens=100_000),
    ):
        result = await provider.proxy_with_fallback(
            _DummyRequest(), "v1/chat/completions", mixed_model_config,
            _integration_cfg(deadline=90),
        )

    assert result.status_code == 200
    assert calls == ["remote"], "a free slot must NOT bypass the deadline bound"
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard decision=reject" in messages
    assert "reason=prefill_eta_exceeds_deadline" in messages
    assert "free_slot=true" in messages


# ---------------------------------------------------------------------------
# High priority is bounded by the deadline exactly like every other priority
# (LP-0MVZF3JZ9009LTN2)
#
# ``high`` means "never queue", not "unbounded": with no queue to wait in the
# queue-wait comparison is inapplicable, but the prefill deadline and its
# deadline-relative safety budget are what actually cancel an accepted
# dispatch, so they bound a high-priority admission too. Measured evidence
# (LP-0MVZ5WV6W008UO5F AC1): 43 of 126 ``prefill_deadline`` evictions in 24 h
# were ``priority=high`` and 6 of them had already been priced ABOVE the
# deadline — the guard was inert, so nothing enforced the bound.
# ---------------------------------------------------------------------------

def test_high_priority_is_refused_when_the_prefill_exceeds_the_deadline():
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)

    decision = prefill_eta.evaluate_admission(
        _cfg(local_prefill_deadline_seconds=120), "Qwen3", 100_000, 0.0, "high"
    )

    assert decision.admit is False
    assert decision.active is True, "a high-priority refusal must be logged"
    assert decision.reason == "prefill_eta_exceeds_deadline"
    # The queue budget stays 0 by definition (never queues); the enforced
    # comparator is the deadline.
    assert decision.budget_seconds == 0.0
    assert decision.bound_seconds == pytest.approx(120.0)


def test_high_priority_is_refused_when_the_prefill_exceeds_the_safety_budget():
    _seed_samples(tokens=25_000, ratio=0.0, ms_per_token=3.9, count=6)

    decision = prefill_eta.evaluate_admission(
        _cfg(
            local_prefill_deadline_seconds=120,
            local_admission_guard_budget_safety_fraction=0.5,
        ),
        "Qwen3", 25_000, 0.0, "high",
    )

    assert decision.admit is False
    assert decision.active is True
    assert decision.reason == "prefill_eta_exceeds_safety_budget"
    assert decision.bound_seconds == pytest.approx(60.0)


def test_high_priority_still_admits_when_both_bounds_fit():
    _seed_samples(tokens=2_000, ratio=0.0, ms_per_token=3.9, count=6)

    decision = prefill_eta.evaluate_admission(
        _cfg(
            local_prefill_deadline_seconds=120,
            local_admission_guard_budget_safety_fraction=0.95,
        ),
        "Qwen3", 2_000, 0.0, "high",
    )

    assert decision.admit is True
    assert decision.active is True
    assert decision.reason == "within_budget"
    assert decision.budget_seconds == 0.0


def test_high_priority_observe_policy_records_without_refusing():
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)

    decision = prefill_eta.evaluate_admission(
        _cfg(
            local_prefill_deadline_seconds=120,
            local_admission_guard_policy="observe",
        ),
        "Qwen3", 100_000, 0.0, "high",
    )

    assert decision.admit is True, "observe never refuses"
    assert decision.active is True
    assert decision.reason == "prefill_eta_exceeds_deadline"
    assert decision.policy == "observe"


def test_high_priority_stays_inert_when_every_bound_is_disabled():
    """The documented rollback: no queue budget AND no time bound => inert."""
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)

    decision = prefill_eta.evaluate_admission(
        _cfg(
            local_prefill_deadline_seconds=0,
            local_admission_guard_budget_safety_fraction=0.0,
        ),
        "Qwen3", 100_000, 0.0, "high",
    )

    assert decision.admit is True
    assert decision.active is False
    assert decision.reason == "no_budget"


def test_high_priority_refusal_emits_the_guard_log_line(caplog):
    _seed_cold(tokens=100_000, ratio=0.0, ms_per_token=3.9, count=6)
    decision = prefill_eta.evaluate_admission(
        _cfg(local_prefill_deadline_seconds=120), "Qwen3", 100_000, 0.0, "high"
    )

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        prefill_eta.record_guard_decision(
            decision,
            provider="local-qwen3",
            session_id="sess-high",
            model="Qwen3",
            priority="high",
            free_slot=True,
        )

    line = " ".join(r.getMessage() for r in caplog.records)
    assert "local_admission_guard decision=reject" in line
    assert "reason=prefill_eta_exceeds_deadline" in line
    assert "priority=high" in line
    assert "session=sess-high" in line


# ---------------------------------------------------------------------------
# LP-0MVZF50MJ00654O1 — measured slot occupancy closes the gate-visibility gap
# ---------------------------------------------------------------------------

_MODEL = "Qwen3"


def _seed_measured_gate_class() -> None:
    """Calibrate a small warm newcomer and a large contended occupant."""
    # Warm newcomer (~5k prompt, solo path because ratio >= WARM_CACHE_RATIO).
    for _ in range(6):
        prefill_eta.record_dispatch_sample(_MODEL, 5_000, 0.0, 5_000 * 3.9)
        prefill_eta.record_dispatch_sample(_MODEL, 5_000, 0.985, 500.0)
    # Large occupant bucket, priced on the contended co-residency window.
    for _ in range(6):
        prefill_eta.record_dispatch_sample(
            _MODEL, 40_000, 0.0, 40_000 * 8.33, contended=True
        )
        prefill_eta.record_cold_measured_sample(
            _MODEL, 40_000, 0.0, 40_000, 40_000 * 8.33
        )


def _measured_cfg() -> dict:
    return _cfg(
        local_prefill_deadline_seconds=90,
        local_admission_guard_budget_safety_fraction=0.95,
        local_admission_guard_free_gate_deadline_budget=True,
    )


def test_measured_slot_occupancy_counts_untracked_processing_slot(monkeypatch):
    """A slot the proxy owns no record/marker for is still measured occupancy.

    The fresh cached ``/slots`` snapshot reports slot 0 processing with no
    decoded token (prefill): the gate must price one busy, one in-flight
    prefill even though ``local_dispatch_records`` and
    ``local_prefill_in_flight`` are empty.
    """
    import time

    import proxy.observability as obs
    import proxy.provider as provider

    monkeypatch.setattr(
        obs,
        "_last_slot_details_cache",
        [
            {
                "slot_id": 0,
                "is_processing": True,
                "n_decoded": 0,
                "context_tokens": None,
                "id_task": 7,
            }
        ],
    )
    monkeypatch.setattr(obs, "_last_slot_details_at", time.monotonic())
    monkeypatch.setattr(obs, "_slot_progress_cache", {})

    busy, in_flight = provider._local_gate_occupancy(
        _measured_cfg(), 1, endpoint="http://localhost:8080"
    )

    assert (busy, in_flight) == (1, 1)


def test_measured_slot_occupancy_uses_fresh_log_progress_when_slots_held(
    monkeypatch,
):
    """``/slots`` is held >15 s during a long prefill; fresh log progress counts."""
    import time

    import proxy.observability as obs
    import proxy.provider as provider

    # Stale/absent /slots detail (the exact situation during a long prefill),
    # but a fresh llama-server prompt-progress line for slot 0.
    monkeypatch.setattr(obs, "_last_slot_details_cache", [])
    monkeypatch.setattr(obs, "_last_slot_details_at", 0.0)
    monkeypatch.setattr(
        obs,
        "_slot_progress_cache",
        {0: {"n_tokens": 50_000, "progress": 0.5, "timestamp": time.time()}},
    )

    busy, in_flight = provider._local_gate_occupancy(
        _measured_cfg(), 1, endpoint="http://localhost:8080"
    )

    assert (busy, in_flight) == (1, 1)


def test_measured_slot_occupancy_fails_open_on_stale_evidence(monkeypatch):
    """Stale snapshot + stale log progress contribute nothing (0, 0)."""
    import time

    import proxy.observability as obs
    import proxy.provider as provider

    monkeypatch.setattr(
        obs,
        "_last_slot_details_cache",
        [{"slot_id": 0, "is_processing": True, "n_decoded": 0}],
    )
    monkeypatch.setattr(obs, "_last_slot_details_at", time.monotonic() - 3600.0)
    monkeypatch.setattr(
        obs,
        "_slot_progress_cache",
        {0: {"n_tokens": 50_000, "progress": 0.5, "timestamp": time.time() - 3600}},
    )

    assert provider._local_gate_occupancy(
        _measured_cfg(), 1, endpoint="http://localhost:8080"
    ) == (0, 0)


@pytest.mark.asyncio
async def test_small_warm_prompt_priced_at_zero_without_measured_occupant(
    monkeypatch, caplog
):
    """Baseline: with no measured signal the same prompt is admitted at 0.

    Pins the class the item reports: no proxy dispatch record, no marker, no
    measured slot evidence => the guard sees a free gate and admits the small
    warm prompt at ``busy_slots=0`` / ``eta_occupancy_s=0.0``.
    """
    import re
    from unittest.mock import patch

    import proxy.observability as obs
    import proxy.provider as provider

    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_measured_gate_class()
    monkeypatch.setattr(obs, "_last_slot_details_cache", [])
    monkeypatch.setattr(obs, "_last_slot_details_at", 0.0)
    monkeypatch.setattr(obs, "_slot_progress_cache", {})

    with (
        patch("proxy.provider._get_local_concurrency_info", _FreeConcurrency()),
        patch(
            "proxy.router_helpers._get_live_prefill_in_flight_count",
            lambda _srv: 0,
        ),
        patch("proxy.provider.expected_cached_ratio", lambda *a, **k: 0.985),
        patch("proxy.provider._resolve_eta_residency", lambda *a, **k: (None, {})),
    ):
        decision = await provider._prefill_admission_guard(
            _measured_cfg(),
            {"name": "local-llama", "llama_model": _MODEL},
            5_000,
            "session-small",
            priority="low",
            max_local=1,
            endpoint="http://localhost:8080",
            free_slot=True,
        )

    assert decision is not None
    assert decision.admit is True
    assert decision.busy_slots == 0
    assert decision.eta_occupancy_seconds == 0.0
    line = next(
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("local_admission_guard decision=")
    )
    assert "busy_slots=0" in line
    assert float(re.search(r"eta_occupancy_s=([0-9.]+)", line).group(1)) == 0.0


@pytest.mark.asyncio
async def test_small_warm_prompt_includes_measured_occupant_service(
    monkeypatch, caplog
):
    """AC1/AC2: the occupied slot's measured service is in the projected wait.

    The slot holder is an untracked prefill (no dispatch record, no marker)
    measured by a fresh llama-server prompt-progress line: 50,000 tokens at
    50 % progress leaves ~50,000 tokens, which at the contended calibrated
    rate exceeds the deadline. The guard must see ``busy_slots>=1`` with a
    positive occupancy AND refuse the admission up-front, instead of admitting
    the small warm prompt to stall the full deadline.
    """
    import re
    import time
    from unittest.mock import patch

    import proxy.observability as obs
    import proxy.provider as provider

    caplog.set_level(logging.INFO, logger="llama-proxy")
    _seed_measured_gate_class()
    monkeypatch.setattr(obs, "_last_slot_details_cache", [])
    monkeypatch.setattr(obs, "_last_slot_details_at", 0.0)
    monkeypatch.setattr(
        obs,
        "_slot_progress_cache",
        {0: {"n_tokens": 50_000, "progress": 0.5, "timestamp": time.time()}},
    )

    with (
        patch("proxy.provider._get_local_concurrency_info", _FreeConcurrency()),
        patch(
            "proxy.router_helpers._get_live_prefill_in_flight_count",
            lambda _srv: 0,
        ),
        patch("proxy.provider.expected_cached_ratio", lambda *a, **k: 0.985),
        patch("proxy.provider._resolve_eta_residency", lambda *a, **k: (None, {})),
    ):
        decision = await provider._prefill_admission_guard(
            _measured_cfg(),
            {"name": "local-llama", "llama_model": _MODEL},
            5_000,
            "session-small",
            priority="low",
            max_local=1,
            endpoint="http://localhost:8080",
            free_slot=True,
        )

    assert decision is not None
    assert decision.busy_slots >= 1
    assert decision.in_flight_prefills >= 1
    assert decision.eta_occupancy_seconds is not None
    assert decision.eta_occupancy_seconds > 0.0
    assert decision.occupant_hold_seconds is not None
    assert decision.occupant_hold_seconds > 30.0
    assert decision.admit is False
    assert decision.reason == "prefill_eta_exceeds_deadline"

    line = next(
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("local_admission_guard decision=")
    )
    assert "decision=reject" in line
    assert "busy_slots=1" in line
    assert "in_flight_prefills=1" in line
    occupancy = float(re.search(r"eta_occupancy_s=([0-9.]+)", line).group(1))
    assert occupancy > 30.0
