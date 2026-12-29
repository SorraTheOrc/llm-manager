"""Bound the chain hold when no remote can serve locally-refused work.

(LP-0MXQ2SODZ008VKNP, parent epic LP-0MXQ2S74L0063ED9 AC5.)

In the no-remote window a request refused by local admission — typically
``prefill_budget_exceeded``, a property of the *prompt* rather than of local
capacity — fell through to a remote chain that could not take it, reached
``All providers exhausted`` and was then held for ``chain_hold_seconds`` (300 s)
per cycle for up to ``chain_hold_max_cycles`` cycles. Nothing about the hold
could change the outcome: the local refusal reproduces on every cycle and no
remote reopens inside the budget, so the client and its session stayed occupied
for 720 s while no local capacity was used.

The contracts pinned here:

- AC1 — a chain with no eligible remote and a locally-refused request returns
  promptly: the verdict refuses the hold, so ``_bounded_hold_seconds`` returns
  ``None`` and ``_run_chain_cycles`` neither sleeps nor consumes a cycle.
- AC2 — a remote cooldown / window hold with a genuine reopening instant inside
  the hold budget keeps today's behaviour (the verdict declines).
- AC3 — the pin-local refusal path is untouched: its planned-unavailable
  response and its retry-after evidence are unchanged.
- AC4 — this module covers the no-remote locally-refused prompt, the local
  terminal abort, and the remote cooldown that still holds.
- AC5 — the skipped hold is logged with its reason on one
  ``chain_hold_skipped`` line.

Hermetic: a stub request, module-level provider state reset per test, and
cooldown expiry written directly into ``_provider_unavailable_until`` so no
wall-clock dependency decides an assertion.
"""

from __future__ import annotations

import json
import logging
import time
from types import SimpleNamespace

import proxy.provider as provider
import pytest
from starlette.responses import Response


class _StubRequest:
    """Request stub carrying ``state`` (the verdict stamps' home)."""

    def __init__(self, body: dict | None = None):
        self._body = json.dumps(body or {"model": "test"}).encode("utf-8")
        self.headers: dict[str, str] = {}
        self.method = "POST"
        self.url = type("U", (), {"path": "/v1/chat/completions"})()
        self.state = SimpleNamespace()

    async def body(self):
        return self._body

    async def is_disconnected(self):
        return False


def _chain(*remotes: str, local: bool = False) -> dict:
    providers: list[dict] = []
    if local:
        providers.append({"name": "local", "type": "local"})
    providers.extend(
        {"name": name, "type": "remote", "endpoint": f"https://{name}.example/v1"}
        for name in remotes
    )
    return {"providers": providers}


def _admission_reject(reason: str = "prefill_budget_exceeded") -> dict:
    return {
        "provider": "local",
        "type": "local",
        "status": "local_admission_reject",
        "reason": reason,
    }


def _local_terminal_abort() -> dict:
    """A local attempt no wait can heal: a non-retryable 4xx from local."""
    return {
        "provider": "local",
        "type": "local",
        "status": "http_error",
        "status_code": 400,
        "reason": "context_window_exceeded",
    }


def _cooldown(name: str, seconds: float) -> None:
    provider._provider_unavailable_until[name] = time.time() + seconds


def _exhaustion(retry_after: int | None = None) -> Response:
    payload: dict = {"error": "All providers exhausted", "code": "all_exhausted"}
    headers = {"Cache-Control": "no-store"}
    if retry_after is not None:
        payload["retry_after"] = retry_after
        headers["Retry-After"] = str(retry_after)
    return Response(
        content=json.dumps(payload).encode("utf-8"),
        status_code=503,
        media_type="application/json",
        headers=headers,
    )


@pytest.fixture(autouse=True)
def reset_state():
    provider._provider_unavailable_until.clear()
    provider._provider_failure_count.clear()
    provider._usage_reset_at.clear()
    yield
    provider._provider_unavailable_until.clear()
    provider._provider_failure_count.clear()
    provider._usage_reset_at.clear()


# ======================================================================
# AC4 / AC1: a locally-refused prompt on a chain with no remote capacity
# ======================================================================


def test_locally_refused_prompt_with_no_remote_capacity_skips_the_hold():
    """AC1: no eligible remote + a request-property refusal → no hold."""
    request = _StubRequest()
    _cooldown("munitoai-free", 3600)
    _cooldown("opencode-go-3", 7200)
    attempts = [_admission_reject("prefill_budget_exceeded")]

    verdict = provider._no_remote_local_refusal_verdict(
        request, _chain("munitoai-free", "opencode-go-3", local=True), attempts, {},
        budget_seconds=900,
    )

    assert verdict is not None, (
        "no remote can serve for hours and the refusal is a property of the "
        "prompt: no wait inside the hold budget can change the outcome"
    )
    assert verdict["local_refusal"] == "prefill_budget_exceeded"
    assert verdict["remotes"] == 2
    provider._set_chain_hold_skip_verdict(request, verdict)
    assert provider._bounded_hold_seconds(300, _exhaustion(), 3, request) is None


def test_a_remote_that_can_serve_keeps_the_hold():
    """AC2: a remote with capacity now is a destination a new cycle can reach."""
    request = _StubRequest()
    _cooldown("slow-one", 3600)
    attempts = [_admission_reject("prefill_budget_exceeded")]

    assert (
        provider._no_remote_local_refusal_verdict(
            request, _chain("slow-one", "usable-one", local=True), attempts, {},
            budget_seconds=900,
        )
        is None
    )


def test_a_remote_reopening_inside_the_budget_keeps_the_hold():
    """AC2: a genuine reopening instant inside the budget still justifies a hold."""
    request = _StubRequest()
    _cooldown("reopening-soon", 60)
    attempts = [_admission_reject("prefill_budget_exceeded")]

    assert (
        provider._no_remote_local_refusal_verdict(
            request, _chain("reopening-soon", local=True), attempts, {},
            budget_seconds=900,
        )
        is None
    ), "a cooldown that expires in 60 s is a real capacity return, not a dead chain"
    assert provider._bounded_hold_seconds(300, _exhaustion(), 3, request) == 300.0


def test_a_local_only_chain_skips_the_hold():
    """AC1: a chain with no remote at all has nothing a wait can restore."""
    request = _StubRequest()
    attempts = [_admission_reject("prefill_budget_exceeded")]

    verdict = provider._no_remote_local_refusal_verdict(
        request, _chain(local=True), attempts, {}, budget_seconds=900
    )

    assert verdict is not None
    assert verdict["remotes"] == 0
    assert verdict["earliest_reopen_seconds"] is None


def test_an_undecidable_remote_reopening_keeps_the_hold(monkeypatch):
    """AC2/fail-open: an unknown reopening is not proof that waiting cannot help."""
    request = _StubRequest()
    # Blocked, but no positive, derivable wait: the quota gate has no snapshot.
    provider._note_chain_resolution_skip(request, "opaque", "quota_hard_stop")
    attempts = [_admission_reject("prefill_budget_exceeded")]
    model_config = _chain("opaque", local=True)
    monkeypatch.setattr(provider, "_quota_hard_stop_wait_seconds", lambda *a, **k: 0.0)

    assert (
        provider._no_remote_local_refusal_verdict(
            request, model_config, attempts, {}, budget_seconds=900
        )
        is None
    )


# ======================================================================
# AC4: the local terminal abort
# ======================================================================


def test_local_terminal_abort_with_no_remote_capacity_skips_the_hold():
    """AC1/AC4: a terminal local refusal is not healed by a hold either."""
    request = _StubRequest()
    _cooldown("only-remote", 3600)
    attempts = [_local_terminal_abort()]

    verdict = provider._no_remote_local_refusal_verdict(
        request, _chain("only-remote", local=True), attempts, {}, budget_seconds=900
    )

    assert verdict is not None
    assert verdict["local_refusal"] == "context_window_exceeded"


def test_a_healable_local_outcome_keeps_the_hold():
    """AC2: an ETA/occupancy refusal is a capacity verdict — a wait can heal it."""
    request = _StubRequest()
    _cooldown("only-remote", 3600)
    attempts = [_admission_reject("eta_exceeds_budget_direct")]

    assert (
        provider._no_remote_local_refusal_verdict(
            request, _chain("only-remote", local=True), attempts, {},
            budget_seconds=900,
        )
        is None
    ), "local capacity frees up on its own, so the hold may still produce service"


def test_a_retryable_local_status_is_not_terminal():
    """AC2: a 429/5xx local outcome is transient — the hold stands."""
    request = _StubRequest()
    _cooldown("only-remote", 3600)
    attempts = [
        {"provider": "local", "type": "local", "status": "http_error", "status_code": 429}
    ]

    assert (
        provider._no_remote_local_refusal_verdict(
            request, _chain("only-remote", local=True), attempts, {},
            budget_seconds=900,
        )
        is None
    )


def test_no_local_outcome_means_no_verdict():
    """The verdict is never inferred from a chain that never reached local."""
    request = _StubRequest()
    _cooldown("only-remote", 3600)

    assert (
        provider._no_remote_local_refusal_verdict(
            request, _chain("only-remote"), [], {}, budget_seconds=900
        )
        is None
    )


# ======================================================================
# AC1 end to end: the cycle runner neither sleeps nor burns a cycle
# ======================================================================


@pytest.mark.asyncio
async def test_run_chain_cycles_returns_promptly_without_holding(monkeypatch):
    """AC1: the stamped verdict makes the runner return the refusal at once."""
    request = _StubRequest()
    _cooldown("munitoai-free", 3600)
    calls: list[int] = []

    async def cycle_fn(_req, _path, model_config, _config):
        calls.append(1)
        provider._stamp_chain_hold_verdict(
            request, model_config, [_admission_reject("prefill_budget_exceeded")], {}
        )
        raise provider.ChainExhaustedError(_exhaustion())

    holds: list[float] = []

    async def fake_sleep(_req, seconds):
        holds.append(seconds)
        return False

    monkeypatch.setattr(provider, "_hold_sleep", fake_sleep)
    result = await provider._run_chain_cycles(
        request,
        "v1/chat/completions",
        _chain("munitoai-free", local=True),
        {"chain_hold_seconds": 300, "chain_hold_max_cycles": 3},
        cycle_fn,
    )

    assert holds == [], "a no-remote locally-refused request must not be held"
    assert len(calls) == 1, "no further cycle may run after the verdict"
    assert result.status_code == 503


@pytest.mark.asyncio
async def test_run_chain_cycles_still_holds_without_the_verdict(monkeypatch):
    """AC2: an unstamped request keeps the legacy bounded hold."""
    request = _StubRequest()
    calls: list[int] = []

    async def cycle_fn(_req, _path, _model_config, _config):
        calls.append(1)
        if len(calls) < 2:
            raise provider.ChainExhaustedError(_exhaustion(retry_after=600))
        return Response(status_code=200, content=b"ok")

    holds: list[float] = []

    async def fake_sleep(_req, seconds):
        holds.append(seconds)
        return False

    monkeypatch.setattr(provider, "_hold_sleep", fake_sleep)
    result = await provider._run_chain_cycles(
        request,
        "v1/chat/completions",
        {},
        {"chain_hold_seconds": 300, "chain_hold_max_cycles": 3},
        cycle_fn,
    )

    assert result.status_code == 200
    assert holds == [300.0]
    assert len(calls) == 2


# ======================================================================
# AC5: the skipped hold is named in the log
# ======================================================================


def test_the_skipped_hold_names_its_reason(caplog):
    """AC5: one ``chain_hold_skipped`` line names the request-property refusal."""
    verdict = {
        "local_refusal": "prefill_budget_exceeded",
        "remotes": 2,
        "earliest_reopen_seconds": 3600.0,
        "blocked": ["munitoai-free@3600", "opencode-go-3@7200"],
    }

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        provider._log_chain_hold_skipped("v1/chat/completions", verdict)

    line = next(
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("chain_hold_skipped")
    )
    assert "hold=skipped" in line
    assert "reason=no_remote_local_refusal" in line
    assert "local_refusal=prefill_budget_exceeded" in line
    assert "munitoai-free" in line
    assert "holding" not in line


# ======================================================================
# AC3: the pin-local refusal path is unchanged
# ======================================================================


def test_pin_local_refusal_keeps_its_planned_unavailable_response(monkeypatch):
    """AC3: the pinned client still learns when the chain can serve."""
    request = _StubRequest()
    setattr(request, "headers", {"X-Local-Preference": "local-preferred"})
    provider._note_chain_resolution_skip(request, "r1", "outside_available_window")
    model_config = _chain("r1")
    attempts = [_admission_reject("prefill_budget_exceeded")]
    monkeypatch.setattr(provider, "_seconds_until_next_window", lambda *a, **k: 1800.0)
    response = provider._pinned_remote_planned_unavailable_response(
        request, model_config, attempts, {}
    )

    assert response is not None, "the pin-local refusal must keep its timing evidence"
    assert response.status_code == 503
    assert json.loads(bytes(response.body))["code"] == (
        provider.EXHAUSTION_CODE_TIME_WINDOW_BLOCKED
    )
    assert response.headers["Retry-After"] == "1800"
