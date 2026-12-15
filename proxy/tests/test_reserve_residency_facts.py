"""The pre-dispatch reserve endpoint prices the residency the guard proved.

LP-0MXN97TNG009A1KT. ``LP-0MXHMXRI0009E2QK`` fixed the in-loop admission guard
so it prices the residency the ladder has proven; the pre-dispatch reservation
endpoint (``POST /llama/local/reserve``) was left pricing the whole prompt cold
unless a *live* reading was present (``admission_reserve.reserve`` passed
``residency_measured=(cached_ratio_source == "live")`` and no residency facts at
all).

These tests pin the four halves of the fix:

1. ``reserve()`` accepts an optional residency view and forwards it to
   ``evaluate_admission`` — absent it, behaviour is byte-identical to today.
2. ``handlers.reserve_local_slot`` resolves the same facts the in-loop guard
   does (``_resolve_eta_residency`` with messages and the routing ratio).
3. The ``local_admission_reserve admit=false`` line and the 429 payload report
   ``pricing_basis``, ``new_tokens`` and ``cold_budget_tokens``.
4. A warm prompt the cold probe refused is admitted once the facts are passed;
   a genuinely cold prompt is still refused.
"""

from __future__ import annotations

import json
import logging

import proxy.provider as provider
import pytest

from proxy import admission_reserve, prefill_eta

MODEL = "Qwen3"
SESSION = "reserve-residency-test"
ESTIMATE = 30_000
COLD_BUDGET = 25_000


def _cfg(**server_overrides) -> dict:
    server = {
        "session_slot_pool_size": 1,
        "contention_queue_policy": "queue",
        # Roomy time bounds so the flat cold-prefill cap is the binding bound
        # under test (the refusal shape measured in the incident).
        "contention_queue_max_wait_seconds": 300,
        "contention_queue_max_depth": 4,
        "local_prefill_deadline_seconds": 600,
        "local_cold_prefill_budget_tokens": COLD_BUDGET,
    }
    server.update(server_overrides)
    return {"provider_cooldown_seconds": 60, "server": server}


def _seed_calibration(tokens: int = ESTIMATE, ms_per_token: float = 3.9, count: int = 6):
    for _ in range(count):
        prefill_eta.record_dispatch_sample(MODEL, tokens, 0.0, tokens * ms_per_token)
        prefill_eta.record_cold_measured_sample(
            MODEL, tokens, 0.0, tokens, tokens * ms_per_token
        )


@pytest.fixture(autouse=True)
def _clean_state():
    prefill_eta.reset()
    admission_reserve.reset()
    yield
    prefill_eta.reset()
    admission_reserve.reset()


# ---------------------------------------------------------------------------
# AC1/AC4 — the facts are accepted, forwarded, and flip a warm refusal
# ---------------------------------------------------------------------------


def test_warm_prompt_refused_cold_is_admitted_once_facts_are_passed():
    """AC4: the 30 000-token warm prompt refused at 25 000 cold tokens admits.

    Without facts the probe prices the whole prompt cold (``new_tokens=30000``
    against the 25 000 cap). With the same proven 28 000-token prefix the guard
    already prices, only 2 000 new tokens remain and the probe admits.
    """
    _seed_calibration()
    body = {"estimated_tokens": ESTIMATE, "session_id": SESSION, "dry_run": True}

    cold_status, cold_payload = admission_reserve.reserve(
        body, _cfg(), model=MODEL, busy_slots=0, total_slots=1,
    )
    assert cold_status == 429
    assert cold_payload["admit"] is False
    assert cold_payload["reason"] == "prefill_budget_exceeded"

    warm_status, warm_payload = admission_reserve.reserve(
        body,
        _cfg(),
        model=MODEL,
        busy_slots=0,
        total_slots=1,
        measured_n_past=28_000,
        residency_measured=True,
    )
    assert warm_status == 200
    assert warm_payload["admit"] is True
    assert warm_payload["new_tokens"] == ESTIMATE - 28_000
    assert warm_payload["pricing_basis"] == "measured"


def test_genuinely_cold_prompt_is_still_refused():
    """AC4: no proven prefix ⇒ the whole prompt is still priced cold and refused."""
    _seed_calibration()
    status, payload = admission_reserve.reserve(
        {"estimated_tokens": ESTIMATE, "session_id": SESSION, "dry_run": True},
        _cfg(),
        model=MODEL,
        busy_slots=0,
        total_slots=1,
        measured_n_past=None,
        residency_measured=False,
    )
    assert status == 429
    assert payload["reason"] == "prefill_budget_exceeded"
    assert payload["pricing_basis"] == "cold_assumed"
    assert payload["new_tokens"] == ESTIMATE
    assert payload["cold_budget_tokens"] == COLD_BUDGET


def test_absent_residency_view_is_byte_identical_to_today():
    """AC1: no facts passed ⇒ the same verdict and payload as an explicit None."""
    _seed_calibration()
    body = {"estimated_tokens": ESTIMATE, "session_id": SESSION, "dry_run": True}

    implicit = admission_reserve.reserve(
        body, _cfg(), model=MODEL, busy_slots=0, total_slots=1,
    )
    explicit = admission_reserve.reserve(
        body,
        _cfg(),
        model=MODEL,
        busy_slots=0,
        total_slots=1,
        measured_n_past=None,
        residency_measured=None,
    )
    assert implicit == explicit
    # Today's rule is kept: only a live reading counts as measured, so an
    # absent view prices cold.
    assert implicit[1]["pricing_basis"] == "cold_assumed"


def test_reserve_forwards_the_residency_view_to_evaluate_admission(monkeypatch):
    """AC1: both facts reach ``evaluate_admission`` unchanged."""
    _seed_calibration()
    seen: list[dict] = []
    original = prefill_eta.evaluate_admission

    def _spy(*args, **kwargs):
        seen.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(admission_reserve, "evaluate_admission", _spy)

    admission_reserve.reserve(
        {"estimated_tokens": ESTIMATE, "session_id": SESSION, "dry_run": True},
        _cfg(),
        model=MODEL,
        busy_slots=0,
        total_slots=1,
        measured_n_past=28_000,
        residency_measured=True,
    )
    assert len(seen) == 1
    assert seen[0]["measured_n_past"] == 28_000
    assert seen[0]["residency_measured"] is True


# ---------------------------------------------------------------------------
# AC3 — the refusal line names the basis that priced it
# ---------------------------------------------------------------------------


def test_refusal_line_reports_pricing_basis_new_tokens_and_cold_budget(caplog):
    """AC3: one log line answers "measured or assumed, and against what cap?"."""
    _seed_calibration()
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        status, payload = admission_reserve.reserve(
            {"estimated_tokens": ESTIMATE, "session_id": SESSION, "dry_run": True},
            _cfg(),
            model=MODEL,
            busy_slots=0,
            total_slots=1,
        )

    assert status == 429
    lines = [
        r.getMessage()
        for r in caplog.records
        if "local_admission_reserve admit=false" in r.getMessage()
    ]
    assert len(lines) == 1
    line = lines[0]
    assert "pricing_basis=cold_assumed" in line
    assert f"new_tokens={ESTIMATE}" in line
    assert f"cold_budget_tokens={COLD_BUDGET}" in line
    assert payload["pricing_basis"] == "cold_assumed"
    assert payload["new_tokens"] == ESTIMATE
    assert payload["cold_budget_tokens"] == COLD_BUDGET


def test_a_measured_refusal_names_the_measured_basis(caplog):
    """AC3: a warm-but-still-oversize prompt is refused on a measured price."""
    _seed_calibration()
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        status, payload = admission_reserve.reserve(
            {"estimated_tokens": ESTIMATE, "session_id": SESSION, "dry_run": True},
            _cfg(),
            model=MODEL,
            busy_slots=0,
            total_slots=1,
            measured_n_past=1_000,
            residency_measured=True,
        )

    assert status == 429
    assert payload["reason"] == "prefill_budget_exceeded"
    assert payload["pricing_basis"] == "measured"
    assert payload["new_tokens"] == ESTIMATE - 1_000
    line = next(
        r.getMessage()
        for r in caplog.records
        if "local_admission_reserve admit=false" in r.getMessage()
    )
    assert "pricing_basis=measured" in line
    assert f"new_tokens={ESTIMATE - 1_000}" in line
    assert f"cold_budget_tokens={COLD_BUDGET}" in line


# ---------------------------------------------------------------------------
# AC2 — the HTTP handler resolves the same facts the in-loop guard does
# ---------------------------------------------------------------------------


class _Req:
    def __init__(self, body: dict):
        self._body = body

    async def json(self):
        return self._body


async def _call_endpoint(monkeypatch, body: dict, *, measured=28_000):
    import proxy.server as server

    from proxy import handlers

    _seed_calibration()
    config = _cfg()
    monkeypatch.setattr(server, "config", config, raising=False)
    monkeypatch.setattr(server, "current_model", MODEL, raising=False)
    monkeypatch.setattr(
        provider, "_local_concurrency_info", lambda *a, **k: (0, 1), raising=False
    )
    monkeypatch.setattr(
        provider, "_local_gate_occupancy", lambda *a, **k: (0, 0), raising=False
    )
    monkeypatch.setattr(
        provider,
        "_local_occupant_prefill_seconds",
        lambda *a, **k: 0.0,
        raising=False,
    )
    monkeypatch.setattr(
        provider, "_residency_is_measured", lambda *a, **k: False, raising=False
    )
    calls: list[dict] = []

    def _resolver(model_name, session_id, estimated_tokens, **kwargs):
        calls.append(
            {
                "model_name": model_name,
                "session_id": session_id,
                "estimated_tokens": estimated_tokens,
                **kwargs,
            }
        )
        return measured, None

    monkeypatch.setattr(provider, "_resolve_eta_residency", _resolver, raising=False)
    monkeypatch.setattr(
        provider,
        "expected_cached_ratio",
        lambda *a, **k: 0.9,
        raising=False,
    )

    response = await handlers.reserve_local_slot(_Req(body))
    return response, json.loads(response.body), calls


@pytest.mark.asyncio
async def test_handler_passes_the_guard_facts_so_a_warm_probe_admits(monkeypatch):
    """AC2: the endpoint resolves facts with messages + routing ratio and admits."""
    messages = [{"role": "user", "content": "hello"}]
    response, body, calls = await _call_endpoint(
        monkeypatch,
        {
            "estimated_tokens": ESTIMATE,
            "session_id": SESSION,
            "messages": messages,
            "dry_run": True,
        },
    )

    assert response.status_code == 200
    assert body["admit"] is True
    assert body["pricing_basis"] == "measured"
    assert len(calls) == 1
    assert calls[0]["session_id"] == SESSION
    assert calls[0]["messages"] == messages
    assert calls[0]["routing_cached_ratio"] == pytest.approx(0.9)
    assert calls[0]["model_name"] == MODEL


@pytest.mark.asyncio
async def test_handler_still_refuses_a_genuinely_cold_probe(monkeypatch):
    """AC2/AC4: no facts resolved ⇒ the endpoint still refuses on the cold price."""
    response, body, _calls = await _call_endpoint(
        monkeypatch,
        {
            "estimated_tokens": ESTIMATE,
            "session_id": SESSION,
            "dry_run": True,
        },
        measured=None,
    )

    assert response.status_code == 429
    assert body["reason"] == "prefill_budget_exceeded"
    assert body["pricing_basis"] == "cold_assumed"
    assert body["new_tokens"] == ESTIMATE
    assert body["cold_budget_tokens"] == COLD_BUDGET
