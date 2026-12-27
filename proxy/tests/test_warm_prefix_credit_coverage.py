"""Warm-prefix credit coverage for sessions with local history.

LP-0MXRHC78N009URL9. Hermetic tests for the plumbing gaps behind
``slot_ratio_seed outcome=missing_sidecar`` and the live-zero
``resident_prefix_insufficient`` refusal that strands returning local-history
sessions:

* completion and deferred saves must pair a sidecar like the router and
  eviction writers do, and a client-side save timeout must reconcile a stable
  snapshot instead of leaving it unpaired;
* the deferred save must size its timeout from the deferred estimate (the
  static 3 s base made most deferred saves time out);
* an eviction with a divergence-zeroed routing prefix must still get its
  adaptive timeout from the uncapped sidecar measurement;
* engine-written snapshot adoption must fall back to the uncapped measurement
  (never inventing a count) when the routing prefix was capped to zero;
* a cold-admitted dispatch (already priced near zero reuse) is not an
  optimistic divergence, so its freshly prefilled prompt stays the recorded
  prefix and the returning session gets recorded-prefix credit before a
  live-zero refusal — including when another session took its slot in between.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from proxy import measured_prefill as measured_prefill_mod
from proxy import provider, slot_cache_ratio
from proxy import session as session_mod
from proxy import virtual_slot_scheduler as scheduler_mod

MODEL = "Qwen"
SESSION = "sess-credit-0001"
OTHER_SESSION = "sess-credit-0002"
ENDPOINT = "http://localhost:8080"

MESSAGES = [
    {"role": "system", "content": "You are a careful assistant."},
    {"role": "user", "content": "first question"},
]
NEXT_MESSAGES = MESSAGES + [{"role": "user", "content": "next question"}]


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    provider._last_cached_ratio.clear()
    provider._cached_ratio_source.clear()
    provider._last_prompt_prefix.clear()
    provider._last_sidecar_prefix.clear()
    provider._divergence_feedback.clear()
    measured_prefill_mod._measured_prefill.clear()
    session_mod._slot_owners.clear()
    session_mod._slot_last_tenant.clear()
    session_mod._slot_bound_at.clear()
    session_mod._last_slot_call_failure.clear()
    session_mod.clear_deferred_slot_saves()
    session_mod.clear_completion_save_state()
    scheduler_mod.reset_scheduler()
    # Never let a test wait on the real 0.25 s reconciliation delay.
    monkeypatch.setattr(session_mod.time, "sleep", lambda *_a: None)
    yield
    provider._last_cached_ratio.clear()
    provider._cached_ratio_source.clear()
    provider._last_prompt_prefix.clear()
    provider._last_sidecar_prefix.clear()
    provider._divergence_feedback.clear()
    measured_prefill_mod._measured_prefill.clear()
    session_mod._slot_owners.clear()
    session_mod._slot_last_tenant.clear()
    session_mod._slot_bound_at.clear()
    session_mod._last_slot_call_failure.clear()
    session_mod.clear_deferred_slot_saves()
    session_mod.clear_completion_save_state()
    scheduler_mod.reset_scheduler()


def _config(tmp_path, **extra):
    cfg = {
        "session_slot_save_path": str(tmp_path / "slots"),
        "session_slot_pool_size": 2,
        "session_slot_timeout_seconds": 3.0,
        "session_slot_timeout_per_token_seconds": 0.0015,
        "session_slot_max_timeout_seconds": 200.0,
        "session_slot_deferred_save_ttl_seconds": 900,
        "session_slot_completion_save_min_interval_seconds": 60,
    }
    cfg.update(extra)
    return cfg


def _srv(model=MODEL):
    return SimpleNamespace(
        current_model=model, logger=logging.getLogger("test-credit"), _http_client=None
    )


def _snapshot_path(tmp_path, session=SESSION):
    path = tmp_path / "slots" / f"slot_{session}.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _writing_save(path, calls=None, *, return_value=True, failure_class=None):
    async def _save(
        port, slot_id, filename, timeout, *, model=None, endpoint=None,
        source=None, session_id=None,
    ):
        if calls is not None:
            calls.append(
                {
                    "slot": slot_id,
                    "filename": filename,
                    "timeout": timeout,
                    "source": source,
                    "session_id": session_id,
                }
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"KV-SNAPSHOT")
        if failure_class:
            session_mod._set_last_slot_call_failure("save", int(slot_id), failure_class)
        return return_value

    return _save


# ---------------------------------------------------------------------------
# AC1 — sidecar pairing on the save paths (completion, deferred, timeout)
# ---------------------------------------------------------------------------


def test_completion_save_pairs_its_snapshot_with_a_sidecar(tmp_path, monkeypatch):
    config = _config(tmp_path)
    snapshot = _snapshot_path(tmp_path)
    provider.record_prompt_prefix(MODEL, SESSION, 12_000, MESSAGES)
    monkeypatch.setattr(session_mod, "_srv", lambda: _srv())
    monkeypatch.setattr(scheduler_mod, "note_snapshot_saved", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(
        session_mod, "_save_slot_snapshot", _writing_save(snapshot, calls)
    )

    report = asyncio.run(
        session_mod.save_slot_on_turn_completion(
            SESSION, config, plan=(0, str(snapshot), 3.0)
        )
    )

    assert report["saved"] is True
    assert calls[0]["source"] == "completion"
    meta = slot_cache_ratio.read_slot_ratio_sidecar(snapshot)
    assert meta is not None
    assert meta["cached_tokens"] == 12_000
    assert meta["messages"] == slot_cache_ratio.message_fingerprints(MESSAGES)


def test_completion_timeout_reconciles_the_stable_snapshot_and_pairs_it(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    snapshot = _snapshot_path(tmp_path)
    provider.record_prompt_prefix(MODEL, SESSION, 12_000, MESSAGES)
    monkeypatch.setattr(session_mod, "_srv", lambda: _srv())
    monkeypatch.setattr(scheduler_mod, "note_snapshot_saved", lambda *a, **k: None)
    monkeypatch.setattr(
        session_mod,
        "_save_slot_snapshot",
        _writing_save(snapshot, return_value=False, failure_class="ReadTimeout"),
    )

    report = asyncio.run(
        session_mod.save_slot_on_turn_completion(
            SESSION, config, plan=(0, str(snapshot), 3.0)
        )
    )

    assert report["saved"] is True
    assert slot_cache_ratio.read_slot_ratio_sidecar(snapshot) is not None


def test_build_slot_context_records_the_computed_estimate_for_a_deferral(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    monkeypatch.setattr(
        session_mod, "_slot_persistence_skip_when_busy", lambda *a, **k: True
    )

    session_mod._build_slot_context(
        config, SESSION, None, estimated_tokens=12_345
    )

    pending = session_mod.pending_deferred_slot_saves()
    assert len(pending) == 1
    assert pending[0]["estimated_tokens"] == 12_345


def test_deferred_save_uses_the_adaptive_timeout_and_pairs_a_sidecar(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    snapshot = _snapshot_path(tmp_path)
    provider.record_prompt_prefix(MODEL, SESSION, 20_000, MESSAGES)
    monkeypatch.setattr(session_mod, "_srv", lambda: _srv())
    monkeypatch.setattr(scheduler_mod, "note_snapshot_saved", lambda *a, **k: None)
    monkeypatch.setattr(
        session_mod,
        "_slot_busy_state_snapshot",
        lambda slot_id, exclude_session=None: {"active_sessions": 0},
    )
    calls = []
    monkeypatch.setattr(
        session_mod, "_save_slot_snapshot", _writing_save(snapshot, calls)
    )
    session_mod.record_deferred_slot_save(
        SESSION, 0, estimated_tokens=20_000, server_config=config
    )

    report = asyncio.run(session_mod.flush_deferred_slot_saves(config))

    assert report["completed"] == 1
    # 3.0 s base + 0.0015 s/token * 20,000 tokens — not the static 3 s base.
    assert calls[0]["timeout"] == pytest.approx(3.0 + 0.0015 * 20_000)
    assert calls[0]["source"] == "deferred"
    meta = slot_cache_ratio.read_slot_ratio_sidecar(snapshot)
    assert meta is not None
    assert meta["cached_tokens"] == 20_000


def test_deferred_timeout_reconciles_a_stable_snapshot(tmp_path, monkeypatch):
    config = _config(tmp_path)
    snapshot = _snapshot_path(tmp_path)
    provider.record_prompt_prefix(MODEL, SESSION, 20_000, MESSAGES)
    monkeypatch.setattr(session_mod, "_srv", lambda: _srv())
    monkeypatch.setattr(scheduler_mod, "note_snapshot_saved", lambda *a, **k: None)
    monkeypatch.setattr(
        session_mod,
        "_slot_busy_state_snapshot",
        lambda slot_id, exclude_session=None: {"active_sessions": 0},
    )
    monkeypatch.setattr(
        session_mod,
        "_save_slot_snapshot",
        _writing_save(snapshot, return_value=False, failure_class="ReadTimeout"),
    )
    session_mod.record_deferred_slot_save(
        SESSION, 0, estimated_tokens=20_000, server_config=config
    )

    report = asyncio.run(session_mod.flush_deferred_slot_saves(config))

    assert report["completed"] == 1
    assert slot_cache_ratio.read_slot_ratio_sidecar(snapshot) is not None


def test_eviction_timeout_uses_the_uncapped_measurement_after_divergence(
    tmp_path, monkeypatch
):
    """A zeroed routing credit must not push the eviction back to the 3 s base."""
    config = _config(tmp_path)
    monkeypatch.setattr(session_mod, "_srv", lambda: _srv())
    # A true optimistic divergence caps the routing prefix to zero (cache=0),
    # while the uncapped sidecar measurement still holds the 20,000-token prompt.
    provider.record_measured_divergence(
        MODEL, SESSION, 20_000, 0, {}, priced_new_tokens=10
    )
    provider.record_prompt_prefix(MODEL, SESSION, 20_000, MESSAGES)
    assert provider.get_recorded_prompt_prefix(MODEL, SESSION) is None
    assert session_mod._recorded_eviction_prompt_tokens(SESSION, config) == 20_000
    assert session_mod._slot_id_for_session(SESSION, 2, endpoint=ENDPOINT) is not None

    plan = session_mod.plan_eviction_snapshot(SESSION, config, endpoint=ENDPOINT)

    assert plan is not None
    assert plan[2] == pytest.approx(3.0 + 0.0015 * 20_000)


# ---------------------------------------------------------------------------
# AC1 — adoption from the uncapped measurement when routing prefix is zero
# ---------------------------------------------------------------------------


def test_adoption_pairs_an_engine_snapshot_from_the_uncapped_measurement(
    tmp_path, monkeypatch
):
    messages = MESSAGES
    provider.record_measured_divergence(
        MODEL, SESSION, 20_000, 0, {}, priced_new_tokens=10
    )
    provider.record_prompt_prefix(MODEL, SESSION, 20_000, messages)
    assert provider.get_recorded_prompt_prefix(MODEL, SESSION) is None
    assert provider.get_sidecar_prefix_measurement(MODEL, SESSION) == (
        20_000,
        slot_cache_ratio.message_fingerprints(messages),
    )
    engine_snapshot = tmp_path / f"slot_{SESSION}.bin"
    engine_snapshot.write_bytes(b"engine-written")

    outcome = slot_cache_ratio.seed_cached_ratio(
        {"session_slot_save_path": str(tmp_path)},
        {"messages": messages},
        MODEL,
        SESSION,
        20_000,
    )

    assert outcome == "restored"
    meta = slot_cache_ratio.read_slot_ratio_sidecar(engine_snapshot)
    assert meta is not None
    assert meta["cached_tokens"] == 20_000


def test_adoption_rollback_key_restores_the_missing_sidecar_skip(
    tmp_path, monkeypatch
):
    provider.record_measured_divergence(
        MODEL, SESSION, 20_000, 0, {}, priced_new_tokens=10
    )
    provider.record_prompt_prefix(MODEL, SESSION, 20_000, MESSAGES)
    engine_snapshot = tmp_path / f"slot_{SESSION}.bin"
    engine_snapshot.write_bytes(b"engine-written")

    outcome = slot_cache_ratio.seed_cached_ratio(
        {
            "session_slot_save_path": str(tmp_path),
            "local_residency_sidecar_full_coverage_enabled": False,
        },
        {"messages": MESSAGES},
        MODEL,
        SESSION,
        20_000,
    )

    assert outcome is None
    assert slot_cache_ratio.read_slot_ratio_sidecar(engine_snapshot) is None


# ---------------------------------------------------------------------------
# AC2 — recorded-prefix credit before a live-zero refusal (interleaved)
# ---------------------------------------------------------------------------


def test_cold_admitted_dispatch_is_not_an_optimistic_divergence():
    """A cold-priced turn must not zero its own freshly prefilled prefix."""
    correction = provider.record_measured_divergence(
        MODEL, SESSION, 12_000, 0, {}, priced_new_tokens=11_500
    )

    assert correction is None
    assert provider._divergence_feedback == {}
    provider.record_prompt_prefix(MODEL, SESSION, 12_000, MESSAGES)
    recorded = provider.get_recorded_prompt_prefix(MODEL, SESSION)
    assert recorded is not None
    assert recorded[0] == 12_000


def test_true_optimistic_divergence_still_corrects_and_caps_the_record():
    correction = provider.record_measured_divergence(
        MODEL, SESSION, 20_000, 0, {}, priced_new_tokens=10
    )

    assert correction is not None
    provider.record_prompt_prefix(MODEL, SESSION, 20_000, MESSAGES)
    assert provider.get_recorded_prompt_prefix(MODEL, SESSION) is None


class _Slot:
    def __init__(self, context_tokens, owner):
        self.context_tokens = context_tokens
        # LP-0MXUAJQS60060IO4: the fixture value is the resident prefix.
        self.cached_prefix_tokens = context_tokens
        self.owner_session = owner
        self.is_processing = False


class _View:
    known = True

    def __init__(self, slot):
        self._slot = slot

    def slot_for_session(self, session_id, endpoint=None):
        return self._slot


def test_interleaved_session_gets_recorded_prefix_credit_before_live_zero_refusal(
    tmp_path,
):
    """A takes a local turn, B takes its slot, A returns to a live zero."""
    # A's cold-admitted turn is recorded at its full measured prompt.
    assert (
        provider.record_measured_divergence(
            MODEL, SESSION, 30_000, 0, {}, priced_new_tokens=29_000
        )
        is None
    )
    provider.record_prompt_prefix(MODEL, SESSION, 30_000, MESSAGES)
    measured_prefill_mod.set_measured_prefill(
        MODEL,
        SESSION,
        measured_prefill_mod.MeasuredPrefill(
            total=30_000, cache=0, processed=30_000, time_ms=100.0
        ),
    )

    # A holds slot 0 and releases it; B takes slot 0, which invalidates A's
    # measured prefill (the interleaved change of hands).
    assert session_mod._slot_id_for_session(SESSION, 2, endpoint=ENDPOINT) == 0
    assert session_mod._free_slot_assignment(SESSION, endpoint=ENDPOINT) is True
    assert session_mod._slot_id_for_session(OTHER_SESSION, 2, endpoint=ENDPOINT) == 0
    assert measured_prefill_mod.get_measured_prefill(MODEL, SESSION) is None
    session_mod._free_slot_assignment(OTHER_SESSION, endpoint=ENDPOINT)

    # A returns: its candidate slot is live-zero, but the recorded prefix
    # covers the incoming conversation and is priced before any refusal.
    snapshot = tmp_path / f"slot_{SESSION}.bin"
    snapshot.write_bytes(b"KV-SNAPSHOT")
    facts = provider.resolve_resident_prefix(
        SESSION,
        30_000,
        view=_View(_Slot(0, SESSION)),
        endpoint=ENDPOINT,
        model_name=MODEL,
        server_config={"session_slot_save_path": str(tmp_path)},
        messages=NEXT_MESSAGES,
    )
    assert facts.source == provider.RESIDENCY_SOURCE_RECORDED_PREFIX
    assert facts.n_past_actual is not None and facts.n_past_actual > 0
    assert facts.reuse_ratio >= 0.45
    assert facts.resident is True
