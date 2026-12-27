
"""Adopting engine-written snapshots at seed time (LP-0MXKZGJVS00182TC).

llama-server writes `slot_<session>.bin` itself (`--slot-save-path`), so those
files never had a sidecar and could never be seeded: measured 2026-12-12, 0 of 5
engine-written snapshots carried one, against 7 of 7 proxy-written.

Adoption pairs them **at seed time** from a count the proxy already trusts. It runs
on the routing path, so every guard below is load-bearing: never invent a count,
one bounded attempt, fail open, idempotent.
"""

from __future__ import annotations

import pytest

from proxy import slot_cache_ratio

MODEL = "Qwen"
SESSION = "audit-MS-adopt-test"
CONVERSATION = [
    {"role": "system", "content": "You are a careful assistant."},
    {"role": "user", "content": "first question"},
]


def _engine_snapshot(tmp_path, name="slot_engine.bin"):
    path = tmp_path / name
    path.write_bytes(b"x" * 64)
    return path


def _record_prefix(monkeypatch, tokens, messages):
    """Stub the provider's recorded prefix (fingerprints computed for real)."""
    from proxy import provider

    monkeypatch.setattr(
        provider,
        "get_recorded_prompt_prefix",
        lambda *_a, **_k: (tokens, slot_cache_ratio.message_fingerprints(messages)),
        raising=False,
    )


def test_a_matching_record_pairs_the_snapshot(tmp_path, monkeypatch):
    slot = _engine_snapshot(tmp_path)
    _record_prefix(monkeypatch, 1234, CONVERSATION)

    meta = slot_cache_ratio._adopt_engine_snapshot(
        slot,
        model_name=MODEL,
        session_id=SESSION,
        messages=CONVERSATION,
        server_config={},
    )

    assert meta is not None
    assert meta["cached_tokens"] == 1234
    assert slot_cache_ratio.sidecar_path(slot).exists()


def test_no_record_means_no_sidecar(tmp_path, monkeypatch, caplog):
    """Never invent a token count — and record the skip reason."""
    import logging

    from proxy import provider

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    monkeypatch.setattr(provider, "get_recorded_prompt_prefix", lambda *_a, **_k: None, raising=False)
    slot = _engine_snapshot(tmp_path)

    assert (
        slot_cache_ratio._adopt_engine_snapshot(
            slot, model_name=MODEL, session_id=SESSION, messages=CONVERSATION,
            server_config={},
        )
        is None
    )
    assert not slot_cache_ratio.sidecar_path(slot).exists()
    assert "slot_sidecar_adopt_skipped" in caplog.text
    assert "reason=no_trustworthy_count" in caplog.text


def test_a_prefix_mismatch_is_refused(tmp_path, monkeypatch, caplog):
    """The recorded prefix must still cover the incoming conversation."""
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    changed = [dict(CONVERSATION[0], content="A completely different system prompt.")]
    changed += CONVERSATION[1:]
    _record_prefix(monkeypatch, 1234, CONVERSATION)
    slot = _engine_snapshot(tmp_path)

    assert (
        slot_cache_ratio._adopt_engine_snapshot(
            slot, model_name=MODEL, session_id=SESSION, messages=changed,
            server_config={},
        )
        is None
    )
    assert not slot_cache_ratio.sidecar_path(slot).exists()
    assert "slot_sidecar_adopt_skipped" in caplog.text
    assert "reason=prefix_mismatch" in caplog.text


def test_adoption_is_idempotent(tmp_path, monkeypatch):
    """A second seed reads the existing sidecar instead of rewriting it."""
    slot = _engine_snapshot(tmp_path)
    _record_prefix(monkeypatch, 1234, CONVERSATION)

    first = slot_cache_ratio._adopt_engine_snapshot(
        slot, model_name=MODEL, session_id=SESSION, messages=CONVERSATION, server_config={}
    )
    second = slot_cache_ratio._adopt_engine_snapshot(
        slot, model_name=MODEL, session_id=SESSION, messages=CONVERSATION, server_config={}
    )

    assert first is not None and second is not None
    assert first["cached_tokens"] == second["cached_tokens"]


def test_a_raising_writer_fails_open(tmp_path, monkeypatch, caplog):
    """The seed path must never raise, whatever the writer does.

    Exercises ``seed_cached_ratio`` itself (the routing-path entry point): a
    raising writer leaves the pre-change outcome — ``None``, the snapshot is
    reported ``missing_sidecar`` and the seed does not raise.
    """
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    _record_prefix(monkeypatch, 1234, CONVERSATION)
    _engine_snapshot(tmp_path, f"slot_{SESSION}.bin")

    def _boom(*_a, **_k):
        raise RuntimeError("writer exploded")

    monkeypatch.setattr(slot_cache_ratio, "write_slot_ratio_sidecar", _boom)

    result = slot_cache_ratio.seed_cached_ratio(
        {"session_slot_save_path": str(tmp_path)},
        {"messages": CONVERSATION},
        MODEL,
        SESSION,
        10_000,
    )

    assert result is None
    assert "outcome=missing_sidecar" in caplog.text


def test_missing_identity_is_refused_and_logged(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    slot = _engine_snapshot(tmp_path)

    assert (
        slot_cache_ratio._adopt_engine_snapshot(
            slot, model_name=None, session_id=None, messages=CONVERSATION,
            server_config={},
        )
        is None
    )
    assert "slot_sidecar_adopt_skipped" in caplog.text
    assert "reason=no_session_identity" in caplog.text


def test_seed_path_adopts_before_reporting_missing_sidecar(tmp_path, monkeypatch):
    """Bounded: exactly one adoption attempt per seed, then the normal outcome."""
    calls = {"n": 0}
    real = slot_cache_ratio._adopt_engine_snapshot

    def _counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(slot_cache_ratio, "_adopt_engine_snapshot", _counted)
    # The snapshot file's existence is the setup; its path is never inspected.
    _engine_snapshot(tmp_path, f"slot_{SESSION}.bin")
    _record_prefix(monkeypatch, 500, CONVERSATION)

    slot_cache_ratio.seed_cached_ratio(
        {"session_slot_save_path": str(tmp_path)},
        {"messages": CONVERSATION},
        MODEL,
        SESSION,
        10_000,
    )

    assert calls["n"] == 1
