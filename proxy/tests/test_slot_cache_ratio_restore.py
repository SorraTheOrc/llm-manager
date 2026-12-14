"""Seed the routing ``cached_ratio`` from the persisted slot snapshot.

LP-0MVGD9YXH008O304. The proxy persists KV snapshots per session
(``slot_<session>.bin``) and restores them before a local dispatch, but the
routing cold-cache gate only knew about an in-memory ratio written by a
previous local response. A session with a warm prefix on disk was therefore
scored cold (82.8 % of routing decisions reported ``cached_ratio=0.00``) and
permanently bypassed local — and every proxy restart reset the whole fleet to
cold.

These tests cover the sidecar that closes the gap:

- AC1: a session with a persisted snapshot covering the cold threshold no
  longer produces ``large_context_bypass``;
- AC2: a snapshot whose message prefix does not match earns no credit;
- AC3: the credited ratio is capped by ``cached_tokens / estimated_tokens``;
- AC4: logs/labels distinguish ``cache_state=restored``;
- AC6: seeding works with no in-memory state (proxy restart).
"""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from proxy.measured_prefill import reset_measured_prefill
from proxy.provider import (
    _cached_ratio_source,
    _get_cached_ratio,
    _get_cached_ratio_source,
    _last_cached_ratio,
    _last_prompt_prefix,
    _last_sidecar_prefix,
    _should_skip_local,
    clear_cached_ratio_for_session,
    get_recorded_prompt_prefix,
    get_sidecar_prefix_measurement,
    record_measured_divergence,
    record_prompt_prefix,
    record_sidecar_prefix_measurement,
    sidecar_cached_tokens,
)
from proxy.router_helpers import _classify_cache_state, _lookup_dispatch_cache_state
from proxy.session import _endpoint_host_port, _slot_filename_for_session
from proxy.slot_cache_ratio import (
    DEFAULT_SAFETY_MARGIN,
    delete_slot_ratio_sidecar,
    full_coverage_enabled,
    message_fingerprints,
    prefix_matches,
    ratio_from_sidecar,
    read_slot_ratio_sidecar,
    seed_cached_ratio,
    sidecar_path,
    write_slot_ratio_sidecar,
)

MODEL = "Qwen3"
SESSION = "sess-restore-1"
CLEANUP_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "cleanup-slot-cache.sh"


@pytest.fixture(autouse=True)
def _clean_provider_cache_state():
    """Isolate the process-global ratio dicts between tests."""
    registries = (
        _last_cached_ratio,
        _cached_ratio_source,
        _last_prompt_prefix,
        _last_sidecar_prefix,
    )
    for registry in registries:
        registry.clear()
    reset_measured_prefill()
    yield
    for registry in registries:
        registry.clear()
    reset_measured_prefill()


def _messages(count: int = 3, system: str = "You are a helpful agent.") -> list[dict]:
    out = [{"role": "system", "content": system}]
    for i in range(1, count):
        out.append({"role": "user", "content": f"turn {i}"})
    return out


def _write_snapshot(
    tmp_path,
    *,
    session_id: str = SESSION,
    model: str = MODEL,
    cached_tokens: int = 95_000,
    prompt_tokens: int = 95_000,
    messages: list[dict] | None = None,
    saved_at=None,
    endpoint: str | None = None,
    with_sidecar: bool = True,
    server_overrides: dict | None = None,
):
    """Create a slot snapshot (+ sidecar) and return the server config."""
    slot_root = tmp_path / "slot-cache"
    base = slot_root
    if endpoint:
        host, port = _endpoint_host_port(endpoint)
        base = slot_root / f"{host}-{port}"
    base.mkdir(parents=True, exist_ok=True)
    filename = _slot_filename_for_session(session_id, base)
    with open(filename, "wb") as handle:
        handle.write(b"KV-SNAPSHOT")
    if with_sidecar:
        assert write_slot_ratio_sidecar(
            filename,
            session_id=session_id,
            model=model,
            cached_tokens=cached_tokens,
            prompt_tokens=prompt_tokens,
            messages=messages if messages is not None else _messages(),
            saved_at=saved_at,
        )
    server = {"session_slot_save_path": str(slot_root)}
    server.update(server_overrides or {})
    return {"server": server}


class TestSidecarRoundTrip:
    def test_write_then_read(self, tmp_path):
        messages = _messages()
        config = _write_snapshot(tmp_path, messages=messages)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )

        meta = read_slot_ratio_sidecar(filename)

        assert meta is not None
        assert meta["session_id"] == SESSION
        assert meta["model"] == MODEL
        assert meta["cached_tokens"] == 95_000
        assert meta["messages"] == message_fingerprints(messages)

    def test_sidecar_sits_next_to_snapshot(self, tmp_path):
        config = _write_snapshot(tmp_path)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )

        assert sidecar_path(filename).exists()
        assert sidecar_path(filename).name == f"slot_{SESSION}.bin.ratio.json"

    def test_corrupt_sidecar_is_ignored(self, tmp_path):
        config = _write_snapshot(tmp_path)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )
        sidecar_path(filename).write_text("{not json", encoding="utf-8")

        assert read_slot_ratio_sidecar(filename) is None

    def test_unknown_version_is_ignored(self, tmp_path):
        config = _write_snapshot(tmp_path)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )
        sidecar_path(filename).write_text(
            json.dumps({"version": 999, "messages": []}), encoding="utf-8"
        )

        assert read_slot_ratio_sidecar(filename) is None

    def test_missing_sidecar_returns_none(self, tmp_path):
        config = _write_snapshot(tmp_path, with_sidecar=False)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )

        assert read_slot_ratio_sidecar(filename) is None

    def test_delete_removes_sidecar_only(self, tmp_path):
        config = _write_snapshot(tmp_path)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )

        delete_slot_ratio_sidecar(filename)

        assert not sidecar_path(filename).exists()
        assert Path(filename).exists()


class TestPrefixMatch:
    def test_unchanged_conversation_prefix_matches(self):
        stored = message_fingerprints(_messages(3))
        incoming = message_fingerprints(_messages(5))

        assert prefix_matches(stored, incoming) is True

    def test_changed_system_prompt_does_not_match(self):
        stored = message_fingerprints(_messages(3, system="old system prompt"))
        incoming = message_fingerprints(_messages(3, system="new system prompt"))

        assert prefix_matches(stored, incoming) is False

    def test_front_truncated_history_does_not_match(self):
        stored = message_fingerprints(_messages(4))
        incoming = message_fingerprints(_messages(4)[1:])

        assert prefix_matches(stored, incoming) is False

    def test_shorter_incoming_prefix_matches(self):
        stored = message_fingerprints(_messages(4))
        incoming = message_fingerprints(_messages(2))

        assert prefix_matches(stored, incoming) is True

    def test_empty_inputs_do_not_match(self):
        assert prefix_matches([], message_fingerprints(_messages())) is False
        assert prefix_matches(message_fingerprints(_messages()), []) is False


class TestRatioCap:
    """AC3 — restoration can never over-credit the measured tokens."""

    def test_measured_fraction_is_the_cap(self):
        meta = {"cached_tokens": 30_000}

        assert ratio_from_sidecar(meta, 100_000, margin=1.0) == pytest.approx(0.3)

    def test_safety_margin_only_reduces(self):
        meta = {"cached_tokens": 30_000}
        measured = ratio_from_sidecar(meta, 100_000, margin=1.0)
        margined = ratio_from_sidecar(meta, 100_000, margin=DEFAULT_SAFETY_MARGIN)

        assert margined < measured
        assert margined == pytest.approx(0.3 * DEFAULT_SAFETY_MARGIN)

    def test_ratio_never_exceeds_one(self):
        meta = {"cached_tokens": 500_000}

        assert ratio_from_sidecar(meta, 100_000, margin=1.0) == 1.0
        assert ratio_from_sidecar(meta, 100_000, margin=0.9) == pytest.approx(0.9)

    def test_missing_measurement_is_zero(self):
        assert ratio_from_sidecar({}, 100_000) == 0.0
        assert ratio_from_sidecar({"cached_tokens": 0}, 100_000) == 0.0
        assert ratio_from_sidecar({"cached_tokens": 10}, 0) == 0.0
        assert ratio_from_sidecar(None, 100_000) == 0.0


class TestSeedCachedRatio:
    def test_seeds_from_persisted_snapshot_with_no_memory(self, tmp_path):
        """AC6 — a proxy restart loses all in-memory state; disk wins."""
        messages = _messages()
        config = _write_snapshot(tmp_path, messages=messages, cached_tokens=95_000)

        assert _get_cached_ratio(MODEL, SESSION) == 0.0  # nothing in memory

        source = seed_cached_ratio(
            config["server"], {"messages": messages}, MODEL, SESSION, 100_000
        )

        assert source == "restored"
        assert _get_cached_ratio_source(MODEL, SESSION) == "restored"
        assert _get_cached_ratio(MODEL, SESSION) == pytest.approx(
            0.95 * DEFAULT_SAFETY_MARGIN
        )

    def test_missing_snapshot_earns_no_credit(self, tmp_path):
        config = _write_snapshot(tmp_path)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )
        Path(filename).unlink()

        assert (
            seed_cached_ratio(
                config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
            )
            is None
        )
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_missing_sidecar_earns_no_credit(self, tmp_path):
        config = _write_snapshot(tmp_path, with_sidecar=False)

        assert (
            seed_cached_ratio(
                config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
            )
            is None
        )
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_changed_system_prompt_earns_no_credit(self, tmp_path):
        """AC2 — the incoming prompt must prefix-match the snapshot."""
        config = _write_snapshot(
            tmp_path, messages=_messages(3, system="original system prompt")
        )
        incoming = _messages(3, system="a completely different system prompt")

        assert (
            seed_cached_ratio(
                config["server"], {"messages": incoming}, MODEL, SESSION, 100_000
            )
            is None
        )
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_other_model_earns_no_credit(self, tmp_path):
        config = _write_snapshot(tmp_path, model="SomeOtherModel")

        assert (
            seed_cached_ratio(
                config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
            )
            is None
        )
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_expired_sidecar_earns_no_credit(self, tmp_path):
        from datetime import UTC, datetime, timedelta

        stale = datetime.now(UTC) - timedelta(days=3)
        config = _write_snapshot(tmp_path, saved_at=stale)

        assert (
            seed_cached_ratio(
                config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
            )
            is None
        )
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_ttl_zero_disables_expiry(self, tmp_path):
        from datetime import UTC, datetime, timedelta

        stale = datetime.now(UTC) - timedelta(days=30)
        config = _write_snapshot(
            tmp_path, saved_at=stale, server_overrides={"session_slot_ratio_ttl_seconds": 0}
        )

        assert (
            seed_cached_ratio(
                config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
            )
            == "restored"
        )

    def test_configured_safety_margin_is_honoured(self, tmp_path):
        config = _write_snapshot(
            tmp_path,
            cached_tokens=50_000,
            server_overrides={"session_slot_ratio_safety_margin": 0.5},
        )

        seed_cached_ratio(
            config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
        )

        assert _get_cached_ratio(MODEL, SESSION) == pytest.approx(0.25)

    def test_no_slot_persistence_configured_is_a_no_op(self, tmp_path):
        assert (
            seed_cached_ratio(
                {}, {"messages": _messages()}, MODEL, SESSION, 100_000
            )
            is None
        )

    def test_legacy_endpoint_directory_snapshot_still_seeds(self, tmp_path):
        """Backward compatibility: snapshots written under the legacy
        ``{host}-{port}/`` layout (LP-0MRPILSMW004T4H8) remain discoverable.

        LP-0MVVI8TEU006KTOZ moved new snapshots to llama-server's real save
        directory (the cache root); the reader keeps the endpoint directory as
        a fallback so files written before the fix are still found and retired.
        """
        endpoint = "http://192.168.0.199:8080"
        config = _write_snapshot(tmp_path, endpoint=endpoint)

        source = seed_cached_ratio(
            config["server"],
            {"messages": _messages()},
            MODEL,
            SESSION,
            100_000,
            endpoint=endpoint,
        )

        assert source == "restored"

    def test_root_layout_snapshot_found_with_resolved_endpoint(self, tmp_path):
        """The router resolves a default endpoint (``localhost:8080``) even
        when the provider entry declares none, so a snapshot written at the
        slot-cache root must still be found."""
        config = _write_snapshot(tmp_path)  # root layout

        source = seed_cached_ratio(
            config["server"],
            {"messages": _messages()},
            MODEL,
            SESSION,
            100_000,
            endpoint="http://localhost:8080",
        )

        assert source == "restored"

    def test_seeding_never_overwrites_with_zero(self, tmp_path):
        """A rejected seed leaves an existing ratio untouched."""
        config = _write_snapshot(tmp_path, messages=_messages(3, system="old"))
        from proxy.provider import set_cached_ratio

        set_cached_ratio(MODEL, SESSION, 0.42)

        assert (
            seed_cached_ratio(
                config["server"],
                {"messages": _messages(3, system="new")},
                MODEL,
                SESSION,
                100_000,
            )
            is None
        )
        assert _get_cached_ratio(MODEL, SESSION) == pytest.approx(0.42)


class TestRoutingGate:
    """AC1 — a restored snapshot stops the cold-cache bypass."""

    COLD = 38_000

    def test_snapshot_credit_removes_large_context_bypass(self, tmp_path):
        messages = _messages()
        config = _write_snapshot(tmp_path, messages=messages, cached_tokens=95_000)
        body = {"messages": messages}
        estimated = 120_000

        # Baseline (today's behaviour): no ratio → economic bypass.
        skip, reason = _should_skip_local(
            MODEL, SESSION, body, self.COLD, estimated_tokens=estimated
        )
        assert (skip, reason) == (True, "large_context_bypass")

        seed_cached_ratio(config["server"], body, MODEL, SESSION, estimated)

        skip, reason = _should_skip_local(
            MODEL, SESSION, body, self.COLD, estimated_tokens=estimated
        )
        assert (skip, reason) == (False, None)

    def test_small_partial_prefix_still_bypasses(self, tmp_path):
        """A weak credit must not mask a genuinely expensive prefill."""
        messages = _messages()
        config = _write_snapshot(tmp_path, messages=messages, cached_tokens=10_000)
        body = {"messages": messages}
        estimated = 120_000

        seed_cached_ratio(config["server"], body, MODEL, SESSION, estimated)

        skip, reason = _should_skip_local(
            MODEL, SESSION, body, self.COLD, estimated_tokens=estimated
        )
        assert (skip, reason) == (True, "large_context_bypass")


class TestCacheStateLabel:
    """AC4 — restored-prefix wins are labelled separately."""

    def test_restored_label_only_when_warm(self):
        assert _classify_cache_state(0.9, "restored") == "restored"
        assert _classify_cache_state(0.9) == "warm"
        assert _classify_cache_state(0.2, "restored") == "cold"

    def test_dispatch_lookup_reports_restored(self, tmp_path):
        messages = _messages()
        config = _write_snapshot(tmp_path, messages=messages)

        seed_cached_ratio(
            config["server"], {"messages": messages}, MODEL, SESSION, 100_000
        )

        state, ratio = _lookup_dispatch_cache_state(MODEL, SESSION)
        assert state == "restored"
        assert ratio > 0.5


class TestSessionInvalidation:
    def test_invalidation_discards_sidecar_and_ratio(self, tmp_path):
        import asyncio

        from proxy.session import _invalidate_session_and_slot

        messages = _messages()
        config = _write_snapshot(tmp_path, messages=messages)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )
        seed_cached_ratio(
            config["server"], {"messages": messages}, MODEL, SESSION, 100_000
        )
        assert _get_cached_ratio(MODEL, SESSION) > 0.0

        asyncio.run(_invalidate_session_and_slot(SESSION, "history_mismatch", filename))

        assert not sidecar_path(filename).exists()
        assert _get_cached_ratio(MODEL, SESSION) == 0.0
        assert _get_cached_ratio_source(MODEL, SESSION) is None

    def test_clear_cached_ratio_for_session_leaves_other_sessions(self):
        from proxy.provider import set_cached_ratio

        set_cached_ratio(MODEL, SESSION, 0.8, source="restored")
        set_cached_ratio(MODEL, "other-session", 0.5)

        clear_cached_ratio_for_session(SESSION)

        assert _get_cached_ratio(MODEL, SESSION) == 0.0
        assert _get_cached_ratio_source(MODEL, SESSION) is None
        assert _get_cached_ratio(MODEL, "other-session") == pytest.approx(0.5)


class TestSidecarWriterOnSave:
    """The writer half: a successful slot save persists the measured state."""

    def _srv(self):
        srv = MagicMock()
        srv.current_model = MODEL
        srv.session_manager = MagicMock()
        srv.session_manager.set_restore_confirmed = AsyncMock()
        srv.session_manager.update_messages = AsyncMock()
        srv.session_manager.get = AsyncMock(return_value=None)
        srv.logger = MagicMock()
        return srv

    def _response(self, prompt_tokens: int, cached_tokens: int):
        body = {
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
        }
        response = MagicMock()
        response.content = json.dumps(body).encode("utf-8")
        response.headers = {}
        return response

    def _no_usage_response(self):
        """A success response with no extractable usage block."""
        body = {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
        response = MagicMock()
        response.content = json.dumps(body).encode("utf-8")
        response.headers = {}
        return response

    def _real_logging_srv(self):
        """The writer-save server with a real logger for INFO capture."""
        import logging

        srv = self._srv()
        srv.logger = logging.getLogger("llama-proxy.sidecar-log-test")
        return srv

    def _run_router_save(
        self, tmp_path, monkeypatch, srv, *, messages, response
    ):
        """Run one router-path slot save and return (filename, written)."""
        import asyncio

        import proxy.router as router

        config = _write_snapshot(tmp_path, messages=messages, with_sidecar=False)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )
        written: list[Path] = []

        async def _fake_save(*_args, **_kwargs):
            written.append(Path(_args[2]))
            return True

        monkeypatch.setattr(router, "_save_slot_snapshot", _fake_save, raising=False)
        monkeypatch.setattr(
            router, "_detect_restore_signal_from_llama_log", lambda *a, **k: False
        )

        asyncio.run(
            router._update_session_and_slot(
                srv,
                SESSION,
                {"messages": messages},
                False,
                [],
                len(messages),
                response,
                llama_port=8080,
                slot_id=0,
                slot_filename=filename,
                slot_timeout=3.0,
                slot_model_payload=MODEL,
                slot_enabled=True,
                upstream_status=200,
            )
        )
        return filename, written

    def test_successful_save_writes_sidecar_with_prompt_tokens(
        self, tmp_path, monkeypatch
    ):
        import asyncio

        import proxy.router as router

        messages = _messages()
        config = _write_snapshot(tmp_path, messages=messages, with_sidecar=False)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )

        async def _fake_save(*_args, **_kwargs):
            return True

        monkeypatch.setattr(router, "_save_slot_snapshot", _fake_save, raising=False)
        monkeypatch.setattr(
            router, "_detect_restore_signal_from_llama_log", lambda *a, **k: False
        )

        asyncio.run(
            router._update_session_and_slot(
                self._srv(),
                SESSION,
                {"messages": messages},
                False,
                [],
                len(messages),
                self._response(prompt_tokens=90_000, cached_tokens=30_000),
                llama_port=8080,
                slot_id=0,
                slot_filename=filename,
                slot_timeout=3.0,
                slot_model_payload=MODEL,
                slot_enabled=True,
                upstream_status=200,
            )
        )

        meta = read_slot_ratio_sidecar(filename)
        assert meta is not None
        # The whole served prompt is now in the saved KV cache, not just the
        # fraction llama-server reported as cached for that request.
        assert meta["cached_tokens"] == 90_000
        assert meta["messages"] == message_fingerprints(messages)

    def test_no_trustworthy_count_logs_sidecar_write_skipped(
        self, tmp_path, monkeypatch, caplog
    ):
        """AC2: a 0-count sidecar write on the router path is observable.

        ``sidecar_cached_tokens()`` returns 0 when there is no trustworthy
        count (no measured usage, no recorded prefix and no message text to
        estimate). The snapshot is still saved, no sidecar is invented, and
        exactly one INFO ``slot_sidecar_write_skipped`` line names the
        session prefix, slot id and model — a writer-side regression must be
        attributable from logs, not inferred from seed outcomes later.
        """
        import logging

        caplog.set_level(logging.INFO, logger="llama-proxy.sidecar-log-test")
        srv = self._real_logging_srv()
        filename, written = self._run_router_save(
            tmp_path,
            monkeypatch,
            srv,
            messages=[],
            response=self._no_usage_response(),
        )

        assert written == [Path(filename)]
        assert read_slot_ratio_sidecar(filename) is None
        skip_lines = [
            m for m in caplog.messages if m.startswith("slot_sidecar_write_skipped ")
        ]
        assert len(skip_lines) == 1
        assert "reason=no_trustworthy_count" in skip_lines[0]
        assert "source=router" in skip_lines[0]
        assert f"session={SESSION[:8]}" in skip_lines[0]
        assert "slot=0" in skip_lines[0]
        assert f"model={MODEL}" in skip_lines[0]

    def test_trustworthy_count_writes_sidecar_and_no_skip_line(
        self, tmp_path, monkeypatch, caplog
    ):
        """AC3: a measured count still pairs the sidecar, silently.

        With ``sidecar_cached_tokens() > 0`` the sidecar is written beside the
        snapshot and no ``slot_sidecar_write_skipped`` line is emitted — the
        success path log stays untouched.
        """
        import logging

        caplog.set_level(logging.INFO, logger="llama-proxy.sidecar-log-test")
        srv = self._real_logging_srv()
        messages = _messages()
        filename, written = self._run_router_save(
            tmp_path,
            monkeypatch,
            srv,
            messages=messages,
            response=self._response(prompt_tokens=90_000, cached_tokens=30_000),
        )

        assert written == [Path(filename)]
        meta = read_slot_ratio_sidecar(filename)
        assert meta is not None
        assert meta["cached_tokens"] == 90_000
        assert meta["messages"] == message_fingerprints(messages)
        assert not [
            m for m in caplog.messages if m.startswith("slot_sidecar_write_skipped ")
        ]

    def test_failed_save_writes_no_sidecar(self, tmp_path, monkeypatch):
        import asyncio

        import proxy.router as router

        messages = _messages()
        config = _write_snapshot(tmp_path, messages=messages, with_sidecar=False)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )

        async def _fake_save(*_args, **_kwargs):
            return False

        monkeypatch.setattr(router, "_save_slot_snapshot", _fake_save, raising=False)
        monkeypatch.setattr(
            router, "_detect_restore_signal_from_llama_log", lambda *a, **k: False
        )

        asyncio.run(
            router._update_session_and_slot(
                self._srv(),
                SESSION,
                {"messages": messages},
                False,
                [],
                len(messages),
                self._response(prompt_tokens=90_000, cached_tokens=30_000),
                llama_port=8080,
                slot_id=0,
                slot_filename=filename,
                slot_timeout=3.0,
                slot_model_payload=MODEL,
                slot_enabled=True,
                upstream_status=200,
            )
        )

        assert read_slot_ratio_sidecar(filename) is None


class TestSeedOutcomeInstrumentation:
    """LP-0MVJYZWWW005XGW7 — every seed decision is observable at INFO.

    The restored-prefix feature made zero contact in 54.4 h and the only
    diagnostic was DEBUG, so the failure mode was unmeasurable. Each branch of
    ``seed_cached_ratio()`` now reports one ``slot_ratio_seed outcome=…`` line
    (or stays silent when the session owns no snapshot at all).
    """

    LOGGER = "llama-proxy.provider"

    @staticmethod
    def _seed_lines(caplog) -> list[str]:
        return [m for m in caplog.messages if m.startswith("slot_ratio_seed ")]

    def test_found_emits_one_info_line_and_keeps_the_credit(self, tmp_path, caplog):
        caplog.set_level(logging.INFO, logger=self.LOGGER)
        messages = _messages(3)
        config = _write_snapshot(
            tmp_path,
            messages=messages,
            cached_tokens=50_000,
            server_overrides={"session_slot_ratio_safety_margin": 1.0},
        )

        source = seed_cached_ratio(
            config["server"], {"messages": _messages(5)}, MODEL, SESSION, 100_000
        )

        lines = self._seed_lines(caplog)
        assert source == "restored"
        assert len(lines) == 1
        assert "outcome=found" in lines[0]
        assert f"session={SESSION[:8]}" in lines[0]
        assert f"model={MODEL}" in lines[0]
        assert "stored_messages=3" in lines[0]
        assert "incoming_messages=5" in lines[0]
        assert "age_s=0" in lines[0]
        assert "cached_ratio=0.50" in lines[0]
        # Behaviour-neutral: the credited ratio is unchanged.
        assert _get_cached_ratio(MODEL, SESSION) == pytest.approx(0.5)
        assert _get_cached_ratio_source(MODEL, SESSION) == "restored"

    def test_missing_snapshot_is_reported(self, tmp_path, caplog):
        caplog.set_level(logging.INFO, logger=self.LOGGER)
        config = _write_snapshot(tmp_path, messages=_messages(3))
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )
        Path(filename).unlink()

        source = seed_cached_ratio(
            config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
        )

        lines = self._seed_lines(caplog)
        assert source is None
        assert len(lines) == 1
        assert "outcome=missing_snapshot" in lines[0]
        assert "stored_messages=3" in lines[0]
        assert "incoming_messages=3" in lines[0]
        assert "cached_ratio=0.00" in lines[0]
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_missing_sidecar_is_reported(self, tmp_path, caplog):
        caplog.set_level(logging.INFO, logger=self.LOGGER)
        config = _write_snapshot(tmp_path, with_sidecar=False)

        source = seed_cached_ratio(
            config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
        )

        lines = self._seed_lines(caplog)
        assert source is None
        assert len(lines) == 1
        assert "outcome=missing_sidecar" in lines[0]
        assert "stored_messages=0" in lines[0]
        assert "incoming_messages=3" in lines[0]
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_expired_sidecar_is_reported_with_its_age(self, tmp_path, caplog):
        caplog.set_level(logging.INFO, logger=self.LOGGER)
        now = datetime.now(UTC)
        config = _write_snapshot(
            tmp_path, messages=_messages(3), saved_at=now - timedelta(days=3)
        )

        source = seed_cached_ratio(
            config["server"],
            {"messages": _messages()},
            MODEL,
            SESSION,
            100_000,
            now=now,
        )

        lines = self._seed_lines(caplog)
        assert source is None
        assert len(lines) == 1
        assert "outcome=expired" in lines[0]
        assert f"age_s={3 * 86400}" in lines[0]
        assert "stored_messages=3" in lines[0]
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_model_mismatch_is_reported(self, tmp_path, caplog):
        caplog.set_level(logging.INFO, logger=self.LOGGER)
        config = _write_snapshot(tmp_path, model="SomeOtherModel")

        source = seed_cached_ratio(
            config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
        )

        lines = self._seed_lines(caplog)
        assert source is None
        assert len(lines) == 1
        assert "outcome=model_mismatch" in lines[0]
        assert f"model={MODEL}" in lines[0]
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_prefix_mismatch_is_reported_and_supersedes_the_debug_line(
        self, tmp_path, caplog
    ):
        caplog.set_level(logging.DEBUG, logger=self.LOGGER)
        config = _write_snapshot(
            tmp_path, messages=_messages(3, system="original system prompt")
        )

        source = seed_cached_ratio(
            config["server"],
            {"messages": _messages(3, system="a completely different system prompt")},
            MODEL,
            SESSION,
            100_000,
        )

        lines = self._seed_lines(caplog)
        assert source is None
        assert len(lines) == 1
        assert "outcome=prefix_mismatch" in lines[0]
        assert "stored_messages=3" in lines[0]
        assert _get_cached_ratio(MODEL, SESSION) == 0.0
        # No duplicated DEBUG/INFO pair for the same event.
        assert not [m for m in caplog.messages if "slot_ratio_sidecar skipped" in m]

    def test_empty_ratio_is_reported(self, tmp_path, caplog):
        caplog.set_level(logging.INFO, logger=self.LOGGER)
        config = _write_snapshot(tmp_path, messages=_messages(3), cached_tokens=0)

        source = seed_cached_ratio(
            config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
        )

        lines = self._seed_lines(caplog)
        assert source is None
        assert len(lines) == 1
        assert "outcome=empty_ratio" in lines[0]
        assert "cached_ratio=0.00" in lines[0]
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_session_without_snapshot_stays_silent(self, tmp_path, caplog):
        """The common case must not flood the log (AC3)."""
        caplog.set_level(logging.INFO, logger=self.LOGGER)
        config = _write_snapshot(tmp_path, session_id="another-session")

        source = seed_cached_ratio(
            config["server"], {"messages": _messages()}, MODEL, SESSION, 100_000
        )

        assert source is None
        assert self._seed_lines(caplog) == []
        assert _get_cached_ratio(MODEL, SESSION) == 0.0

    def test_no_slot_persistence_configured_stays_silent(self, caplog):
        caplog.set_level(logging.INFO, logger=self.LOGGER)

        assert (
            seed_cached_ratio({}, {"messages": _messages()}, MODEL, SESSION, 100_000)
            is None
        )
        assert self._seed_lines(caplog) == []


# ---------------------------------------------------------------------------
# LP-0MVK0E80C009HUQC — snapshot <-> sidecar lifecycle coupling
#
# The diagnosis (LP-0MVK0E8C40035FG3) proved the seed path never reached its
# guard: over 4,488 decisions, `missing_sidecar` (75.8 %) and `missing_snapshot`
# (24.2 %) accounted for 100 % of outcomes and every guard outcome was exactly
# 0. The guard cannot be blamed for a pairing defect, so these tests pin the
# *writer-side* lifecycle: an eviction save gains a sidecar, a request save
# without a measured usage block gains one too, a retired snapshot takes its
# sidecar with it, and retention prunes orphan sidecars in endpoint
# subdirectories as well as the legacy root.
# ---------------------------------------------------------------------------


class _AsyncNullLock:
    """Minimal async context manager for stub locks."""

    async def __aenter__(self):
        return None

    async def __aexit__(self, *_exc):
        return False


def _eviction_srv(current_model: str = MODEL):
    srv = MagicMock()
    srv.current_model = current_model
    srv.logger = MagicMock()
    srv.session_manager = MagicMock()
    srv.session_manager.invalidate = AsyncMock()
    srv.local_dispatch_records = {}
    srv.local_dispatch_records_lock = _AsyncNullLock()
    return srv


class TestEvictionSnapshotPairing:
    """AC1 — an eviction-saved snapshot must be seedable.

    ``save_evicted_session_snapshot()`` used to write only the ``.bin``: 98
    successful eviction saves across 32 sessions were structurally unseedable
    (17 of the 31 ``missing_sidecar`` sessions overlap them).
    """

    ENDPOINT = "http://localhost:8080"

    def _slot_paths(self, tmp_path):
        slot_root = tmp_path / "slot-cache"
        slot_root.mkdir(parents=True, exist_ok=True)
        return (
            str(_slot_filename_for_session(SESSION, slot_root)),
            {"session_slot_save_path": str(slot_root)},
        )

    def _evict(
        self, monkeypatch, tmp_path, *, snapshot_written: bool = True, server_overrides: dict | None = None
    ):
        """Run one eviction save with the slot-save call stubbed out."""
        import asyncio

        from proxy import session as session_mod

        filename, server = self._slot_paths(tmp_path)
        if server_overrides:
            server.update(server_overrides)

        async def _fake_save(
            _port, _slot, target, _timeout, model=None, endpoint=None, source=None, session_id=None
        ):
            # llama-server contract: it accepts only a bare filename and writes
            # it under its own --slot-save-path (the cache root).
            on_disk = Path(server["session_slot_save_path"]) / Path(target).name
            if snapshot_written:
                on_disk.parent.mkdir(parents=True, exist_ok=True)
                on_disk.write_bytes(b"KV-SNAPSHOT")
            return snapshot_written

        monkeypatch.setattr(session_mod, "_save_slot_snapshot", _fake_save)
        monkeypatch.setattr(session_mod, "_srv", _eviction_srv)

        report = asyncio.run(
            session_mod.save_evicted_session_snapshot(
                SESSION,
                server,
                endpoint=self.ENDPOINT,
                plan=(0, filename, 3.0),
            )
        )
        return report, filename, server

    def test_eviction_save_writes_the_recorded_prefix_sidecar(
        self, tmp_path, monkeypatch
    ):
        messages = _messages(4)
        record_prompt_prefix(MODEL, SESSION, 90_000, messages)

        report, filename, _server = self._evict(monkeypatch, tmp_path)

        assert report["saved"] is True
        meta = read_slot_ratio_sidecar(filename)
        assert meta is not None
        assert meta["cached_tokens"] == 90_000
        assert meta["messages"] == message_fingerprints(messages)

    def test_resumed_request_seeds_from_an_eviction_saved_snapshot(
        self, tmp_path, monkeypatch, caplog
    ):
        caplog.set_level(logging.INFO, logger="llama-proxy.provider")
        messages = _messages(4)
        record_prompt_prefix(MODEL, SESSION, 90_000, messages)
        report, _filename, server = self._evict(monkeypatch, tmp_path)
        assert report["saved"] is True

        # The client comes back: the conversation extends the saved prefix.
        resumed = list(messages) + [
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next"},
        ]
        source = seed_cached_ratio(
            server,
            {"messages": resumed},
            MODEL,
            SESSION,
            100_000,
            endpoint=self.ENDPOINT,
        )

        assert source == "restored"
        assert _get_cached_ratio_source(MODEL, SESSION) == "restored"
        # The token arithmetic alone gives min(1.0, 90_000/100_000) * 0.9 = 0.81,
        # but the snapshot holds 4 of the resumed 6 messages, so the credit is
        # bounded by its coverage (LP-0MXN6C33G006WO59): a restored KV that stops
        # at message 4 cannot serve 81 % of a 6-message prompt.
        assert _get_cached_ratio(MODEL, SESSION) == pytest.approx(4 / 6)
        assert _get_cached_ratio(MODEL, SESSION) < 0.9 * DEFAULT_SAFETY_MARGIN
        seed_lines = [m for m in caplog.messages if m.startswith("slot_ratio_seed ")]
        assert len(seed_lines) == 1
        assert "outcome=found" in seed_lines[0]
        assert [m for m in caplog.messages if m.startswith("slot_ratio_restored ")]

    def test_no_recorded_prefix_writes_no_sidecar(self, tmp_path, monkeypatch):
        """Documented rule: never invent a token count on the eviction path.

        The snapshot is still saved (the KV is worth retaining for a restore),
        but without a recorded prefix there is no honest sidecar, so the pair
        stays unpaired until the session's next measured turn (the router path)
        writes a paired snapshot.
        """
        report, filename, _server = self._evict(monkeypatch, tmp_path)

        assert report["saved"] is True
        assert read_slot_ratio_sidecar(filename) is None

    def test_no_recorded_prefix_logs_sidecar_write_skipped(
        self, tmp_path, monkeypatch, caplog
    ):
        """AC4: the unpaired eviction save is observable at INFO.

        The eviction path has no request body, so without a recorded prefix
        there is no honest sidecar source. The snapshot is still saved (the KV
        is worth retaining for a restore) but the skipped pairing logs one
        INFO ``slot_sidecar_write_skipped … pairing=no_sidecar_source`` line —
        behaviour-neutral (the landed LP-0MVVI8TEU006KTOZ decision) and
        attributable from logs.
        """
        import logging

        caplog.set_level(logging.INFO, logger="llama-proxy.session")
        report, filename, _server = self._evict(monkeypatch, tmp_path)

        assert report["saved"] is True
        assert read_slot_ratio_sidecar(filename) is None
        skip_lines = [
            m for m in caplog.messages if m.startswith("slot_sidecar_write_skipped ")
        ]
        assert len(skip_lines) == 1
        assert "reason=no_trustworthy_count" in skip_lines[0]
        assert "source=eviction" in skip_lines[0]
        assert "pairing=no_sidecar_source" in skip_lines[0]
        assert f"session={SESSION[:8]}" in skip_lines[0]
        assert "slot=0" in skip_lines[0]
        assert f"model={MODEL}" in skip_lines[0]

    def test_failed_save_writes_no_sidecar(self, tmp_path, monkeypatch):
        messages = _messages()
        record_prompt_prefix(MODEL, SESSION, 90_000, messages)

        report, filename, _server = self._evict(
            monkeypatch, tmp_path, snapshot_written=False
        )

        assert report["saved"] is False
        assert read_slot_ratio_sidecar(filename) is None

    def test_sidecar_failure_never_fails_the_save(self, tmp_path, monkeypatch):
        """Fail-open: pairing is best effort and must not break an eviction."""
        messages = _messages()
        record_prompt_prefix(MODEL, SESSION, 90_000, messages)

        def _boom(*_args, **_kwargs):
            raise RuntimeError("sidecar write exploded")

        monkeypatch.setattr(
            "proxy.slot_cache_ratio.write_slot_ratio_sidecar", _boom
        )

        report, _filename, _server = self._evict(monkeypatch, tmp_path)

        assert report["saved"] is True
        assert report["reason"] == "eviction"

    def test_eviction_sidecar_lands_beside_the_snapshot(self, tmp_path, monkeypatch):
        """The paired sidecar is same-directory, so retire/seed find it.

        ``write_slot_ratio_sidecar`` appends ``.ratio.json`` to the snapshot
        filename (``slot_<session>.bin`` → ``slot_<session>.bin.ratio.json``),
        never a different directory. A path-alignment defect would split the
        pair and make every eviction save structurally unseedable again
        (LP-0MVVI8TEU006KTOZ).
        """
        messages = _messages(4)
        record_prompt_prefix(MODEL, SESSION, 90_000, messages)

        report, filename, _server = self._evict(monkeypatch, tmp_path)

        assert report["saved"] is True
        paired = sidecar_path(filename)
        assert paired.exists()
        assert paired.parent == Path(filename).parent
        assert paired.name == Path(filename).name + ".ratio.json"

    def test_eviction_sidecar_pins_the_pre_change_writer_shape(
        self, tmp_path, monkeypatch
    ):
        """Rollback key ``false`` must reproduce this payload byte-for-byte.

        The current eviction writer is the pre-change reference: it stores the
        session's recorded measured prefix verbatim in both token fields (never
        a synthesised count) and fingerprints the same messages. The planned
        ``local_residency_sidecar_full_coverage_enabled`` key, when set to
        ``false``, must restore exactly this shape, so the test drives the save
        with the key already ``false``. That keeps it green on today's code
        (which ignores the unknown key) and pins the rollback contract the
        implementation must honour.
        """
        messages = _messages(4)
        record_prompt_prefix(MODEL, SESSION, 90_000, messages)

        report, filename, _server = self._evict(
            monkeypatch,
            tmp_path,
            server_overrides={
                "local_residency_sidecar_full_coverage_enabled": False,
            },
        )

        assert report["saved"] is True
        payload = json.loads(sidecar_path(filename).read_text(encoding="utf-8"))
        assert set(payload) == {
            "version",
            "session_id",
            "model",
            "cached_tokens",
            "prompt_tokens",
            "messages",
            "saved_at",
        }
        assert payload["version"] == 1
        assert payload["session_id"] == SESSION
        assert payload["model"] == MODEL
        # Never an invented count: the recorded measurement is stored verbatim.
        assert payload["cached_tokens"] == payload["prompt_tokens"] == 90_000
        assert payload["messages"] == message_fingerprints(messages)
        # ``saved_at`` is a real ISO-8601 timestamp, not a placeholder.
        parsed = datetime.fromisoformat(payload["saved_at"])
        assert parsed.tzinfo is not None

    def test_eviction_paired_sidecar_is_retired_with_the_snapshot(
        self, tmp_path, monkeypatch
    ):
        """A writer-paired pair is retired as one unit.

        The eviction writer puts ``.bin`` and ``.bin.ratio.json`` in the cache
        root; the invalidation path must unlink both together (AC3 of
        LP-0MVK0E80C009HUQC). This drives the real pairing path rather than
        pre-seeding the sidecar, so a mismatch between the writer's directory
        and the retire path's candidate list shows up here.
        """
        import asyncio

        from proxy import session as session_mod

        messages = _messages(4)
        record_prompt_prefix(MODEL, SESSION, 90_000, messages)
        report, filename, server = self._evict(monkeypatch, tmp_path)
        assert report["saved"] is True
        paired = sidecar_path(filename)
        assert Path(filename).exists()
        assert paired.exists()

        srv = _eviction_srv()
        srv.config = {"server": dict(server)}
        monkeypatch.setattr(session_mod, "_srv", lambda: srv)

        asyncio.run(
            session_mod._invalidate_session_and_slot(
                SESSION, "history_mismatch", filename
            )
        )

        assert not Path(filename).exists()
        assert not paired.exists()


class TestSidecarFullCoverage:
    """LP-0MXB3EIRL00627QL — pair every save that has a measured prompt.

    The divergence ceiling caps the *routing credit* at the reusable tokens a
    measurement proved; after a full re-prefill that is often zero. The saved
    snapshot still holds the whole measured prompt, so an eviction save must
    pair it from the uncapped measurement rather than skip it as
    ``missing_sidecar``. The rollback key restores the pre-change skip.
    """

    ENDPOINT = "http://localhost:8080"

    def _slot_paths(self, tmp_path):
        slot_root = tmp_path / "slot-cache"
        slot_root.mkdir(parents=True, exist_ok=True)
        return (
            str(_slot_filename_for_session(SESSION, slot_root)),
            {"session_slot_save_path": str(slot_root)},
        )

    def _evict(self, monkeypatch, tmp_path, *, server_overrides=None):
        import asyncio

        from proxy import session as session_mod

        filename, server = self._slot_paths(tmp_path)
        if server_overrides:
            server.update(server_overrides)

        async def _fake_save(
            _port, _slot, target, _timeout, model=None, endpoint=None, source=None, session_id=None
        ):
            on_disk = Path(server["session_slot_save_path"]) / Path(target).name
            on_disk.parent.mkdir(parents=True, exist_ok=True)
            on_disk.write_bytes(b"KV-SNAPSHOT")
            return True

        monkeypatch.setattr(session_mod, "_save_slot_snapshot", _fake_save)
        monkeypatch.setattr(session_mod, "_srv", _eviction_srv)
        report = asyncio.run(
            session_mod.save_evicted_session_snapshot(
                SESSION,
                server,
                endpoint=self.ENDPOINT,
                plan=(0, filename, 3.0),
            )
        )
        return report, filename, server

    def _zero_the_routing_prefix(self, messages):
        """Make the divergence ceiling correct the routing prefix to zero."""
        record_measured_divergence(MODEL, SESSION, 90_000, 0, {})
        record_prompt_prefix(MODEL, SESSION, 90_000, messages)
        assert get_recorded_prompt_prefix(MODEL, SESSION) is None

    def _router_save(
        self, tmp_path, monkeypatch, messages, *, server_config
    ):
        import asyncio

        import proxy.router as router

        config = _write_snapshot(tmp_path, messages=messages, with_sidecar=False)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )

        async def _fake_save(*_args, **_kwargs):
            return True

        monkeypatch.setattr(router, "_save_slot_snapshot", _fake_save, raising=False)
        monkeypatch.setattr(
            router, "_detect_restore_signal_from_llama_log", lambda *a, **k: False
        )
        response = MagicMock()
        response.content = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
        ).encode("utf-8")
        response.headers = {}
        srv = MagicMock(
            current_model=MODEL,
            logger=MagicMock(),
            config={"server": dict(server_config)},
            session_manager=MagicMock(
                set_restore_confirmed=AsyncMock(),
                get=AsyncMock(return_value=None),
                update_messages=AsyncMock(),
                append_messages=AsyncMock(),
            ),
        )
        asyncio.run(
            router._update_session_and_slot(
                srv,
                SESSION,
                {"messages": messages},
                False,
                [],
                len(messages),
                response,
                llama_port=8080,
                slot_id=0,
                slot_filename=filename,
                slot_timeout=3.0,
                slot_model_payload=MODEL,
                slot_enabled=True,
                upstream_status=200,
            )
        )
        return filename, config

    def test_divergence_corrected_eviction_pairs_the_measured_prompt(
        self, tmp_path, monkeypatch
    ):
        """A zeroed routing credit must not strand a fully resident snapshot.

        This fails on the pre-change writer: the routing prefix is absent, so
        ``_eviction_sidecar_source`` returned ``None`` and the save logged
        ``no_trustworthy_count`` even though llama-server had measured the
        whole prompt into the slot.
        """
        messages = _messages(4)
        self._zero_the_routing_prefix(messages)
        assert get_sidecar_prefix_measurement(MODEL, SESSION) == (
            90_000,
            message_fingerprints(messages),
        )

        report, filename, server = self._evict(monkeypatch, tmp_path)

        assert report["saved"] is True
        meta = read_slot_ratio_sidecar(filename)
        assert meta is not None
        assert meta["cached_tokens"] == 90_000
        assert meta["messages"] == message_fingerprints(messages)
        # The saved pair is seedable: the round trip the item exists for.
        assert (
            seed_cached_ratio(
                server, {"messages": messages}, MODEL, SESSION, 100_000
            )
            == "restored"
        )

    def test_rollback_key_false_restores_the_pre_change_skip(
        self, tmp_path, monkeypatch, caplog
    ):
        caplog.set_level(logging.INFO, logger="llama-proxy.session")
        messages = _messages(4)
        self._zero_the_routing_prefix(messages)

        report, filename, _server = self._evict(
            monkeypatch,
            tmp_path,
            server_overrides={
                "local_residency_sidecar_full_coverage_enabled": False,
            },
        )

        assert report["saved"] is True
        assert read_slot_ratio_sidecar(filename) is None
        skips = [
            m for m in caplog.messages if m.startswith("slot_sidecar_write_skipped ")
        ]
        assert len(skips) == 1
        assert "reason=no_trustworthy_count" in skips[0]
        assert "source=eviction" in skips[0]

    def test_no_measurement_at_all_still_skips(self, tmp_path, monkeypatch):
        """Never invent: with no measured prompt the snapshot stays unpaired."""
        report, filename, _server = self._evict(monkeypatch, tmp_path)

        assert report["saved"] is True
        assert read_slot_ratio_sidecar(filename) is None

    def test_record_prompt_prefix_keeps_the_uncapped_measurement(self):
        messages = _messages(4)
        record_measured_divergence(MODEL, SESSION, 90_000, 1_000, {})
        record_prompt_prefix(MODEL, SESSION, 90_000, messages)

        # Routing credit is capped at the proven-reusable tokens ...
        assert _last_prompt_prefix[(MODEL, SESSION)][0] == 1_000
        # ... while the sidecar measurement keeps the measured prompt size.
        assert get_sidecar_prefix_measurement(MODEL, SESSION) == (
            90_000,
            message_fingerprints(messages),
        )

    def test_sidecar_cached_tokens_uses_the_measurement_not_the_estimate(self):
        messages = _messages(4)
        self._zero_the_routing_prefix(messages)

        assert sidecar_cached_tokens(MODEL, SESSION, messages) == 90_000
        # Rollback: the pre-change estimate fallback returns.
        estimate = sidecar_cached_tokens(
            MODEL,
            SESSION,
            messages,
            server_config={
                "local_residency_sidecar_full_coverage_enabled": False,
            },
        )
        assert 0 < estimate < 90_000

    def test_router_no_usage_pairs_from_the_measured_prompt(
        self, tmp_path, monkeypatch
    ):
        """A router save with no usage block pairs from the measured prompt.

        The capture path records llama-server's measured ``n_tokens`` (see
        ``record_sidecar_prefix_measurement``); with the usage block absent
        the router writer must use that measurement, not the lower estimate.
        """
        messages = _messages(4)
        record_sidecar_prefix_measurement(MODEL, SESSION, 90_000, messages)

        filename, _config = self._router_save(
            tmp_path, monkeypatch, messages, server_config={}
        )

        meta = read_slot_ratio_sidecar(filename)
        assert meta is not None
        assert meta["cached_tokens"] == 90_000
        assert meta["messages"] == message_fingerprints(messages)

    def test_router_no_usage_rollback_uses_the_estimate_again(
        self, tmp_path, monkeypatch
    ):
        messages = _messages(4)
        record_sidecar_prefix_measurement(MODEL, SESSION, 90_000, messages)

        filename, _config = self._router_save(
            tmp_path,
            monkeypatch,
            messages,
            server_config={
                "local_residency_sidecar_full_coverage_enabled": False,
            },
        )

        meta = read_slot_ratio_sidecar(filename)
        assert meta is not None
        # Pre-change behaviour: the token estimate, not the measurement.
        assert 0 < meta["cached_tokens"] < 90_000

    def test_full_coverage_enabled_defaults_on_and_reads_rollback_values(self):
        assert full_coverage_enabled(None) is True
        assert full_coverage_enabled({}) is True
        assert (
            full_coverage_enabled(
                {"local_residency_sidecar_full_coverage_enabled": True}
            )
            is True
        )
        for value in (False, 0, "false", "0", "off", "no", "OFF"):
            assert (
                full_coverage_enabled(
                    {"local_residency_sidecar_full_coverage_enabled": value}
                )
                is False
            )
        # A missing/malformed value keeps the default (a typo never disables).
        for value in ("", "typo", None, "true", "1", "on"):
            assert (
                full_coverage_enabled(
                    {"local_residency_sidecar_full_coverage_enabled": value}
                )
                is True
            )


class TestUnmeasuredUsageRequestSave:
    """AC2 — a request save without a usage block must still be seedable.

    The request-path sidecar write used to be gated on
    ``_measured_prompt_tokens > 0``, so a snapshot saved from a response with
    no extractable usage block got no sidecar at all.
    """

    def _response_without_usage(self):
        body = {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
        response = MagicMock()
        response.content = json.dumps(body).encode("utf-8")
        response.headers = {}
        return response

    def _save(self, tmp_path, monkeypatch, messages):
        import asyncio

        import proxy.router as router

        config = _write_snapshot(tmp_path, messages=messages, with_sidecar=False)
        filename = _slot_filename_for_session(
            SESSION, config["server"]["session_slot_save_path"]
        )

        async def _fake_save(*_args, **_kwargs):
            return True

        monkeypatch.setattr(router, "_save_slot_snapshot", _fake_save, raising=False)
        monkeypatch.setattr(
            router, "_detect_restore_signal_from_llama_log", lambda *a, **k: False
        )

        response = self._response_without_usage()
        assert "usage" not in json.loads(response.content)

        asyncio.run(
            router._update_session_and_slot(
                MagicMock(
                    current_model=MODEL,
                    logger=MagicMock(),
                    session_manager=MagicMock(
                        set_restore_confirmed=AsyncMock(),
                        get=AsyncMock(return_value=None),
                        update_messages=AsyncMock(),
                        append_messages=AsyncMock(),
                    ),
                ),
                SESSION,
                {"messages": messages},
                False,
                [],
                len(messages),
                response,
                llama_port=8080,
                slot_id=0,
                slot_filename=filename,
                slot_timeout=3.0,
                slot_model_payload=MODEL,
                slot_enabled=True,
                upstream_status=200,
            )
        )
        return filename, config

    def test_pairs_with_the_recorded_prefix_when_usage_was_not_measured(
        self, tmp_path, monkeypatch
    ):
        messages = _messages(4)
        record_prompt_prefix(MODEL, SESSION, 90_000, messages)

        filename, config = self._save(tmp_path, monkeypatch, messages)

        meta = read_slot_ratio_sidecar(filename)
        assert meta is not None
        assert meta["cached_tokens"] == 90_000
        assert meta["messages"] == message_fingerprints(messages)
        assert (
            seed_cached_ratio(
                config["server"], {"messages": messages}, MODEL, SESSION, 100_000
            )
            == "restored"
        )
        assert _get_cached_ratio(MODEL, SESSION) == pytest.approx(
            0.9 * DEFAULT_SAFETY_MARGIN
        )

    def test_falls_back_to_the_prompt_estimate_without_a_record(
        self, tmp_path, monkeypatch
    ):
        """A first-turn save has no measurement at all: use the router estimate.

        The estimator counts the message text with the same tokenizer the
        routing decision uses, so seeding with that count as the estimate has
        to reproduce the full safety margin — proof the recorded count really
        describes the saved prompt rather than an invented number.
        """
        messages = _messages(4)

        filename, config = self._save(tmp_path, monkeypatch, messages)

        meta = read_slot_ratio_sidecar(filename)
        assert meta is not None
        assert meta["cached_tokens"] > 0
        assert meta["messages"] == message_fingerprints(messages)

        source = seed_cached_ratio(
            config["server"],
            {"messages": messages},
            MODEL,
            SESSION,
            meta["cached_tokens"],
        )
        assert source == "restored"
        assert _get_cached_ratio(MODEL, SESSION) == pytest.approx(
            DEFAULT_SAFETY_MARGIN
        )

    def test_no_trustworthy_token_count_writes_no_sidecar(
        self, tmp_path, monkeypatch
    ):
        filename, _config = self._save(tmp_path, monkeypatch, [])

        assert read_slot_ratio_sidecar(filename) is None


class TestSnapshotDirectoryAlignment:
    """LP-0MVVI8TEU006KTOZ — snapshot, sidecar and restore share one directory.

    llama-server's slot endpoint accepts only a bare filename
    (``fs_validate_filename(..., allow_subdirs=False)``) and writes it under
    its own ``--slot-save-path``. ``_build_slot_context`` appended
    ``{host}-{port}/`` for an endpoint, so the snapshot landed in the cache
    root while the sidecar write, the restore existence pre-check and the seed
    lookup all pointed at the endpoint subdirectory: every request for a
    session with a snapshot logged ``missing_sidecar`` and no restore was ever
    attempted. Measured over the >=24 h post-fix window (2026-10-29T12:58:32Z
    to 2026-10-30T12:58:32Z): 605 ``missing_sidecar`` seeds, 0 ``found``, 0
    restored dispatches.
    """

    ENDPOINT = "http://localhost:8080"

    def _config(self, tmp_path):
        slot_root = tmp_path / "slot-cache"
        slot_root.mkdir(parents=True, exist_ok=True)
        return {
            "session_slot_save_path": str(slot_root),
            "session_slot_pool_size": 2,
        }

    def test_slot_context_uses_the_llama_server_save_directory(self, tmp_path):
        from proxy.session import _build_slot_context, _slot_owners

        _slot_owners.clear()
        config = self._config(tmp_path)
        slot, filename, _timeout = _build_slot_context(
            config,
            SESSION,
            {"messages": _messages()},
            endpoint=self.ENDPOINT,
        )

        assert slot is not None
        assert Path(filename).parent == Path(config["session_slot_save_path"])
        assert Path(filename).name == f"slot_{SESSION}.bin"

    def test_router_save_is_seedable_where_llama_server_wrote_it(
        self, tmp_path, monkeypatch, caplog
    ):
        """End-to-end: save via the router, then seed from the same snapshot.

        The stubbed save reproduces llama-server's real contract (bare filename
        under its ``--slot-save-path``) rather than writing at the proxy-side
        path, which is exactly what the earlier tests masked.
        """
        import asyncio

        import proxy.router as router
        from proxy.session import _build_slot_context, _slot_owners

        caplog.set_level(logging.INFO, logger="llama-proxy.provider")
        _slot_owners.clear()
        config = self._config(tmp_path)
        messages = _messages(4)
        slot, filename, timeout = _build_slot_context(
            config, SESSION, {"messages": messages}, endpoint=self.ENDPOINT
        )
        assert slot is not None
        written: list[Path] = []

        async def _fake_save(
            _port, _slot, target, _timeout, model=None, endpoint=None, source=None, session_id=None
        ):
            on_disk = Path(config["session_slot_save_path"]) / Path(target).name
            on_disk.write_bytes(b"KV-SNAPSHOT")
            written.append(on_disk)
            return True

        monkeypatch.setattr(router, "_save_slot_snapshot", _fake_save, raising=False)
        monkeypatch.setattr(
            router, "_detect_restore_signal_from_llama_log", lambda *a, **k: False
        )

        response = MagicMock()
        response.content = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
        ).encode("utf-8")
        response.headers = {}

        asyncio.run(
            router._update_session_and_slot(
                MagicMock(
                    current_model=MODEL,
                    logger=MagicMock(),
                    session_manager=MagicMock(
                        set_restore_confirmed=AsyncMock(),
                        get=AsyncMock(return_value=None),
                        update_messages=AsyncMock(),
                        append_messages=AsyncMock(),
                    ),
                ),
                SESSION,
                {"messages": messages},
                False,
                [],
                len(messages),
                response,
                llama_port=8080,
                slot_id=slot,
                slot_filename=filename,
                slot_timeout=timeout,
                slot_model_payload=MODEL,
                slot_enabled=True,
                upstream_status=200,
                endpoint=self.ENDPOINT,
            )
        )

        assert written == [Path(filename)]
        # AC6 (LP-0MVVX6RAR002QAUT): the restore existence pre-check looks at
        # exactly this path — it must find the snapshot after the save, so the
        # round trip proves no ``missing_sidecar``/short-circuit either way.
        assert Path(filename).exists()
        assert sidecar_path(filename).exists()
        assert sidecar_path(filename).parent == Path(filename).parent
        assert (
            seed_cached_ratio(
                config,
                {"messages": messages},
                MODEL,
                SESSION,
                100_000,
                endpoint=self.ENDPOINT,
            )
            == "restored"
        )
        assert any(
            m.startswith("slot_ratio_seed outcome=found") for m in caplog.messages
        )


class TestSnapshotRetirementCoupling:
    """AC3 — a snapshot is never retired without its sidecar (and vice versa)."""

    ENDPOINT = "http://localhost:8080"

    @pytest.fixture(autouse=True)
    def _slot_root(self, tmp_path):
        """The slot-cache root the stubbed server config advertises."""
        self.slot_root = tmp_path / "slot-cache"

    def _invalidate(self, monkeypatch, session_id: str, slot_filename: str | None):
        import asyncio

        from proxy import session as session_mod

        srv = _eviction_srv()
        srv.config = {
            "server": {"session_slot_save_path": str(self.slot_root)}
        }
        monkeypatch.setattr(session_mod, "_srv", lambda: srv)

        asyncio.run(
            session_mod._invalidate_session_and_slot(
                session_id, "history_mismatch", slot_filename
            )
        )

    def test_retires_the_snapshot_and_sidecar_without_a_filename(
        self, tmp_path, monkeypatch
    ):
        """The router's history-mismatch path passes no filename on some paths."""
        _write_snapshot(tmp_path, endpoint=self.ENDPOINT)
        filename = _slot_filename_for_session(
            SESSION, tmp_path / "slot-cache" / "localhost-8080"
        )
        assert Path(filename).exists()
        assert sidecar_path(filename).exists()

        self._invalidate(monkeypatch, SESSION, None)

        assert not Path(filename).exists()
        assert not sidecar_path(filename).exists()

    def test_retires_the_legacy_root_layout_too(self, tmp_path, monkeypatch):
        _write_snapshot(tmp_path)  # legacy root, no endpoint subdirectory
        filename = _slot_filename_for_session(
            SESSION, tmp_path / "slot-cache"
        )

        self._invalidate(monkeypatch, SESSION, None)

        assert not Path(filename).exists()
        assert not sidecar_path(filename).exists()

    def test_retires_an_orphan_sidecar_with_no_snapshot(self, tmp_path, monkeypatch):
        """The ``missing_snapshot`` mode: sidecar on disk, snapshot already gone."""
        _write_snapshot(tmp_path, endpoint=self.ENDPOINT)
        filename = _slot_filename_for_session(
            SESSION, tmp_path / "slot-cache" / "localhost-8080"
        )
        Path(filename).unlink()
        assert sidecar_path(filename).exists()

        self._invalidate(monkeypatch, SESSION, None)

        assert not sidecar_path(filename).exists()

    def test_explicit_filename_is_still_retired_with_its_sidecar(
        self, tmp_path, monkeypatch
    ):
        _write_snapshot(tmp_path)
        filename = _slot_filename_for_session(SESSION, tmp_path / "slot-cache")

        self._invalidate(monkeypatch, SESSION, filename)

        assert not Path(filename).exists()
        assert not sidecar_path(filename).exists()


class TestCleanupScriptRetention:
    """AC3 — retention recurses into endpoint subdirectories and prunes orphans."""

    def _run(self, cache: Path, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                "bash",
                str(CLEANUP_SCRIPT),
                "--path",
                str(cache),
                "--max-age-days",
                "7",
                "--max-size-gb",
                "100",
                *extra,
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    @staticmethod
    def _make(cache: Path, relative: str, *, age_days: int) -> Path:
        path = cache / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"KV-SNAPSHOT")
        stamp = (datetime.now(UTC) - timedelta(days=age_days)).strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
        subprocess.run(["touch", "-d", stamp, str(path)], check=True)
        sidecar = Path(str(path) + ".ratio.json")
        sidecar.write_text("{}", encoding="utf-8")
        subprocess.run(["touch", "-d", stamp, str(sidecar)], check=True)
        return path

    def test_endpoint_subdirectories_are_retained_by_age(self, tmp_path):
        cache = tmp_path / "slot-cache"
        old = self._make(cache, "localhost-8080/slot_old.bin", age_days=10)
        recent = self._make(cache, "localhost-8080/slot_recent.bin", age_days=1)

        result = self._run(cache)

        assert result.returncode == 0, result.stderr
        assert not old.exists()
        assert not Path(str(old) + ".ratio.json").exists()
        assert recent.exists()
        assert Path(str(recent) + ".ratio.json").exists()

    @staticmethod
    def _make_orphan(cache: Path, relative: str, *, age_days: int) -> Path:
        """A sidecar with no matching snapshot, mtime ``age_days`` ago."""
        path = cache / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        stamp = (datetime.now(UTC) - timedelta(days=age_days)).strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
        subprocess.run(["touch", "-d", stamp, str(path)], check=True)
        return path

    def test_orphan_sidecars_are_pruned_with_no_snapshots_present(self, tmp_path):
        """The observed 139-orphan/0-snapshot state must not be a no-op.

        The orphans are aged beyond ``--min-age-days`` so this still pins the
        orphan sweep itself rather than the recent-orphan guard.
        """
        cache = tmp_path / "slot-cache"
        root_orphan = self._make_orphan(
            cache, "slot_gone.bin.ratio.json", age_days=10
        )
        nested_orphan = self._make_orphan(
            cache, "localhost-8080/slot_gone_too.bin.ratio.json", age_days=10
        )

        result = self._run(cache)

        assert result.returncode == 0, result.stderr
        assert not root_orphan.exists()
        assert not nested_orphan.exists()

    def test_stale_orphan_sidecar_is_deleted(self, tmp_path):
        """An orphan older than ``--min-age-days`` is still pruned."""
        cache = tmp_path / "slot-cache"
        orphan = self._make_orphan(cache, "slot_stale.bin.ratio.json", age_days=3)

        result = self._run(cache)

        assert result.returncode == 0, result.stderr
        assert not orphan.exists()
        assert "Deleted orphan sidecar" in result.stdout
        assert "orphan sidecar(s) kept" not in result.stdout

    def test_recent_orphan_sidecar_is_kept_and_reported(self, tmp_path):
        """LP-0MVUJBFRL005VDNA: ``--min-age-days`` protects fresh orphans.

        A sidecar written moments ago may belong to a save in flight, or to a
        save that failed between writing the sidecar and the snapshot, so it
        must survive one cleanup cycle instead of being swept while its
        snapshot is transiently absent.
        """
        cache = tmp_path / "slot-cache"
        orphan = self._make_orphan(
            cache, "localhost-8080/slot_fresh.bin.ratio.json", age_days=0
        )

        result = self._run(cache)

        assert result.returncode == 0, result.stderr
        assert orphan.exists()
        assert "Deleted orphan sidecar" not in result.stdout
        assert (
            "SUMMARY: 1 orphan sidecar(s) kept (newer than --min-age-days)"
            in result.stdout
        )

    def test_min_age_days_zero_deletes_recent_orphans(self, tmp_path):
        """``--min-age-days 0`` disables the guard, as it does for the size rule."""
        cache = tmp_path / "slot-cache"
        orphan = self._make_orphan(cache, "slot_fresh.bin.ratio.json", age_days=0)

        result = self._run(cache, "--min-age-days", "0")

        assert result.returncode == 0, result.stderr
        assert not orphan.exists()
        assert "Deleted orphan sidecar" in result.stdout

    def test_dry_run_reports_both_orphan_categories_and_deletes_nothing(
        self, tmp_path
    ):
        """A dry run reports the deletable and the kept-recent orphan."""
        cache = tmp_path / "slot-cache"
        stale = self._make_orphan(cache, "slot_stale.bin.ratio.json", age_days=3)
        fresh = self._make_orphan(
            cache, "localhost-8080/slot_fresh.bin.ratio.json", age_days=0
        )

        result = self._run(cache, "--dry-run")

        assert result.returncode == 0, result.stderr
        assert stale.exists()
        assert fresh.exists()
        assert "Would delete orphan sidecar" in result.stdout
        assert (
            "DRY-RUN SUMMARY: 1 orphan sidecar(s) would be pruned" in result.stdout
        )
        assert (
            "DRY-RUN SUMMARY: 1 orphan sidecar(s) kept (newer than --min-age-days)"
            in result.stdout
        )

    def test_paired_sidecar_survives_retention(self, tmp_path):
        cache = tmp_path / "slot-cache"
        kept = self._make(cache, "slot_kept.bin", age_days=1)

        result = self._run(cache)

        assert result.returncode == 0, result.stderr
        assert kept.exists()
        assert Path(str(kept) + ".ratio.json").exists()

    def test_dry_run_keeps_orphans_and_snapshots(self, tmp_path):
        cache = tmp_path / "slot-cache"
        old = self._make(cache, "localhost-8080/slot_old.bin", age_days=10)
        orphan = cache / "slot_orphan.bin.ratio.json"
        orphan.write_text("{}", encoding="utf-8")

        result = self._run(cache, "--dry-run")

        assert result.returncode == 0, result.stderr
        assert old.exists()
        assert Path(str(old) + ".ratio.json").exists()
        assert orphan.exists()
        assert "Would delete" in result.stdout
