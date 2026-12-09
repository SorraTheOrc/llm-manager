"""
Tests for proxy-side local summarizer bound to the chat preset
(LP-0MXFC29HM0015GO8 removed the dedicated small model).

Verifies the production Summarizer callable backed by the local
llama-server: system-prompt wrapping, config-driven sizing,
fail-open on errors, and timeout handling.
"""
from unittest.mock import MagicMock, patch

import pytest
from proxy.provider import _SUMMARIZATION_PROMPT, _SUMMARIZER_SYSTEM_PROMPT


def _mock_success_response(content: str = "SUMMARY TEXT", status: int = 200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    return resp


def _make_config(**overrides):
    cfg = {
        "server": {
            "local_model_ctx_size": 262144,
            "session_slot_pool_size": 3,
            "compaction_trigger_ratio": 0.70,
            "summarizer_model": {"type": "local", "llama_model": "Qwen3"},
            "summarizer_ctx_size": 8192,
            "summarizer_max_tokens": 512,
        }
    }
    cfg["server"].update(overrides)
    # Handle nested summarizer_model overrides
    if "summarizer_model" in overrides:
        cfg["server"]["summarizer_model"] = overrides["summarizer_model"]
    return cfg


class TestBuildLocalSummarizer:
    def test_returns_callable(self):
        from proxy.compaction_summarizer import build_local_summarizer

        s = build_local_summarizer({}, llama_port=8080)
        assert callable(s)

    def test_empty_middle_returns_empty_without_http(self):
        from proxy.compaction_summarizer import build_local_summarizer

        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            s = build_local_summarizer({}, llama_port=8080)
            assert s([]) == ""
            mock_cls.assert_not_called()

    def test_calls_llama_server_with_correct_payload(self):
        from proxy.compaction_summarizer import build_local_summarizer

        cfg = _make_config()
        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.return_value = _mock_success_response("hello summary")

            s = build_local_summarizer(cfg, llama_port=8080)
            result = s([{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}])

            assert result == "hello summary"
            # Verify URL
            args, kwargs = mock_client.post.call_args
            assert "http://localhost:8080/v1/chat/completions" in args[0]
            body = kwargs.get("json") or args[1] if len(args) > 1 else kwargs.get("json")
            # Body checks
            assert body["model"] == "Qwen3"
            assert body["max_tokens"] == 512
            assert body["stream"] is False
            # System prompt present (Pi role + guard rails only)
            msgs = body["messages"]
            assert msgs[0]["role"] == "system"
            assert msgs[0]["content"] == _SUMMARIZER_SYSTEM_PROMPT
            # User message: transcript serialised inside <conversation> tags,
            # then the structured format template appended (Pi's split)
            user_msg = next(m for m in msgs if m.get("role") == "user")
            user_content = user_msg["content"]
            assert user_content.startswith("<conversation>\n")
            assert "user: hello" in user_content
            assert "assistant: world" in user_content
            assert "\n</conversation>\n\n" in user_content
            assert _SUMMARIZATION_PROMPT in user_content

    def test_uses_config_values_for_model_and_max_tokens(self):
        from proxy.compaction_summarizer import build_local_summarizer

        cfg = {
            "server": {
                "summarizer_model": {"type": "local", "llama_model": "Qwen3-Next"},
                "summarizer_max_tokens": 256,
            }
        }
        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.return_value = _mock_success_response("x")

            s = build_local_summarizer(cfg, llama_port=9090)
            s([{"role": "user", "content": "hi"}])
            body = mock_client.post.call_args[1].get("json") or mock_client.post.call_args[0][1]
            assert body["model"] == "Qwen3-Next"
            assert body["max_tokens"] == 256
            assert "http://localhost:9090/" in mock_client.post.call_args[0][0]

    def test_fail_open_on_connect_error(self):
        import httpx
        from proxy.compaction_summarizer import build_local_summarizer

        with (
            patch("proxy.compaction_summarizer.httpx.Client") as mock_cls,
            patch("proxy.compaction_summarizer.time.sleep"),
        ):
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.side_effect = httpx.ConnectError("refused")

            s = build_local_summarizer({}, llama_port=8080, timeout_seconds=2)
            # Must not raise, must return empty string after retries exhausted
            assert s([{"role": "user", "content": "hi"}]) == ""

    def test_fail_open_on_timeout(self):
        import httpx
        from proxy.compaction_summarizer import build_local_summarizer

        with (
            patch("proxy.compaction_summarizer.httpx.Client") as mock_cls,
            patch("proxy.compaction_summarizer.time.sleep"),
        ):
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.side_effect = httpx.ReadTimeout("timeout")

            s = build_local_summarizer({}, llama_port=8080)
            assert s([{"role": "user", "content": "hi"}]) == ""

    def test_fail_open_on_non_200(self):
        from proxy.compaction_summarizer import build_local_summarizer

        with (
            patch("proxy.compaction_summarizer.httpx.Client") as mock_cls,
            patch("proxy.compaction_summarizer.time.sleep"),
        ):
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            resp = MagicMock()
            resp.status_code = 500
            resp.text = "internal error"
            mock_client.post.return_value = resp

            s = build_local_summarizer({}, llama_port=8080)
            # 500 is transient — retried (default 2) then fail-open
            assert s([{"role": "user", "content": "hi"}]) == ""

    def test_fail_open_on_malformed_response(self):
        from proxy.compaction_summarizer import build_local_summarizer

        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"choices": []}  # no message
            mock_client.post.return_value = resp

            s = build_local_summarizer({}, llama_port=8080)
            assert s([{"role": "user", "content": "hi"}]) == ""

    def test_multimodal_content_handling(self):
        from proxy.compaction_summarizer import build_local_summarizer

        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.return_value = _mock_success_response("ok")

            s = build_local_summarizer({}, llama_port=8080)
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello multimodal"},
                        {"type": "image_url", "image_url": {"url": "http://x"}},
                    ],
                }
            ]
            assert s(msgs) == "ok"
            body = mock_client.post.call_args[1].get("json") or mock_client.post.call_args[0][1]
            user_text = " ".join(m.get("content", "") for m in body["messages"] if m.get("role") == "user")
            assert "hello multimodal" in user_text

    def test_timeout_is_passed_to_client(self):
        from proxy.compaction_summarizer import build_local_summarizer

        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.return_value = _mock_success_response("ok")

            s = build_local_summarizer({}, llama_port=8080, timeout_seconds=7)
            s([{"role": "user", "content": "hi"}])
            # Client constructed with timeout
            assert mock_cls.called
            _, kwargs = mock_cls.call_args
            timeout_arg = kwargs.get("timeout")
            assert timeout_arg is not None

    def test_build_local_summarizer_accepts_timeout_param(self):
        """build_local_summarizer uses the passed timeout_seconds param."""
        import httpx
        from proxy.compaction_summarizer import build_local_summarizer

        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.return_value = _mock_success_response("ok")

            # Call with explicit 600s timeout (the value router_helpers uses)
            s = build_local_summarizer({}, llama_port=8080, timeout_seconds=600)
            s([{"role": "user", "content": "hi"}])

            # Check httpx.Client was called with timeout=600
            call_args = mock_cls.call_args
            timeout_arg = call_args.kwargs.get("timeout") if hasattr(call_args, "kwargs") else None
            if timeout_arg is None:
                timeout_arg = call_args.args[0] if call_args.args else None
            assert timeout_arg is not None, "timeout was not passed to httpx.Client"
            # httpx.Timeout wraps the value; extract it
            if hasattr(timeout_arg, "connect"):
                assert timeout_arg.connect == 600.0
            elif hasattr(timeout_arg, "read"):
                assert timeout_arg.read == 600.0
            else:
                assert float(timeout_arg) == 600.0

    def test_default_timeout_is_600s_for_slot_contention(self):
        """build_local_summarizer defaults to a 600 s HTTP timeout.

        This is the production path: on a 1-slot backend a long generating
        request can hold the local slot for many minutes (observed max
        dispatch_first_byte_ms was 713 s; sessions blocked 17-18 min before
        the 900 s upstream timeout). The summarizer must wait for the slot
        to free rather than timing out at 30 s and forcing
        remote_with_guidance. See LP-0MU1RXEY10075TUU.
        """
        from proxy.compaction_summarizer import build_local_summarizer

        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.return_value = _mock_success_response("ok")

            # No explicit timeout_seconds → resolves the config default (600)
            s = build_local_summarizer({}, llama_port=8080)
            s([{"role": "user", "content": "hi"}])

            call_args = mock_cls.call_args
            timeout_arg = call_args.kwargs.get("timeout") if hasattr(call_args, "kwargs") else None
            if timeout_arg is None:
                timeout_arg = call_args.args[0] if call_args.args else None
            assert timeout_arg is not None, "timeout was not passed to httpx.Client"
            if hasattr(timeout_arg, "connect"):
                assert timeout_arg.connect == 600.0
            elif hasattr(timeout_arg, "read"):
                assert timeout_arg.read == 600.0
            else:
                assert float(timeout_arg) == 600.0

    def test_config_timeout_override(self):
        """Explicit config value overrides the 600 s default."""
        from proxy.compaction_summarizer import build_local_summarizer

        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.return_value = _mock_success_response("ok")

            cfg = {"server": {"compaction_summarizer_timeout": 120}}
            s = build_local_summarizer(cfg, llama_port=8080)
            s([{"role": "user", "content": "hi"}])

            call_args = mock_cls.call_args
            timeout_arg = call_args.kwargs.get("timeout") if hasattr(call_args, "kwargs") else None
            if timeout_arg is None:
                timeout_arg = call_args.args[0] if call_args.args else None
            if hasattr(timeout_arg, "connect"):
                assert timeout_arg.connect == 120.0
            elif hasattr(timeout_arg, "read"):
                assert timeout_arg.read == 120.0
            else:
                assert float(timeout_arg) == 120.0

    def test_integration_with_plan_session_compaction(self):
        """Summarizer integrates with the pure compaction planner."""
        from proxy.compaction import plan_session_compaction
        from proxy.compaction_summarizer import build_local_summarizer

        def fast_config():
            return {
                "server": {
                    "local_model_ctx_size": 262144,
                    "session_slot_pool_size": 3,
                    "compaction_trigger_ratio": 0.70,
                }
            }

        # Build a session large enough to trigger compaction
        msgs = [{"role": "system", "content": "SYS"}]
        msgs.append({"role": "user", "content": "FIRST"})
        msgs.append({"role": "assistant", "content": "FIRST_REPLY"})
        for i in range(60):
            msgs.append({"role": "user", "content": f"q{i}"})
            msgs.append({"role": "assistant", "content": f"a{i}"})

        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.return_value = _mock_success_response("INJECTED SUMMARY")

            summarizer = build_local_summarizer(fast_config(), llama_port=8080)

            # Use a generous estimator so trigger fires
            def big_estimator(m):
                return 1000 * len(m)

            result = plan_session_compaction(
                msgs, fast_config(), "fast",
                summarizer=summarizer,
                estimate_tokens=big_estimator,
            )
            assert result["action"] == "compact"
            assert result["summary_text"] == "INJECTED SUMMARY"
            # Summary marker present in compacted messages
            assert any(
                "The conversation history before this point was compacted" in str(m.get("content", ""))
                for m in result["messages"]
            )


class TestCompactionDoesNotBlockEventLoop:
    """LP-0MU1RXEY10075TUU: summarizer slot-wait must not freeze the loop.

    On a 1-slot backend the summarizer can block for many minutes waiting
    for the generating request to release the local slot. Before this fix
    the blocking httpx call ran directly inside ``_handle_session`` (an
    async function), so a long wait froze the whole event loop — including
    the stream of the request whose slot was being waited on. The
    evaluation now runs via ``asyncio.to_thread``.
    """

    @pytest.mark.asyncio
    async def test_handle_session_keeps_loop_responsive_during_slot_wait(self):
        """A slow compaction evaluation does not stall other coroutines."""
        import asyncio
        import time
        from unittest.mock import AsyncMock, MagicMock, patch

        from proxy.router_helpers import _handle_session

        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "FIRST"},
            {"role": "assistant", "content": "FR"},
        ]
        srv = MagicMock()
        srv.config = {
            "server": {
                "local_model_ctx_size": 262144,
                "session_slot_pool_size": 1,
                "compaction_trigger_ratio": 0.70,
            }
        }
        srv.logger = MagicMock()
        mock_session = MagicMock(session_id="sess-block", message_count=len(msgs))
        mock_session.messages = list(msgs)
        srv.session_manager = MagicMock()
        srv.session_manager.get_or_create = AsyncMock(return_value=(mock_session, True))
        srv.session_manager.update_messages = AsyncMock(return_value=True)

        # Simulate the summarizer blocking on the busy slot for 300 ms.
        # A flag marks the window during which the slot-wait is happening;
        # the heartbeat must keep ticking inside that window to prove the
        # event loop was not frozen by the blocking HTTP call.
        wait_started = False

        def slow_compaction(*a, **kw):
            nonlocal wait_started
            wait_started = True
            time.sleep(0.3)
            return {
                "action": "noop",
                "applied": False,
                "dry_run": True,
                "messages": msgs,
                "reason": "below_trigger",
            }

        heartbeats = 0

        async def heartbeat():
            nonlocal heartbeats
            while True:
                await asyncio.sleep(0.02)
                if wait_started:
                    heartbeats += 1

        with (
            patch("proxy.router_helpers._evaluate_session_compaction", side_effect=slow_compaction),
            patch("proxy.compaction_summarizer.build_local_summarizer"),
        ):
            hb = asyncio.create_task(heartbeat())
            await _handle_session(
                srv,
                {"model": "Qwen3", "messages": list(msgs)},
                srv.config["server"],
                {"x-session-id": "sess-block"},
            )
            hb.cancel()

        # Only ticks that occurred DURING the 300 ms slot-wait count. With
        # the evaluation offloaded via asyncio.to_thread the loop runs
        # freely (>= 10 ticks at 20 ms); a synchronous call would freeze it
        # and yield zero ticks inside the window.
        assert heartbeats >= 4, (
            f"event loop was blocked during compaction slot-wait "
            f"(heartbeats={heartbeats})"
        )


class TestLocalSummarizerThinkingDisabled:
    """Local summarizer thinking is disabled via chat_template_kwargs (LP-0MU58PBRD004OV1I)."""

    def _body(self, cfg):
        from proxy.compaction_summarizer import build_local_summarizer

        with patch("proxy.compaction_summarizer.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.return_value = _mock_success_response("hi")
            s = build_local_summarizer(cfg, llama_port=8080)
            s([{"role": "user", "content": "hello"}])
            _, kwargs = mock_client.post.call_args
            return kwargs.get("json")

    def test_default_disables_thinking(self):
        body = self._body(_make_config())
        assert body["chat_template_kwargs"] == {"enable_thinking": False}

    def test_override_false_omits_thinking_flag(self):
        body = self._body(_make_config(summarizer_disable_thinking=False))
        assert "chat_template_kwargs" not in body


class TestTimeoutDiagnosticContext:
    """AC2: Timeout errors logged with diagnostic context.

    When a summarizer call times out, the warning log includes:
    - model name
    - payload token count (estimated)
    - current slot saturation (available/total)
    - retry attempt number
    """

    def test_timeout_diagnostic_includes_model_name(self):
        from proxy.compaction_summarizer import _timeout_diagnostic

        diag = _timeout_diagnostic("Qwen3-8B", 1500, 0, 1, 1, 3)
        assert "model=Qwen3-8B" in diag

    def test_timeout_diagnostic_includes_token_estimate(self):
        from proxy.compaction_summarizer import _timeout_diagnostic

        diag = _timeout_diagnostic("Qwen3-8B", 1500, 0, 1, 1, 3)
        assert "tokens~1500" in diag

    def test_timeout_diagnostic_includes_slot_saturation(self):
        from proxy.compaction_summarizer import _timeout_diagnostic

        diag = _timeout_diagnostic("Qwen3-8B", 1500, 0, 1, 1, 3)
        assert "slots=0/1" in diag

    def test_timeout_diagnostic_includes_attempt_count(self):
        from proxy.compaction_summarizer import _timeout_diagnostic

        diag = _timeout_diagnostic("Qwen3-8B", 1500, 0, 1, 2, 3)
        assert "attempt=2/3" in diag

    def test_slot_capacity_sync_returns_zero_on_failure(self, monkeypatch):
        from types import SimpleNamespace

        import httpx

        from proxy import compaction_summarizer as summarizer
        from proxy import router_helpers as rh

        monkeypatch.setattr(rh, "_discover_local_child_port", lambda *a, **k: None)
        monkeypatch.setattr(rh, "_child_port_cache", {})
        monkeypatch.setattr(rh, "_child_port_cache_at", {})
        monkeypatch.setattr(rh, "_child_port_miss_cache", {})
        monkeypatch.setattr(rh, "_last_child_port_fallback_warn_ts", 0.0)

        seen: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(500)

        real_client = httpx.Client

        def _factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(_handler)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(summarizer.httpx, "Client", _factory)
        srv = SimpleNamespace(
            config={"server": {"llama_server_port": 19999}},
            current_model="Qwen3",
            llama_process=SimpleNamespace(pid=41395),
            log_dir=__import__("pathlib").Path("/nonexistent"),
            logger=SimpleNamespace(warning=lambda *a, **k: None),
        )

        avail, total = summarizer._probe_slot_capacity_sync(
            19999, model_name="Qwen3", srv=srv
        )
        assert avail == 0
        assert total == 0
        # The failed probe still carried ?model= — it is never model-less.
        assert seen and all("model=Qwen3" in url for url in seen)

    def test_estimate_payload_tokens_produces_positive_int(self):
        from proxy.compaction_summarizer import _estimate_payload_tokens

        tokens = _estimate_payload_tokens(
            "hello world", "system prompt", "format template", None,
        )
        assert isinstance(tokens, int)
        assert tokens > 0

    def test_estimate_payload_tokens_includes_previous_summary(self):
        from proxy.compaction_summarizer import _estimate_payload_tokens

        with_prev = _estimate_payload_tokens(
            "hello", "sys", "fmt", "prev summary",
        )
        without = _estimate_payload_tokens(
            "hello", "sys", "fmt", None,
        )
        assert with_prev > without  # previous summary adds tokens

    def test_timeout_logs_include_diagnostic_on_exhausted_retries(self, caplog):
        """Verify the exhausted-retries timeout log includes model, tokens, slots."""
        import httpx
        from proxy.compaction_summarizer import build_local_summarizer

        cfg = {"server": {
            "compaction_summarizer_timeout": 600,
            "summarizer_retries": 0,
        }}
        with (
            patch("proxy.compaction_summarizer.httpx.Client") as mock_cls,
            patch("proxy.compaction_summarizer.time.sleep"),
        ):
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.side_effect = httpx.ReadTimeout("timeout")

            s = build_local_summarizer(cfg, llama_port=8080)
            result = s([{"role": "user", "content": "test message content here"}])

            assert result == ""

        # Find the timeout warning log
        timeout_warnings = [
            rec for rec in caplog.records
            if "local summarizer call failed after" in rec.message
        ]
        assert len(timeout_warnings) >= 1, (
            "Expected a timeout warning with diagnostic context"
        )
        last_warning = timeout_warnings[-1]
        msg = last_warning.message
        assert "model=" in msg
        assert "tokens~" in msg
        assert "slots=" in msg
        assert "attempt=" in msg

    def test_timeout_logs_include_diagnostic_on_retry(self, caplog):
        """Verify the per-retry timeout log includes diagnostic context."""
        import httpx
        from proxy.compaction_summarizer import build_local_summarizer

        cfg = {"server": {
            "compaction_summarizer_timeout": 600,
            "summarizer_retries": 2,
            "summarizer_retry_delay_seconds": 0,
        }}
        with (
            patch("proxy.compaction_summarizer.httpx.Client") as mock_cls,
            patch("proxy.compaction_summarizer.time.sleep"),
        ):
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.side_effect = httpx.ReadTimeout("timeout")

            s = build_local_summarizer(cfg, llama_port=8080)
            result = s([{"role": "user", "content": "test"}])

            assert result == ""

        transport_warnings = [
            rec for rec in caplog.records
            if "local summarizer transport error" in rec.message
        ]
        assert len(transport_warnings) >= 1
        msg = transport_warnings[0].message
        assert "model=" in msg
        assert "tokens~" in msg
        assert "slots=" in msg
        assert "attempt=" in msg

    def test_fail_open_still_returns_empty_summary(self, caplog):
        """AC3: No regression in fail-open — still returns EmptySummary."""
        import httpx
        from proxy.compaction_summarizer import EmptySummary, build_local_summarizer

        cfg = {"server": {"compaction_summarizer_timeout": 600}}
        with (
            patch("proxy.compaction_summarizer.httpx.Client") as mock_cls,
            patch("proxy.compaction_summarizer.time.sleep"),
        ):
            mock_client = MagicMock()
            mock_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.side_effect = httpx.ReadTimeout("timeout")

            s = build_local_summarizer(cfg, llama_port=8080)
            result = s([{"role": "user", "content": "test"}])

            assert result == ""
            assert isinstance(result, EmptySummary)
            assert result.kind == "timeout"
