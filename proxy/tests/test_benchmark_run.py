"""
Unit tests for the benchmark runner (proxy/benchmarks/run_benchmark.py).

These tests validate the core logic of the benchmark CLI: request generation,
result recording, JSON output format, and argument parsing. They do not require
a running llama-server.
"""

import json
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_CHAT_REQUEST = {
    "model": "Qwen",
    "messages": [
        {"role": "user", "content": "Hello, what is 2+2?"}
    ],
    "max_tokens": 50,
}

SAMPLE_BENCHMARK_RESULT = {
    "config": {
        "run_type": "baseline",
        "model": "Qwen",
        "prompts": ["Hello, what is 2+2?"],
        "num_requests": 1,
        "quantization": "Q5_K_M",
        "ctx_size": 65000,
    },
    "requests": [
        {
            "request_index": 0,
            "prompt": "Hello, what is 2+2?",
            "status": "completed",
            "total_duration_seconds": 1.234,
            "prompt_tokens": 12,
            "completion_tokens": 24,
            "tokens_per_second": 19.45,
            "time_to_first_token_seconds": 0.123,
            "error": None,
        }
    ],
    "summary": {
        "total_requests": 1,
        "completed": 1,
        "errors": 0,
        "avg_total_duration_seconds": 1.234,
        "avg_tokens_per_second": 19.45,
        "avg_time_to_first_token_seconds": 0.123,
        "total_prompt_tokens": 12,
        "total_completion_tokens": 24,
    },
}

SAMPLE_BENCHMARK_RESULT_CANDIDATE = {
    "config": {
        "run_type": "candidate",
        "model": "Qwen",
        "prompts": ["Hello, what is 2+2?"],
        "num_requests": 1,
        "quantization": "Q4_K_M",
        "ctx_size": 65000,
    },
    "requests": [
        {
            "request_index": 0,
            "prompt": "Hello, what is 2+2?",
            "status": "completed",
            "total_duration_seconds": 1.100,
            "prompt_tokens": 12,
            "completion_tokens": 28,
            "tokens_per_second": 25.45,
            "time_to_first_token_seconds": 0.100,
            "error": None,
        }
    ],
    "summary": {
        "total_requests": 1,
        "completed": 1,
        "errors": 0,
        "avg_total_duration_seconds": 1.100,
        "avg_tokens_per_second": 25.45,
        "avg_time_to_first_token_seconds": 0.100,
        "total_prompt_tokens": 12,
        "total_completion_tokens": 28,
    },
}


@pytest.fixture
def temp_results_dir():
    """Create a temporary directory for benchmark output files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


# ---------------------------------------------------------------------------
# JSON schema / format tests
# ---------------------------------------------------------------------------


class TestBenchmarkResultFormat:
    """Verify that benchmark result JSON follows the expected schema."""

    def test_result_has_required_top_level_keys(self):
        """A benchmark result must contain config, requests, and summary."""
        assert "config" in SAMPLE_BENCHMARK_RESULT
        assert "requests" in SAMPLE_BENCHMARK_RESULT
        assert "summary" in SAMPLE_BENCHMARK_RESULT

    def test_config_contains_run_type(self):
        """Config must specify run_type (baseline or candidate)."""
        assert SAMPLE_BENCHMARK_RESULT["config"]["run_type"] == "baseline"
        assert SAMPLE_BENCHMARK_RESULT_CANDIDATE["config"]["run_type"] == "candidate"

    def test_request_entry_has_required_fields(self):
        """Each request entry must have the expected timing fields."""
        req = SAMPLE_BENCHMARK_RESULT["requests"][0]
        for field in ("request_index", "prompt", "status", "total_duration_seconds",
                      "prompt_tokens", "completion_tokens", "tokens_per_second",
                      "time_to_first_token_seconds", "error"):
            assert field in req, f"Missing field: {field}"

    def test_summary_has_aggregate_fields(self):
        """Summary must contain aggregate statistics."""
        s = SAMPLE_BENCHMARK_RESULT["summary"]
        for field in ("total_requests", "completed", "errors", "avg_total_duration_seconds",
                      "avg_tokens_per_second", "avg_time_to_first_token_seconds",
                      "total_prompt_tokens", "total_completion_tokens"):
            assert field in s, f"Missing summary field: {field}"


# ---------------------------------------------------------------------------
# JSON file I/O tests
# ---------------------------------------------------------------------------


class TestBenchmarkFileIO:
    """Verify that benchmark results can be written and read as JSON."""

    def test_write_and_read_json(self, temp_results_dir):
        """Writing a benchmark result to JSON and reading it back should preserve data."""
        filepath = temp_results_dir / "baseline.json"
        with open(filepath, "w") as f:
            json.dump(SAMPLE_BENCHMARK_RESULT, f, indent=2)
        assert filepath.exists()

        with open(filepath) as f:
            loaded = json.load(f)
        assert loaded["config"]["run_type"] == "baseline"
        assert len(loaded["requests"]) == 1
        assert loaded["summary"]["avg_tokens_per_second"] == 19.45


# ---------------------------------------------------------------------------
# DEFAULT_PROMPTS constant
# ---------------------------------------------------------------------------


class TestDefaultPrompts:
    """Verify that the default prompts defined by run_benchmark are sensible."""

    def test_default_prompts_importable(self):
        """The DEFAULT_PROMPTS constant should be importable from run_benchmark."""
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")
        assert len(rb.DEFAULT_PROMPTS) > 0
        assert all(isinstance(p, str) for p in rb.DEFAULT_PROMPTS)


def _import_run_benchmark():
    """Try to import run_benchmark from multiple possible paths."""
    import sys
    from pathlib import Path

    # Try with proxy. prefix (works when repo root is on sys.path)
    try:
        from proxy.benchmarks import run_benchmark
        return run_benchmark
    except ImportError:
        pass

    # Without proxy. prefix (works when proxy/ is on sys.path, e.g. via conftest.py)
    try:
        from benchmarks import run_benchmark
        return run_benchmark
    except ImportError:
        pass

    # Try adding repo root to sys.path
    this_dir = Path(__file__).resolve().parent
    proxy_dir = this_dir.parent  # proxy/
    root_dir = proxy_dir.parent  # repo root
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    try:
        from proxy.benchmarks import run_benchmark
        return run_benchmark
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Request parameter construction
# ---------------------------------------------------------------------------


class TestBenchmarkRequestBuilder:
    """Verify that benchmark request construction follows expected patterns."""

    def test_chat_request_structure(self):
        """A single benchmark chat request must have model, messages, and max_tokens."""
        assert "model" in SAMPLE_CHAT_REQUEST
        assert "messages" in SAMPLE_CHAT_REQUEST
        assert "max_tokens" in SAMPLE_CHAT_REQUEST
        assert SAMPLE_CHAT_REQUEST["model"] == "Qwen"
        assert len(SAMPLE_CHAT_REQUEST["messages"]) == 1
        assert SAMPLE_CHAT_REQUEST["messages"][0]["role"] == "user"


# ---------------------------------------------------------------------------
# P95 percentile computation (ctx-size eval F1: LP-0MSC95VTC008GVR7)
# ---------------------------------------------------------------------------


class TestP95:
    """Verify the _p95 helper computes the 95th percentile correctly."""

    def _rb(self):
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")
        return rb

    def test_p95_empty(self):
        rb = self._rb()
        assert rb._p95([]) is None

    def test_p95_single_value(self):
        rb = self._rb()
        assert rb._p95([5.0]) == 5.0

    def test_p95_sorted(self):
        rb = self._rb()
        # 20 values 1..20; 95th percentile rank = ceil(0.95*20) = 19 -> value 19
        assert rb._p95(list(range(1, 21))) == 19.0

    def test_p95_unsorted(self):
        rb = self._rb()
        values = list(range(1, 21))
        import random

        random.Random(42).shuffle(values)
        assert rb._p95(values) == 19.0

    def test_p95_rounds_to_4dp(self):
        rb = self._rb()
        assert rb._p95([0.123456, 0.654321]) == 0.6543

    def test_summary_includes_p95_fields(self, monkeypatch):
        """run_benchmark_async summary must include P95 fields."""
        rb = self._rb()
        import asyncio
        import types

        class FakeAsyncClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        async def fake_send(client, config, prompt, idx):
            return rb.RequestResult(
                request_index=idx,
                prompt=prompt,
                status="completed",
                total_duration_seconds=float(idx + 1),
                prompt_tokens=10,
                completion_tokens=20,
                tokens_per_second=float(100 + idx),
                time_to_first_token_seconds=0.05 + idx * 0.01,
            )

        monkeypatch.setattr(
            rb, "httpx", types.SimpleNamespace(AsyncClient=lambda **kw: FakeAsyncClient())
        )
        monkeypatch.setattr(rb, "send_single_request", fake_send)
        monkeypatch.setattr(rb, "_get_memory_snapshot", lambda: {})

        config = rb.BenchmarkConfig(
            run_type="baseline",
            model="Qwen",
            prompts=["p1"],
            num_requests=3,
            concurrency=1,
            timeout=5.0,
        )
        result = asyncio.run(rb.run_benchmark_async(config))
        s = result["summary"]
        assert "p95_total_duration_seconds" in s
        assert "p95_time_to_first_token_seconds" in s
        assert "p95_tokens_per_second" in s
        # durations are 1,2,3 -> P95 of 3 values = 3.0
        assert s["p95_total_duration_seconds"] == 3.0


# ---------------------------------------------------------------------------
# --dry-run support (ctx-size eval F1: LP-0MSC95VTC008GVR7)
# ---------------------------------------------------------------------------


class TestDryRun:
    """Verify --dry-run validates prompts and writes schema JSON without requests."""

    def test_parse_args_dry_run_default_false(self):
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")
        args = rb.parse_args(["--baseline", "--dry-run"])
        assert args.dry_run is True

    def test_dry_run_writes_schema_json(self, tmp_path):
        """main() with --dry-run writes a JSON file consumable by compare_results."""
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")

        out = tmp_path / "dry_run.json"
        prompts_file = tmp_path / "prompts.json"
        prompts_file.write_text(json.dumps(["short prompt", "x" * 3000]))

        rb.main([
            "--baseline",
            "--dry-run",
            "--prompts", str(prompts_file),
            "--output", str(out),
            "--model", "Qwen",
        ])

        assert out.exists()
        data = json.loads(out.read_text())
        assert data["config"]["run_type"] == "baseline"
        assert data["config"]["dry_run"] is True
        assert data["requests"] == []
        assert data["summary"]["dry_run"] is True
        assert data["summary"]["total_requests"] == 0

    def test_dry_run_records_restart_timestamps(self, tmp_path):
        """--proxy-restart-time/--llama-ready-time are recorded in JSON config
        so measurement windows are reproducible (F2 methodology)."""
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")

        out = tmp_path / "dry_run_ts.json"
        prompts_file = tmp_path / "prompts.json"
        prompts_file.write_text(json.dumps(["short"]))

        rb.main([
            "--baseline",
            "--dry-run",
            "--prompts", str(prompts_file),
            "--output", str(out),
            "--model", "Qwen",
            "--proxy-restart-time", "2026-08-04T02:44:48Z",
            "--llama-ready-time", "2026-08-04T02:45:27Z",
        ])

        data = json.loads(out.read_text())
        assert data["config"]["proxy_restart_time"] == "2026-08-04T02:44:48Z"
        assert data["config"]["llama_ready_time"] == "2026-08-04T02:45:27Z"

    def test_dry_run_accepts_dict_prompts(self, tmp_path):
        """--prompts with a dict (named fixtures) is flattened to a list."""
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")

        out = tmp_path / "dry_run2.json"
        prompts_file = tmp_path / "fixtures.json"
        prompts_file.write_text(json.dumps({"30k": "a" * 9000, "60k": "b" * 18000}))

        rb.main([
            "--baseline",
            "--dry-run",
            "--prompts", str(prompts_file),
            "--output", str(out),
            "--model", "Qwen",
        ])

        data = json.loads(out.read_text())
        assert data["config"]["dry_run"] is True

    def test_parse_models_ini_per_model_ctx_size(self, tmp_path):
        """ctx-size inside a model section (not [global]) is parsed."""
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")

        ini = tmp_path / "models.ini"
        ini.write_text(
            "[global]\n"
            "ngl = 80\n"
            "\n"
            "[Qwen]\n"
            "hf-repo = unsloth/Qwen3.6-35B-A3B-GGUF:Q5_K_M\n"
            "ctx-size = 262144\n"
        )
        models = rb._parse_models_ini(str(ini))
        assert models["Qwen"]["ctx_size"] == 262144
        assert models["Qwen"]["quantization"] == "Q5_K_M"

    def test_dry_run_warns_on_prompt_exceeding_ctx(self, tmp_path, capsys):
        """Dry-run warns when a prompt's estimated tokens exceed ctx_size."""
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")

        out = tmp_path / "dry_run3.json"
        prompts_file = tmp_path / "big.json"
        prompts_file.write_text(json.dumps(["x" * 6000]))  # ~2000 tokens est
        ini = tmp_path / "models.ini"
        ini.write_text("[Qwen]\nhf-repo = a/b:Q5_K_M\nctx-size = 1024\n")

        rb.main([
            "--baseline",
            "--dry-run",
            "--prompts", str(prompts_file),
            "--output", str(out),
            "--model", "Qwen",
            "--config", str(ini),
        ])
        captured = capsys.readouterr()
        assert "exceed ctx_size 1024" in captured.out


# ---------------------------------------------------------------------------
# Inline per-request progress (LP-0MRWU82H5003KV47)
# ---------------------------------------------------------------------------


class TestInlineProgress:
    """run_benchmark_async must report per-request progress via callback."""

    def test_progress_callback_reports_sending_and_completion(self, monkeypatch):
        """Each request triggers a 'sending' event (result=None) before its
        completion event, with 1-based request numbers and correct totals."""
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")

        import asyncio
        import types

        class FakeAsyncClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        async def fake_send(client, config, prompt, idx):
            return rb.RequestResult(
                request_index=idx,
                prompt=prompt,
                status="completed",
                total_duration_seconds=0.1,
                prompt_tokens=10,
                completion_tokens=20,
                tokens_per_second=200.0,
                time_to_first_token_seconds=0.05,
            )

        monkeypatch.setattr(
            rb, "httpx", types.SimpleNamespace(AsyncClient=lambda **kw: FakeAsyncClient())
        )
        monkeypatch.setattr(rb, "send_single_request", fake_send)

        config = rb.BenchmarkConfig(
            run_type="baseline",
            model="Qwen",
            prompts=["p1"],
            num_requests=3,
            concurrency=1,
            timeout=5.0,
        )
        events = []
        result = asyncio.run(
            rb.run_benchmark_async(
                config,
                progress_callback=lambda n, total, res: events.append((n, total, res)),
            )
        )

        sending = [e for e in events if e[2] is None]
        done = [e for e in events if e[2] is not None]
        assert len(sending) == 3
        assert len(done) == 3
        # 1-based request numbers and correct totals
        assert all(e[1] == 3 for e in events)
        assert {e[0] for e in sending} == {1, 2, 3}
        assert {e[0] for e in done} == {1, 2, 3}
        # Each request's 'sending' event must precede its 'done' event.
        for n in (1, 2, 3):
            send_idx = next(i for i, e in enumerate(events) if e[0] == n and e[2] is None)
            done_idx = next(i for i, e in enumerate(events) if e[0] == n and e[2] is not None)
            assert send_idx < done_idx, "request done before sending"

        # Final output unchanged: requests in index order, summary intact
        assert [r["request_index"] for r in result["requests"]] == [0, 1, 2]
        assert result["summary"]["completed"] == 3
        assert result["summary"]["total_requests"] == 3

    def test_no_callback_preserves_prior_behavior(self, monkeypatch):
        """Without a progress callback, results are identical in structure."""
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")

        import asyncio
        import types

        class FakeAsyncClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        async def fake_send(client, config, prompt, idx):
            return rb.RequestResult(
                request_index=idx,
                prompt=prompt,
                status="completed",
                total_duration_seconds=0.1,
                prompt_tokens=10,
                completion_tokens=20,
                tokens_per_second=200.0,
                time_to_first_token_seconds=0.05,
            )

        monkeypatch.setattr(
            rb, "httpx", types.SimpleNamespace(AsyncClient=lambda **kw: FakeAsyncClient())
        )
        monkeypatch.setattr(rb, "send_single_request", fake_send)

        config = rb.BenchmarkConfig(
            run_type="baseline",
            model="Qwen",
            prompts=["p1"],
            num_requests=3,
            concurrency=1,
            timeout=5.0,
        )
        result = asyncio.run(rb.run_benchmark_async(config))
        assert [r["request_index"] for r in result["requests"]] == [0, 1, 2]
        assert result["summary"]["completed"] == 3


class TestSendSingleRequestCompletedPath:
    """Regression: completed-path RequestResult must use the dataclass field
    name ``time_to_first_token_seconds`` (LP-0MSC95VX1009RBDS).

    The old code passed ``time_to_first_token=`` which raised
    ``TypeError: RequestResult.__init__() got an unexpected keyword argument``
    on every completed request, so the F2 baseline sweep recorded all requests
    as errors even when the proxy returned HTTP 200.
    """

    def test_completed_response_builds_result(self, monkeypatch):
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")

        import asyncio
        import types

        class FakeResponse:
            status_code = 200

            def json(self):
                return {
                    "usage": {"prompt_tokens": 38529, "completion_tokens": 8},
                }

        class FakeAsyncClient:
            def __init__(self, **kw):
                self.resp = FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url, json=None, timeout=None):
                return self.resp

        monkeypatch.setattr(
            rb, "httpx", types.SimpleNamespace(AsyncClient=FakeAsyncClient)
        )

        config = rb.BenchmarkConfig(
            run_type="baseline",
            model="plan",
            prompts=["p"],
            num_requests=1,
            concurrency=1,
            timeout=5.0,
        )
        result = asyncio.run(rb.send_single_request(
            FakeAsyncClient(), config, "prompt", 0
        ))
        assert result.status == "completed"
        assert result.prompt_tokens == 38529
        assert result.completion_tokens == 8
        assert result.time_to_first_token_seconds is not None
        d = result.to_dict()
        assert "time_to_first_token_seconds" in d
        assert "error" not in d or d["error"] is None


# ---------------------------------------------------------------------------
# Real first-byte latency via streaming (--stream-ttft)
# ---------------------------------------------------------------------------


class _FakeStreamResponse:
    """Minimal async streaming response carrying SSE ``data:`` lines."""

    def __init__(self, status_code=200, lines=None, body=b""):
        self.status_code = status_code
        self._lines = lines or []
        self._body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def aread(self):
        return self._body

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakeStreamClient:
    """Client that only implements the streaming API (no ``post``)."""

    def __init__(self, response):
        self._response = response
        self.payloads = []

    def stream(self, method, url, json=None, timeout=None, **kwargs):
        self.payloads.append(json)
        return self._response


def _sse(obj) -> str:
    return f"data: {json.dumps(obj)}"


def _config(rb, **overrides):
    kwargs = dict(
        run_type="baseline",
        model="Qwen",
        prompts=["p"],
        num_requests=1,
        concurrency=1,
        timeout=5.0,
    )
    kwargs.update(overrides)
    return rb.BenchmarkConfig(**kwargs)


class TestStreamingTTFT:
    """--stream-ttft measures the real first content byte, not an estimate."""

    def _rb(self):
        rb = _import_run_benchmark()
        if rb is None:
            pytest.skip("run_benchmark module not importable from current sys.path")
        return rb

    def test_stream_request_measures_first_content_delta(self):
        rb = self._rb()
        import asyncio

        lines = [
            _sse({"choices": [{"delta": {"role": "assistant"}}]}),  # role only
            _sse({"choices": [{"delta": {"content": "Hello"}}]}),    # first content
            _sse({"choices": [{"delta": {"content": " world"}}]}),
            _sse({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}),
            "data: [DONE]",
        ]
        client = _FakeStreamClient(_FakeStreamResponse(lines=lines))

        result = asyncio.run(
            rb.send_single_request(client, _config(rb, stream_ttft=True), "prompt", 0)
        )

        # The payload must ask for a stream and for the usage chunk.
        assert client.payloads[0]["stream"] is True
        assert client.payloads[0]["stream_options"] == {"include_usage": True}
        assert result.status == "completed"
        assert result.ttft_mode == "stream"
        assert result.time_to_first_token_seconds is not None
        assert result.time_to_first_token_seconds > 0
        # Exact counts come from the usage chunk (delta counting as fallback).
        assert result.prompt_tokens == 7
        assert result.completion_tokens == 2
        assert result.tokens_per_second > 0
        d = result.to_dict()
        assert d["ttft_mode"] == "stream"
        assert d["time_to_first_token_seconds"] is not None

    def test_stream_ttft_waiting_for_content_not_first_chunk(self):
        """TTFT is not the role chunk: a slow-to-content stream records later."""
        rb = self._rb()
        import asyncio
        import time

        lines = [
            _sse({"choices": [{"delta": {"role": "assistant"}}]}),
            # A deliberate delay before the first content delta.
            "data: {",  # malformed line must be ignored, not crash
            _sse({"choices": [{"delta": {"content": "x"}}]}),
            _sse({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}),
            "data: [DONE]",
        ]

        class SlowResponse(_FakeStreamResponse):
            async def aiter_lines(self):
                for i, line in enumerate(self._lines):
                    if i == 2:
                        time.sleep(0.05)
                    yield line

        client = _FakeStreamClient(SlowResponse(lines=lines))
        result = asyncio.run(
            rb.send_single_request(client, _config(rb, stream_ttft=True), "prompt", 0)
        )
        assert result.status == "completed"
        assert result.time_to_first_token_seconds >= 0.05

    def test_stream_error_status_is_recorded(self):
        rb = self._rb()
        import asyncio

        client = _FakeStreamClient(
            _FakeStreamResponse(status_code=503, body=b"model not loaded")
        )
        result = asyncio.run(
            rb.send_single_request(client, _config(rb, stream_ttft=True), "prompt", 0)
        )
        assert result.status == "error"
        assert "HTTP 503" in result.error
        assert "model not loaded" in result.error

    def test_non_streaming_run_reports_estimated_ttft_source(self, monkeypatch):
        """Without --stream-ttft the summary records ttft_source=estimated."""
        rb = self._rb()
        import asyncio
        import types

        class FakeAsyncClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        async def fake_send(client, config, prompt, idx):
            return rb.RequestResult(
                request_index=idx,
                prompt=prompt,
                status="completed",
                total_duration_seconds=1.0,
                prompt_tokens=10,
                completion_tokens=20,
                tokens_per_second=20.0,
                time_to_first_token_seconds=0.07,
            )

        monkeypatch.setattr(
            rb, "httpx", types.SimpleNamespace(AsyncClient=lambda **kw: FakeAsyncClient())
        )
        monkeypatch.setattr(rb, "send_single_request", fake_send)
        monkeypatch.setattr(rb, "_get_memory_snapshot", lambda: {})

        result = asyncio.run(rb.run_benchmark_async(_config(rb)))
        assert result["summary"]["ttft_source"] == "estimated"
        assert result["config"]["stream_ttft"] is False

    def test_stream_run_reports_stream_ttft_source(self, monkeypatch):
        rb = self._rb()
        import asyncio
        import types

        class FakeAsyncClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        async def fake_send(client, config, prompt, idx):
            return rb.RequestResult(
                request_index=idx,
                prompt=prompt,
                status="completed",
                total_duration_seconds=1.0,
                prompt_tokens=10,
                completion_tokens=20,
                tokens_per_second=20.0,
                time_to_first_token_seconds=0.07,
                ttft_mode="stream",
            )

        monkeypatch.setattr(
            rb, "httpx", types.SimpleNamespace(AsyncClient=lambda **kw: FakeAsyncClient())
        )
        monkeypatch.setattr(rb, "send_single_request", fake_send)
        monkeypatch.setattr(rb, "_get_memory_snapshot", lambda: {})

        result = asyncio.run(
            rb.run_benchmark_async(_config(rb, stream_ttft=True))
        )
        assert result["summary"]["ttft_source"] == "stream"
        assert result["config"]["stream_ttft"] is True

    def test_cli_stream_ttft_flag_parsed_and_recorded(self, tmp_path):
        rb = self._rb()
        args = rb.parse_args(["--baseline", "--stream-ttft"])
        assert args.stream_ttft is True

        # Default stays off so historical baselines keep their semantics.
        assert rb.parse_args(["--baseline"]).stream_ttft is False

        out = tmp_path / "dry.json"
        prompts = tmp_path / "p.json"
        prompts.write_text(json.dumps(["short prompt"]))
        rb.main([
            "--baseline", "--dry-run", "--stream-ttft",
            "--prompts", str(prompts), "--output", str(out),
        ])
        data = json.loads(out.read_text())
        assert data["config"]["stream_ttft"] is True


def test_every_mode_resolves_its_module_in_both_import_shapes(tmp_path):
    """The four measurement modes must import under `-m benchmarks.…` too.

    LP-0MXJB0FI8004E9N8: each mode imported its sibling as
    `from proxy.benchmarks import …`, which raises ModuleNotFoundError when the
    harness is run the documented way (`python3 -m benchmarks.slot_save_restore_benchmark`
    from `proxy/`, where the package root is `benchmarks`). `--dry-run` never
    reaches those imports, so all four modes were broken end to end while their
    own suites were green.

    This test asserts the fallback exists, so a future tidy-up cannot silently
    re-hardcode one spelling.
    """
    benchmark_path = Path(__file__).resolve().parents[1] / "benchmarks" / "slot_save_restore_benchmark.py"
    source = benchmark_path.read_text()

    for module in ("save_cost", "restore_hit", "invalidation", "memory_pressure"):
        assert f"from benchmarks import {module}" in source, module
        assert f"from proxy.benchmarks import {module}" in source, module


def test_every_run_driver_still_exists():
    """A wholesale body replacement once deleted two drivers silently.

    LP-0MXJB0FI8004E9N8: recovering a function by slicing the file between two
    `def` markers removed `run_memory_mode` and `run_invalidation` without any
    test noticing — the suites import the *helper modules*, and `--dry-run`
    returns before the CLI reaches a driver. The failure only appeared when the
    mode was invoked: `NameError: name 'run_invalidation' is not defined`.
    """
    import benchmarks.slot_save_restore_benchmark as harness

    for driver in ("run_save_cost", "run_restore_pairs", "run_invalidation",
                   "run_memory_mode"):
        assert callable(getattr(harness, driver, None)), driver
