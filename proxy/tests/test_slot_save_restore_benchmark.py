"""Offline tests for the slot save/restore measurement harness (LP-0MVKU0RG0002WWF2).

Every behaviour the tracer-bullet slice promises is pinned here, with no GPU,
no live llama-server and no network:

- the module imports and its CLI ``--help`` / ``--dry-run`` work offline;
- fixtures reach their native (tokenizer) target sizes for 38K / 72K / 100K /
  124K, and an unreachable fixture fails **loudly**;
- the save/restore request shape mirrors
  ``proxy/proxy/session.py::_call_slot_endpoint`` (basename payload, POST to
  ``/slots/{id}?action=…``);
- timeout / non-200 / exception outcomes are recorded with their elapsed time
  and are **never retried**;
- a restore is skipped (not issued) when the snapshot file is missing;
- ``cached_tokens = prompt_total - timings.prompt_n`` including the
  zero-prefill (full cache hit) case;
- every attempt row carries the AC4 fields, and results land in
  ``<output-dir>/<run-label>/raw.json`` plus ``report.md``;
- the AC5 guard: the harness pulls no production request-path module into its
  import graph, and no production module imports the harness.

The stubbed HTTP transport is ``httpx.MockTransport``; the stubbed tokenizer is
a 1-token-per-character stand-in so sizing tests stay deterministic and fast.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import types
from pathlib import Path

import httpx
import pytest

try:
    from benchmarks import slot_save_restore_benchmark as m
except ImportError:  # pragma: no cover - depends on the import root
    from proxy.benchmarks import slot_save_restore_benchmark as m


# ---------------------------------------------------------------------------
# Helpers: stub tokenizer + recording transports
# ---------------------------------------------------------------------------


class _StubTokenizer:
    """One token per character — the shape of the harness's numeric fixtures."""

    def __init__(self, cap: int | None = None) -> None:
        self.cap = cap

    def encode(self, text: str) -> types.SimpleNamespace:
        count = len(text) if self.cap is None else min(len(text), self.cap)
        return types.SimpleNamespace(ids=list(range(count)))

    def encode_ids(self, text: str) -> int:
        """The counter the fitting loop takes: a plain ``text -> tokens`` callable."""
        return len(self.encode(text).ids)


def _stub_resolution(cap: int | None = None) -> m.TokenizerResolution:
    return m.TokenizerResolution(name="stub", tokenizer=_StubTokenizer(cap), source="test-stub")


class _Recorder:
    """Transport handler that records requests and replays scripted responses."""

    def __init__(self, handler=None) -> None:
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict] = []
        self._handler = handler or (lambda request: httpx.Response(200, json={}))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(json.loads(request.content or b"{}"))
        return self._handler(request)


def _client(recorder: _Recorder) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(recorder))


def _fixture(band_name: str = "38k", target: int = 38_000) -> m.Fixture:
    return m.Fixture(
        band=m.Band(band_name, target),
        salt="test-salt",
        text="1,2,3,\n" * 10,
        native_tokens=target,
    )


# ---------------------------------------------------------------------------
# AC1: importable, --help and --dry-run work with no live llama-server
# ---------------------------------------------------------------------------


def test_module_is_importable_and_carries_the_sentinel():
    assert m.SLOT_SAVE_RESTORE_BENCHMARK_SENTINEL == "slot-save-restore-benchmark"
    assert callable(m.main)


def test_cli_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        m.main(["--help"])
    assert excinfo.value.code == 0
    assert "--dry-run" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# AC2: exact native fixture sizes for 38K / 72K / 100K / 124K, loud failures
# ---------------------------------------------------------------------------


def test_default_bands_are_the_four_spike_sizes():
    assert [band.target_tokens for band in m.DEFAULT_BANDS] == [38_000, 72_000, 100_000, 124_000]
    assert [band.name for band in m.DEFAULT_BANDS] == ["38k", "72k", "100k", "124k"]


@pytest.mark.parametrize("target", [38_000, 72_000, 100_000, 124_000])
def test_fixture_reaches_its_target_size(target):
    fixture = m.fit_fixture(m.Band(f"{target // 1000}k", target), "salt-a", _StubTokenizer().encode_ids)

    assert fixture.native_tokens >= target, "a fixture must reach its target size, never undershoot it"
    assert fixture.native_tokens - target <= m.SIZE_TOLERANCE_TOKENS
    assert fixture.band.target_tokens == target
    assert fixture.prompt_chars == len(fixture.text)


def test_fixtures_never_share_a_prefix_between_bands_or_runs():
    first = m.fit_fixture(m.Band("38k", 38_000), "salt-a", _StubTokenizer().encode_ids)
    second = m.fit_fixture(m.Band("72k", 72_000), "salt-b", _StubTokenizer().encode_ids)

    assert first.text[:40] != second.text[:40], "salted prompts must defeat the slot prompt cache"


def test_unreachable_fixture_fails_loudly():
    with pytest.raises(m.FixtureSizeError) as excinfo:
        m.fit_fixture(m.Band("124k", 124_000), "salt-a", _StubTokenizer(cap=50_000).encode_ids)

    message = str(excinfo.value)
    assert "124k" in message
    assert "124000" in message.replace(",", "").replace("_", "")


def test_dry_run_reports_native_counts_as_json(monkeypatch, capsys):
    monkeypatch.setattr(m, "resolve_tokenizer", lambda *a, **k: _stub_resolution())

    exit_code = m.main(["--dry-run", "--json", "--salt", "dry"])

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["dry_run"] is True
    assert payload["tokenizer"] == "stub"
    assert [band["band"] for band in payload["bands"]] == ["38k", "72k", "100k", "124k"]
    for band in payload["bands"]:
        assert band["native_tokens"] >= band["target_tokens"]
        assert band["delta_tokens"] == band["native_tokens"] - band["target_tokens"]


def test_dry_run_fails_loudly_when_a_fixture_cannot_reach_its_target(monkeypatch, capsys):
    monkeypatch.setattr(m, "resolve_tokenizer", lambda *a, **k: _stub_resolution(cap=50_000))

    exit_code = m.main(["--dry-run", "--bands", "124k"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "cannot reach" in captured.err
    assert "124k" in captured.err
    assert captured.out == ""


def test_unknown_band_is_a_usage_error():
    with pytest.raises(ValueError):
        m.parse_bands("38k,zzz")


# ---------------------------------------------------------------------------
# Request shape: mirrors proxy/proxy/session.py::_call_slot_endpoint
# ---------------------------------------------------------------------------


def test_slot_request_matches_the_proxy_call_shape():
    recorder = _Recorder(lambda request: httpx.Response(200, json={"n_saved": 4321}))

    row = m.slot_action_row(
        _client(recorder),
        base_url="http://127.0.0.1:8080",
        slot_id=3,
        action="save",
        filename="/tmp/slot-cache/slot_bench.bin",
        timeout_s=12.5,
        model="Qwen",
    )

    assert len(recorder.requests) == 1
    request = recorder.requests[0]
    assert request.method == "POST"
    assert str(request.url) == "http://127.0.0.1:8080/slots/3?action=save"
    # Only the basename is sent: llama-server joins it onto its own cache dir.
    assert recorder.bodies[0] == {"filename": "slot_bench.bin", "model": "Qwen"}
    assert row["outcome"] == m.OUTCOME_OK
    assert row["elapsed_s"] is not None
    assert row["timeout_s"] == 12.5
    assert row["status_code"] == 200
    assert row["server_tokens"] == 4321


def test_slot_request_omits_the_model_key_when_none():
    recorder = _Recorder()
    m.slot_action_row(
        _client(recorder),
        base_url="http://127.0.0.1:8080/",
        slot_id=0,
        action="restore",
        filename="slot_x.bin",
        timeout_s=5.0,
    )

    assert recorder.bodies[0] == {"filename": "slot_x.bin"}
    assert str(recorder.requests[0].url) == "http://127.0.0.1:8080/slots/0?action=restore"


# ---------------------------------------------------------------------------
# Failure recording: timeout / non-200 / exception, never retried
# ---------------------------------------------------------------------------


def test_read_timeout_is_recorded_and_never_retried():
    recorder = _Recorder(lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("read timed out")))

    row = m.slot_action_row(
        _client(recorder),
        base_url="http://127.0.0.1:8080",
        slot_id=1,
        action="save",
        filename="slot_x.bin",
        timeout_s=0.25,
    )

    assert len(recorder.requests) == 1, "a timeout must be recorded, never retried"
    assert row["outcome"] == m.OUTCOME_TIMEOUT
    assert "ReadTimeout" in row["error"]
    assert row["elapsed_s"] is not None
    assert row["timeout_s"] == 0.25
    assert row["status_code"] is None


def test_non_200_is_recorded_as_http_error():
    recorder = _Recorder(lambda request: httpx.Response(500, text="slot busy"))

    row = m.slot_action_row(
        _client(recorder),
        base_url="http://127.0.0.1:8080",
        slot_id=1,
        action="restore",
        filename="slot_x.bin",
        timeout_s=6.0,
    )

    assert len(recorder.requests) == 1
    assert row["outcome"] == m.OUTCOME_HTTP_ERROR
    assert row["status_code"] == 500
    assert "500" in row["error"]
    assert row["prompt_n"] is None


def test_transport_exception_is_recorded_as_exception():
    recorder = _Recorder(lambda request: (_ for _ in ()).throw(httpx.ConnectError("connection refused")))

    row = m.slot_action_row(
        _client(recorder),
        base_url="http://127.0.0.1:8080",
        slot_id=0,
        action="save",
        filename="slot_x.bin",
        timeout_s=6.0,
    )

    assert row["outcome"] == m.OUTCOME_EXCEPTION
    assert "ConnectError" in row["error"]


# ---------------------------------------------------------------------------
# Orchestration: skipped restores, no retries, run continues
# ---------------------------------------------------------------------------


def _slot_handler(snapshot_dir: Path, *, fail_save: bool = False):
    def handler(request: httpx.Request) -> httpx.Response:
        action = request.url.params.get("action")
        if action == "save":
            if fail_save:
                return httpx.Response(500, text="save exploded")
            filename = json.loads(request.content)["filename"]
            (snapshot_dir / filename).write_text("snapshot")
            return httpx.Response(200, json={"n_saved": 1000, "n_written": 4096})
        return httpx.Response(200, json={"n_restored": 1000})

    return handler


def test_restore_is_skipped_when_the_snapshot_file_is_missing(tmp_path):
    recorder = _Recorder(lambda request: httpx.Response(200, json={"n_saved": 1000}))

    rows = m.measure_band(
        _fixture(),
        _client(recorder),
        base_url="http://127.0.0.1:8080",
        slot_id=0,
        model="Qwen",
        timeout_model=m.DEFAULT_TIMEOUT_MODEL,
        snapshot_dir=tmp_path,
        completion_timeout=30.0,
    )

    actions = [row["action"] for row in rows]
    assert actions == ["save", "restore", "completion"]
    assert [row["outcome"] for row in rows] == [m.OUTCOME_OK, m.OUTCOME_SKIPPED, m.OUTCOME_SKIPPED]
    assert rows[1]["error"] == "snapshot_missing"
    assert [str(r.url) for r in recorder.requests] == ["http://127.0.0.1:8080/slots/0?action=save"]


def test_failed_save_skips_restore_and_completion_without_retrying(tmp_path):
    recorder = _Recorder(_slot_handler(tmp_path, fail_save=True))

    rows = m.measure_band(
        _fixture(),
        _client(recorder),
        base_url="http://127.0.0.1:8080",
        slot_id=2,
        model="Qwen",
        timeout_model=m.DEFAULT_TIMEOUT_MODEL,
        snapshot_dir=tmp_path,
        completion_timeout=30.0,
    )

    assert [row["outcome"] for row in rows] == [m.OUTCOME_HTTP_ERROR, m.OUTCOME_SKIPPED, m.OUTCOME_SKIPPED]
    assert rows[1]["error"] == "save_failed:http_error"
    assert len(recorder.requests) == 1, "a failed save must not be retried nor restored"


def test_a_failure_is_recorded_and_the_run_continues(tmp_path):
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        band = json.loads(request.content).get("filename", "")
        action = request.url.params.get("action")
        calls.append((band, action))
        if "band-one" in band:
            return httpx.Response(500, text="nope")
        if action == "save":
            Path(tmp_path / json.loads(request.content)["filename"]).write_text("snapshot")
            return httpx.Response(200, json={"n_saved": 1000})
        if action == "restore":
            return httpx.Response(200, json={"n_restored": 1000})
        return httpx.Response(
            200,
            json={"timings": {"prompt_n": 0, "prompt_ms": 0.0}, "usage": {"prompt_tokens": 38_000}},
        )

    fixtures = [
        m.Fixture(band=m.Band("38k", 38_000), salt="band-one", text="p", native_tokens=38_000),
        m.Fixture(band=m.Band("72k", 72_000), salt="band-two", text="p", native_tokens=72_000),
    ]
    recorder = _Recorder(handler)

    result = m.run_benchmark(
        fixtures=fixtures,
        client=_client(recorder),
        base_url="http://127.0.0.1:8080",
        slot_id=0,
        model="Qwen",
        timeout_model=m.DEFAULT_TIMEOUT_MODEL,
        snapshot_dir=tmp_path,
        run_label="two-band",
    )

    rows = result["rows"]
    assert len(rows) == 6, "both bands must run to completion, failures included"
    assert [row["band"] for row in rows] == ["38k", "38k", "38k", "72k", "72k", "72k"]
    assert rows[0]["outcome"] == m.OUTCOME_HTTP_ERROR
    assert rows[3]["outcome"] == m.OUTCOME_OK
    # Exactly one save per band: no retry turned the failure into a success.
    saves = [call for call in calls if call[1] == "save"]
    assert len(saves) == 2
    assert result["summary"]["bands"][0]["save_outcome"] == m.OUTCOME_HTTP_ERROR
    assert result["summary"]["bands"][1]["save_outcome"] == m.OUTCOME_OK


# ---------------------------------------------------------------------------
# AC4: the attempt-row schema
# ---------------------------------------------------------------------------


def test_every_attempt_row_carries_the_ac4_fields(tmp_path):
    recorder = _Recorder(_slot_handler(tmp_path))

    result = m.run_benchmark(
        fixtures=[_fixture()],
        client=_client(recorder),
        base_url="http://127.0.0.1:8080",
        slot_id=0,
        model="Qwen",
        timeout_model=m.DEFAULT_TIMEOUT_MODEL,
        snapshot_dir=tmp_path,
        run_label="schema",
    )

    required = {
        "outcome",
        "elapsed_s",
        "timeout_s",
        "slot_id",
        "filename",
        "prompt_n",
        "prompt_total",
        "cached_tokens",
        "cached_ratio",
    }
    assert result["rows"]
    for row in result["rows"]:
        assert required <= set(row), f"{row['action']} row is missing {required - set(row)}"
        assert row["filename"]
        assert row["slot_id"] == 0


# ---------------------------------------------------------------------------
# Hit derivation: cached_tokens = prompt_total - timings.prompt_n
# ---------------------------------------------------------------------------


def test_cached_tokens_derivation():
    assert m.derive_cached(40_000, 500) == (39_500, 0.9875)


def test_zero_prefill_is_a_full_cache_hit():
    assert m.derive_cached(40_000, 0) == (40_000, 1.0)


def test_missing_timings_yield_no_hit_signal():
    assert m.derive_cached(40_000, None) == (None, None)
    assert m.derive_cached(None, 500) == (None, None)


def test_completion_reads_llama_cpp_timings_and_pins_the_slot():
    recorder = _Recorder(
        lambda request: httpx.Response(
            200,
            json={
                "timings": {"prompt_n": 1200, "prompt_ms": 900.0, "prompt_per_second": 1333.3},
                "usage": {"prompt_tokens": 38_000},
            },
        )
    )

    row = m.completion_row(
        _client(recorder),
        base_url="http://127.0.0.1:8080",
        prompt="1,2,3,",
        model="Qwen",
        timeout_s=600.0,
        id_slot=1,
        prompt_total_hint=38_000,
    )

    body = recorder.bodies[0]
    assert body["id_slot"] == 1
    assert body["max_tokens"] == 1
    assert body["temperature"] == 0.0
    assert body["cache_prompt"] is True, "a restore hit is only observable with cache reuse enabled"
    assert row["prompt_n"] == 1200
    assert row["prompt_total"] == 38_000
    assert row["prompt_ms"] == 900.0
    assert row["prompt_per_second"] == 1333.3
    assert row["cached_tokens"] == 36_800
    assert row["cached_ratio"] == 0.9684


def test_completion_falls_back_to_the_fixture_token_count():
    recorder = _Recorder(lambda request: httpx.Response(200, json={"timings": {"prompt_n": 100}}))

    row = m.completion_row(
        _client(recorder),
        base_url="http://127.0.0.1:8080",
        prompt="1,2,3,",
        model="Qwen",
        timeout_s=600.0,
        prompt_total_hint=38_000,
    )

    assert row["prompt_total"] == 38_000
    assert row["cached_tokens"] == 37_900


# ---------------------------------------------------------------------------
# Memory mode: /proc/meminfo snapshot and snapshot read-back bandwidth
# ---------------------------------------------------------------------------


def test_meminfo_parses_proc_meminfo_and_is_empty_when_unreadable(monkeypatch):
    monkeypatch.setattr(
        m.Path,
        "read_text",
        lambda self, *a, **k: "MemTotal: 1000 kB\nMemAvailable: 500 kB\n",
    )

    assert m._meminfo() == {"MemTotal": 1000, "MemAvailable": 500}

    def unreadable(self, *a, **k):
        raise OSError("unreadable")

    monkeypatch.setattr(m.Path, "read_text", unreadable)

    assert m._meminfo() == {}


def test_read_bandwidth_measures_snapshot_and_handles_missing(tmp_path):
    path = tmp_path / "snap.bin"
    path.write_bytes(b"x" * 4096)

    read_bytes, elapsed = m._read_bandwidth(path)

    assert read_bytes == 4096
    assert elapsed is not None and elapsed >= 0
    assert m._read_bandwidth(None) == (None, None)
    assert m._read_bandwidth(tmp_path / "missing.bin") == (None, None)


def test_run_memory_mode_reads_meminfo_and_snapshot_bandwidth(tmp_path, monkeypatch):
    recorder = _Recorder(_slot_handler(tmp_path))
    meminfos = iter(
        [
            {"MemAvailable": 8_192, "Cached": 100},
            {"MemAvailable": 8_192, "Cached": 200},
        ]
    )
    calls = []

    def fake_meminfo():
        calls.append("meminfo")
        return next(meminfos)

    monkeypatch.setattr(m, "_meminfo", fake_meminfo)
    bandwidth_paths = []

    def fake_bandwidth(path):
        bandwidth_paths.append(path)
        return len("snapshot"), 0.002

    monkeypatch.setattr(m, "_read_bandwidth", fake_bandwidth)

    result = m.run_memory_mode(
        fixtures=[_fixture()],
        client=_client(recorder),
        snapshot_dir=tmp_path,
        run_label="memtest",
    )

    assert calls == ["meminfo", "meminfo"]
    assert bandwidth_paths == [tmp_path / m.snapshot_filename(_fixture(), 0, "memtest")]
    assert result["snapshots"] == 1
    assert result["budget"]["bytes"] == int(8_192 * 1024 * 0.25)
    assert result["on_disk"]["total_bytes"] == len("snapshot")
    assert result["read_back"]["samples"] == 1


# ---------------------------------------------------------------------------
# Results artifacts: results/<run-label>/raw.json + markdown
# ---------------------------------------------------------------------------


def test_results_are_written_under_the_run_label(tmp_path):
    recorder = _Recorder(_slot_handler(tmp_path))
    fixtures = [_fixture()]

    result = m.run_benchmark(
        fixtures=fixtures,
        client=_client(recorder),
        base_url="http://127.0.0.1:8080",
        slot_id=0,
        model="Qwen",
        timeout_model=m.DEFAULT_TIMEOUT_MODEL,
        snapshot_dir=tmp_path,
        run_label="run-2026-01-01",
        tokenizer="stub",
        salt="test-salt",
    )
    directory = m.write_results(result, tmp_path / "results")

    assert directory == tmp_path / "results" / "run-2026-01-01"
    raw = json.loads((directory / "raw.json").read_text())
    assert raw["tool"] == m.TOOL_NAME
    assert raw["schema_version"] == m.SCHEMA_VERSION
    assert raw["sentinel"] == m.SLOT_SAVE_RESTORE_BENCHMARK_SENTINEL
    assert raw["run_label"] == "run-2026-01-01"
    assert len(raw["rows"]) == 3
    markdown = (directory / "report.md").read_text()
    assert "38k" in markdown
    assert "cached_ratio" in markdown


def test_markdown_renderer_summarises_bands_and_hits():
    result = {
        "run_label": "demo",
        "generated_at": "2026-01-01T00:00:00Z",
        "base_url": "http://127.0.0.1:8080",
        "model": "Qwen",
        "slot_id": 0,
        "tokenizer": "stub",
        "salt": "s",
        "fixtures": [
            {"band": "38k", "target_tokens": 38_000, "native_tokens": 38_004, "prompt_chars": 38_100, "salt": "s"}
        ],
        "rows": [
            {
                **dict.fromkeys(m.ATTEMPT_FIELDS),
                "sequence": 0,
                "band": "38k",
                "target_tokens": 38_000,
                "action": "save",
                "outcome": m.OUTCOME_OK,
                "elapsed_s": 1.5,
                "timeout_s": 60.0,
            }
        ],
    }
    result["summary"] = m.summarise(result["rows"], [])

    markdown = m.render_markdown(result)

    assert "demo" in markdown
    assert "38k" in markdown


# ---------------------------------------------------------------------------
# Timeout model parity with the production formula
# ---------------------------------------------------------------------------


def test_timeout_model_matches_the_production_formula():
    assert m.DEFAULT_TIMEOUT_MODEL.timeout_for(0) == 3.0
    assert m.DEFAULT_TIMEOUT_MODEL.timeout_for(1_000) == pytest.approx(4.5)
    assert m.DEFAULT_TIMEOUT_MODEL.timeout_for(124_000) == 60.0

    try:
        from benchmarks import slot_snapshot_benchmark as existing
    except ImportError:  # pragma: no cover - depends on the import root
        from proxy.benchmarks import slot_snapshot_benchmark as existing

    assert m.DEFAULT_TIMEOUT_MODEL.timeout_for(38_000) == existing.DEFAULT_TIMEOUT_MODEL.timeout_for(38_000)


# ---------------------------------------------------------------------------
# Native tokenizer parity with the project's own resolution chain
# ---------------------------------------------------------------------------


def test_native_counts_agree_with_the_provider_resolution_chain():
    pytest.importorskip("tokenizers")
    config = m.load_config()
    resolution = m.resolve_tokenizer(None)
    models = config.get("models") or {}
    entry = models.get(resolution.model)
    if not isinstance(entry, dict) or not entry.get("tokenizer"):
        pytest.skip("config.yaml declares no native tokenizer for the default model")

    from proxy.provider import _get_tokenizer_for_model

    provider_tokenizer, multiplier = _get_tokenizer_for_model(entry, config.get("server") or {})
    assert provider_tokenizer is not None
    assert multiplier == 1.0
    sample = "Count these integers: 12,345,678, and 9,876,543."
    assert resolution.count(sample) == len(provider_tokenizer.encode(sample).ids)


def test_resolve_tokenizer_fails_loudly_when_the_registry_has_no_entry(monkeypatch, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("models:\n  Qwen:\n    tokenizer: definitely-not-registered\n")

    with pytest.raises(m.TokenizerUnavailableError) as excinfo:
        m.resolve_tokenizer("Qwen", config)

    assert "definitely-not-registered" in str(excinfo.value)


# ---------------------------------------------------------------------------
# AC5 guard: the harness stays out of the production import graph
# ---------------------------------------------------------------------------


def test_harness_import_pulls_in_no_request_path_module():
    proxy_dir = Path(m.__file__).resolve().parents[1]
    script = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {str(proxy_dir)!r})",
            "import benchmarks.slot_save_restore_benchmark as harness",
            "forbidden = (",
            "    'proxy.session', 'proxy.router', 'proxy.handlers', 'proxy.provider',",
            "    'proxy.prefill_eta', 'proxy.metrics', 'proxy.tokenizers',",
            ")",
            "loaded = sorted(name for name in forbidden if name in sys.modules)",
            "assert not loaded, f'importing the harness pulled in {loaded}'",
            "assert harness.SLOT_SAVE_RESTORE_BENCHMARK_SENTINEL == 'slot-save-restore-benchmark'",
        ]
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)

    assert completed.returncode == 0, completed.stderr


def test_tokenizer_resolution_does_not_import_the_proxy_app():
    """Resolving the native tokenizer must not pull in the production package."""
    proxy_dir = Path(m.__file__).resolve().parents[1]
    script = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {str(proxy_dir)!r})",
            "import benchmarks.slot_save_restore_benchmark as harness",
            "try:",
            "    harness.resolve_tokenizer(None)",
            "except harness.TokenizerUnavailableError:",
            "    pass",
            "forbidden = ('proxy', 'proxy.proxy', 'proxy.session', 'proxy.provider', 'proxy.metrics')",
            "loaded = sorted(name for name in forbidden if name in sys.modules)",
            "assert not loaded, f'tokenizer resolution imported the proxy app: {loaded}'",
        ]
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)

    assert completed.returncode == 0, completed.stderr


def test_no_production_module_imports_the_harness():
    for name in ("proxy.session", "proxy.router", "proxy.handlers", "proxy.prefill_eta", "proxy.metrics"):
        module = importlib.import_module(name)
        assert not hasattr(module, m.SLOT_SAVE_RESTORE_BENCHMARK_SENTINEL), (
            f"{name} imported the measurement harness — it is an analysis tool and "
            "must stay out of the production import graph"
        )


# ---------------------------------------------------------------------------
# AC6: the README documents the harness
# ---------------------------------------------------------------------------


def test_readme_documents_the_harness():
    readme = (Path(m.__file__).resolve().parent / "README.md").read_text()

    assert "slot_save_restore_benchmark" in readme
    assert "38K" in readme and "124K" in readme
    assert "LLAMA_PROXY_BENCHMARK_ROOT" in readme
    assert "--dry-run" in readme
    assert "timings.prompt_n" in readme
