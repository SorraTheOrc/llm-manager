"""Offline tests for the chunked cache-reuse measurement (LP-0MXI5Z0FA005QQGE).

The correctness gate, the in-run reuse-off baseline, the log-confirmed chunk
attribution, the shift-cost decomposition and the go/no-go recommendation are
all pure and pinned here.  The HTTP driver is exercised against
``httpx.MockTransport`` with a stub llama-server log, so no GPU or live server
is needed.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from benchmarks import cache_reuse as cr  # noqa: E402
from benchmarks import slot_save_restore_benchmark as m  # noqa: E402

# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _attempt(
    shape="removed_mid_block",
    threshold=0,
    content="same",
    prompt_n=4_000,
    prompt_ms=1_000.0,
    total=4_000,
    band="4k",
    markers=None,
    relation=cr.SAME_SLOT,
    slot_id=0,
    prompt="prompt text",
    outcome="ok",
):
    cached = max(0, total - prompt_n)
    return {
        "shape": shape,
        "band": band,
        "target_tokens": 4_000,
        "threshold": threshold,
        "variant": cr.REUSE_OFF if threshold == 0 else cr.REUSE_ON,
        "slot_relation": relation,
        "slot_id": slot_id,
        "replay_prompt": prompt,
        "completion": {
            "outcome": outcome,
            "prompt_n": prompt_n,
            "prompt_total": total,
            "prompt_ms": prompt_ms,
            "cached_tokens": cached,
            "cached_ratio": round(cached / total, 4) if total else None,
            "content": content,
            "reasoning_content": None,
        },
        "markers": markers or [],
    }


def _chunk_marker(size=600):
    return {"kind": cr.REUSING_CHUNK, "offset": 5, "size": size}


def test_parse_thresholds_dedupes_and_sorts():
    assert cr.parse_thresholds("256,64,256") == (64, 256)
    assert cr.parse_thresholds(None) == cr.DEFAULT_THRESHOLDS
    with pytest.raises(ValueError):
        cr.parse_thresholds("0")
    with pytest.raises(ValueError):
        cr.parse_thresholds("abc")


def test_parse_markers_records_chunk_size_offsets_and_slot():
    text = (
        "prefix\n"
        "slot  launch_slot_: id  1 | task 42 | reusing chunk with size 600, "
        "shifting KV cache [3500, 4100) -> [200, 800)\n"
        "slot  launch_slot_: id  1 | task 42 | trying to reuse chunks with size > 256, n_past = 0\n"
    )
    markers = cr.parse_markers(text)

    assert [m["kind"] for m in markers] == [cr.REUSING_CHUNK, cr.TRYING_REUSE]
    chunk = markers[0]
    assert chunk["size"] == 600
    assert (chunk["head_c"], chunk["head_c_end"]) == (3500, 4100)
    assert (chunk["head_p"], chunk["head_p_end"]) == (200, 800)
    assert chunk["kv_shift"] == -3300
    assert chunk["slot_id"] == 1 and chunk["task_id"] == 42
    assert chunk["offset"] > 0
    assert markers[1]["threshold"] == 256


def test_attribute_uses_spans_and_rejects_a_marker_from_the_other_slot():
    markers = [
        {"kind": cr.REUSING_CHUNK, "offset": 10, "slot_id": 0, "size": 600},
        {"kind": cr.REUSING_CHUNK, "offset": 20, "slot_id": 1, "size": 600},
    ]
    spans = [{"attempt": 7, "start": 0, "end": 100, "slot_id": 0}]

    out = cr.attribute(markers, spans)

    assert len(out["by_attempt"][7]) == 1
    assert out["by_attempt"][7][0]["slot_id"] == 0
    assert out["unattributed"] == [markers[1]]


# ---------------------------------------------------------------------------
# AC1: correctness gate first, offending prompt recorded
# ---------------------------------------------------------------------------


def test_correctness_gate_passes_when_reuse_on_matches_reuse_off():
    attempts = [
        _attempt(threshold=0, content="greedy answer"),
        _attempt(threshold=256, content="greedy answer"),
    ]
    gate = cr.correctness_gate(attempts)

    assert gate["checked"] is True
    assert gate["ok"] is True
    assert gate["comparisons"] == 1
    assert gate["mismatches"] == []


def test_correctness_gate_fails_and_records_the_offending_prompt():
    attempts = [
        _attempt(threshold=0, content="correct", prompt="the offending prompt"),
        _attempt(threshold=256, content="corrupted", prompt="the offending prompt"),
    ]
    gate = cr.correctness_gate(attempts)

    assert gate["ok"] is False
    assert len(gate["mismatches"]) == 1
    mismatch = gate["mismatches"][0]
    assert mismatch["reason"] == "output_diverged"
    assert mismatch["offending_prompt"] == "the offending prompt"
    assert mismatch["baseline_content"] == "correct"
    assert mismatch["reuse_content"] == "corrupted"
    assert mismatch["prompt_sha256"]


def test_correctness_gate_fails_when_a_comparison_cannot_be_made():
    attempts = [
        _attempt(threshold=0, outcome="timeout"),
        _attempt(threshold=64, content="same"),
    ]
    gate = cr.correctness_gate(attempts)

    assert gate["ok"] is False
    assert gate["comparisons"] == 0
    assert gate["mismatches"][0]["reason"].startswith("completion_not_ok")


def test_correctness_gate_checks_reasoning_content_too():
    base = _attempt(threshold=0)
    on = _attempt(threshold=64)
    on["completion"]["reasoning_content"] = "different chain"
    gate = cr.correctness_gate([base, on])

    assert gate["ok"] is False


# ---------------------------------------------------------------------------
# AC2/AC3/AC4: reuse fraction, shift cost and log confirmation
# ---------------------------------------------------------------------------


def test_summarise_reports_each_shape_and_threshold_against_the_in_run_baseline():
    attempts = [
        _attempt(shape="removed_mid_block", threshold=0, prompt_n=4_000, prompt_ms=8_000.0),
        _attempt(
            shape="removed_mid_block",
            threshold=256,
            prompt_n=400,
            prompt_ms=1_000.0,
            markers=[_chunk_marker(3_600)],
        ),
        _attempt(shape="prefix_drift", threshold=0, prompt_n=4_000, prompt_ms=8_000.0),
        _attempt(shape="prefix_drift", threshold=256, prompt_n=4_000, prompt_ms=8_000.0),
    ]
    result = cr.summarise(attempts, thresholds=(64, 256))

    keys = set(result["cells"])
    assert keys == {
        "removed_mid_block|4000|threshold=256",
        "prefix_drift|4000|threshold=256",
    }
    cell = result["cells"]["removed_mid_block|4000|threshold=256"]
    assert cell["threshold"] == 256
    assert cell["baseline_mean_cached_ratio"] == 0.0
    assert cell["mean_cached_ratio"] == 0.9
    assert cell["cached_ratio_delta_mean"] == pytest.approx(0.9)
    assert cell["baseline_mean_cached_tokens"] == 0.0
    assert cell["mean_cached_tokens"] == 3_600.0
    drift = result["cells"]["prefix_drift|4000|threshold=256"]
    assert drift["cached_ratio_delta_mean"] == 0.0


def test_shift_cost_is_reported_alongside_the_re_prefill_it_avoided():
    attempts = [
        _attempt(threshold=0, prompt_n=4_000, prompt_ms=8_000.0),
        _attempt(
            threshold=256,
            prompt_n=500,
            prompt_ms=1_200.0,
            markers=[_chunk_marker(3_500)],
        ),
    ]
    result = cr.summarise(attempts, thresholds=(256,))
    cell = result["cells"]["removed_mid_block|4000|threshold=256"]

    # 8000 ms baseline for 4000 tokens => 2 ms/token. Avoided 3500 tokens = 7000 ms.
    # Residual 500 tokens would cost 1000 ms, so the reuse-on 1200 ms carries 200 ms shift overhead.
    assert cell["re_prefill_cost_avoided_ms_mean"] == pytest.approx(7_000.0)
    assert cell["estimated_shift_overhead_ms_mean"] == pytest.approx(200.0)
    assert cell["net_prompt_ms_saved_mean"] == pytest.approx(6_800.0)
    assert cell["baseline_prompt_ms_mean"] == pytest.approx(8_000.0)
    assert cell["reuse_on_prompt_ms_mean"] == pytest.approx(1_200.0)


def test_log_confirmed_chunks_are_required_not_inferred():
    attempts = [
        _attempt(threshold=0, prompt_n=4_000, prompt_ms=1_000.0),
        _attempt(
            threshold=64,
            prompt_n=400,
            prompt_ms=100.0,
            markers=[_chunk_marker(3_600)],
        ),
    ]
    result = cr.summarise(attempts, thresholds=(64,))
    cell = result["cells"]["removed_mid_block|4000|threshold=64"]

    assert cell["log_confirmed_chunks_sum"] == 1
    assert cell["log_confirmed_tokens_sum"] == 3_600
    assert cell["token_signal_recovered_tokens_sum"] == 3_600.0
    assert cell["log_confirmed_matches_token_signal"] is True


def test_no_marker_means_zero_log_confirmed_even_if_tokens_look_reused():
    attempts = [
        _attempt(threshold=0, prompt_n=4_000, prompt_ms=1_000.0),
        _attempt(threshold=64, prompt_n=400, prompt_ms=100.0, markers=[]),
    ]
    result = cr.summarise(attempts, thresholds=(64,))
    cell = result["cells"]["removed_mid_block|4000|threshold=64"]

    assert cell["token_signal_recovered_tokens_sum"] == 3_600.0
    assert cell["log_confirmed_chunks_sum"] == 0
    assert result["recommendation"]["decision"] == "no_go"
    assert result["recommendation"]["failure_mode"] == "no_chunk_reuse_observed"


def test_skipped_cross_slot_is_recorded_not_dropped():
    attempts = [
        _attempt(threshold=0),
        _attempt(threshold=64, markers=[_chunk_marker()]),
        {
            "shape": "cross_slot",
            "slot_relation": cr.SKIPPED_NO_SECOND_SLOT,
            "threshold": 0,
            "slot_id": None,
            "completion": {"outcome": "skipped", "error": "no_second_slot"},
        },
    ]
    result = cr.summarise(attempts, thresholds=(64,))

    assert result["skipped_no_second_slot"] == 1
    assert "cross_slot" in result["shapes_skipped"]
    assert not any(key.startswith("cross_slot|") for key in result["cells"])


# ---------------------------------------------------------------------------
# AC5: go/no-go recommendation
# ---------------------------------------------------------------------------


def test_recommendation_is_no_go_when_correctness_fails():
    result = cr.summarise(
        [
            _attempt(threshold=0, content="a"),
            _attempt(threshold=64, content="b", markers=[_chunk_marker()]),
        ],
        thresholds=(64,),
    )
    assert result["correctness"]["ok"] is False
    rec = result["recommendation"]
    assert rec["decision"] == "no_go"
    assert rec["failure_mode"] == "correctness_gate_failed"
    assert rec["chosen_threshold"] is None


def test_recommendation_is_go_with_chosen_threshold_when_safe_and_faster():
    attempts = [
        _attempt(threshold=0, prompt_n=4_000, prompt_ms=8_000.0),
        _attempt(
            threshold=64,
            prompt_n=400,
            prompt_ms=1_000.0,
            markers=[_chunk_marker(3_600)],
        ),
        _attempt(
            threshold=256,
            prompt_n=400,
            prompt_ms=1_000.0,
            markers=[_chunk_marker(3_600)],
        ),
        _attempt(threshold=1024, prompt_n=4_000, prompt_ms=8_000.0),
    ]
    result = cr.summarise(attempts, thresholds=(64, 256, 1024))
    rec = result["recommendation"]

    assert rec["decision"] == "go"
    assert rec["chosen_threshold"] == 256  # tie-break: the more conservative threshold
    assert rec["failure_mode"] is None
    assert "n_cache_reuse=256" in rec["rationale"]
    assert rec["follow_up_required"] is True


def test_recommendation_is_no_go_when_the_shift_costs_more_than_it_saves():
    attempts = [
        _attempt(threshold=0, prompt_n=4_000, prompt_ms=1_000.0),
        _attempt(
            threshold=64,
            prompt_n=400,
            prompt_ms=5_000.0,
            markers=[_chunk_marker(3_600)],
        ),
    ]
    result = cr.summarise(attempts, thresholds=(64,))
    rec = result["recommendation"]

    assert rec["decision"] == "no_go"
    assert rec["failure_mode"] == "shift_cost_exceeds_savings"


# ---------------------------------------------------------------------------
# Artifact rendering
# ---------------------------------------------------------------------------


def test_markdown_and_artifact_include_table_and_recommendation(tmp_path):
    result = cr.summarise(
        [
            _attempt(threshold=0, prompt_n=4_000, prompt_ms=8_000.0),
            _attempt(
                threshold=256,
                prompt_n=400,
                prompt_ms=1_000.0,
                markers=[_chunk_marker(3_600)],
            ),
        ],
        thresholds=(256,),
        build_info="b13115-98c7da373",
    )
    result.update({"run_label": "demo", "llama_log": "/var/log/llama-proxy/llama-server.log"})
    markdown = cr.render_markdown(result)

    assert "b13115-98c7da373" in markdown
    assert "| shape |" in markdown
    assert "removed_mid_block" in markdown
    assert "N_CACHE_REUSE" in markdown.upper()

    directory = cr.write_artifact(result, tmp_path, "demo")
    assert (directory / "cache_reuse.json").is_file()
    assert (directory / "cache-reuse-report.md").is_file()
    raw = json.loads((directory / "cache_reuse.json").read_text())
    assert raw["measurement"] == cr.MEASUREMENT
    assert raw["build_info"] == "b13115-98c7da373"


# ---------------------------------------------------------------------------
# HTTP driver against a mocked llama-server
# ---------------------------------------------------------------------------


def _handler(log_path: Path, *, diverge: bool = False, build: str = "b13115-98c7da373"):
    requests: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        url = str(request.url)
        if url.endswith("/props"):
            return httpx.Response(200, json={"build_info": build})
        if "/slots/" in url:
            action = request.url.params.get("action")
            if action == "erase":
                return httpx.Response(200, json={"n_erased": 1_000})
            if action == "save":
                return httpx.Response(200, json={"n_saved": 4_000})
            if action == "restore":
                return httpx.Response(200, json={"n_restored": 4_000})
        if "/v1/chat/completions" in url:
            requests.append(body)
            if body.get("max_tokens") == 1:
                return httpx.Response(
                    200,
                    json={
                        "timings": {"prompt_n": 4_000, "prompt_ms": 1_000.0, "prompt_per_second": 4_000.0},
                        "usage": {"prompt_tokens": 4_000},
                        "choices": [{"message": {"content": "prefill"}}],
                    },
                )
            n_cache_reuse = body.get("n_cache_reuse", 0)
            if n_cache_reuse > 0:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(
                        f"slot  launch_slot_: id  {body.get('id_slot', 0)} | task 7 | "
                        "reusing chunk with size 600, shifting KV cache "
                        "[3500, 4100) -> [200, 800)\n"
                    )
                return httpx.Response(
                    200,
                    json={
                        "timings": {"prompt_n": 400, "prompt_ms": 100.0, "prompt_per_second": 4_000.0},
                        "usage": {"prompt_tokens": 4_000},
                        "choices": [{"message": {"content": "DIVERGED" if diverge else "same"}}],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "timings": {"prompt_n": 4_000, "prompt_ms": 1_000.0, "prompt_per_second": 4_000.0},
                    "usage": {"prompt_tokens": 4_000},
                    "choices": [{"message": {"content": "same"}}],
                },
            )
        return httpx.Response(200, json={})

    return handle, requests


def _fixture():
    return m.Fixture(
        band=m.Band("4k", 4_096),
        salt="test-salt",
        text="1,2,3,\n" * 600,
        native_tokens=4_096,
    )


def test_driver_sends_n_cache_reuse_per_request_and_records_log_confirmed_chunks(tmp_path):
    log_path = tmp_path / "llama-server.log"
    handle, bodies = _handler(log_path)
    client = httpx.Client(transport=httpx.MockTransport(handle))

    result = m.run_cache_reuse(
        fixtures=[_fixture()],
        client=client,
        base_url="http://127.0.0.1:8080",
        slot_id=0,
        second_slot_id=1,
        model="Qwen",
        run_label="cr-test",
        thresholds=(64, 256, 1024),
        llama_log=log_path,
        build_info="b13115-98c7da373",
    )

    replay_bodies = [b for b in bodies if b.get("max_tokens") == 16]
    assert {b.get("n_cache_reuse") for b in replay_bodies} == {0, 64, 256, 1024}
    assert all(b["temperature"] == 0.0 and b["seed"] == 1234 for b in replay_bodies)
    # Cold control is the only shape that disables cache_prompt.
    cold = [b for b in replay_bodies if b.get("cache_prompt") is False]
    assert cold and all("cold-unseen" in b["messages"][0]["content"] for b in cold)
    # Cross-slot restore drives slot 1.
    assert any(b.get("id_slot") == 1 for b in replay_bodies)
    # Every marker in the log is attributed to exactly one attempt.
    assert result["unattributed_markers"] == 0
    assert result["correctness"]["ok"] is True
    assert result["build_info"] == "b13115-98c7da373"
    cell = result["cells"]["removed_mid_block|4096|threshold=256"]
    assert cell["log_confirmed_chunks_sum"] >= 1
    assert cell["log_confirmed_tokens_sum"] >= 600


def test_driver_marks_cross_slot_skipped_without_a_second_slot(tmp_path):
    handle, _bodies = _handler(tmp_path / "llama-server.log")
    client = httpx.Client(transport=httpx.MockTransport(handle))

    result = m.run_cache_reuse(
        fixtures=[_fixture()],
        client=client,
        base_url="http://127.0.0.1:8080",
        slot_id=0,
        second_slot_id=None,
        model="Qwen",
        run_label="cr-skip",
        thresholds=(64,),
        llama_log=tmp_path / "llama-server.log",
        build_info="b",
    )

    assert result["skipped_no_second_slot"] == 1
    assert "cross_slot" in result["shapes_skipped"]


def test_driver_correctness_mismatch_keeps_the_offending_prompt(tmp_path):
    handle, _bodies = _handler(tmp_path / "llama-server.log", diverge=True)
    client = httpx.Client(transport=httpx.MockTransport(handle))

    result = m.run_cache_reuse(
        fixtures=[_fixture()],
        client=client,
        base_url="http://127.0.0.1:8080",
        slot_id=0,
        second_slot_id=None,
        model="Qwen",
        run_label="cr-diverge",
        thresholds=(64,),
        llama_log=tmp_path / "llama-server.log",
        build_info="b",
    )

    assert result["correctness"]["ok"] is False
    mismatch = result["correctness"]["mismatches"][0]
    assert mismatch["reason"] == "output_diverged"
    assert "SLOT SAVE/RESTORE BENCHMARK" in mismatch["offending_prompt"]
    assert result["recommendation"]["decision"] == "no_go"


def test_fetch_build_info_is_read_only_and_fail_open():
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"build_info": "b13115-98c7da373"}))
    )
    assert m._fetch_build_info(client, "http://127.0.0.1:8080") == "b13115-98c7da373"
    broken = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    assert m._fetch_build_info(broken, "http://127.0.0.1:8080") is None


class _StubTokenizer:
    def encode(self, text: str) -> types.SimpleNamespace:
        return types.SimpleNamespace(ids=list(range(len(text))))

    def encode_ids(self, text: str) -> int:
        return len(text)


def _stub_resolution():
    return m.TokenizerResolution(name="stub", tokenizer=_StubTokenizer(), source="test-stub")


def test_cli_cache_reuse_writes_artifact_and_exits_zero(tmp_path, monkeypatch, capsys):
    log_path = tmp_path / "llama-server.log"
    handle, _bodies = _handler(log_path)
    original_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: original_client(
            transport=httpx.MockTransport(handle), **{k: v for k, v in kwargs.items() if k != "transport"}
        ),
    )
    monkeypatch.setattr(m, "resolve_tokenizer", lambda *a, **k: _stub_resolution())

    exit_code = m.main(
        [
            "--mode", "cache-reuse",
            "--bands", "4096",
            "--thresholds", "64",
            "--run-label", "cr-cli",
            "--output-dir", str(tmp_path / "results"),
            "--llama-log", str(log_path),
            "--json",
        ]
    )

    assert exit_code == 0
    raw = json.loads((tmp_path / "results" / "cr-cli" / "cache_reuse.json").read_text())
    assert raw["build_info"] == "b13115-98c7da373"
    assert raw["correctness"]["ok"] is True
    assert (tmp_path / "results" / "cr-cli" / "cache-reuse-report.md").is_file()


def test_unsupported_warning_is_the_failure_mode_and_overrides_a_shift_claim():
    attempts = [_attempt(threshold=0)]
    for threshold in (64, 256):
        on = _attempt(threshold=threshold, prompt_n=4_000, prompt_ms=8_000.0)
        on["markers"] = [
            {
                "kind": cr.UNSUPPORTED,
                "offset": 1,
                "threshold": threshold,
                "slot_id": 0,
            }
        ]
        attempts.append(on)
    result = cr.summarise(attempts, thresholds=(64, 256))

    assert result["server_support"]["supported"] is False
    assert result["server_support"]["unsupported_markers"] == 2
    assert result["server_support"]["unsupported_thresholds"] == [64, 256]
    rec = result["recommendation"]
    assert rec["decision"] == "no_go"
    assert rec["failure_mode"] == "cache_reuse_unsupported"
    assert rec["chosen_threshold"] is None
    assert "no chunk was shifted" in rec["rationale"]
    assert "UNSUPPORTED" in cr.render_markdown(result)


def test_unsupported_marker_is_parsed_with_its_threshold():
    markers = cr.parse_markers(
        "slot  operator(): id 0 | task 9 | cache reuse is not supported - ignoring n_cache_reuse = 256\n"
    )
    assert len(markers) == 1
    assert markers[0]["kind"] == cr.UNSUPPORTED
    assert markers[0]["threshold"] == 256
    assert markers[0]["slot_id"] == 0
