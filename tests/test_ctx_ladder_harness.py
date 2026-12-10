#!/usr/bin/env python3
"""Tests for the increment measurement harness (LP-0MXGHV3DB0040X1Z).

The harness exists so one command per ladder rung reproduces the same
measurement set and a reviewer can decide pass/fail from the JSON alone
(F1's ladder in docs/dev/context-budget-model-LP-0MXGHV2KI005HGO5.md).

These tests pin the parts the verdict depends on, without loading a model or
touching the host:

- the pass/fail rule: headroom floor intact *after* the warm cache, no
  allocation failure, and ``cached_ratio`` not regressing beyond the declared
  tolerance versus the 262144 baseline;
- geometry verification: the requested ``ctx-size`` really took effect via
  ``/props`` (per-slot ``n_ctx``) before anything is measured;
- the quiet-window gate: a contended host is refused, naming every reason;
- the restore path: the pre-run preset bytes and ``ctx-size`` are restored on
  success, on failure and on interrupt;
- the record contract: timestamp, harness git revision, exact command line,
  GTT/RSS/MemAvailable, throughput, ``n_ctx`` per slot and cache behaviour;
- the llama-server log parser: cached ratio, cache-state counts, per-buffer
  figures and allocation failures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ctx_ladder_harness as h  # noqa: E402

FLOOR_MIB = 15_292.3


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def host_sample(
    *,
    mem_available: float = 75_000.0,
    rss_steady: float = 5_200.0,
    rss_hwm: float = 39_000.0,
    gtt_used: float = 46_000.0,
) -> dict:
    return {
        "mem_total_mib": 127_436.0,
        "mem_available_mib": mem_available,
        "rss_steady_mib": rss_steady,
        "rss_high_water_mib": rss_hwm,
        "gtt_total_mib": 127_428.0,
        "gtt_used_mib": gtt_used,
    }


def geometry(ctx_size: int, *, slots: int = 2) -> dict:
    return {
        "requested_ctx": ctx_size,
        "slots": slots,
        "per_slot_ctx": ctx_size // slots,
        "per_slot_ctx_list": [ctx_size // slots] * slots,
        "source": "props",
        "verified": True,
    }


def log_data(*, cached_ratio: float = 0.95, allocation_failures: int = 0) -> dict:
    return {
        "cached_ratio": cached_ratio,
        "cache_state_samples": 3,
        "cache_prompts_max": 2,
        "cache_peak_mib": 4_200.0,
        "evictions": 0,
        "prompt_eval_tok_s": {"samples": 2, "median": 100.0, "p10": 90.0, "p90": 110.0},
        "decode_tok_s": {"samples": 2, "median": 23.0, "p10": 20.0, "p90": 25.0},
        "buffers": [
            {"device": "ROCm0", "buffer": "model", "mib": 36_488.0},
            {"device": "ROCm0", "buffer": "KV", "mib": 5_440.0},
        ],
        "allocation_ok": allocation_failures == 0,
        "allocation_failures": allocation_failures,
    }


def make_record(
    ctx_size: int = 524_288,
    *,
    mem_available: float = 75_000.0,
    cached_ratio: float = 0.95,
    allocation_failures: int = 0,
    role: str = "candidate",
) -> dict:
    return h.build_record(
        ctx_size=ctx_size,
        role=role,
        slots=2,
        geometry=geometry(ctx_size),
        host=host_sample(mem_available=mem_available),
        log_data=log_data(
            cached_ratio=cached_ratio, allocation_failures=allocation_failures
        ),
        measured_at="2026-12-09T19:00:00Z",
        harness_revision="abc1234",
        command_line="python3 scripts/ctx_ladder_harness.py run --size 524288",
    )


# ---------------------------------------------------------------------------
# the pass/fail rule
# ---------------------------------------------------------------------------


def test_verdict_passes_when_floor_allocation_and_cache_are_clean() -> None:
    candidate = make_record(mem_available=34_090.0, cached_ratio=0.95)
    baseline = make_record(ctx_size=262_144, role="baseline", cached_ratio=0.97)

    verdict = h.evaluate_verdict(
        candidate, floor_mib=FLOOR_MIB, baseline=baseline
    )

    assert verdict["passed"] is True
    assert verdict["failing"] == []
    assert {c["name"] for c in verdict["criteria"]} == {
        "headroom_floor",
        "allocation",
        "cached_ratio",
    }


def test_verdict_fails_when_warm_mem_available_breaks_the_floor() -> None:
    candidate = make_record(mem_available=FLOOR_MIB - 1.0)
    verdict = h.evaluate_verdict(candidate, floor_mib=FLOOR_MIB)
    headroom = next(c for c in verdict["criteria"] if c["name"] == "headroom_floor")

    assert verdict["passed"] is False
    assert headroom["met"] is False
    assert headroom["threshold_mib"] == FLOOR_MIB
    assert "headroom_floor" in verdict["failing"]


def test_verdict_fails_on_any_allocation_failure() -> None:
    candidate = make_record(allocation_failures=1)
    verdict = h.evaluate_verdict(candidate, floor_mib=FLOOR_MIB)
    allocation = next(c for c in verdict["criteria"] if c["name"] == "allocation")

    assert verdict["passed"] is False
    assert allocation["met"] is False
    assert allocation["failures"] == 1


def test_verdict_fails_when_cached_ratio_regresses_beyond_tolerance() -> None:
    candidate = make_record(cached_ratio=0.90)
    baseline = make_record(ctx_size=262_144, role="baseline", cached_ratio=0.98)
    verdict = h.evaluate_verdict(
        candidate,
        floor_mib=FLOOR_MIB,
        baseline=baseline,
        cached_ratio_tolerance=0.05,
    )
    cache = next(c for c in verdict["criteria"] if c["name"] == "cached_ratio")

    assert verdict["passed"] is False
    assert cache["met"] is False
    assert cache["baseline"] == pytest.approx(0.98)
    assert cache["regression"] == pytest.approx(0.08)
    assert "cached_ratio" in verdict["failing"]


def test_verdict_accepts_a_regression_exactly_at_tolerance() -> None:
    candidate = make_record(cached_ratio=0.93)
    baseline = make_record(ctx_size=262_144, role="baseline", cached_ratio=0.98)

    verdict = h.evaluate_verdict(
        candidate, floor_mib=FLOOR_MIB, baseline=baseline, cached_ratio_tolerance=0.05
    )

    assert verdict["passed"] is True


def test_baseline_rung_compares_its_cache_to_itself() -> None:
    baseline = make_record(ctx_size=262_144, role="baseline", cached_ratio=0.91)
    verdict = h.evaluate_verdict(baseline, floor_mib=FLOOR_MIB, baseline=None)
    cache = next(c for c in verdict["criteria"] if c["name"] == "cached_ratio")

    assert verdict["passed"] is True
    assert cache["baseline"] == pytest.approx(0.91)


def test_every_declared_criterion_must_pass() -> None:
    """Removing any one clean input must fail the verdict (no averaging away)."""
    baseline = make_record(ctx_size=262_144, role="baseline", cached_ratio=0.99)
    clean = make_record()
    assert (
        h.evaluate_verdict(clean, floor_mib=FLOOR_MIB, baseline=baseline)["passed"]
        is True
    )

    assert not h.evaluate_verdict(
        make_record(mem_available=FLOOR_MIB - 1),
        floor_mib=FLOOR_MIB,
    )["passed"]
    assert not h.evaluate_verdict(
        make_record(allocation_failures=1), floor_mib=FLOOR_MIB
    )["passed"]
    assert not h.evaluate_verdict(
        make_record(cached_ratio=0.5),
        floor_mib=FLOOR_MIB,
        baseline=make_record(ctx_size=262_144, role="baseline", cached_ratio=0.99),
    )["passed"]


# ---------------------------------------------------------------------------
# geometry verification (/props before measuring)
# ---------------------------------------------------------------------------


def test_geometry_verification_accepts_matching_props() -> None:
    verified = h.verify_geometry(geometry(524_288), requested_ctx=524_288)

    assert verified["per_slot_ctx"] == 262_144
    assert verified["slots"] == 2
    assert verified["verified"] is True


def test_geometry_verification_rejects_a_ctx_override_that_did_not_take() -> None:
    stale = geometry(262_144)  # server still at the old window

    with pytest.raises(h.GeometryMismatchError) as excinfo:
        h.verify_geometry(stale, requested_ctx=524_288)

    message = str(excinfo.value)
    assert "262144" in message and "524288" in message


def test_geometry_verification_rejects_a_wrong_slot_count() -> None:
    with pytest.raises(h.GeometryMismatchError, match="slot"):
        h.verify_geometry(geometry(524_288, slots=1), requested_ctx=524_288)


def test_geometry_verification_rejects_disagreeing_slots() -> None:
    probe = geometry(524_288)
    probe["per_slot_ctx_list"] = [262_144, 131_072]

    with pytest.raises(h.GeometryMismatchError, match="per-slot"):
        h.verify_geometry(probe, requested_ctx=524_288)


def test_full_length_prompt_targets_the_per_slot_budget() -> None:
    prompt, repeats = h.build_prompt(126_976, tokens_per_repeat=10)
    assert repeats == 12_697
    assert repeats * 10 <= 126_976

    # Without the server tokenizer the fallback assumes ~2 tokens per word,
    # so the prompt stays under the clamp rather than being rejected.
    conservative, conservative_repeats = h.build_prompt(126_976, None)
    assert conservative_repeats * 18 <= 126_976
    assert conservative.count("The quick brown fox") == conservative_repeats


# ---------------------------------------------------------------------------
# quiet-window gate (reusing slot_sweep_preflight)
# ---------------------------------------------------------------------------


def quiet_status(**overrides) -> dict:
    status = {
        "llama_server_running": True,
        "local_owner_session_id": None,
        "local_idle_seconds": 600.0,
        "available_slots": 2,
        "total_slots": 2,
        "slots_stale": False,
        "slots": [
            {"slot_id": 0, "lease_state": "free", "is_processing": False},
            {"slot_id": 1, "lease_state": "free", "is_processing": False},
        ],
    }
    status.update(overrides)
    return status


def test_quiet_host_passes_the_preflight() -> None:
    verdict = h.preflight_verdict(quiet_status())
    assert verdict["quiet"] is True
    assert verdict["reasons"] == []


def test_contended_host_is_refused_naming_every_reason() -> None:
    contended = quiet_status(
        local_owner_session_id="herdr-123",
        available_slots=0,
        local_idle_seconds=3.0,
        slots=[
            {
                "slot_id": 0,
                "lease_state": "leased",
                "owner_session_id": "herdr-123",
                "is_processing": True,
            },
        ],
    )

    with pytest.raises(h.ContentionRefusedError) as excinfo:
        h.ensure_quiet(contended)

    message = str(excinfo.value)
    assert "local_owner_session_id" in message
    assert "local_idle_seconds" in message
    assert "herdr-123" in message


def test_unreachable_status_is_fail_closed() -> None:
    """No status payload cannot prove a quiet host, so the run must refuse."""
    with pytest.raises(h.ContentionRefusedError, match="status_unavailable"):
        h.ensure_quiet(None)


# ---------------------------------------------------------------------------
# restore path (success / failure / interrupt)
# ---------------------------------------------------------------------------


class FakeRestore:
    def __init__(self, preset_path: Path, prerun_ctx: int = 262_144) -> None:
        self.preset_path = preset_path
        self.prerun_ctx = prerun_ctx
        self.stopped = 0
        self.restored_with: list[int | None] = []
        self.removed: list[Path] = []

    def guard(self, temp_paths: list[Path] | None = None) -> h.RestoreGuard:
        return h.RestoreGuard(
            preset_path=self.preset_path,
            preset_bytes=self.preset_path.read_bytes(),
            prereun_ctx_size=self.prerun_ctx,
            stop_server=self._stop,
            restore_server=self.restored_with.append,
            temp_paths=temp_paths or [],
        )

    def _stop(self) -> None:
        self.stopped += 1


def test_restore_path_runs_on_success(tmp_path: Path) -> None:
    preset = tmp_path / "models.ini"
    preset.write_text("ctx-size = 262144\n", encoding="utf-8")
    fake = FakeRestore(preset)

    with fake.guard():
        pass

    assert fake.stopped == 1
    assert fake.restored_with == [262_144]
    assert preset.read_text(encoding="utf-8") == "ctx-size = 262144\n"


def test_restore_path_runs_on_failure(tmp_path: Path) -> None:
    preset = tmp_path / "models.ini"
    preset.write_text("ctx-size = 262144\n", encoding="utf-8")
    fake = FakeRestore(preset)

    with pytest.raises(RuntimeError, match="measurement exploded"):
        with fake.guard():
            raise RuntimeError("measurement exploded")

    assert fake.stopped == 1
    assert fake.restored_with == [262_144]


def test_restore_path_runs_on_interrupt(tmp_path: Path) -> None:
    preset = tmp_path / "models.ini"
    preset.write_text("ctx-size = 262144\n", encoding="utf-8")
    fake = FakeRestore(preset)

    with pytest.raises(KeyboardInterrupt):
        with fake.guard():
            raise KeyboardInterrupt

    assert fake.stopped == 1
    assert fake.restored_with == [262_144]


def test_restore_path_rewrites_a_preset_changed_during_the_run(tmp_path: Path) -> None:
    preset = tmp_path / "models.ini"
    original = "ctx-size = 262144\n"
    preset.write_text(original, encoding="utf-8")
    fake = FakeRestore(preset)

    with fake.guard():
        preset.write_text("ctx-size = 524288\n", encoding="utf-8")

    assert preset.read_text(encoding="utf-8") == original


def test_restore_path_removes_temp_presets_created_by_the_run(tmp_path: Path) -> None:
    preset = tmp_path / "models.ini"
    preset.write_text("ctx-size = 262144\n", encoding="utf-8")
    temp_preset = tmp_path / "llama-models-ctx.abc.ini"
    temp_preset.write_text("ctx-size = 524288\n", encoding="utf-8")
    fake = FakeRestore(preset)

    with fake.guard(temp_paths=[temp_preset]):
        pass

    assert not temp_preset.exists()


def test_restore_path_is_idempotent(tmp_path: Path) -> None:
    preset = tmp_path / "models.ini"
    preset.write_text("ctx-size = 262144\n", encoding="utf-8")
    fake = FakeRestore(preset)
    guard = fake.guard()

    guard.restore("first")
    result = guard.restore("second")

    assert fake.stopped == 1
    assert fake.restored_with == [262_144]
    assert result["already_restored"] is True


def test_restore_env_reapplies_a_non_preset_prerun_window() -> None:
    env = h.restore_env(524_288, 262_144, {"PATH": "/bin"})

    assert env["LLAMA_CTX_SIZE"] == "524288"
    assert env["LLAMA_CTX_MODEL"] == "Qwen"


def test_restore_env_leaves_the_preset_window_to_the_preset() -> None:
    env = h.restore_env(262_144, 262_144, {"LLAMA_CTX_SIZE": "999"})

    assert "LLAMA_CTX_SIZE" not in env
    assert "LLAMA_CTX_MODEL" not in env
    assert h.restore_env(None, 262_144, {}) == {}


def test_restore_path_reports_a_failed_restart_without_losing_the_preset(
    tmp_path: Path,
) -> None:
    preset = tmp_path / "models.ini"
    preset.write_text("ctx-size = 262144\n", encoding="utf-8")
    fake = FakeRestore(preset)

    def broken_restart(_ctx: int | None) -> None:
        raise RuntimeError("start-proxy refused")

    guard = h.RestoreGuard(
        preset_path=preset,
        preset_bytes=preset.read_bytes(),
        prereun_ctx_size=262_144,
        stop_server=fake._stop,
        restore_server=broken_restart,
    )
    with guard:
        preset.write_text("ctx-size = 524288\n", encoding="utf-8")

    result = guard.result
    assert result["restored"] is False
    assert "start-proxy refused" in " ".join(result["errors"])
    assert preset.read_text(encoding="utf-8") == "ctx-size = 262144\n"


# ---------------------------------------------------------------------------
# record contract
# ---------------------------------------------------------------------------


def test_record_carries_the_required_provenance_and_measurements() -> None:
    record = make_record()

    assert record["ctx_size"] == 524_288
    assert record["server_mode"] == "router"
    assert record["measured_at"] == "2026-12-09T19:00:00Z"
    assert record["harness_git_revision"] == "abc1234"
    assert record["command_line"].endswith("--size 524288")
    assert record["geometry"]["per_slot_ctx"] == 262_144
    assert record["memory"]["gtt_total_mib"] == 127_428.0
    assert record["memory"]["buffers"]
    assert record["memory"]["rss_steady_mib"] == 5_200.0
    assert record["memory"]["rss_high_water_mib"] == 39_000.0
    assert record["memory"]["mem_available_warm_mib"] == 75_000.0
    assert record["throughput"]["prompt_eval_tok_s"]["median"] == 100.0
    assert record["throughput"]["decode_tok_s"]["median"] == 23.0
    assert record["cache"]["cached_ratio"] == pytest.approx(0.95)
    assert record["cache"]["cache_state_samples"] == 3
    assert record["allocation"]["ok"] is True


def test_record_serialises_as_a_single_json_object(tmp_path: Path) -> None:
    record = make_record()
    path = h.write_record(record, tmp_path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["ctx_size"] == 524_288
    assert payload["verdict"] is None  # verdict is attached by the run


def test_ladder_rungs_come_from_the_f1_register() -> None:
    rungs = h.ladder_rungs()

    sizes = [r.ctx_size for r in rungs]
    assert 262_144 in sizes
    assert 524_288 in sizes
    assert {r.role for r in rungs} >= {"baseline", "candidate"}
    assert h.headroom_floor_mib() == pytest.approx(FLOOR_MIB)


def test_read_preset_ctx_reads_only_the_requested_section(tmp_path: Path) -> None:
    preset = tmp_path / "models.ini"
    preset.write_text(
        "[global]\nctx-size = 1\n[Qwen]\nctx-size = 262144\nother = x\n[Other]\nctx-size = 8\n",
        encoding="utf-8",
    )

    assert h.read_preset_ctx(preset) == 262_144
    assert h.read_preset_ctx(preset, model="Other") == 8


def test_single_increment_measures_the_baseline_rung_first() -> None:
    parser = h._build_parser()

    args = parser.parse_args(["--size", "524288"])
    assert h._resolved_sizes(args) == [262_144, 524_288]

    args = parser.parse_args(["--size", "524288", "--baseline-record", "/tmp/base.json"])
    assert h._resolved_sizes(args) == [524_288]


def test_server_start_passes_ctx_override_through_start_llama(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC: LLAMA_CTX_SIZE goes through start-llama.sh; models.ini is untouched."""
    captured: dict = {}

    class FakeProc:
        pid = 4242

        def poll(self) -> int | None:
            return None

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        return FakeProc()

    monkeypatch.setattr(h.subprocess, "Popen", fake_popen)
    preset = tmp_path / "models.ini"
    original = "[Qwen]\nctx-size = 262144\n"
    preset.write_text(original, encoding="utf-8")
    server = h.LadderServer(
        port=18080,
        models_ini=preset,
        start_script=tmp_path / "start-llama.sh",
        log_path=tmp_path / "logs" / "llama-server.log",
    )
    monkeypatch.setattr(server, "_wait_listening", lambda *a, **k: None)
    monkeypatch.setattr(server, "_load_model", lambda *a, **k: None)

    server.start(524_288)

    assert captured["cmd"][0] == "bash"
    assert captured["cmd"][1].endswith("start-llama.sh")
    # Router mode: no model argument, so llama-server applies the production
    # per-model keys from models.ini. The single-model (embeddings) branch of
    # start-llama.sh must not be used (LP-0MXGHV4620098YTL).
    assert len(captured["cmd"]) == 2
    assert captured["env"]["LLAMA_CTX_SIZE"] == "524288"
    assert captured["env"]["LLAMA_CTX_MODEL"] == "Qwen"
    assert captured["env"]["LLAMA_PARALLEL"] == "2"
    assert captured["env"]["LLAMA_MODELS_PRESET"] == str(preset)
    assert preset.read_text(encoding="utf-8") == original
    server._proc = None
    server._log_file.close()


# ---------------------------------------------------------------------------
# llama-server log parser
# ---------------------------------------------------------------------------

SYNTH_LOG = """\
[1] srv        update:  - cache state: 1 prompts, 2000.000 MiB (limits: 40960.000 MiB, 262144 tokens, 42949672960 est)
[1] slot operator(): id  0 | task 0 | new prompt, n_ctx_slot = 262144, n_keep = 0, task.n_tokens = 100000
[1] slot operator(): id  0 | task 0 | prompt processing progress, n_tokens = 40000, batch.n_tokens = 40000, progress = 0.400000
[1] slot operator(): id  0 | task 0 | prompt processing done, n_tokens = 100000, batch.n_tokens = 0
[1] prompt eval time =   12345.00 ms / 40000 tokens (    0.31 ms per token,   3240.00 tokens per second)
[1]        eval time =     500.00 ms /    100 tokens (    5.00 ms per token,     20.00 tokens per second)
[1] srv        update:  - cache state: 2 prompts, 4200.000 MiB (limits: 40960.000 MiB, 262144 tokens, 42949672960 est)
[1] load_tensors:        ROCm0 model buffer size = 36488.00 MiB
[1] load_tensors:   CPU_Mapped model buffer size = 20752.42 MiB
[1] llama_kv_cache:      ROCm0 KV buffer size =  5440.00 MiB
[1] llama_memory_recurrent:      ROCm0 RS buffer size =   126.19 MiB
[1] sched_reserve:      ROCm0 compute buffer size =  1331.87 MiB
[1] llama_context:  ROCm_Host  output buffer size =     1.89 MiB
"""


def test_log_parser_reports_cached_ratio_cache_counts_and_buffers(tmp_path: Path) -> None:
    log = tmp_path / "llama-server.log"
    log.write_text(SYNTH_LOG, encoding="utf-8")

    parsed = h.parse_llama_log(log)

    # 100000 requested, 40000 prefilled -> 0.60 of the prompt served from cache.
    assert parsed["cached_ratio"] == pytest.approx(0.60)
    assert parsed["cache_state_samples"] == 2
    assert parsed["cache_state_prompt_counts"] == {"1": 1, "2": 1}
    assert parsed["cache_prompts_max"] == 2
    assert parsed["cache_peak_mib"] == pytest.approx(4200.0)
    assert parsed["prompt_eval_tok_s"]["median"] == pytest.approx(3240.0)
    assert parsed["decode_tok_s"]["median"] == pytest.approx(20.0)
    buffers = {(b["device"], b["buffer"]): b["mib"] for b in parsed["buffers"]}
    assert buffers[("ROCm0", "model")] == pytest.approx(36488.0)
    assert buffers[("ROCm0", "KV")] == pytest.approx(5440.0)
    assert buffers[("CPU_Mapped", "model")] == pytest.approx(20752.42)
    assert parsed["allocation_ok"] is True


def test_log_parser_uses_the_warm_task_not_the_cold_aggregate(tmp_path: Path) -> None:
    log = tmp_path / "llama-server.log"
    log.write_text(
        """\
[1] slot operator(): id  0 | task 0 | new prompt, n_ctx_slot = 262144, n_keep = 0, task.n_tokens = 100000
[1] slot operator(): id  0 | task 0 | prompt processing progress, n_tokens = 100000, batch.n_tokens = 100000, progress = 1.000000
[1] slot operator(): id  0 | task 0 | prompt processing done, n_tokens = 100000, batch.n_tokens = 0
[1] prompt eval time =   20000.00 ms / 100000 tokens (    0.20 ms per token,   5000.00 tokens per second)
[1] slot operator(): id  0 | task 1 | new prompt, n_ctx_slot = 262144, n_keep = 0, task.n_tokens = 100000
[1] slot operator(): id  0 | task 1 | prompt processing progress, n_tokens = 20000, batch.n_tokens = 20000, progress = 0.200000
[1] slot operator(): id  0 | task 1 | prompt processing done, n_tokens = 100000, batch.n_tokens = 0
[1] prompt eval time =    4000.00 ms / 20000 tokens (    0.20 ms per token,   5000.00 tokens per second)
""",
        encoding="utf-8",
    )

    parsed = h.parse_llama_log(log)

    # task 0 is the cold fill (0 reused); task 1 is the warm prompt (0.80).
    assert parsed["cached_ratio"] == pytest.approx(0.80)
    assert parsed["aggregate_cached_ratio"] == pytest.approx(0.40)


def test_log_parser_flags_an_allocation_failure(tmp_path: Path) -> None:
    log = tmp_path / "llama-server.log"
    log.write_text(
        SYNTH_LOG + "[1] srv  load_model: failed to allocate KV cache\n",
        encoding="utf-8",
    )

    parsed = h.parse_llama_log(log)

    assert parsed["allocation_ok"] is False
    assert parsed["allocation_failures"] == 1


def test_log_parser_tolerates_a_missing_log(tmp_path: Path) -> None:
    parsed = h.parse_llama_log(tmp_path / "absent.log")

    assert parsed["cached_ratio"] == 0.0
    assert parsed["cache_state_samples"] == 0
    assert parsed["allocation_ok"] is True


# ---------------------------------------------------------------------------
# orchestration with fake ports
# ---------------------------------------------------------------------------


class FakePorts:
    def __init__(self, log_path: Path, *, fail_on_ctx: int | None = None) -> None:
        self.log_path = log_path
        self.fail_on_ctx = fail_on_ctx
        self.started: list[int] = []
        self.stopped = 0
        self.prompts: list[int] = []
        self.in_flight_samples = 0
        self.host = host_sample()

    def start_server(self, ctx: int) -> None:
        if ctx == self.fail_on_ctx:
            raise RuntimeError(f"server refused {ctx}")
        self.started.append(ctx)

    def stop_server(self) -> None:
        self.stopped += 1

    def probe(self) -> dict | None:
        return geometry(self.started[-1])

    def send_prompt(self, prompt_tokens: int, on_in_flight=None) -> None:
        self.prompts.append(prompt_tokens)
        if on_in_flight is not None:
            self.in_flight_samples += 1
            on_in_flight()

    def sample_host(self) -> dict:
        return dict(self.host)

    def read_log(self) -> Path:
        return self.log_path

    def ports(self) -> h.HarnessPorts:
        return h.HarnessPorts(
            start_server=self.start_server,
            stop_server=self.stop_server,
            probe=self.probe,
            send_prompt=self.send_prompt,
            sample_host=self.sample_host,
            read_log=self.read_log,
            now=lambda: "2026-12-09T19:00:00Z",
            revision=lambda: "abc1234",
            command_line=lambda: "python3 scripts/ctx_ladder_harness.py run --size 524288",
        )


def _write_log(tmp_path: Path) -> Path:
    log = tmp_path / "llama-server.log"
    log.write_text(SYNTH_LOG, encoding="utf-8")
    return log


def test_run_ladder_measures_each_rung_and_verifies_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ports = FakePorts(_write_log(tmp_path))

    records = h.run_ladder(
        [262_144, 524_288],
        ports.ports(),
        floor_mib=FLOOR_MIB,
        sleep=lambda _s: None,
    )

    assert ports.started == [262_144, 524_288]
    assert ports.stopped == 2
    # Two full-length prompts per rung: one cold fill, one warm in-flight.
    assert ports.prompts == [
        262_144 // 2 - 4096,
        262_144 // 2 - 4096,
        524_288 // 2 - 4096,
        524_288 // 2 - 4096,
    ]
    assert ports.in_flight_samples == 2
    assert [r["ctx_size"] for r in records] == [262_144, 524_288]
    assert all(r["geometry"]["verified"] for r in records)
    assert all(r["verdict"] is not None for r in records)


def test_run_ladder_refuses_to_measure_when_geometry_did_not_take(
    tmp_path: Path,
) -> None:
    log = _write_log(tmp_path)
    ports = FakePorts(log)
    frozen = geometry(262_144)  # the override silently failed
    ports.probe = lambda: frozen

    with pytest.raises(h.GeometryMismatchError):
        h.run_ladder([524_288], ports.ports(), floor_mib=FLOOR_MIB, sleep=lambda _s: None)

    assert ports.prompts == []
    assert ports.stopped == 1


def test_run_ladder_stops_the_server_when_a_rung_fails(tmp_path: Path) -> None:
    log = _write_log(tmp_path)
    ports = FakePorts(log, fail_on_ctx=524_288)

    with pytest.raises(RuntimeError, match="server refused"):
        h.run_ladder(
            [262_144, 524_288], ports.ports(), floor_mib=FLOOR_MIB, sleep=lambda _s: None
        )

    assert ports.started == [262_144]
    assert ports.stopped == 1


def test_run_ladder_attaches_the_baseline_verdict_to_later_rungs(tmp_path: Path) -> None:
    log = _write_log(tmp_path)
    ports = FakePorts(log)
    ports.host = host_sample(mem_available=1_000.0)  # below the floor on every rung

    records = h.run_ladder(
        [262_144, 524_288], ports.ports(), floor_mib=FLOOR_MIB, sleep=lambda _s: None
    )

    assert records[0]["verdict"]["passed"] is False
    assert records[1]["verdict"]["criteria"][2]["baseline"] == pytest.approx(0.60)


def test_dry_run_lists_the_ladder_without_touching_the_host(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = h.main(["--dry-run"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "262144" in out
    assert "524288" in out
    assert "start-llama.sh" in out


def test_cli_rejects_a_missing_baseline_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = h.main(
        ["--size", "524288", "--baseline-record", str(tmp_path / "absent.json")]
    )

    assert exit_code == 2
    assert "cannot read baseline record" in capsys.readouterr().err


def test_cli_rejects_a_baseline_record_without_a_cache_block(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    not_a_record = tmp_path / "record.json"
    not_a_record.write_text('{"ctx_size": 262144}', encoding="utf-8")

    exit_code = h.main(["--size", "524288", "--baseline-record", str(not_a_record)])

    assert exit_code == 2
    assert "not a ctx-ladder record" in capsys.readouterr().err


def test_ready_budget_covers_a_cold_qwen4_load() -> None:
    """The /props budget must outlast a cold load (~7-8 min here).

    Regression: the original 180 x 2 s = 6 min budget expired mid-load on the
    first real run (LP-0MXGHV4620098YTL), so the first rung never measured.
    """
    budget_s = h.DEFAULT_READY_ATTEMPTS * h.DEFAULT_READY_DELAY_S

    assert budget_s >= 20 * 60


def test_cli_ready_attempts_defaults_to_the_module_budget_and_is_overridable() -> None:
    parser = h._build_parser()

    assert parser.parse_args([]).ready_attempts == h.DEFAULT_READY_ATTEMPTS
    assert parser.parse_args(["--ready-attempts", "5"]).ready_attempts == 5


def test_wait_for_probe_returns_as_soon_as_geometry_is_usable() -> None:
    """Probes stop at the first usable geometry; attempts are not burned."""
    probes: list[dict | None] = [None, None, {"slots": 2, "per_slot_ctx": 262144}]
    sleeps: list[float] = []

    def probe() -> dict | None:
        return probes.pop(0) if probes else None

    ports = h.HarnessPorts(
        start_server=lambda _ctx: None,
        stop_server=lambda: None,
        probe=probe,
        send_prompt=lambda _n, _cb: None,
        sample_host=lambda: {},
        read_log=lambda: Path("unused"),
        now=lambda: "2026-12-09T00:00:00Z",
        revision=lambda: "deadbeef",
        command_line=lambda: "python3",
    )

    result = h._wait_for_probe(ports, attempts=5, delay_s=2.0, sleep=sleeps.append)

    assert result["per_slot_ctx"] == 262144
    assert sleeps == [2.0, 2.0]


# ---------------------------------------------------------------------------
# router-mode launch: load trigger, model-named prompts, process-family RSS
# ---------------------------------------------------------------------------


def test_load_model_requests_a_one_token_completion_naming_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The router loads lazily; the harness must force the load before probing."""
    captured: dict = {}

    class FakeResponse:
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_args) -> bool:
            return False

        def read(self) -> bytes:
            return b"{}"

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(h.urllib.request, "urlopen", fake_urlopen)
    server = h.LadderServer(
        port=18081,
        models_ini=tmp_path / "models.ini",
        start_script=tmp_path / "start-llama.sh",
        log_path=tmp_path / "llama-server.log",
    )

    server._load_model()

    assert captured["url"] == "http://127.0.0.1:18081/v1/chat/completions"
    assert captured["body"]["model"] == "Qwen"
    assert captured["body"]["max_tokens"] == 1
    assert captured["timeout"] == h.DEFAULT_LOAD_TIMEOUT_S


def test_load_model_failure_is_an_actionable_harness_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args, **_kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(h.urllib.request, "urlopen", boom)
    server = h.LadderServer(
        port=18082,
        models_ini=tmp_path / "models.ini",
        start_script=tmp_path / "start-llama.sh",
        log_path=tmp_path / "llama-server.log",
    )

    with pytest.raises(h.HarnessError, match="could not load 'Qwen'"):
        server._load_model()


def test_family_pids_walks_descendants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        h, "_parent_map", lambda: {100: 1, 101: 1, 200: 100, 201: 200, 300: 1}
    )

    assert sorted(h.family_pids(100)) == [100, 200, 201]
    assert h.family_pids(None) == []


def test_read_proc_family_status_sums_rss_and_takes_peak_hwm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Router mode keeps the model in a child, so RSS is the family total."""
    monkeypatch.setattr(h, "family_pids", lambda _pid: [1, 2])
    per_pid = {
        1: {"VmRSS": 60.0, "VmHWM": 80.0},
        2: {"VmRSS": 5_000.0, "VmHWM": 41_000.0},
    }
    monkeypatch.setattr(h, "read_proc_status", lambda pid: per_pid.get(pid, {}))

    status = h.read_proc_family_status(1)

    assert status["VmRSS"] == pytest.approx(5_060.0)
    assert status["VmHWM"] == pytest.approx(41_000.0)


# ---------------------------------------------------------------------------
# build-b13115 fallback: eval lines alone (no task-progress vocabulary)
# ---------------------------------------------------------------------------

B13115_LOG = """\
[41617] 0.05.669.800 I slot print_timing: id  0 | task 0 | prompt eval time =     304.61 ms /    24 tokens (   12.69 ms per token,    78.79 tokens per second)
[41617] 1.44.561.801 I slot print_timing: id  1 | task 5 | prompt eval time =   98856.06 ms / 70541 tokens (    1.40 ms per token,   713.57 tokens per second)
[41617] 1.44.561.806 I slot print_timing: id  1 | task 5 |        eval time =    2500.00 ms /    64 tokens (   39.06 ms per token,    25.60 tokens per second)
[41617] 1.44.694.375 I slot print_timing: id  1 | task 17 | prompt eval time =     108.73 ms /     4 tokens (   27.18 ms per token,    36.79 tokens per second)
[41617] 1.44.694.379 I slot print_timing: id  1 | task 17 |        eval time =    2600.00 ms /    64 tokens (   40.62 ms per token,    24.62 tokens per second)
"""


def test_log_parser_falls_back_to_eval_lines_for_this_build(tmp_path: Path) -> None:
    """b13115 logs timing but not the task-progress vocabulary.

    The cold full prompt is the last large prefill; the warm re-send evaluates
    only the uncached remainder, so ``1 - 4/70541`` is the cached ratio.
    """
    log = tmp_path / "llama-server.log"
    log.write_text(B13115_LOG, encoding="utf-8")

    parsed = h.parse_llama_log(log)

    assert parsed["cached_ratio"] == pytest.approx(0.9999, abs=1e-4)
    assert parsed["cached_ratio_source"] == "eval-line-prefill"
    assert parsed["prompt_eval_tok_s"]["median"] == pytest.approx(713.57)
    assert parsed["decode_tok_s"]["median"] == pytest.approx(25.11)
    assert parsed["first_byte_ms"] == {"cold": 98856.1, "warm": 108.7}


def test_measurement_prompt_asks_for_a_decode_sample() -> None:
    """One output token would leave decode throughput unmeasurable."""
    assert h.DECODE_SAMPLE_TOKENS >= 32


def test_tokenize_count_names_the_model_in_router_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    class FakeResponse:
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_args) -> bool:
            return False

        def read(self) -> bytes:
            return b'{"tokens": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]}'

    def fake_urlopen(request, timeout=None):
        captured["body"] = json.loads(request.data)
        return FakeResponse()

    monkeypatch.setattr(h.urllib.request, "urlopen", fake_urlopen)

    assert h._tokenize_count(8080, "hello", model="Qwen") == 11
    assert captured["body"]["model"] == "Qwen"
